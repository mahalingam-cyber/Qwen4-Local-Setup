package guard

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/qwen4-local/qwen4ctl/internal/archive"
	"github.com/qwen4-local/qwen4ctl/internal/memory"
	"github.com/qwen4-local/qwen4ctl/internal/telemetry"
)

const (
	ToolTrimThreshold     = 4000
	ToolTrimEdge          = 1500
	ToolTrimMarker        = "\n[...truncated by qwen4_guard...]\n"
	LoopReminder          = "Stop repeating the same failing tool call; inspect the error and try a different approach."
	maxLoopHistoryEntries = 256
	maxEpochCacheEntries  = 256
	maxChatBodyBytes      = 64 << 20
	maxDeterministicSeed  = 3500
)

// Message is an OpenAI chat message payload map.
type Message = map[string]any

type compactionEpoch struct {
	CutIndex int
	SeedMsg  Message
	AckMsg   Message
}

// Guard tracks loop history, runtime stats, and proxies requests to llama-server.
type Guard struct {
	UpstreamURL       *url.URL
	Backend           string
	UpstreamModel     string
	ClientModel       string
	CtxLimit          int
	CompactAt         int
	Client            *http.Client
	StreamClient      *http.Client
	Proxy             *httputil.ReverseProxy
	Stats             *Stats
	Memory            *memory.Store
	Archive           *archive.Store
	tracesMu          sync.RWMutex
	Traces            *telemetry.Store
	SlotSaveDir       string
	Cloud             CloudConfig
	CodeIndexMCPURL   string
	APIKey            string
	LoopbackOnly      bool
	mcpHubClient      *http.Client
	mcpCacheMu        sync.Mutex
	mcpCachedTools    []map[string]any
	mcpCacheExpiry    time.Time
	keepaliveInterval time.Duration

	slotMu           sync.Mutex
	slotCtx          context.Context
	slotCancel       context.CancelFunc
	slotClosed       bool
	slotRestoredPort map[string]int
	slotLastSave     map[string]time.Time
	slotIdleTimers   map[string]*time.Timer
	slotActive       map[string]int
	slotClient       *http.Client
	slotIdleDelay    time.Duration
	slotSaveCooldown time.Duration

	loopMu      sync.Mutex
	loopHistory map[string][]string
	loopOrder   []string

	epochMu    sync.Mutex
	epochCache map[string]compactionEpoch
	epochOrder []string

	statusMu        sync.RWMutex
	statusRefreshMu sync.Mutex
	cachedStatus    StatusResponse
	statusCached    bool
	statusStopOnce  sync.Once
	statusStopCh    chan struct{}
}

// Close releases background resources held by Guard (telemetry sampler, slot timers, trace writer).
func (g *Guard) Close() {
	if g == nil {
		return
	}
	g.stopStatusSampler()
	g.slotMu.Lock()
	g.slotClosed = true
	g.slotMu.Unlock()
	g.stopSlotTimers()
	if g.Stats != nil {
		g.Stats.Stop()
	}
	g.tracesMu.Lock()
	oldTraces := g.Traces
	g.Traces = nil
	g.tracesMu.Unlock()
	if oldTraces != nil {
		oldTraces.Close()
	}
}

// SetTraces replaces the telemetry Store safely, closing any previous Store.
func (g *Guard) SetTraces(st *telemetry.Store) {
	if g == nil {
		return
	}
	g.tracesMu.Lock()
	old := g.Traces
	g.Traces = st
	g.tracesMu.Unlock()
	if old != nil && old != st {
		old.Close()
	}
}

// New creates a Guard reverse proxy targeting upstreamBaseURL (e.g. http://127.0.0.1:4027)
// with Proxy: nil to guarantee direct localhost communication regardless of HTTP_PROXY.
func New(upstreamBaseURL string, ctxLimit, compactAt int) (*Guard, error) {
	u, err := url.Parse(upstreamBaseURL)
	if err != nil {
		return nil, fmt.Errorf("invalid upstream url: %w", err)
	}
	transport := &http.Transport{
		Proxy: nil, // Bypass system HTTP_PROXY/HTTPS_PROXY for localhost
		DialContext: (&net.Dialer{
			Timeout:   10 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		MaxIdleConns:          32,
		IdleConnTimeout:       90 * time.Second,
		ResponseHeaderTimeout: 600 * time.Second,
	}
	client := &http.Client{
		Transport: transport,
		Timeout:   120 * time.Second,
	}
	streamClient := &http.Client{
		Transport: transport,
	}
	codeIndexURL := strings.TrimSpace(os.Getenv("QWEN4_CODE_INDEX_MCP"))
	if codeIndexURL == "" {
		codeIndexURL = "http://127.0.0.1:4028/mcp"
	}
	mcpHubClient := &http.Client{
		Transport: transport,
		Timeout:   10 * time.Second,
	}
	if ctxLimit <= 0 {
		ctxLimit = 80000
	}
	stats := NewStats("Qwen 4 - 35B", compactAt)
	stats.SetCtx(ctxLimit)
	slotCtx, slotCancel := context.WithCancel(context.Background())
	g := &Guard{
		UpstreamURL:       u,
		ClientModel:       "Qwen 4 - 35B",
		CtxLimit:          ctxLimit,
		CompactAt:         compactAt,
		Client:            client,
		StreamClient:      streamClient,
		Stats:             stats,
		Memory:            memory.NewStore(""),
		Archive:           archive.NewStore(""),
		Traces:            telemetry.NewStore(""),
		SlotSaveDir:       DefaultSlotDir(),
		Cloud:             CloudConfigFromEnv(),
		CodeIndexMCPURL:   codeIndexURL,
		APIKey:            strings.TrimSpace(os.Getenv("QWEN4_API_KEY")),
		LoopbackOnly:      true,
		mcpHubClient:      mcpHubClient,
		keepaliveInterval: 10 * time.Second,
		slotCtx:           slotCtx,
		slotCancel:        slotCancel,
		slotRestoredPort:  make(map[string]int),
		slotLastSave:      make(map[string]time.Time),
		slotIdleTimers:    make(map[string]*time.Timer),
		slotActive:        make(map[string]int),
		slotClient:        newDirectSlotClient(slotSaveTimeout),
		slotIdleDelay:     defaultSlotIdleDelay,
		slotSaveCooldown:  defaultSlotSaveCooldown,
		loopHistory:       make(map[string][]string),
		epochCache:        make(map[string]compactionEpoch),
		statusStopCh:      make(chan struct{}),
	}
	go g.runStatusSampler()

	rp := httputil.NewSingleHostReverseProxy(u)
	rp.Transport = transport
	rp.FlushInterval = -1 // Flush SSE chunks immediately
	origDirector := rp.Director
	rp.Director = func(req *http.Request) {
		origDirector(req)
		req.Host = u.Host
	}
	rp.ErrorHandler = func(w http.ResponseWriter, r *http.Request, err error) {
		if r.Context().Err() != nil {
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadGateway)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"error": map[string]any{
				"message": fmt.Sprintf("guard upstream error: %v", err),
				"type":    "guard_error",
			},
		})
	}
	g.Proxy = rp
	return g, nil
}

// IsLoopbackHost returns true when host (with optional :port) resolves to 127.0.0.1, localhost, or ::1.
func IsLoopbackHost(host string) bool {
	h := extractHostname(host)
	switch strings.ToLower(h) {
	case "127.0.0.1", "localhost", "::1":
		return true
	default:
		return false
	}
}

func extractHostname(hostPort string) string {
	h := strings.TrimSpace(hostPort)
	if h == "" {
		return ""
	}
	if strings.HasPrefix(h, "[") {
		if parsed, _, err := net.SplitHostPort(h); err == nil {
			return parsed
		}
		if strings.HasSuffix(h, "]") {
			return h[1 : len(h)-1]
		}
		return ""
	}
	if strings.Count(h, ":") == 1 {
		if parsed, _, err := net.SplitHostPort(h); err == nil {
			return parsed
		}
	}
	return h
}

func extractHostPort(hostPort string) string {
	h := strings.TrimSpace(hostPort)
	if h == "" {
		return ""
	}
	if strings.HasPrefix(h, "[") || strings.Count(h, ":") == 1 {
		if _, port, err := net.SplitHostPort(h); err == nil {
			return port
		}
	}
	return ""
}

func isAllowedLocalOrigin(origin, reqHost string) bool {
	u, err := url.Parse(strings.TrimSpace(origin))
	if err != nil || u.Scheme != "http" || u.User != nil || u.Path != "" || u.RawQuery != "" || u.Fragment != "" {
		return false
	}
	host := strings.ToLower(u.Hostname())
	if host != "127.0.0.1" && host != "localhost" {
		return false
	}
	origPort := u.Port()
	if origPort == "" {
		return false
	}
	if reqPort := extractHostPort(reqHost); reqPort != "" && origPort != reqPort {
		return false
	}
	return true
}

func requiresJSONContentType(path string) bool {
	switch path {
	case "/api/guard/config", "/api/guard/reset-stats", "/api/guard/test-ping", "/mcp", "/v1/chat/completions":
		return true
	default:
		return false
	}
}

// ServeHTTP handles incoming HTTP requests, serving /api/guard/* locally and applying guard rules on POST /v1/chat/completions.
func (g *Guard) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if g.LoopbackOnly && !IsLoopbackHost(r.Host) {
		http.Error(w, "forbidden host", http.StatusForbidden)
		return
	}
	if origin := r.Header.Get("Origin"); origin != "" && !isAllowedLocalOrigin(origin, r.Host) {
		http.Error(w, "forbidden origin", http.StatusForbidden)
		return
	}
	isDashboard := r.URL.Path == "/dashboard" || strings.HasPrefix(r.URL.Path, "/dashboard/")
	if g.APIKey != "" {
		if isDashboard {
			if !g.dashboardCookieValid(r) && !g.bearerValid(r) {
				// One-time bootstrap: /dashboard?key=<api-key> mints a session cookie and
				// redirects to a clean URL so the key does not linger in history/referrers.
				if key := r.URL.Query().Get("key"); key != "" && g.dashboardKeyValid(key) {
					http.SetCookie(w, &http.Cookie{
						Name:     dashboardCookieName,
						Value:    g.dashboardSessionToken(),
						Path:     "/",
						MaxAge:   dashboardCookieMaxAge,
						HttpOnly: true,
						SameSite: http.SameSiteStrictMode,
					})
					http.Redirect(w, r, "/dashboard", http.StatusSeeOther)
					return
				}
				http.Error(w, "unauthorized", http.StatusUnauthorized)
				return
			}
		} else if !g.bearerValid(r) && !g.dashboardCookieValid(r) {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
	}
	if r.Method == http.MethodPost && requiresJSONContentType(r.URL.Path) {
		ct := strings.ToLower(strings.TrimSpace(r.Header.Get("Content-Type")))
		if !strings.HasPrefix(ct, "application/json") {
			http.Error(w, "Content-Type must be application/json", http.StatusUnsupportedMediaType)
			return
		}
	}

	switch {
	case r.URL.Path == "/dashboard" || strings.HasPrefix(r.URL.Path, "/dashboard/"):
		g.handleDashboard(w, r)
		return
	case r.URL.Path == "/api/guard/status":
		g.handleStatus(w, r)
		return
	case r.URL.Path == "/api/guard/stream":
		g.handleStream(w, r)
		return
	case r.URL.Path == "/api/guard/logs":
		g.handleLogs(w, r)
		return
	case r.URL.Path == "/api/guard/traces":
		g.handleTraces(w, r)
		return
	case r.URL.Path == "/api/guard/config":
		g.handleConfig(w, r)
		return
	case r.URL.Path == "/api/guard/reset-stats":
		g.handleResetStats(w, r)
		return
	case r.URL.Path == "/api/guard/memories":
		g.handleMemories(w, r)
		return
	case r.URL.Path == "/api/guard/test-ping":
		g.handleTestPing(w, r)
		return
	case r.URL.Path == "/mcp":
		g.handleMCP(w, r)
		return
	case r.Method == http.MethodGet && r.URL.Path == "/v1/models" && (g.UpstreamModel != "" || g.Backend == "strata"):
		g.handleModelsAliased(w, r)
		return
	}

	if r.Method == http.MethodPost && r.URL.Path == "/v1/chat/completions" && r.Body != nil {
		r.Body = http.MaxBytesReader(w, r.Body, maxChatBodyBytes)
		raw, err := io.ReadAll(r.Body)
		_ = r.Body.Close()
		if err != nil {
			var maxErr *http.MaxBytesError
			if errors.As(err, &maxErr) {
				http.Error(w, "request body too large", http.StatusRequestEntityTooLarge)
				return
			}
			http.Error(w, "failed to read request body", http.StatusBadRequest)
			return
		}
		var body map[string]any
		isStream := false
		sseHeadersSent := false
		guardActive := g.Stats == nil || g.Stats.IsGuardEnabled()
		meta := &turnTelemetry{
			TraceID:    newTraceID(),
			ReqStart:   time.Now(),
			StatusCode: http.StatusOK,
		}
		if len(raw) > 0 {
			if g.Stats != nil {
				g.Stats.BeginRequest(0)
				defer g.Stats.EndRequest()
			}
			if err := json.Unmarshal(raw, &body); err == nil && body != nil {
				if reqModel, _ := body["model"].(string); strings.EqualFold(strings.TrimSpace(reqModel), "cloud-escalate") {
					g.handleCloudEscalate(w, r, body)
					return
				}
				if s, ok := body["stream"].(bool); ok && s {
					isStream = true
				}
				meta.Stream = isStream
				meta.Model, _ = body["model"].(string)
				if guardActive {
					onCompacting := func() {
						if !isStream || sseHeadersSent {
							return
						}
						sseHeadersSent = true
						w.Header().Set("Content-Type", "text/event-stream")
						w.Header().Set("Cache-Control", "no-cache")
						w.Header().Set("Connection", "keep-alive")
						w.WriteHeader(http.StatusOK)
						_, _ = w.Write([]byte(": compacting\n\n"))
						if flusher, ok := w.(http.Flusher); ok {
							flusher.Flush()
						}
					}
					loopBroken := g.applyRulesWithHeaders(r.Context(), r.Header, body, onCompacting, meta)
					if loopBroken && g.Cloud.Enabled() && g.Cloud.OnLoop && !sseHeadersSent {
						g.handleCloudEscalate(w, r, body)
						return
					}
					if g.UpstreamModel != "" {
						reqModel, _ := body["model"].(string)
						if mapped := g.ResolveUpstreamModel(reqModel); mapped != "" && mapped != reqModel {
							body["model"] = mapped
						}
					}
					if updated, err := json.Marshal(body); err == nil {
						raw = updated
					}
					if meta.SessionID != "" {
						releaseSlot := g.BeginSlotSession(meta.SessionID)
						defer releaseSlot()
					}
				} else {
					if g.Stats != nil {
						model, _ := body["model"].(string)
						g.Stats.RecordRequest(model, 0)
					}
					if g.UpstreamModel != "" {
						reqModel, _ := body["model"].(string)
						if mapped := g.ResolveUpstreamModel(reqModel); mapped != "" && mapped != reqModel {
							body["model"] = mapped
							if updated, err := json.Marshal(body); err == nil {
								raw = updated
							}
						}
					}
				}
			}
			if isStream {
				g.handleStreamingWithKeepalive(w, r, raw, sseHeadersSent, meta)
				return
			}
			if guardActive && SelfHealEnabled() && body != nil {
				g.handleNonStreamingWithSelfHeal(w, r, body, raw, meta)
				return
			}
			r.Body = io.NopCloser(bytes.NewReader(raw))
			r.ContentLength = int64(len(raw))
			r.Header.Set("Content-Length", fmt.Sprintf("%d", len(raw)))
			rec := &statusRecorder{ResponseWriter: w, status: http.StatusOK}
			g.Proxy.ServeHTTP(rec, r)
			meta.StatusCode = rec.status
			g.recordTurnTelemetry(meta)
			return
		} else {
			r.Body = io.NopCloser(bytes.NewReader(raw))
		}
	}
	g.Proxy.ServeHTTP(w, r)
}

// IsQwen4Model returns true for empty model or Qwen 4 variants.
func IsQwen4Model(modelName string) bool {
	norm := strings.ToLower(strings.TrimSpace(modelName))
	if norm == "" {
		return true
	}
	return norm == "qwen 4 - 35b" || strings.HasPrefix(norm, "qwen 4") || strings.HasPrefix(norm, "qwen4")
}

// modelContextLimits maps router model IDs to the context window their llama-server is launched with.
// Source of truth: ~/.cache/qwen4-router/models.ini (Qwen 4 = 70000, the other three = 102400).
var modelContextLimits = map[string]int{
	"Qwen 4 - 35B":   80000,
	"Spark X - 4B":   102400,
	"MiniCPM - 2B":   102400,
	"LFM 2.5 - 1.7B": 102400,
}

// defaultCtxLimit is the shipped Qwen 4 context window (config.go CTX default).
const defaultCtxLimit = 80000

// AliasClientModel maps an upstream model ID (e.g. PolyStrata's "qwen4-35b-a3b-ud-q3_k_xl")
// back to the canonical client-facing model name ("Qwen 4 - 35B").
func (g *Guard) AliasClientModel(id string) string {
	client := "Qwen 4 - 35B"
	if g != nil && strings.TrimSpace(g.ClientModel) != "" {
		client = g.ClientModel
	}
	trimmed := strings.TrimSpace(id)
	if g != nil && g.UpstreamModel != "" && strings.EqualFold(trimmed, g.UpstreamModel) {
		return client
	}
	if g != nil && g.Backend == "strata" && IsQwen4Model(trimmed) {
		return client
	}
	return id
}

// ResolveUpstreamModel maps a client-facing model name (e.g. "Qwen 4 - 35B")
// to the upstream backend's model ID when UpstreamModel is configured.
func (g *Guard) ResolveUpstreamModel(reqModel string) string {
	if g == nil || g.UpstreamModel == "" {
		return reqModel
	}
	trimmed := strings.TrimSpace(reqModel)
	if trimmed == "" || IsQwen4Model(trimmed) || (g.ClientModel != "" && strings.EqualFold(trimmed, g.ClientModel)) {
		return g.UpstreamModel
	}
	return reqModel
}

func (g *Guard) handleModelsAliased(w http.ResponseWriter, r *http.Request) {
	target := strings.TrimRight(g.UpstreamURL.String(), "/") + "/v1/models"
	req, err := http.NewRequestWithContext(r.Context(), http.MethodGet, target, nil)
	if err != nil {
		http.Error(w, "upstream models request failed", http.StatusBadGateway)
		return
	}
	resp, err := g.Client.Do(req)
	if err != nil {
		http.Error(w, "upstream models unreachable", http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 512*1024))
	if err != nil {
		http.Error(w, "failed reading upstream models", http.StatusBadGateway)
		return
	}
	if resp.StatusCode != http.StatusOK {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(resp.StatusCode)
		_, _ = w.Write(raw)
		return
	}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(raw)
		return
	}
	if list, ok := doc["data"].([]any); ok {
		for _, item := range list {
			if m, ok := item.(map[string]any); ok {
				if id, ok := m["id"].(string); ok {
					m["id"] = g.AliasClientModel(id)
				}
			}
		}
	}
	out, err := json.Marshal(doc)
	if err != nil {
		out = raw
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(out)
}

// ContextLimitFor returns the context window for model. An explicitly configured
// non-default global limit applies uniformly; with the shipped default the per-model
// windows above mirror what models.ini actually launches.
func (g *Guard) ContextLimitFor(model string) int {
	if g.CtxLimit != defaultCtxLimit {
		return g.CtxLimit
	}
	if n, ok := modelContextLimits[strings.TrimSpace(model)]; ok {
		return n
	}
	return g.CtxLimit
}

// EstimateTokens estimates token count using len(json)/3.8.
func EstimateTokens(messages []any, tools any) int {
	payload := map[string]any{"messages": messages}
	if tools != nil {
		payload["tools"] = tools
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		return 1
	}
	est := int(float64(len(raw)) / 3.8)
	if est < 1 {
		return 1
	}
	return est
}

// TrimToolOutputs offloads historical role=="tool" messages (excluding last 2 messages) > 4000 chars to disk
// and replaces inline payloads with compact recall_archive pointer stubs.
func TrimToolOutputs(messages []any) int {
	n, _ := trimToolOutputsWithArchive(nil, "default", messages)
	return n
}

func trimToolOutputsWithArchive(st *archive.Store, sessionID string, messages []any) (int, []string) {
	trimmed := 0
	var refs []string
	cutoff := len(messages) - 2
	if cutoff < 0 {
		cutoff = 0
	}
	for i := 0; i < cutoff; i++ {
		m, ok := messages[i].(map[string]any)
		if !ok || m["role"] != "tool" {
			continue
		}
		switch content := m["content"].(type) {
		case string:
			if len(content) > ToolTrimThreshold {
				out, ref := offloadOrTruncate(st, sessionID, content)
				m["content"] = out
				if ref != "" {
					refs = append(refs, ref)
				}
				trimmed++
			}
		case []any:
			for _, p := range content {
				part, ok := p.(map[string]any)
				if !ok || part["type"] != "text" {
					continue
				}
				if txt, ok := part["text"].(string); ok && len(txt) > ToolTrimThreshold {
					out, ref := offloadOrTruncate(st, sessionID, txt)
					part["text"] = out
					if ref != "" {
						refs = append(refs, ref)
					}
					trimmed++
				}
			}
		}
	}
	return trimmed, refs
}

func offloadOrTruncate(st *archive.Store, sessionID, content string) (string, string) {
	if st != nil {
		if ref, n, err := st.SaveToolOutput(sessionID, content); err == nil {
			return fmt.Sprintf(
				"[Archived verbatim to disk: ref=%s (%d chars) — call recall_archive(ref=%q) on qwen4-health MCP if exact lines are needed]",
				ref, n, ref,
			), ref
		}
	}
	return content[:ToolTrimEdge] + ToolTrimMarker + content[len(content)-ToolTrimEdge:], ""
}

func deriveSessionID(headers http.Header, messages []any) string {
	if headers != nil {
		if raw := strings.TrimSpace(headers.Get("X-Session-ID")); raw != "" {
			var clean strings.Builder
			for i := 0; i < len(raw) && clean.Len() < 64; i++ {
				c := raw[i]
				if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' {
					clean.WriteByte(c)
				}
			}
			if clean.Len() > 0 {
				return clean.String()
			}
		}
	}
	if len(messages) == 0 {
		return "default"
	}
	n := 2
	if len(messages) < n {
		n = len(messages)
	}
	raw, _ := json.Marshal(messages[:n])
	sum := sha256.Sum256(raw)
	return "sess_" + hex.EncodeToString(sum[:])[:16]
}

func (g *Guard) getEpoch(sessionID string) (compactionEpoch, bool) {
	if g == nil || sessionID == "" {
		return compactionEpoch{}, false
	}
	g.epochMu.Lock()
	defer g.epochMu.Unlock()
	if g.epochCache == nil {
		return compactionEpoch{}, false
	}
	ep, ok := g.epochCache[sessionID]
	if !ok {
		return compactionEpoch{}, false
	}
	// Promote to MRU
	for i, k := range g.epochOrder {
		if k == sessionID {
			g.epochOrder = append(g.epochOrder[:i], g.epochOrder[i+1:]...)
			g.epochOrder = append(g.epochOrder, sessionID)
			break
		}
	}
	return ep, true
}

func (g *Guard) setEpoch(sessionID string, ep compactionEpoch) {
	if g == nil || sessionID == "" {
		return
	}
	g.epochMu.Lock()
	defer g.epochMu.Unlock()
	if g.epochCache == nil {
		g.epochCache = make(map[string]compactionEpoch)
	}
	if _, exists := g.epochCache[sessionID]; exists {
		for i, k := range g.epochOrder {
			if k == sessionID {
				g.epochOrder = append(g.epochOrder[:i], g.epochOrder[i+1:]...)
				break
			}
		}
	} else {
		for len(g.epochCache) >= maxEpochCacheEntries && len(g.epochOrder) > 0 {
			oldest := g.epochOrder[0]
			g.epochOrder = g.epochOrder[1:]
			delete(g.epochCache, oldest)
		}
	}
	g.epochOrder = append(g.epochOrder, sessionID)
	g.epochCache[sessionID] = ep
}

func (g *Guard) deleteEpoch(sessionID string) {
	if g == nil || sessionID == "" {
		return
	}
	g.epochMu.Lock()
	defer g.epochMu.Unlock()
	if _, exists := g.epochCache[sessionID]; !exists {
		return
	}
	delete(g.epochCache, sessionID)
	for i, k := range g.epochOrder {
		if k == sessionID {
			g.epochOrder = append(g.epochOrder[:i], g.epochOrder[i+1:]...)
			break
		}
	}
}

func toolCallSig(m map[string]any) string {
	tcs, ok := m["tool_calls"].([]any)
	if !ok || len(tcs) == 0 {
		return ""
	}
	norm := make([][2]any, 0, len(tcs))
	for _, item := range tcs {
		tc, ok := item.(map[string]any)
		if !ok {
			continue
		}
		fn, _ := tc["function"].(map[string]any)
		if fn == nil {
			norm = append(norm, [2]any{"", ""})
			continue
		}
		norm = append(norm, [2]any{fn["name"], fn["arguments"]})
	}
	raw, _ := json.Marshal(norm)
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])[:16]
}

// CheckAndBreakLoop detects >=3 consecutive identical tool calls and injects a system reminder.
func (g *Guard) CheckAndBreakLoop(messages []any) []any {
	msgs, _ := g.checkAndBreakLoop(messages)
	return msgs
}

func (g *Guard) checkAndBreakLoop(messages []any) ([]any, bool) {
	var sigs []string
	for _, item := range messages {
		m, ok := item.(map[string]any)
		if !ok || m["role"] != "assistant" {
			continue
		}
		if sig := toolCallSig(m); sig != "" {
			sigs = append(sigs, sig)
		}
	}
	consec := 0
	if len(sigs) > 0 {
		last := sigs[len(sigs)-1]
		for i := len(sigs) - 1; i >= 0; i-- {
			if sigs[i] == last {
				consec++
			} else {
				break
			}
		}
	}

	prefixCount := 2
	if len(messages) < prefixCount {
		prefixCount = len(messages)
	}
	prefixRaw, _ := json.Marshal(messages[:prefixCount])
	prefixSum := sha256.Sum256(prefixRaw)
	prefixKey := hex.EncodeToString(prefixSum[:])[:16]

	if len(sigs) > 0 {
		lastSig := sigs[len(sigs)-1]
		g.loopMu.Lock()
		if g.loopHistory == nil {
			g.loopHistory = make(map[string][]string)
		}
		if _, exists := g.loopHistory[prefixKey]; !exists {
			for len(g.loopHistory) >= maxLoopHistoryEntries && len(g.loopOrder) > 0 {
				oldest := g.loopOrder[0]
				g.loopOrder = g.loopOrder[1:]
				delete(g.loopHistory, oldest)
			}
			g.loopOrder = append(g.loopOrder, prefixKey)
		} else {
			for i, k := range g.loopOrder {
				if k == prefixKey {
					g.loopOrder = append(g.loopOrder[:i], g.loopOrder[i+1:]...)
					g.loopOrder = append(g.loopOrder, prefixKey)
					break
				}
			}
		}
		hist := append(g.loopHistory[prefixKey], lastSig)
		if len(hist) > 12 {
			hist = hist[len(hist)-12:]
		}
		g.loopHistory[prefixKey] = hist
		if consec < 3 {
			hConsec := 0
			for i := len(hist) - 1; i >= 0; i-- {
				if hist[i] == lastSig {
					hConsec++
				} else {
					break
				}
			}
			if hConsec > consec {
				consec = hConsec
			}
		}
		g.loopMu.Unlock()
	}

	broken := false
	if consec >= 3 {
		already := false
		if len(messages) > 0 {
			if last, ok := messages[len(messages)-1].(map[string]any); ok && last["role"] == "system" {
				if s, ok := last["content"].(string); ok && strings.Contains(s, LoopReminder) {
					already = true
				}
			}
		}
		if !already {
			messages = append(messages, map[string]any{
				"role":    "system",
				"content": LoopReminder,
			})
			broken = true
			if g.Stats != nil {
				g.Stats.IncLoopBreaks("3+ consecutive identical tool calls")
			}
		}
	}
	return messages, broken
}

var (
	seedFilePathRe = regexp.MustCompile(`(?:^|[\s"'` + "`" + `(\[{:,=])((?:/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)+)|(?:[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)+(?:\.[A-Za-z0-9]+)?)|(?:[A-Za-z0-9_.-]+\.(?:go|rs|ts|tsx|js|jsx|py|yml|yaml|json|toml|md|sh|sql|css|html|ini|service|txt|jsonl)))`)
	archiveRefRe   = regexp.MustCompile(`ref=([A-Za-z0-9._-]{4,64})`)
)

func extractMsgText(m Message) string {
	switch c := m["content"].(type) {
	case string:
		return c
	case []any:
		var parts []string
		for _, item := range c {
			if p, ok := item.(map[string]any); ok {
				if txt, ok := p["text"].(string); ok && txt != "" {
					parts = append(parts, txt)
				}
			}
		}
		return strings.Join(parts, "\n")
	}
	return ""
}

func isConstraintLine(line string) bool {
	low := strings.ToLower(line)
	for _, kw := range []string{
		"must", "never", "do not", "don't", "only", "always",
		"required", "forbidden", "localhost", "127.0.0.1", "::1",
		"no_proxy", "avoid", "decided", "decision", "constraint",
	} {
		if strings.Contains(low, kw) {
			return true
		}
	}
	return false
}

func isOutcomeLine(line string) bool {
	low := strings.ToLower(line)
	for _, kw := range []string{
		"fail", "error", "err:", "panic", "pass", "ok ", "exit ",
		"status=", "status:", "warning", "denied", "rejected",
	} {
		if strings.Contains(low, kw) {
			return true
		}
	}
	return false
}

func clipLine(s string, maxLen int) string {
	s = strings.TrimSpace(strings.ReplaceAll(strings.ReplaceAll(s, "\r", " "), "\n", " "))
	if len(s) <= maxLen {
		return s
	}
	cut := maxLen - 3
	if cut < 1 {
		cut = maxLen
	}
	for cut > 0 && (s[cut]&0xC0) == 0x80 {
		cut--
	}
	return s[:cut] + "..."
}

func addUnique(seen map[string]struct{}, list *[]string, item string, capN int) {
	if item == "" || len(*list) >= capN {
		return
	}
	if _, ok := seen[item]; ok {
		return
	}
	seen[item] = struct{}{}
	*list = append(*list, item)
}

// buildDeterministicSeed extracts a compact, zero-LLM Binding-State Seed (<3500 chars)
// from dropped conversation turns while preserving exact file paths, constraints, tool outcomes, and archive pointers.
func buildDeterministicSeed(dropped []Message, sessionID string, refs []string) string {
	if sessionID == "" {
		sessionID = "default"
	}

	var firstUser, latestUser string
	seenPaths := make(map[string]struct{})
	var paths []string
	seenConstraints := make(map[string]struct{})
	var constraints []string
	seenTools := make(map[string]struct{})
	var toolOutcomes []string
	seenRefs := make(map[string]struct{})
	var allRefs []string
	for _, r := range refs {
		addUnique(seenRefs, &allRefs, strings.TrimSpace(r), 32)
	}

	scanPaths := func(txt string) {
		for _, match := range seedFilePathRe.FindAllStringSubmatch(txt, -1) {
			if len(match) < 2 {
				continue
			}
			p := strings.TrimRight(match[1], ".,;:!?\"'`)]}")
			if p == "" || strings.HasPrefix(p, "//") || strings.Contains(p, "://") {
				continue
			}
			if strings.HasPrefix(p, "application/") || strings.HasPrefix(p, "text/") {
				continue
			}
			addUnique(seenPaths, &paths, p, 24)
		}
	}

	for _, m := range dropped {
		if m == nil {
			continue
		}
		role, _ := m["role"].(string)
		txt := extractMsgText(m)

		// Scan head+tail slices for very large messages so regex extraction stays <5ms.
		scanText := txt
		if len(scanText) > 16384 {
			scanText = scanText[:8192] + "\n" + scanText[len(scanText)-8192:]
		}

		for _, rm := range archiveRefRe.FindAllStringSubmatch(scanText, -1) {
			if len(rm) >= 2 {
				addUnique(seenRefs, &allRefs, rm[1], 32)
			}
		}
		scanPaths(scanText)

		switch role {
		case "user":
			clean := strings.TrimSpace(scanText)
			if clean != "" {
				if strings.HasPrefix(clean, "[Context Compacted Summary]") {
					for _, line := range strings.Split(scanText, "\n") {
						trimmed := strings.TrimSpace(line)
						if strings.HasPrefix(trimmed, "- Goal:") && firstUser == "" {
							if g := strings.TrimSpace(strings.TrimPrefix(trimmed, "- Goal:")); g != "" {
								firstUser = clipLine(g, 380)
							}
						}
					}
				} else {
					if firstUser == "" {
						firstUser = clipLine(clean, 380)
					}
					latestUser = clipLine(clean, 380)
				}
			}
			for _, line := range strings.Split(scanText, "\n") {
				trimmed := strings.TrimSpace(line)
				if len(trimmed) >= 12 && isConstraintLine(trimmed) {
					addUnique(seenConstraints, &constraints, clipLine(trimmed, 180), 10)
				}
			}
		case "assistant":
			if tcs, ok := m["tool_calls"].([]any); ok {
				for _, item := range tcs {
					tc, ok := item.(map[string]any)
					if !ok {
						continue
					}
					fn, _ := tc["function"].(map[string]any)
					if fn == nil {
						continue
					}
					name, _ := fn["name"].(string)
					argsStr := ""
					switch av := fn["arguments"].(type) {
					case string:
						argsStr = av
					default:
						if b, err := json.Marshal(av); err == nil {
							argsStr = string(b)
						}
					}
					scanPaths(argsStr)
					entry := fmt.Sprintf("%s(%s)", name, clipLine(argsStr, 90))
					addUnique(seenTools, &toolOutcomes, entry, 12)
				}
			}
			for _, line := range strings.Split(scanText, "\n") {
				trimmed := strings.TrimSpace(line)
				if len(trimmed) >= 12 && isConstraintLine(trimmed) {
					addUnique(seenConstraints, &constraints, clipLine(trimmed, 180), 10)
				}
			}
		case "tool":
			if strings.Contains(scanText, "[Archived verbatim to disk:") {
				addUnique(seenTools, &toolOutcomes, clipLine(scanText, 140), 12)
				continue
			}
			matchedOutcome := false
			for _, line := range strings.Split(scanText, "\n") {
				trimmed := strings.TrimSpace(line)
				if trimmed != "" && isOutcomeLine(trimmed) {
					addUnique(seenTools, &toolOutcomes, "tool: "+clipLine(trimmed, 140), 12)
					matchedOutcome = true
				}
			}
			if !matchedOutcome && strings.TrimSpace(scanText) != "" {
				addUnique(seenTools, &toolOutcomes, "tool: "+clipLine(scanText, 120), 12)
			}
		}
	}

	var b strings.Builder
	b.WriteString("[Context Compacted Summary] (Binding-State Seed)\n")
	fmt.Fprintf(&b, "session_id: %s\n", sessionID)
	fmt.Fprintf(&b, "archived_turns: %d\n", len(dropped))
	if len(allRefs) > 0 {
		fmt.Fprintf(&b, "archived_refs: %s\n", strings.Join(allRefs, ", "))
	}
	fmt.Fprintf(&b, "recall: call recall_archive(query=\"...\", ref=\"...\", session_id=%q) on qwen4-health MCP for 100%% verbatim lines.\n", sessionID)

	if firstUser != "" || latestUser != "" {
		b.WriteString("\n## Original Goal & Latest Directives\n")
		if firstUser != "" {
			fmt.Fprintf(&b, "- Goal: %s\n", firstUser)
		}
		if latestUser != "" && latestUser != firstUser {
			fmt.Fprintf(&b, "- Latest: %s\n", latestUser)
		}
	}
	if len(constraints) > 0 {
		b.WriteString("\n## Hard Constraints & Decisions\n")
		for _, c := range constraints {
			fmt.Fprintf(&b, "- %s\n", c)
		}
	}
	if len(paths) > 0 {
		b.WriteString("\n## Touched File Paths\n")
		b.WriteString("- " + strings.Join(paths, ", ") + "\n")
	}
	if len(toolOutcomes) > 0 {
		b.WriteString("\n## Tool Calls & Outcomes\n")
		for _, t := range toolOutcomes {
			fmt.Fprintf(&b, "- %s\n", t)
		}
	}

	out := b.String()
	if len(out) > maxDeterministicSeed {
		cut := maxDeterministicSeed - 16
		for cut > 0 && (out[cut]&0xC0) == 0x80 {
			cut--
		}
		out = out[:cut] + "\n[...truncated]"
	}
	return out
}

// ApplyRules mutates the /v1/chat/completions payload in place according to all Qwen4 Guard rules.
func (g *Guard) ApplyRules(ctx context.Context, body map[string]any) {
	g.applyRulesWithHeaders(ctx, nil, body, nil, nil)
}

func (g *Guard) applyRulesWithHeaders(ctx context.Context, headers http.Header, body map[string]any, onCompacting func(), meta *turnTelemetry) bool {
	model, _ := body["model"].(string)
	if meta != nil {
		meta.Model = model
	}
	if !IsQwen4Model(model) {
		if g.Stats != nil {
			g.Stats.RecordRequest(model, 0)
		}
		return false
	}

	compactAt := g.CompactAt
	if g.Stats != nil {
		compactAt = g.Stats.GetCompactAt()
	}

	tools := body["tools"]
	var messages []any
	var est int
	var loopBroken bool

	if rawMsgs, ok := body["messages"].([]any); ok {
		messages = rawMsgs
		sessionID := deriveSessionID(headers, messages)
		if meta != nil {
			meta.SessionID = sessionID
		}
		g.MaybeRestoreSlot(ctx, sessionID)

		var sysPrefix []any
		idx := 0
		if len(messages) > 0 {
			if m0, ok := messages[0].(map[string]any); ok && m0["role"] == "system" {
				sysPrefix = []any{m0}
				idx = 1
			}
		}
		nonSysCount := len(messages) - idx

		projectID := ""
		if g.Memory != nil && memory.Enabled() {
			projectID = memory.DetectProjectID(headers, messages)
		}

		// Restore persisted project memory on new sessions (<= 2 non-system messages),
		// appending at the end of the Turn 1 user message so messages[0] stays untouched.
		if projectID != "" && nonSysCount <= 2 {
			if rec, err := g.Memory.LoadFresh(projectID, memory.DefaultMaxAge); err == nil && rec != nil {
				messages = injectRestoredMemory(messages, rec.Summary)
				body["messages"] = messages
				if len(messages) > 0 {
					if m0, ok := messages[0].(map[string]any); ok && m0["role"] == "system" {
						sysPrefix = []any{m0}
						idx = 1
					}
				}
				nonSysCount = len(messages) - idx
			}
		}

		// Sticky Epoch Compaction: if an active epoch exists for sessionID and client history
		// exceeds epoch.CutIndex, splice [sysPrefix..., SeedMsg, AckMsg, messages[CutIndex:]...]
		// first so llama-server keeps 95-99% KV-cache hits across subsequent turns.
		splicedHeaderLen := 0
		splicedCutBase := 0
		if ep, hasEpoch := g.getEpoch(sessionID); hasEpoch {
			if len(rawMsgs) > ep.CutIndex {
				spliced := make([]any, 0, len(sysPrefix)+2+(len(messages)-ep.CutIndex))
				spliced = append(spliced, sysPrefix...)
				spliced = append(spliced, ep.SeedMsg, ep.AckMsg)
				spliced = append(spliced, messages[ep.CutIndex:]...)
				splicedHeaderLen = len(sysPrefix) + 2
				splicedCutBase = ep.CutIndex
				if meta != nil {
					meta.EpochCutIndex = ep.CutIndex
				}
				messages = spliced
				body["messages"] = messages
				idx = len(sysPrefix)
				nonSysCount = len(messages) - idx
			} else {
				// Client reset/truncated history below previous cut point; clear stale epoch.
				g.deleteEpoch(sessionID)
			}
		}

		// Run 3-strike loop detection after epoch splicing so compacted history does not trigger false streaks.
		messages, loopBroken = g.checkAndBreakLoop(messages)
		body["messages"] = messages
		nonSysCount = len(messages) - idx

		est = EstimateTokens(messages, tools)

		// Strictly append-only below CompactAt: only mask/compact once est >= compactAt.
		if est >= compactAt {
			// Stage A: Observation masking on historical tool outputs (>4000 chars, >2 turns old).
			nTrim, offloadedRefs := trimToolOutputsWithArchive(g.Archive, sessionID, messages)
			if nTrim > 0 {
				body["messages"] = messages
				est = EstimateTokens(messages, tools)
				if g.Stats != nil {
					g.Stats.IncToolTrims(nTrim, fmt.Sprintf("masked %d oversized tool output(s) to disk", nTrim))
				}
			}

			// Stage B: Deterministic Binding-State Seed only if still >= CompactAt after Stage A.
			if est >= compactAt && nonSysCount >= 6 {
				tCompact := time.Now()
				cutPos := len(messages) - 4
				middle := messages[idx:cutPos]
				tail := messages[cutPos:]
				if g.Archive != nil {
					if err := g.Archive.AppendTurns(sessionID, middle); err != nil {
						log.Printf("[guard] archive append error: %v", err)
					}
				}
				if onCompacting != nil {
					onCompacting()
				}
				droppedMsgs := make([]Message, 0, len(middle))
				for _, item := range middle {
					if m, ok := item.(map[string]any); ok {
						droppedMsgs = append(droppedMsgs, m)
					}
				}
				seedContent := buildDeterministicSeed(droppedMsgs, sessionID, offloadedRefs)
				if projectID != "" && g.Memory != nil && memory.Enabled() {
					if err := g.Memory.Save(projectID, seedContent); err != nil {
						log.Printf("[guard] project memory save error: %v", err)
					}
				}
				seedMsg := Message{"role": "user", "content": seedContent}
				ackMsg := Message{"role": "assistant", "content": "Understood. I have the Binding-State Seed and will continue from the latest messages, using recall_archive on qwen4-health MCP if verbatim earlier lines are needed."}
				newCutIndex := cutPos
				if splicedHeaderLen > 0 {
					newCutIndex = splicedCutBase + (cutPos - splicedHeaderLen)
				}
				g.setEpoch(sessionID, compactionEpoch{
					CutIndex: newCutIndex,
					SeedMsg:  seedMsg,
					AckMsg:   ackMsg,
				})
				compacted := make([]any, 0, len(sysPrefix)+2+len(tail))
				compacted = append(compacted, sysPrefix...)
				compacted = append(compacted, seedMsg, ackMsg)
				compacted = append(compacted, tail...)
				newEst := EstimateTokens(compacted, tools)
				compactMs := time.Since(tCompact).Milliseconds()
				log.Printf("[guard] compacted ~%d -> ~%d tokens (compact_ms=%d, cut=%d, session=%s)", est, newEst, compactMs, newCutIndex, sessionID)
				if g.Stats != nil {
					g.Stats.IncCompactions(fmt.Sprintf("compacted ~%d -> ~%d tokens (compact_ms=%d, session=%s)", est, newEst, compactMs, sessionID))
				}
				if meta != nil {
					meta.CompactionTriggered = true
					meta.CompactMs = compactMs
					meta.EpochCutIndex = newCutIndex
				}
				g.SaveSlotAsync(sessionID)
				messages = compacted
				body["messages"] = messages
				est = newEst
			}
		}
	} else {
		est = EstimateTokens(nil, tools)
	}
	if meta != nil {
		meta.PromptTokensEst = est
	}
	if g.Stats != nil {
		g.Stats.RecordRequest(model, est)
	}

	if re, ok := body["reasoning_effort"].(string); ok && re == "max" {
		body["reasoning_effort"] = "xhigh"
	}

	avail := g.ContextLimitFor(model) - est - 512
	if avail < 512 {
		avail = 512
	}
	for _, k := range []string{"max_tokens", "max_completion_tokens"} {
		if v, exists := body[k]; exists {
			if n, ok := asInt(v); ok {
				if n > avail {
					n = avail
				}
				body[k] = n
			}
		}
	}

	ctk, _ := body["chat_template_kwargs"].(map[string]any)
	thinkingOff := false
	if ctk != nil {
		if et, ok := ctk["enable_thinking"].(bool); ok && !et {
			thinkingOff = true
		}
	}
	if re, ok := body["reasoning_effort"].(string); ok && re == "none" {
		thinkingOff = true
	}
	if !thinkingOff {
		if ctk == nil {
			ctk = make(map[string]any)
			body["chat_template_kwargs"] = ctk
		}
		if v, exists := ctk["thinking_budget_tokens"]; !exists || v == nil {
			ctk["thinking_budget_tokens"] = 8196
		}
	}

	if len(messages) > 0 {
		if last, ok := messages[len(messages)-1].(map[string]any); ok && last["role"] == "tool" {
			if tempVal, exists := body["temperature"]; !exists || tempVal == nil {
				body["temperature"] = 0.2
			} else if tf, ok := tempVal.(float64); ok && tf >= 0.5 {
				body["temperature"] = 0.2
			}
			if _, exists := body["min_p"]; !exists {
				body["min_p"] = 0.05
			}
		}
	}
	return loopBroken
}

func injectRestoredMemory(messages []any, summary string) []any {
	const header = "[Restored Project Memory]"
	for _, item := range messages {
		if m, ok := item.(map[string]any); ok {
			if s, ok := m["content"].(string); ok && strings.Contains(s, header) {
				return messages
			}
		}
	}
	note := header + "\n" + summary
	// Never mutate messages[0] when it is a system prompt so llama-server's KV prefix cache stays intact.
	startIdx := 0
	if len(messages) > 0 {
		if m0, ok := messages[0].(map[string]any); ok && m0["role"] == "system" {
			startIdx = 1
		}
	}
	for i := startIdx; i < len(messages); i++ {
		if m, ok := messages[i].(map[string]any); ok && m["role"] == "user" {
			if s, ok := m["content"].(string); ok {
				cp := make(map[string]any, len(m))
				for k, v := range m {
					cp[k] = v
				}
				cp["content"] = s + "\n\n" + note
				out := make([]any, len(messages))
				copy(out, messages)
				out[i] = cp
				return out
			}
		}
	}
	return messages
}

type turnTelemetry struct {
	TraceID             string
	SessionID           string
	Model               string
	Stream              bool
	PromptTokensEst     int
	PromptTokensActual  int
	CompletionTokens    int
	TokensCached        int
	DecodeTPS           float64
	TTFTMs              float64
	CompactionTriggered bool
	CompactMs           int64
	EpochCutIndex       int
	StatusCode          int
	Aborted             bool
	ReqStart            time.Time
}

func newTraceID() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err == nil {
		return "tr_" + hex.EncodeToString(b[:])
	}
	sum := sha256.Sum256([]byte(fmt.Sprintf("%d", time.Now().UnixNano())))
	return "tr_" + hex.EncodeToString(sum[:8])
}

func (m *turnTelemetry) ingestPayload(payload []byte) (int, bool) {
	if m == nil || len(payload) == 0 || bytes.Equal(payload, []byte("[DONE]")) {
		return 0, false
	}
	var parsed struct {
		Choices []struct {
			Delta struct {
				Content          string `json:"content"`
				ReasoningContent string `json:"reasoning_content"`
				ToolCalls        []any  `json:"tool_calls"`
			} `json:"delta"`
		} `json:"choices"`
		Usage struct {
			PromptTokens        int `json:"prompt_tokens"`
			CompletionTokens    int `json:"completion_tokens"`
			PromptTokensDetails struct {
				CachedTokens int `json:"cached_tokens"`
			} `json:"prompt_tokens_details"`
		} `json:"usage"`
		Timings struct {
			CacheN             int     `json:"cache_n"`
			PromptN            int     `json:"prompt_n"`
			PredictedN         int     `json:"predicted_n"`
			PredictedPerSecond float64 `json:"predicted_per_second"`
			PromptMs           float64 `json:"prompt_ms"`
		} `json:"timings"`
	}
	if err := json.Unmarshal(payload, &parsed); err != nil {
		return 0, false
	}
	hasContent := false
	for _, ch := range parsed.Choices {
		if ch.Delta.Content != "" || ch.Delta.ReasoningContent != "" || len(ch.Delta.ToolCalls) > 0 {
			hasContent = true
			break
		}
	}
	if parsed.Usage.PromptTokens > 0 {
		m.PromptTokensActual = parsed.Usage.PromptTokens
	} else if parsed.Timings.CacheN+parsed.Timings.PromptN > 0 {
		m.PromptTokensActual = parsed.Timings.CacheN + parsed.Timings.PromptN
	}
	if parsed.Usage.PromptTokensDetails.CachedTokens > 0 {
		m.TokensCached = parsed.Usage.PromptTokensDetails.CachedTokens
	} else if parsed.Timings.CacheN > 0 {
		m.TokensCached = parsed.Timings.CacheN
	}
	if parsed.Usage.CompletionTokens > 0 {
		m.CompletionTokens = parsed.Usage.CompletionTokens
	} else if parsed.Timings.PredictedN > 0 {
		m.CompletionTokens = parsed.Timings.PredictedN
	}
	if parsed.Timings.PredictedPerSecond > 0 {
		m.DecodeTPS = parsed.Timings.PredictedPerSecond
	}
	if m.TTFTMs == 0 && parsed.Timings.PromptMs > 0 {
		m.TTFTMs = parsed.Timings.PromptMs
	}
	return m.PromptTokensActual, hasContent
}

func (g *Guard) recordTurnTelemetry(meta *turnTelemetry) {
	if g == nil || meta == nil {
		return
	}
	totalMs := float64(time.Since(meta.ReqStart).Microseconds()) / 1000.0
	kvRatio := 0.0
	if meta.PromptTokensActual > 0 && meta.TokensCached > 0 {
		kvRatio = float64(meta.TokensCached) / float64(meta.PromptTokensActual)
		if kvRatio > 1 {
			kvRatio = 1
		}
	}
	if g.Stats != nil && (meta.DecodeTPS > 0 || meta.TTFTMs > 0) {
		g.Stats.RecordPerf(meta.DecodeTPS, 0, meta.TTFTMs)
	}
	g.tracesMu.RLock()
	if g.Traces != nil {
		g.Traces.Record(telemetry.TraceRecord{
			Timestamp:           time.Now().UTC().Format(time.RFC3339Nano),
			TraceID:             meta.TraceID,
			SessionID:           meta.SessionID,
			Model:               meta.Model,
			Stream:              meta.Stream,
			PromptTokensEst:     meta.PromptTokensEst,
			PromptTokensActual:  meta.PromptTokensActual,
			CompletionTokens:    meta.CompletionTokens,
			TokensCached:        meta.TokensCached,
			KVHitRatio:          kvRatio,
			TTFTMs:              meta.TTFTMs,
			TotalMs:             totalMs,
			DecodeTPS:           meta.DecodeTPS,
			CompactionTriggered: meta.CompactionTriggered,
			CompactMs:           meta.CompactMs,
			EpochCutIndex:       meta.EpochCutIndex,
			StatusCode:          meta.StatusCode,
			Aborted:             meta.Aborted,
		})
	}
	g.tracesMu.RUnlock()
	if meta.SessionID != "" && IsQwen4Model(meta.Model) && meta.StatusCode == http.StatusOK && !meta.Aborted {
		g.ScheduleSlotSave(meta.SessionID)
	}
}

func (g *Guard) handleStreamingWithKeepalive(w http.ResponseWriter, r *http.Request, rawReq []byte, sseHeadersSent bool, meta *turnTelemetry) {
	var firstDataTime, firstContentTime time.Time
	contentChunks := 0
	defer func() {
		if meta == nil {
			return
		}
		if r.Context().Err() != nil {
			meta.Aborted = true
		}
		firstTok := firstContentTime
		if firstTok.IsZero() {
			firstTok = firstDataTime
		}
		if !firstTok.IsZero() && !meta.ReqStart.IsZero() {
			meta.TTFTMs = float64(firstTok.Sub(meta.ReqStart).Microseconds()) / 1000.0
			if meta.DecodeTPS == 0 {
				genS := time.Since(firstTok).Seconds()
				toks := meta.CompletionTokens
				if toks == 0 {
					toks = contentChunks
				}
				if genS > 0 && toks > 1 {
					meta.DecodeTPS = float64(toks-1) / genS
				}
			}
		}
		g.recordTurnTelemetry(meta)
	}()

	flusher, _ := w.(http.Flusher)
	if !sseHeadersSent {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")
		w.WriteHeader(http.StatusOK)
		if flusher != nil {
			flusher.Flush()
		}
	}

	upCtx, upCancel := context.WithCancel(r.Context())
	defer upCancel()

	target := strings.TrimRight(g.UpstreamURL.String(), "/") + r.URL.RequestURI()
	upReq, err := http.NewRequestWithContext(upCtx, http.MethodPost, target, bytes.NewReader(rawReq))
	if err != nil {
		if meta != nil {
			meta.StatusCode = http.StatusBadGateway
		}
		_, _ = fmt.Fprintf(w, "data: {\"error\":{\"message\":%q}}\n\n", err.Error())
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
		if flusher != nil {
			flusher.Flush()
		}
		return
	}
	copyHeaders(upReq.Header, r.Header)
	upReq.Header.Set("Content-Type", "application/json")

	type upResult struct {
		resp *http.Response
		err  error
	}
	respCh := make(chan upResult)
	done := make(chan struct{})
	defer close(done)

	client := g.StreamClient
	if client == nil {
		client = g.Client
	}
	go func() {
		resp, err := client.Do(upReq)
		select {
		case respCh <- upResult{resp: resp, err: err}:
		case <-done:
			if resp != nil && resp.Body != nil {
				_ = resp.Body.Close()
			}
		}
	}()

	interval := g.keepaliveInterval
	if interval <= 0 {
		interval = 10 * time.Second
	}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	var resp *http.Response
	for resp == nil {
		select {
		case <-r.Context().Done():
			if meta != nil {
				meta.Aborted = true
			}
			log.Printf("[guard] client disconnected -> aborted upstream")
			return
		case <-ticker.C:
			if _, err := w.Write([]byte(": keepalive\n\n")); err != nil {
				if meta != nil {
					meta.Aborted = true
				}
				log.Printf("[guard] client disconnected -> aborted upstream")
				return
			}
			if flusher != nil {
				flusher.Flush()
			}
		case res := <-respCh:
			if res.err != nil {
				if r.Context().Err() != nil {
					if meta != nil {
						meta.Aborted = true
					}
					log.Printf("[guard] client disconnected -> aborted upstream")
					return
				}
				if meta != nil {
					meta.StatusCode = http.StatusBadGateway
				}
				_, _ = fmt.Fprintf(w, "data: {\"error\":{\"message\":%q,\"type\":\"guard_error\"}}\n\n", res.err.Error())
				_, _ = w.Write([]byte("data: [DONE]\n\n"))
				if flusher != nil {
					flusher.Flush()
				}
				return
			}
			resp = res.resp
		}
	}

	stopWatch := context.AfterFunc(r.Context(), func() {
		_ = resp.Body.Close()
	})
	defer func() {
		stopWatch()
		_ = resp.Body.Close()
	}()

	if meta != nil {
		meta.StatusCode = resp.StatusCode
	}
	if resp.StatusCode != http.StatusOK {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		_, _ = fmt.Fprintf(w, "data: {\"error\":{\"message\":\"upstream HTTP %d: %s\"}}\n\n", resp.StatusCode, strings.TrimSpace(string(errBody)))
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
		if flusher != nil {
			flusher.Flush()
		}
		return
	}

	reader := bufio.NewReader(resp.Body)
	doneSent := false
	for {
		line, err := reader.ReadBytes('\n')
		if len(line) > 0 {
			if bytes.HasPrefix(line, []byte("data:")) {
				payload := bytes.TrimSpace(bytes.TrimPrefix(line, []byte("data:")))
				if bytes.Equal(payload, []byte("[DONE]")) {
					doneSent = true
				} else if len(payload) > 0 {
					if firstDataTime.IsZero() {
						firstDataTime = time.Now()
					}
					if meta != nil {
						pt, hasContent := meta.ingestPayload(payload)
						if hasContent {
							if firstContentTime.IsZero() {
								firstContentTime = time.Now()
								if g.Stats != nil {
									g.Stats.SetRequestPhase("generating", 0)
								}
							}
							contentChunks++
							if g.Stats != nil {
								liveTPS := meta.DecodeTPS
								if liveTPS == 0 {
									if genS := time.Since(firstContentTime).Seconds(); genS > 0.05 && contentChunks > 1 {
										liveTPS = float64(contentChunks-1) / genS
									}
								}
								if liveTPS > 0 {
									g.Stats.UpdateLiveTPS(liveTPS, 0)
								}
							}
						}
						if g.Stats != nil && pt > 0 {
							g.Stats.SetLastPromptTokens(pt)
						}
					} else if g.Stats != nil && bytes.Contains(payload, []byte(`"prompt_tokens"`)) {
						g.recordUsagePromptTokens(payload)
					}
				}
			}
			if _, werr := w.Write(line); werr != nil {
				if meta != nil {
					meta.Aborted = true
				}
				log.Printf("[guard] client disconnected -> aborted upstream")
				return
			}
			if flusher != nil {
				flusher.Flush()
			}
		}
		if err != nil {
			if r.Context().Err() != nil {
				if meta != nil {
					meta.Aborted = true
				}
				log.Printf("[guard] client disconnected -> aborted upstream")
			} else if !doneSent {
				_, _ = w.Write([]byte("data: [DONE]\n\n"))
				if flusher != nil {
					flusher.Flush()
				}
			}
			return
		}
	}
}

func (g *Guard) recordUsagePromptTokens(payload []byte) {
	if g.Stats == nil || len(payload) == 0 || bytes.Equal(payload, []byte("[DONE]")) {
		return
	}
	var parsed struct {
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(payload, &parsed); err == nil && parsed.Usage.PromptTokens > 0 {
		g.Stats.SetLastPromptTokens(parsed.Usage.PromptTokens)
	}
}

type statusRecorder struct {
	http.ResponseWriter
	status int
}

func (sr *statusRecorder) WriteHeader(code int) {
	sr.status = code
	sr.ResponseWriter.WriteHeader(code)
}

func (sr *statusRecorder) Write(b []byte) (int, error) {
	if sr.status == 0 {
		sr.status = http.StatusOK
	}
	return sr.ResponseWriter.Write(b)
}

func (sr *statusRecorder) Unwrap() http.ResponseWriter {
	return sr.ResponseWriter
}

func asInt(v any) (int, bool) {
	switch x := v.(type) {
	case float64:
		return int(x), true
	case int:
		return x, true
	case int64:
		return int(x), true
	default:
		return 0, false
	}
}
