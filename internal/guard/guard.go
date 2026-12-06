package guard

import (
	"bufio"
	"bytes"
	"context"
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
	UpstreamURL *url.URL
	CtxLimit    int
	CompactAt   int
	Client            *http.Client
	StreamClient      *http.Client
	Proxy             *httputil.ReverseProxy
	Stats             *Stats
	Memory            *memory.Store
	Archive           *archive.Store
	Cloud             CloudConfig
	CodeIndexMCPURL   string
	LoopbackOnly      bool
	mcpHubClient      *http.Client
	mcpCacheMu        sync.Mutex
	mcpCachedTools    []map[string]any
	mcpCacheExpiry    time.Time
	keepaliveInterval time.Duration

	loopMu      sync.Mutex
	loopHistory map[string][]string
	loopOrder   []string

	epochMu    sync.Mutex
	epochCache map[string]compactionEpoch
	epochOrder []string
}

// Close releases background resources held by Guard (such as the 1 Hz telemetry sampler).
func (g *Guard) Close() {
	if g != nil && g.Stats != nil {
		g.Stats.Stop()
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
	g := &Guard{
		UpstreamURL:       u,
		CtxLimit:          ctxLimit,
		CompactAt:         compactAt,
		Client:            client,
		StreamClient:      streamClient,
		Stats:             NewStats("Qwen 4 - 35B", compactAt),
		Memory:            memory.NewStore(""),
		Archive:           archive.NewStore(""),
		Cloud:             CloudConfigFromEnv(),
		CodeIndexMCPURL:   codeIndexURL,
		LoopbackOnly:      true,
		mcpHubClient:      mcpHubClient,
		keepaliveInterval: 10 * time.Second,
		loopHistory:       make(map[string][]string),
		epochCache:        make(map[string]compactionEpoch),
	}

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
	case "/api/guard/config", "/api/guard/test-ping", "/mcp", "/v1/chat/completions":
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
	case r.URL.Path == "/api/guard/config":
		g.handleConfig(w, r)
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
		if len(raw) > 0 {
			if err := json.Unmarshal(raw, &body); err == nil && body != nil {
				if reqModel, _ := body["model"].(string); strings.EqualFold(strings.TrimSpace(reqModel), "cloud-escalate") {
					g.handleCloudEscalate(w, r, body)
					return
				}
				if s, ok := body["stream"].(bool); ok && s {
					isStream = true
				}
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
					loopBroken := g.applyRulesWithHeaders(r.Context(), r.Header, body, onCompacting)
					if loopBroken && g.Cloud.Enabled() && g.Cloud.OnLoop && !sseHeadersSent {
						g.handleCloudEscalate(w, r, body)
						return
					}
					if updated, err := json.Marshal(body); err == nil {
						raw = updated
					}
				} else if g.Stats != nil {
					model, _ := body["model"].(string)
					g.Stats.RecordRequest(model, 0)
				}
			}
			if isStream {
				g.handleStreamingWithKeepalive(w, r, raw, sseHeadersSent)
				return
			}
			if guardActive && SelfHealEnabled() && body != nil {
				g.handleNonStreamingWithSelfHeal(w, r, body, raw)
				return
			}
			r.Body = io.NopCloser(bytes.NewReader(raw))
			r.ContentLength = int64(len(raw))
			r.Header.Set("Content-Length", fmt.Sprintf("%d", len(raw)))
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
	g.applyRulesWithHeaders(ctx, nil, body, nil)
}

func (g *Guard) applyRulesWithHeaders(_ context.Context, headers http.Header, body map[string]any, onCompacting func()) bool {
	model, _ := body["model"].(string)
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
				messages = compacted
				body["messages"] = messages
				est = newEst
			}
		}
	} else {
		est = EstimateTokens(nil, tools)
	}
	if g.Stats != nil {
		g.Stats.RecordRequest(model, est)
	}

	if re, ok := body["reasoning_effort"].(string); ok && re == "max" {
		body["reasoning_effort"] = "xhigh"
	}

	avail := g.CtxLimit - est - 512
	if avail < 512 {
		avail = 512
	}
	for _, k := range []string{"max_tokens", "max_completion_tokens"} {
		if v, exists := body[k]; exists {
			if n, ok := asInt(v); ok {
				if n > avail {
					n = avail
				}
				if n < 512 {
					n = 512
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
		var budget int
		switch {
		case est < 25000:
			budget = 8196
		case est <= 45000:
			budget = 4096
		default:
			budget = 2048
		}
		if ctk == nil {
			ctk = make(map[string]any)
			body["chat_template_kwargs"] = ctk
		}
		ctk["thinking_budget_tokens"] = budget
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

func (g *Guard) handleStreamingWithKeepalive(w http.ResponseWriter, r *http.Request, rawReq []byte, sseHeadersSent bool) {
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
		_, _ = fmt.Fprintf(w, "data: {\"error\":{\"message\":%q}}\n\n", err.Error())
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
			log.Printf("[guard] client disconnected -> aborted upstream")
			return
		case <-ticker.C:
			if _, err := w.Write([]byte(": keepalive\n\n")); err != nil {
				log.Printf("[guard] client disconnected -> aborted upstream")
				return
			}
			if flusher != nil {
				flusher.Flush()
			}
		case res := <-respCh:
			if res.err != nil {
				if r.Context().Err() != nil {
					log.Printf("[guard] client disconnected -> aborted upstream")
					return
				}
				_, _ = fmt.Fprintf(w, "data: {\"error\":{\"message\":%q,\"type\":\"guard_error\"}}\n\n", res.err.Error())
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

	if resp.StatusCode != http.StatusOK {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		_, _ = fmt.Fprintf(w, "data: {\"error\":{\"message\":\"upstream HTTP %d: %s\"}}\n\n", resp.StatusCode, strings.TrimSpace(string(errBody)))
		if flusher != nil {
			flusher.Flush()
		}
		return
	}

	reader := bufio.NewReader(resp.Body)
	for {
		line, err := reader.ReadBytes('\n')
		if len(line) > 0 {
			if g.Stats != nil && bytes.HasPrefix(line, []byte("data:")) && bytes.Contains(line, []byte(`"prompt_tokens"`)) {
				g.recordUsagePromptTokens(bytes.TrimSpace(bytes.TrimPrefix(line, []byte("data:"))))
			}
			if _, werr := w.Write(line); werr != nil {
				log.Printf("[guard] client disconnected -> aborted upstream")
				return
			}
			if flusher != nil {
				flusher.Flush()
			}
		}
		if err != nil {
			if r.Context().Err() != nil {
				log.Printf("[guard] client disconnected -> aborted upstream")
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
