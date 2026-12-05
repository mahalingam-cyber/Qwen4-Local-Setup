package guard

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"
)

const maxGuardEvents = 50

// GuardEvent represents a single recorded guard action or config change.
type GuardEvent struct {
	Timestamp time.Time `json:"timestamp"`
	Type      string    `json:"type"`
	Detail    string    `json:"detail"`
}

// Stats is a thread-safe runtime state and telemetry store for Guard.
type Stats struct {
	mu                sync.RWMutex
	startedAt         time.Time
	guardEnabled      bool
	activeModel       string
	compactAt         int
	lastPromptTokens  int
	totalRequests     uint64
	compactions       uint64
	toolTrims         uint64
	loopBreaks        uint64
	validationRetries uint64
	cloudEscalations  uint64
	events            []GuardEvent
}

// StatsSnapshot is a JSON-serializable point-in-time copy of Stats.
type StatsSnapshot struct {
	StartedAt         time.Time    `json:"started_at"`
	UptimeSeconds     int64        `json:"uptime_seconds"`
	GuardEnabled      bool         `json:"guard_enabled"`
	ActiveModel       string       `json:"active_model"`
	CompactAt         int          `json:"compact_at"`
	LastPromptTokens  int          `json:"last_prompt_tokens"`
	TotalRequests     uint64       `json:"total_requests"`
	Compactions       uint64       `json:"compactions"`
	ToolTrims         uint64       `json:"tool_trims"`
	LoopBreaks        uint64       `json:"loop_breaks"`
	ValidationRetries uint64       `json:"validation_retries"`
	CloudEscalations  uint64       `json:"cloud_escalations"`
	Events            []GuardEvent `json:"events"`
}

// NewStats initializes a thread-safe Stats store.
func NewStats(activeModel string, compactAt int) *Stats {
	if activeModel == "" {
		activeModel = "Qwen 4 - 35B"
	}
	return &Stats{
		startedAt:    time.Now(),
		guardEnabled: true,
		activeModel:  activeModel,
		compactAt:    clampCompactAt(compactAt),
		events:       make([]GuardEvent, 0, maxGuardEvents),
	}
}

func clampCompactAt(v int) int {
	if v < 16000 {
		return 16000
	}
	if v > 60000 {
		return 60000
	}
	return v
}

// IsGuardEnabled returns whether guard rules are active.
func (s *Stats) IsGuardEnabled() bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.guardEnabled
}

// GetCompactAt returns the current auto-compaction token threshold.
func (s *Stats) GetCompactAt() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.compactAt
}

// SetConfig updates guard_enabled and/or compact_at (clamped to 16000..60000).
func (s *Stats) SetConfig(guardEnabled *bool, compactAt *int) StatsSnapshot {
	s.mu.Lock()
	var details []string
	if guardEnabled != nil {
		s.guardEnabled = *guardEnabled
		details = append(details, "guard_enabled="+strconv.FormatBool(*guardEnabled))
	}
	if compactAt != nil {
		s.compactAt = clampCompactAt(*compactAt)
		details = append(details, "compact_at="+strconv.Itoa(s.compactAt))
	}
	if len(details) > 0 {
		s.appendEventLocked("config", strings.Join(details, ", "))
	}
	snap := s.snapshotLocked()
	s.mu.Unlock()
	return snap
}

// RecordEvent appends an event to the 50-entry ring buffer.
func (s *Stats) RecordEvent(typ, detail string) {
	s.mu.Lock()
	s.appendEventLocked(typ, detail)
	s.mu.Unlock()
}

func (s *Stats) appendEventLocked(typ, detail string) {
	ev := GuardEvent{
		Timestamp: time.Now(),
		Type:      typ,
		Detail:    detail,
	}
	if len(s.events) >= maxGuardEvents {
		copy(s.events, s.events[1:])
		s.events[len(s.events)-1] = ev
		return
	}
	s.events = append(s.events, ev)
}

// RecordRequest updates total request count, active model, and last prompt token estimate.
func (s *Stats) RecordRequest(model string, estTokens int) {
	s.mu.Lock()
	s.totalRequests++
	if model != "" {
		s.activeModel = model
	}
	if estTokens > 0 {
		s.lastPromptTokens = estTokens
	}
	s.mu.Unlock()
}

// IncToolTrims increments tool trim count and records an event.
func (s *Stats) IncToolTrims(n int, detail string) {
	if n <= 0 {
		return
	}
	s.mu.Lock()
	s.toolTrims += uint64(n)
	s.appendEventLocked("tool_trim", detail)
	s.mu.Unlock()
}

// IncCompactions increments compaction count and records an event.
func (s *Stats) IncCompactions(detail string) {
	s.mu.Lock()
	s.compactions++
	s.appendEventLocked("compaction", detail)
	s.mu.Unlock()
}

// IncLoopBreaks increments loop break count and records an event.
func (s *Stats) IncLoopBreaks(detail string) {
	s.mu.Lock()
	s.loopBreaks++
	s.appendEventLocked("loop_break", detail)
	s.mu.Unlock()
}

// IncValidationRetries increments validation retry count and records an event.
func (s *Stats) IncValidationRetries(detail string) {
	s.mu.Lock()
	s.validationRetries++
	s.appendEventLocked("validation_retry", detail)
	s.mu.Unlock()
}

// IncCloudEscalations increments cloud escalation count and records an event.
func (s *Stats) IncCloudEscalations(detail string) {
	s.mu.Lock()
	s.cloudEscalations++
	s.appendEventLocked("cloud_escalation", detail)
	s.mu.Unlock()
}

// Snapshot returns a thread-safe copy of Stats.
func (s *Stats) Snapshot() StatsSnapshot {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.snapshotLocked()
}

func (s *Stats) snapshotLocked() StatsSnapshot {
	evCopy := make([]GuardEvent, len(s.events))
	copy(evCopy, s.events)
	return StatsSnapshot{
		StartedAt:         s.startedAt,
		UptimeSeconds:     int64(time.Since(s.startedAt).Seconds()),
		GuardEnabled:      s.guardEnabled,
		ActiveModel:       s.activeModel,
		CompactAt:         s.compactAt,
		LastPromptTokens:  s.lastPromptTokens,
		TotalRequests:     s.totalRequests,
		Compactions:       s.compactions,
		ToolTrims:         s.toolTrims,
		LoopBreaks:        s.loopBreaks,
		ValidationRetries: s.validationRetries,
		CloudEscalations:  s.cloudEscalations,
		Events:            evCopy,
	}
}

// GPUStatus holds live nvidia-smi metrics for /api/guard/status.
type GPUStatus struct {
	Available  bool    `json:"available"`
	Name       string  `json:"name,omitempty"`
	VRAMUsed   int     `json:"vram_used_mib"`
	VRAMTotal  int     `json:"vram_total_mib"`
	UtilPct    int     `json:"gpu_util_pct"`
	TempC      float64 `json:"temp_c"`
	PowerW     float64 `json:"power_w"`
	SMClockMHz int     `json:"sm_clock_mhz"`
}

// MemoryStatus holds live /proc/meminfo metrics for /api/guard/status.
type MemoryStatus struct {
	MemAvailableMiB int `json:"mem_available_mib"`
	SwapUsedMiB     int `json:"swap_used_mib"`
}

// LlamaMetrics holds live tok/s metrics from upstream llama-server /metrics.
type LlamaMetrics struct {
	Available    bool    `json:"available"`
	PredictedTPS float64 `json:"predicted_tps"`
	PromptTPS    float64 `json:"prompt_tps"`
}

// StatusResponse is the JSON payload returned by GET /api/guard/status.
type StatusResponse struct {
	Guard   StatsSnapshot `json:"guard"`
	GPU     GPUStatus     `json:"gpu"`
	Memory  MemoryStatus  `json:"memory"`
	Metrics LlamaMetrics  `json:"metrics"`
}

func queryGPUStatus(ctx context.Context) GPUStatus {
	qctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	out, err := exec.CommandContext(
		qctx,
		"nvidia-smi",
		"--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,clocks.sm",
		"--format=csv,noheader,nounits",
	).Output()
	if err != nil {
		return GPUStatus{Available: false}
	}
	line := strings.Split(strings.TrimSpace(string(out)), "\n")[0]
	parts := strings.Split(line, ",")
	if len(parts) < 7 {
		return GPUStatus{Available: false}
	}
	atoi := func(s string) int {
		v, _ := strconv.Atoi(strings.TrimSpace(s))
		return v
	}
	atof := func(s string) float64 {
		v, _ := strconv.ParseFloat(strings.TrimSpace(s), 64)
		return v
	}
	return GPUStatus{
		Available:  true,
		Name:       strings.TrimSpace(parts[0]),
		VRAMUsed:   atoi(parts[1]),
		VRAMTotal:  atoi(parts[2]),
		UtilPct:    atoi(parts[3]),
		TempC:      atof(parts[4]),
		PowerW:     atof(parts[5]),
		SMClockMHz: atoi(parts[6]),
	}
}

func readMemoryStatus() MemoryStatus {
	data, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return MemoryStatus{}
	}
	var avail, swapTotal, swapFree int
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		val, _ := strconv.Atoi(fields[1])
		switch fields[0] {
		case "MemAvailable:":
			avail = val / 1024
		case "SwapTotal:":
			swapTotal = val / 1024
		case "SwapFree:":
			swapFree = val / 1024
		}
	}
	return MemoryStatus{
		MemAvailableMiB: avail,
		SwapUsedMiB:     swapTotal - swapFree,
	}
}

func (g *Guard) queryLlamaMetrics(ctx context.Context) LlamaMetrics {
	mctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	target := strings.TrimRight(g.UpstreamURL.String(), "/") + "/metrics"
	req, err := http.NewRequestWithContext(mctx, http.MethodGet, target, nil)
	if err != nil {
		return LlamaMetrics{Available: false}
	}
	resp, err := g.Client.Do(req)
	if err != nil {
		return LlamaMetrics{Available: false}
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return LlamaMetrics{Available: false}
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 512*1024))
	if err != nil {
		return LlamaMetrics{Available: false}
	}
	text := string(body)
	return LlamaMetrics{
		Available:    true,
		PredictedTPS: parsePromValue(text, "llamacpp:predicted_tokens_seconds"),
		PromptTPS:    parsePromValue(text, "llamacpp:prompt_tokens_seconds"),
	}
}

func parsePromValue(text, prefix string) float64 {
	for _, line := range strings.Split(text, "\n") {
		if strings.HasPrefix(line, "#") || !strings.HasPrefix(line, prefix) {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) >= 2 {
			if v, err := strconv.ParseFloat(fields[len(fields)-1], 64); err == nil {
				return v
			}
		}
	}
	return 0
}

func (g *Guard) handleStatus(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	res := StatusResponse{
		Guard:   g.Stats.Snapshot(),
		GPU:     queryGPUStatus(r.Context()),
		Memory:  readMemoryStatus(),
		Metrics: g.queryLlamaMetrics(r.Context()),
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(res)
}

func (g *Guard) handleConfig(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req struct {
		GuardEnabled *bool `json:"guard_enabled"`
		CompactAt    *int  `json:"compact_at"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 64*1024)).Decode(&req); err != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(map[string]any{"error": "invalid JSON body"})
		return
	}
	snap := g.Stats.SetConfig(req.GuardEnabled, req.CompactAt)
	g.CompactAt = snap.CompactAt
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(snap)
}
