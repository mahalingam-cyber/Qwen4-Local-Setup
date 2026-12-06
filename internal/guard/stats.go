package guard

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
	"github.com/qwen4-local/qwen4ctl/internal/telemetry"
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
	lastDecodeTPS     float64
	peakDecodeTPS     float64
	lastPromptTPS     float64
	lastTTFTMs        float64
	events            []GuardEvent

	prevPredTotal         float64
	prevPredSecTotal      float64
	prevPromptTotal       float64
	prevPromptSecTotal    float64
	lastIntervalPredTPS   float64
	lastIntervalPromptTPS float64
	childPort             int

	teleMu       sync.RWMutex
	gpu          GPUStatus
	memory       MemoryStatus
	cpu          CPUStatus
	prevCPUTotal uint64
	prevCPUIdle  uint64
	prevPerCore  map[int]cpuSample
	stopOnce     sync.Once
	stopCh       chan struct{}
}

// StatsSnapshot is a JSON-serializable point-in-time copy of Stats.
type StatsSnapshot struct {
	StartedAt         time.Time    `json:"started_at"`
	UptimeSeconds     int64        `json:"uptime_seconds"`
	GuardEnabled      bool         `json:"guard_enabled"`
	ActiveModel       string       `json:"active_model"`
	CompactAt         int          `json:"compact_at"`
	Ctx               int          `json:"ctx"`
	LastPromptTokens  int          `json:"last_prompt_tokens"`
	TotalRequests     uint64       `json:"total_requests"`
	Compactions       uint64       `json:"compactions"`
	ToolTrims         uint64       `json:"tool_trims"`
	LoopBreaks        uint64       `json:"loop_breaks"`
	ValidationRetries uint64       `json:"validation_retries"`
	CloudEscalations  uint64       `json:"cloud_escalations"`
	LastDecodeTPS     float64      `json:"last_decode_tps"`
	PeakDecodeTPS     float64      `json:"peak_decode_tps"`
	LastPromptTPS     float64      `json:"last_prompt_tps"`
	LastTTFTMs        float64      `json:"last_ttft_ms"`
	Events            []GuardEvent `json:"events"`
}

// NewStats initializes a thread-safe Stats store and starts the 1 Hz telemetry sampler.
func NewStats(activeModel string, compactAt int) *Stats {
	if activeModel == "" {
		activeModel = "Qwen 4 - 35B"
	}
	s := &Stats{
		startedAt:    time.Now(),
		guardEnabled: true,
		activeModel:  activeModel,
		compactAt:    clampCompactAt(compactAt),
		events:       make([]GuardEvent, 0, maxGuardEvents),
		prevPerCore:  make(map[int]cpuSample),
		stopCh:       make(chan struct{}),
	}
	s.sampleTelemetry(context.Background())
	go s.runTelemetrySampler()
	return s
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

// SetCompactAt clamps and updates the auto-compaction token threshold.
func (s *Stats) SetCompactAt(v int) int {
	s.mu.Lock()
	s.compactAt = clampCompactAt(v)
	res := s.compactAt
	s.mu.Unlock()
	return res
}

// SetLastPromptTokens updates lastPromptTokens from upstream usage.prompt_tokens when available.
func (s *Stats) SetLastPromptTokens(tokens int) {
	if tokens <= 0 {
		return
	}
	s.mu.Lock()
	s.lastPromptTokens = tokens
	s.mu.Unlock()
}

// GetActiveModel returns the current active model name.
func (s *Stats) GetActiveModel() string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.activeModel
}

// SetChildPort caches the active loaded child llama-server port.
func (s *Stats) SetChildPort(port int) {
	if s == nil || port <= 0 {
		return
	}
	s.mu.Lock()
	s.childPort = port
	s.mu.Unlock()
}

// GetChildPort returns the last observed loaded child llama-server port.
func (s *Stats) GetChildPort() int {
	if s == nil {
		return 0
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.childPort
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

// RecordPerf updates last/peak decode TPS, last prompt TPS, and last TTFT ms.
func (s *Stats) RecordPerf(decodeTPS, promptTPS, ttftMs float64) {
	s.mu.Lock()
	if decodeTPS > 0 {
		s.lastDecodeTPS = decodeTPS
		if decodeTPS > s.peakDecodeTPS {
			s.peakDecodeTPS = decodeTPS
		}
	}
	if promptTPS > 0 {
		s.lastPromptTPS = promptTPS
	}
	if ttftMs > 0 {
		s.lastTTFTMs = ttftMs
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
		LastDecodeTPS:     s.lastDecodeTPS,
		PeakDecodeTPS:     s.peakDecodeTPS,
		LastPromptTPS:     s.lastPromptTPS,
		LastTTFTMs:        s.lastTTFTMs,
		Events:            evCopy,
	}
}

// GPUStatus holds live nvidia-smi metrics for /api/guard/status.
type GPUStatus struct {
	Available   bool    `json:"available"`
	Name        string  `json:"name,omitempty"`
	VRAMUsed    int     `json:"vram_used_mib"`
	VRAMTotal   int     `json:"vram_total_mib"`
	UtilPct     int     `json:"gpu_util_pct"`
	TempC       float64 `json:"temp_c"`
	PowerW      float64 `json:"power_w"`
	PowerLimitW float64 `json:"power_limit_w"`
	SMClockMHz  int     `json:"sm_clock_mhz"`
	PState      string  `json:"pstate,omitempty"`
}

// MemoryStatus holds live /proc/meminfo and vm.swappiness metrics for /api/guard/status.
type MemoryStatus struct {
	MemTotalMiB     int `json:"mem_total_mib"`
	MemUsedMiB      int `json:"mem_used_mib"`
	MemAvailableMiB int `json:"mem_available_mib"`
	SwapTotalMiB    int `json:"swap_total_mib"`
	SwapUsedMiB     int `json:"swap_used_mib"`
	Swappiness      int `json:"swappiness"`
}

// CPUStatus holds live CPU utilization, per-core loads, governor, core count, and thread mask.
type CPUStatus struct {
	CPUPercent  float64   `json:"cpu_percent"`
	PerCoreCPU  []float64 `json:"per_core_cpu"`
	CPUGovernor string    `json:"cpu_governor"`
	CPUCores    int       `json:"cpu_cores"`
	ThreadMask  string    `json:"thread_mask,omitempty"`
}

// ModelStatus represents a router model's load state from upstream /v1/models.
type ModelStatus struct {
	ID     string `json:"id"`
	Status string `json:"status"`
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
	CPU     CPUStatus     `json:"cpu"`
	Metrics LlamaMetrics  `json:"metrics"`
	Models  []ModelStatus `json:"models"`
}

func queryGPUStatus(ctx context.Context) GPUStatus {
	qctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	out, err := exec.CommandContext(
		qctx,
		"nvidia-smi",
		"--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,clocks.sm,pstate,power.limit",
		"--format=csv,noheader,nounits",
	).Output()
	if err != nil {
		return GPUStatus{Available: false}
	}
	line := strings.Split(strings.TrimSpace(string(out)), "\n")[0]
	parts := strings.Split(line, ",")
	if len(parts) < 9 {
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
		Available:   true,
		Name:        strings.TrimSpace(parts[0]),
		VRAMUsed:    atoi(parts[1]),
		VRAMTotal:   atoi(parts[2]),
		UtilPct:     atoi(parts[3]),
		TempC:       atof(parts[4]),
		PowerW:      atof(parts[5]),
		SMClockMHz:  atoi(parts[6]),
		PState:      strings.TrimSpace(parts[7]),
		PowerLimitW: atof(parts[8]),
	}
}

func readMemoryStatus() MemoryStatus {
	data, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return MemoryStatus{Swappiness: -1}
	}
	var total, avail, swapTotal, swapFree int
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		val, _ := strconv.Atoi(fields[1])
		switch fields[0] {
		case "MemTotal:":
			total = val / 1024
		case "MemAvailable:":
			avail = val / 1024
		case "SwapTotal:":
			swapTotal = val / 1024
		case "SwapFree:":
			swapFree = val / 1024
		}
	}
	used := total - avail
	if used < 0 {
		used = 0
	}
	swappiness := -1
	if b, err := os.ReadFile("/proc/sys/vm/swappiness"); err == nil {
		if v, err := strconv.Atoi(strings.TrimSpace(string(b))); err == nil {
			swappiness = v
		}
	}
	return MemoryStatus{
		MemTotalMiB:     total,
		MemUsedMiB:      used,
		MemAvailableMiB: avail,
		SwapTotalMiB:    swapTotal,
		SwapUsedMiB:     swapTotal - swapFree,
		Swappiness:      swappiness,
	}
}

type cpuSample struct {
	total uint64
	idle  uint64
}

var (
	cachedCPUMask string
	maskOnce      sync.Once
)

func detectThreadMaskOnce() string {
	maskOnce.Do(func() {
		out, err := exec.Command("lscpu", "-e=CPU,CORE").Output()
		if err != nil {
			return
		}
		coreToCPU := make(map[int]int)
		for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
			fields := strings.Fields(line)
			if len(fields) < 2 {
				continue
			}
			cpu, e1 := strconv.Atoi(fields[0])
			core, e2 := strconv.Atoi(fields[1])
			if e1 == nil && e2 == nil {
				if prev, ok := coreToCPU[core]; !ok || cpu < prev {
					coreToCPU[core] = cpu
				}
			}
		}
		var mask uint64
		for _, c := range coreToCPU {
			if c >= 0 && c < 64 {
				mask |= 1 << uint(c)
			}
		}
		if mask > 0 {
			cachedCPUMask = fmt.Sprintf("0x%x (%d phys)", mask, len(coreToCPU))
		}
	})
	return cachedCPUMask
}

func (s *Stats) sampleTelemetry(ctx context.Context) {
	gpu := queryGPUStatus(ctx)
	mem := readMemoryStatus()
	cpu := s.readCPUStatus()
	s.teleMu.Lock()
	s.gpu = gpu
	s.memory = mem
	s.cpu = cpu
	s.teleMu.Unlock()
}

func (s *Stats) runTelemetrySampler() {
	ticker := time.NewTicker(1 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-s.stopCh:
			return
		case <-ticker.C:
			s.sampleTelemetry(context.Background())
		}
	}
}

// Stop halts the background 1 Hz telemetry sampler.
func (s *Stats) Stop() {
	if s == nil {
		return
	}
	s.stopOnce.Do(func() {
		close(s.stopCh)
	})
}

// TelemetrySnapshot returns the latest cached GPU, memory, and CPU telemetry.
func (s *Stats) TelemetrySnapshot() (GPUStatus, MemoryStatus, CPUStatus) {
	s.teleMu.RLock()
	defer s.teleMu.RUnlock()
	perCore := make([]float64, len(s.cpu.PerCoreCPU))
	copy(perCore, s.cpu.PerCoreCPU)
	cpuCopy := s.cpu
	cpuCopy.PerCoreCPU = perCore
	return s.gpu, s.memory, cpuCopy
}

func (s *Stats) readCPUStatus() CPUStatus {
	gov := "unknown"
	if b, err := os.ReadFile("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"); err == nil {
		gov = strings.TrimSpace(string(b))
	}
	var pct float64
	var perCore []float64
	if b, err := os.ReadFile("/proc/stat"); err == nil {
		lines := strings.Split(string(b), "\n")
		for _, line := range lines {
			fields := strings.Fields(line)
			if len(fields) < 5 || !strings.HasPrefix(fields[0], "cpu") {
				continue
			}
			var total, idle uint64
			for i := 1; i < len(fields); i++ {
				v, _ := strconv.ParseUint(fields[i], 10, 64)
				total += v
				if i == 4 || i == 5 {
					idle += v
				}
			}
			if fields[0] == "cpu" {
				if s.prevCPUTotal > 0 && total > s.prevCPUTotal {
					dt := float64(total - s.prevCPUTotal)
					di := float64(idle - s.prevCPUIdle)
					pct = clampPct(((dt - di) / dt) * 100.0)
				}
				s.prevCPUTotal = total
				s.prevCPUIdle = idle
			} else if coreIdx, err := strconv.Atoi(strings.TrimPrefix(fields[0], "cpu")); err == nil && coreIdx >= 0 {
				var corePct float64
				if prev, ok := s.prevPerCore[coreIdx]; ok && total > prev.total {
					dt := float64(total - prev.total)
					di := float64(idle - prev.idle)
					corePct = clampPct(((dt - di) / dt) * 100.0)
				}
				s.prevPerCore[coreIdx] = cpuSample{total: total, idle: idle}
				for len(perCore) <= coreIdx {
					perCore = append(perCore, 0)
				}
				perCore[coreIdx] = corePct
			}
		}
	}
	return CPUStatus{
		CPUPercent:  pct,
		PerCoreCPU:  perCore,
		CPUGovernor: gov,
		CPUCores:    runtime.NumCPU(),
		ThreadMask:  detectThreadMaskOnce(),
	}
}

func clampPct(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 100 {
		return 100
	}
	return v
}

func (g *Guard) queryLlamaMetrics(ctx context.Context, childPort int) LlamaMetrics {
	if childPort > 0 {
		host := g.UpstreamURL.Hostname()
		if host == "" {
			host = "127.0.0.1"
		}
		scheme := g.UpstreamURL.Scheme
		if scheme == "" {
			scheme = "http"
		}
		childTarget := fmt.Sprintf("%s://%s:%d/metrics", scheme, host, childPort)
		if lm := g.fetchLlamaMetrics(ctx, childTarget); lm.Available {
			return lm
		}
	}
	upstreamTarget := strings.TrimRight(g.UpstreamURL.String(), "/") + "/metrics"
	return g.fetchLlamaMetrics(ctx, upstreamTarget)
}

func (g *Guard) fetchLlamaMetrics(ctx context.Context, target string) LlamaMetrics {
	mctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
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
	rawPredTPS := parsePromValue(text, "llamacpp:predicted_tokens_seconds")
	rawPromptTPS := parsePromValue(text, "llamacpp:prompt_tokens_seconds")
	predTotal := parsePromValue(text, "llamacpp:tokens_predicted_total")
	predSecTotal := parsePromValue(text, "llamacpp:tokens_predicted_seconds_total")
	promptTotal := parsePromValue(text, "llamacpp:prompt_tokens_total")
	promptSecTotal := parsePromValue(text, "llamacpp:prompt_tokens_seconds_total")

	predTPS, promptTPS := g.Stats.DeriveTPS(rawPredTPS, rawPromptTPS, predTotal, predSecTotal, promptTotal, promptSecTotal)
	lm := LlamaMetrics{
		Available:    true,
		PredictedTPS: predTPS,
		PromptTPS:    promptTPS,
	}
	if g.Stats != nil && (lm.PredictedTPS > 0 || lm.PromptTPS > 0) {
		g.Stats.RecordPerf(lm.PredictedTPS, lm.PromptTPS, 0)
	}
	return lm
}

// DeriveTPS falls back to cumulative and per-interval delta TPS when instant gauges are 0.
func (s *Stats) DeriveTPS(predTPS, promptTPS, predTotal, predSecTotal, promptTotal, promptSecTotal float64) (float64, float64) {
	if s == nil {
		if predTPS == 0 && predTotal > 0 && predSecTotal > 0 {
			predTPS = predTotal / predSecTotal
		}
		if promptTPS == 0 && promptTotal > 0 && promptSecTotal > 0 {
			promptTPS = promptTotal / promptSecTotal
		}
		return predTPS, promptTPS
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	if predTotal < s.prevPredTotal || predSecTotal < s.prevPredSecTotal {
		s.prevPredTotal = 0
		s.prevPredSecTotal = 0
		s.lastIntervalPredTPS = 0
	}
	if predTotal > s.prevPredTotal && predSecTotal > s.prevPredSecTotal {
		dt := predTotal - s.prevPredTotal
		ds := predSecTotal - s.prevPredSecTotal
		if ds > 0 {
			s.lastIntervalPredTPS = dt / ds
		}
		s.prevPredTotal = predTotal
		s.prevPredSecTotal = predSecTotal
	}

	if promptTotal < s.prevPromptTotal || promptSecTotal < s.prevPromptSecTotal {
		s.prevPromptTotal = 0
		s.prevPromptSecTotal = 0
		s.lastIntervalPromptTPS = 0
	}
	if promptTotal > s.prevPromptTotal && promptSecTotal > s.prevPromptSecTotal {
		dt := promptTotal - s.prevPromptTotal
		ds := promptSecTotal - s.prevPromptSecTotal
		if ds > 0 {
			s.lastIntervalPromptTPS = dt / ds
		}
		s.prevPromptTotal = promptTotal
		s.prevPromptSecTotal = promptSecTotal
	}

	if predTPS == 0 {
		if s.lastIntervalPredTPS > 0 {
			predTPS = s.lastIntervalPredTPS
		} else if predTotal > 0 && predSecTotal > 0 {
			predTPS = predTotal / predSecTotal
		}
	}
	if promptTPS == 0 {
		if s.lastIntervalPromptTPS > 0 {
			promptTPS = s.lastIntervalPromptTPS
		} else if promptTotal > 0 && promptSecTotal > 0 {
			promptTPS = promptTotal / promptSecTotal
		}
	}
	return predTPS, promptTPS
}

func extractChildPort(args []string) int {
	for i := 0; i < len(args); i++ {
		if args[i] == "--port" && i+1 < len(args) {
			if p, err := strconv.Atoi(strings.TrimSpace(args[i+1])); err == nil && p > 0 && p <= 65535 {
				return p
			}
		} else if strings.HasPrefix(args[i], "--port=") {
			if p, err := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(args[i], "--port="))); err == nil && p > 0 && p <= 65535 {
				return p
			}
		}
	}
	return 0
}

func (g *Guard) queryRouterModels(ctx context.Context) ([]ModelStatus, int) {
	mctx, cancel := context.WithTimeout(ctx, 500*time.Millisecond)
	defer cancel()
	target := strings.TrimRight(g.UpstreamURL.String(), "/") + "/v1/models"
	req, err := http.NewRequestWithContext(mctx, http.MethodGet, target, nil)
	if err != nil {
		return nil, 0
	}
	resp, err := g.Client.Do(req)
	if err != nil {
		return nil, 0
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, 0
	}
	var payload struct {
		Data []struct {
			ID     string `json:"id"`
			Status struct {
				Value string   `json:"value"`
				Args  []string `json:"args"`
			} `json:"status"`
		} `json:"data"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 256*1024)).Decode(&payload); err != nil {
		return nil, 0
	}
	out := make([]ModelStatus, 0, len(payload.Data))
	childPort := 0
	for _, m := range payload.Data {
		st := m.Status.Value
		if st == "" {
			st = "loaded"
		}
		out = append(out, ModelStatus{ID: m.ID, Status: st})
		if st == "loaded" && childPort == 0 {
			if p := extractChildPort(m.Status.Args); p > 0 {
				childPort = p
			}
		}
	}
	if childPort > 0 && g.Stats != nil {
		g.Stats.SetChildPort(childPort)
	}
	return out, childPort
}

func parsePromValue(text, metric string) float64 {
	for _, line := range strings.Split(text, "\n") {
		if strings.HasPrefix(line, "#") || !strings.HasPrefix(line, metric) {
			continue
		}
		if len(line) > len(metric) {
			next := line[len(metric)]
			if next != ' ' && next != '\t' && next != '{' {
				continue
			}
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

func (g *Guard) buildStatusResponse(ctx context.Context) StatusResponse {
	var snap StatsSnapshot
	var gpu GPUStatus
	var mem MemoryStatus
	var cpu CPUStatus
	if g.Stats != nil {
		snap = g.Stats.Snapshot()
		gpu, mem, cpu = g.Stats.TelemetrySnapshot()
	}
	snap.Ctx = g.CtxLimit
	models, childPort := g.queryRouterModels(ctx)
	lm := g.queryLlamaMetrics(ctx, childPort)
	return StatusResponse{
		Guard:   snap,
		GPU:     gpu,
		Memory:  mem,
		CPU:     cpu,
		Metrics: lm,
		Models:  models,
	}
}

func (g *Guard) handleStatus(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	res := g.buildStatusResponse(r.Context())
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(res)
}

func (g *Guard) handleStream(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	flusher, ok := w.(http.Flusher)

	send := func() bool {
		raw, err := json.Marshal(g.buildStatusResponse(r.Context()))
		if err != nil {
			return false
		}
		if _, err := fmt.Fprintf(w, "data: %s\n\n", raw); err != nil {
			return false
		}
		if ok {
			flusher.Flush()
		}
		return true
	}

	if !send() {
		return
	}
	ticker := time.NewTicker(1 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-r.Context().Done():
			return
		case <-ticker.C:
			if !send() {
				return
			}
		}
	}
}

func (g *Guard) handleLogs(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	n := 100
	if q := strings.TrimSpace(r.URL.Query().Get("lines")); q != "" {
		if v, err := strconv.Atoi(q); err == nil {
			if v < 1 {
				v = 1
			}
			if v > 500 {
				v = 500
			}
			n = v
		}
	}

	var lines []string
	lctx, cancel := context.WithTimeout(r.Context(), 1500*time.Millisecond)
	defer cancel()
	out, err := exec.CommandContext(lctx, "journalctl", "--user", "-u", "qwen4ctl.service", "-n", strconv.Itoa(n), "--no-pager").Output()
	if err == nil {
		for _, l := range strings.Split(strings.TrimSpace(string(out)), "\n") {
			if strings.TrimSpace(l) != "" {
				lines = append(lines, l)
			}
		}
	}
	if len(lines) == 0 && g.Stats != nil {
		snap := g.Stats.Snapshot()
		for _, ev := range snap.Events {
			lines = append(lines, fmt.Sprintf("%s [%s] %s", ev.Timestamp.Format(time.RFC3339), ev.Type, ev.Detail))
		}
		if len(lines) == 0 {
			lines = []string{fmt.Sprintf("%s [guard] listening (active_model=%s, compact_at=%d)", snap.StartedAt.Format(time.RFC3339), snap.ActiveModel, snap.CompactAt)}
		}
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{"lines": lines})
}

func (g *Guard) handleTraces(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	limit := 100
	if q := strings.TrimSpace(r.URL.Query().Get("limit")); q != "" {
		if v, err := strconv.Atoi(q); err == nil {
			if v < 1 {
				v = 1
			}
			if v > telemetry.MaxQueryLimit {
				v = telemetry.MaxQueryLimit
			}
			limit = v
		}
	}
	w.Header().Set("Content-Type", "application/json")
	if g.Traces == nil {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"summary": telemetry.Summary{},
			"traces":  []telemetry.TraceRecord{},
		})
		return
	}
	summary, traces, err := g.Traces.Query(limit)
	if err != nil {
		w.WriteHeader(http.StatusInternalServerError)
		_ = json.NewEncoder(w).Encode(map[string]any{"error": err.Error()})
		return
	}
	if traces == nil {
		traces = []telemetry.TraceRecord{}
	}
	_ = json.NewEncoder(w).Encode(map[string]any{
		"summary": summary,
		"traces":  traces,
	})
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
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(snap)
}

func (g *Guard) handleMemories(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	switch r.Method {
	case http.MethodGet:
		if g.Memory == nil {
			_ = json.NewEncoder(w).Encode(map[string]any{"memories": []any{}})
			return
		}
		items, err := g.Memory.List()
		if err != nil {
			w.WriteHeader(http.StatusInternalServerError)
			_ = json.NewEncoder(w).Encode(map[string]any{"error": err.Error()})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"memories": items})
	case http.MethodDelete:
		if g.Memory == nil {
			_ = json.NewEncoder(w).Encode(map[string]any{"cleared": 0})
			return
		}
		target := strings.TrimSpace(r.URL.Query().Get("project"))
		if target == "" {
			target = "all"
		}
		n, err := g.Memory.Clear(target)
		if err != nil {
			w.WriteHeader(http.StatusNotFound)
			_ = json.NewEncoder(w).Encode(map[string]any{"error": err.Error()})
			return
		}
		g.Stats.RecordEvent("memory", fmt.Sprintf("cleared %d project memory (%s)", n, target))
		_ = json.NewEncoder(w).Encode(map[string]any{"cleared": n})
	default:
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
	}
}

func (g *Guard) handleTestPing(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	model := g.Stats.GetActiveModel()
	payload := map[string]any{
		"model":       model,
		"messages":    []map[string]string{{"role": "user", "content": "Reply with OK."}},
		"max_tokens":  16,
		"temperature": 0.2,
		"stream":      true,
		"chat_template_kwargs": map[string]any{
			"enable_thinking": false,
		},
	}
	raw, _ := json.Marshal(payload)
	target := strings.TrimRight(g.UpstreamURL.String(), "/") + "/v1/chat/completions"
	req, err := http.NewRequestWithContext(r.Context(), http.MethodPost, target, bytes.NewReader(raw))
	if err != nil {
		g.writeBadGateway(w, err)
		return
	}
	req.Header.Set("Content-Type", "application/json")

	t0 := time.Now()
	resp, err := g.Client.Do(req)
	if err != nil {
		g.writeBadGateway(w, err)
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(resp.StatusCode)
		_ = json.NewEncoder(w).Encode(map[string]any{"error": string(b)})
		return
	}

	var firstTok time.Time
	chunks := 0
	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 16*1024), 512*1024)
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "[DONE]" {
			break
		}
		if firstTok.IsZero() {
			firstTok = time.Now()
		}
		chunks++
	}
	tEnd := time.Now()
	var ttftMs, decodeTPS float64
	if !firstTok.IsZero() {
		ttftMs = float64(firstTok.Sub(t0).Milliseconds())
		genS := tEnd.Sub(firstTok).Seconds()
		if genS > 0 && chunks > 1 {
			decodeTPS = float64(chunks-1) / genS
		} else if totS := tEnd.Sub(t0).Seconds(); totS > 0 && chunks > 0 {
			decodeTPS = float64(chunks) / totS
		}
	}
	g.Stats.RecordPerf(decodeTPS, 0, ttftMs)
	g.Stats.RecordEvent("speed_test", fmt.Sprintf("%.1f tok/s | TTFT %.0f ms (%d chunks)", decodeTPS, ttftMs, chunks))

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"ttft_ms":    ttftMs,
		"decode_tps": decodeTPS,
		"chunks":     chunks,
	})
}
