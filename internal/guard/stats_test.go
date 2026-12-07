package guard

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/qwen4-local/qwen4ctl/internal/archive"
	"github.com/qwen4-local/qwen4ctl/internal/memory"
	"github.com/qwen4-local/qwen4ctl/internal/telemetry"
)

func TestStats_RingBufferCappedAt50(t *testing.T) {
	st := NewStats("Qwen 4 - 35B", 42000)
	for i := 0; i < 75; i++ {
		st.RecordEvent("test", fmt.Sprintf("event-%02d", i))
	}
	snap := st.Snapshot()
	if len(snap.Events) != maxGuardEvents {
		t.Fatalf("expected %d events, got %d", maxGuardEvents, len(snap.Events))
	}
	if snap.Events[0].Detail != "event-25" {
		t.Fatalf("expected oldest retained event to be event-25, got %q", snap.Events[0].Detail)
	}
	if snap.Events[maxGuardEvents-1].Detail != "event-74" {
		t.Fatalf("expected newest event to be event-74, got %q", snap.Events[maxGuardEvents-1].Detail)
	}
}

func TestGuard_StatusAndConfigEndpoints(t *testing.T) {
	m, up := newMockUpstream()
	defer up.Close()

	g, err := New(up.URL, 65000, 42000)
	if err != nil {
		t.Fatal(err)
	}
	gs := httptest.NewServer(g)
	defer gs.Close()

	// Trigger one guard request to verify counters increment
	st, _ := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":            "Qwen 4 - 35B",
		"reasoning_effort": "max",
		"messages":         []map[string]any{{"role": "user", "content": "hello"}},
	})
	if st != 200 {
		t.Fatalf("chat status=%d", st)
	}

	// GET /api/guard/status must be handled locally (never forwarded upstream)
	m.mu.Lock()
	pathsBefore := len(m.paths)
	m.mu.Unlock()

	resp, err := http.Get(gs.URL + "/api/guard/status")
	if err != nil {
		t.Fatalf("GET /api/guard/status failed: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status=%d", resp.StatusCode)
	}
	var statusResp StatusResponse
	if err := json.NewDecoder(resp.Body).Decode(&statusResp); err != nil {
		t.Fatalf("decode status failed: %v", err)
	}
	if statusResp.Guard.TotalRequests != 1 || !statusResp.Guard.GuardEnabled || statusResp.Guard.CompactAt != 42000 {
		t.Fatalf("unexpected guard snapshot: %+v", statusResp.Guard)
	}
	if statusResp.Guard.LastPromptTokens <= 0 {
		t.Fatalf("expected LastPromptTokens > 0, got %d", statusResp.Guard.LastPromptTokens)
	}

	m.mu.Lock()
	newPaths := append([]string(nil), m.paths[pathsBefore:]...)
	m.mu.Unlock()
	for _, upPath := range newPaths {
		if upPath != "GET /metrics" && upPath != "GET /v1/models" {
			t.Fatalf("unexpected upstream path %q during /api/guard/status", upPath)
		}
	}

	// POST /api/guard/config: test clamping (below 16000 -> 16000, above 60000 -> 60000) & guard_enabled=false
	disabled := false
	lowCompact := 5000
	cfgBody, _ := json.Marshal(map[string]any{
		"guard_enabled": disabled,
		"compact_at":    lowCompact,
	})
	cfgResp, err := http.Post(gs.URL+"/api/guard/config", "application/json", bytes.NewReader(cfgBody))
	if err != nil {
		t.Fatalf("POST /api/guard/config failed: %v", err)
	}
	defer cfgResp.Body.Close()
	if cfgResp.StatusCode != http.StatusOK {
		t.Fatalf("config status=%d", cfgResp.StatusCode)
	}
	var snap StatsSnapshot
	if err := json.NewDecoder(cfgResp.Body).Decode(&snap); err != nil {
		t.Fatalf("decode config failed: %v", err)
	}
	if snap.GuardEnabled || snap.CompactAt != 16000 {
		t.Fatalf("expected (false, 16000), got (%v, %d)", snap.GuardEnabled, snap.CompactAt)
	}

	// Verify guard_enabled=false bypasses ApplyRules (reasoning_effort="max" stays "max")
	st, _ = postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":            "Qwen 4 - 35B",
		"reasoning_effort": "max",
		"messages":         []map[string]any{{"role": "user", "content": "hello"}},
	})
	if st != 200 {
		t.Fatalf("chat status=%d", st)
	}
	m.mu.Lock()
	last := m.captured[len(m.captured)-1]
	m.mu.Unlock()
	if last["reasoning_effort"] != "max" {
		t.Fatalf("expected reasoning_effort=max when guard disabled, got %v", last["reasoning_effort"])
	}

	// Verify upper clamp at 60000
	highCompact := 99999
	cfgBody2, _ := json.Marshal(map[string]any{"compact_at": highCompact})
	cfgResp2, err := http.Post(gs.URL+"/api/guard/config", "application/json", bytes.NewReader(cfgBody2))
	if err != nil {
		t.Fatal(err)
	}
	defer cfgResp2.Body.Close()
	var snap2 StatsSnapshot
	_ = json.NewDecoder(cfgResp2.Body).Decode(&snap2)
	if snap2.CompactAt != 60000 {
		t.Fatalf("expected compact_at clamped to 60000, got %d", snap2.CompactAt)
	}
}

func TestGuard_DashboardEndpoint(t *testing.T) {
	_, up := newMockUpstream()
	defer up.Close()

	g, err := New(up.URL, 65000, 42000)
	if err != nil {
		t.Fatal(err)
	}
	gs := httptest.NewServer(g)
	defer gs.Close()

	for _, p := range []string{"/dashboard", "/dashboard/"} {
		resp, err := http.Get(gs.URL + p)
		if err != nil {
			t.Fatalf("GET %s failed: %v", p, err)
		}
		ct := resp.Header.Get("Content-Type")
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("GET %s status=%d, want 200", p, resp.StatusCode)
		}
		if !strings.Contains(ct, "text/html") {
			t.Fatalf("GET %s Content-Type=%q, want text/html", p, ct)
		}
	}
}

func TestGuard_ProjectMemorySaveAndRestore(t *testing.T) {
	m, up := newMockUpstream()
	defer up.Close()

	g, err := New(up.URL, 65000, 42000)
	if err != nil {
		t.Fatal(err)
	}
	g.Memory = memory.NewStore(t.TempDir())
	g.Archive = archive.NewStore(t.TempDir())
	gs := httptest.NewServer(g)
	defer gs.Close()

	// Trigger compaction on a session with workspace path in system prompt
	bigMsgs := []map[string]any{{"role": "system", "content": "cwd: /home/dev/awesome-app"}}
	for i := 0; i < 6; i++ {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		bigMsgs = append(bigMsgs, map[string]any{"role": role, "content": strings.Repeat("Z", 28000)})
	}
	st, _ := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"messages": bigMsgs,
	})
	if st != 200 {
		t.Fatalf("compaction call status=%d", st)
	}

	// New session for the same workspace should receive [Restored Project Memory]
	m.mu.Lock()
	m.captured = nil
	m.mu.Unlock()

	st, _ = postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model": "Qwen 4 - 35B",
		"messages": []map[string]any{
			{"role": "system", "content": "cwd: /home/dev/awesome-app"},
			{"role": "user", "content": "what did we do last time?"},
		},
	})
	if st != 200 {
		t.Fatalf("new session status=%d", st)
	}
	m.mu.Lock()
	msgs := m.captured[0]["messages"].([]any)
	m.mu.Unlock()
	sysContent := msgs[0].(map[string]any)["content"].(string)
	if sysContent != "cwd: /home/dev/awesome-app" {
		t.Fatalf("expected system prompt untouched for KV cache, got %q", sysContent)
	}
	userContent := msgs[1].(map[string]any)["content"].(string)
	if !strings.HasPrefix(userContent, "what did we do last time?") || !strings.Contains(userContent, "[Restored Project Memory]") || !strings.Contains(userContent, "Binding-State Seed") {
		t.Fatalf("expected tail-appended restored project memory in first user message, got %q", userContent)
	}
}

func TestGuard_MemoriesAndTestPingAndTelemetryFields(t *testing.T) {
	_, up := newMockUpstream()
	defer up.Close()

	g, err := New(up.URL, 65000, 42000)
	if err != nil {
		t.Fatal(err)
	}
	g.Memory = memory.NewStore(t.TempDir())
	if err := g.Memory.Save("/home/dev/proj-1", "summary one"); err != nil {
		t.Fatal(err)
	}
	gs := httptest.NewServer(g)
	defer gs.Close()

	// 1. POST /api/guard/test-ping
	resp, err := http.Post(gs.URL+"/api/guard/test-ping", "application/json", nil)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("test-ping status=%d", resp.StatusCode)
	}
	var pingOut struct {
		TTFTMs    float64 `json:"ttft_ms"`
		DecodeTPS float64 `json:"decode_tps"`
		Chunks    int     `json:"chunks"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&pingOut); err != nil {
		t.Fatal(err)
	}
	if pingOut.Chunks == 0 {
		t.Fatalf("expected chunks > 0 from test-ping, got %+v", pingOut)
	}

	// 2. GET /api/guard/status includes CPU, Memory, and Models
	stResp, err := http.Get(gs.URL + "/api/guard/status")
	if err != nil {
		t.Fatal(err)
	}
	defer stResp.Body.Close()
	var sr StatusResponse
	if err := json.NewDecoder(stResp.Body).Decode(&sr); err != nil {
		t.Fatal(err)
	}
	if sr.CPU.CPUCores <= 0 || sr.Memory.MemTotalMiB <= 0 {
		t.Fatalf("expected CPUCores > 0 and MemTotalMiB > 0, got cpu=%+v mem=%+v", sr.CPU, sr.Memory)
	}
	if len(sr.CPU.PerCoreCPU) == 0 {
		t.Fatalf("expected PerCoreCPU populated from /proc/stat")
	}

	// 2b. GET /api/guard/logs
	logResp, err := http.Get(gs.URL + "/api/guard/logs?lines=25")
	if err != nil {
		t.Fatal(err)
	}
	defer logResp.Body.Close()
	if logResp.StatusCode != http.StatusOK {
		t.Fatalf("logs status=%d", logResp.StatusCode)
	}
	var logOut struct {
		Lines []string `json:"lines"`
	}
	if err := json.NewDecoder(logResp.Body).Decode(&logOut); err != nil {
		t.Fatal(err)
	}
	if len(logOut.Lines) == 0 {
		t.Fatalf("expected non-empty logs")
	}

	// 2c. GET /api/guard/stream (SSE)
	sctx, scancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer scancel()
	sreq, _ := http.NewRequestWithContext(sctx, http.MethodGet, gs.URL+"/api/guard/stream", nil)
	sresp, err := http.DefaultClient.Do(sreq)
	if err != nil {
		t.Fatal(err)
	}
	defer sresp.Body.Close()
	if !strings.Contains(sresp.Header.Get("Content-Type"), "text/event-stream") {
		t.Fatalf("expected text/event-stream, got %q", sresp.Header.Get("Content-Type"))
	}
	sc := bufio.NewScanner(sresp.Body)
	if !sc.Scan() || !strings.HasPrefix(sc.Text(), "data: ") {
		t.Fatalf("expected SSE data frame, got %q (err=%v)", sc.Text(), sc.Err())
	}
	scancel()

	// 3. GET /api/guard/memories & DELETE /api/guard/memories
	mResp, err := http.Get(gs.URL + "/api/guard/memories")
	if err != nil {
		t.Fatal(err)
	}
	defer mResp.Body.Close()
	var memList struct {
		Memories []memory.ProjectMemory `json:"memories"`
	}
	if err := json.NewDecoder(mResp.Body).Decode(&memList); err != nil {
		t.Fatal(err)
	}
	if len(memList.Memories) != 1 || memList.Memories[0].ProjectID != "/home/dev/proj-1" {
		t.Fatalf("unexpected memories list: %+v", memList.Memories)
	}

	delReq, _ := http.NewRequest(http.MethodDelete, gs.URL+"/api/guard/memories?project="+memList.Memories[0].Key, nil)
	delResp, err := http.DefaultClient.Do(delReq)
	if err != nil {
		t.Fatal(err)
	}
	_ = delResp.Body.Close()
	if delResp.StatusCode != http.StatusOK {
		t.Fatalf("delete memory status=%d", delResp.StatusCode)
	}
	items, _ := g.Memory.List()
	if len(items) != 0 {
		t.Fatalf("expected 0 memories after DELETE, got %d", len(items))
	}
}

func TestGuard_ChildPortMetricsScraping(t *testing.T) {
	if got := extractChildPort([]string{"--host", "127.0.0.1", "--port", "49875"}); got != 49875 {
		t.Fatalf("extractChildPort(--port N) = %d, want 49875", got)
	}
	if got := extractChildPort([]string{"--port=49123"}); got != 49123 {
		t.Fatalf("extractChildPort(--port=N) = %d, want 49123", got)
	}
	if got := extractChildPort([]string{"--port", "0"}); got != 0 {
		t.Fatalf("extractChildPort(--port 0) = %d, want 0", got)
	}

	childSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/metrics" {
			_, _ = w.Write([]byte("# TYPE llamacpp:predicted_tokens_seconds gauge\nllamacpp:predicted_tokens_seconds 41.25\nllamacpp:prompt_tokens_seconds 512.5\n"))
			return
		}
		http.NotFound(w, r)
	}))
	defer childSrv.Close()

	childPort := childSrv.URL[strings.LastIndex(childSrv.URL, ":")+1:]
	routerSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `{
				"data": [
					{"id":"Spark X - 4B","status":{"value":"unloaded","args":["llama-server","--port","0"]}},
					{"id":"Qwen 4 - 35B","status":{"value":"loaded","args":["llama-server","--host","127.0.0.1","--port",%q]}}
				]
			}`, childPort)
			return
		}
		http.NotFound(w, r)
	}))
	defer routerSrv.Close()

	g, err := New(routerSrv.URL, 65000, 42000)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	g.Stats.BeginRequest(100)
	defer g.Stats.EndRequest()
	gs := httptest.NewServer(g)
	defer gs.Close()

	resp, err := http.Get(gs.URL + "/api/guard/status")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()

	var sr StatusResponse
	if err := json.NewDecoder(resp.Body).Decode(&sr); err != nil {
		t.Fatal(err)
	}
	if !sr.Metrics.Available || sr.Metrics.PredictedTPS != 41.25 || sr.Metrics.PromptTPS != 512.5 {
		t.Fatalf("expected child metrics (41.25, 512.5), got %+v", sr.Metrics)
	}
}

func TestGuard_CumulativeAndDeltaTPSTelemetry(t *testing.T) {
	var callNum int
	childSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/metrics" {
			http.NotFound(w, r)
			return
		}
		callNum++
		if callNum == 1 {
			// Instant gauges are 0; cumulative counters give 400/10=40 tok/s and 2000/2=1000 tok/s
			_, _ = w.Write([]byte(
				"llamacpp:predicted_tokens_seconds 0\n" +
					"llamacpp:prompt_tokens_seconds 0\n" +
					"llamacpp:tokens_predicted_total 400\n" +
					"llamacpp:tokens_predicted_seconds_total 10\n" +
					"llamacpp:prompt_tokens_total 2000\n" +
					"llamacpp:prompt_tokens_seconds_total 2\n",
			))
			return
		}
		// Second scrape: +250 tokens in +5s => interval delta 50 tok/s; +1500 prompt in +1s => 1500 tok/s
		_, _ = w.Write([]byte(
			"llamacpp:tokens_predicted_total 650\n" +
				"llamacpp:tokens_predicted_seconds_total 15\n" +
				"llamacpp:prompt_tokens_total 3500\n" +
				"llamacpp:prompt_tokens_seconds_total 3\n",
		))
	}))
	defer childSrv.Close()

	g, err := New(childSrv.URL, 70000, 30000)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	g.Stats.BeginRequest(100)
	defer g.Stats.EndRequest()

	lm1 := g.queryLlamaMetrics(context.Background(), 0)
	if !lm1.Available || lm1.PredictedTPS != 40 || lm1.PromptTPS != 1000 {
		t.Fatalf("scrape 1 expected (40, 1000), got %+v", lm1)
	}
	lm2 := g.queryLlamaMetrics(context.Background(), 0)
	if !lm2.Available || lm2.PredictedTPS != 50 || lm2.PromptTPS != 1500 {
		t.Fatalf("scrape 2 expected delta (50, 1500), got %+v", lm2)
	}
}

func TestGuard_TracesEndpointAndUsageCapture(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/chat/completions" {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n"))
			_, _ = w.Write([]byte("data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":42,\"prompt_tokens_details\":{\"cached_tokens\":950}},\"timings\":{\"cache_n\":950,\"prompt_n\":50,\"predicted_n\":42,\"predicted_per_second\":39.5}}\n\n"))
			_, _ = w.Write([]byte("data: [DONE]\n\n"))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[]}`))
	}))
	defer up.Close()

	g, err := New(up.URL, 70000, 30000)
	if err != nil {
		t.Fatal(err)
	}
	g.SetTraces(telemetry.NewStore(t.TempDir()))
	defer g.Close()
	gs := httptest.NewServer(g)
	defer gs.Close()

	st, _ := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"stream":   true,
		"messages": []map[string]any{{"role": "user", "content": "hi"}},
	})
	if st != 200 {
		t.Fatalf("status=%d", st)
	}

	resp, err := http.Get(gs.URL + "/api/guard/traces?limit=50")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/api/guard/traces status=%d", resp.StatusCode)
	}
	var out struct {
		Summary telemetry.Summary       `json:"summary"`
		Traces  []telemetry.TraceRecord `json:"traces"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	if out.Summary.TotalTurns != 1 || len(out.Traces) != 1 {
		t.Fatalf("expected 1 trace, got summary=%+v len=%d", out.Summary, len(out.Traces))
	}
	tr := out.Traces[0]
	if tr.PromptTokensActual != 1000 || tr.TokensCached != 950 || tr.CompletionTokens != 42 || tr.KVHitRatio < 0.94 || tr.DecodeTPS != 39.5 {
		t.Fatalf("unexpected trace fields: %+v", tr)
	}
}

func TestStats_IdleZeroLiveTPSAndPromptTokens(t *testing.T) {
	childSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/metrics" {
			_, _ = w.Write([]byte(
				"llamacpp:predicted_tokens_seconds 31.1\n" +
					"llamacpp:prompt_tokens_seconds 640.0\n" +
					"llamacpp:tokens_predicted_total 500\n" +
					"llamacpp:tokens_predicted_seconds_total 16.0\n",
			))
			return
		}
		http.NotFound(w, r)
	}))
	defer childSrv.Close()

	childPort := childSrv.URL[strings.LastIndex(childSrv.URL, ":")+1:]
	routerSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `{"data":[{"id":"Qwen 4 - 35B","status":{"value":"loaded","args":["llama-server","--port",%q]}}]}`, childPort)
			return
		}
		http.NotFound(w, r)
	}))
	defer routerSrv.Close()

	g, err := New(routerSrv.URL, 70000, 30000)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	g.Stats.RecordRequest("Qwen 4 - 35B", 12345)
	g.Stats.RecordPerf(31.1, 640.0, 210.0)

	gs := httptest.NewServer(g)
	defer gs.Close()

	resp, err := http.Get(gs.URL + "/api/guard/status")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()

	var sr StatusResponse
	if err := json.NewDecoder(resp.Body).Decode(&sr); err != nil {
		t.Fatal(err)
	}
	if sr.Guard.RuntimeState != "loaded_idle" {
		t.Fatalf("expected runtime_state=loaded_idle, got %q", sr.Guard.RuntimeState)
	}
	if sr.Guard.LiveDecodeTPS != 0 || sr.Metrics.PredictedTPS != 0 {
		t.Fatalf("expected idle live/metrics TPS to be 0, got live=%v metrics=%v", sr.Guard.LiveDecodeTPS, sr.Metrics.PredictedTPS)
	}
	if sr.Guard.ActivePromptTokens != 0 {
		t.Fatalf("expected active_prompt_tokens=0 when idle, got %d", sr.Guard.ActivePromptTokens)
	}
	if sr.Guard.LastPromptTokens != 12345 || sr.Guard.LastDecodeTPS != 31.1 {
		t.Fatalf("expected historical Last* preserved, got prompt=%d tps=%v", sr.Guard.LastPromptTokens, sr.Guard.LastDecodeTPS)
	}
	if sr.Guard.Ctx != 70000 {
		t.Fatalf("expected ctx=70000, got %d", sr.Guard.Ctx)
	}
	if sr.Power.ModeKey == "" || sr.Power.ModeLabel == "" {
		t.Fatalf("expected non-empty power info, got %+v", sr.Power)
	}
}

func TestStats_LiveRuntimeStateTransitions(t *testing.T) {
	s := NewStats("Qwen 4 - 35B", 30000)
	defer s.Stop()
	models := []ModelStatus{{ID: "Qwen 4 - 35B", Status: "loaded"}}

	snap := s.Snapshot()
	if got := ComputeRuntimeState(models, snap); got != "loaded_idle" {
		t.Fatalf("initial state = %q, want loaded_idle", got)
	}

	s.BeginRequest(4096)
	snap = s.Snapshot()
	if snap.ActiveRequests != 1 || snap.ActivePhase != "prefilling" || snap.ActivePromptTokens != 4096 {
		t.Fatalf("unexpected prefilling snapshot: %+v", snap)
	}
	if got := ComputeRuntimeState(models, snap); got != "prefilling" {
		t.Fatalf("state during prefill = %q, want prefilling", got)
	}

	s.SetRequestPhase("generating", 4120)
	s.UpdateLiveTPS(42.5, 610.0)
	snap = s.Snapshot()
	if snap.ActivePhase != "generating" || snap.ActivePromptTokens != 4120 || snap.LiveDecodeTPS != 42.5 {
		t.Fatalf("unexpected generating snapshot: %+v", snap)
	}
	if got := ComputeRuntimeState(models, snap); got != "generating" {
		t.Fatalf("state during generate = %q, want generating", got)
	}

	s.EndRequest()
	snap = s.Snapshot()
	if snap.ActiveRequests != 0 || snap.ActivePhase != "idle" || snap.ActivePromptTokens != 0 || snap.LiveDecodeTPS != 0 || snap.LivePromptTPS != 0 {
		t.Fatalf("expected all live metrics zeroed after EndRequest, got %+v", snap)
	}
	if got := ComputeRuntimeState(models, snap); got != "loaded_idle" {
		t.Fatalf("state after EndRequest = %q, want loaded_idle", got)
	}

	if got := ComputeRuntimeState([]ModelStatus{{ID: "Qwen 4 - 35B", Status: "loading"}}, snap); got != "loading" {
		t.Fatalf("loading state = %q, want loading", got)
	}
	if got := ComputeRuntimeState([]ModelStatus{{ID: "Qwen 4 - 35B", Status: "unloaded"}}, snap); got != "unloaded" {
		t.Fatalf("unloaded state = %q, want unloaded", got)
	}
}

func TestGuard_ResetStatsEndpoint(t *testing.T) {
	_, up := newMockUpstream()
	defer up.Close()

	g, err := New(up.URL, 70000, 30000)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	g.Stats.RecordRequest("Qwen 4 - 35B", 8000)
	g.Stats.RecordPerf(38.2, 420.0, 180.0)
	g.Stats.RecordEvent("compact", "test compaction")

	gs := httptest.NewServer(g)
	defer gs.Close()

	// Reject missing Content-Type with 415
	badReq, err := http.NewRequest(http.MethodPost, gs.URL+"/api/guard/reset-stats", strings.NewReader(`{}`))
	if err != nil {
		t.Fatal(err)
	}
	badResp, err := http.DefaultClient.Do(badReq)
	if err != nil {
		t.Fatal(err)
	}
	_ = badResp.Body.Close()
	if badResp.StatusCode != http.StatusUnsupportedMediaType {
		t.Fatalf("expected 415 without Content-Type, got %d", badResp.StatusCode)
	}

	st, body := postJSON(t, gs.URL+"/api/guard/reset-stats", map[string]any{})
	if st != http.StatusOK {
		t.Fatalf("reset-stats status=%d body=%s", st, string(body))
	}
	var snap StatsSnapshot
	if err := json.Unmarshal(body, &snap); err != nil {
		t.Fatal(err)
	}
	if snap.LastDecodeTPS != 0 || snap.PeakDecodeTPS != 0 || snap.LastPromptTokens != 0 || snap.TotalRequests != 0 {
		t.Fatalf("expected historical counters cleared, got %+v", snap)
	}
	if len(g.Stats.Snapshot().Events) != 0 {
		t.Fatalf("expected events cleared, got %d", len(g.Stats.Snapshot().Events))
	}
}

func TestFetchUpstreamMetrics_PolyStrataJSON(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/metrics" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"live":{"state":"generating","tok_s":54.8,"prefill_tok_s_mean":312.5}}`))
			return
		}
		http.NotFound(w, r)
	}))
	defer up.Close()

	g, err := New(up.URL, 80000, 40000)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()

	// Idle (ActiveRequests == 0) must strictly report 0.0 tok/s even if upstream JSON has stale/non-zero tok_s.
	idleMetrics := g.queryLlamaMetrics(context.Background(), 0)
	if !idleMetrics.Available || idleMetrics.PredictedTPS != 0 {
		t.Fatalf("expected idle PredictedTPS=0, got %+v", idleMetrics)
	}

	// Active request should surface live PolyStrata tok_s.
	g.Stats.BeginRequest(100)
	activeMetrics := g.queryLlamaMetrics(context.Background(), 0)
	g.Stats.EndRequest()
	if !activeMetrics.Available || activeMetrics.PredictedTPS != 54.8 || activeMetrics.PromptTPS != 312.5 {
		t.Fatalf("expected active PredictedTPS=54.8 PromptTPS=312.5, got %+v", activeMetrics)
	}
}
