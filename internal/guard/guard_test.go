package guard

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/qwen4-local/qwen4ctl/internal/archive"
	"github.com/qwen4-local/qwen4ctl/internal/telemetry"
)

func TestMain(m *testing.M) {
	tmp, err := os.MkdirTemp("", "qwen4guard-test-*")
	if err != nil {
		os.Exit(1)
	}
	_ = os.Setenv("QWEN4_TRACE_DIR", filepath.Join(tmp, "traces"))
	_ = os.Setenv("QWEN4_SLOT_DIR", filepath.Join(tmp, "slots"))
	_ = os.Setenv("QWEN4_ARCHIVE_DIR", filepath.Join(tmp, "archive"))
	code := m.Run()
	_ = os.RemoveAll(tmp)
	os.Exit(code)
}

type mockUpstream struct {
	mu       sync.Mutex
	captured []map[string]any
	paths    []string
	canceled chan struct{}
}

func newMockUpstream() (*mockUpstream, *httptest.Server) {
	m := &mockUpstream{
		canceled: make(chan struct{}, 4),
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		m.mu.Lock()
		m.paths = append(m.paths, r.Method+" "+r.URL.Path)
		m.mu.Unlock()

		if r.URL.Path == "/health" || r.URL.Path == "/v1/models" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"status":"ok"}`))
			return
		}

		raw, _ := io.ReadAll(r.Body)
		var obj map[string]any
		_ = json.Unmarshal(raw, &obj)

		m.mu.Lock()
		m.captured = append(m.captured, obj)
		m.mu.Unlock()

		if obj["stream"] == true {
			if msgs, ok := obj["messages"].([]any); ok && len(msgs) > 0 {
				if m0, ok := msgs[0].(map[string]any); ok && m0["content"] == "hang-until-cancel" {
					w.Header().Set("Content-Type", "text/event-stream")
					w.WriteHeader(http.StatusOK)
					_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"start\"}}]}\n\n"))
					if f, ok := w.(http.Flusher); ok {
						f.Flush()
					}
					<-r.Context().Done()
					select {
					case m.canceled <- struct{}{}:
					default:
					}
					return
				}
			}
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"))
			_, _ = w.Write([]byte("data: [DONE]\n\n"))
			return
		}

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{"message": map[string]any{"role": "assistant", "content": "compacted summary"}},
			},
		})
	}))
	return m, srv
}

func postJSON(t *testing.T, url string, payload any) (int, []byte) {
	t.Helper()
	raw, _ := json.Marshal(payload)
	resp, err := http.Post(url, "application/json", bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("POST %s failed: %v", url, err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, b
}

func TestGuard_SanitizeClampAndBudgets(t *testing.T) {
	m, up := newMockUpstream()
	defer up.Close()

	g, err := New(up.URL, 65000, 42000)
	if err != nil {
		t.Fatal(err)
	}
	gs := httptest.NewServer(g)
	defer gs.Close()

	// <25K -> 8196, reasoning_effort="max" -> "xhigh", max_tokens clamped
	st, _ := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":            "Qwen 4 - 35B",
		"reasoning_effort": "max",
		"max_tokens":       90000,
		"messages":         []map[string]any{{"role": "user", "content": "hello"}},
	})
	if st != 200 {
		t.Fatalf("status=%d", st)
	}
	req0 := m.captured[0]
	if req0["reasoning_effort"] != "xhigh" {
		t.Fatalf("expected xhigh, got %v", req0["reasoning_effort"])
	}
	if mt := int(req0["max_tokens"].(float64)); mt > 65000-512 {
		t.Fatalf("max_tokens not clamped: %d", mt)
	}
	ctk := req0["chat_template_kwargs"].(map[string]any)
	if int(ctk["thinking_budget_tokens"].(float64)) != 8196 {
		t.Fatalf("expected 8196 budget, got %v", ctk["thinking_budget_tokens"])
	}

	// 25K..45K -> stays pinned at 8196 (KV prefix cache stability)
	st, _ = postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"messages": []map[string]any{{"role": "user", "content": strings.Repeat("x", 102000)}},
	})
	if st != 200 {
		t.Fatalf("status=%d", st)
	}
	ctk = m.captured[1]["chat_template_kwargs"].(map[string]any)
	if int(ctk["thinking_budget_tokens"].(float64)) != 8196 {
		t.Fatalf("expected pinned 8196 budget across 25K+, got %v", ctk["thinking_budget_tokens"])
	}

	// >45K -> stays pinned at 8196, and explicit client value is honored
	st, _ = postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"messages": []map[string]any{{"role": "user", "content": strings.Repeat("y", 180000)}},
	})
	if st != 200 {
		t.Fatalf("status=%d", st)
	}
	ctk = m.captured[2]["chat_template_kwargs"].(map[string]any)
	if int(ctk["thinking_budget_tokens"].(float64)) != 8196 {
		t.Fatalf("expected pinned 8196 budget across 45K+, got %v", ctk["thinking_budget_tokens"])
	}

	st, _ = postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":                "Qwen 4 - 35B",
		"chat_template_kwargs": map[string]any{"thinking_budget_tokens": 2048},
		"messages":             []map[string]any{{"role": "user", "content": "hi"}},
	})
	if st != 200 {
		t.Fatalf("status=%d", st)
	}
	ctk = m.captured[3]["chat_template_kwargs"].(map[string]any)
	if int(ctk["thinking_budget_tokens"].(float64)) != 2048 {
		t.Fatalf("expected explicit client budget 2048 preserved, got %v", ctk["thinking_budget_tokens"])
	}

	// Small explicit max_tokens / max_completion_tokens must NOT be inflated to 512
	st, _ = postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":                 "Qwen 4 - 35B",
		"max_tokens":            16,
		"max_completion_tokens": 1,
		"messages":              []map[string]any{{"role": "user", "content": "hi"}},
	})
	if st != 200 {
		t.Fatalf("status=%d", st)
	}
	reqSmall := m.captured[4]
	if got := int(reqSmall["max_tokens"].(float64)); got != 16 {
		t.Fatalf("expected max_tokens=16 preserved, got %d", got)
	}
	if got := int(reqSmall["max_completion_tokens"].(float64)); got != 1 {
		t.Fatalf("expected max_completion_tokens=1 preserved, got %d", got)
	}
}

func TestGuard_ToolTrimAndCompactionAndLoopBreaker(t *testing.T) {
	m, up := newMockUpstream()
	defer up.Close()

	g, _ := New(up.URL, 70000, 42000)
	g.Archive = archive.NewStore(t.TempDir())
	defer g.Close()
	gs := httptest.NewServer(g)
	defer gs.Close()

	// 1. Below CompactAt (< 42K): strictly append-only (historical tool output stays 100% unmutated for KV cache)
	toolPayload := "UNIQUE_TOOL_MARKER\n" + strings.Repeat("A", 5000)
	st, _ := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":       "Qwen 4 - 35B",
		"temperature": 0.7,
		"messages": []map[string]any{
			{"role": "user", "content": "run"},
			{"role": "tool", "content": toolPayload},
			{"role": "assistant", "content": "next"},
			{"role": "tool", "content": strings.Repeat("B", 200)},
		},
	})
	if st != 200 {
		t.Fatalf("status=%d", st)
	}
	msgs := m.captured[0]["messages"].([]any)
	oldTool := msgs[1].(map[string]any)["content"].(string)
	if oldTool != toolPayload {
		t.Fatalf("expected append-only unmutated tool output below CompactAt, got len=%d", len(oldTool))
	}
	if m.captured[0]["temperature"] != 0.2 || m.captured[0]["min_p"] != 0.05 {
		t.Fatalf("expected tool sampling (0.2, 0.05), got (%v, %v)", m.captured[0]["temperature"], m.captured[0]["min_p"])
	}

	// 2. >= CompactAt with oversized tool output: Stage A observation masking drops below CompactAt (no Stage B compaction)
	m.captured = nil
	bigToolPayload := "STAGE_A_TOOL_MARKER\n" + strings.Repeat("T", 170000)
	st, _ = postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model": "Qwen 4 - 35B",
		"messages": []map[string]any{
			{"role": "system", "content": "sys"},
			{"role": "user", "content": "run"},
			{"role": "tool", "content": bigToolPayload},
			{"role": "assistant", "content": "next"},
			{"role": "user", "content": "check"},
			{"role": "assistant", "content": "checking"},
			{"role": "user", "content": "done?"},
		},
	})
	if st != 200 || len(m.captured) != 1 {
		t.Fatalf("expected Stage A only (1 call), got status=%d count=%d", st, len(m.captured))
	}
	stageAMsgs := m.captured[0]["messages"].([]any)
	if len(stageAMsgs) != 7 {
		t.Fatalf("expected all 7 turns retained after Stage A masking, got %d", len(stageAMsgs))
	}
	maskedTool := stageAMsgs[2].(map[string]any)["content"].(string)
	if !strings.Contains(maskedTool, "[Archived verbatim to disk: ref=") || len(maskedTool) >= 500 {
		t.Fatalf("tool output not masked in Stage A: %q", maskedTool)
	}
	recalled, err := g.Archive.Recall("", "STAGE_A_TOOL_MARKER", "", 12000)
	if err != nil || !strings.Contains(recalled, "STAGE_A_TOOL_MARKER") {
		t.Fatalf("expected verbatim tool output in archive, got %q err=%v", recalled, err)
	}
	if snap := g.Stats.Snapshot(); snap.Compactions != 0 || snap.ToolTrims != 1 {
		t.Fatalf("expected Compactions=0 and ToolTrims=1 after Stage A only, got %+v", snap)
	}

	// 3. Stage B: >= 42K even after Stage A -> deterministic compaction + : compacting SSE keepalive
	m.captured = nil
	bigMsgs := []map[string]any{{"role": "system", "content": "sys"}}
	for i := 0; i < 6; i++ {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		bigMsgs = append(bigMsgs, map[string]any{"role": role, "content": fmt.Sprintf("TURN_%d_", i) + strings.Repeat("Z", 28000)})
	}
	st, rawStream := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"stream":   true,
		"messages": bigMsgs,
	})
	if st != 200 || len(m.captured) != 1 {
		t.Fatalf("expected zero-LLM compaction + single main call (1), got status=%d count=%d", st, len(m.captured))
	}
	if !strings.Contains(string(rawStream), ": compacting") {
		t.Fatalf("expected : compacting SSE keepalive during streaming compaction, got %q", string(rawStream))
	}
	compMsg := m.captured[0]["messages"].([]any)[1].(map[string]any)["content"].(string)
	if !strings.Contains(compMsg, "[Context Compacted Summary]") || !strings.Contains(compMsg, "Binding-State Seed") {
		t.Fatalf("expected compacted Binding-State Seed summary, got %q", compMsg)
	}
	archivedTurns, err := g.Archive.Recall("", "TURN_0_", "", 12000)
	if err != nil || !strings.Contains(archivedTurns, "TURN_0_") {
		t.Fatalf("expected dropped turn archived verbatim, got %q err=%v", archivedTurns, err)
	}

	// 3-strike loop breaker
	m.captured = nil
	tc := []map[string]any{{"function": map[string]any{"name": "read_file", "arguments": `{"path":"a.go"}`}}}
	loopMsgs := []map[string]any{
		{"role": "user", "content": "fix"},
		{"role": "assistant", "tool_calls": tc},
		{"role": "tool", "content": "err"},
		{"role": "assistant", "tool_calls": tc},
		{"role": "tool", "content": "err"},
		{"role": "assistant", "tool_calls": tc},
		{"role": "tool", "content": "err"},
	}
	st, _ = postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"messages": loopMsgs,
	})
	if st != 200 {
		t.Fatalf("status=%d", st)
	}
	outMsgs := m.captured[0]["messages"].([]any)
	lastMsg := outMsgs[len(outMsgs)-1].(map[string]any)
	if lastMsg["role"] != "system" || !strings.Contains(lastMsg["content"].(string), LoopReminder) {
		t.Fatalf("expected loop reminder system message, got %+v", lastMsg)
	}
}

func TestGuard_SmallModelAndSSEAndCancel(t *testing.T) {
	m, up := newMockUpstream()
	defer up.Close()

	g, _ := New(up.URL, 65000, 42000)
	gs := httptest.NewServer(g)
	defer gs.Close()

	// Small model untouched
	st, _ := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":            "Spark X - 4B",
		"reasoning_effort": "max",
		"messages":         []map[string]any{{"role": "user", "content": "hi"}},
	})
	if st != 200 || m.captured[0]["reasoning_effort"] != "max" {
		t.Fatalf("expected small model untouched, got %+v", m.captured[0])
	}
	if _, hasCTK := m.captured[0]["chat_template_kwargs"]; hasCTK {
		t.Fatalf("did not expect chat_template_kwargs on small model")
	}

	// Passthrough /health and /v1/models
	for _, p := range []string{"/health", "/v1/models"} {
		resp, err := http.Get(gs.URL + p)
		if err != nil || resp.StatusCode != 200 {
			t.Fatalf("GET %s failed: %v", p, err)
		}
		_ = resp.Body.Close()
	}

	// SSE streaming passthrough
	st, raw := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"stream":   true,
		"messages": []map[string]any{{"role": "user", "content": "stream"}},
	})
	if st != 200 || !strings.Contains(string(raw), "data: [DONE]") {
		t.Fatalf("SSE failed: st=%d raw=%q", st, string(raw))
	}

	// Context cancellation propagates to upstream
	ctx, cancel := context.WithCancel(context.Background())
	body, _ := json.Marshal(map[string]any{
		"model":    "Qwen 4 - 35B",
		"stream":   true,
		"messages": []map[string]any{{"role": "user", "content": "hang-until-cancel"}},
	})
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, gs.URL+"/v1/chat/completions", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 64)
	_, _ = resp.Body.Read(buf)
	cancel()
	_ = resp.Body.Close()

	select {
	case <-m.canceled:
	case <-time.After(2 * time.Second):
		t.Fatalf("upstream did not observe context cancellation")
	}
}

func TestGuard_EstimateTokensCharsPer38(t *testing.T) {
	msgs := []any{map[string]any{"role": "user", "content": strings.Repeat("a", 300)}}
	est := EstimateTokens(msgs, nil)
	if est < 85 || est > 100 {
		t.Fatalf("expected chars/3.8 estimate (~90), got %d", est)
	}
}

type zeroReader struct{}

func (zeroReader) Read(p []byte) (int, error) {
	clear(p)
	return len(p), nil
}

func TestGuard_LoopHistoryCapAndMaxBytesAndRace(t *testing.T) {
	_, up := newMockUpstream()
	defer up.Close()

	g, err := New(up.URL, 65000, 42000)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(g.Close)

	// Cap loopHistory to 256 entries
	tc := []any{map[string]any{"function": map[string]any{"name": "read_file", "arguments": `{"path":"a.go"}`}}}
	for i := 0; i < 300; i++ {
		msgs := []any{
			map[string]any{"role": "user", "content": strings.Repeat("u", 1+(i%7)) + string(rune('a'+(i%26))) + strings.Repeat("!", i/26+1)},
			map[string]any{"role": "assistant", "tool_calls": tc},
		}
		g.CheckAndBreakLoop(msgs)
	}
	g.loopMu.Lock()
	gotLen := len(g.loopHistory)
	gotOrderLen := len(g.loopOrder)
	g.loopMu.Unlock()
	if gotLen != maxLoopHistoryEntries || gotLen != gotOrderLen {
		t.Fatalf("expected loopHistory capped at %d (order=%d), got %d", maxLoopHistoryEntries, gotOrderLen, gotLen)
	}

	// Reject oversized body > 64 MiB with 413
	req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:4026/v1/chat/completions", io.LimitReader(zeroReader{}, maxChatBodyBytes+1))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	g.ServeHTTP(rec, req)
	if rec.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("expected 413 Request Entity Too Large, got %d", rec.Code)
	}

	// Concurrent config writes + chat requests + status/MCP reads under -race
	gs := httptest.NewServer(g)
	defer gs.Close()

	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for j := 0; j < 5; j++ {
				_, _ = postJSON(t, gs.URL+"/api/guard/config", map[string]any{
					"compact_at": 20000 + (id*5+j)*500,
				})
				_, _ = postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
					"model":    "Qwen 4 - 35B",
					"messages": []map[string]any{{"role": "user", "content": "hi"}},
				})
				if r, err := http.Get(gs.URL + "/api/guard/status"); err == nil {
					_ = r.Body.Close()
				}
			}
		}(i)
	}
	wg.Wait()
}

func TestGuard_SSEKeepaliveDuringLongPP(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(120 * time.Millisecond)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n"))
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}))
	defer up.Close()

	g, err := New(up.URL, 65000, 32000)
	if err != nil {
		t.Fatal(err)
	}
	g.keepaliveInterval = 30 * time.Millisecond
	gs := httptest.NewServer(g)
	defer gs.Close()

	st, raw := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"stream":   true,
		"messages": []map[string]any{{"role": "user", "content": "long prompt"}},
	})
	if st != 200 {
		t.Fatalf("status=%d", st)
	}
	s := string(raw)
	if !strings.Contains(s, ": keepalive") || !strings.Contains(s, "data: [DONE]") {
		t.Fatalf("expected keepalive + [DONE], got %q", s)
	}
}

func TestGuard_DisconnectAbortsPendingPP(t *testing.T) {
	started := make(chan struct{}, 1)
	aborted := make(chan struct{}, 1)
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		select {
		case started <- struct{}{}:
		default:
		}
		select {
		case <-r.Context().Done():
			select {
			case aborted <- struct{}{}:
			default:
			}
		case <-time.After(3 * time.Second):
		}
	}))
	defer up.Close()

	g, err := New(up.URL, 65000, 32000)
	if err != nil {
		t.Fatal(err)
	}
	g.keepaliveInterval = 25 * time.Millisecond
	gs := httptest.NewServer(g)
	defer gs.Close()

	ctx, cancel := context.WithCancel(context.Background())
	body, _ := json.Marshal(map[string]any{
		"model":    "Qwen 4 - 35B",
		"stream":   true,
		"messages": []map[string]any{{"role": "user", "content": "abort me"}},
	})
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, gs.URL+"/v1/chat/completions", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("upstream did not receive request")
	}
	cancel()
	_ = resp.Body.Close()

	select {
	case <-aborted:
	case <-time.After(2 * time.Second):
		t.Fatalf("upstream did not abort when client disconnected during PP")
	}
}

func TestGuard_ZeroLLMInstantCompaction35K(t *testing.T) {
	m, up := newMockUpstream()
	defer up.Close()

	g, err := New(up.URL, 70000, 30000)
	if err != nil {
		t.Fatal(err)
	}
	g.Archive = archive.NewStore(t.TempDir())
	defer g.Close()
	gs := httptest.NewServer(g)
	defer gs.Close()

	sysPrompt := "SYSTEM_KV_PREFIX_MUST_STAY_UNTOUCHED"
	msgs := []map[string]any{
		{"role": "system", "content": sysPrompt},
		{"role": "user", "content": "Goal: fix internal/guard/guard.go compaction.\nMust always set NO_PROXY=127.0.0.1 and never mutate messages[0]."},
		{"role": "assistant", "content": "Checking internal/archive/archive.go now."},
		{"role": "tool", "content": "VERBATIM_ARCHIVE_MARKER_999\n" + strings.Repeat("X", 25000)},
		{"role": "user", "content": "Also inspect cmd/qwen4ctl/main.go and keep tests passing. " + strings.Repeat("P", 130000)},
		{"role": "assistant", "content": "tail-1"},
		{"role": "user", "content": "tail-2"},
		{"role": "assistant", "content": "tail-3"},
		{"role": "user", "content": "tail-4"},
	}

	t0 := time.Now()
	st, _ := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"messages": msgs,
	})
	elapsed := time.Since(t0)
	if st != 200 {
		t.Fatalf("status=%d", st)
	}
	if len(m.captured) != 1 {
		t.Fatalf("expected 0 upstream LLM summarization calls (total 1 call), got %d", len(m.captured))
	}
	if elapsed > 200*time.Millisecond {
		t.Fatalf("expected instant compaction (<50ms; <200ms with HTTP overhead), took %v", elapsed)
	}

	outMsgs := m.captured[0]["messages"].([]any)
	if outMsgs[0].(map[string]any)["content"].(string) != sysPrompt {
		t.Fatalf("messages[0] system prompt was mutated!")
	}
	seed := outMsgs[1].(map[string]any)["content"].(string)
	if len(seed) > maxDeterministicSeed {
		t.Fatalf("seed exceeded %d chars: %d", maxDeterministicSeed, len(seed))
	}
	for _, want := range []string{
		"internal/guard/guard.go",
		"internal/archive/archive.go",
		"NO_PROXY=127.0.0.1",
		"never mutate messages[0]",
		"recall_archive",
	} {
		if !strings.Contains(seed, want) {
			t.Fatalf("seed missing %q:\n%s", want, seed)
		}
	}

	snap := g.Stats.Snapshot()
	if snap.Compactions != 1 || len(snap.Events) == 0 || !strings.Contains(snap.Events[len(snap.Events)-1].Detail, "compact_ms=") {
		t.Fatalf("expected compaction event with compact_ms, got snap=%+v", snap)
	}

	// Verify dropped turns and tool outputs are 100% lossless in archive
	recalledTurn, err := g.Archive.Recall("", "cmd/qwen4ctl/main.go", "", 12000)
	if err != nil || !strings.Contains(recalledTurn, "cmd/qwen4ctl/main.go") {
		t.Fatalf("dropped turn not found in archive: %q err=%v", recalledTurn, err)
	}
	recalledTool, err := g.Archive.Recall("", "VERBATIM_ARCHIVE_MARKER_999", "", 12000)
	if err != nil || !strings.Contains(recalledTool, "VERBATIM_ARCHIVE_MARKER_999") {
		t.Fatalf("tool output not found in archive: %q err=%v", recalledTool, err)
	}
}

func TestGuard_StickyEpochCompaction(t *testing.T) {
	m, up := newMockUpstream()
	defer up.Close()

	g, err := New(up.URL, 70000, 30000)
	if err != nil {
		t.Fatal(err)
	}
	g.Archive = archive.NewStore(t.TempDir())
	defer g.Close()
	gs := httptest.NewServer(g)
	defer gs.Close()

	sysPrompt := "SYSTEM_STICKY_KV_PREFIX"
	history := []map[string]any{
		{"role": "system", "content": sysPrompt},
		{"role": "user", "content": "Goal: keep KV cache at 95%+ in internal/guard/guard.go."},
		{"role": "assistant", "content": "step1 " + strings.Repeat("A", 35000)},
		{"role": "user", "content": "step2 " + strings.Repeat("B", 35000)},
		{"role": "assistant", "content": "step3 " + strings.Repeat("C", 35000)},
		{"role": "user", "content": "step4 " + strings.Repeat("D", 35000)},
		{"role": "assistant", "content": "tail-1"},
		{"role": "user", "content": "tail-2"},
		{"role": "assistant", "content": "tail-3"},
		{"role": "user", "content": "tail-4"},
	}

	// Turn N: triggers initial epoch (CutIndex = 6)
	st, _ := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"messages": history,
	})
	if st != 200 {
		t.Fatalf("turn N status=%d", st)
	}
	if snap := g.Stats.Snapshot(); snap.Compactions != 1 {
		t.Fatalf("expected Compactions=1 after Turn N, got %d", snap.Compactions)
	}
	turnNMsgs := m.captured[0]["messages"].([]any)
	if len(turnNMsgs) != 7 {
		t.Fatalf("expected 7 messages ([sys, seed, ack, tail-1..4]), got %d", len(turnNMsgs))
	}
	prefixN, _ := json.Marshal(turnNMsgs[:3])
	fullTurnN, _ := json.Marshal(turnNMsgs)

	// Turns N+1, N+2, N+3: append normal turns below CompactAt; prefix must remain byte-for-byte identical
	for step := 1; step <= 3; step++ {
		history = append(history,
			map[string]any{"role": "assistant", "content": fmt.Sprintf("reply-%d", step)},
			map[string]any{"role": "user", "content": fmt.Sprintf("follow-up-%d", step)},
		)
		st, _ := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
			"model":    "Qwen 4 - 35B",
			"messages": history,
		})
		if st != 200 {
			t.Fatalf("turn N+%d status=%d", step, st)
		}
		if snap := g.Stats.Snapshot(); snap.Compactions != 1 {
			t.Fatalf("turn N+%d unexpectedly re-compacted: compactions=%d", step, snap.Compactions)
		}
		curMsgs := m.captured[step]["messages"].([]any)
		prefixCur, _ := json.Marshal(curMsgs[:3])
		if !bytes.Equal(prefixCur, prefixN) {
			t.Fatalf("turn N+%d prefix diverged!\nwant: %s\ngot:  %s", step, string(prefixN), string(prefixCur))
		}
		// Verify all previous tail messages up to len(turnNMsgs) are also byte-for-byte identical
		curShared, _ := json.Marshal(curMsgs[:len(turnNMsgs)])
		if !bytes.Equal(curShared, fullTurnN) {
			t.Fatalf("turn N+%d shared spliced suffix diverged from Turn N", step)
		}
	}

	// Turn N+4: tail grows >= CompactAt again -> advances to Epoch 2
	history = append(history,
		map[string]any{"role": "assistant", "content": "big-1 " + strings.Repeat("M", 65000)},
		map[string]any{"role": "user", "content": "big-2 " + strings.Repeat("N", 65000)},
		map[string]any{"role": "assistant", "content": "new-tail-1"},
		map[string]any{"role": "user", "content": "new-tail-2"},
		map[string]any{"role": "assistant", "content": "new-tail-3"},
		map[string]any{"role": "user", "content": "new-tail-4"},
	)
	st, _ = postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"messages": history,
	})
	if st != 200 {
		t.Fatalf("turn N+4 status=%d", st)
	}
	if snap := g.Stats.Snapshot(); snap.Compactions != 2 {
		t.Fatalf("expected Epoch 2 advancement (Compactions=2), got %d", snap.Compactions)
	}
	epoch2Msgs := m.captured[4]["messages"].([]any)
	prefix2, _ := json.Marshal(epoch2Msgs[:3])
	if bytes.Equal(prefix2, prefixN) {
		t.Fatalf("expected Epoch 2 seed to advance beyond Epoch 1")
	}

	// Turn N+5: sticks to Epoch 2 byte-for-byte
	history = append(history,
		map[string]any{"role": "assistant", "content": "after-epoch2-a"},
		map[string]any{"role": "user", "content": "after-epoch2-u"},
	)
	st, _ = postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"messages": history,
	})
	if st != 200 {
		t.Fatalf("turn N+5 status=%d", st)
	}
	if snap := g.Stats.Snapshot(); snap.Compactions != 2 {
		t.Fatalf("expected Compactions to stay 2 on Turn N+5, got %d", snap.Compactions)
	}
	curEpoch2Msgs := m.captured[5]["messages"].([]any)
	prefix2Cur, _ := json.Marshal(curEpoch2Msgs[:3])
	if !bytes.Equal(prefix2Cur, prefix2) {
		t.Fatalf("turn N+5 did not keep Epoch 2 byte-for-byte identical prefix")
	}

	// Verify Epoch 2 seed preserved original Goal from Turn 1 rather than overwriting with "[Context Compacted Summary]"
	epoch2Seed := epoch2Msgs[1].(map[string]any)["content"].(string)
	if !strings.Contains(epoch2Seed, "- Goal: Goal: keep KV cache at 95%+ in internal/guard/guard.go.") {
		t.Fatalf("Epoch 2 seed lost original Turn 1 Goal:\n%s", epoch2Seed)
	}
	if strings.Contains(epoch2Seed, "- Goal: [Context Compacted Summary]") {
		t.Fatalf("Epoch 2 seed overwrote Goal with previous seed header:\n%s", epoch2Seed)
	}
}

func TestGuard_CSRFOriginHostAndContentTypeHardening(t *testing.T) {
	_, up := newMockUpstream()
	defer up.Close()

	g, err := New(up.URL, 70000, 30000)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	gs := httptest.NewServer(g)
	defer gs.Close()

	// 1. Non-loopback Host header rejected with 403 when LoopbackOnly=true
	badHostReq := httptest.NewRequest(http.MethodGet, "http://evil.example.com:4026/api/guard/status", nil)
	badHostRec := httptest.NewRecorder()
	g.ServeHTTP(badHostRec, badHostReq)
	if badHostRec.Code != http.StatusForbidden {
		t.Fatalf("expected 403 for non-loopback Host, got %d", badHostRec.Code)
	}

	// 2. Cross-site Origin rejected with 403; matching localhost/127.0.0.1 Origin allowed
	for _, badOrigin := range []string{"https://evil.com", "http://evil.com:4026", "http://127.0.0.1:9999", "null"} {
		req, _ := http.NewRequest(http.MethodPost, gs.URL+"/api/guard/config", bytes.NewReader([]byte(`{"guard_enabled":false}`)))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Origin", badOrigin)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusForbidden {
			t.Fatalf("expected 403 for Origin=%q, got %d", badOrigin, resp.StatusCode)
		}
	}

	goodReq, _ := http.NewRequest(http.MethodPost, gs.URL+"/api/guard/config", bytes.NewReader([]byte(`{"guard_enabled":true}`)))
	goodReq.Header.Set("Content-Type", "application/json")
	goodReq.Header.Set("Origin", gs.URL)
	goodResp, err := http.DefaultClient.Do(goodReq)
	if err != nil {
		t.Fatal(err)
	}
	_ = goodResp.Body.Close()
	if goodResp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 for matching Origin=%q, got %d", gs.URL, goodResp.StatusCode)
	}

	// 3. CORS simple-request Content-Type (text/plain or empty) on POST endpoints rejected with 415
	for _, ep := range []string{"/api/guard/config", "/api/guard/test-ping", "/mcp", "/v1/chat/completions"} {
		for _, ct := range []string{"", "text/plain", "application/x-www-form-urlencoded"} {
			req, _ := http.NewRequest(http.MethodPost, gs.URL+ep, bytes.NewReader([]byte(`{}`)))
			if ct != "" {
				req.Header.Set("Content-Type", ct)
			}
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				t.Fatal(err)
			}
			_ = resp.Body.Close()
			if resp.StatusCode != http.StatusUnsupportedMediaType {
				t.Fatalf("expected 415 for POST %s Content-Type=%q, got %d", ep, ct, resp.StatusCode)
			}
		}
	}

	// 4. Dashboard sets security headers
	dResp, err := http.Get(gs.URL + "/dashboard")
	if err != nil {
		t.Fatal(err)
	}
	_ = dResp.Body.Close()
	if dResp.Header.Get("X-Content-Type-Options") != "nosniff" || dResp.Header.Get("X-Frame-Options") != "DENY" {
		t.Fatalf("missing security headers on /dashboard: %+v", dResp.Header)
	}
}

func TestGuard_SetTracesConcurrentRace(t *testing.T) {
	_, up := newMockUpstream()
	defer up.Close()

	g, err := New(up.URL, 70000, 30000)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	gs := httptest.NewServer(g)
	defer gs.Close()

	dir := t.TempDir()
	var wg sync.WaitGroup
	for i := 0; i < 6; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			for j := 0; j < 10; j++ {
				g.SetTraces(telemetry.NewStore(filepath.Join(dir, fmt.Sprintf("s-%d-%d", idx, j))))
			}
		}(i)
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 10; j++ {
				_, _ = postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
					"model":    "Qwen 4 - 35B",
					"messages": []map[string]any{{"role": "user", "content": "race check"}},
				})
				resp, err := http.Get(gs.URL + "/api/guard/traces?limit=10")
				if err == nil {
					_, _ = io.Copy(io.Discard, resp.Body)
					_ = resp.Body.Close()
				}
			}
		}()
	}
	wg.Wait()
}

func TestGuard_SSEErrorDoneAfterCompacting(t *testing.T) {
	_, up := newMockUpstream()
	upURL := up.URL
	up.Close() // Force upstream dial failure after compaction emits ": compacting"

	g, err := New(upURL, 70000, 16000)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	gs := httptest.NewServer(g)
	defer gs.Close()

	var msgs []map[string]any
	for i := 0; i < 8; i++ {
		msgs = append(msgs,
			map[string]any{"role": "user", "content": fmt.Sprintf("turn %d %s", i, strings.Repeat("a", 8000))},
			map[string]any{"role": "assistant", "content": fmt.Sprintf("reply %d %s", i, strings.Repeat("b", 8000))},
		)
	}
	msgs = append(msgs, map[string]any{"role": "user", "content": "final"})

	st, raw := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"stream":   true,
		"messages": msgs,
	})
	if st != http.StatusOK {
		t.Fatalf("expected 200 OK SSE stream after : compacting, got %d", st)
	}
	body := string(raw)
	if !strings.Contains(body, ": compacting") {
		t.Fatalf("expected : compacting frame, got %q", body)
	}
	if !strings.Contains(body, `"error"`) {
		t.Fatalf("expected SSE error frame on upstream failure, got %q", body)
	}
	if !strings.Contains(body, "data: [DONE]\n\n") {
		t.Fatalf("expected data: [DONE] terminator after SSE error frame, got %q", body)
	}
}

func TestGuard_APIKeyAuth(t *testing.T) {
	_, up := newMockUpstream()
	defer up.Close()

	g, err := New(up.URL, 70000, 30000)
	if err != nil {
		t.Fatal(err)
	}
	g.APIKey = "secret-test-key"
	defer g.Close()
	gs := httptest.NewServer(g)
	defer gs.Close()

	// Unauthenticated API/MCP routes must be rejected with 401
	for _, ep := range []string{"/api/guard/status", "/mcp"} {
		resp, err := http.Get(gs.URL + ep)
		if err != nil {
			t.Fatal(err)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusUnauthorized {
			t.Fatalf("expected 401 for unauthenticated %s, got %d", ep, resp.StatusCode)
		}
	}

	// Authenticated request succeeds
	req, _ := http.NewRequest(http.MethodGet, gs.URL+"/api/guard/status", nil)
	req.Header.Set("Authorization", "Bearer secret-test-key")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 with valid Bearer token, got %d", resp.StatusCode)
	}

	// Dashboard is gated too: without credentials it must not be served.
	dResp, err := http.Get(gs.URL + "/dashboard")
	if err != nil {
		t.Fatal(err)
	}
	_ = dResp.Body.Close()
	if dResp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 on unauthenticated /dashboard, got %d", dResp.StatusCode)
	}

	// ...and is served with the Bearer token.
	dReq, _ := http.NewRequest(http.MethodGet, gs.URL+"/dashboard", nil)
	dReq.Header.Set("Authorization", "Bearer secret-test-key")
	dResp, err = http.DefaultClient.Do(dReq)
	if err != nil {
		t.Fatal(err)
	}
	_ = dResp.Body.Close()
	if dResp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on authenticated /dashboard, got %d", dResp.StatusCode)
	}
}

func TestGuard_NonStreamErrorStatusAndNoSlotSave(t *testing.T) {
	t.Setenv("QWEN4_SELF_HEAL", "0")
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "loading model", http.StatusServiceUnavailable)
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

	reqBody, _ := json.Marshal(map[string]any{
		"model":    "Qwen 4 - 35B",
		"messages": []map[string]any{{"role": "user", "content": "hello"}},
	})
	req, _ := http.NewRequest(http.MethodPost, gs.URL+"/v1/chat/completions", bytes.NewReader(reqBody))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Session-ID", "sess_err_503")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("expected 503, got %d", resp.StatusCode)
	}

	trResp, err := http.Get(gs.URL + "/api/guard/traces?limit=10")
	if err != nil {
		t.Fatal(err)
	}
	defer trResp.Body.Close()
	var trOut struct {
		Traces []telemetry.TraceRecord `json:"traces"`
	}
	if err := json.NewDecoder(trResp.Body).Decode(&trOut); err != nil {
		t.Fatal(err)
	}
	if len(trOut.Traces) != 1 || trOut.Traces[0].StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("expected trace with status_code=503, got %+v", trOut.Traces)
	}

	g.slotMu.Lock()
	_, scheduled := g.slotIdleTimers["sess_err_503"]
	g.slotMu.Unlock()
	if scheduled {
		t.Fatalf("did not expect slot save timer scheduled on 503 response")
	}
}

func TestGuard_SSEMidStreamEOFEmitsDone(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"))
		// Close without sending data: [DONE]
	}))
	defer up.Close()

	g, err := New(up.URL, 70000, 30000)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	gs := httptest.NewServer(g)
	defer gs.Close()

	st, raw := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"stream":   true,
		"messages": []map[string]any{{"role": "user", "content": "hello"}},
	})
	if st != http.StatusOK {
		t.Fatalf("expected 200, got %d", st)
	}
	if !strings.Contains(string(raw), "data: [DONE]\n\n") {
		t.Fatalf("expected fallback data: [DONE] on mid-stream EOF, got %q", string(raw))
	}
}

func TestGuard_StrataModelAliasing(t *testing.T) {
	var seenModel string
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"qwen4-35b-a3b-ud-q3_k_xl","object":"model","status":{"value":"loaded"},"max_model_len":80000}]}`))
		case "/v1/chat/completions":
			raw, _ := io.ReadAll(r.Body)
			var req map[string]any
			_ = json.Unmarshal(raw, &req)
			seenModel, _ = req["model"].(string)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"1","choices":[{"message":{"role":"assistant","content":"ok"}}],"usage":{"prompt_tokens":10,"completion_tokens":2}}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer up.Close()

	g, err := New(up.URL, 80000, 40000)
	if err != nil {
		t.Fatal(err)
	}
	g.Backend = "strata"
	g.UpstreamModel = "qwen4-35b-a3b-ud-q3_k_xl"
	g.ClientModel = "Qwen 4 - 35B"
	defer g.Close()
	gs := httptest.NewServer(g)
	defer gs.Close()

	resp, err := http.Get(gs.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	modelsBody, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if !strings.Contains(string(modelsBody), `"id":"Qwen 4 - 35B"`) {
		t.Fatalf("expected /v1/models to alias upstream model to Qwen 4 - 35B, got %s", string(modelsBody))
	}

	st, _ := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"stream":   false,
		"messages": []map[string]any{{"role": "user", "content": "hi"}},
	})
	if st != http.StatusOK {
		t.Fatalf("expected 200, got %d", st)
	}
	if seenModel != "qwen4-35b-a3b-ud-q3_k_xl" {
		t.Fatalf("expected upstream model qwen4-35b-a3b-ud-q3_k_xl, got %q", seenModel)
	}
}
