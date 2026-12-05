package guard

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/qwen4-local/qwen4ctl/internal/memory"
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
		if upPath != "GET /metrics" {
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
	gs := httptest.NewServer(g)
	defer gs.Close()

	// Trigger compaction on a session with workspace path in system prompt
	bigMsgs := []map[string]any{{"role": "system", "content": "cwd: /home/dev/awesome-app"}}
	for i := 0; i < 6; i++ {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		bigMsgs = append(bigMsgs, map[string]any{"role": role, "content": strings.Repeat("Z", 26000)})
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
	if !strings.Contains(sysContent, "[Restored Project Memory]") || !strings.Contains(sysContent, "compacted summary") {
		t.Fatalf("expected restored project memory in system prompt, got %q", sysContent)
	}
}
