package guard

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func TestGuard_CloudEscalationDisabledByDefault(t *testing.T) {
	t.Setenv("CLOUD_API_URL", "")
	t.Setenv("CLOUD_API_KEY", "")

	m, up := newMockUpstream()
	defer up.Close()

	g, err := New(up.URL, 65000, 42000)
	if err != nil {
		t.Fatal(err)
	}
	gs := httptest.NewServer(g)
	defer gs.Close()

	// Normal and 3-strike loop requests stay local when cloud is unconfigured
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
	st, _ := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"messages": loopMsgs,
	})
	if st != 200 || len(m.captured) != 1 {
		t.Fatalf("expected local handling (200, 1 call), got st=%d calls=%d", st, len(m.captured))
	}
	if snap := g.Stats.Snapshot(); snap.CloudEscalations != 0 {
		t.Fatalf("expected CloudEscalations=0, got %d", snap.CloudEscalations)
	}

	// Explicit cloud-escalate without creds returns 503
	st, _ = postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "cloud-escalate",
		"messages": []map[string]any{{"role": "user", "content": "help"}},
	})
	if st != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 when cloud unconfigured, got %d", st)
	}
}

func TestGuard_CloudEscalationWhenConfigured(t *testing.T) {
	var cloudCalls atomic.Int32
	var gotAuth, gotModel string
	const secretKey = "sk-secret-cloud-token-xyz"

	cloudSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cloudCalls.Add(1)
		gotAuth = r.Header.Get("Authorization")
		raw, _ := io.ReadAll(r.Body)
		var obj map[string]any
		_ = json.Unmarshal(raw, &obj)
		gotModel, _ = obj["model"].(string)

		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"cloud answer"}}]}`))
	}))
	defer cloudSrv.Close()

	t.Setenv("CLOUD_API_URL", cloudSrv.URL)
	t.Setenv("CLOUD_API_KEY", secretKey)
	t.Setenv("CLOUD_MODEL", "cloud-pro-model")
	t.Setenv("CLOUD_ON_LOOP", "true")

	m, up := newMockUpstream()
	defer up.Close()

	g, err := New(up.URL, 65000, 42000)
	if err != nil {
		t.Fatal(err)
	}
	gs := httptest.NewServer(g)
	defer gs.Close()

	// Normal turn stays local
	st, _ := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"messages": []map[string]any{{"role": "user", "content": "normal"}},
	})
	if st != 200 || cloudCalls.Load() != 0 || len(m.captured) != 1 {
		t.Fatalf("normal turn should stay local: st=%d cloud=%d local=%d", st, cloudCalls.Load(), len(m.captured))
	}

	// Explicit cloud-escalate routes to cloud
	st, raw := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "cloud-escalate",
		"messages": []map[string]any{{"role": "user", "content": "hard bug"}},
	})
	if st != 200 || cloudCalls.Load() != 1 || !strings.Contains(string(raw), "cloud answer") {
		t.Fatalf("cloud-escalate failed: st=%d cloud=%d raw=%s", st, cloudCalls.Load(), string(raw))
	}
	if gotAuth != "Bearer "+secretKey || gotModel != "cloud-pro-model" {
		t.Fatalf("unexpected cloud auth/model: auth=%q model=%q", gotAuth, gotModel)
	}

	// 3-strike loop triggers cloud escalation when CLOUD_ON_LOOP=true
	tc := []map[string]any{{"function": map[string]any{"name": "edit_file", "arguments": `{"path":"b.go"}`}}}
	loopMsgs := []map[string]any{
		{"role": "user", "content": "fix"},
		{"role": "assistant", "tool_calls": tc},
		{"role": "tool", "content": "err"},
		{"role": "assistant", "tool_calls": tc},
		{"role": "tool", "content": "err"},
		{"role": "assistant", "tool_calls": tc},
		{"role": "tool", "content": "err"},
	}
	st, raw = postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"messages": loopMsgs,
	})
	if st != 200 || cloudCalls.Load() != 2 || !strings.Contains(string(raw), "cloud answer") {
		t.Fatalf("loop escalation failed: st=%d cloud=%d raw=%s", st, cloudCalls.Load(), string(raw))
	}

	// /api/guard/status must show CloudEscalations=2 and NEVER leak CLOUD_API_KEY
	resp, err := http.Get(gs.URL + "/api/guard/status")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	statusRaw, _ := io.ReadAll(resp.Body)
	if strings.Contains(string(statusRaw), secretKey) {
		t.Fatalf("CLOUD_API_KEY leaked in /api/guard/status!")
	}
	var statusObj StatusResponse
	_ = json.Unmarshal(statusRaw, &statusObj)
	if statusObj.Guard.CloudEscalations != 2 {
		t.Fatalf("expected CloudEscalations=2, got %d", statusObj.Guard.CloudEscalations)
	}
}
