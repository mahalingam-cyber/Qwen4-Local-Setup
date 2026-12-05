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

func TestGuard_SelfHealToolCallJSON(t *testing.T) {
	var callCount atomic.Int32
	var secondReq map[string]any

	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := callCount.Add(1)
		raw, _ := io.ReadAll(r.Body)
		var reqObj map[string]any
		_ = json.Unmarshal(raw, &reqObj)

		w.Header().Set("Content-Type", "application/json")
		if n == 1 {
			// Broken JSON in tool_calls[0].function.arguments
			_, _ = w.Write([]byte(`{
				"choices": [{
					"message": {
						"role": "assistant",
						"tool_calls": [{
							"id": "call_1",
							"type": "function",
							"function": {"name": "read_file", "arguments": "{\"path\": \"main.go\""}
						}]
					}
				}]
			}`))
			return
		}
		secondReq = reqObj
		// Valid JSON on retry
		_, _ = w.Write([]byte(`{
			"choices": [{
				"message": {
					"role": "assistant",
					"tool_calls": [{
						"id": "call_1",
						"type": "function",
						"function": {"name": "read_file", "arguments": "{\"path\": \"main.go\"}"}
					}]
				}
			}]
		}`))
	}))
	defer up.Close()

	g, err := New(up.URL, 65000, 42000)
	if err != nil {
		t.Fatal(err)
	}
	gs := httptest.NewServer(g)
	defer gs.Close()

	st, raw := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":       "Qwen 4 - 35B",
		"temperature": 0.6,
		"messages":    []map[string]any{{"role": "user", "content": "read main.go"}},
	})
	if st != 200 {
		t.Fatalf("status=%d, want 200", st)
	}
	if callCount.Load() != 2 {
		t.Fatalf("expected 2 upstream calls (initial + 1 retry), got %d", callCount.Load())
	}
	if hasInvalidToolCallJSON(raw) {
		t.Fatalf("expected healed valid JSON in response, got %s", string(raw))
	}
	if secondReq["temperature"] != 0.1 {
		t.Fatalf("expected retry temperature=0.1, got %v", secondReq["temperature"])
	}
	msgs := secondReq["messages"].([]any)
	lastMsg := msgs[len(msgs)-1].(map[string]any)
	if lastMsg["role"] != "system" || !strings.Contains(lastMsg["content"].(string), "strict valid JSON") {
		t.Fatalf("expected appended system self-heal instruction, got %+v", lastMsg)
	}
	if snap := g.Stats.Snapshot(); snap.ValidationRetries != 1 {
		t.Fatalf("expected ValidationRetries=1, got %d", snap.ValidationRetries)
	}
}

func TestGuard_SelfHealFallsBackWhenRetryAlsoInvalid(t *testing.T) {
	var callCount atomic.Int32
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		callCount.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"choices": [{
				"message": {
					"role": "assistant",
					"tool_calls": [{
						"id": "call_1",
						"type": "function",
						"function": {"name": "read_file", "arguments": "{broken"}
					}]
				}
			}]
		}`))
	}))
	defer up.Close()

	g, _ := New(up.URL, 65000, 42000)
	gs := httptest.NewServer(g)
	defer gs.Close()

	st, raw := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"messages": []map[string]any{{"role": "user", "content": "read"}},
	})
	if st != 200 {
		t.Fatalf("expected 200 fallback, got %d", st)
	}
	if callCount.Load() != 2 {
		t.Fatalf("expected exactly 2 calls (initial + 1 retry), got %d", callCount.Load())
	}
	if !strings.Contains(string(raw), "{broken") {
		t.Fatalf("expected original response fallback, got %s", string(raw))
	}
}
