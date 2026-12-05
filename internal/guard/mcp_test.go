package guard

import (
	"encoding/json"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestGuard_MCPEndpoint(t *testing.T) {
	_, up := newMockUpstream()
	defer up.Close()

	g, err := New(up.URL, 65000, 42000)
	if err != nil {
		t.Fatal(err)
	}
	gs := httptest.NewServer(g)
	defer gs.Close()

	// 1. initialize
	st, raw := postJSON(t, gs.URL+"/mcp", map[string]any{
		"jsonrpc": "2.0",
		"id":      1,
		"method":  "initialize",
	})
	if st != 200 || !strings.Contains(string(raw), `"protocolVersion"`) {
		t.Fatalf("initialize failed: st=%d raw=%s", st, string(raw))
	}

	// 2. tools/list
	st, raw = postJSON(t, gs.URL+"/mcp", map[string]any{
		"jsonrpc": "2.0",
		"id":      2,
		"method":  "tools/list",
	})
	if st != 200 || !strings.Contains(string(raw), `"get_runtime_health"`) {
		t.Fatalf("tools/list failed: st=%d raw=%s", st, string(raw))
	}

	// 3. tools/call -> get_runtime_health
	st, raw = postJSON(t, gs.URL+"/mcp", map[string]any{
		"jsonrpc": "2.0",
		"id":      3,
		"method":  "tools/call",
		"params":  map[string]any{"name": "get_runtime_health"},
	})
	if st != 200 {
		t.Fatalf("tools/call failed: st=%d raw=%s", st, string(raw))
	}
	var resp struct {
		Result struct {
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
			IsError bool `json:"isError"`
		} `json:"result"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		t.Fatalf("unmarshal failed: %v", err)
	}
	if resp.Result.IsError || len(resp.Result.Content) == 0 {
		t.Fatalf("unexpected tools/call result: %+v", resp.Result)
	}
	if !strings.Contains(resp.Result.Content[0].Text, `"active_model"`) {
		t.Fatalf("expected StatusResponse JSON in tool output, got %s", resp.Result.Content[0].Text)
	}
}
