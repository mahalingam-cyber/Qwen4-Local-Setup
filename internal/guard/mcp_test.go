package guard

import (
	"encoding/json"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/qwen4-local/qwen4ctl/internal/archive"
)

func TestGuard_MCPEndpoint(t *testing.T) {
	_, up := newMockUpstream()
	defer up.Close()

	g, err := New(up.URL, 100000, 30000)
	if err != nil {
		t.Fatal(err)
	}
	g.Archive = archive.NewStore(t.TempDir())
	defer g.Close()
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
	if st != 200 || !strings.Contains(string(raw), `"get_runtime_health"`) || !strings.Contains(string(raw), `"recall_archive"`) {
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

	// 4. tools/call -> recall_archive by ref & query & path-traversal rejection
	ref, _, err := g.Archive.SaveToolOutput("sess_mcp_test", "line1\nSECRET_RECALL_LINE\nline3")
	if err != nil {
		t.Fatal(err)
	}
	st, raw = postJSON(t, gs.URL+"/mcp", map[string]any{
		"jsonrpc": "2.0",
		"id":      4,
		"method":  "tools/call",
		"params": map[string]any{
			"name":      "recall_archive",
			"arguments": map[string]any{"ref": ref},
		},
	})
	if st != 200 || !strings.Contains(string(raw), "SECRET_RECALL_LINE") {
		t.Fatalf("recall_archive by ref failed: st=%d raw=%s", st, string(raw))
	}

	st, raw = postJSON(t, gs.URL+"/mcp", map[string]any{
		"jsonrpc": "2.0",
		"id":      5,
		"method":  "tools/call",
		"params": map[string]any{
			"name":      "recall_archive",
			"arguments": map[string]any{"query": "SECRET_RECALL_LINE", "session_id": "sess_mcp_test"},
		},
	})
	if st != 200 || !strings.Contains(string(raw), "SECRET_RECALL_LINE") {
		t.Fatalf("recall_archive by query failed: st=%d raw=%s", st, string(raw))
	}

	st, raw = postJSON(t, gs.URL+"/mcp", map[string]any{
		"jsonrpc": "2.0",
		"id":      6,
		"method":  "tools/call",
		"params": map[string]any{
			"name":      "recall_archive",
			"arguments": map[string]any{"ref": "../../etc/passwd"},
		},
	})
	if st != 200 || !strings.Contains(string(raw), `"isError":true`) {
		t.Fatalf("expected path traversal rejection with isError:true, got st=%d raw=%s", st, string(raw))
	}
}
