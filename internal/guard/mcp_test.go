package guard

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/qwen4-local/qwen4ctl/internal/archive"
)

func TestGuard_MCPEndpoint(t *testing.T) {
	_, up := newMockUpstream()
	defer up.Close()

	// Mock code-index-mcp (:4028) server
	ciSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var req struct {
			ID     any            `json:"id"`
			Method string         `json:"method"`
			Params map[string]any `json:"params"`
		}
		_ = json.Unmarshal(raw, &req)
		w.Header().Set("Content-Type", "application/json")
		switch req.Method {
		case "tools/list":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"jsonrpc": "2.0",
				"id":      req.ID,
				"result": map[string]any{
					"tools": []map[string]any{
						{"name": "repo_map", "description": "repo tree", "inputSchema": map[string]any{"type": "object"}},
						{"name": "search_symbols", "description": "symbol search", "inputSchema": map[string]any{"type": "object"}},
						{"name": "get_slice", "description": "file slice", "inputSchema": map[string]any{"type": "object"}},
						{"name": "custom_index_tool", "description": "dynamic tool", "inputSchema": map[string]any{"type": "object"}},
					},
				},
			})
		case "tools/call":
			toolName, _ := req.Params["name"].(string)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"jsonrpc": "2.0",
				"id":      req.ID,
				"result": map[string]any{
					"content": []map[string]any{{"type": "text", "text": "proxied:" + toolName}},
					"isError": false,
				},
			})
		}
	}))
	defer ciSrv.Close()

	g, err := New(up.URL, 100000, 30000)
	if err != nil {
		t.Fatal(err)
	}
	g.CodeIndexMCPURL = ciSrv.URL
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

	// 2. tools/list exposes all 5 unified tools
	st, raw = postJSON(t, gs.URL+"/mcp", map[string]any{
		"jsonrpc": "2.0",
		"id":      2,
		"method":  "tools/list",
	})
	for _, want := range []string{`"get_runtime_health"`, `"recall_archive"`, `"repo_map"`, `"search_symbols"`, `"get_slice"`} {
		if st != 200 || !strings.Contains(string(raw), want) {
			t.Fatalf("tools/list missing %s: st=%d raw=%s", want, st, string(raw))
		}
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
	if st != 200 || !strings.Contains(string(raw), "SECRET_RECALL_LINE") || !strings.Contains(string(raw), "elapsed_ms=") {
		t.Fatalf("recall_archive by ref failed: st=%d raw=%s", st, string(raw))
	}
	snap := g.Stats.Snapshot()
	foundRecallEvent := false
	for _, ev := range snap.Events {
		if ev.Type == "recall" && strings.Contains(ev.Detail, "ref="+ref) && strings.Contains(ev.Detail, "ms") {
			foundRecallEvent = true
			break
		}
	}
	if !foundRecallEvent {
		t.Fatalf("expected recall event in Guard.Stats, got %+v", snap.Events)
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

	// 4b. Verify recall_archive strictly respects max_chars even with header
	st, raw = postJSON(t, gs.URL+"/mcp", map[string]any{
		"jsonrpc": "2.0",
		"id":      41,
		"method":  "tools/call",
		"params": map[string]any{
			"name":      "recall_archive",
			"arguments": map[string]any{"ref": ref, "max_chars": 90},
		},
	})
	if st != 200 {
		t.Fatalf("recall_archive max_chars=90 status=%d", st)
	}
	var capResp struct {
		Result struct {
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
		} `json:"result"`
	}
	if err := json.Unmarshal(raw, &capResp); err != nil || len(capResp.Result.Content) == 0 {
		t.Fatalf("unmarshal capResp failed: %v", err)
	}
	if len(capResp.Result.Content[0].Text) > 90 {
		t.Fatalf("recall_archive exceeded max_chars=90: got len=%d", len(capResp.Result.Content[0].Text))
	}

	// 4c. Invalid JSON parse error must include "id":null per JSON-RPC 2.0
	badResp, err := http.Post(gs.URL+"/mcp", "application/json", strings.NewReader("{bad"))
	if err != nil {
		t.Fatal(err)
	}
	badRaw, _ := io.ReadAll(badResp.Body)
	_ = badResp.Body.Close()
	if !strings.Contains(string(badRaw), `"id":null`) {
		t.Fatalf("expected \"id\":null on parse error, got %s", string(badRaw))
	}

	// 5. tools/call proxied to code-index-mcp (including dynamically discovered tools)
	for _, toolName := range []string{"repo_map", "search_symbols", "get_slice", "custom_index_tool"} {
		st, raw = postJSON(t, gs.URL+"/mcp", map[string]any{
			"jsonrpc": "2.0",
			"id":      7,
			"method":  "tools/call",
			"params": map[string]any{
				"name":      toolName,
				"arguments": map[string]any{"repo_path": "/tmp"},
			},
		})
		if st != 200 || !strings.Contains(string(raw), "proxied:"+toolName) {
			t.Fatalf("proxy tools/call %s failed: st=%d raw=%s", toolName, st, string(raw))
		}
	}

	// 6. Graceful degradation when code-index-mcp is unreachable
	ciSrv.Close()
	g2, err := New(up.URL, 100000, 30000)
	if err != nil {
		t.Fatal(err)
	}
	g2.CodeIndexMCPURL = ciSrv.URL
	defer g2.Close()
	gs2 := httptest.NewServer(g2)
	defer gs2.Close()

	st, raw = postJSON(t, gs2.URL+"/mcp", map[string]any{
		"jsonrpc": "2.0",
		"id":      8,
		"method":  "tools/list",
	})
	if st != 200 || !strings.Contains(string(raw), `"get_runtime_health"`) || !strings.Contains(string(raw), `"recall_archive"`) {
		t.Fatalf("expected local 2 tools when code-index-mcp is down, got st=%d raw=%s", st, string(raw))
	}
	if strings.Contains(string(raw), `"repo_map"`) {
		t.Fatalf("did not expect repo_map when code-index-mcp is unreachable: %s", string(raw))
	}
	st, raw = postJSON(t, gs2.URL+"/mcp", map[string]any{
		"jsonrpc": "2.0",
		"id":      9,
		"method":  "tools/call",
		"params": map[string]any{
			"name":      "repo_map",
			"arguments": map[string]any{"repo_path": "/tmp"},
		},
	})
	if st != 200 || !strings.Contains(string(raw), `"isError":true`) {
		t.Fatalf("expected isError:true when code-index-mcp unreachable, got st=%d raw=%s", st, string(raw))
	}
}
