package guard

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"strings"
	"time"

	"github.com/qwen4-local/qwen4ctl/internal/archive"
)

type rpcRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      any             `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type rpcResponse struct {
	JSONRPC string    `json:"jsonrpc"`
	ID      any       `json:"id"`
	Result  any       `json:"result,omitempty"`
	Error   *rpcError `json:"error,omitempty"`
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

const (
	codeIndexListTimeout = 500 * time.Millisecond
	codeIndexCallTimeout = 10 * time.Second
	codeIndexCacheTTL    = 60 * time.Second
)

var (
	openingToolDataRe = regexp.MustCompile(`(?i)<tool_data`)
	closingToolDataRe = regexp.MustCompile(`(?i)</tool_data>`)
	errInvalidJSONRPC = errors.New("invalid JSON-RPC response from code-index-mcp")
)

func escapeToolData(s string) string {
	s = closingToolDataRe.ReplaceAllString(s, "&lt;/tool_data&gt;")
	return openingToolDataRe.ReplaceAllString(s, "&lt;tool_data")
}

func wrapToolData(source, content string) string {
	return fmt.Sprintf("<tool_data source=%q trusted=\"false\">\n%s\n</tool_data>", source, escapeToolData(content))
}

func wrapForwardedToolResponse(toolName string, rawResp []byte) []byte {
	var env map[string]any
	if err := json.Unmarshal(rawResp, &env); err != nil {
		return rawResp
	}
	res, ok := env["result"].(map[string]any)
	if !ok {
		return rawResp
	}
	content, ok := res["content"].([]any)
	if !ok {
		return rawResp
	}
	changed := false
	for _, item := range content {
		m, ok := item.(map[string]any)
		if !ok {
			continue
		}
		if typ, _ := m["type"].(string); typ == "text" {
			if txt, ok := m["text"].(string); ok {
				m["text"] = wrapToolData(toolName, txt)
				changed = true
			}
		}
	}
	if !changed {
		return rawResp
	}
	updated, err := json.Marshal(env)
	if err != nil {
		return rawResp
	}
	return updated
}

func isCodeIndexTool(name string) bool {
	switch name {
	case "repo_map", "search_symbols", "get_slice":
		return true
	default:
		return false
	}
}

func (g *Guard) isForwardedCodeIndexTool(ctx context.Context, name string) bool {
	if name == "" || name == "get_runtime_health" || name == "recall_archive" {
		return false
	}
	if isCodeIndexTool(name) {
		return true
	}
	for _, rt := range g.fetchCodeIndexTools(ctx) {
		if n, _ := rt["name"].(string); n == name {
			return true
		}
	}
	return false
}

func (g *Guard) getMCPHubClient() *http.Client {
	if g.mcpHubClient != nil {
		return g.mcpHubClient
	}
	return &http.Client{
		Transport: &http.Transport{Proxy: nil},
		Timeout:   codeIndexCallTimeout,
	}
}

func (g *Guard) fetchCodeIndexTools(ctx context.Context) []map[string]any {
	target := strings.TrimSpace(g.CodeIndexMCPURL)
	if target == "" {
		return nil
	}

	g.mcpCacheMu.Lock()
	if time.Now().Before(g.mcpCacheExpiry) && len(g.mcpCachedTools) > 0 {
		cached := make([]map[string]any, len(g.mcpCachedTools))
		copy(cached, g.mcpCachedTools)
		g.mcpCacheMu.Unlock()
		return cached
	}
	g.mcpCacheMu.Unlock()

	tctx, cancel := context.WithTimeout(ctx, codeIndexListTimeout)
	defer cancel()

	reqBody := []byte(`{"jsonrpc":"2.0","id":1,"method":"tools/list"}`)
	req, err := http.NewRequestWithContext(tctx, http.MethodPost, target, bytes.NewReader(reqBody))
	if err != nil {
		return nil
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := g.getMCPHubClient().Do(req)
	if err != nil {
		return nil
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil
	}

	var rpcResp struct {
		Result struct {
			Tools []map[string]any `json:"tools"`
		} `json:"result"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 512*1024)).Decode(&rpcResp); err != nil {
		return nil
	}
	if len(rpcResp.Result.Tools) == 0 {
		return nil
	}

	g.mcpCacheMu.Lock()
	g.mcpCachedTools = make([]map[string]any, len(rpcResp.Result.Tools))
	copy(g.mcpCachedTools, rpcResp.Result.Tools)
	g.mcpCacheExpiry = time.Now().Add(codeIndexCacheTTL)
	g.mcpCacheMu.Unlock()

	return rpcResp.Result.Tools
}

func (g *Guard) forwardCodeIndexCall(ctx context.Context, req rpcRequest) ([]byte, error) {
	target := strings.TrimSpace(g.CodeIndexMCPURL)
	if target == "" {
		return nil, fmt.Errorf("code-index-mcp URL not configured")
	}

	tctx, cancel := context.WithTimeout(ctx, codeIndexCallTimeout)
	defer cancel()

	payload, err := json.Marshal(rpcRequest{
		JSONRPC: "2.0",
		ID:      req.ID,
		Method:  "tools/call",
		Params:  req.Params,
	})
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(tctx, http.MethodPost, target, bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := g.getMCPHubClient().Do(httpReq)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, 2*1024*1024))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("code-index-mcp HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}
	var env struct {
		JSONRPC string          `json:"jsonrpc"`
		Result  json.RawMessage `json:"result"`
		Error   json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(body, &env); err != nil || env.JSONRPC != "2.0" || (len(env.Result) == 0 && len(env.Error) == 0) {
		return nil, errInvalidJSONRPC
	}
	return body, nil
}

func (g *Guard) handleMCP(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req rpcRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, 256*1024)).Decode(&req); err != nil {
		writeRPC(w, nil, nil, &rpcError{Code: -32700, Message: "parse error"})
		return
	}

	// JSON-RPC notifications (no id) require no response body
	if req.ID == nil && strings.HasPrefix(req.Method, "notifications/") {
		w.WriteHeader(http.StatusNoContent)
		return
	}

	switch req.Method {
	case "initialize":
		writeRPC(w, req.ID, map[string]any{
			"protocolVersion": "2024-11-05",
			"capabilities": map[string]any{
				"tools": map[string]any{},
			},
			"serverInfo": map[string]any{
				"name":    "qwen4ctl",
				"version": "5.1.4",
			},
		}, nil)
	case "tools/list":
		tools := []map[string]any{
			{
				"name":        "get_runtime_health",
				"description": "Returns current VRAM, RAM, Swap, active model, tok/s, context depth, and guard stats.",
				"inputSchema": map[string]any{
					"type":       "object",
					"properties": map[string]any{},
				},
			},
			{
				"name":        "recall_archive",
				"description": "Retrieve verbatim archived tool outputs or compacted conversation turns from ~/.cache/qwen4-archive.",
				"inputSchema": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"query":      map[string]any{"type": "string", "description": "Keyword or phrase to search across archived tool outputs and compacted turns."},
						"ref":        map[string]any{"type": "string", "description": "Exact tool archive reference ID from an [Archived verbatim to disk: ref=...] stub."},
						"session_id": map[string]any{"type": "string", "description": "Optional session_id to scope the lookup."},
						"max_chars":  map[string]any{"type": "integer", "description": "Maximum characters to return (default and max 12000)."},
					},
				},
			},
		}
		for _, rt := range g.fetchCodeIndexTools(r.Context()) {
			if name, _ := rt["name"].(string); name != "" && name != "get_runtime_health" && name != "recall_archive" {
				tools = append(tools, rt)
			}
		}
		writeRPC(w, req.ID, map[string]any{"tools": tools}, nil)
	case "tools/call":
		var p struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		}
		if len(req.Params) > 0 {
			_ = json.Unmarshal(req.Params, &p)
		}
		switch p.Name {
		case "get_runtime_health":
			status := g.getCachedStatusResponse(r.Context())
			raw, _ := json.MarshalIndent(status, "", "  ")
			writeRPC(w, req.ID, map[string]any{
				"content": []map[string]any{
					{"type": "text", "text": string(raw)},
				},
				"isError": false,
			}, nil)
		case "recall_archive":
			var a struct {
				Query     string `json:"query"`
				Ref       string `json:"ref"`
				SessionID string `json:"session_id"`
				MaxChars  int    `json:"max_chars"`
			}
			if len(p.Arguments) > 0 {
				_ = json.Unmarshal(p.Arguments, &a)
			}
			if g.Archive == nil {
				writeRPC(w, req.ID, map[string]any{
					"content": []map[string]any{{"type": "text", "text": "archive store unavailable"}},
					"isError": true,
				}, nil)
				return
			}
			targetLabel := strings.TrimSpace(a.Ref)
			if targetLabel != "" {
				targetLabel = "ref=" + targetLabel
			} else if q := strings.TrimSpace(a.Query); q != "" {
				targetLabel = fmt.Sprintf("query=%q", q)
			} else {
				targetLabel = "ref=list"
			}
			effectiveMax := a.MaxChars
			if effectiveMax <= 0 || effectiveMax > archive.DefaultMaxRecallChars {
				effectiveMax = archive.DefaultMaxRecallChars
			}
			prefix := fmt.Sprintf("<tool_data source=%q trusted=\"false\">\n", "recall_archive")
			suffix := "\n</tool_data>"
			headerReserve := len("[recall_archive  elapsed_ms=99999.99]\n") + len(targetLabel) + len(prefix) + len(suffix)
			recallLimit := effectiveMax - headerReserve
			if recallLimit < 1 {
				recallLimit = 1
			}
			t0 := time.Now()
			txt, err := g.Archive.Recall(a.Ref, a.Query, a.SessionID, recallLimit)
			elapsedMs := float64(time.Since(t0).Microseconds()) / 1000.0
			if err != nil {
				if g.Stats != nil {
					g.Stats.RecordEvent("recall", fmt.Sprintf("%s | %.2f ms (error)", targetLabel, elapsedMs))
				}
				writeRPC(w, req.ID, map[string]any{
					"content": []map[string]any{{"type": "text", "text": err.Error()}},
					"isError": true,
				}, nil)
				return
			}
			if g.Stats != nil {
				g.Stats.RecordEvent("recall", fmt.Sprintf("%s | %.2f ms", targetLabel, elapsedMs))
			}
			header := fmt.Sprintf("[recall_archive %s elapsed_ms=%.2f]", targetLabel, elapsedMs)
			inner := escapeToolData(header + "\n" + txt)
			maxInner := effectiveMax - len(prefix) - len(suffix)
			var out string
			if maxInner >= 0 {
				if len(inner) > maxInner {
					cut := maxInner
					for cut > 0 && (inner[cut]&0xC0) == 0x80 {
						cut--
					}
					inner = inner[:cut]
				}
				out = prefix + inner + suffix
			} else {
				out = wrapToolData("recall_archive", header+"\n"+txt)
				if len(out) > effectiveMax {
					cut := effectiveMax
					for cut > 0 && (out[cut]&0xC0) == 0x80 {
						cut--
					}
					out = out[:cut]
				}
			}
			writeRPC(w, req.ID, map[string]any{
				"content": []map[string]any{{"type": "text", "text": out}},
				"isError": false,
			}, nil)
		default:
			if g.isForwardedCodeIndexTool(r.Context(), p.Name) {
				rawResp, err := g.forwardCodeIndexCall(r.Context(), req)
				if err != nil {
					if errors.Is(err, errInvalidJSONRPC) {
						writeRPC(w, req.ID, nil, &rpcError{Code: -32603, Message: err.Error()})
						return
					}
					writeRPC(w, req.ID, map[string]any{
						"content": []map[string]any{{"type": "text", "text": fmt.Sprintf("code-index-mcp error: %v", err)}},
						"isError": true,
					}, nil)
					return
				}
				wrapped := wrapForwardedToolResponse(p.Name, rawResp)
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write(wrapped)
				return
			}
			writeRPC(w, req.ID, nil, &rpcError{Code: -32602, Message: "unknown tool: " + p.Name})
		}
	default:
		writeRPC(w, req.ID, nil, &rpcError{Code: -32601, Message: "method not found: " + req.Method})
	}
}

func writeRPC(w http.ResponseWriter, id any, result any, rpcErr *rpcError) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(rpcResponse{
		JSONRPC: "2.0",
		ID:      id,
		Result:  result,
		Error:   rpcErr,
	})
}
