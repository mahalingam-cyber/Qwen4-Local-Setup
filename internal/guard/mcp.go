package guard

import (
	"encoding/json"
	"io"
	"net/http"
)

type rpcRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      any             `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type rpcResponse struct {
	JSONRPC string    `json:"jsonrpc"`
	ID      any       `json:"id,omitempty"`
	Result  any       `json:"result,omitempty"`
	Error   *rpcError `json:"error,omitempty"`
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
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
	if req.ID == nil && stringsTrimPrefix(req.Method, "notifications/") {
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
				"version": "3.0.0",
			},
		}, nil)
	case "tools/list":
		writeRPC(w, req.ID, map[string]any{
			"tools": []map[string]any{
				{
					"name":        "get_runtime_health",
					"description": "Returns current VRAM, RAM, Swap, active model, tok/s, context depth, and guard stats.",
					"inputSchema": map[string]any{
						"type":       "object",
						"properties": map[string]any{},
					},
				},
			},
		}, nil)
	case "tools/call":
		var p struct {
			Name string `json:"name"`
		}
		if len(req.Params) > 0 {
			_ = json.Unmarshal(req.Params, &p)
		}
		if p.Name != "get_runtime_health" {
			writeRPC(w, req.ID, nil, &rpcError{Code: -32602, Message: "unknown tool: " + p.Name})
			return
		}
		status := StatusResponse{
			Guard:   g.Stats.Snapshot(),
			GPU:     queryGPUStatus(r.Context()),
			Memory:  readMemoryStatus(),
			Metrics: g.queryLlamaMetrics(r.Context()),
		}
		raw, _ := json.MarshalIndent(status, "", "  ")
		writeRPC(w, req.ID, map[string]any{
			"content": []map[string]any{
				{"type": "text", "text": string(raw)},
			},
			"isError": false,
		}, nil)
	default:
		writeRPC(w, req.ID, nil, &rpcError{Code: -32601, Message: "method not found: " + req.Method})
	}
}

func stringsTrimPrefix(s, prefix string) bool {
	return len(s) >= len(prefix) && s[:len(prefix)] == prefix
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
