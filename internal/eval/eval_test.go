package eval

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/qwen4-local/qwen4ctl/internal/archive"
	"github.com/qwen4-local/qwen4ctl/internal/guard"
	"github.com/qwen4-local/qwen4ctl/internal/telemetry"
)

func TestEval_FastSuiteAgainstMockGuard(t *testing.T) {
	tmp := t.TempDir()
	_ = os.Setenv("QWEN4_TRACE_DIR", filepath.Join(tmp, "traces"))
	_ = os.Setenv("QWEN4_SLOT_DIR", filepath.Join(tmp, "slots"))
	_ = os.Setenv("QWEN4_ARCHIVE_DIR", filepath.Join(tmp, "archive"))

	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[]}`))
			return
		}
		raw, _ := io.ReadAll(r.Body)
		var req map[string]any
		_ = json.Unmarshal(raw, &req)

		// Tool-call requests (non-streaming)
		if _, hasTools := req["tools"]; hasTools {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{
				"choices": [{
					"message": {
						"role": "assistant",
						"tool_calls": [{
							"id": "call_1",
							"type": "function",
							"function": {"name": "read_file", "arguments": "{\"path\":\"go.mod\"}"}
						}]
					}
				}]
			}`))
			return
		}

		// Non-streaming BSRR trigger
		if stream, _ := req["stream"].(bool); !stream {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"OK"}}]}`))
			return
		}

		// Streaming coding prompts
		var prompt string
		if msgs, ok := req["messages"].([]any); ok && len(msgs) > 0 {
			if m0, ok := msgs[0].(map[string]any); ok {
				prompt, _ = m0["content"].(string)
			}
		}
		reply := "ok"
		switch {
		case strings.Contains(prompt, "JavaScript for-loop"):
			reply = "for (let i = 0; i < arr.length; i++) { sum += arr[i]; }"
		case strings.Contains(prompt, "FirstOrZero"):
			reply = "func FirstOrZero(xs []int) int { if len(xs) > 0 { return xs[0] }; return 0 }"
		case strings.Contains(prompt, "safe_head"):
			reply = "def safe_head(items):\n    return items[0] if items else 0"
		case strings.Contains(prompt, "btn-0"):
			reply = "<button id=\"btn-0\">Go</button><script>let count = 0;</script>"
		}

		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		chunk1, _ := json.Marshal(map[string]any{
			"choices": []map[string]any{{"delta": map[string]any{"content": reply[:len(reply)/2]}}},
		})
		chunk2, _ := json.Marshal(map[string]any{
			"choices": []map[string]any{{"delta": map[string]any{"content": reply[len(reply)/2:]}}},
			"timings": map[string]any{"predicted_per_second": 39.2},
		})
		_, _ = w.Write([]byte("data: " + string(chunk1) + "\n\n"))
		_, _ = w.Write([]byte("data: " + string(chunk2) + "\n\n"))
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}))
	defer up.Close()

	g, err := guard.New(up.URL, 100000, 30000)
	if err != nil {
		t.Fatal(err)
	}
	g.Archive = archive.NewStore(filepath.Join(tmp, "archive"))
	g.SetTraces(telemetry.NewStore(filepath.Join(tmp, "traces")))
	g.SlotSaveDir = filepath.Join(tmp, "slots")
	defer g.Close()

	gs := httptest.NewServer(g)
	defer gs.Close()

	var buf bytes.Buffer
	res, err := Run(Options{
		BaseURL: gs.URL,
		Suite:   "fast",
		Out:     &buf,
	})
	if err != nil {
		t.Fatalf("eval Run failed: %v\noutput:\n%s", err, buf.String())
	}
	if !res.Passed() || res.CodingPassed != 6 || res.BSRRPassed != 5 || res.SecurityPass != 3 {
		t.Fatalf("unexpected eval result: %+v\noutput:\n%s", res, buf.String())
	}
	out := buf.String()
	for _, want := range []string{"Coding Pass %", "BSRR %", "Security Gate", "p50 / p95 TTFT", "Median TPS"} {
		if !strings.Contains(out, want) {
			t.Fatalf("scorecard missing %q:\n%s", want, out)
		}
	}
}
