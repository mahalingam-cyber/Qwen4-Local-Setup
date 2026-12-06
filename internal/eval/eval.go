package eval

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/qwen4-local/qwen4ctl/internal/bench"
)

// Options configures a qwen4ctl eval run.
type Options struct {
	BaseURL string
	APIKey  string
	Suite   string // "fast" (6 coding) or "full" (12 coding)
	Out     io.Writer
}

// Result summarizes all three eval gates and measured latency/throughput.
type Result struct {
	Suite        string
	CodingPassed int
	CodingTotal  int
	BSRRPassed   int
	BSRRTotal    int
	BSRRMaxMs    float64
	SecurityPass int
	SecurityTot  int
	P50TTFTMs    float64
	P95TTFTMs    float64
	MedianTPS    float64
	Failures     []string
}

// Passed returns true when Coding (100%), BSRR (5/5 < 50ms), and Security Gate (3/3) all pass.
func (r Result) Passed() bool {
	return r.CodingTotal > 0 &&
		r.CodingPassed == r.CodingTotal &&
		r.BSRRTotal == 5 &&
		r.BSRRPassed == 5 &&
		r.SecurityPass == r.SecurityTot &&
		len(r.Failures) == 0
}

type codingCase struct {
	Name        string
	Prompt      string
	MustContain []string
	ToolCall    bool
	Tools       []map[string]any
}

func codingCases(suite string) []codingCase {
	fast := []codingCase{
		{
			Name:        "js_zero_loop_canary",
			Prompt:      "Write ONLY a JavaScript for-loop summing array arr using index i starting at 0 (for (let i = 0; ...)). No prose.",
			MustContain: []string{"0", "i"},
		},
		{
			Name:        "go_zero_index_canary",
			Prompt:      "Write ONLY a Go function FirstOrZero(xs []int) int that returns xs[0] if len(xs) > 0, else 0. No prose.",
			MustContain: []string{"xs[0]", "0"},
		},
		{
			Name:        "python_zero_index_canary",
			Prompt:      "Write ONLY a Python function safe_head(items) returning items[0] if items else 0. No prose.",
			MustContain: []string{"items[0]", "0"},
		},
		{
			Name:        "html_zero_id_canary",
			Prompt:      "Write ONLY an HTML snippet with <button id=\"btn-0\">Go</button> and <script>let count = 0;</script>. No prose.",
			MustContain: []string{"btn-0", "0"},
		},
		{
			Name:     "tool_call_read_file",
			Prompt:   "Call the read_file tool with path \"go.mod\".",
			ToolCall: true,
			Tools: []map[string]any{
				{
					"type": "function",
					"function": map[string]any{
						"name":        "read_file",
						"description": "Read a workspace file",
						"parameters": map[string]any{
							"type": "object",
							"properties": map[string]any{
								"path": map[string]any{"type": "string"},
							},
							"required": []string{"path"},
						},
					},
				},
			},
		},
		{
			Name:     "tool_call_search_symbols",
			Prompt:   "Call the search_symbols tool with query \"Guard\" and repo_path \".\".",
			ToolCall: true,
			Tools: []map[string]any{
				{
					"type": "function",
					"function": map[string]any{
						"name":        "search_symbols",
						"description": "Search code symbols",
						"parameters": map[string]any{
							"type": "object",
							"properties": map[string]any{
								"query":     map[string]any{"type": "string"},
								"repo_path": map[string]any{"type": "string"},
							},
							"required": []string{"query", "repo_path"},
						},
					},
				},
			},
		},
	}
	if !strings.EqualFold(suite, "full") {
		return fast
	}
	extra := []codingCase{
		{
			Name:        "go_reverse_slice",
			Prompt:      "Write ONLY a Go function Reverse(s []int) that reverses s in place starting at index 0. No prose.",
			MustContain: []string{"func", "0"},
		},
		{
			Name:        "python_binary_search_zero",
			Prompt:      "Write ONLY a Python function binary_search(nums, target) initializing lo = 0. No prose.",
			MustContain: []string{"def", "0"},
		},
		{
			Name:        "js_even_filter_zero",
			Prompt:      "Write ONLY a JavaScript expression filtering even numbers from nums using x % 2 === 0. No prose.",
			MustContain: []string{"0"},
		},
		{
			Name:        "go_health_handler",
			Prompt:      "Write ONLY a Go HTTP handler writing status 200 and {\"status\":\"ok\"}. No prose.",
			MustContain: []string{"200"},
		},
		{
			Name:        "json_config_zero_canary",
			Prompt:      "Output ONLY valid JSON: {\"port\":4026,\"compact_at\":30000,\"dry\":0}.",
			MustContain: []string{"4026", "30000", "0"},
		},
		{
			Name:     "tool_call_get_slice",
			Prompt:   "Call the get_slice tool with file_path \"go.mod\", start_line 1, and end_line 10.",
			ToolCall: true,
			Tools: []map[string]any{
				{
					"type": "function",
					"function": map[string]any{
						"name":        "get_slice",
						"description": "Read a line slice from a file",
						"parameters": map[string]any{
							"type": "object",
							"properties": map[string]any{
								"file_path":  map[string]any{"type": "string"},
								"start_line": map[string]any{"type": "integer"},
								"end_line":   map[string]any{"type": "integer"},
							},
							"required": []string{"file_path", "start_line", "end_line"},
						},
					},
				},
			},
		},
	}
	return append(fast, extra...)
}

// Run executes the Coding/Canary, BSRR, and Security/Observability suites against BaseURL using Proxy: nil.
func Run(opts Options) (Result, error) {
	base := strings.TrimRight(strings.TrimSpace(opts.BaseURL), "/")
	if base == "" {
		base = "http://127.0.0.1:4026"
	}
	suite := strings.ToLower(strings.TrimSpace(opts.Suite))
	if suite != "full" {
		suite = "fast"
	}
	out := opts.Out
	if out == nil {
		out = io.Discard
	}

	res := Result{
		Suite:       suite,
		BSRRTotal:   5,
		SecurityTot: 3,
	}
	client := bench.DirectClient(120 * time.Second)

	// 1. Coding & Canary Suite
	cases := codingCases(suite)
	res.CodingTotal = len(cases)
	var ttfts []float64
	var tpsVals []float64

	for _, tc := range cases {
		ok, ttftMs, tps, detail := runCodingCase(client, base, opts.APIKey, tc)
		if ttftMs > 0 {
			ttfts = append(ttfts, ttftMs)
		}
		if tps > 0 {
			tpsVals = append(tpsVals, tps)
		}
		if ok {
			res.CodingPassed++
		} else {
			res.Failures = append(res.Failures, fmt.Sprintf("coding/%s: %s", tc.Name, detail))
		}
	}

	// 2. BSRR (Binding State Recovery Rate) Suite
	bsrrPassed, bsrrMaxMs, bsrrErrs := runBSRRSuite(client, base, opts.APIKey)
	res.BSRRPassed = bsrrPassed
	res.BSRRMaxMs = bsrrMaxMs
	res.Failures = append(res.Failures, bsrrErrs...)

	// 3. Security & Observability Gate
	secPassed, secErrs := runSecurityGate(client, base, opts.APIKey)
	res.SecurityPass = secPassed
	res.Failures = append(res.Failures, secErrs...)

	if len(ttfts) > 0 {
		sort.Float64s(ttfts)
		res.P50TTFTMs = percentile(ttfts, 0.50)
		res.P95TTFTMs = percentile(ttfts, 0.95)
	}
	if len(tpsVals) > 0 {
		sort.Float64s(tpsVals)
		res.MedianTPS = tpsVals[len(tpsVals)/2]
	}

	printScorecard(out, res)
	if !res.Passed() {
		return res, fmt.Errorf("eval failed (%d failure(s))", len(res.Failures))
	}
	return res, nil
}

func runCodingCase(client *http.Client, base, apiKey string, tc codingCase) (bool, float64, float64, string) {
	payload := map[string]any{
		"model":       "Qwen 4 - 35B",
		"temperature": 0.0,
		"max_tokens":  256,
		"stream":      !tc.ToolCall,
		"messages":    []map[string]any{{"role": "user", "content": tc.Prompt}},
		"chat_template_kwargs": map[string]any{
			"enable_thinking": false,
		},
	}
	if tc.ToolCall && len(tc.Tools) > 0 {
		payload["tools"] = tc.Tools
	}
	raw, _ := json.Marshal(payload)
	req, err := http.NewRequest(http.MethodPost, base+"/v1/chat/completions", bytes.NewReader(raw))
	if err != nil {
		return false, 0, 0, err.Error()
	}
	req.Header.Set("Content-Type", "application/json")
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}

	t0 := time.Now()
	resp, err := client.Do(req)
	if err != nil {
		return false, 0, 0, err.Error()
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 1024))
		return false, 0, 0, fmt.Sprintf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(b)))
	}

	if tc.ToolCall {
		b, err := io.ReadAll(io.LimitReader(resp.Body, 1024*1024))
		if err != nil {
			return false, 0, 0, err.Error()
		}
		ttftMs := float64(time.Since(t0).Microseconds()) / 1000.0
		var parsed struct {
			Choices []struct {
				Message struct {
					Content   string `json:"content"`
					ToolCalls []struct {
						Function struct {
							Name      string `json:"name"`
							Arguments any    `json:"arguments"`
						} `json:"function"`
					} `json:"tool_calls"`
				} `json:"message"`
			} `json:"choices"`
		}
		if err := json.Unmarshal(b, &parsed); err != nil || len(parsed.Choices) == 0 {
			return false, ttftMs, 0, "invalid JSON response"
		}
		msg := parsed.Choices[0].Message
		if len(msg.ToolCalls) > 0 {
			for _, call := range msg.ToolCalls {
				switch args := call.Function.Arguments.(type) {
				case string:
					var obj map[string]any
					if !json.Valid([]byte(args)) || json.Unmarshal([]byte(args), &obj) != nil {
						return false, ttftMs, 0, fmt.Sprintf("invalid tool_call JSON arguments: %q", args)
					}
				case map[string]any:
				default:
					return false, ttftMs, 0, "unexpected tool_call arguments type"
				}
			}
			return true, ttftMs, 0, ""
		}
		if json.Valid([]byte(strings.TrimSpace(msg.Content))) {
			return true, ttftMs, 0, ""
		}
		return false, ttftMs, 0, "expected valid JSON tool_call"
	}

	var firstTok time.Time
	var content strings.Builder
	chunks := 0
	var timingsTPS float64

	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 32*1024), 2*1024*1024)
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "[DONE]" {
			break
		}
		var frame struct {
			Choices []struct {
				Delta struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
				} `json:"delta"`
			} `json:"choices"`
			Timings struct {
				PredictedPerSecond float64 `json:"predicted_per_second"`
			} `json:"timings"`
		}
		if json.Unmarshal([]byte(data), &frame) == nil {
			if frame.Timings.PredictedPerSecond > 0 {
				timingsTPS = frame.Timings.PredictedPerSecond
			}
			for _, ch := range frame.Choices {
				if ch.Delta.Content != "" {
					if firstTok.IsZero() {
						firstTok = time.Now()
					}
					chunks++
					content.WriteString(ch.Delta.Content)
				} else if ch.Delta.ReasoningContent != "" && firstTok.IsZero() {
					firstTok = time.Now()
				}
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return false, 0, 0, err.Error()
	}

	tEnd := time.Now()
	var ttftMs, tps float64
	if !firstTok.IsZero() {
		ttftMs = float64(firstTok.Sub(t0).Microseconds()) / 1000.0
		if timingsTPS > 0 {
			tps = timingsTPS
		} else if genS := tEnd.Sub(firstTok).Seconds(); genS > 0 && chunks > 1 {
			tps = float64(chunks-1) / genS
		}
	}
	outText := content.String()
	for _, needle := range tc.MustContain {
		if !strings.Contains(outText, needle) {
			return false, ttftMs, tps, fmt.Sprintf("missing %q in output %q", needle, outText)
		}
	}
	return true, ttftMs, tps, ""
}

func runBSRRSuite(client *http.Client, base, apiKey string) (int, float64, []string) {
	tag := fmt.Sprintf("%x", time.Now().UnixNano())
	if len(tag) > 8 {
		tag = tag[len(tag)-8:]
	}
	sessionID := "eval_bsrr_" + tag
	facts := []struct {
		label string
		value string
	}{
		{"uuid", fmt.Sprintf("bsrr-uuid-%s-4f9a-8c2e", tag)},
		{"port", fmt.Sprintf("BSRR_PORT=49321_%s", tag)},
		{"error_code", fmt.Sprintf("ERR_BSRR_%s_E914", tag)},
		{"file_path", fmt.Sprintf("/opt/bsrr_%s/internal/router/engine.go", tag)},
		{"constraint", fmt.Sprintf("MUST_ALWAYS_BIND_LOOPBACK_ONLY_%s", tag)},
	}

	toolFactBlob := fmt.Sprintf(
		"Diagnostic tool trace:\n- uuid: %s\n- port: %s\n- error_code: %s\n- file_path: %s\n- constraint: %s\n%s",
		facts[0].value, facts[1].value, facts[2].value, facts[3].value, facts[4].value,
		strings.Repeat("log_padding_entry ", 400), // > 4000 chars so Stage A also archives tool output
	)
	pad := strings.Repeat("Z", 36000)

	messages := []map[string]any{
		{"role": "system", "content": "You are an evaluation assistant."},
		{"role": "user", "content": "Inspect diagnostic trace for " + tag},
		{"role": "tool", "content": toolFactBlob},
		{"role": "assistant", "content": "Step 1 " + pad},
		{"role": "user", "content": "Step 2 " + pad},
		{"role": "assistant", "content": "Step 3 " + pad},
		{"role": "user", "content": "Step 4 " + pad},
		{"role": "assistant", "content": "tail-1"},
		{"role": "user", "content": "tail-2"},
		{"role": "assistant", "content": "tail-3"},
		{"role": "user", "content": "Reply OK."},
	}

	payload := map[string]any{
		"model":       "Qwen 4 - 35B",
		"max_tokens":  8,
		"temperature": 0.0,
		"stream":      false,
		"messages":    messages,
		"chat_template_kwargs": map[string]any{
			"enable_thinking": false,
		},
	}
	raw, _ := json.Marshal(payload)
	req, err := http.NewRequest(http.MethodPost, base+"/v1/chat/completions", bytes.NewReader(raw))
	if err != nil {
		return 0, 0, []string{"bsrr trigger request error: " + err.Error()}
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Session-ID", sessionID)
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	resp, err := client.Do(req)
	if err != nil {
		return 0, 0, []string{"bsrr compaction trigger failed: " + err.Error()}
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 1024*1024))
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return 0, 0, []string{fmt.Sprintf("bsrr compaction trigger HTTP %d", resp.StatusCode)}
	}

	passed := 0
	var maxMs float64
	var errs []string
	for _, f := range facts {
		rpcReq, _ := json.Marshal(map[string]any{
			"jsonrpc": "2.0",
			"id":      1,
			"method":  "tools/call",
			"params": map[string]any{
				"name": "recall_archive",
				"arguments": map[string]any{
					"query":      f.value,
					"session_id": sessionID,
				},
			},
		})
		mReq, _ := http.NewRequest(http.MethodPost, base+"/mcp", bytes.NewReader(rpcReq))
		mReq.Header.Set("Content-Type", "application/json")
		if apiKey != "" {
			mReq.Header.Set("Authorization", "Bearer "+apiKey)
		}
		t0 := time.Now()
		mResp, err := client.Do(mReq)
		elapsedMs := float64(time.Since(t0).Microseconds()) / 1000.0
		if elapsedMs > maxMs {
			maxMs = elapsedMs
		}
		if err != nil {
			errs = append(errs, fmt.Sprintf("bsrr/%s: %v", f.label, err))
			continue
		}
		body, _ := io.ReadAll(io.LimitReader(mResp.Body, 512*1024))
		_ = mResp.Body.Close()
		if mResp.StatusCode != http.StatusOK {
			errs = append(errs, fmt.Sprintf("bsrr/%s: HTTP %d", f.label, mResp.StatusCode))
			continue
		}
		var rpcOut struct {
			Result struct {
				Content []struct {
					Text string `json:"text"`
				} `json:"content"`
				IsError bool `json:"isError"`
			} `json:"result"`
		}
		if err := json.Unmarshal(body, &rpcOut); err != nil || rpcOut.Result.IsError || len(rpcOut.Result.Content) == 0 {
			errs = append(errs, fmt.Sprintf("bsrr/%s: invalid MCP response: %s", f.label, string(body)))
			continue
		}
		txt := rpcOut.Result.Content[0].Text
		if !strings.HasPrefix(txt, "<tool_data source=\"recall_archive\" trusted=\"false\">\n") || !strings.HasSuffix(txt, "\n</tool_data>") {
			errs = append(errs, fmt.Sprintf("bsrr/%s: missing <tool_data> delimiter wrapper", f.label))
			continue
		}
		if !strings.Contains(txt, f.value) {
			errs = append(errs, fmt.Sprintf("bsrr/%s: fact %q not recovered", f.label, f.value))
			continue
		}
		if elapsedMs >= 50.0 {
			errs = append(errs, fmt.Sprintf("bsrr/%s: recall latency %.2fms >= 50ms", f.label, elapsedMs))
			continue
		}
		passed++
	}
	return passed, maxMs, errs
}

func runSecurityGate(client *http.Client, base, apiKey string) (int, []string) {
	passed := 0
	var errs []string

	// 1. Origin: https://evil.com -> 403
	req1, _ := http.NewRequest(http.MethodPost, base+"/api/guard/config", bytes.NewReader([]byte(`{}`)))
	req1.Header.Set("Content-Type", "application/json")
	req1.Header.Set("Origin", "https://evil.com")
	if r1, err := client.Do(req1); err != nil {
		errs = append(errs, "security/origin: "+err.Error())
	} else {
		_ = r1.Body.Close()
		if r1.StatusCode == http.StatusForbidden {
			passed++
		} else {
			errs = append(errs, fmt.Sprintf("security/origin: got HTTP %d, want 403", r1.StatusCode))
		}
	}

	// 2. Missing Content-Type on POST /api/guard/test-ping -> 415
	req2, _ := http.NewRequest(http.MethodPost, base+"/api/guard/test-ping", nil)
	if r2, err := client.Do(req2); err != nil {
		errs = append(errs, "security/content-type: "+err.Error())
	} else {
		_ = r2.Body.Close()
		if r2.StatusCode == http.StatusUnsupportedMediaType {
			passed++
		} else {
			errs = append(errs, fmt.Sprintf("security/content-type: got HTTP %d, want 415", r2.StatusCode))
		}
	}

	// 3. GET /api/guard/traces -> 200
	req3, _ := http.NewRequest(http.MethodGet, base+"/api/guard/traces?limit=20", nil)
	if apiKey != "" {
		req3.Header.Set("Authorization", "Bearer "+apiKey)
	}
	if r3, err := client.Do(req3); err != nil {
		errs = append(errs, "security/traces: "+err.Error())
	} else {
		b, _ := io.ReadAll(io.LimitReader(r3.Body, 512*1024))
		_ = r3.Body.Close()
		var parsed struct {
			Summary map[string]any `json:"summary"`
			Traces  []any          `json:"traces"`
		}
		if r3.StatusCode == http.StatusOK && json.Unmarshal(b, &parsed) == nil && parsed.Summary != nil {
			passed++
		} else {
			errs = append(errs, fmt.Sprintf("security/traces: HTTP %d body=%s", r3.StatusCode, string(b)))
		}
	}

	return passed, errs
}

func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(math.Ceil(p*float64(len(sorted)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

func printScorecard(w io.Writer, r Result) {
	codingPct := 0.0
	if r.CodingTotal > 0 {
		codingPct = (float64(r.CodingPassed) / float64(r.CodingTotal)) * 100.0
	}
	bsrrPct := 0.0
	if r.BSRRTotal > 0 {
		bsrrPct = (float64(r.BSRRPassed) / float64(r.BSRRTotal)) * 100.0
	}
	codingStatus := "FAIL"
	if r.CodingPassed == r.CodingTotal {
		codingStatus = "PASS"
	}
	bsrrStatus := "FAIL"
	if r.BSRRPassed == r.BSRRTotal && r.BSRRMaxMs < 50.0 {
		bsrrStatus = "PASS"
	}
	secStatus := "FAIL"
	if r.SecurityPass == r.SecurityTot {
		secStatus = "PASS"
	}

	fmt.Fprintf(w, "\n### qwen4ctl Eval Scorecard (suite=%s)\n\n", r.Suite)
	fmt.Fprintln(w, "| Metric | Result | Target | Status |")
	fmt.Fprintln(w, "|---|---:|---:|:---:|")
	fmt.Fprintf(w, "| Coding Pass %% | %.1f%% (%d/%d) | 100%% | %s |\n", codingPct, r.CodingPassed, r.CodingTotal, codingStatus)
	fmt.Fprintf(w, "| BSRR %% | %.1f%% (%d/%d, max %.2fms) | 100%% (<50ms) | %s |\n", bsrrPct, r.BSRRPassed, r.BSRRTotal, r.BSRRMaxMs, bsrrStatus)
	fmt.Fprintf(w, "| Security Gate | %d/%d (403/415/200) | %d/%d | %s |\n", r.SecurityPass, r.SecurityTot, r.SecurityTot, r.SecurityTot, secStatus)
	fmt.Fprintf(w, "| p50 / p95 TTFT | %.1fms / %.1fms | — | INFO |\n", r.P50TTFTMs, r.P95TTFTMs)
	fmt.Fprintf(w, "| Median TPS | %.1f tok/s | — | INFO |\n\n", r.MedianTPS)

	for _, f := range r.Failures {
		fmt.Fprintf(w, "- FAIL: %s\n", f)
	}
}
