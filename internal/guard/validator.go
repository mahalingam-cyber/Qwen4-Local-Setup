package guard

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"strings"
)

const selfHealPrompt = "Your previous tool_call had invalid JSON arguments. Re-emit ONLY the valid tool call with strict valid JSON."

// SelfHealEnabled returns true unless GUARD_SELF_HEAL is explicitly disabled ("0" or "false").
func SelfHealEnabled() bool {
	v := strings.TrimSpace(os.Getenv("GUARD_SELF_HEAL"))
	return v != "0" && !strings.EqualFold(v, "false")
}

// hasInvalidToolCallJSON returns true if any choice contains tool_calls with invalid JSON function.arguments.
func hasInvalidToolCallJSON(respBytes []byte) bool {
	var parsed struct {
		Choices []struct {
			Message struct {
				ToolCalls []struct {
					Function struct {
						Arguments any `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(respBytes, &parsed); err != nil {
		return false
	}
	for _, ch := range parsed.Choices {
		for _, tc := range ch.Message.ToolCalls {
			switch args := tc.Function.Arguments.(type) {
			case string:
				if !json.Valid([]byte(args)) {
					return true
				}
			}
		}
	}
	return false
}

func (g *Guard) handleNonStreamingWithSelfHeal(w http.ResponseWriter, r *http.Request, reqBody map[string]any, rawReq []byte) {
	target := strings.TrimRight(g.UpstreamURL.String(), "/") + r.URL.RequestURI()
	upReq, err := http.NewRequestWithContext(r.Context(), http.MethodPost, target, bytes.NewReader(rawReq))
	if err != nil {
		g.writeBadGateway(w, err)
		return
	}
	copyHeaders(upReq.Header, r.Header)
	upReq.Header.Set("Content-Type", "application/json")

	resp, err := g.Client.Do(upReq)
	if err != nil {
		if r.Context().Err() != nil {
			return
		}
		g.writeBadGateway(w, err)
		return
	}
	defer resp.Body.Close()

	respBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		g.writeBadGateway(w, err)
		return
	}

	if resp.StatusCode == http.StatusOK && hasInvalidToolCallJSON(respBytes) {
		log.Printf("[guard] invalid tool_call JSON -> retrying once")
		if g.Stats != nil {
			g.Stats.IncValidationRetries("invalid tool_call JSON; retrying once at temp=0.1")
		}
		if healed, ok := g.retrySelfHeal(r.Context(), target, r.Header, reqBody); ok {
			respBytes = healed
		}
	}
	if resp.StatusCode == http.StatusOK && bytes.Contains(respBytes, []byte(`"prompt_tokens"`)) {
		g.recordUsagePromptTokens(respBytes)
	}

	copyHeaders(w.Header(), resp.Header)
	w.Header().Del("Content-Length")
	w.Header().Set("Content-Length", fmt.Sprintf("%d", len(respBytes)))
	w.WriteHeader(resp.StatusCode)
	_, _ = w.Write(respBytes)
}

func (g *Guard) retrySelfHeal(ctx context.Context, target string, origHeaders http.Header, origBody map[string]any) ([]byte, bool) {
	if origBody == nil {
		return nil, false
	}
	retryMap := make(map[string]any, len(origBody))
	for k, v := range origBody {
		retryMap[k] = v
	}
	retryMap["temperature"] = 0.1
	retryMap["stream"] = false

	if msgs, ok := origBody["messages"].([]any); ok {
		newMsgs := make([]any, len(msgs), len(msgs)+1)
		copy(newMsgs, msgs)
		newMsgs = append(newMsgs, map[string]any{
			"role":    "system",
			"content": selfHealPrompt,
		})
		retryMap["messages"] = newMsgs
	}

	retryRaw, err := json.Marshal(retryMap)
	if err != nil {
		return nil, false
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, target, bytes.NewReader(retryRaw))
	if err != nil {
		return nil, false
	}
	copyHeaders(req.Header, origHeaders)
	req.Header.Set("Content-Type", "application/json")

	resp, err := g.Client.Do(req)
	if err != nil {
		return nil, false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, false
	}
	healed, err := io.ReadAll(resp.Body)
	if err != nil || hasInvalidToolCallJSON(healed) {
		return nil, false
	}
	return healed, true
}

func copyHeaders(dst, src http.Header) {
	for k, vals := range src {
		if strings.EqualFold(k, "Host") || strings.EqualFold(k, "Content-Length") || strings.EqualFold(k, "Connection") {
			continue
		}
		for _, v := range vals {
			dst.Add(k, v)
		}
	}
}

func (g *Guard) writeBadGateway(w http.ResponseWriter, err error) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusBadGateway)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{
			"message": fmt.Sprintf("guard upstream error: %v", err),
			"type":    "guard_error",
		},
	})
}
