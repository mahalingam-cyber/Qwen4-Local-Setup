package guard

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"strings"
	"time"
)

// CloudConfig holds optional hybrid cloud-escalation settings (disabled by default).
// APIKey is unexported/never serialized to JSON status or logs.
type CloudConfig struct {
	APIURL string
	APIKey string
	Model  string
	OnLoop bool
}

// CloudConfigFromEnv reads CLOUD_API_URL, CLOUD_API_KEY, CLOUD_MODEL, and CLOUD_ON_LOOP.
func CloudConfigFromEnv() CloudConfig {
	url := strings.TrimSpace(os.Getenv("CLOUD_API_URL"))
	key := strings.TrimSpace(os.Getenv("CLOUD_API_KEY"))
	model := strings.TrimSpace(os.Getenv("CLOUD_MODEL"))
	onLoop := url != "" && key != ""
	if v := strings.TrimSpace(os.Getenv("CLOUD_ON_LOOP")); v != "" {
		onLoop = v == "1" || strings.EqualFold(v, "true") || strings.EqualFold(v, "yes")
	}
	return CloudConfig{
		APIURL: url,
		APIKey: key,
		Model:  model,
		OnLoop: onLoop,
	}
}

// Enabled returns true only when both CLOUD_API_URL and CLOUD_API_KEY are configured.
func (c CloudConfig) Enabled() bool {
	return c.APIURL != "" && c.APIKey != ""
}

func (g *Guard) handleCloudEscalate(w http.ResponseWriter, r *http.Request, body map[string]any) {
	if !g.Cloud.Enabled() {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusServiceUnavailable)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"error": map[string]any{
				"message": "cloud escalation requested but CLOUD_API_URL and CLOUD_API_KEY are not configured",
				"type":    "cloud_unconfigured",
			},
		})
		return
	}

	payload := make(map[string]any, len(body))
	for k, v := range body {
		payload[k] = v
	}
	if g.Cloud.Model != "" {
		payload["model"] = g.Cloud.Model
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		g.writeBadGateway(w, err)
		return
	}

	target := strings.TrimRight(g.Cloud.APIURL, "/")
	if !strings.HasSuffix(target, "/chat/completions") {
		target += "/chat/completions"
	}

	req, err := http.NewRequestWithContext(r.Context(), http.MethodPost, target, bytes.NewReader(raw))
	if err != nil {
		g.writeBadGateway(w, err)
		return
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+g.Cloud.APIKey)

	log.Printf("[guard] escalated 1 turn to cloud fallback")
	if g.Stats != nil {
		g.Stats.IncCloudEscalations("escalated 1 turn to cloud fallback")
	}

	client := &http.Client{Timeout: 120 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		if r.Context().Err() != nil {
			return
		}
		g.writeBadGateway(w, err)
		return
	}
	defer resp.Body.Close()

	copyHeaders(w.Header(), resp.Header)
	if strings.Contains(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream") {
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(resp.StatusCode)
		flusher, _ := w.(http.Flusher)
		reader := bufio.NewReader(resp.Body)
		for {
			line, err := reader.ReadBytes('\n')
			if len(line) > 0 {
				_, _ = w.Write(line)
				if flusher != nil {
					flusher.Flush()
				}
			}
			if err != nil {
				break
			}
		}
		return
	}

	respBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		g.writeBadGateway(w, err)
		return
	}
	w.Header().Del("Content-Length")
	w.Header().Set("Content-Length", fmt.Sprintf("%d", len(respBytes)))
	w.WriteHeader(resp.StatusCode)
	_, _ = w.Write(respBytes)
}
