package guard

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
)

func statusCtx(t *testing.T, base string) int {
	t.Helper()
	resp, err := http.Get(base + "/api/guard/status")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	var payload struct {
		Guard struct {
			Ctx int `json:"ctx"`
		} `json:"guard"`
	}
	if err := json.Unmarshal(raw, &payload); err != nil {
		t.Fatalf("decode status: %v (%s)", err, raw)
	}
	return payload.Guard.Ctx
}

func TestGuard_StatusReportsPerModelContext(t *testing.T) {
	_, up := newMockUpstream()
	defer up.Close()

	g, err := New(up.URL, 80000, 40000)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	gs := httptest.NewServer(g)
	defer gs.Close()

	// Qwen 4 runs with an 80K context.
	g.Stats.RecordRequest("Qwen 4 - 35B", 0)
	if got := statusCtx(t, gs.URL); got != 80000 {
		t.Fatalf("expected ctx=80000 for Qwen 4 - 35B, got %d", got)
	}

	// The other three router models are launched with ctx-size=102400 (models.ini);
	// reporting the global 80K limit for them misstates the budget.
	for _, model := range []string{"Spark X - 4B", "MiniCPM - 2B", "LFM 2.5 - 1.7B"} {
		g.Stats.RecordRequest(model, 0)
		if got := statusCtx(t, gs.URL); got != 102400 {
			t.Fatalf("expected ctx=102400 for %s, got %d", model, got)
		}
	}

	// Unknown models keep the configured global limit.
	g.Stats.RecordRequest("some-other-model", 0)
	if got := statusCtx(t, gs.URL); got != 80000 {
		t.Fatalf("expected fallback ctx=80000 for unknown model, got %d", got)
	}
}
