package telemetry

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestStore_NonBlockingJSONLPermsAndSummary(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "traces")
	st := NewStore(dir)
	defer st.Close()

	// Record 20 traces to verify p50/p95 percentiles and averages
	for i := 1; i <= 20; i++ {
		ok := st.Record(TraceRecord{
			Timestamp:           time.Now().UTC().Format(time.RFC3339Nano),
			TraceID:             fmt.Sprintf("tr_%02d", i),
			SessionID:           "sess_test",
			Model:               "Qwen 4 - 35B",
			Stream:              true,
			PromptTokensEst:     1000,
			PromptTokensActual:  1000,
			CompletionTokens:    100,
			TokensCached:        900,
			KVHitRatio:          0.90,
			TTFTMs:              float64(i * 10), // 10, 20, ..., 200
			TotalMs:             500,
			DecodeTPS:           40.0,
			CompactionTriggered: i == 10,
			CompactMs:           12,
			EpochCutIndex:       4,
			StatusCode:          200,
		})
		if !ok {
			t.Fatalf("expected Record %d to succeed without blocking", i)
		}
	}

	summary, traces, err := st.Query(100)
	if err != nil {
		t.Fatalf("Query failed: %v", err)
	}
	if len(traces) != 20 || summary.TotalTurns != 20 {
		t.Fatalf("expected 20 traces, got len=%d summary=%+v", len(traces), summary)
	}
	// Newest-first order
	if traces[0].TraceID != "tr_20" || traces[19].TraceID != "tr_01" {
		t.Fatalf("unexpected trace ordering: first=%s last=%s", traces[0].TraceID, traces[19].TraceID)
	}
	if summary.P50TTFTMs != 100 || summary.P95TTFTMs != 190 {
		t.Fatalf("unexpected percentiles: p50=%.1f p95=%.1f (want 100, 190)", summary.P50TTFTMs, summary.P95TTFTMs)
	}
	if math.Abs(summary.AvgKVHitRatio-0.90) > 1e-6 || math.Abs(summary.AvgDecodeTPS-40.0) > 1e-6 {
		t.Fatalf("unexpected averages: %+v", summary)
	}

	// Verify 0700 dir and 0600 JSONL permissions
	dInfo, err := os.Stat(dir)
	if err != nil || dInfo.Mode().Perm() != 0o700 {
		t.Fatalf("expected trace dir 0700, got %v (err=%v)", dInfo.Mode().Perm(), err)
	}
	todayFile := filepath.Join(dir, time.Now().Format("2006-01-02")+".jsonl")
	fInfo, err := os.Stat(todayFile)
	if err != nil || fInfo.Mode().Perm() != 0o600 {
		t.Fatalf("expected trace file 0600, got %v (err=%v)", fInfo.Mode().Perm(), err)
	}
}

func TestStore_SevenDayRotationAndDropOnFull(t *testing.T) {
	dir := t.TempDir()
	now := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)

	oldFile := filepath.Join(dir, now.AddDate(0, 0, -9).Format("2006-01-02")+".jsonl")
	recentFile := filepath.Join(dir, now.AddDate(0, 0, -2).Format("2006-01-02")+".jsonl")
	if err := os.WriteFile(oldFile, []byte(`{"trace_id":"old"}`+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(recentFile, []byte(`{"trace_id":"recent"}`+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	st := &Store{
		Dir:    dir,
		ch:     make(chan TraceRecord, 2),
		stopCh: make(chan struct{}),
		doneCh: make(chan struct{}),
		nowFn:  func() time.Time { return now },
	}
	st.cleanupOldFiles(now)

	if _, err := os.Stat(oldFile); !os.IsNotExist(err) {
		t.Fatalf("expected 9-day-old trace file removed, err=%v", err)
	}
	if _, err := os.Stat(recentFile); err != nil {
		t.Fatalf("expected 2-day-old trace file retained, err=%v", err)
	}

	// Verify drop-on-full never blocks even without a running consumer
	for i := 0; i < 10; i++ {
		st.Record(TraceRecord{TraceID: fmt.Sprintf("burst_%d", i)})
	}
	if len(st.ch) != 2 {
		t.Fatalf("expected channel capped at 2, got %d", len(st.ch))
	}
}
