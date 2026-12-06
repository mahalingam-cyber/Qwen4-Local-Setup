package telemetry

import (
	"bufio"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	// DefaultChannelBuffer is the non-blocking trace queue depth.
	DefaultChannelBuffer = 256
	// DefaultRetentionDays is the age threshold for automatic JSONL log cleanup.
	DefaultRetentionDays = 7
	// MaxQueryLimit caps GET /api/guard/traces responses.
	MaxQueryLimit = 500
)

// TraceRecord captures per-turn runtime, KV-cache, compaction, and latency telemetry.
type TraceRecord struct {
	Timestamp           string  `json:"timestamp"`
	TraceID             string  `json:"trace_id"`
	SessionID           string  `json:"session_id"`
	Model               string  `json:"model"`
	Stream              bool    `json:"stream"`
	PromptTokensEst     int     `json:"prompt_tokens_est"`
	PromptTokensActual  int     `json:"prompt_tokens_actual"`
	CompletionTokens    int     `json:"completion_tokens"`
	TokensCached        int     `json:"tokens_cached"`
	KVHitRatio          float64 `json:"kv_hit_ratio"`
	TTFTMs              float64 `json:"ttft_ms"`
	TotalMs             float64 `json:"total_ms"`
	DecodeTPS           float64 `json:"decode_tps"`
	CompactionTriggered bool    `json:"compaction_triggered"`
	CompactMs           int64   `json:"compact_ms"`
	EpochCutIndex       int     `json:"epoch_cut_index"`
	StatusCode          int     `json:"status_code"`
	Aborted             bool    `json:"aborted"`
}

// Summary aggregates latency percentiles and cache hit metrics over recent traces.
type Summary struct {
	TotalTurns    int     `json:"total_turns"`
	P50TTFTMs     float64 `json:"p50_ttft_ms"`
	P95TTFTMs     float64 `json:"p95_ttft_ms"`
	AvgKVHitRatio float64 `json:"avg_kv_hit_ratio"`
	AvgDecodeTPS  float64 `json:"avg_decode_tps"`
}

// Store persists TraceRecords asynchronously to daily JSONL files (0700 dir, 0600 files).
type Store struct {
	Dir string

	mu     sync.RWMutex
	closed bool
	ch     chan TraceRecord
	stopCh chan struct{}
	doneCh chan struct{}

	fileMu  sync.Mutex
	curDate string
	curFile *os.File
	curBW   *bufio.Writer

	nowFn func() time.Time
}

// DefaultDir returns $QWEN4_TRACE_DIR or ~/.cache/qwen4-traces.
func DefaultDir() string {
	if v := strings.TrimSpace(os.Getenv("QWEN4_TRACE_DIR")); v != "" {
		return v
	}
	home, _ := os.UserHomeDir()
	if home == "" {
		home = os.Getenv("HOME")
	}
	return filepath.Join(home, ".cache", "qwen4-traces")
}

// NewStore creates a non-blocking telemetry Store rooted at dir (or DefaultDir when empty).
func NewStore(dir string) *Store {
	if strings.TrimSpace(dir) == "" {
		dir = DefaultDir()
	}
	s := &Store{
		Dir:    dir,
		ch:     make(chan TraceRecord, DefaultChannelBuffer),
		stopCh: make(chan struct{}),
		doneCh: make(chan struct{}),
		nowFn:  time.Now,
	}
	_ = s.ensureDir()
	s.cleanupOldFiles(s.nowFn())
	go s.runWriter()
	return s
}

func (s *Store) ensureDir() error {
	if s == nil || strings.TrimSpace(s.Dir) == "" {
		return fmt.Errorf("trace store dir not configured")
	}
	if err := os.MkdirAll(s.Dir, 0o700); err != nil {
		return err
	}
	return os.Chmod(s.Dir, 0o700)
}

// Record enqueues a TraceRecord without blocking; drops if the channel buffer is full or store is closed.
func (s *Store) Record(rec TraceRecord) bool {
	if s == nil {
		return false
	}
	if rec.Timestamp == "" {
		rec.Timestamp = s.nowFn().UTC().Format(time.RFC3339Nano)
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.closed {
		return false
	}
	select {
	case s.ch <- rec:
		return true
	default:
		return false
	}
}

// Close flushes pending buffered traces and stops the background writer.
func (s *Store) Close() {
	if s == nil {
		return
	}
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	s.closed = true
	close(s.stopCh)
	s.mu.Unlock()
	<-s.doneCh
}

func (s *Store) runWriter() {
	defer close(s.doneCh)
	defer s.closeCurrentFile()

	for {
		select {
		case rec := <-s.ch:
			s.writeRecord(rec)
		case <-s.stopCh:
			for {
				select {
				case rec := <-s.ch:
					s.writeRecord(rec)
				default:
					return
				}
			}
		}
	}
}

func (s *Store) writeRecord(rec TraceRecord) {
	now := s.nowFn()
	day := now.Format("2006-01-02")
	if ts, err := time.Parse(time.RFC3339Nano, rec.Timestamp); err == nil {
		day = ts.Local().Format("2006-01-02")
	}

	raw, err := json.Marshal(rec)
	if err != nil {
		return
	}

	s.fileMu.Lock()
	defer s.fileMu.Unlock()

	if err := s.rotateIfNeededLocked(day, now); err != nil {
		return
	}
	if s.curBW == nil {
		return
	}
	_, _ = s.curBW.Write(raw)
	_ = s.curBW.WriteByte('\n')
	_ = s.curBW.Flush()
}

func (s *Store) rotateIfNeededLocked(day string, now time.Time) error {
	if s.curFile != nil && s.curDate == day {
		return nil
	}
	s.closeCurrentFileLocked()
	if err := s.ensureDir(); err != nil {
		return err
	}
	s.cleanupOldFiles(now)

	target := filepath.Join(s.Dir, day+".jsonl")
	f, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return err
	}
	_ = os.Chmod(target, 0o600)
	s.curDate = day
	s.curFile = f
	s.curBW = bufio.NewWriterSize(f, 32*1024)
	return nil
}

func (s *Store) closeCurrentFile() {
	s.fileMu.Lock()
	defer s.fileMu.Unlock()
	s.closeCurrentFileLocked()
}

func (s *Store) closeCurrentFileLocked() {
	if s.curBW != nil {
		_ = s.curBW.Flush()
		s.curBW = nil
	}
	if s.curFile != nil {
		_ = s.curFile.Close()
		s.curFile = nil
	}
	s.curDate = ""
}

func (s *Store) cleanupOldFiles(now time.Time) {
	entries, err := os.ReadDir(s.Dir)
	if err != nil {
		return
	}
	today := time.Date(now.Year(), now.Month(), now.Day(), 0, 0, 0, 0, now.Location())
	cutoff := today.AddDate(0, 0, -DefaultRetentionDays)

	for _, e := range entries {
		if e.IsDir() || e.Type()&os.ModeSymlink != 0 {
			continue
		}
		name := e.Name()
		if !strings.HasSuffix(name, ".jsonl") {
			continue
		}
		datePart := strings.TrimSuffix(name, ".jsonl")
		if d, err := time.ParseInLocation("2006-01-02", datePart, now.Location()); err == nil {
			if d.Before(cutoff) {
				_ = os.Remove(filepath.Join(s.Dir, name))
			}
			continue
		}
		if info, err := e.Info(); err == nil && info.ModTime().Before(cutoff) {
			_ = os.Remove(filepath.Join(s.Dir, name))
		}
	}
}

// Flush waits briefly for currently queued records to hit disk (used by tests and Query).
func (s *Store) Flush() {
	if s == nil {
		return
	}
	deadline := time.Now().Add(500 * time.Millisecond)
	for len(s.ch) > 0 && time.Now().Before(deadline) {
		time.Sleep(2 * time.Millisecond)
	}
	s.fileMu.Lock()
	if s.curBW != nil {
		_ = s.curBW.Flush()
	}
	s.fileMu.Unlock()
}

// Query reads the newest `limit` (clamped 1..500) TraceRecords from JSONL logs and computes summary metrics.
func (s *Store) Query(limit int) (Summary, []TraceRecord, error) {
	if s == nil {
		return Summary{}, nil, nil
	}
	if limit < 1 {
		limit = 100
	}
	if limit > MaxQueryLimit {
		limit = MaxQueryLimit
	}
	s.Flush()

	entries, err := os.ReadDir(s.Dir)
	if err != nil {
		if os.IsNotExist(err) {
			return Summary{}, []TraceRecord{}, nil
		}
		return Summary{}, nil, err
	}

	var files []string
	for _, e := range entries {
		if !e.IsDir() && e.Type()&os.ModeSymlink == 0 && strings.HasSuffix(e.Name(), ".jsonl") {
			files = append(files, e.Name())
		}
	}
	sort.Sort(sort.Reverse(sort.StringSlice(files)))

	traces := make([]TraceRecord, 0, min(limit, 64))
	for _, name := range files {
		if len(traces) >= limit {
			break
		}
		path := filepath.Join(s.Dir, name)
		f, err := os.Open(path)
		if err != nil {
			continue
		}
		var dayRecs []TraceRecord
		r := bufio.NewReaderSize(f, 32*1024)
		for {
			line, readErr := r.ReadBytes('\n')
			if len(line) == 0 && readErr != nil {
				break
			}
			trimmed := strings.TrimSpace(string(line))
			if trimmed != "" {
				var rec TraceRecord
				if json.Unmarshal([]byte(trimmed), &rec) == nil {
					dayRecs = append(dayRecs, rec)
				}
			}
			if readErr != nil {
				break
			}
		}
		_ = f.Close()

		for i := len(dayRecs) - 1; i >= 0 && len(traces) < limit; i-- {
			traces = append(traces, dayRecs[i])
		}
	}

	return ComputeSummary(traces), traces, nil
}

// ComputeSummary calculates p50/p95 TTFT and average KV hit ratio / decode TPS.
func ComputeSummary(traces []TraceRecord) Summary {
	sum := Summary{TotalTurns: len(traces)}
	if len(traces) == 0 {
		return sum
	}
	var ttfts []float64
	var kvSum float64
	var kvCount int
	var tpsSum float64
	var tpsCount int

	for _, tr := range traces {
		if tr.TTFTMs > 0 {
			ttfts = append(ttfts, tr.TTFTMs)
		}
		if tr.PromptTokensActual > 0 || tr.TokensCached > 0 {
			kvSum += tr.KVHitRatio
			kvCount++
		}
		if tr.DecodeTPS > 0 {
			tpsSum += tr.DecodeTPS
			tpsCount++
		}
	}

	if len(ttfts) > 0 {
		sort.Float64s(ttfts)
		sum.P50TTFTMs = percentile(ttfts, 0.50)
		sum.P95TTFTMs = percentile(ttfts, 0.95)
	}
	if kvCount > 0 {
		sum.AvgKVHitRatio = kvSum / float64(kvCount)
	}
	if tpsCount > 0 {
		sum.AvgDecodeTPS = tpsSum / float64(tpsCount)
	}
	return sum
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
