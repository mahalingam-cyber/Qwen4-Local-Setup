package archive

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestStore_SaveAndRecallByRefAndQuery(t *testing.T) {
	base := t.TempDir()
	st := NewStore(base)

	payload := "line1: alpha\nline2: NEEDLE_SECRET_SYMBOL = 42\n" + strings.Repeat("Z", 5000)
	ref, n, err := st.SaveToolOutput("sess_abc123", payload)
	if err != nil {
		t.Fatalf("SaveToolOutput failed: %v", err)
	}
	if n != len(payload) || ref == "" {
		t.Fatalf("unexpected ref=%q len=%d", ref, n)
	}

	toolPath := filepath.Join(base, "sess_abc123", "tool_"+ref+".txt")
	info, err := os.Stat(toolPath)
	if err != nil {
		t.Fatalf("expected file at %s: %v", toolPath, err)
	}
	if mode := info.Mode().Perm(); mode != 0o600 {
		t.Fatalf("expected mode 0600, got %o", mode)
	}

	got, err := st.Recall(ref, "", "", 0)
	if err != nil {
		t.Fatalf("Recall by ref failed: %v", err)
	}
	if got != payload {
		t.Fatalf("recalled content mismatch: len=%d want=%d", len(got), len(payload))
	}

	if err := st.AppendTurns("sess_abc123", []any{
		map[string]any{"role": "user", "content": "fix COMPACT_TARGET_XYZ in main.go"},
		map[string]any{"role": "assistant", "content": "working on it"},
	}); err != nil {
		t.Fatalf("AppendTurns failed: %v", err)
	}

	qGot, err := st.Recall("", "COMPACT_TARGET_XYZ", "sess_abc123", 12000)
	if err != nil {
		t.Fatalf("Recall by query failed: %v", err)
	}
	if !strings.Contains(qGot, "archive.jsonl") || !strings.Contains(qGot, "COMPACT_TARGET_XYZ") {
		t.Fatalf("expected archive.jsonl hit, got %q", qGot)
	}

	tGot, err := st.Recall("", "NEEDLE_SECRET_SYMBOL", "", 12000)
	if err != nil {
		t.Fatalf("Recall tool query failed: %v", err)
	}
	if !strings.Contains(tGot, "tool_"+ref+".txt") || !strings.Contains(tGot, "NEEDLE_SECRET_SYMBOL") {
		t.Fatalf("expected tool file hit, got %q", tGot)
	}
}

func TestStore_RejectsPathTraversalAndCapsMaxChars(t *testing.T) {
	base := t.TempDir()
	st := NewStore(base)

	for _, bad := range []string{"../etc/passwd", "../../secret", "a/b", `a\b`, ".", ".."} {
		if _, _, err := st.SaveToolOutput(bad, "x"); err == nil {
			t.Fatalf("expected SaveToolOutput(%q) to fail", bad)
		}
		if _, err := st.Recall(bad, "", "", 100); err == nil {
			t.Fatalf("expected Recall(ref=%q) to fail", bad)
		}
		if _, err := st.Recall("", "foo", bad, 100); err == nil {
			t.Fatalf("expected Recall(session=%q) to fail", bad)
		}
	}

	big := strings.Repeat("A", 20000)
	ref, _, err := st.SaveToolOutput("sess_big", big)
	if err != nil {
		t.Fatal(err)
	}
	got, err := st.Recall(ref, "", "sess_big", 50000)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) > DefaultMaxRecallChars {
		t.Fatalf("expected Recall capped at %d chars, got %d", DefaultMaxRecallChars, len(got))
	}
}

func TestStore_RankedRecallMultiTermAndRecency(t *testing.T) {
	base := t.TempDir()
	st := NewStore(base)

	// Tool output with two matching lines: one matches 1 term, one matches both terms
	content := "alpha only line\nbeta only line\nalpha and beta exact_match line\n"
	ref, _, err := st.SaveToolOutput("sess_rank", content)
	if err != nil {
		t.Fatal(err)
	}
	// Earlier and later turns in archive.jsonl
	if err := st.AppendTurns("sess_rank", []any{
		map[string]any{"role": "user", "content": "older turn mentioning alpha"},
		map[string]any{"role": "assistant", "content": "newer turn mentioning alpha and beta together"},
	}); err != nil {
		t.Fatal(err)
	}

	got, err := st.Recall("", "alpha beta", "sess_rank", 12000)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(got), "\n")
	if len(lines) < 2 {
		t.Fatalf("expected ranked hits, got %q", got)
	}
	// Top hits must have score=2 (both terms) before score=1 hits
	if !strings.Contains(lines[0], "score=2") {
		t.Fatalf("expected top hit to have score=2, got %q\nall:\n%s", lines[0], got)
	}
	if !strings.Contains(got, "ref="+ref) || !strings.Contains(got, "role=assistant") {
		t.Fatalf("expected ref and role metadata in ranked results, got:\n%s", got)
	}
}

func TestStore_HotCacheSpeedColdDiskLossless35KAndEviction(t *testing.T) {
	base := t.TempDir()
	st := NewStore(base)

	// 36K+ payload (>35K) with distinct markers across head and deep tail
	payload36K := "HEAD_MARKER_35K\n" + strings.Repeat("line_padding_abcdef\n", 1800) + "DEEP_NEEDLE_EXACT_LINE_98765 = true\n"
	if len(payload36K) < 35000 {
		t.Fatalf("expected >=35K payload, got %d", len(payload36K))
	}

	tSave := time.Now()
	ref36K, n, err := st.SaveToolOutput("sess_speed", payload36K)
	saveElapsed := time.Since(tSave)
	if err != nil || n != len(payload36K) {
		t.Fatalf("SaveToolOutput failed: err=%v n=%d", err, n)
	}
	if saveElapsed > 50*time.Millisecond {
		t.Fatalf("SaveToolOutput exceeded 50ms: %v", saveElapsed)
	}

	// Duplicate save must hit seenRefs zero-I/O fast path
	tDup := time.Now()
	refDup, _, err := st.SaveToolOutput("sess_speed", payload36K)
	dupElapsed := time.Since(tDup)
	if err != nil || refDup != ref36K {
		t.Fatalf("duplicate SaveToolOutput mismatch: %v %q", err, refDup)
	}
	if dupElapsed > 10*time.Millisecond {
		t.Fatalf("duplicate SaveToolOutput too slow: %v", dupElapsed)
	}

	if err := st.AppendTurns("sess_speed", []any{
		map[string]any{"role": "user", "content": "Locate HOT_TURN_MARKER_444 in archive"},
		map[string]any{"role": "assistant", "content": "Inspecting"},
	}); err != nil {
		t.Fatal(err)
	}

	// Verify exact lossless on-disk file
	diskBytes, err := os.ReadFile(filepath.Join(base, "sess_speed", "tool_"+ref36K+".txt"))
	if err != nil || string(diskBytes) != payload36K {
		t.Fatalf("on-disk verbatim mismatch: err=%v len=%d want=%d", err, len(diskBytes), len(payload36K))
	}

	// 1. Hot-cache Recall by ref & query (< 50 ms)
	tHotRef := time.Now()
	gotRefHot, err := st.Recall(ref36K, "", "sess_speed", 12000)
	if err != nil || time.Since(tHotRef) > 50*time.Millisecond {
		t.Fatalf("hot Recall(ref) failed/slow: err=%v took=%v", err, time.Since(tHotRef))
	}
	if !strings.HasPrefix(payload36K, strings.Split(gotRefHot, "\n[...truncated")[0]) || !strings.HasPrefix(gotRefHot, "HEAD_MARKER_35K") {
		t.Fatalf("hot Recall(ref) verbatim mismatch: %q", gotRefHot[:120])
	}

	tHotQuery := time.Now()
	gotQueryHot, err := st.Recall("", "DEEP_NEEDLE_EXACT_LINE_98765", "sess_speed", 12000)
	if err != nil || time.Since(tHotQuery) > 50*time.Millisecond {
		t.Fatalf("hot Recall(query) failed/slow: err=%v took=%v", err, time.Since(tHotQuery))
	}
	if !strings.Contains(gotQueryHot, "DEEP_NEEDLE_EXACT_LINE_98765 = true") || !strings.Contains(gotQueryHot, "ref="+ref36K) {
		t.Fatalf("hot Recall(query) missing expected verbatim snippet: %q", gotQueryHot)
	}

	gotTurnHot, err := st.Recall("", "HOT_TURN_MARKER_444", "sess_speed", 12000)
	if err != nil || !strings.Contains(gotTurnHot, "HOT_TURN_MARKER_444") {
		t.Fatalf("hot Recall(turn query) failed: err=%v got=%q", err, gotTurnHot)
	}

	// 2. Cold-disk Recall via fresh Store (< 50 ms)
	cold := NewStore(base)
	tColdRef := time.Now()
	gotRefCold, err := cold.Recall(ref36K, "", "sess_speed", 12000)
	if err != nil || time.Since(tColdRef) > 50*time.Millisecond {
		t.Fatalf("cold Recall(ref) failed/slow: err=%v took=%v", err, time.Since(tColdRef))
	}
	if gotRefCold != gotRefHot {
		t.Fatalf("cold Recall(ref) differed from hot Recall(ref)")
	}

	tColdQuery := time.Now()
	gotQueryCold, err := cold.Recall("", "DEEP_NEEDLE_EXACT_LINE_98765", "sess_speed", 12000)
	if err != nil || time.Since(tColdQuery) > 50*time.Millisecond {
		t.Fatalf("cold Recall(query) failed/slow: err=%v took=%v", err, time.Since(tColdQuery))
	}
	if !strings.Contains(gotQueryCold, "DEEP_NEEDLE_EXACT_LINE_98765 = true") {
		t.Fatalf("cold Recall(query) missing expected snippet: %q", gotQueryCold)
	}

	// 3. 16 MiB RAM cap eviction test: write > 18 MiB across refs, confirm RAM <= 16 MiB and evicted entry falls back to disk
	chunk := strings.Repeat("Z", 1024*1024) // 1 MiB
	var evictedRef string
	for i := 0; i < 18; i++ {
		p := fmt.Sprintf("CHUNK_%02d_%s", i, chunk[:1024*1024-12])
		r, _, err := st.SaveToolOutput("sess_cap", p)
		if err != nil {
			t.Fatal(err)
		}
		if i == 0 {
			evictedRef = r
		}
	}
	if hb := st.hotCacheBytes(); hb > maxHotCacheBytes {
		t.Fatalf("hot cache exceeded 16 MiB cap: %d > %d", hb, maxHotCacheBytes)
	}
	gotEvicted, err := st.Recall(evictedRef, "", "sess_cap", 12000)
	if err != nil || !strings.HasPrefix(gotEvicted, "CHUNK_00_") {
		t.Fatalf("expected evicted entry to recall from disk fallback, got err=%v prefix=%q", err, gotEvicted[:32])
	}

	// 4. Cold-disk search handles single lines > 4 MiB without bufio.Scanner ErrTooLong
	hugeLine := strings.Repeat("X", 5*1024*1024) + "_HUGE_5MB_NEEDLE\n"
	if _, _, err := st.SaveToolOutput("sess_huge_line", hugeLine); err != nil {
		t.Fatal(err)
	}
	coldHuge := NewStore(base)
	gotHuge, err := coldHuge.Recall("", "HUGE_5MB_NEEDLE", "sess_huge_line", 12000)
	if err != nil || !strings.Contains(gotHuge, "sess_huge_line") {
		t.Fatalf("expected cold-disk recall on >4 MiB line, got err=%v res=%q", err, gotHuge)
	}
}

func TestStore_BM25AndCodeTokenizerCamelSnake(t *testing.T) {
	toks := tokenizeCode("VerifyJWTToken")
	want := []string{"verify", "jwt", "token", "verifyjwttoken"}
	if len(toks) != len(want) {
		t.Fatalf("tokenizeCode(VerifyJWTToken) = %v, want %v", toks, want)
	}
	for i := range want {
		if toks[i] != want[i] {
			t.Fatalf("tokenizeCode(VerifyJWTToken)[%d] = %q, want %q", i, toks[i], want[i])
		}
	}

	st := NewStore(t.TempDir())
	code := "package auth\n// unrelated line\nfunc VerifyJWTToken(tok string) bool { return len(tok) > 0 }\n"
	if _, _, err := st.SaveToolOutput("sess_bm25", code); err != nil {
		t.Fatal(err)
	}

	for _, q := range []string{"jwt token", "verify_jwt"} {
		t0 := time.Now()
		got, err := st.Recall("", q, "sess_bm25", 12000)
		elapsed := time.Since(t0)
		if err != nil {
			t.Fatalf("Recall(%q) failed: %v", q, err)
		}
		if elapsed > 50*time.Millisecond {
			t.Fatalf("Recall(%q) exceeded 50ms: %v", q, elapsed)
		}
		if !strings.Contains(got, "VerifyJWTToken") {
			t.Fatalf("Recall(%q) did not match VerifyJWTToken:\n%s", q, got)
		}
	}
}
