package archive

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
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
