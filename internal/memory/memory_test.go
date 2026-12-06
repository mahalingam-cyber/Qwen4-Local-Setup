package memory

import (
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestDetectProjectID(t *testing.T) {
	h := http.Header{}
	h.Set("X-Project-ID", "my-repo")
	if got := DetectProjectID(h, nil); got != "my-repo" {
		t.Fatalf("expected my-repo, got %q", got)
	}

	msgs := []any{
		map[string]any{"role": "system", "content": "You are a coding agent. cwd: /home/dev/projects/api-server."},
		map[string]any{"role": "user", "content": "fix bug"},
	}
	if got := DetectProjectID(nil, msgs); got != "/home/dev/projects/api-server" {
		t.Fatalf("expected /home/dev/projects/api-server, got %q", got)
	}

	noPath := []any{map[string]any{"role": "user", "content": "hello world"}}
	if got := DetectProjectID(nil, noPath); got != "" {
		t.Fatalf("expected empty project id, got %q", got)
	}
}

func TestStoreSaveLoadListClear(t *testing.T) {
	dir := t.TempDir()
	st := NewStore(dir)

	if err := st.Save("/home/dev/repo-a", "Refactored guard proxy and added tests."); err != nil {
		t.Fatalf("Save failed: %v", err)
	}
	dirInfo, err := os.Stat(dir)
	if err != nil {
		t.Fatalf("Stat dir failed: %v", err)
	}
	if mode := dirInfo.Mode().Perm(); mode != 0o700 {
		t.Fatalf("expected dir mode 0700, got %o", mode)
	}
	memFile := filepath.Join(dir, ProjectKey("/home/dev/repo-a")+".json")
	fileInfo, err := os.Stat(memFile)
	if err != nil {
		t.Fatalf("Stat memory file failed: %v", err)
	}
	if mode := fileInfo.Mode().Perm(); mode != 0o600 {
		t.Fatalf("expected file mode 0600, got %o", mode)
	}
	if err := st.Save("/home/dev/repo-b", "Fixed CUDA arch detection."); err != nil {
		t.Fatalf("Save failed: %v", err)
	}

	rec, err := st.LoadFresh("/home/dev/repo-a", DefaultMaxAge)
	if err != nil || rec == nil {
		t.Fatalf("LoadFresh failed: rec=%v err=%v", rec, err)
	}
	if rec.Summary != "Refactored guard proxy and added tests." {
		t.Fatalf("unexpected summary: %q", rec.Summary)
	}

	list, err := st.List()
	if err != nil || len(list) != 2 {
		t.Fatalf("expected 2 items, got %d (err=%v)", len(list), err)
	}

	// Expired record (> 7 days) should not be returned by LoadFresh
	oldPath := filepath.Join(dir, ProjectKey("/home/dev/repo-a")+".json")
	oldJSON := `{"key":"` + ProjectKey("/home/dev/repo-a") + `","project_id":"/home/dev/repo-a","summary":"old","updated_at":"2020-01-01T00:00:00Z"}`
	if err := os.WriteFile(oldPath, []byte(oldJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	expired, err := st.LoadFresh("/home/dev/repo-a", 7*24*time.Hour)
	if err != nil || expired != nil {
		t.Fatalf("expected nil for expired memory, got %+v (err=%v)", expired, err)
	}

	// Path traversal targets must be rejected
	outsideFile := filepath.Join(filepath.Dir(dir), "outside_secret.json")
	if err := os.WriteFile(outsideFile, []byte(`{"keep":true}`), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{"../../etc/passwd", "../outside_secret", `..\outside_secret`, ".", ".."} {
		if _, err := st.Clear(bad); err == nil {
			t.Fatalf("expected Clear(%q) to fail with path traversal error", bad)
		}
	}
	if _, err := os.Stat(outsideFile); err != nil {
		t.Fatalf("outside file should remain untouched: %v", err)
	}

	// Clear single key
	n, err := st.Clear(ProjectKey("/home/dev/repo-a"))
	if err != nil || n != 1 {
		t.Fatalf("Clear single failed: n=%d err=%v", n, err)
	}

	// Clear all remaining
	n, err = st.Clear("all")
	if err != nil || n != 1 {
		t.Fatalf("Clear all failed: n=%d err=%v", n, err)
	}
	list, _ = st.List()
	if len(list) != 0 {
		t.Fatalf("expected empty list after clear all, got %d", len(list))
	}
}
