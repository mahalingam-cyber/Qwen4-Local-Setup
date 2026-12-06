package memory

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"
)

const DefaultMaxAge = 7 * 24 * time.Hour

// ProjectMemory stores a compacted session summary for a specific workspace/project.
type ProjectMemory struct {
	Key       string    `json:"key"`
	ProjectID string    `json:"project_id"`
	Summary   string    `json:"summary"`
	UpdatedAt time.Time `json:"updated_at"`
	SizeBytes int64     `json:"size_bytes,omitempty"`
}

// Store manages per-project JSON memory files on disk.
type Store struct {
	Dir string
}

var (
	cwdPathRe  = regexp.MustCompile(`(?i)(?:cwd|workspace|workdir|directory)\s*[:=]\s*["']?(/[^\s"'` + "`" + `,;)]+)`)
	homePathRe = regexp.MustCompile(`(/(?:home|Users|workspace|workspaces|srv|opt)/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*)`)
)

// Enabled returns true unless PROJECT_MEMORY is explicitly disabled ("0" or "false").
func Enabled() bool {
	v := strings.TrimSpace(os.Getenv("PROJECT_MEMORY"))
	return v != "0" && !strings.EqualFold(v, "false")
}

// DefaultDir returns ~/.cache/qwen4-memory.
func DefaultDir() string {
	home, _ := os.UserHomeDir()
	if home == "" {
		home = os.Getenv("HOME")
	}
	return filepath.Join(home, ".cache", "qwen4-memory")
}

// NewStore creates a Store rooted at dir (or DefaultDir if empty).
func NewStore(dir string) *Store {
	if dir == "" {
		dir = DefaultDir()
	}
	return &Store{Dir: dir}
}

// ProjectKey returns a stable 16-char SHA-256 hex prefix for a project ID.
func ProjectKey(projectID string) string {
	sum := sha256.Sum256([]byte(strings.TrimSpace(projectID)))
	return hex.EncodeToString(sum[:])[:16]
}

// DetectProjectID extracts a project identifier from X-Project-ID header or workspace paths in messages.
func DetectProjectID(headers http.Header, messages []any) string {
	if headers != nil {
		if v := strings.TrimSpace(headers.Get("X-Project-ID")); v != "" {
			return v
		}
	}
	limit := len(messages)
	if limit > 3 {
		limit = 3
	}
	for i := 0; i < limit; i++ {
		m, ok := messages[i].(map[string]any)
		if !ok {
			continue
		}
		txt, _ := m["content"].(string)
		if txt == "" {
			continue
		}
		if match := cwdPathRe.FindStringSubmatch(txt); len(match) >= 2 {
			return cleanPath(match[1])
		}
		if match := homePathRe.FindStringSubmatch(txt); len(match) >= 2 {
			return cleanPath(match[1])
		}
	}
	return ""
}

func cleanPath(p string) string {
	p = strings.TrimRight(p, ".,;:!?\"'`/")
	if p == "" {
		return "/"
	}
	return p
}

// Save writes the compacted summary for projectID to <key>.json.
func (s *Store) Save(projectID, summary string) error {
	if s == nil || projectID == "" || strings.TrimSpace(summary) == "" {
		return nil
	}
	if err := os.MkdirAll(s.Dir, 0o700); err != nil {
		return err
	}
	_ = os.Chmod(s.Dir, 0o700)
	key := ProjectKey(projectID)
	rec := ProjectMemory{
		Key:       key,
		ProjectID: projectID,
		Summary:   strings.TrimSpace(summary),
		UpdatedAt: time.Now(),
	}
	raw, err := json.MarshalIndent(rec, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(s.Dir, key+".json"), raw, 0o600)
}

// LoadFresh returns the saved ProjectMemory if it exists and is newer than maxAge.
func (s *Store) LoadFresh(projectID string, maxAge time.Duration) (*ProjectMemory, error) {
	if s == nil || projectID == "" {
		return nil, nil
	}
	path := filepath.Join(s.Dir, ProjectKey(projectID)+".json")
	raw, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var rec ProjectMemory
	if err := json.Unmarshal(raw, &rec); err != nil {
		return nil, err
	}
	if maxAge > 0 && time.Since(rec.UpdatedAt) > maxAge {
		return nil, nil
	}
	return &rec, nil
}

// List returns all saved project memories sorted newest first.
func (s *Store) List() ([]ProjectMemory, error) {
	if s == nil {
		return nil, nil
	}
	entries, err := os.ReadDir(s.Dir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var out []ProjectMemory
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") {
			continue
		}
		full := filepath.Join(s.Dir, e.Name())
		raw, err := os.ReadFile(full)
		if err != nil {
			continue
		}
		var rec ProjectMemory
		if err := json.Unmarshal(raw, &rec); err != nil {
			continue
		}
		if info, err := e.Info(); err == nil {
			rec.SizeBytes = info.Size()
		}
		out = append(out, rec)
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].UpdatedAt.After(out[j].UpdatedAt)
	})
	return out, nil
}

func isHexKey16(s string) bool {
	if len(s) != 16 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
			return false
		}
	}
	return true
}

// Clear removes a specific key/projectID or all memory files when target is "all" or "".
func (s *Store) Clear(target string) (int, error) {
	if s == nil {
		return 0, nil
	}
	if target == "" || target == "all" {
		entries, err := os.ReadDir(s.Dir)
		if err != nil {
			if os.IsNotExist(err) {
				return 0, nil
			}
			return 0, err
		}
		removed := 0
		for _, e := range entries {
			if !e.IsDir() && strings.HasSuffix(e.Name(), ".json") {
				if err := os.Remove(filepath.Join(s.Dir, e.Name())); err == nil {
					removed++
				}
			}
		}
		return removed, nil
	}

	if target == "." || target == ".." || strings.ContainsAny(target, `/\`) || strings.Contains(target, "..") {
		return 0, fmt.Errorf("invalid memory target %q: path traversal rejected", target)
	}

	absDir, err := filepath.Abs(s.Dir)
	if err != nil {
		return 0, err
	}
	removeConfined := func(key string) (bool, error) {
		cand := filepath.Join(absDir, key+".json")
		rel, err := filepath.Rel(absDir, cand)
		if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) || strings.Contains(rel, string(filepath.Separator)) {
			return false, fmt.Errorf("path traversal rejected for %q", target)
		}
		info, err := os.Lstat(cand)
		if err != nil {
			if os.IsNotExist(err) {
				return false, nil
			}
			return false, err
		}
		if info.Mode()&os.ModeSymlink != 0 || info.IsDir() {
			return false, fmt.Errorf("invalid memory file %q", rel)
		}
		if err := os.Remove(cand); err != nil {
			return false, err
		}
		return true, nil
	}

	if isHexKey16(target) {
		ok, err := removeConfined(target)
		if err != nil {
			return 0, err
		}
		if ok {
			return 1, nil
		}
	}
	ok, err := removeConfined(ProjectKey(target))
	if err != nil {
		return 0, err
	}
	if ok {
		return 1, nil
	}
	return 0, fmt.Errorf("memory not found for %q", target)
}
