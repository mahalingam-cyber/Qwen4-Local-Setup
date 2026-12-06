package archive

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	// DefaultMaxRecallChars caps recall_archive responses to protect context budget.
	DefaultMaxRecallChars = 12000
	maxSegmentLen         = 128
)

// Store manages lossless per-session tool outputs and compacted turn logs on disk.
type Store struct {
	Dir string
	mu  sync.Mutex
}

// DefaultDir returns $QWEN4_ARCHIVE_DIR or ~/.cache/qwen4-archive.
func DefaultDir() string {
	if v := strings.TrimSpace(os.Getenv("QWEN4_ARCHIVE_DIR")); v != "" {
		return v
	}
	home, _ := os.UserHomeDir()
	if home == "" {
		home = os.Getenv("HOME")
	}
	return filepath.Join(home, ".cache", "qwen4-archive")
}

// NewStore creates an archive Store rooted at dir (or DefaultDir when empty).
func NewStore(dir string) *Store {
	if strings.TrimSpace(dir) == "" {
		dir = DefaultDir()
	}
	return &Store{Dir: dir}
}

func validateSegment(seg, kind string) error {
	if seg == "" || seg == "." || seg == ".." || len(seg) > maxSegmentLen {
		return fmt.Errorf("invalid %s: %q", kind, seg)
	}
	if strings.ContainsAny(seg, `/\`) || strings.Contains(seg, "..") {
		return fmt.Errorf("path traversal rejected in %s: %q", kind, seg)
	}
	for i := 0; i < len(seg); i++ {
		c := seg[i]
		ok := (c >= 'a' && c <= 'z') ||
			(c >= 'A' && c <= 'Z') ||
			(c >= '0' && c <= '9') ||
			c == '.' || c == '_' || c == '-'
		if !ok {
			return fmt.Errorf("invalid character in %s: %q", kind, seg)
		}
	}
	return nil
}

func (s *Store) ensureBase() (string, error) {
	if s == nil || strings.TrimSpace(s.Dir) == "" {
		return "", fmt.Errorf("archive store not configured")
	}
	if err := os.MkdirAll(s.Dir, 0o700); err != nil {
		return "", err
	}
	_ = os.Chmod(s.Dir, 0o700)
	absBase, err := filepath.Abs(s.Dir)
	if err != nil {
		return "", err
	}
	if evalBase, err := filepath.EvalSymlinks(absBase); err == nil {
		return evalBase, nil
	}
	return absBase, nil
}

func (s *Store) sessionDir(sessionID string, create bool) (string, string, error) {
	if err := validateSegment(sessionID, "session_id"); err != nil {
		return "", "", err
	}
	base, err := s.ensureBase()
	if err != nil {
		return "", "", err
	}
	cand := filepath.Join(base, sessionID)
	rel, err := filepath.Rel(base, cand)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
		return "", "", fmt.Errorf("path traversal rejected for session %q", sessionID)
	}
	if info, err := os.Lstat(cand); err == nil {
		if info.Mode()&os.ModeSymlink != 0 || !info.IsDir() {
			return "", "", fmt.Errorf("invalid session directory %q", sessionID)
		}
	} else if !create {
		return "", "", err
	} else {
		if err := os.MkdirAll(cand, 0o700); err != nil {
			return "", "", err
		}
		_ = os.Chmod(cand, 0o700)
	}
	return base, cand, nil
}

func confineFile(sessDir, fileName string) (string, error) {
	if err := validateSegment(fileName, "filename"); err != nil {
		return "", err
	}
	target := filepath.Join(sessDir, fileName)
	rel, err := filepath.Rel(sessDir, target)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
		return "", fmt.Errorf("path traversal rejected for file %q", fileName)
	}
	if info, err := os.Lstat(target); err == nil {
		if info.Mode()&os.ModeSymlink != 0 {
			return "", fmt.Errorf("symlink rejected: %q", fileName)
		}
	}
	return target, nil
}

// SaveToolOutput writes content verbatim to <Dir>/<sessionID>/tool_<id>.txt (0600) and returns the ref id and char count.
func (s *Store) SaveToolOutput(sessionID, content string) (string, int, error) {
	if sessionID == "" {
		sessionID = "default"
	}
	sum := sha256.Sum256([]byte(content))
	id := hex.EncodeToString(sum[:])[:12]

	s.mu.Lock()
	defer s.mu.Unlock()

	_, sessDir, err := s.sessionDir(sessionID, true)
	if err != nil {
		return "", 0, err
	}
	target, err := confineFile(sessDir, "tool_"+id+".txt")
	if err != nil {
		return "", 0, err
	}
	if info, err := os.Stat(target); err == nil && info.Size() == int64(len(content)) {
		_ = os.Chmod(target, 0o600)
		return id, len(content), nil
	}
	if err := os.WriteFile(target, []byte(content), 0o600); err != nil {
		return "", 0, err
	}
	_ = os.Chmod(target, 0o600)
	return id, len(content), nil
}

// AppendTurns appends dropped conversation turns verbatim to <Dir>/<sessionID>/archive.jsonl (0600).
func (s *Store) AppendTurns(sessionID string, turns []any) error {
	if len(turns) == 0 {
		return nil
	}
	if sessionID == "" {
		sessionID = "default"
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	_, sessDir, err := s.sessionDir(sessionID, true)
	if err != nil {
		return err
	}
	target, err := confineFile(sessDir, "archive.jsonl")
	if err != nil {
		return err
	}
	f, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return err
	}
	defer f.Close()
	_ = os.Chmod(target, 0o600)

	now := time.Now().UTC().Format(time.RFC3339Nano)
	for _, t := range turns {
		rec := map[string]any{
			"ts":   now,
			"turn": t,
		}
		raw, err := json.Marshal(rec)
		if err != nil {
			return err
		}
		if _, err := f.Write(append(raw, '\n')); err != nil {
			return err
		}
	}
	return nil
}

// Recall retrieves archived content by exact ref, keyword query, or lists available session entries, capped at maxChars (<= 12000).
func (s *Store) Recall(ref, query, sessionID string, maxChars int) (string, error) {
	if s == nil {
		return "", fmt.Errorf("archive store unavailable")
	}
	if maxChars <= 0 || maxChars > DefaultMaxRecallChars {
		maxChars = DefaultMaxRecallChars
	}
	ref = strings.TrimSpace(ref)
	query = strings.TrimSpace(query)
	sessionID = strings.TrimSpace(sessionID)

	if sessionID != "" {
		if err := validateSegment(sessionID, "session_id"); err != nil {
			return "", err
		}
	}

	sessions, err := s.listSessions(sessionID)
	if err != nil {
		return "", err
	}

	if ref != "" {
		id := strings.TrimPrefix(ref, "tool_")
		if err := validateSegment(id, "ref"); err != nil {
			return "", err
		}
		fileName := "tool_" + id + ".txt"
		for _, sess := range sessions {
			_, sessDir, err := s.sessionDir(sess, false)
			if err != nil {
				continue
			}
			target, err := confineFile(sessDir, fileName)
			if err != nil {
				return "", err
			}
			data, err := os.ReadFile(target)
			if err == nil {
				return truncateUTF8(string(data), maxChars, fmt.Sprintf("\n[...truncated at %d chars; total=%d]", maxChars, len(data))), nil
			}
		}
		return "", fmt.Errorf("archive ref %q not found", ref)
	}

	if query != "" {
		type searchHit struct {
			matchedTerms int
			exactPhrase  bool
			tsUnixNano   int64
			lineNo       int
			formatted    string
		}

		qLower := strings.ToLower(query)
		rawTerms := strings.Fields(qLower)
		termSeen := make(map[string]struct{}, len(rawTerms))
		terms := make([]string, 0, len(rawTerms))
		for _, t := range rawTerms {
			if _, ok := termSeen[t]; !ok {
				termSeen[t] = struct{}{}
				terms = append(terms, t)
			}
		}
		if len(terms) == 0 {
			return "No matching archived entries found.", nil
		}

		var hits []searchHit
		for _, sess := range sessions {
			_, sessDir, err := s.sessionDir(sess, false)
			if err != nil {
				continue
			}
			entries, err := os.ReadDir(sessDir)
			if err != nil {
				continue
			}
			sort.Slice(entries, func(i, j int) bool { return entries[i].Name() < entries[j].Name() })
			for _, e := range entries {
				if e.IsDir() || e.Type()&os.ModeSymlink != 0 {
					continue
				}
				name := e.Name()
				if !strings.HasSuffix(name, ".txt") && name != "archive.jsonl" {
					continue
				}
				target, err := confineFile(sessDir, name)
				if err != nil {
					continue
				}
				var fileTimeNano int64
				if info, err := e.Info(); err == nil {
					fileTimeNano = info.ModTime().UnixNano()
				}
				f, err := os.Open(target)
				if err != nil {
					continue
				}
				sc := bufio.NewScanner(f)
				sc.Buffer(make([]byte, 16*1024), 4*1024*1024)
				lineNo := 0
				for sc.Scan() {
					lineNo++
					line := sc.Text()
					low := strings.ToLower(line)
					matched := 0
					for _, t := range terms {
						if strings.Contains(low, t) {
							matched++
						}
					}
					if matched == 0 {
						continue
					}
					exact := strings.Contains(low, qLower)
					tsNano := fileTimeNano

					var formatted string
					if name == "archive.jsonl" {
						role := "unknown"
						snippet := line
						var rec struct {
							TS   string         `json:"ts"`
							Turn map[string]any `json:"turn"`
						}
						if json.Unmarshal([]byte(line), &rec) == nil {
							if parsedTS, err := time.Parse(time.RFC3339Nano, rec.TS); err == nil {
								tsNano = parsedTS.UnixNano()
							}
							if r, ok := rec.Turn["role"].(string); ok && r != "" {
								role = r
							}
							if c, ok := rec.Turn["content"].(string); ok && c != "" {
								snippet = extractBestSnippet(c, terms, 600)
							} else if rawTurn, err := json.Marshal(rec.Turn); err == nil {
								snippet = extractBestSnippet(string(rawTurn), terms, 600)
							}
						}
						formatted = fmt.Sprintf("[score=%d session=%s turn=%d role=%s file=archive.jsonl:L%d] %s\n",
							matched, sess, lineNo, role, lineNo, snippet)
					} else {
						refID := strings.TrimSuffix(strings.TrimPrefix(name, "tool_"), ".txt")
						formatted = fmt.Sprintf("[score=%d session=%s ref=%s file=%s:L%d] %s\n",
							matched, sess, refID, name, lineNo, truncateUTF8(line, 600, "..."))
					}

					hits = append(hits, searchHit{
						matchedTerms: matched,
						exactPhrase:  exact,
						tsUnixNano:   tsNano,
						lineNo:       lineNo,
						formatted:    formatted,
					})
				}
				_ = f.Close()
			}
		}
		if len(hits) == 0 {
			return "No matching archived entries found.", nil
		}
		sort.Slice(hits, func(i, j int) bool {
			if hits[i].matchedTerms != hits[j].matchedTerms {
				return hits[i].matchedTerms > hits[j].matchedTerms
			}
			if hits[i].exactPhrase != hits[j].exactPhrase {
				return hits[i].exactPhrase
			}
			if hits[i].tsUnixNano != hits[j].tsUnixNano {
				return hits[i].tsUnixNano > hits[j].tsUnixNano
			}
			return hits[i].lineNo > hits[j].lineNo
		})

		var b strings.Builder
		for _, h := range hits {
			if b.Len()+len(h.formatted) > maxChars {
				rem := maxChars - b.Len()
				if rem > 32 {
					b.WriteString(truncateUTF8(h.formatted, rem, "\n[...truncated]"))
				}
				break
			}
			b.WriteString(h.formatted)
		}
		return b.String(), nil
	}

	if len(sessions) == 0 {
		return "No archived sessions found.", nil
	}
	var b strings.Builder
	for _, sess := range sessions {
		_, sessDir, err := s.sessionDir(sess, false)
		if err != nil {
			continue
		}
		entries, err := os.ReadDir(sessDir)
		if err != nil {
			continue
		}
		var names []string
		for _, e := range entries {
			if !e.IsDir() {
				names = append(names, e.Name())
			}
		}
		sort.Strings(names)
		line := fmt.Sprintf("session %s: %s\n", sess, strings.Join(names, ", "))
		if b.Len()+len(line) > maxChars {
			break
		}
		b.WriteString(line)
	}
	if b.Len() == 0 {
		return "No archived files found.", nil
	}
	return b.String(), nil
}

func (s *Store) listSessions(only string) ([]string, error) {
	if only != "" {
		if _, _, err := s.sessionDir(only, false); err != nil {
			if os.IsNotExist(err) {
				return nil, nil
			}
			return nil, err
		}
		return []string{only}, nil
	}
	base, err := s.ensureBase()
	if err != nil {
		return nil, err
	}
	entries, err := os.ReadDir(base)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var out []string
	for _, e := range entries {
		if !e.IsDir() || e.Type()&os.ModeSymlink != 0 {
			continue
		}
		if err := validateSegment(e.Name(), "session_id"); err == nil {
			out = append(out, e.Name())
		}
	}
	sort.Strings(out)
	return out, nil
}

func truncateUTF8(s string, maxBytes int, suffix string) string {
	if len(s) <= maxBytes {
		return s
	}
	limit := maxBytes - len(suffix)
	if limit <= 0 {
		if maxBytes <= 0 {
			return ""
		}
		limit = maxBytes
		suffix = ""
	}
	if limit > len(s) {
		limit = len(s)
	}
	for limit > 0 && (s[limit]&0xC0) == 0x80 {
		limit--
	}
	return s[:limit] + suffix
}

func extractBestSnippet(text string, terms []string, maxBytes int) string {
	if len(text) <= maxBytes {
		return text
	}
	low := strings.ToLower(text)
	bestIdx := -1
	for _, t := range terms {
		if idx := strings.Index(low, t); idx >= 0 && (bestIdx < 0 || idx < bestIdx) {
			bestIdx = idx
		}
	}
	if bestIdx < 0 {
		return truncateUTF8(text, maxBytes, "...")
	}
	start := bestIdx - maxBytes/3
	if start < 0 {
		start = 0
	}
	for start > 0 && start < len(text) && (text[start]&0xC0) == 0x80 {
		start++
	}
	end := start + maxBytes
	if end > len(text) {
		end = len(text)
	}
	for end > start && end < len(text) && (text[end]&0xC0) == 0x80 {
		end--
	}
	snip := text[start:end]
	if start > 0 {
		snip = "..." + snip
	}
	if end < len(text) {
		snip += "..."
	}
	return snip
}
