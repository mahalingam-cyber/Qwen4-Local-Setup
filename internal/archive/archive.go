package archive

import (
	"bufio"
	"container/list"
	"crypto/sha256"
	"encoding/hex"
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
	// DefaultMaxRecallChars caps recall_archive responses to protect context budget.
	DefaultMaxRecallChars = 12000
	maxSegmentLen         = 128
	maxHotCacheBytes      = 16 << 20 // 16 MiB RAM cap for in-memory hot cache
)

type toolKey struct {
	sessionID string
	ref       string
}

type cacheNodeKind uint8

const (
	cacheKindTool cacheNodeKind = iota + 1
	cacheKindTurnBatch
)

type cacheNode struct {
	kind      cacheNodeKind
	tool      toolKey
	sessionID string
	size      int64
}

type hotToolEntry struct {
	key        toolKey
	content    string
	tsUnixNano int64
	size       int64
	elem       *list.Element
}

type hotTurnEntry struct {
	lineNo        int
	tsUnixNano    int64
	role          string
	rawLine       string
	snippetSource string
}

type searchHit struct {
	matchedTerms int
	exactPhrase  bool
	tsUnixNano   int64
	lineNo       int
	docLen       int
	tf           map[string]int
	bm25Score    float64
	formatted    string
}

const (
	bm25K1 = 1.2
	bm25B  = 0.75
)

func isASCIIAlphaNum(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
}

func isLowerByte(c byte) bool { return c >= 'a' && c <= 'z' }
func isUpperByte(c byte) bool { return c >= 'A' && c <= 'Z' }

// tokenizeCode splits text on non-alphanumeric delimiters (snake_case, kebab-case, punctuation)
// and CamelCase boundaries, emitting lowercase sub-tokens plus full CamelCase compound identifiers.
func tokenizeCode(text string) []string {
	if text == "" {
		return nil
	}
	var tokens []string
	n := len(text)
	i := 0
	for i < n {
		for i < n && !isASCIIAlphaNum(text[i]) {
			i++
		}
		if i >= n {
			break
		}
		start := i
		for i < n && isASCIIAlphaNum(text[i]) {
			i++
		}
		seg := text[start:i]
		subStart := 0
		subCount := 0
		for j := 1; j < len(seg); j++ {
			split := false
			if isUpperByte(seg[j]) && isLowerByte(seg[j-1]) {
				split = true
			} else if isUpperByte(seg[j]) && isUpperByte(seg[j-1]) && j+1 < len(seg) && isLowerByte(seg[j+1]) {
				split = true
			}
			if split {
				tokens = append(tokens, strings.ToLower(seg[subStart:j]))
				subStart = j
				subCount++
			}
		}
		tokens = append(tokens, strings.ToLower(seg[subStart:]))
		subCount++
		if subCount > 1 {
			tokens = append(tokens, strings.ToLower(seg))
		}
	}
	return tokens
}

func buildQueryTokens(query string) []string {
	raw := tokenizeCode(query)
	if len(raw) == 0 {
		for _, f := range strings.Fields(strings.ToLower(query)) {
			raw = append(raw, f)
		}
	}
	seen := make(map[string]struct{}, len(raw))
	out := make([]string, 0, len(raw))
	for _, t := range raw {
		if t == "" {
			continue
		}
		if _, ok := seen[t]; !ok {
			seen[t] = struct{}{}
			out = append(out, t)
		}
	}
	return out
}

func scoreCandidateLine(rawText, lowText, qLower string, qTokens []string) (matched int, exact bool, docLen int, tf map[string]int) {
	anySub := false
	for _, qt := range qTokens {
		if strings.Contains(lowText, qt) {
			anySub = true
			break
		}
	}
	if !anySub {
		return 0, false, 0, nil
	}

	tokSource := rawText
	if len(tokSource) > 65536 {
		tokSource = tokSource[:32768] + "\n" + tokSource[len(tokSource)-32768:]
	}
	docTokens := tokenizeCode(tokSource)
	docLen = len(docTokens)
	if len(rawText) > 65536 {
		docLen = len(rawText) / 6
	}
	if docLen < 1 {
		docLen = 1
	}

	tf = make(map[string]int, len(qTokens))
	qSet := make(map[string]struct{}, len(qTokens))
	for _, qt := range qTokens {
		qSet[qt] = struct{}{}
	}
	for _, dt := range docTokens {
		if _, want := qSet[dt]; want {
			tf[dt]++
		}
	}
	for _, qt := range qTokens {
		if tf[qt] == 0 && strings.Contains(lowText, qt) {
			tf[qt] = 1
		}
	}
	matched = len(tf)
	if matched == 0 {
		return 0, false, 0, nil
	}
	exact = qLower != "" && strings.Contains(lowText, qLower)
	return matched, exact, docLen, tf
}

func rankHitsBM25(hits []searchHit, totalDocs int, sumDocLen int64, qTokens []string, nowNano int64) {
	if len(hits) == 0 {
		return
	}
	if totalDocs < len(hits) {
		totalDocs = len(hits)
	}
	avgdl := 12.0
	if totalDocs > 0 && sumDocLen > 0 {
		avgdl = float64(sumDocLen) / float64(totalDocs)
	}
	if avgdl < 1.0 {
		avgdl = 1.0
	}

	df := make(map[string]int, len(qTokens))
	for _, h := range hits {
		for qt := range h.tf {
			df[qt]++
		}
	}

	qCount := float64(len(qTokens))
	if qCount < 1 {
		qCount = 1
	}
	for i := range hits {
		h := &hits[i]
		bm25 := 0.0
		dl := float64(h.docLen)
		if dl < 1 {
			dl = 1
		}
		for _, qt := range qTokens {
			tf := float64(h.tf[qt])
			if tf <= 0 {
				continue
			}
			nDF := float64(df[qt])
			idf := math.Log(1.0 + (float64(totalDocs)-nDF+0.5)/(nDF+0.5))
			denom := tf + bm25K1*(1.0-bm25B+bm25B*(dl/avgdl))
			bm25 += idf * ((tf * (bm25K1 + 1.0)) / denom)
		}
		coord := float64(h.matchedTerms) / qCount
		exactBonus := 0.0
		if h.exactPhrase {
			exactBonus = 2.0 * qCount
		}
		ageHours := 0.0
		if h.tsUnixNano > 0 && nowNano > h.tsUnixNano {
			ageHours = float64(nowNano-h.tsUnixNano) / float64(time.Hour)
		}
		recencyMult := 1.0 / (1.0 + 0.01*ageHours)
		h.bm25Score = (bm25 + exactBonus) * coord * recencyMult
	}

	sort.Slice(hits, func(i, j int) bool {
		if hits[i].matchedTerms != hits[j].matchedTerms {
			return hits[i].matchedTerms > hits[j].matchedTerms
		}
		if math.Abs(hits[i].bm25Score-hits[j].bm25Score) > 1e-9 {
			return hits[i].bm25Score > hits[j].bm25Score
		}
		if hits[i].exactPhrase != hits[j].exactPhrase {
			return hits[i].exactPhrase
		}
		if hits[i].tsUnixNano != hits[j].tsUnixNano {
			return hits[i].tsUnixNano > hits[j].tsUnixNano
		}
		return hits[i].lineNo > hits[j].lineNo
	})
}

// Store manages lossless per-session tool outputs and compacted turn logs on disk,
// backed by a bounded 16 MiB RWMutex-protected in-memory hot cache for sub-millisecond recall.
type Store struct {
	Dir string
	mu  sync.Mutex

	cacheMu       sync.RWMutex
	seenRefs      map[toolKey]struct{}
	knownSessions map[string]bool
	sessComplete  map[string]bool
	hotTools      map[toolKey]*hotToolEntry
	hotByRef      map[string][]*hotToolEntry
	hotTurns      map[string][]hotTurnEntry
	hotTurnElems  map[string][]*list.Element
	hotOrder      *list.List
	hotBytes      int64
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
	s := &Store{Dir: dir}
	s.initCache()
	return s
}

func (s *Store) initCache() {
	if s == nil {
		return
	}
	s.cacheMu.Lock()
	defer s.cacheMu.Unlock()
	s.initCacheLocked()
}

func (s *Store) initCacheLocked() {
	if s.seenRefs == nil {
		s.seenRefs = make(map[toolKey]struct{})
	}
	if s.knownSessions == nil {
		s.knownSessions = make(map[string]bool)
	}
	if s.sessComplete == nil {
		s.sessComplete = make(map[string]bool)
	}
	if s.hotTools == nil {
		s.hotTools = make(map[toolKey]*hotToolEntry)
	}
	if s.hotByRef == nil {
		s.hotByRef = make(map[string][]*hotToolEntry)
	}
	if s.hotTurns == nil {
		s.hotTurns = make(map[string][]hotTurnEntry)
	}
	if s.hotTurnElems == nil {
		s.hotTurnElems = make(map[string][]*list.Element)
	}
	if s.hotOrder == nil {
		s.hotOrder = list.New()
	}
}

func (s *Store) markSessionInitLocked(sessionID, sessDir string, createdNew bool) {
	s.initCacheLocked()
	if s.knownSessions[sessionID] {
		return
	}
	s.knownSessions[sessionID] = true
	if createdNew {
		s.sessComplete[sessionID] = true
		return
	}
	entries, err := os.ReadDir(sessDir)
	if err == nil && len(entries) == 0 {
		s.sessComplete[sessionID] = true
		return
	}
	s.sessComplete[sessionID] = false
}

func (s *Store) evictToFitLocked(needed int64) {
	s.initCacheLocked()
	for s.hotBytes+needed > maxHotCacheBytes && s.hotOrder.Len() > 0 {
		front := s.hotOrder.Front()
		if front == nil {
			break
		}
		node := front.Value.(cacheNode)
		switch node.kind {
		case cacheKindTool:
			s.hotOrder.Remove(front)
			delete(s.seenRefs, node.tool)
			if entry, ok := s.hotTools[node.tool]; ok {
				delete(s.hotTools, node.tool)
				s.removeRefIndexLocked(entry)
				s.hotBytes -= entry.size
				s.sessComplete[node.tool.sessionID] = false
				s.clearSessionTurnsLocked(node.tool.sessionID)
			}
		case cacheKindTurnBatch:
			s.clearSessionTurnsLocked(node.sessionID)
			s.sessComplete[node.sessionID] = false
		default:
			s.hotOrder.Remove(front)
		}
	}
}

func (s *Store) clearSessionTurnsLocked(sessionID string) {
	for _, el := range s.hotTurnElems[sessionID] {
		if node, ok := el.Value.(cacheNode); ok {
			s.hotBytes -= node.size
		}
		s.hotOrder.Remove(el)
	}
	delete(s.hotTurnElems, sessionID)
	delete(s.hotTurns, sessionID)
}

func (s *Store) removeRefIndexLocked(entry *hotToolEntry) {
	list := s.hotByRef[entry.key.ref]
	for i, item := range list {
		if item == entry {
			list = append(list[:i], list[i+1:]...)
			break
		}
	}
	if len(list) == 0 {
		delete(s.hotByRef, entry.key.ref)
	} else {
		s.hotByRef[entry.key.ref] = list
	}
}

func (s *Store) putHotToolLocked(sessionID, id, content string, tsNano int64) {
	s.initCacheLocked()
	key := toolKey{sessionID: sessionID, ref: id}
	if existing, ok := s.hotTools[key]; ok {
		s.hotOrder.MoveToBack(existing.elem)
		return
	}
	sz := int64(len(content))
	if sz > maxHotCacheBytes {
		s.sessComplete[sessionID] = false
		s.clearSessionTurnsLocked(sessionID)
		return
	}
	s.evictToFitLocked(sz)
	elem := s.hotOrder.PushBack(cacheNode{
		kind:      cacheKindTool,
		tool:      key,
		sessionID: sessionID,
		size:      sz,
	})
	entry := &hotToolEntry{
		key:        key,
		content:    content,
		tsUnixNano: tsNano,
		size:       sz,
		elem:       elem,
	}
	s.hotTools[key] = entry
	s.hotByRef[id] = append(s.hotByRef[id], entry)
	s.hotBytes += sz
}

func (s *Store) putHotTurnsLocked(sessionID string, batch []hotTurnEntry, batchBytes int64) {
	s.initCacheLocked()
	if !s.sessComplete[sessionID] {
		return
	}
	if batchBytes > maxHotCacheBytes {
		s.clearSessionTurnsLocked(sessionID)
		s.sessComplete[sessionID] = false
		return
	}
	s.evictToFitLocked(batchBytes)
	// Eviction for a newer batch could theoretically clear sessComplete if another session or this session itself got evicted; check again.
	if !s.sessComplete[sessionID] {
		return
	}
	elem := s.hotOrder.PushBack(cacheNode{
		kind:      cacheKindTurnBatch,
		sessionID: sessionID,
		size:      batchBytes,
	})
	s.hotTurns[sessionID] = append(s.hotTurns[sessionID], batch...)
	s.hotTurnElems[sessionID] = append(s.hotTurnElems[sessionID], elem)
	s.hotBytes += batchBytes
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

func (s *Store) sessionDir(sessionID string, create bool) (string, string, bool, error) {
	if err := validateSegment(sessionID, "session_id"); err != nil {
		return "", "", false, err
	}
	base, err := s.ensureBase()
	if err != nil {
		return "", "", false, err
	}
	cand := filepath.Join(base, sessionID)
	rel, err := filepath.Rel(base, cand)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
		return "", "", false, fmt.Errorf("path traversal rejected for session %q", sessionID)
	}
	createdNew := false
	if info, err := os.Lstat(cand); err == nil {
		if info.Mode()&os.ModeSymlink != 0 || !info.IsDir() {
			return "", "", false, fmt.Errorf("invalid session directory %q", sessionID)
		}
	} else if !create {
		return "", "", false, err
	} else {
		if err := os.MkdirAll(cand, 0o700); err != nil {
			return "", "", false, err
		}
		_ = os.Chmod(cand, 0o700)
		createdNew = true
	}
	return base, cand, createdNew, nil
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

// SaveToolOutput writes content verbatim to <Dir>/<sessionID>/tool_<id>.txt (0600) and populates
// the 16 MiB hot cache. Duplicate saves hit seenRefs and return in < 0.1 ms with zero disk I/O.
func (s *Store) SaveToolOutput(sessionID, content string) (string, int, error) {
	if sessionID == "" {
		sessionID = "default"
	}
	if err := validateSegment(sessionID, "session_id"); err != nil {
		return "", 0, err
	}
	sum := sha256.Sum256([]byte(content))
	id := hex.EncodeToString(sum[:])[:12]
	key := toolKey{sessionID: sessionID, ref: id}

	// Zero-I/O fast path if already saved and present in hot cache.
	s.cacheMu.RLock()
	_, seen := s.seenRefs[key]
	_, inHot := s.hotTools[key]
	s.cacheMu.RUnlock()
	if seen && inHot {
		return id, len(content), nil
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	_, sessDir, createdNew, err := s.sessionDir(sessionID, true)
	if err != nil {
		return "", 0, err
	}
	target, err := confineFile(sessDir, "tool_"+id+".txt")
	if err != nil {
		return "", 0, err
	}
	if info, err := os.Stat(target); err == nil && info.Size() == int64(len(content)) {
		_ = os.Chmod(target, 0o600)
		s.cacheMu.Lock()
		s.markSessionInitLocked(sessionID, sessDir, createdNew)
		s.seenRefs[key] = struct{}{}
		s.putHotToolLocked(sessionID, id, content, info.ModTime().UnixNano())
		s.cacheMu.Unlock()
		return id, len(content), nil
	}

	f, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return "", 0, err
	}
	bw := bufio.NewWriterSize(f, 64*1024)
	if _, err := bw.WriteString(content); err != nil {
		_ = f.Close()
		return "", 0, err
	}
	if err := bw.Flush(); err != nil {
		_ = f.Close()
		return "", 0, err
	}
	if err := f.Close(); err != nil {
		return "", 0, err
	}
	_ = os.Chmod(target, 0o600)

	nowNano := time.Now().UnixNano()
	s.cacheMu.Lock()
	s.markSessionInitLocked(sessionID, sessDir, createdNew)
	s.seenRefs[key] = struct{}{}
	s.putHotToolLocked(sessionID, id, content, nowNano)
	s.cacheMu.Unlock()
	return id, len(content), nil
}

// AppendTurns appends dropped conversation turns verbatim to <Dir>/<sessionID>/archive.jsonl (0600)
// using buffered I/O and indexes them into the in-memory hot cache for instant query recall.
func (s *Store) AppendTurns(sessionID string, turns []any) error {
	if len(turns) == 0 {
		return nil
	}
	if sessionID == "" {
		sessionID = "default"
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	_, sessDir, createdNew, err := s.sessionDir(sessionID, true)
	if err != nil {
		return err
	}
	target, err := confineFile(sessDir, "archive.jsonl")
	if err != nil {
		return err
	}
	existedArchive := false
	if info, statErr := os.Stat(target); statErr == nil && info.Size() > 0 {
		existedArchive = true
	}

	f, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return err
	}
	_ = os.Chmod(target, 0o600)

	bw := bufio.NewWriterSize(f, 64*1024)
	nowTime := time.Now().UTC()
	now := nowTime.Format(time.RFC3339Nano)
	nowNano := nowTime.UnixNano()

	batch := make([]hotTurnEntry, 0, len(turns))
	var batchBytes int64
	for _, t := range turns {
		rec := map[string]any{
			"ts":   now,
			"turn": t,
		}
		raw, err := json.Marshal(rec)
		if err != nil {
			_ = f.Close()
			return err
		}
		if _, err := bw.Write(raw); err != nil {
			_ = f.Close()
			return err
		}
		if err := bw.WriteByte('\n'); err != nil {
			_ = f.Close()
			return err
		}

		role := "unknown"
		snippetSrc := ""
		if tm, ok := t.(map[string]any); ok {
			if r, ok := tm["role"].(string); ok && r != "" {
				role = r
			}
			if c, ok := tm["content"].(string); ok && c != "" {
				snippetSrc = c
			}
		}
		if snippetSrc == "" {
			if rawTurn, err := json.Marshal(t); err == nil {
				snippetSrc = string(rawTurn)
			}
		}
		rawStr := string(raw)
		batchBytes += int64(len(rawStr))
		if snippetSrc != rawStr {
			batchBytes += int64(len(snippetSrc))
		}
		batch = append(batch, hotTurnEntry{
			tsUnixNano:    nowNano,
			role:          role,
			rawLine:       rawStr,
			snippetSource: snippetSrc,
		})
	}
	if err := bw.Flush(); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}

	s.cacheMu.Lock()
	s.markSessionInitLocked(sessionID, sessDir, createdNew)
	if existedArchive && len(s.hotTurns[sessionID]) == 0 {
		// Pre-existing archive.jsonl from a prior process has uncached earlier lines.
		s.sessComplete[sessionID] = false
	}
	if s.sessComplete[sessionID] {
		baseLine := len(s.hotTurns[sessionID])
		for i := range batch {
			batch[i].lineNo = baseLine + i + 1
		}
		s.putHotTurnsLocked(sessionID, batch, batchBytes)
	}
	s.cacheMu.Unlock()
	return nil
}

// Recall retrieves archived content by exact ref, keyword query, or lists available session entries, capped at maxChars (<= 12000).
// Lookups consult the RWMutex-protected hot cache first for sub-millisecond reads, falling back to NVMe disk on misses.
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

	if ref != "" {
		id := strings.TrimPrefix(ref, "tool_")
		if err := validateSegment(id, "ref"); err != nil {
			return "", err
		}
		if content, ok := s.lookupHotRef(sessionID, id); ok {
			return truncateUTF8(content, maxChars, fmt.Sprintf("\n[...truncated at %d chars; total=%d]", maxChars, len(content))), nil
		}
		sessions, err := s.listSessions(sessionID)
		if err != nil {
			return "", err
		}
		fileName := "tool_" + id + ".txt"
		for _, sess := range sessions {
			_, sessDir, _, err := s.sessionDir(sess, false)
			if err != nil {
				continue
			}
			target, err := confineFile(sessDir, fileName)
			if err != nil {
				return "", err
			}
			data, err := os.ReadFile(target)
			if err == nil {
				content := string(data)
				tsNano := time.Now().UnixNano()
				if info, serr := os.Stat(target); serr == nil {
					tsNano = info.ModTime().UnixNano()
				}
				s.cacheMu.Lock()
				s.seenRefs[toolKey{sessionID: sess, ref: id}] = struct{}{}
				s.putHotToolLocked(sess, id, content, tsNano)
				s.cacheMu.Unlock()
				return truncateUTF8(content, maxChars, fmt.Sprintf("\n[...truncated at %d chars; total=%d]", maxChars, len(content))), nil
			}
		}
		return "", fmt.Errorf("archive ref %q not found", ref)
	}

	if query != "" {
		qLower := strings.ToLower(query)
		terms := buildQueryTokens(query)
		if len(terms) == 0 {
			return "No matching archived entries found.", nil
		}

		// Fast path: if scoping to an active in-RAM session, skip disk directory listing completely.
		var sessions []string
		if sessionID != "" && s.isSessionComplete(sessionID) {
			sessions = []string{sessionID}
		} else {
			var err error
			sessions, err = s.listSessions(sessionID)
			if err != nil {
				return "", err
			}
		}

		var hits []searchHit
		totalDocs := 0
		var sumDocLen int64
		for _, sess := range sessions {
			if hotHits, nDocs, nLen, ok := s.searchHotSession(sess, qLower, terms); ok {
				hits = append(hits, hotHits...)
				totalDocs += nDocs
				sumDocLen += nLen
				continue
			}
			diskHits, nDocs, nLen := s.searchDiskSession(sess, qLower, terms)
			hits = append(hits, diskHits...)
			totalDocs += nDocs
			sumDocLen += nLen
		}
		if len(hits) == 0 {
			return "No matching archived entries found.", nil
		}
		rankHitsBM25(hits, totalDocs, sumDocLen, terms, time.Now().UnixNano())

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

	sessions, err := s.listSessions(sessionID)
	if err != nil {
		return "", err
	}
	if len(sessions) == 0 {
		return "No archived sessions found.", nil
	}
	var b strings.Builder
	for _, sess := range sessions {
		_, sessDir, _, err := s.sessionDir(sess, false)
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

func (s *Store) lookupHotRef(sessionID, id string) (string, bool) {
	s.cacheMu.RLock()
	if sessionID != "" {
		if entry, ok := s.hotTools[toolKey{sessionID: sessionID, ref: id}]; ok {
			content := entry.content
			s.cacheMu.RUnlock()
			return content, true
		}
		s.cacheMu.RUnlock()
		return "", false
	}
	entries := s.hotByRef[id]
	if len(entries) > 0 {
		best := entries[0]
		for _, cand := range entries[1:] {
			if cand.key.sessionID < best.key.sessionID {
				best = cand
			}
		}
		content := best.content
		s.cacheMu.RUnlock()
		return content, true
	}
	s.cacheMu.RUnlock()
	return "", false
}

func (s *Store) isSessionComplete(sessionID string) bool {
	s.cacheMu.RLock()
	ok := s.sessComplete[sessionID]
	s.cacheMu.RUnlock()
	return ok
}

func (s *Store) searchHotSession(sess, qLower string, terms []string) ([]searchHit, int, int64, bool) {
	s.cacheMu.RLock()
	if !s.sessComplete[sess] {
		s.cacheMu.RUnlock()
		return nil, 0, 0, false
	}
	turns := make([]hotTurnEntry, len(s.hotTurns[sess]))
	copy(turns, s.hotTurns[sess])

	var tools []*hotToolEntry
	for k, entry := range s.hotTools {
		if k.sessionID == sess {
			tools = append(tools, entry)
		}
	}
	s.cacheMu.RUnlock()

	sort.Slice(tools, func(i, j int) bool { return tools[i].key.ref < tools[j].key.ref })

	var hits []searchHit
	totalDocs := 0
	var sumDocLen int64
	for _, t := range turns {
		totalDocs++
		low := strings.ToLower(t.rawLine)
		matched, exact, docLen, tf := scoreCandidateLine(t.rawLine, low, qLower, terms)
		if matched == 0 {
			sumDocLen += int64(max(1, len(t.rawLine)/6))
			continue
		}
		sumDocLen += int64(docLen)
		snippet := extractBestSnippet(t.snippetSource, terms, 600)
		hits = append(hits, searchHit{
			matchedTerms: matched,
			exactPhrase:  exact,
			tsUnixNano:   t.tsUnixNano,
			lineNo:       t.lineNo,
			docLen:       docLen,
			tf:           tf,
			formatted: fmt.Sprintf("[score=%d session=%s turn=%d role=%s file=archive.jsonl:L%d] %s\n",
				matched, sess, t.lineNo, t.role, t.lineNo, snippet),
		})
	}

	for _, entry := range tools {
		toolHits, nDocs, nLen := scanTextLines(sess, entry.key.ref, "tool_"+entry.key.ref+".txt", entry.content, entry.tsUnixNano, qLower, terms)
		hits = append(hits, toolHits...)
		totalDocs += nDocs
		sumDocLen += nLen
	}
	return hits, totalDocs, sumDocLen, true
}

func scanTextLines(sess, refID, fileName, content string, tsNano int64, qLower string, terms []string) ([]searchHit, int, int64) {
	if content == "" {
		return nil, 0, 0
	}
	fullLower := strings.ToLower(content)
	anyMatch := false
	for _, term := range terms {
		if strings.Contains(fullLower, term) {
			anyMatch = true
			break
		}
	}
	if !anyMatch {
		linesEst := strings.Count(content, "\n") + 1
		return nil, linesEst, int64(max(linesEst, len(content)/6))
	}

	var hits []searchHit
	pos := 0
	lineNo := 0
	var sumDocLen int64
	for pos < len(content) {
		lineNo++
		nl := strings.IndexByte(content[pos:], '\n')
		var line string
		if nl < 0 {
			line = content[pos:]
			pos = len(content)
		} else {
			line = content[pos : pos+nl]
			pos += nl + 1
		}
		if len(line) > 0 && line[len(line)-1] == '\r' {
			line = line[:len(line)-1]
		}
		low := strings.ToLower(line)
		matched, exact, docLen, tf := scoreCandidateLine(line, low, qLower, terms)
		if matched == 0 {
			sumDocLen += int64(max(1, len(line)/6))
			continue
		}
		sumDocLen += int64(docLen)
		hits = append(hits, searchHit{
			matchedTerms: matched,
			exactPhrase:  exact,
			tsUnixNano:   tsNano,
			lineNo:       lineNo,
			docLen:       docLen,
			tf:           tf,
			formatted: fmt.Sprintf("[score=%d session=%s ref=%s file=%s:L%d] %s\n",
				matched, sess, refID, fileName, lineNo, extractBestSnippet(line, terms, 600)),
		})
	}
	return hits, lineNo, sumDocLen
}

func (s *Store) hotCacheBytes() int64 {
	s.cacheMu.RLock()
	defer s.cacheMu.RUnlock()
	return s.hotBytes
}

func (s *Store) searchDiskSession(sess, qLower string, terms []string) ([]searchHit, int, int64) {
	_, sessDir, _, err := s.sessionDir(sess, false)
	if err != nil {
		return nil, 0, 0
	}
	entries, err := os.ReadDir(sessDir)
	if err != nil {
		return nil, 0, 0
	}
	sort.Slice(entries, func(i, j int) bool { return entries[i].Name() < entries[j].Name() })

	var hits []searchHit
	totalDocs := 0
	var sumDocLen int64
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
		reader := bufio.NewReaderSize(f, 64*1024)
		lineNo := 0
		for {
			rawLine, readErr := reader.ReadBytes('\n')
			if len(rawLine) == 0 && readErr != nil {
				break
			}
			lineNo++
			totalDocs++
			line := strings.TrimRight(string(rawLine), "\r\n")
			low := strings.ToLower(line)
			matched, exact, docLen, tf := scoreCandidateLine(line, low, qLower, terms)
			if matched == 0 {
				sumDocLen += int64(max(1, len(line)/6))
				if readErr != nil {
					break
				}
				continue
			}
			sumDocLen += int64(docLen)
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
					matched, sess, refID, name, lineNo, extractBestSnippet(line, terms, 600))
			}

			hits = append(hits, searchHit{
				matchedTerms: matched,
				exactPhrase:  exact,
				tsUnixNano:   tsNano,
				lineNo:       lineNo,
				docLen:       docLen,
				tf:           tf,
				formatted:    formatted,
			})
			if readErr != nil {
				break
			}
		}
		_ = f.Close()
	}
	return hits, totalDocs, sumDocLen
}

func (s *Store) listSessions(only string) ([]string, error) {
	if only != "" {
		if _, _, _, err := s.sessionDir(only, false); err != nil {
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
