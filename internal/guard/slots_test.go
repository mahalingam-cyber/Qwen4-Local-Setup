package guard

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestSlotFilenameValidation(t *testing.T) {
	valid := SlotFilename("sess_abc123")
	if !ValidateSlotFilename(valid) {
		t.Fatalf("expected valid slot filename from SlotFilename, got %q", valid)
	}
	for _, bad := range []string{
		"",
		"short.slot",
		"../../../../etc/passwd",
		"0123456789abcdef.txt",
		"0123456789ABCDEF.slot",
		"0123456789abcde/.slot",
		`0123456789abcde\.slot`,
		"0123456789abcdef0.slot",
	} {
		if ValidateSlotFilename(bad) {
			t.Fatalf("expected ValidateSlotFilename(%q) to fail", bad)
		}
	}
}

func TestSlots_SaveRestoreAndGracefulFallback(t *testing.T) {
	var mu sync.Mutex
	var actions []string
	var failRestore atomic.Bool

	childSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/slots/0" {
			action := r.URL.Query().Get("action")
			raw, _ := io.ReadAll(r.Body)
			var body map[string]string
			_ = json.Unmarshal(raw, &body)
			mu.Lock()
			actions = append(actions, action+":"+body["filename"])
			mu.Unlock()
			if action == "restore" && failRestore.Load() {
				http.Error(w, "corrupt slot", http.StatusInternalServerError)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"ok":true}`))
			return
		}
		http.NotFound(w, r)
	}))
	defer childSrv.Close()

	childPort := childSrv.URL[strings.LastIndex(childSrv.URL, ":")+1:]
	routerSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `{"data":[{"id":"Qwen 4 - 35B","status":{"value":"loaded","args":["llama-server","--port",%q]}}]}`, childPort)
			return
		}
		if r.URL.Path == "/v1/chat/completions" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`))
			return
		}
		http.NotFound(w, r)
	}))
	defer routerSrv.Close()

	slotDir := filepath.Join(t.TempDir(), "slots")
	g, err := New(routerSrv.URL, 100000, 30000)
	if err != nil {
		t.Fatal(err)
	}
	g.SlotSaveDir = slotDir
	g.slotSaveCooldown = 10 * time.Millisecond
	defer g.Close()

	// 1. SaveSlotAsync posts action=save with strict 16-hex .slot filename
	sessionID := "sess_slot_test_1"
	expectedFile := SlotFilename(sessionID)
	g.SaveSlotAsync(sessionID)

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		mu.Lock()
		n := len(actions)
		mu.Unlock()
		if n > 0 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	mu.Lock()
	if len(actions) != 1 || actions[0] != "save:"+expectedFile {
		mu.Unlock()
		t.Fatalf("expected save:%s, got %v", expectedFile, actions)
	}
	actions = nil
	mu.Unlock()

	// 2. Write a non-empty slot file on disk and verify MaybeRestoreSlot restores once per child port
	if err := os.MkdirAll(slotDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(slotDir, expectedFile), []byte("kv-state"), 0o600); err != nil {
		t.Fatal(err)
	}

	g.MaybeRestoreSlot(context.Background(), sessionID)
	g.MaybeRestoreSlot(context.Background(), sessionID) // second call on same port should be skipped

	mu.Lock()
	if len(actions) != 1 || actions[0] != "restore:"+expectedFile {
		mu.Unlock()
		t.Fatalf("expected single restore:%s, got %v", expectedFile, actions)
	}
	actions = nil
	mu.Unlock()

	// 3. New session when child returns HTTP 500 degrades gracefully (does not panic or block)
	failRestore.Store(true)
	session2 := "sess_slot_test_2"
	if err := os.WriteFile(filepath.Join(slotDir, SlotFilename(session2)), []byte("bad-kv"), 0o600); err != nil {
		t.Fatal(err)
	}
	g.MaybeRestoreSlot(context.Background(), session2)
	mu.Lock()
	if len(actions) != 1 {
		mu.Unlock()
		t.Fatalf("expected restore attempt on session2, got %v", actions)
	}
	actions = nil
	mu.Unlock()

	// 3b. Transient failure did not mark port restored; once upstream recovers, retry succeeds and then caches
	failRestore.Store(false)
	g.MaybeRestoreSlot(context.Background(), session2)
	g.MaybeRestoreSlot(context.Background(), session2)
	mu.Lock()
	if len(actions) != 1 || actions[0] != "restore:"+SlotFilename(session2) {
		mu.Unlock()
		t.Fatalf("expected single successful retry restore for session2, got %v", actions)
	}
	mu.Unlock()

	// 4. Verify chat request still succeeds end-to-end even when slot restore fails
	gs := httptest.NewServer(g)
	defer gs.Close()
	st, _ := postJSON(t, gs.URL+"/v1/chat/completions", map[string]any{
		"model":    "Qwen 4 - 35B",
		"messages": []map[string]any{{"role": "user", "content": "hi"}},
	})
	if st != 200 {
		t.Fatalf("expected chat request to succeed despite failed slot restore, got %d", st)
	}
}
