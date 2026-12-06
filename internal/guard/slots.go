package guard

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const (
	defaultSlotIdleDelay    = 60 * time.Second
	defaultSlotSaveCooldown = 30 * time.Second
	slotSaveTimeout         = 10 * time.Second
	slotRestoreTimeout      = 5 * time.Second
)

// DefaultSlotDir returns $QWEN4_SLOT_DIR or ~/.cache/qwen4-slots.
func DefaultSlotDir() string {
	if v := strings.TrimSpace(os.Getenv("QWEN4_SLOT_DIR")); v != "" {
		return v
	}
	home, _ := os.UserHomeDir()
	if home == "" {
		home = os.Getenv("HOME")
	}
	return filepath.Join(home, ".cache", "qwen4-slots")
}

// SlotFilename derives a strict 16-char lowercase hex slot filename from sessionID.
func SlotFilename(sessionID string) string {
	id := strings.TrimSpace(sessionID)
	if id == "" {
		id = "default"
	}
	sum := sha256.Sum256([]byte(id))
	return hex.EncodeToString(sum[:])[:16] + ".slot"
}

// ValidateSlotFilename enforces ^[a-f0-9]{16}\.slot$ with no path separators or traversal.
func ValidateSlotFilename(name string) bool {
	if len(name) != 21 || !strings.HasSuffix(name, ".slot") {
		return false
	}
	if strings.ContainsAny(name, `/\`) || strings.Contains(name, "..") {
		return false
	}
	for i := 0; i < 16; i++ {
		c := name[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
			return false
		}
	}
	return true
}

func newDirectSlotClient(timeout time.Duration) *http.Client {
	return &http.Client{
		Timeout: timeout,
		Transport: &http.Transport{
			Proxy: nil,
			DialContext: (&net.Dialer{
				Timeout:   2 * time.Second,
				KeepAlive: 30 * time.Second,
			}).DialContext,
		},
	}
}

func (g *Guard) slotHost() string {
	if g != nil && g.UpstreamURL != nil {
		if h := g.UpstreamURL.Hostname(); h != "" {
			return h
		}
	}
	return "127.0.0.1"
}

func (g *Guard) resolveChildPort(ctx context.Context) int {
	if g == nil {
		return 0
	}
	if g.Stats != nil {
		if p := g.Stats.GetChildPort(); p > 0 {
			return p
		}
	}
	_, childPort := g.queryRouterModels(ctx)
	if childPort > 0 && g.Stats != nil {
		g.Stats.SetChildPort(childPort)
	}
	return childPort
}

func (g *Guard) slotBaseCtx() context.Context {
	g.slotMu.Lock()
	ctx := g.slotCtx
	g.slotMu.Unlock()
	if ctx != nil {
		return ctx
	}
	return context.Background()
}

func (g *Guard) stopSlotTimers() {
	if g == nil {
		return
	}
	g.slotMu.Lock()
	if g.slotCancel != nil {
		g.slotCancel()
	}
	for k, t := range g.slotIdleTimers {
		if t != nil {
			t.Stop()
		}
		delete(g.slotIdleTimers, k)
	}
	g.slotMu.Unlock()
}

// BeginSlotSession marks sessionID as having an active in-flight request on slot 0
// and returns a release function to be deferred when the request completes.
func (g *Guard) BeginSlotSession(sessionID string) func() {
	if g == nil || strings.TrimSpace(sessionID) == "" {
		return func() {}
	}
	g.slotMu.Lock()
	if g.slotActive == nil {
		g.slotActive = make(map[string]int)
	}
	g.slotActive[sessionID]++
	g.slotMu.Unlock()
	return func() {
		g.slotMu.Lock()
		if g.slotActive[sessionID] <= 1 {
			delete(g.slotActive, sessionID)
		} else {
			g.slotActive[sessionID]--
		}
		g.slotMu.Unlock()
	}
}

// ScheduleSlotSave resets a 60s idle timer that saves the active KV slot once the session pauses.
func (g *Guard) ScheduleSlotSave(sessionID string) {
	if g == nil || strings.TrimSpace(g.SlotSaveDir) == "" || strings.TrimSpace(sessionID) == "" {
		return
	}
	delay := g.slotIdleDelay
	if delay <= 0 {
		delay = defaultSlotIdleDelay
	}
	g.slotMu.Lock()
	if g.slotClosed {
		g.slotMu.Unlock()
		return
	}
	if g.slotIdleTimers == nil {
		g.slotIdleTimers = make(map[string]*time.Timer)
	}
	if prev, ok := g.slotIdleTimers[sessionID]; ok && prev != nil {
		prev.Stop()
	}
	var timer *time.Timer
	timer = time.AfterFunc(delay, func() {
		g.slotMu.Lock()
		if cur, ok := g.slotIdleTimers[sessionID]; ok && cur == timer {
			delete(g.slotIdleTimers, sessionID)
		}
		g.slotMu.Unlock()
		g.SaveSlotAsync(sessionID)
	})
	g.slotIdleTimers[sessionID] = timer
	g.slotMu.Unlock()
}

// SaveSlotAsync fires a rate-limited background POST to /slots/0?action=save on the active child llama-server.
func (g *Guard) SaveSlotAsync(sessionID string) {
	if g == nil || strings.TrimSpace(g.SlotSaveDir) == "" || strings.TrimSpace(sessionID) == "" {
		return
	}
	filename := SlotFilename(sessionID)
	if !ValidateSlotFilename(filename) {
		return
	}

	cooldown := g.slotSaveCooldown
	if cooldown <= 0 {
		cooldown = defaultSlotSaveCooldown
	}

	g.slotMu.Lock()
	if g.slotClosed {
		g.slotMu.Unlock()
		return
	}
	if g.slotLastSave == nil {
		g.slotLastSave = make(map[string]time.Time)
	}
	if last, ok := g.slotLastSave[sessionID]; ok && time.Since(last) < cooldown {
		g.slotMu.Unlock()
		return
	}
	g.slotMu.Unlock()

	go func() {
		ctx, cancel := context.WithTimeout(g.slotBaseCtx(), slotSaveTimeout)
		defer cancel()

		childPort := g.resolveChildPort(ctx)
		if childPort <= 0 {
			return
		}
		if err := os.MkdirAll(g.SlotSaveDir, 0o700); err != nil {
			return
		}
		_ = os.Chmod(g.SlotSaveDir, 0o700)

		if err := g.postSlotAction(ctx, childPort, "save", filename, slotSaveTimeout); err != nil {
			log.Printf("[guard] slot save warning (%s): %v", filename, err)
			return
		}
		g.slotMu.Lock()
		if g.slotLastSave == nil {
			g.slotLastSave = make(map[string]time.Time)
		}
		g.slotLastSave[sessionID] = time.Now()
		g.slotMu.Unlock()
		log.Printf("[guard] saved KV slot %s on child :%d (session=%s)", filename, childPort, sessionID)
		if g.Stats != nil {
			g.Stats.RecordEvent("slot_save", fmt.Sprintf("saved %s on child :%d (session=%s)", filename, childPort, sessionID))
		}
	}()
}

// MaybeRestoreSlot restores <SlotSaveDir>/<id>.slot on the first request for sessionID after a child port starts.
func (g *Guard) MaybeRestoreSlot(ctx context.Context, sessionID string) {
	if g == nil || strings.TrimSpace(g.SlotSaveDir) == "" || strings.TrimSpace(sessionID) == "" {
		return
	}
	filename := SlotFilename(sessionID)
	if !ValidateSlotFilename(filename) {
		return
	}

	slotPath := filepath.Join(g.SlotSaveDir, filename)
	info, err := os.Lstat(slotPath)
	if err != nil || info.IsDir() || info.Mode()&os.ModeSymlink != 0 || info.Size() == 0 {
		return
	}

	childPort := g.resolveChildPort(ctx)
	if childPort <= 0 {
		return
	}

	g.slotMu.Lock()
	if g.slotClosed {
		g.slotMu.Unlock()
		return
	}
	for activeSess, count := range g.slotActive {
		if count > 0 && activeSess != sessionID {
			g.slotMu.Unlock()
			return
		}
	}
	if g.slotRestoredPort == nil {
		g.slotRestoredPort = make(map[string]int)
	}
	if g.slotRestoredPort[sessionID] == childPort {
		g.slotMu.Unlock()
		return
	}
	g.slotMu.Unlock()

	rctx, cancel := context.WithTimeout(ctx, slotRestoreTimeout)
	defer cancel()

	if err := g.postSlotAction(rctx, childPort, "restore", filename, slotRestoreTimeout); err != nil {
		log.Printf("[guard] slot restore warning (%s on :%d): %v", filename, childPort, err)
		return
	}
	g.slotMu.Lock()
	if g.slotRestoredPort == nil {
		g.slotRestoredPort = make(map[string]int)
	}
	g.slotRestoredPort[sessionID] = childPort
	g.slotMu.Unlock()
	log.Printf("[guard] restored KV slot %s on child :%d (session=%s)", filename, childPort, sessionID)
	if g.Stats != nil {
		g.Stats.RecordEvent("slot_restore", fmt.Sprintf("restored %s on child :%d (session=%s)", filename, childPort, sessionID))
	}
}

func (g *Guard) postSlotAction(ctx context.Context, childPort int, action, filename string, timeout time.Duration) error {
	if !ValidateSlotFilename(filename) {
		return fmt.Errorf("invalid slot filename %q", filename)
	}
	payload, err := json.Marshal(map[string]string{"filename": filename})
	if err != nil {
		return err
	}
	target := fmt.Sprintf("http://%s:%d/slots/0?action=%s", g.slotHost(), childPort, action)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, target, bytes.NewReader(payload))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")

	client := g.slotClient
	if client == nil {
		client = newDirectSlotClient(timeout)
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		return fmt.Errorf("HTTP %d from %s", resp.StatusCode, target)
	}
	return nil
}
