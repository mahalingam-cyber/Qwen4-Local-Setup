package guard

import (
	"crypto/hmac"
	"crypto/sha256"
	"crypto/subtle"
	"embed"
	"encoding/hex"
	"io/fs"
	"net/http"
	"strings"
)

//go:embed all:dist
var distFS embed.FS

const (
	dashboardCookieName   = "qwen4ctl_dash"
	dashboardCookieMaxAge = 12 * 60 * 60
)

// bearerValid reports whether the request carries the configured API key as a Bearer token.
func (g *Guard) bearerValid(r *http.Request) bool {
	auth := strings.TrimSpace(r.Header.Get("Authorization"))
	const prefix = "Bearer "
	if len(auth) <= len(prefix) || !strings.EqualFold(auth[:len(prefix)], prefix) {
		return false
	}
	return g.dashboardKeyValid(strings.TrimSpace(auth[len(prefix):]))
}

func (g *Guard) dashboardKeyValid(key string) bool {
	if g.APIKey == "" {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(key), []byte(g.APIKey)) == 1
}

// dashboardSessionToken derives the cookie value from the API key so no key material is stored client-side.
func (g *Guard) dashboardSessionToken() string {
	mac := hmac.New(sha256.New, []byte(g.APIKey))
	mac.Write([]byte("qwen4ctl-dashboard-session-v1"))
	return hex.EncodeToString(mac.Sum(nil))
}

func (g *Guard) dashboardCookieValid(r *http.Request) bool {
	if g.APIKey == "" {
		return false
	}
	c, err := r.Cookie(dashboardCookieName)
	if err != nil || c.Value == "" {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(c.Value), []byte(g.dashboardSessionToken())) == 1
}

func (g *Guard) handleDashboard(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("X-Frame-Options", "DENY")
	w.Header().Set("Cache-Control", "no-store")
	sub, err := fs.Sub(distFS, "dist")
	if err != nil {
		http.Error(w, "dashboard bundle missing", http.StatusInternalServerError)
		return
	}

	if r.URL.Path == "/dashboard" || r.URL.Path == "/dashboard/" {
		indexBytes, err := fs.ReadFile(sub, "index.html")
		if err != nil {
			http.Error(w, "dashboard index.html missing (run: make ui)", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		w.WriteHeader(http.StatusOK)
		if r.Method == http.MethodGet {
			_, _ = w.Write(indexBytes)
		}
		return
	}

	rel := strings.TrimPrefix(r.URL.Path, "/dashboard/")
	if _, err := fs.Stat(sub, rel); err == nil {
		http.StripPrefix("/dashboard/", http.FileServer(http.FS(sub))).ServeHTTP(w, r)
		return
	}

	// SPA fallback to index.html
	indexBytes, err := fs.ReadFile(sub, "index.html")
	if err != nil {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
	if r.Method == http.MethodGet {
		_, _ = w.Write(indexBytes)
	}
}
