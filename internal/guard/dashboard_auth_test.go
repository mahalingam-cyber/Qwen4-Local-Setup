package guard

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

func newAuthTestGuard(t *testing.T, apiKey string) *httptest.Server {
	t.Helper()
	_, up := newMockUpstream()
	t.Cleanup(up.Close)
	g, err := New(up.URL, 70000, 30000)
	if err != nil {
		t.Fatal(err)
	}
	g.APIKey = apiKey
	t.Cleanup(g.Close)
	gs := httptest.NewServer(g)
	t.Cleanup(gs.Close)
	return gs
}

func TestDashboardAuth_DashboardRequiresKey(t *testing.T) {
	gs := newAuthTestGuard(t, "secret-test-key")

	// The dashboard bundle must not be served to an unauthenticated client: the UI
	// cannot read /api/guard/* without credentials, so serving it just yields a broken page.
	for _, path := range []string{"/dashboard", "/dashboard/", "/dashboard/assets/index.js"} {
		resp, err := http.Get(gs.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusUnauthorized {
			t.Fatalf("expected 401 for unauthenticated %s, got %d", path, resp.StatusCode)
		}
	}
}

func TestDashboardAuth_KeyQueryBootstrapsSessionCookie(t *testing.T) {
	gs := newAuthTestGuard(t, "secret-test-key")

	noRedirect := &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}}
	resp, err := noRedirect.Get(gs.URL + "/dashboard?key=secret-test-key")
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusSeeOther {
		t.Fatalf("expected 303 redirect for valid key bootstrap, got %d", resp.StatusCode)
	}
	if loc := resp.Header.Get("Location"); loc != "/dashboard" {
		t.Fatalf("expected redirect to /dashboard (key stripped from URL), got %q", loc)
	}
	cookies := resp.Cookies()
	if len(cookies) == 0 {
		t.Fatal("expected a dashboard session cookie, got none")
	}

	// The session cookie must unlock the dashboard and its API routes (EventSource cannot send headers).
	for _, path := range []string{"/dashboard", "/api/guard/status", "/api/guard/traces?limit=1"} {
		req, _ := http.NewRequest(http.MethodGet, gs.URL+path, nil)
		for _, c := range cookies {
			req.AddCookie(c)
		}
		r, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		_ = r.Body.Close()
		if r.StatusCode != http.StatusOK {
			t.Fatalf("expected 200 for %s with dashboard cookie, got %d", path, r.StatusCode)
		}
	}

	// A stale/forged cookie value must not authenticate.
	req, _ := http.NewRequest(http.MethodGet, gs.URL+"/api/guard/status", nil)
	req.AddCookie(&http.Cookie{Name: cookies[0].Name, Value: "forged"})
	r, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_ = r.Body.Close()
	if r.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 for forged dashboard cookie, got %d", r.StatusCode)
	}
}

func TestDashboardAuth_WrongKeyRejected(t *testing.T) {
	gs := newAuthTestGuard(t, "secret-test-key")

	noRedirect := &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}}
	resp, err := noRedirect.Get(gs.URL + "/dashboard?key=wrong-key")
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 for wrong dashboard key, got %d", resp.StatusCode)
	}
	if len(resp.Cookies()) != 0 {
		t.Fatalf("expected no session cookie for wrong key, got %v", resp.Cookies())
	}
}

func TestDashboardAuth_NoKeyConfiguredStaysOpen(t *testing.T) {
	gs := newAuthTestGuard(t, "")

	resp, err := http.Get(gs.URL + "/dashboard")
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on /dashboard without API key, got %d", resp.StatusCode)
	}
}
