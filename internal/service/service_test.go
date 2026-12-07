package service

import (
	"strings"
	"testing"
)

func TestRenderUnit(t *testing.T) {
	unit := RenderUnit("/usr/local/bin/qwen4ctl", "/opt/qwen4")
	for _, want := range []string{
		"[Unit]",
		"StartLimitIntervalSec=120",
		"StartLimitBurst=5",
		"ExecStart=/usr/local/bin/qwen4ctl run",
		"WorkingDirectory=/opt/qwen4",
		"Environment=NO_PROXY=127.0.0.1,localhost,::1",
		"Environment=LLAMA_MOE_CACHE_DIRECT_IO=1",
		"Restart=always",
		"RestartSec=3",
		"WantedBy=default.target",
		// Ordering must pull the network target in, not just wait for it when present.
		"Wants=network-online.target",
		// Baseline process hardening for the proxy and its llama-server child.
		"NoNewPrivileges=true",
		"PrivateTmp=true",
	} {
		if !strings.Contains(unit, want) {
			t.Errorf("unit missing %q:\n%s", want, unit)
		}
	}
}
