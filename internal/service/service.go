package service

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

const ServiceName = "qwen4ctl.service"

// UnitPath returns ~/.config/systemd/user/qwen4ctl.service.
func UnitPath() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		home = os.Getenv("HOME")
	}
	if home == "" {
		return "", fmt.Errorf("cannot determine home directory")
	}
	return filepath.Join(home, ".config", "systemd", "user", ServiceName), nil
}

// RenderUnit renders the systemd --user unit file content for qwen4ctl.
func RenderUnit(execPath, workDir string) string {
	var b strings.Builder
	b.WriteString("[Unit]\n")
	b.WriteString("Description=qwen4ctl — Local Qwen4 Router & Guard Proxy\n")
	b.WriteString("After=network-online.target\n")
	b.WriteString("Wants=network-online.target\n")
	b.WriteString("StartLimitIntervalSec=120\n")
	b.WriteString("StartLimitBurst=5\n\n")
	b.WriteString("[Service]\n")
	b.WriteString("Type=simple\n")
	fmt.Fprintf(&b, "ExecStart=%s run\n", execPath)
	if workDir != "" {
		fmt.Fprintf(&b, "WorkingDirectory=%s\n", workDir)
	}
	b.WriteString("Environment=NO_PROXY=127.0.0.1,localhost,::1\n")
	b.WriteString("Environment=no_proxy=127.0.0.1,localhost,::1\n")
	b.WriteString("Environment=LLAMA_MOE_CACHE_DIRECT_IO=1\n")
	b.WriteString("Restart=always\n")
	b.WriteString("RestartSec=3\n")
	b.WriteString("NoNewPrivileges=true\n")
	b.WriteString("PrivateTmp=true\n\n")
	b.WriteString("[Install]\n")
	b.WriteString("WantedBy=default.target\n")
	return b.String()
}

// Install writes the systemd --user unit file, reloads systemd, and enables the service.
func Install() error {
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	if resolved, err := filepath.EvalSymlinks(exe); err == nil {
		exe = resolved
	}
	workDir := filepath.Dir(exe)
	unitPath, err := UnitPath()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(unitPath), 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(unitPath, []byte(RenderUnit(exe, workDir)), 0o644); err != nil {
		return err
	}
	if err := runCmd("systemctl", "--user", "daemon-reload"); err != nil {
		return err
	}
	if err := runCmd("systemctl", "--user", "enable", ServiceName); err != nil {
		return err
	}
	fmt.Printf("[service] installed and enabled %s\n", unitPath)
	fmt.Printf("[service] start with:  qwen4ctl service start\n")
	fmt.Printf("[service] check with:  qwen4ctl service status\n")
	return nil
}

// Start starts qwen4ctl.service via systemctl --user.
func Start() error { return runCmd("systemctl", "--user", "start", ServiceName) }

// Stop stops qwen4ctl.service via systemctl --user.
func Stop() error { return runCmd("systemctl", "--user", "stop", ServiceName) }

// Restart restarts qwen4ctl.service via systemctl --user and prints status.
func Restart() error {
	if err := runCmd("systemctl", "--user", "restart", ServiceName); err != nil {
		return err
	}
	return Status()
}

// IsActive returns the systemctl --user is-active state for qwen4ctl.service.
func IsActive() string {
	out, err := exec.Command("systemctl", "--user", "is-active", ServiceName).CombinedOutput()
	s := strings.TrimSpace(string(out))
	if s != "" {
		return s
	}
	if err != nil {
		return "unknown"
	}
	return "inactive"
}

// Status prints systemctl --user status for qwen4ctl.service.
func Status() error { return runCmd("systemctl", "--user", "status", "--no-pager", ServiceName) }

// Logs tails journalctl --user logs for qwen4ctl.service.
func Logs() error { return runCmd("journalctl", "--user", "-u", ServiceName, "-n", "100", "-f") }

func runCmd(name string, args ...string) error {
	cmd := exec.Command(name, args...)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}
