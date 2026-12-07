package config

import (
	"os"
	"path/filepath"
	"testing"
)

func TestDefaultConfig_PolyStrataDefaults(t *testing.T) {
	t.Setenv("QWEN4_BACKEND", "")
	t.Setenv("QWEN4_STRATA_DIR", "")
	t.Setenv("QWEN4_STRATA_MODEL", "")
	t.Setenv("CTX", "")
	t.Setenv("GUARD_CTX", "")
	t.Setenv("COMPACT_AT", "")
	t.Setenv("GUARD_COMPACT_AT", "")

	cfg := DefaultConfig()
	if cfg.Backend != "strata" {
		t.Fatalf("expected default Backend=strata, got %q", cfg.Backend)
	}
	if cfg.StrataModel != "UD-Q3_K_XL" {
		t.Fatalf("expected default StrataModel=UD-Q3_K_XL, got %q", cfg.StrataModel)
	}
	if cfg.Ctx != 80000 || cfg.GuardCtx != 80000 {
		t.Fatalf("expected default Ctx=80000 and GuardCtx=80000, got Ctx=%d GuardCtx=%d", cfg.Ctx, cfg.GuardCtx)
	}
	if cfg.GuardCompactAt != 40000 {
		t.Fatalf("expected default GuardCompactAt=40000, got %d", cfg.GuardCompactAt)
	}
	if cfg.ModelName != "Qwen 4 - 35B" {
		t.Fatalf("expected ModelName='Qwen 4 - 35B', got %q", cfg.ModelName)
	}
}

func TestDefaultConfig_LlamaCppFallbackAndStrataDir(t *testing.T) {
	tmp := t.TempDir()
	termDir := filepath.Join(tmp, "terminal")
	if err := os.MkdirAll(filepath.Join(termDir, "serve"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(termDir, "serve", "server.py"), []byte("# stub\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	t.Setenv("QWEN4_BACKEND", "llamacpp")
	t.Setenv("QWEN4_STRATA_DIR", tmp)
	cfg := DefaultConfig()
	if cfg.Backend != "llamacpp" {
		t.Fatalf("expected Backend=llamacpp, got %q", cfg.Backend)
	}
	if cfg.StrataDir != termDir {
		t.Fatalf("expected StrataDir to resolve %q, got %q", termDir, cfg.StrataDir)
	}
	if cfg.StrataPython != filepath.Join(termDir, ".venv", "bin", "python") {
		t.Fatalf("unexpected StrataPython %q", cfg.StrataPython)
	}
}
