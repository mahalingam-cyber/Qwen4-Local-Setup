package preset

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/qwen4-local/qwen4ctl/internal/config"
)

func TestBuildModelsINI_OnlyQwen4(t *testing.T) {
	tmp := t.TempDir()
	t.Setenv("CTX", "")
	t.Setenv("GUARD_CTX", "")
	t.Setenv("MOE_CACHE_MIB", "")
	cfg := config.DefaultConfig()
	cfg.Model = filepath.Join(tmp, "Qwen4.gguf")
	cfg.ModelsGuffDir = filepath.Join(tmp, "empty-guff")
	cfg.CPUMask = "0x555"

	ini, extras := BuildModelsINI(cfg, "")
	if len(extras) != 0 {
		t.Fatalf("expected 0 optional models, got %v", extras)
	}
	for _, want := range []string{
		"[Qwen 4 - 35B]",
		"load-on-startup = true",
		"ctx-size = 70000",
		"ctx-checkpoints = 2",
		"moe-cache-mib = 3600",
		"moe-cache-cpu-share = 0.98",
		"cache-ram = 512",
		"slot-save-path =",
		"load-mode = mmap",
		"lazy-mode = on",
		"override-tensor = per_layer_token_embd=CPU",
		"cpu-mask = 0x555",
		"reasoning-budget = 8196",
		"no-reasoning-preserve = true",
	} {
		if !strings.Contains(ini, want) {
			t.Errorf("missing %q in generated models.ini:\n%s", want, ini)
		}
	}
	if strings.Contains(ini, "mmproj =") {
		t.Errorf("did not expect mmproj line when mmproj is empty")
	}
	if strings.Contains(ini, "cache-reuse") {
		t.Errorf("did not expect inert cache-reuse line in generated models.ini:\n%s", ini)
	}
	if strings.Contains(ini, "[Spark X - 4B]") {
		t.Errorf("did not expect Spark X - 4B when file does not exist")
	}
}

func TestBuildModelsINI_WithMMProjAndSmallModels(t *testing.T) {
	tmp := t.TempDir()
	mm := filepath.Join(tmp, "mmproj-BF16.gguf")
	if err := os.WriteFile(mm, []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}
	guffDir := filepath.Join(tmp, "models-guff")
	if err := os.MkdirAll(guffDir, 0o755); err != nil {
		t.Fatal(err)
	}
	spark := filepath.Join(guffDir, "Spark-X2.6-4B-Q8_0.gguf")
	if err := os.WriteFile(spark, []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}

	cfg := config.DefaultConfig()
	cfg.Model = filepath.Join(tmp, "Qwen4.gguf")
	cfg.ModelsGuffDir = guffDir
	cfg.CPUMask = "0x555"

	ini, extras := BuildModelsINI(cfg, mm)
	if len(extras) != 1 || extras[0] != "Spark X - 4B" {
		t.Fatalf("expected [Spark X - 4B], got %v", extras)
	}
	if !strings.Contains(ini, "mmproj = "+mm) || !strings.Contains(ini, "no-mmproj-offload = true") {
		t.Errorf("expected mmproj and no-mmproj-offload in ini:\n%s", ini)
	}
	if !strings.Contains(ini, "[Spark X - 4B]") || strings.Contains(ini, "[MiniCPM - 2B]") {
		t.Errorf("unexpected small model sections:\n%s", ini)
	}
}
