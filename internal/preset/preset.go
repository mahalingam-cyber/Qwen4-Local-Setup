package preset

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/qwen4-local/qwen4ctl/internal/config"
	"github.com/qwen4-local/qwen4ctl/internal/hardware"
)

// BuildModelsINI renders the portable llama-server router models.ini content.
// Small models (Spark X - 4B, MiniCPM - 2B, LFM 2.5 - 1.7B) are included only if their GGUF files exist.
// mmproj is included only if present.
func BuildModelsINI(cfg config.Config, mmproj string) (string, []string) {
	var b strings.Builder
	var extras []string

	ot := cfg.OverrideTensor
	if cfg.EngramCPU {
		if ot == "" {
			ot = "per_layer_token_embd=CPU"
		} else if !strings.Contains(","+ot+",", ",per_layer_token_embd=") {
			ot = ot + ",per_layer_token_embd=CPU"
		}
	}

	b.WriteString("[Qwen 4 - 35B]\n")
	b.WriteString("load-on-startup = true\n")
	fmt.Fprintf(&b, "model = %s\n", cfg.Model)
	if mmproj != "" {
		if _, err := os.Stat(mmproj); err == nil {
			fmt.Fprintf(&b, "mmproj = %s\n", mmproj)
			if !cfg.MMProjOffload {
				b.WriteString("no-mmproj-offload = true\n")
			}
		}
	}
	fmt.Fprintf(&b, "n-gpu-layers = %d\n", cfg.NGL)
	fmt.Fprintf(&b, "ctx-size = %d\n", cfg.Ctx)
	fmt.Fprintf(&b, "parallel = %d\n", cfg.Parallel)
	b.WriteString("flash-attn = on\n")
	b.WriteString("jinja = true\n")
	fmt.Fprintf(&b, "cache-type-k = %s\n", cfg.KVTypeK)
	fmt.Fprintf(&b, "cache-type-v = %s\n", cfg.KVTypeV)
	if cfg.KVUnified {
		b.WriteString("kv-unified = true\n")
	}
	if cfg.CtxCheckpoints > 0 {
		fmt.Fprintf(&b, "ctx-checkpoints = %d\n", cfg.CtxCheckpoints)
	}
	if cfg.CPUMoE {
		b.WriteString("cpu-moe = true\n")
	}
	if cfg.NCpuMoE != "" {
		fmt.Fprintf(&b, "n-cpu-moe = %s\n", cfg.NCpuMoE)
	}
	if cfg.MoECacheMiB > 0 {
		fmt.Fprintf(&b, "moe-cache-mib = %d\n", cfg.MoECacheMiB)
		if cfg.MoECacheCPUShare != "" && cfg.MoECacheCPUShare != "0" && cfg.MoECacheCPUShare != "0.0" {
			fmt.Fprintf(&b, "moe-cache-cpu-share = %s\n", cfg.MoECacheCPUShare)
		}
	}
	if cfg.LazyEngram {
		b.WriteString("load-mode = mmap\n")
		b.WriteString("lazy-mode = on\n")
	}
	if ot != "" {
		fmt.Fprintf(&b, "override-tensor = %s\n", ot)
	}
	fmt.Fprintf(&b, "batch-size = %d\n", cfg.Batch)
	fmt.Fprintf(&b, "ubatch-size = %d\n", cfg.Ubatch)
	fmt.Fprintf(&b, "threads = %d\n", cfg.Threads)
	fmt.Fprintf(&b, "threads-batch = %d\n", cfg.ThreadsBatch)
	if cfg.CPUMask != "" && !strings.EqualFold(cfg.CPUMask, "auto") {
		fmt.Fprintf(&b, "cpu-mask = %s\n", cfg.CPUMask)
	}
	if cfg.CPUMaskBatch != "" {
		fmt.Fprintf(&b, "cpu-mask-batch = %s\n", cfg.CPUMaskBatch)
	}
	if cfg.CPUStrict > 0 {
		fmt.Fprintf(&b, "cpu-strict = %d\n", cfg.CPUStrict)
	}
	if cfg.Poll != 50 && cfg.Poll > 0 {
		fmt.Fprintf(&b, "poll = %d\n", cfg.Poll)
	}
	if !cfg.OpOffload {
		b.WriteString("no-op-offload = true\n")
	}
	if cfg.CachePrompt {
		b.WriteString("cache-prompt = true\n")
	} else {
		b.WriteString("cache-prompt = false\n")
	}
	fmt.Fprintf(&b, "cache-ram = %d\n", cfg.CacheRAMMiB)
	if cfg.SlotSaveDir != "" {
		fmt.Fprintf(&b, "slot-save-path = %s\n", cfg.SlotSaveDir)
	}
	if !cfg.ContBatching {
		b.WriteString("no-cont-batching = true\n")
	}
	fmt.Fprintf(&b, "temp = %s\n", cfg.Temp)
	fmt.Fprintf(&b, "min-p = %s\n", cfg.MinP)
	fmt.Fprintf(&b, "top-p = %s\n", cfg.TopP)
	fmt.Fprintf(&b, "top-k = %s\n", cfg.TopK)
	fmt.Fprintf(&b, "repeat-penalty = %s\n", cfg.RepeatPenalty)
	if cfg.PresencePenalty != "" && cfg.PresencePenalty != "0" && cfg.PresencePenalty != "0.0" {
		fmt.Fprintf(&b, "presence-penalty = %s\n", cfg.PresencePenalty)
	}
	if cfg.DryMultiplier != "" && cfg.DryMultiplier != "0" && cfg.DryMultiplier != "0.0" {
		fmt.Fprintf(&b, "dry-multiplier = %s\n", cfg.DryMultiplier)
	}
	fmt.Fprintf(&b, "reasoning-format = %s\n", cfg.ReasoningFormat)
	fmt.Fprintf(&b, "reasoning-budget = %d\n", cfg.ReasoningBudget)
	if !cfg.ReasoningPreserve {
		b.WriteString("no-reasoning-preserve = true\n")
	}
	fmt.Fprintf(&b, "n-predict = %d\n", cfg.NPredict)

	smallModels := []struct {
		Name string
		File string
	}{
		{"Spark X - 4B", "Spark-X2.6-4B-Q8_0.gguf"},
		{"MiniCPM - 2B", "MiniCPM5-2B-F16.gguf"},
		{"LFM 2.5 - 1.7B", "LFM3-1.7B-BF16.gguf"},
	}
	for _, sm := range smallModels {
		p := filepath.Join(cfg.ModelsGuffDir, sm.File)
		if _, err := os.Stat(p); err == nil {
			writeSmallSection(&b, sm.Name, p, cfg.CPUMask, cfg.SmallSpecType, cfg.ReasoningPreserve)
			extras = append(extras, sm.Name)
		}
	}

	return b.String(), extras
}

func writeSmallSection(b *strings.Builder, name, ggufPath, cpuMask, spec string, reasoningPreserve bool) {
	fmt.Fprintf(b, "\n[%s]\n", name)
	b.WriteString("load-on-startup = false\n")
	fmt.Fprintf(b, "model = %s\n", ggufPath)
	b.WriteString("n-gpu-layers = 99\n")
	b.WriteString("load-mode = mmap\n")
	b.WriteString("flash-attn = on\n")
	b.WriteString("jinja = true\n")
	b.WriteString("ctx-size = 102400\n")
	b.WriteString("parallel = 1\n")
	b.WriteString("cache-type-k = q4_0\n")
	b.WriteString("cache-type-v = q4_0\n")
	b.WriteString("kv-unified = true\n")
	b.WriteString("ctx-checkpoints = 16\n")
	b.WriteString("batch-size = 512\n")
	b.WriteString("ubatch-size = 128\n")
	b.WriteString("threads = 6\n")
	b.WriteString("threads-batch = 8\n")
	if cpuMask != "" && !strings.EqualFold(cpuMask, "auto") {
		fmt.Fprintf(b, "cpu-mask = %s\n", cpuMask)
	}
	b.WriteString("cpu-strict = 1\n")
	b.WriteString("poll = 100\n")
	b.WriteString("cache-prompt = true\n")
	b.WriteString("cache-ram = 1024\n")
	b.WriteString("reasoning-format = auto\n")
	if !reasoningPreserve {
		b.WriteString("no-reasoning-preserve = true\n")
	}
	b.WriteString("n-predict = -1\n")
	if spec != "" {
		fmt.Fprintf(b, "spec-type = %s\n", spec)
	}
}

// GeneratePreset resolves model/mmproj and writes cfg.PresetFile.
func GeneratePreset(cfg *config.Config) ([]string, error) {
	if err := hardware.ResolveModel(cfg); err != nil {
		return nil, err
	}
	mmproj := hardware.ResolveMMProj(cfg)
	content, extras := BuildModelsINI(*cfg, mmproj)
	if cfg.SlotSaveDir != "" {
		if err := os.MkdirAll(cfg.SlotSaveDir, 0o700); err != nil {
			return nil, err
		}
		_ = os.Chmod(cfg.SlotSaveDir, 0o700)
	}
	if err := os.MkdirAll(filepath.Dir(cfg.PresetFile), 0o755); err != nil {
		return nil, err
	}
	if err := os.WriteFile(cfg.PresetFile, []byte(content), 0o644); err != nil {
		return nil, err
	}
	return extras, nil
}
