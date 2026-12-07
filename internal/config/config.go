package config

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// Config holds all runtime paths, server ports, and Qwen4 tuning knobs.
type Config struct {
	HomeDir       string
	Backend       string
	StrataDir     string
	StrataPython  string
	StrataModel   string
	LlamaRoot     string
	LlamaBuild    string
	Bin           string
	BenchBin      string
	ModelDir      string
	ModelsGuffDir string
	Model         string
	ModelName     string
	BenchLogDir    string
	RouterDir      string
	PresetFile     string
	SlotSaveDir    string
	RouterAutoload bool

	Host           string
	Port            int
	Guard           bool
	UpstreamPort    int
	GuardCtx        int
	GuardCompactAt  int
	CodeIndexMCPURL string
	APIKey          string
	Parallel       int
	Timeout        int
	LogFile        string
	Metrics        bool

	Ctx              int
	Threads          int
	ThreadsBatch     int
	Batch            int
	Ubatch           int
	KVTypeK          string
	KVTypeV          string
	KVUnified        bool
	CtxCheckpoints   int
	NGL              int
	CPUMoE           bool
	NCpuMoE          string
	MoECacheMiB      int
	MoECacheCPUShare string
	LazyEngram       bool
	EngramCPU        bool
	OverrideTensor   string

	CachePrompt  bool
	CacheRAMMiB  int
	ContBatching bool
	OpOffload    bool
	Poll         int
	CPUMask      string
	CPUMaskBatch string
	CPUStrict    int

	Vision        bool
	MMProj        string
	MMProjOffload bool
	IncludeVision bool

	Temp            string
	MinP            string
	TopP            string
	TopK            string
	RepeatPenalty   string
	PresencePenalty string
	DryMultiplier   string
	ReasoningFormat   string
	ReasoningBudget   int
	ReasoningPreserve bool
	NPredict          int
	SmallSpecType   string

	CUDAArch         string
	CUDAFAAllQuants  string
	BuildJobs        int
	ConfirmKill      bool

	CloudAPIURL string
	CloudAPIKey string
	CloudModel  string
	CloudOnLoop bool
}

// DefaultConfig loads configuration from environment variables with portable $HOME defaults.
func DefaultConfig() Config {
	home, _ := os.UserHomeDir()
	if home == "" {
		home = os.Getenv("HOME")
	}

	llamaRoot := envStr("QWEN4_LLAMA_ROOT", filepath.Join(home, "llama.cpp-qwen4"))
	llamaBuild := envStr("QWEN4_LLAMA_BUILD", filepath.Join(llamaRoot, "build"))
	bin := envStr("QWEN4_BIN", filepath.Join(llamaBuild, "bin", "llama-server"))
	benchBin := envStr("QWEN4_BENCH", filepath.Join(filepath.Dir(bin), "llama-bench"))
	routerDir := envStr("ROUTER_DIR", filepath.Join(home, ".cache", "qwen4-router"))

	strataDir := strings.TrimSpace(os.Getenv("QWEN4_STRATA_DIR"))
	if strataDir == "" {
		cand := filepath.Join(home, "PolyStrata", "terminal")
		if _, err := os.Stat(filepath.Join(cand, "serve", "server.py")); err == nil {
			strataDir = cand
		} else {
			strataDir = filepath.Join(home, "PolyStrata")
		}
	} else if _, err := os.Stat(filepath.Join(strataDir, "terminal", "serve", "server.py")); err == nil {
		strataDir = filepath.Join(strataDir, "terminal")
	}
	strataPython := envStr("QWEN4_STRATA_PYTHON", filepath.Join(strataDir, ".venv", "bin", "python"))
	strataModel := envStr("QWEN4_STRATA_MODEL", "UD-Q3_K_XL")
	backend := strings.ToLower(envStr("QWEN4_BACKEND", "strata"))

	temp := envStr("TEMP", "0.6")
	if _, err := strconv.ParseFloat(temp, 64); err != nil {
		temp = envStr("QWEN4_TEMP", "0.6")
	}

	compactAt := envInt("COMPACT_AT", 40000)
	ctx := envInt("CTX", 80000)
	guardCtx := envInt("GUARD_CTX", ctx)

	return Config{
		HomeDir:        home,
		Backend:        backend,
		StrataDir:      strataDir,
		StrataPython:   strataPython,
		StrataModel:    strataModel,
		LlamaRoot:      llamaRoot,
		LlamaBuild:     llamaBuild,
		Bin:            bin,
		BenchBin:       benchBin,
		ModelDir:       envStr("MODEL_DIR", filepath.Join(home, "models", "Qwen4-35B-A3B-UD-IQ3_XXS")),
		ModelsGuffDir:  envStr("MODELS_GUFF_DIR", filepath.Join(home, "models", "models-guff")),
		Model:          os.Getenv("MODEL"),
		ModelName:      envStr("MODEL_NAME", "Qwen 4 - 35B"),
		BenchLogDir:    envStr("BENCH_LOG_DIR", filepath.Join(home, ".cache", "qwen4-bench")),
		RouterDir:      routerDir,
		PresetFile:     envStr("PRESET_FILE", filepath.Join(routerDir, "models.ini")),
		SlotSaveDir:    envStr("QWEN4_SLOT_DIR", filepath.Join(home, ".cache", "qwen4-slots")),
		RouterAutoload: envBool("ROUTER_AUTOLOAD", true),

		Host:           envStr("HOST", "127.0.0.1"),
		Port:           envInt("PORT", 4026),
		Guard:          envBool("GUARD", true),
		UpstreamPort:    envInt("UPSTREAM_PORT", 4027),
		GuardCtx:        guardCtx,
		GuardCompactAt:  envInt("GUARD_COMPACT_AT", compactAt),
		CodeIndexMCPURL: envStr("QWEN4_CODE_INDEX_MCP", "http://127.0.0.1:4028/mcp"),
		APIKey:         os.Getenv("QWEN4_API_KEY"),
		Parallel:       envInt("PARALLEL", 1),
		Timeout:        envInt("TIMEOUT", 600),
		LogFile:        os.Getenv("LOG_FILE"),
		Metrics:        envBool("METRICS", true),

		Ctx:              ctx,
		Threads:          envInt("THREADS", 6),
		ThreadsBatch:     envInt("THREADS_BATCH", 12),
		Batch:            envInt("BATCH", 2048),
		Ubatch:           envInt("UBATCH", 512),
		KVTypeK:          envStr("KV_TYPE_K", "q8_0"),
		KVTypeV:          envStr("KV_TYPE_V", "q4_0"),
		KVUnified:        envBool("KV_UNIFIED", true),
		CtxCheckpoints:   envInt("CTX_CHECKPOINTS", 2),
		NGL:              envInt("NGL", 99),
		CPUMoE:           envBool("CPU_MOE", true),
		NCpuMoE:          os.Getenv("N_CPU_MOE"),
		MoECacheMiB:      envInt("MOE_CACHE_MIB", 3600),
		MoECacheCPUShare: envStr("MOE_CACHE_CPU_SHARE", "0.98"),
		LazyEngram:       envBool("LAZY_ENGRAM", true),
		EngramCPU:        envBool("ENGRAM_CPU", true),
		OverrideTensor:   os.Getenv("OVERRIDE_TENSOR"),

		CachePrompt:  envBool("CACHE_PROMPT", true),
		CacheRAMMiB:  envInt("CACHE_RAM_MIB", 512),
		ContBatching: envBool("CONT_BATCHING", true),
		OpOffload:    envBool("OP_OFFLOAD", true),
		Poll:         envInt("POLL", 100),
		CPUMask:      envStr("CPU_MASK", "auto"),
		CPUMaskBatch: envStr("CPU_MASK_BATCH", "0xFFFF"),
		CPUStrict:    envInt("CPU_STRICT", 1),

		Vision:        envBool("VISION", true),
		MMProj:        os.Getenv("MMPROJ"),
		MMProjOffload: envBool("MMPROJ_OFFLOAD", false),
		IncludeVision: envBool("INCLUDE_VISION", false),

		Temp:            temp,
		MinP:            envStr("MIN_P", "0.05"),
		TopP:            envStr("TOP_P", "0.95"),
		TopK:            envStr("TOP_K", "20"),
		RepeatPenalty:   envStr("REPEAT_PENALTY", "1.0"),
		PresencePenalty: envStr("PRESENCE_PENALTY", "0.0"),
		DryMultiplier:   envStr("DRY_MULTIPLIER", "0.0"),
		ReasoningFormat:   envStr("REASONING_FORMAT", "auto"),
		ReasoningBudget:   envInt("REASONING_BUDGET", 8196),
		ReasoningPreserve: envBool("REASONING_PRESERVE", false),
		NPredict:        envInt("N_PREDICT", 24576),
		SmallSpecType:   envStr("SMALL_SPEC_TYPE", "ngram-mod"),

		CUDAArch:        envStr("CUDA_ARCH", "native"),
		CUDAFAAllQuants: envStr("CUDA_FA_ALL_QUANTS", "ON"),
		BuildJobs:       envInt("BUILD_JOBS", 16),
		ConfirmKill:     envBool("CONFIRM_KILL", false),

		CloudAPIURL: os.Getenv("CLOUD_API_URL"),
		CloudAPIKey: os.Getenv("CLOUD_API_KEY"),
		CloudModel:  os.Getenv("CLOUD_MODEL"),
		CloudOnLoop: envBool("CLOUD_ON_LOOP", os.Getenv("CLOUD_API_URL") != "" && os.Getenv("CLOUD_API_KEY") != ""),
	}
}

func envStr(k, def string) string {
	if v := strings.TrimSpace(os.Getenv(k)); v != "" {
		return v
	}
	return def
}

func envInt(k string, def int) int {
	if v := strings.TrimSpace(os.Getenv(k)); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return def
}

func envBool(k string, def bool) bool {
	v := strings.TrimSpace(os.Getenv(k))
	if v == "" {
		return def
	}
	return v == "1" || strings.EqualFold(v, "true") || strings.EqualFold(v, "yes")
}
