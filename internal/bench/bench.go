package bench

import (
	"bufio"
	"bytes"
	"context"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/qwen4-local/qwen4ctl/internal/config"
	"github.com/qwen4-local/qwen4ctl/internal/hardware"
)

// DirectClient returns an http.Client that bypasses all HTTP_PROXY settings.
func DirectClient(timeout time.Duration) *http.Client {
	return &http.Client{
		Timeout: timeout,
		Transport: &http.Transport{
			Proxy: nil,
		},
	}
}

func doGet(cfg config.Config, path string) ([]byte, int, error) {
	c := DirectClient(10 * time.Second)
	u := fmt.Sprintf("http://%s:%d%s", cfg.Host, cfg.Port, path)
	req, err := http.NewRequest(http.MethodGet, u, nil)
	if err != nil {
		return nil, 0, err
	}
	if cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+cfg.APIKey)
	}
	resp, err := c.Do(req)
	if err != nil {
		return nil, 0, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	return body, resp.StatusCode, err
}

// Health queries /health on the live server.
func Health(cfg config.Config) error {
	body, code, err := doGet(cfg, "/health")
	if err != nil {
		return err
	}
	if code != http.StatusOK {
		return fmt.Errorf("/health returned %d: %s", code, strings.TrimSpace(string(body)))
	}
	fmt.Println(strings.TrimSpace(string(body)))
	return nil
}

// Metrics queries /metrics on the live server.
func Metrics(cfg config.Config) error {
	body, code, err := doGet(cfg, "/metrics")
	if err != nil {
		return err
	}
	if code != http.StatusOK {
		return fmt.Errorf("/metrics returned %d", code)
	}
	fmt.Print(string(body))
	return nil
}

// Telemetry prints a one-shot snapshot of /metrics + GPU + memory.
func Telemetry(cfg config.Config) error {
	if gpu, err := hardware.QueryGPU(); err == nil {
		fmt.Printf("GPU: %s | VRAM %d/%d MiB (free %d MiB) | %d MHz | %.1fC | %.1fW\n",
			gpu.Name, gpu.UsedVRAMMiB, gpu.TotalVRAMMiB, gpu.FreeVRAMMiB, gpu.SMClockMHz, gpu.TempC, gpu.PowerW)
	}
	memAvail, swapUsed := readMemInfo()
	fmt.Printf("RAM: MemAvailable=%d MiB | SwapUsed=%d MiB\n", memAvail, swapUsed)
	if body, code, err := doGet(cfg, "/metrics"); err == nil && code == http.StatusOK {
		for _, line := range strings.Split(string(body), "\n") {
			if strings.HasPrefix(line, "llamacpp:") && !strings.HasPrefix(line, "#") {
				fmt.Println(line)
			}
		}
	}
	return nil
}

func readMemInfo() (availMiB int, swapUsedMiB int) {
	data, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0, 0
	}
	var swapTotal, swapFree int
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		val, _ := strconv.Atoi(fields[1])
		switch fields[0] {
		case "MemAvailable:":
			availMiB = val / 1024
		case "SwapTotal:":
			swapTotal = val / 1024
		case "SwapFree:":
			swapFree = val / 1024
		}
	}
	swapUsedMiB = swapTotal - swapFree
	return availMiB, swapUsedMiB
}

func parsePromMetric(metricsText, prefix string) float64 {
	for _, line := range strings.Split(metricsText, "\n") {
		if strings.HasPrefix(line, "#") {
			continue
		}
		if strings.HasPrefix(line, prefix) {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				v, err := strconv.ParseFloat(fields[len(fields)-1], 64)
				if err == nil {
					return v
				}
			}
		}
	}
	return 0
}

// Watch runs a 2s live terminal + CSV telemetry monitor until ctx is cancelled.
func Watch(ctx context.Context, cfg config.Config) error {
	if err := os.MkdirAll(cfg.BenchLogDir, 0o755); err != nil {
		return err
	}
	csvPath := filepath.Join(cfg.BenchLogDir, fmt.Sprintf("watch_%s.csv", time.Now().Format("20060102_150405")))
	f, err := os.Create(csvPath)
	if err != nil {
		return err
	}
	defer f.Close()
	w := csv.NewWriter(f)
	_ = w.Write([]string{"ts", "pred_tps", "mem_avail_mib", "swap_used_mib", "vram_used_mib", "sm_clock_mhz", "gpu_temp_c", "power_w"})
	w.Flush()

	fmt.Printf("[watch] logging to %s (Ctrl-C to stop)\n", csvPath)
	fmt.Printf("%-19s | %9s | %10s | %9s | %10s | %8s | %6s\n", "TIMESTAMP", "TG_TOK/S", "AVAIL_MIB", "SWAP_MIB", "VRAM_MIB", "SM_MHZ", "TEMP_C")

	ticker := time.NewTicker(2 * time.Second)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			fmt.Printf("\n[watch] saved %s\n", csvPath)
			return nil
		case <-ticker.C:
			ts := time.Now().Format("2006-01-02 15:04:05")
			var predTPS float64
			if body, code, err := doGet(cfg, "/metrics"); err == nil && code == http.StatusOK {
				predTPS = parsePromMetric(string(body), "llamacpp:predicted_tokens_seconds")
			}
			avail, swap := readMemInfo()
			gpu, _ := hardware.QueryGPU()
			fmt.Printf("%-19s | %9.2f | %10d | %9d | %10d | %8d | %6.1f\n",
				ts, predTPS, avail, swap, gpu.UsedVRAMMiB, gpu.SMClockMHz, gpu.TempC)
			_ = w.Write([]string{
				ts,
				fmt.Sprintf("%.2f", predTPS),
				strconv.Itoa(avail),
				strconv.Itoa(swap),
				strconv.Itoa(gpu.UsedVRAMMiB),
				strconv.Itoa(gpu.SMClockMHz),
				fmt.Sprintf("%.1f", gpu.TempC),
				fmt.Sprintf("%.2f", gpu.PowerW),
			})
			w.Flush()
		}
	}
}

// RunSingleStreamingChat executes one streaming /v1/chat/completions request and returns TTFT, PP TPS, TG TPS, total seconds, and chunk count.
func RunSingleStreamingChat(baseURL, apiKey, model string, prompt string, maxTokens int) (ttft, ppTPS, tgTPS, totalS float64, chunks int, err error) {
	payload := map[string]any{
		"model":       model,
		"messages":    []map[string]string{{"role": "user", "content": prompt}},
		"max_tokens":  maxTokens,
		"temperature": 0.2,
		"stream":      true,
		"chat_template_kwargs": map[string]any{
			"enable_thinking": false,
		},
	}
	raw, _ := json.Marshal(payload)
	req, err := http.NewRequest(http.MethodPost, strings.TrimRight(baseURL, "/")+"/v1/chat/completions", bytes.NewReader(raw))
	if err != nil {
		return 0, 0, 0, 0, 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}

	c := DirectClient(600 * time.Second)
	t0 := time.Now()
	resp, err := c.Do(req)
	if err != nil {
		return 0, 0, 0, 0, 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		return 0, 0, 0, 0, 0, fmt.Errorf("HTTP %d: %s", resp.StatusCode, string(b))
	}

	var firstTok time.Time
	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "[DONE]" {
			break
		}
		if firstTok.IsZero() {
			firstTok = time.Now()
		}
		chunks++
	}
	if err := scanner.Err(); err != nil {
		return 0, 0, 0, 0, chunks, err
	}
	tEnd := time.Now()
	totalS = tEnd.Sub(t0).Seconds()
	if !firstTok.IsZero() {
		ttft = firstTok.Sub(t0).Seconds()
		genS := tEnd.Sub(firstTok).Seconds()
		if genS > 0 && chunks > 1 {
			tgTPS = float64(chunks-1) / genS
		}
	}
	estPromptTokens := float64(len(prompt)) / 4.0
	if ttft > 0 && estPromptTokens > 0 {
		ppTPS = estPromptTokens / ttft
	}
	return ttft, ppTPS, tgTPS, totalS, chunks, nil
}

// APIBench runs 1 warm-up + 5 measured 4K streaming runs with background GPU sampling and writes a CSV.
func APIBench(cfg config.Config, promptTokens, maxTokens, reps int) error {
	if err := os.MkdirAll(cfg.BenchLogDir, 0o755); err != nil {
		return err
	}
	baseURL := fmt.Sprintf("http://%s:%d", cfg.Host, cfg.Port)
	prompt := strings.Repeat("func sum(a, b int) int { return a + b }\n", max(1, promptTokens/11))

	fmt.Printf("[api-bench] warm-up (%d target prompt tokens, max_tokens=%d)...\n", promptTokens, maxTokens)
	if _, _, _, _, _, err := RunSingleStreamingChat(baseURL, cfg.APIKey, cfg.ModelName, prompt, 32); err != nil {
		return fmt.Errorf("warm-up failed: %w", err)
	}

	csvPath := filepath.Join(cfg.BenchLogDir, fmt.Sprintf("api_bench_%s.csv", time.Now().Format("20060102_150405")))
	f, err := os.Create(csvPath)
	if err != nil {
		return err
	}
	defer f.Close()
	w := csv.NewWriter(f)
	_ = w.Write([]string{"run", "ttft_s", "pp_tps", "tg_tps", "total_s", "chunks", "vram_used_mib", "gpu_temp_c", "power_w", "sm_clock_mhz"})

	var tgList []float64
	for i := 1; i <= reps; i++ {
		var mu sync.Mutex
		var peakVRAM, lastClock int
		var lastTemp, lastPower float64
		stopGPU := make(chan struct{})
		go func() {
			t := time.NewTicker(500 * time.Millisecond)
			defer t.Stop()
			for {
				select {
				case <-stopGPU:
					return
				case <-t.C:
					if g, err := hardware.QueryGPU(); err == nil {
						mu.Lock()
						if g.UsedVRAMMiB > peakVRAM {
							peakVRAM = g.UsedVRAMMiB
						}
						lastTemp = g.TempC
						lastPower = g.PowerW
						lastClock = g.SMClockMHz
						mu.Unlock()
					}
				}
			}
		}()

		ttft, pp, tg, tot, chunks, err := RunSingleStreamingChat(baseURL, cfg.APIKey, cfg.ModelName, prompt, maxTokens)
		close(stopGPU)
		if err != nil {
			return fmt.Errorf("run %d failed: %w", i, err)
		}
		mu.Lock()
		vram, temp, pwr, clk := peakVRAM, lastTemp, lastPower, lastClock
		mu.Unlock()

		tgList = append(tgList, tg)
		fmt.Printf("  run %d/%d: ttft=%.2fs pp=%.2f tok/s tg=%.2f tok/s chunks=%d vram=%d MiB\n",
			i, reps, ttft, pp, tg, chunks, vram)
		_ = w.Write([]string{
			strconv.Itoa(i),
			fmt.Sprintf("%.4f", ttft),
			fmt.Sprintf("%.2f", pp),
			fmt.Sprintf("%.2f", tg),
			fmt.Sprintf("%.4f", tot),
			strconv.Itoa(chunks),
			strconv.Itoa(vram),
			fmt.Sprintf("%.2f", temp),
			fmt.Sprintf("%.2f", pwr),
			strconv.Itoa(clk),
		})
		w.Flush()
	}

	sort.Float64s(tgList)
	med := tgList[len(tgList)/2]
	fmt.Printf("[api-bench] median TG = %.2f tok/s | CSV: %s\n", med, csvPath)
	return nil
}

// QualityBench invokes qwen4_quality.py against the live server with NO_PROXY set.
func QualityBench(cfg config.Config) error {
	if _, err := os.Stat(cfg.QualityPy); err != nil {
		return fmt.Errorf("qwen4_quality.py not found at %s", cfg.QualityPy)
	}
	if err := os.MkdirAll(cfg.BenchLogDir, 0o755); err != nil {
		return err
	}
	label := os.Getenv("QB_LABEL")
	if label == "" {
		label = fmt.Sprintf("kv%s-%s_min%s_ctx%d_think%d", cfg.KVTypeK, cfg.KVTypeV, cfg.MinP, cfg.Ctx, cfg.ReasoningBudget)
	}
	n := envOr("QB_N", "2")
	temp := envOr("QB_TEMP", "0.2")
	think := envOr("QB_THINK", "auto")

	args := []string{
		cfg.QualityPy, "run",
		"--host", cfg.Host,
		"--port", strconv.Itoa(cfg.Port),
		"--api-key", cfg.APIKey,
		"--model", cfg.ModelName,
		"--out-dir", cfg.BenchLogDir,
		"--label", label,
		"--n", n,
		"--temp", temp,
		"--think", think,
	}
	if v := os.Getenv("QB_QUICK"); v == "1" {
		args = append(args, "--quick")
	}
	if v := os.Getenv("QB_TASKS"); v != "" {
		args = append(args, "--tasks", v)
	}
	if v := os.Getenv("QB_THINK_BUDGET"); v != "" {
		args = append(args, "--think-budget", v)
	}
	if v := os.Getenv("QB_MAX_TOKENS"); v != "" {
		args = append(args, "--max-tokens", v)
	}

	cmd := exec.Command("python3", args...)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	cmd.Env = append(os.Environ(), "NO_PROXY=127.0.0.1,localhost", "no_proxy=127.0.0.1,localhost")
	return cmd.Run()
}

// Install clones/updates mainline llama.cpp and builds llama-server, llama-bench, and llama-cli.
func Install(cfg config.Config) error {
	nvcc, err := findNVCC()
	if err != nil {
		return err
	}
	cudaRoot := filepath.Dir(filepath.Dir(nvcc))
	if _, err := os.Stat(filepath.Join(cfg.LlamaRoot, ".git")); err == nil {
		if err := runStream("git", "-C", cfg.LlamaRoot, "pull", "--ff-only", "origin", "master"); err != nil {
			return err
		}
	} else {
		if err := runStream("git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", cfg.LlamaRoot); err != nil {
			return err
		}
	}
	cmakeArgs := []string{
		"-S", cfg.LlamaRoot, "-B", cfg.LlamaBuild, "-G", "Ninja",
		"-DCMAKE_BUILD_TYPE=Release",
		"-DCMAKE_CUDA_COMPILER=" + nvcc,
		"-DCUDAToolkit_ROOT=" + cudaRoot,
		"-DCMAKE_CUDA_ARCHITECTURES=" + cfg.CUDAArch,
		"-DGGML_NATIVE=ON",
		"-DGGML_CUDA=ON",
		"-DGGML_CUDA_FA_ALL_QUANTS=" + cfg.CUDAFAAllQuants,
		"-DGGML_OPENMP=ON",
	}
	if err := runStream("cmake", cmakeArgs...); err != nil {
		return err
	}
	return runStream("cmake", "--build", cfg.LlamaBuild, "--config", "Release",
		"-j", strconv.Itoa(cfg.BuildJobs), "--target", "llama-server", "llama-bench", "llama-cli")
}

// Download downloads Qwen4-35B-A3B UD-IQ3_XXS via the `hf` CLI.
func Download(cfg config.Config) error {
	if err := os.MkdirAll(cfg.ModelDir, 0o755); err != nil {
		return err
	}
	if err := runStream("hf", "download", "unsloth/Qwen4-35B-A3B-GGUF", "--include", "*UD-IQ3_XXS*", "--local-dir", cfg.ModelDir); err != nil {
		return err
	}
	if cfg.IncludeVision {
		return DownloadVision(cfg)
	}
	return nil
}

// DownloadVision downloads mmproj-BF16.gguf for 0-VRAM CPU vision.
func DownloadVision(cfg config.Config) error {
	if err := os.MkdirAll(cfg.ModelDir, 0o755); err != nil {
		return err
	}
	return runStream("hf", "download", "unsloth/Qwen4-35B-A3B-GGUF", "--include", "*mmproj-BF16.gguf*", "--local-dir", cfg.ModelDir)
}

func findNVCC() (string, error) {
	if v := os.Getenv("CUDACXX"); v != "" {
		if _, err := os.Stat(v); err == nil {
			return v, nil
		}
	}
	cands := []string{
		"/usr/local/cuda-13.1/bin/nvcc",
		"/usr/local/cuda-12.9/bin/nvcc",
		"/usr/local/cuda-12.8/bin/nvcc",
		"/usr/local/cuda/bin/nvcc",
	}
	for _, c := range cands {
		if _, err := os.Stat(c); err == nil {
			return c, nil
		}
	}
	if p, err := exec.LookPath("nvcc"); err == nil {
		return p, nil
	}
	return "", fmt.Errorf("nvcc not found; install CUDA Toolkit or set CUDACXX")
}

func runStream(name string, args ...string) error {
	cmd := exec.Command(name, args...)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func envOr(k, def string) string {
	if v := strings.TrimSpace(os.Getenv(k)); v != "" {
		return v
	}
	return def
}
