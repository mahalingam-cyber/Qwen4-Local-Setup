package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/qwen4-local/qwen4ctl/internal/bench"
	"github.com/qwen4-local/qwen4ctl/internal/config"
	"github.com/qwen4-local/qwen4ctl/internal/guard"
	"github.com/qwen4-local/qwen4ctl/internal/hardware"
	"github.com/qwen4-local/qwen4ctl/internal/memory"
	"github.com/qwen4-local/qwen4ctl/internal/preset"
	"github.com/qwen4-local/qwen4ctl/internal/service"
)

func main() {
	log.SetFlags(0)
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}

	cfg := config.DefaultConfig()
	sub := os.Args[1]
	args := os.Args[2:]

	var err error
	switch sub {
	case "run":
		fs := flag.NewFlagSet("run", flag.ExitOnError)
		noGuard := fs.Bool("no-guard", false, "Bypass qwen4 guard proxy and expose llama-server directly")
		_ = fs.Parse(args)
		if *noGuard {
			cfg.Guard = false
		}
		err = cmdRun(cfg)
	case "probe":
		err = cmdProbe(cfg)
	case "watch":
		ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
		defer stop()
		err = bench.Watch(ctx, cfg)
	case "api-bench":
		fs := flag.NewFlagSet("api-bench", flag.ExitOnError)
		pt := fs.Int("prompt-tokens", 4096, "Target prompt tokens")
		mt := fs.Int("max-tokens", 256, "Max completion tokens")
		reps := fs.Int("reps", 5, "Measured repetitions")
		_ = fs.Parse(args)
		err = bench.APIBench(cfg, *pt, *mt, *reps)
	case "quality-bench":
		err = bench.QualityBench(cfg)
	case "memory":
		err = cmdMemory(args)
	case "service":
		err = cmdService(args)
	case "health":
		err = bench.Health(cfg)
	case "metrics":
		err = bench.Metrics(cfg)
	case "telemetry":
		err = bench.Telemetry(cfg)
	case "syscheck":
		err = cmdSyscheck(cfg)
	case "install":
		err = bench.Install(cfg)
	case "download":
		err = bench.Download(cfg)
	case "download-vision":
		err = bench.DownloadVision(cfg)
	default:
		usage()
		os.Exit(2)
	}

	if err != nil {
		log.Fatalf("[qwen4ctl] ERROR: %v", err)
	}
}

func usage() {
	fmt.Println(`Usage: qwen4ctl <command> [flags]

Commands:
  run [--no-guard]     Cleanup GPU, tune perf, generate models.ini, and launch router + guard proxy (:4026)
  probe                Preflight check, generate models.ini, and print resolved llama-server command
  watch                Live 2s terminal + CSV monitor (tok/s, RAM, swap, VRAM, SM clock, temp)
  api-bench            Run 1 warm-up + 5 measured 4K streaming runs (logs CSV)
  quality-bench        Run qwen4_quality.py coding benchmark against live server
  memory list|clear    Manage persisted per-project compacted summaries
  service <action>     Manage systemd user service (install|start|stop|status|logs)
  health | metrics | telemetry | syscheck
  install | download | download-vision`)
}

func prepare(cfg *config.Config, doCleanup bool) ([]string, error) {
	if _, err := os.Stat(cfg.Bin); err != nil {
		return nil, fmt.Errorf("llama-server not found at %s (run: qwen4ctl install)", cfg.Bin)
	}
	if doCleanup {
		for _, msg := range hardware.CleanupHeavyProcs(cfg.Port, cfg.ConfirmKill) {
			fmt.Printf("[qwen4ctl] %s\n", msg)
		}
	}
	for _, msg := range hardware.PerfTune() {
		fmt.Printf("[qwen4ctl] %s\n", msg)
	}

	if strings.EqualFold(cfg.CPUMask, "auto") || cfg.CPUMask == "" {
		mask, cpus := hardware.DetectCPUMask(cfg.Threads, 1)
		cfg.CPUMask = mask
		fmt.Printf("[qwen4ctl] Derived physical-core mask: %s (cpus %s)\n", mask, cpus)
	}

	if gpu, err := hardware.QueryGPU(); err == nil {
		clamped, maxAllowed := hardware.ClampMoECacheMiB(cfg, gpu.FreeVRAMMiB)
		if clamped {
			fmt.Printf("[qwen4ctl] Clamped MOE_CACHE_MIB -> %d MiB (free VRAM=%d MiB, >=512 MiB headroom)\n", maxAllowed, gpu.FreeVRAMMiB)
		}
		fmt.Printf("[qwen4ctl] GPU: %s | free=%d/%d MiB | MOE_CACHE_MIB=%d | CTX=%d\n",
			gpu.Name, gpu.FreeVRAMMiB, gpu.TotalVRAMMiB, cfg.MoECacheMiB, cfg.Ctx)
	}

	return preset.GeneratePreset(cfg)
}

func routerArgs(cfg config.Config, listenPort int) []string {
	args := []string{
		"--host", cfg.Host,
		"--port", strconv.Itoa(listenPort),
		"--models-preset", cfg.PresetFile,
		"--models-max", "1",
	}
	if cfg.RouterAutoload {
		args = append(args, "--models-autoload")
	} else {
		args = append(args, "--no-models-autoload")
	}
	if cfg.Metrics {
		args = append(args, "--metrics")
	}
	args = append(args, "--timeout", strconv.Itoa(cfg.Timeout))
	if cfg.APIKey != "" {
		args = append(args, "--api-key", cfg.APIKey)
	}
	if cfg.LogFile != "" {
		args = append(args, "--log-file", cfg.LogFile)
	}
	return args
}

func cmdProbe(cfg config.Config) error {
	extras, err := prepare(&cfg, false)
	if err != nil {
		return err
	}
	fmt.Printf("[qwen4ctl] Preset: %s (default: Qwen 4 - 35B; optional: %v)\n", cfg.PresetFile, extras)
	args := routerArgs(cfg, cfg.UpstreamPort)
	fmt.Printf("%s %s\n", cfg.Bin, strings.Join(args, " "))
	return nil
}

func cmdSyscheck(cfg config.Config) error {
	gpu, err := hardware.QueryGPU()
	if err != nil {
		fmt.Printf("GPU: unavailable (%v)\n", err)
	} else {
		fmt.Printf("GPU: %s | VRAM %d/%d MiB (free %d MiB) | %d MHz | %.1fC | %.1fW\n",
			gpu.Name, gpu.UsedVRAMMiB, gpu.TotalVRAMMiB, gpu.FreeVRAMMiB, gpu.SMClockMHz, gpu.TempC, gpu.PowerW)
	}
	mask, cpus := hardware.DetectCPUMask(cfg.Threads, 1)
	fmt.Printf("CPU mask (auto): %s (cpus %s)\n", mask, cpus)
	return nil
}

func cmdRun(cfg config.Config) error {
	if _, err := prepare(&cfg, true); err != nil {
		return err
	}

	listenPort := cfg.Port
	if cfg.Guard {
		listenPort = cfg.UpstreamPort
	}
	args := routerArgs(cfg, listenPort)
	fmt.Printf("[qwen4ctl] Starting llama-server router on http://%s:%d\n", cfg.Host, listenPort)

	cmd := exec.Command(cfg.Bin, args...)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		return err
	}

	stopLlama := func() {
		if cmd.Process == nil {
			return
		}
		_ = cmd.Process.Signal(syscall.SIGTERM)
		done := make(chan error, 1)
		go func() { done <- cmd.Wait() }()
		select {
		case <-done:
		case <-time.After(5 * time.Second):
			_ = cmd.Process.Kill()
		}
	}

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)

	if !cfg.Guard {
		go func() {
			<-sigCh
			stopLlama()
		}()
		return cmd.Wait()
	}

	// Wait for upstream llama-server /health
	client := bench.DirectClient(2 * time.Second)
	healthURL := fmt.Sprintf("http://%s:%d/health", cfg.Host, cfg.UpstreamPort)
	ready := false
	for i := 0; i < 240; i++ {
		resp, err := client.Get(healthURL)
		if err == nil {
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				ready = true
				break
			}
		}
		time.Sleep(500 * time.Millisecond)
	}
	if !ready {
		stopLlama()
		return fmt.Errorf("upstream llama-server did not become healthy at %s", healthURL)
	}

	upstreamBase := fmt.Sprintf("http://%s:%d", cfg.Host, cfg.UpstreamPort)
	g, err := guard.New(upstreamBase, cfg.Ctx, cfg.GuardCompactAt)
	if err != nil {
		stopLlama()
		return err
	}

	addr := fmt.Sprintf("%s:%d", cfg.Host, cfg.Port)
	srv := &http.Server{
		Addr:              addr,
		Handler:           g,
		ReadHeaderTimeout: 30 * time.Second,
	}

	go func() {
		<-sigCh
		fmt.Println("\n[qwen4ctl] Shutting down guard proxy & llama-server...")
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
		stopLlama()
	}()

	fmt.Printf("[qwen4ctl] Guard proxy listening on http://%s -> %s (ctx=%d, compact_at=%d)\n",
		addr, upstreamBase, cfg.Ctx, cfg.GuardCompactAt)
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		stopLlama()
		return err
	}
	return nil
}

func cmdMemory(args []string) error {
	st := memory.NewStore("")
	if len(args) == 0 || args[0] == "list" {
		items, err := st.List()
		if err != nil {
			return err
		}
		if len(items) == 0 {
			fmt.Println("No saved project memories.")
			return nil
		}
		fmt.Printf("%-16s  %-8s  %-14s  %s\n", "KEY", "SIZE", "AGE", "PROJECT")
		for _, it := range items {
			age := time.Since(it.UpdatedAt).Round(time.Minute)
			fmt.Printf("%-16s  %-8d  %-14s  %s\n", it.Key, it.SizeBytes, age, it.ProjectID)
		}
		return nil
	}
	if args[0] == "clear" {
		target := "all"
		if len(args) > 1 {
			target = args[1]
		}
		n, err := st.Clear(target)
		if err != nil {
			return err
		}
		fmt.Printf("Cleared %d project memory file(s).\n", n)
		return nil
	}
	return fmt.Errorf("usage: qwen4ctl memory [list | clear [key|all]]")
}

func cmdService(args []string) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: qwen4ctl service {install|start|stop|status|logs}")
	}
	switch args[0] {
	case "install":
		return service.Install()
	case "start":
		return service.Start()
	case "stop":
		return service.Stop()
	case "status":
		return service.Status()
	case "logs":
		return service.Logs()
	default:
		return fmt.Errorf("unknown service action %q (use: install|start|stop|status|logs)", args[0])
	}
}
