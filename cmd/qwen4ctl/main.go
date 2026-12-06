package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/qwen4-local/qwen4ctl/internal/bench"
	"github.com/qwen4-local/qwen4ctl/internal/config"
	"github.com/qwen4-local/qwen4ctl/internal/eval"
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
	case "eval":
		fs := flag.NewFlagSet("eval", flag.ExitOnError)
		suite := fs.String("suite", "fast", "Eval suite (fast or full)")
		targetURL := fs.String("url", fmt.Sprintf("http://%s:%d", cfg.Host, cfg.Port), "Base URL of live qwen4ctl guard proxy")
		_ = fs.Parse(args)
		_, err = eval.Run(eval.Options{
			BaseURL: *targetURL,
			APIKey:  cfg.APIKey,
			Suite:   *suite,
			Out:     os.Stdout,
		})
	case "memory":
		err = cmdMemory(args)
	case "service":
		err = cmdService(args)
	case "status":
		err = cmdStatus(cfg)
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
	case "-h", "--help", "help":
		usage()
		return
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
  status               Show systemd service state & live guard, GPU, RAM, and TPS summary
  probe                Preflight check, generate models.ini, and print resolved llama-server command
  watch                Live 2s terminal + CSV monitor (tok/s, RAM, swap, VRAM, SM clock, temp)
  api-bench            Run 1 warm-up + 5 measured 4K streaming runs (logs CSV)
  eval                 Run automated Coding/Canary, BSRR, and Security eval scorecard (--suite fast|full)
  memory list|clear    Manage persisted per-project compacted summaries
  service <action>     Manage systemd user service (install|start|stop|restart|status|logs)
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
		effectiveFree := gpu.FreeVRAMMiB
		if !doCleanup {
			if llamaVRAM := hardware.LlamaServerVRAMMiB(); llamaVRAM > 0 {
				effectiveFree += llamaVRAM
				fmt.Printf("[qwen4ctl] live llama-server holding %d MiB VRAM; showing post-cleanup estimate (%d MiB free)\n",
					llamaVRAM, effectiveFree)
			}
		}
		clamped, maxAllowed := hardware.ClampMoECacheMiB(cfg, effectiveFree)
		if clamped {
			fmt.Printf("[qwen4ctl] Clamped MOE_CACHE_MIB -> %d MiB (free VRAM=%d MiB, >=512 MiB headroom)\n", maxAllowed, effectiveFree)
		}
		fmt.Printf("[qwen4ctl] GPU: %s | free=%d/%d MiB | MOE_CACHE_MIB=%d | CTX=%d\n",
			gpu.Name, effectiveFree, gpu.TotalVRAMMiB, cfg.MoECacheMiB, cfg.Ctx)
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
	if os.Getenv("LLAMA_MOE_CACHE_DIRECT_IO") == "" {
		cmd.Env = append(os.Environ(), "LLAMA_MOE_CACHE_DIRECT_IO=1")
	}
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		return err
	}

	llamaDone := make(chan error, 1)
	go func() { llamaDone <- cmd.Wait() }()

	stopLlama := func() {
		if cmd.Process == nil {
			return
		}
		_ = cmd.Process.Signal(syscall.SIGTERM)
		select {
		case <-llamaDone:
		case <-time.After(5 * time.Second):
			_ = cmd.Process.Kill()
			<-llamaDone
		}
	}

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)

	if !cfg.Guard {
		select {
		case <-sigCh:
			stopLlama()
			return nil
		case err := <-llamaDone:
			if err != nil {
				return fmt.Errorf("llama-server exited unexpectedly: %w", err)
			}
			return fmt.Errorf("llama-server exited unexpectedly")
		}
	}

	// Wait for upstream llama-server /health
	client := bench.DirectClient(2 * time.Second)
	healthURL := fmt.Sprintf("http://%s:%d/health", cfg.Host, cfg.UpstreamPort)
	ready := false
	for i := 0; i < 240; i++ {
		select {
		case err := <-llamaDone:
			if err != nil {
				return fmt.Errorf("llama-server exited unexpectedly during startup: %w", err)
			}
			return fmt.Errorf("llama-server exited unexpectedly during startup")
		case <-sigCh:
			stopLlama()
			return nil
		default:
		}
		resp, err := client.Get(healthURL)
		if err == nil {
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				ready = true
				break
			}
		}
		select {
		case err := <-llamaDone:
			if err != nil {
				return fmt.Errorf("llama-server exited unexpectedly during startup: %w", err)
			}
			return fmt.Errorf("llama-server exited unexpectedly during startup")
		case <-sigCh:
			stopLlama()
			return nil
		case <-time.After(500 * time.Millisecond):
		}
	}
	if !ready {
		stopLlama()
		return fmt.Errorf("upstream llama-server did not become healthy at %s", healthURL)
	}

	upstreamBase := fmt.Sprintf("http://%s:%d", cfg.Host, cfg.UpstreamPort)
	g, err := guard.New(upstreamBase, cfg.GuardCtx, cfg.GuardCompactAt)
	if err != nil {
		stopLlama()
		return err
	}
	g.APIKey = cfg.APIKey
	g.CodeIndexMCPURL = cfg.CodeIndexMCPURL
	g.LoopbackOnly = guard.IsLoopbackHost(cfg.Host)
	g.SlotSaveDir = cfg.SlotSaveDir
	defer g.Close()

	addr := fmt.Sprintf("%s:%d", cfg.Host, cfg.Port)
	srv := &http.Server{
		Addr:              addr,
		Handler:           g,
		ReadHeaderTimeout: 30 * time.Second,
	}

	shutdownDone := make(chan error, 1)
	var shutdownOnce sync.Once
	triggerShutdown := func(exitErr error, stopChild bool) {
		shutdownOnce.Do(func() {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			_ = srv.Shutdown(ctx)
			if stopChild {
				stopLlama()
			}
			shutdownDone <- exitErr
		})
	}

	go func() {
		select {
		case <-sigCh:
			fmt.Println("\n[qwen4ctl] Shutting down guard proxy & llama-server...")
			triggerShutdown(nil, true)
		case err := <-llamaDone:
			fmt.Fprintf(os.Stderr, "\n[qwen4ctl] llama-server exited unexpectedly (%v) -> exiting non-zero for systemd restart\n", err)
			if err != nil {
				triggerShutdown(fmt.Errorf("llama-server exited unexpectedly: %w", err), false)
			} else {
				triggerShutdown(fmt.Errorf("llama-server exited unexpectedly"), false)
			}
		}
	}()

	fmt.Printf("[qwen4ctl] Guard proxy listening on http://%s -> %s (ctx=%d, compact_at=%d)\n",
		addr, upstreamBase, cfg.Ctx, cfg.GuardCompactAt)
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		triggerShutdown(err, true)
		return <-shutdownDone
	}
	return <-shutdownDone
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
		return fmt.Errorf("usage: qwen4ctl service {install|start|stop|restart|status|logs}")
	}
	switch args[0] {
	case "install":
		return service.Install()
	case "start":
		return service.Start()
	case "stop":
		return service.Stop()
	case "restart":
		return service.Restart()
	case "status":
		return service.Status()
	case "logs":
		return service.Logs()
	default:
		return fmt.Errorf("unknown service action %q (use: install|start|stop|restart|status|logs)", args[0])
	}
}

func cmdStatus(cfg config.Config) error {
	fmt.Printf("Service: %s (%s)\n", service.ServiceName, service.IsActive())

	u := fmt.Sprintf("http://%s:%d/api/guard/status", cfg.Host, cfg.Port)
	resp, err := bench.DirectClient(1 * time.Second).Get(u)
	if err != nil {
		fmt.Printf("Proxy:   unreachable at http://%s:%d (%v)\n", cfg.Host, cfg.Port, err)
		return nil
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		fmt.Printf("Proxy:   HTTP %d from %s\n", resp.StatusCode, u)
		return nil
	}
	var st guard.StatusResponse
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
		return err
	}
	guardState := "OFF"
	if st.Guard.GuardEnabled {
		guardState = "ON"
	}
	liveTPS := st.Guard.LiveDecodeTPS
	if liveTPS == 0 && st.Guard.ActiveRequests > 0 {
		liveTPS = st.Metrics.PredictedTPS
	}
	fmt.Printf("State:   %s (active_requests=%d, phase=%s)\n",
		st.Guard.RuntimeState, st.Guard.ActiveRequests, st.Guard.ActivePhase)
	fmt.Printf("Guard:   %s | compact_at=%d | requests=%d | uptime=%ds\n",
		guardState, st.Guard.CompactAt, st.Guard.TotalRequests, st.Guard.UptimeSeconds)
	fmt.Printf("Model:   %s\n", st.Guard.ActiveModel)
	fmt.Printf("TPS:     live=%.1f | last=%.1f | peak=%.1f tok/s | PP=%.0f | TTFT=%.0f ms\n",
		liveTPS, st.Guard.LastDecodeTPS, st.Guard.PeakDecodeTPS, st.Guard.LastPromptTPS, st.Guard.LastTTFTMs)
	fmt.Printf("Context: active=%d / %d tokens | last=%d tokens\n",
		st.Guard.ActivePromptTokens, cfg.Ctx, st.Guard.LastPromptTokens)
	if st.Power.ModeLabel != "" {
		if st.Power.BatteryPct >= 0 {
			fmt.Printf("Power:   %s | battery=%d%% (%s) | governor=%s\n",
				st.Power.ModeLabel, st.Power.BatteryPct, st.Power.BatteryStatus, st.Power.Governor)
		} else {
			fmt.Printf("Power:   %s | governor=%s\n",
				st.Power.ModeLabel, st.Power.Governor)
		}
	}
	if st.GPU.Available {
		fmt.Printf("VRAM:    %d / %d MiB (util=%d%%, %.0fC, %.1fW, %d MHz)\n",
			st.GPU.VRAMUsed, st.GPU.VRAMTotal, st.GPU.UtilPct, st.GPU.TempC, st.GPU.PowerW, st.GPU.SMClockMHz)
	}
	fmt.Printf("RAM:     %d / %d MiB (%d MiB avail) | Swap: %d / %d MiB (swappiness=%d)\n",
		st.Memory.MemUsedMiB, st.Memory.MemTotalMiB, st.Memory.MemAvailableMiB,
		st.Memory.SwapUsedMiB, st.Memory.SwapTotalMiB, st.Memory.Swappiness)
	return nil
}
