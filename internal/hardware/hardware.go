package hardware

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/qwen4-local/qwen4ctl/internal/config"
)

// GPUInfo holds live metrics from nvidia-smi.
type GPUInfo struct {
	Name            string
	TotalVRAMMiB    int
	FreeVRAMMiB     int
	UsedVRAMMiB     int
	SMClockMHz      int
	TempC           float64
	PowerW          float64
	ThrottleReasons string
}

// ParseLscpuMask computes a hex bitmask and comma-separated CPU list from `lscpu -e=CPU,CORE` output.
// It selects one primary (lowest) logical CPU per physical core, reserving `reserve` cores at the end
// and capping at `want` cores.
func ParseLscpuMask(out string, want, reserve int) (string, string, error) {
	if want < 1 {
		want = 1
	}
	if reserve < 0 {
		reserve = 0
	}
	coreToCPU := make(map[int]int)
	lines := strings.Split(strings.TrimSpace(out), "\n")
	for _, line := range lines {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		cpu, err1 := strconv.Atoi(fields[0])
		core, err2 := strconv.Atoi(fields[1])
		if err1 != nil || err2 != nil {
			continue
		}
		if prev, ok := coreToCPU[core]; !ok || cpu < prev {
			coreToCPU[core] = cpu
		}
	}
	if len(coreToCPU) == 0 {
		return "", "", fmt.Errorf("no physical cores parsed from lscpu output")
	}

	cores := make([]int, 0, len(coreToCPU))
	for k := range coreToCPU {
		cores = append(cores, k)
	}
	sort.Ints(cores)

	phys := make([]int, 0, len(cores))
	for _, k := range cores {
		phys = append(phys, coreToCPU[k])
	}

	limit := len(phys) - reserve
	if limit < 1 {
		limit = 1
	}
	if want < limit {
		limit = want
	}
	sel := phys[:limit]

	var mask uint64
	parts := make([]string, 0, len(sel))
	for _, c := range sel {
		if c >= 0 && c < 64 {
			mask |= 1 << uint(c)
		}
		parts = append(parts, strconv.Itoa(c))
	}
	return fmt.Sprintf("0x%x", mask), strings.Join(parts, ","), nil
}

// DetectCPUMask runs `lscpu -e=CPU,CORE` and falls back to 0..want-1 on failure.
func DetectCPUMask(want, reserve int) (string, string) {
	if want < 1 {
		want = 1
	}
	out, err := exec.Command("lscpu", "-e=CPU,CORE").Output()
	if err == nil {
		if mask, cpus, err := ParseLscpuMask(string(out), want, reserve); err == nil {
			return mask, cpus
		}
	}
	var mask uint64
	parts := make([]string, 0, want)
	for i := 0; i < want && i < 64; i++ {
		mask |= 1 << uint(i)
		parts = append(parts, strconv.Itoa(i))
	}
	return fmt.Sprintf("0x%x", mask), strings.Join(parts, ",")
}

// ParseNvidiaSMI parses one CSV line from `nvidia-smi --query-gpu=name,memory.total,memory.free,memory.used,clocks.sm,temperature.gpu,power.draw,clocks_event_reasons.active --format=csv,noheader,nounits`.
func ParseNvidiaSMI(line string) (GPUInfo, error) {
	parts := strings.Split(line, ",")
	if len(parts) < 8 {
		return GPUInfo{}, fmt.Errorf("unexpected nvidia-smi output: %q", line)
	}
	trim := func(i int) string { return strings.TrimSpace(parts[i]) }
	atoi := func(s string) int {
		v, _ := strconv.Atoi(strings.TrimSpace(s))
		return v
	}
	atof := func(s string) float64 {
		v, _ := strconv.ParseFloat(strings.TrimSpace(s), 64)
		return v
	}
	return GPUInfo{
		Name:            trim(0),
		TotalVRAMMiB:    atoi(trim(1)),
		FreeVRAMMiB:     atoi(trim(2)),
		UsedVRAMMiB:     atoi(trim(3)),
		SMClockMHz:      atoi(trim(4)),
		TempC:           atof(trim(5)),
		PowerW:          atof(trim(6)),
		ThrottleReasons: trim(7),
	}, nil
}

// QueryGPU queries the primary NVIDIA GPU via nvidia-smi.
func QueryGPU() (GPUInfo, error) {
	out, err := exec.Command(
		"nvidia-smi",
		"--query-gpu=name,memory.total,memory.free,memory.used,clocks.sm,temperature.gpu,power.draw,clocks_event_reasons.active",
		"--format=csv,noheader,nounits",
	).Output()
	if err != nil {
		return GPUInfo{}, fmt.Errorf("nvidia-smi failed: %w", err)
	}
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	if len(lines) == 0 || strings.TrimSpace(lines[0]) == "" {
		return GPUInfo{}, fmt.Errorf("empty nvidia-smi output")
	}
	return ParseNvidiaSMI(lines[0])
}

// EstimateKVMiB estimates KV-cache VRAM usage in MiB for Qwen4-35B-A3B.
func EstimateKVMiB(ctx int, tk, tv string) int {
	bpp := func(t string) int {
		switch strings.ToLower(t) {
		case "f16", "bf16":
			return 20
		case "q8_0":
			return 11
		case "q4_0", "q4_1":
			return 6
		default:
			return 11
		}
	}
	return (ctx*(bpp(tk)+bpp(tv))*5)/10000 + 160
}

// ClampMoECacheMiB clamps MOE_CACHE_MIB so at least 512 MiB VRAM headroom remains after dense + KV + compute buffers.
func ClampMoECacheMiB(cfg *config.Config, freeVRAMMiB int) (clamped bool, maxAllowed int) {
	if freeVRAMMiB <= 0 || cfg.MoECacheMiB <= 0 {
		return false, cfg.MoECacheMiB
	}
	const headroomMiB = 512
	const densePlusComputeMiB = 2650
	kvMiB := EstimateKVMiB(cfg.Ctx, cfg.KVTypeK, cfg.KVTypeV)
	maxAllowed = freeVRAMMiB - headroomMiB - kvMiB - densePlusComputeMiB
	if maxAllowed < 0 {
		maxAllowed = 0
	}
	if cfg.MoECacheMiB > maxAllowed {
		cfg.MoECacheMiB = maxAllowed
		return true, maxAllowed
	}
	return false, maxAllowed
}

// PerfTune checks and optionally sets CPU performance governor and vm.swappiness=10 via non-blocking `sudo -n`.
func PerfTune() (messages []string) {
	canSudo := exec.Command("sudo", "-n", "true").Run() == nil

	govBytes, err := os.ReadFile("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
	gov := "unknown"
	if err == nil {
		gov = strings.TrimSpace(string(govBytes))
	}
	if gov != "performance" && gov != "unknown" {
		if canSudo {
			_ = exec.Command("sudo", "-n", "sh", "-c", "echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null").Run()
			if b, err := os.ReadFile("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"); err == nil {
				gov = strings.TrimSpace(string(b))
			}
		} else {
			messages = append(messages, fmt.Sprintf("CPU governor is %q (recommend 'performance')", gov))
		}
	}

	swapBytes, err := os.ReadFile("/proc/sys/vm/swappiness")
	swappiness := "unknown"
	if err == nil {
		swappiness = strings.TrimSpace(string(swapBytes))
	}
	if swappiness != "10" && swappiness != "unknown" {
		if canSudo {
			_ = exec.Command("sudo", "-n", "sysctl", "-w", "vm.swappiness=10").Run()
			if b, err := os.ReadFile("/proc/sys/vm/swappiness"); err == nil {
				swappiness = strings.TrimSpace(string(b))
			}
		} else {
			messages = append(messages, fmt.Sprintf("vm.swappiness=%s (recommend 10 for mmap SSD Engram)", swappiness))
		}
	}

	messages = append(messages, fmt.Sprintf("Perf state: governor=%s | vm.swappiness=%s", gov, swappiness))
	return messages
}

// LlamaServerVRAMMiB returns total VRAM in MiB currently held by running llama-server processes.
func LlamaServerVRAMMiB() int {
	out, err := exec.Command("nvidia-smi", "--query-compute-apps=process_name,used_memory", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return 0
	}
	total := 0
	for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		parts := strings.Split(line, ",")
		if len(parts) < 2 {
			continue
		}
		lower := strings.ToLower(parts[0])
		if strings.Contains(lower, "llama-server") || strings.Contains(lower, "strata-poly") || strings.Contains(lower, "strata-vision") {
			if mem, err := strconv.Atoi(strings.TrimSpace(parts[1])); err == nil {
				total += mem
			}
		}
	}
	return total
}

// IsProtectedDesktopProc returns true for display-server and desktop-shell processes that must never be killed.
func IsProtectedDesktopProc(pname string) bool {
	base := strings.ToLower(filepath.Base(strings.TrimSpace(pname)))
	switch base {
	case "xorg", "xwayland", "gnome-shell", "kwin", "kwin_wayland", "kwin_x11", "plasmashell":
		return true
	default:
		return strings.Contains(base, "xorg") ||
			strings.Contains(base, "xwayland") ||
			strings.Contains(base, "gnome-shell") ||
			strings.Contains(base, "kwin") ||
			strings.Contains(base, "plasmashell")
	}
}

func killPIDGracefully(pid int) {
	if pid <= 1 || pid == os.Getpid() {
		return
	}
	proc, err := os.FindProcess(pid)
	if err != nil {
		return
	}
	_ = proc.Signal(syscall.SIGTERM)
	for i := 0; i < 16; i++ {
		if err := proc.Signal(syscall.Signal(0)); err != nil {
			return
		}
		time.Sleep(250 * time.Millisecond)
	}
	_ = proc.Signal(syscall.SIGKILL)
}

// CleanupHeavyProcs stops competing inference services and stale GPU compute processes while protecting desktop processes.
func CleanupHeavyProcs(port int, confirmKill bool) []string {
	var logs []string

	if _, err := exec.LookPath("systemctl"); err == nil {
		for _, svc := range []string{"sage.service", "ollama.service", "vllm.service"} {
			if exec.Command("systemctl", "--user", "is-active", "--quiet", svc).Run() == nil {
				logs = append(logs, fmt.Sprintf("Stopping user service %s", svc))
				_ = exec.Command("systemctl", "--user", "stop", svc).Run()
			}
		}
	}

	if out, err := exec.Command("nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits").Output(); err == nil {
		for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
			parts := strings.Split(line, ",")
			if len(parts) < 3 {
				continue
			}
			pid, err := strconv.Atoi(strings.TrimSpace(parts[0]))
			if err != nil {
				continue
			}
			pname := strings.TrimSpace(parts[1])
			memMiB, _ := strconv.Atoi(strings.TrimSpace(parts[2]))
			if IsProtectedDesktopProc(pname) {
				continue
			}
			lower := strings.ToLower(pname)
			if strings.Contains(lower, "llama-server") || strings.Contains(lower, "strata-poly") || strings.Contains(lower, "strata-vision") || strings.Contains(lower, "ollama") || strings.Contains(lower, "vllm") {
				logs = append(logs, fmt.Sprintf("Stopping GPU inference process %s (pid=%d, %d MiB)", pname, pid, memMiB))
				killPIDGracefully(pid)
			} else if memMiB > 500 && confirmKill {
				logs = append(logs, fmt.Sprintf("Stopping heavy GPU process %s (pid=%d, %d MiB)", pname, pid, memMiB))
				killPIDGracefully(pid)
			}
		}
	}

	if out, err := exec.Command("pgrep", "-x", "llama-server|ollama|vllm|strata-poly|strata-vision").Output(); err == nil {
		for _, line := range strings.Fields(string(out)) {
			if pid, err := strconv.Atoi(line); err == nil {
				logs = append(logs, fmt.Sprintf("Stopping lingering inference daemon pid=%d", pid))
				killPIDGracefully(pid)
			}
		}
	}
	if out, err := exec.Command("pgrep", "-f", "serve/server\\.py.*--engine[= ]strata").Output(); err == nil {
		for _, line := range strings.Fields(string(out)) {
			if pid, err := strconv.Atoi(line); err == nil {
				logs = append(logs, fmt.Sprintf("Stopping lingering PolyStrata server pid=%d", pid))
				killPIDGracefully(pid)
			}
		}
	}
	_ = port
	return logs
}

// ResolveModel locates the Qwen4 GGUF model file inside cfg.ModelDir (preferring split shard -00001-of-).
func ResolveModel(cfg *config.Config) error {
	if cfg.Model != "" {
		if _, err := os.Stat(cfg.Model); err != nil {
			return fmt.Errorf("MODEL not found: %s", cfg.Model)
		}
		return nil
	}
	if _, err := os.Stat(cfg.ModelDir); err != nil {
		return fmt.Errorf("MODEL_DIR not found: %s (run: qwen4ctl download)", cfg.ModelDir)
	}
	var sharded, all []string
	_ = filepath.WalkDir(cfg.ModelDir, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		rel, _ := filepath.Rel(cfg.ModelDir, path)
		if strings.Count(rel, string(filepath.Separator)) > 1 {
			return nil
		}
		lower := strings.ToLower(d.Name())
		if !strings.HasSuffix(lower, ".gguf") || strings.Contains(lower, "mmproj") {
			return nil
		}
		if strings.Contains(lower, "-00001-of-") {
			sharded = append(sharded, path)
		}
		all = append(all, path)
		return nil
	})
	sort.Strings(sharded)
	sort.Strings(all)
	if len(sharded) > 0 {
		cfg.Model = sharded[0]
		return nil
	}
	if len(all) > 0 {
		cfg.Model = all[0]
		return nil
	}
	return fmt.Errorf("no .gguf model found in %s (run: qwen4ctl download)", cfg.ModelDir)
}

// ResolveMMProj returns the path to mmproj-BF16.gguf if present and Vision is enabled, or empty string otherwise.
func ResolveMMProj(cfg *config.Config) string {
	if !cfg.Vision {
		return ""
	}
	if cfg.MMProj != "" {
		if _, err := os.Stat(cfg.MMProj); err == nil {
			return cfg.MMProj
		}
		return ""
	}
	cand := filepath.Join(cfg.ModelDir, "mmproj-BF16.gguf")
	if _, err := os.Stat(cand); err == nil {
		return cand
	}
	var found []string
	_ = filepath.WalkDir(cfg.ModelDir, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		lower := strings.ToLower(d.Name())
		if strings.HasSuffix(lower, ".gguf") && strings.Contains(lower, "mmproj") {
			found = append(found, path)
		}
		return nil
	})
	sort.Strings(found)
	if len(found) > 0 {
		return found[0]
	}
	return ""
}
