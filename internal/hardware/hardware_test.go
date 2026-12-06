package hardware

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/qwen4-local/qwen4ctl/internal/config"
)

func TestParseLscpuMask(t *testing.T) {
	// Simulate 8C/16T Zen 4 interleaved SMT: core i has CPUs 2i and 2i+1
	lscpuOut := `CPU CORE
0   0
1   0
2   1
3   1
4   2
5   2
6   3
7   3
8   4
9   4
10  5
11  5
12  6
13  6
14  7
15  7
`
	mask, cpus, err := ParseLscpuMask(lscpuOut, 6, 1)
	if err != nil {
		t.Fatalf("ParseLscpuMask failed: %v", err)
	}
	if mask != "0x555" || cpus != "0,2,4,6,8,10" {
		t.Fatalf("got (%s, %s), want (0x555, 0,2,4,6,8,10)", mask, cpus)
	}

	maskAll, cpusAll, err := ParseLscpuMask(lscpuOut, 8, 0)
	if err != nil {
		t.Fatalf("ParseLscpuMask(8,0) failed: %v", err)
	}
	if maskAll != "0x5555" || cpusAll != "0,2,4,6,8,10,12,14" {
		t.Fatalf("got (%s, %s), want (0x5555, 0,2,4,6,8,10,12,14)", maskAll, cpusAll)
	}
}

func TestParseNvidiaSMIAndClamp(t *testing.T) {
	line := "NVIDIA GeForce RTX 5050 Laptop GPU, 8151, 7665, 486, 2182, 58.0, 12.5, 0x0000000000000004"
	g, err := ParseNvidiaSMI(line)
	if err != nil {
		t.Fatalf("ParseNvidiaSMI failed: %v", err)
	}
	if g.FreeVRAMMiB != 7665 || g.TotalVRAMMiB != 8151 || g.SMClockMHz != 2182 {
		t.Fatalf("unexpected GPUInfo: %+v", g)
	}

	t.Setenv("CTX", "")
	t.Setenv("GUARD_CTX", "")
	t.Setenv("MOE_CACHE_MIB", "")
	cfg := config.DefaultConfig()
	if cfg.MoECacheMiB != 3600 {
		t.Fatalf("expected default MoECacheMiB=3600, got %d", cfg.MoECacheMiB)
	}
	if cfg.Ctx != 70000 {
		t.Fatalf("expected default Ctx=70000, got %d", cfg.Ctx)
	}
	cfg.Ctx = 65000
	cfg.KVTypeK = "q8_0"
	cfg.KVTypeV = "q4_0"
	cfg.MoECacheMiB = 5000 // too large for 7665 free MiB

	clamped, maxAllowed := ClampMoECacheMiB(&cfg, g.FreeVRAMMiB)
	if !clamped {
		t.Fatalf("expected MoECacheMiB=5000 to be clamped at freeVRAM=7665")
	}
	if cfg.MoECacheMiB != maxAllowed || cfg.MoECacheMiB != 3791 {
		t.Fatalf("unexpected clamped value: %d (maxAllowed=%d, want 3791)", cfg.MoECacheMiB, maxAllowed)
	}

	// Verify default 70K context allows MoECacheMiB=3600 unclamped at 7664 MiB free VRAM (maxAllowed=3747)
	cfg70 := config.DefaultConfig()
	clamped70, max70 := ClampMoECacheMiB(&cfg70, 7664)
	if clamped70 || max70 != 3747 || cfg70.MoECacheMiB != 3600 {
		t.Fatalf("expected 70K default to keep 3600 unclamped (max=3747), got clamped=%v max=%d val=%d", clamped70, max70, cfg70.MoECacheMiB)
	}
}

func TestIsProtectedDesktopProc(t *testing.T) {
	for _, p := range []string{"/usr/lib/Xorg", "/usr/bin/Xwayland", "gnome-shell", "/usr/bin/kwin_wayland", "plasmashell"} {
		if !IsProtectedDesktopProc(p) {
			t.Errorf("expected %q to be protected", p)
		}
	}
	for _, p := range []string{"/home/user/llama-server", "ollama", "python3"} {
		if IsProtectedDesktopProc(p) {
			t.Errorf("did not expect %q to be protected", p)
		}
	}
}

func TestResolveMMProj_DefaultVisionAndOptOut(t *testing.T) {
	tmp := t.TempDir()
	mm := filepath.Join(tmp, "mmproj-BF16.gguf")
	if err := os.WriteFile(mm, []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}

	t.Setenv("VISION", "")
	cfg := config.DefaultConfig()
	cfg.ModelDir = tmp
	if !cfg.Vision {
		t.Fatalf("expected Vision to default to true")
	}
	if cfg.GuardCompactAt != 30000 {
		t.Fatalf("expected GuardCompactAt default 30000, got %d", cfg.GuardCompactAt)
	}
	if got := ResolveMMProj(&cfg); got != mm {
		t.Fatalf("expected %q when Vision=true, got %q", mm, got)
	}

	t.Setenv("VISION", "0")
	cfgOff := config.DefaultConfig()
	cfgOff.ModelDir = tmp
	if cfgOff.Vision {
		t.Fatalf("expected Vision=false when VISION=0")
	}
	if got := ResolveMMProj(&cfgOff); got != "" {
		t.Fatalf("expected empty mmproj when VISION=0, got %q", got)
	}
}
