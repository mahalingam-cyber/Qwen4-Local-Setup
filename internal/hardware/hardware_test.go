package hardware

import (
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

	cfg := config.DefaultConfig()
	cfg.Ctx = 65000
	cfg.KVTypeK = "q8_0"
	cfg.KVTypeV = "q4_0"
	cfg.MoECacheMiB = 5000 // too large for 7665 free MiB

	clamped, maxAllowed := ClampMoECacheMiB(&cfg, g.FreeVRAMMiB)
	if !clamped {
		t.Fatalf("expected MoECacheMiB=5000 to be clamped at freeVRAM=7665")
	}
	if cfg.MoECacheMiB != maxAllowed || cfg.MoECacheMiB <= 0 {
		t.Fatalf("unexpected clamped value: %d (maxAllowed=%d)", cfg.MoECacheMiB, maxAllowed)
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
