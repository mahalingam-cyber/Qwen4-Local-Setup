package hardware

import (
	"os"
	"path/filepath"
	"testing"
)

func TestResolvePowerMode_AllSixModes(t *testing.T) {
	cases := []struct {
		ac        bool
		profile   string
		wantSrc   string
		wantProf  string
		wantKey   string
		wantLabel string
		wantOpt   bool
	}{
		{true, "performance", "AC", "performance", "ac_performance", "AC · Performance", true},
		{true, "balanced", "AC", "balanced", "ac_balanced", "AC · Balanced", false},
		{true, "power-saver", "AC", "power-saver", "ac_power_saver", "AC · Power Saver", false},
		{false, "performance", "Battery", "performance", "battery_performance", "Battery · Performance", false},
		{false, "balanced", "Battery", "balanced", "battery_balanced", "Battery · Balanced", false},
		{false, "power-saver", "Battery", "power-saver", "battery_power_saver", "Battery · Power Saver", false},
		// Fallbacks for cpufreq governor names
		{true, "powersave", "AC", "power-saver", "ac_power_saver", "AC · Power Saver", false},
		{false, "schedutil", "Battery", "balanced", "battery_balanced", "Battery · Balanced", false},
	}
	for _, tc := range cases {
		info := BuildPowerInfo(tc.ac, 74, "Charging", tc.profile, "performance")
		if info.Source != tc.wantSrc || info.Profile != tc.wantProf || info.ModeKey != tc.wantKey || info.ModeLabel != tc.wantLabel || info.OptimalForLLM != tc.wantOpt {
			t.Fatalf("BuildPowerInfo(%v, %q) = %+v, want src=%s prof=%s key=%s label=%s opt=%v",
				tc.ac, tc.profile, info, tc.wantSrc, tc.wantProf, tc.wantKey, tc.wantLabel, tc.wantOpt)
		}
	}
}

func TestQueryPowerFromPaths_SysfsAndFallbacks(t *testing.T) {
	tmp := t.TempDir()
	psDir := filepath.Join(tmp, "power_supply")
	acDir := filepath.Join(psDir, "AC")
	batDir := filepath.Join(psDir, "BAT0")
	if err := os.MkdirAll(acDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(batDir, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(acDir, "type"), []byte("Mains\n"), 0o644)
	_ = os.WriteFile(filepath.Join(acDir, "online"), []byte("0\n"), 0o644)
	_ = os.WriteFile(filepath.Join(batDir, "type"), []byte("Battery\n"), 0o644)
	_ = os.WriteFile(filepath.Join(batDir, "capacity"), []byte("42\n"), 0o644)
	_ = os.WriteFile(filepath.Join(batDir, "status"), []byte("Discharging\n"), 0o644)

	acpiFile := filepath.Join(tmp, "platform_profile")
	govFile := filepath.Join(tmp, "scaling_governor")
	_ = os.WriteFile(acpiFile, []byte("balanced\n"), 0o644)
	_ = os.WriteFile(govFile, []byte("powersave\n"), 0o644)

	// Uses ACPI platform_profile when powerprofilesctl override is empty
	info := QueryPowerFromPaths(psDir, acpiFile, govFile, "")
	if info.ACOnline || info.Source != "Battery" || info.BatteryPct != 42 || info.BatteryStatus != "Discharging" {
		t.Fatalf("unexpected battery sysfs read: %+v", info)
	}
	if info.ModeKey != "battery_balanced" || info.Governor != "powersave" {
		t.Fatalf("expected battery_balanced with powersave governor, got %+v", info)
	}

	// Uses governor fallback if ACPI platform_profile missing
	_ = os.Remove(acpiFile)
	_ = os.WriteFile(filepath.Join(acDir, "online"), []byte("1\n"), 0o644)
	_ = os.WriteFile(filepath.Join(batDir, "status"), []byte("Charging\n"), 0o644)
	info2 := QueryPowerFromPaths(psDir, acpiFile, govFile, "")
	if !info2.ACOnline || info2.ModeKey != "ac_power_saver" {
		t.Fatalf("expected ac_power_saver via governor fallback, got %+v", info2)
	}
}
