package hardware

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// PowerInfo holds live AC/Battery state, active OS power profile, and the 6-mode matrix key.
type PowerInfo struct {
	Source        string `json:"source"`
	ACOnline      bool   `json:"ac_online"`
	BatteryPct    int    `json:"battery_pct"`
	BatteryStatus string `json:"battery_status,omitempty"`
	Profile       string `json:"profile"`
	ModeKey       string `json:"mode_key"`
	ModeLabel     string `json:"mode_label"`
	Governor      string `json:"governor,omitempty"`
	OptimalForLLM bool   `json:"optimal_for_llm"`
}

// NormalizeProfile maps platform_profile, powerprofilesctl, or cpufreq governor strings
// strictly into "performance", "balanced", or "power-saver".
func NormalizeProfile(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "performance":
		return "performance"
	case "power-saver", "powersave", "low-power", "quiet":
		return "power-saver"
	default:
		return "balanced"
	}
}

// ResolvePowerMode maps (acOnline, profile) to one of the 6 canonical mode keys and labels.
func ResolvePowerMode(acOnline bool, rawProfile string) (source, profile, modeKey, modeLabel string) {
	profile = NormalizeProfile(rawProfile)
	if acOnline {
		source = "AC"
		switch profile {
		case "performance":
			return source, profile, "ac_performance", "AC · Performance"
		case "power-saver":
			return source, profile, "ac_power_saver", "AC · Power Saver"
		default:
			return source, profile, "ac_balanced", "AC · Balanced"
		}
	}
	source = "Battery"
	switch profile {
	case "performance":
		return source, profile, "battery_performance", "Battery · Performance"
	case "power-saver":
		return source, profile, "battery_power_saver", "Battery · Power Saver"
	default:
		return source, profile, "battery_balanced", "Battery · Balanced"
	}
}

// BuildPowerInfo constructs a normalized PowerInfo from raw hardware readings.
func BuildPowerInfo(acOnline bool, batteryPct int, batteryStatus, rawProfile, governor string) PowerInfo {
	source, profile, modeKey, modeLabel := ResolvePowerMode(acOnline, rawProfile)
	return PowerInfo{
		Source:        source,
		ACOnline:      acOnline,
		BatteryPct:    batteryPct,
		BatteryStatus: strings.TrimSpace(batteryStatus),
		Profile:       profile,
		ModeKey:       modeKey,
		ModeLabel:     modeLabel,
		Governor:      strings.TrimSpace(governor),
		OptimalForLLM: modeKey == "ac_performance",
	}
}

// QueryPower detects live AC/Battery state and active OS power profile on Linux.
func QueryPower() PowerInfo {
	rawProfile := queryPowerProfilesCtl()
	return QueryPowerFromPaths(
		"/sys/class/power_supply",
		"/sys/firmware/acpi/platform_profile",
		"/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor",
		rawProfile,
	)
}

func queryPowerProfilesCtl() string {
	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()
	out, err := exec.CommandContext(ctx, "powerprofilesctl", "get").Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

// QueryPowerFromPaths reads power supply sysfs, ACPI platform_profile, and cpufreq governor.
func QueryPowerFromPaths(powerSupplyDir, acpiProfilePath, governorPath, profileOverride string) PowerInfo {
	acOnline := false
	foundMains := false
	batteryPct := -1
	batteryStatus := ""

	if entries, err := os.ReadDir(powerSupplyDir); err == nil {
		for _, e := range entries {
			base := filepath.Join(powerSupplyDir, e.Name())
			typBytes, err := os.ReadFile(filepath.Join(base, "type"))
			if err != nil {
				continue
			}
			typ := strings.TrimSpace(string(typBytes))
			switch typ {
			case "Mains":
				foundMains = true
				if ob, err := os.ReadFile(filepath.Join(base, "online")); err == nil {
					if strings.TrimSpace(string(ob)) == "1" {
						acOnline = true
					}
				}
			case "Battery":
				if batteryPct < 0 {
					if cb, err := os.ReadFile(filepath.Join(base, "capacity")); err == nil {
						if v, err := strconv.Atoi(strings.TrimSpace(string(cb))); err == nil {
							if v < 0 {
								v = 0
							}
							if v > 100 {
								v = 100
							}
							batteryPct = v
						}
					}
				}
				if batteryStatus == "" {
					if sb, err := os.ReadFile(filepath.Join(base, "status")); err == nil {
						batteryStatus = strings.TrimSpace(string(sb))
					}
				}
			}
		}
	}

	if !foundMains {
		acOnline = !strings.EqualFold(batteryStatus, "Discharging")
	}

	governor := ""
	if gb, err := os.ReadFile(governorPath); err == nil {
		governor = strings.TrimSpace(string(gb))
	}

	rawProfile := strings.TrimSpace(profileOverride)
	if rawProfile == "" {
		if pb, err := os.ReadFile(acpiProfilePath); err == nil {
			rawProfile = strings.TrimSpace(string(pb))
		}
	}
	if rawProfile == "" {
		rawProfile = governor
	}

	return BuildPowerInfo(acOnline, batteryPct, batteryStatus, rawProfile, governor)
}
