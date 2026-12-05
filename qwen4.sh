#!/usr/bin/env bash
# Qwen4-35B-A3B (unsloth/Qwen4-35B-A3B-GGUF, UD-IQ3_XXS) fixed 65K production launcher & benchmark suite
# Target: Ubuntu 26.04 | RTX 5050 Laptop (8 GiB GDDR7, sm_120) | Ryzen 7 260 (8C/16T Zen 4) | 22-24 GiB RAM + NVMe SSD
#
# Usage:
#   ./qwen4.sh install                  # Install deps & build mainline llama.cpp (sm_120 + Zen 4 AVX-512)
#   ./qwen4.sh download                 # Download Qwen4-35B-A3B UD-IQ3_XXS (~28.7 GB, Engram stays on SSD via mmap)
#   ./qwen4.sh download-vision          # Download mmproj-BF16.gguf (903 MB) for 0-VRAM CPU vision
#   ./qwen4.sh probe                    # Full system checkup, generate models.ini & print resolved command
#   ./qwen4.sh run                      # Launch 4-model WebUI on 127.0.0.1:4026 (Qwen 4 - 35B default, others on-demand)
#   ./qwen4.sh run-single               # Launch single-model Qwen 4 - 35B directly (no router)
#   ./qwen4.sh bench                    # Run 5-rep llama-bench (logs JSON)
#   ./qwen4.sh api-bench                # Run 1 warm-up + 5 measured streaming /v1/chat/completions runs (logs CSV)
#   ./qwen4.sh watch                    # Live monitor during a real session (decode tps vs RAM/page-cache/throttle); Ctrl-C prints summary
#   ./qwen4.sh probe-thinking           # Verify the per-request thinking-off payload on the live server (once)
#   ./qwen4.sh quality-bench            # Coding-task pass-rate + zeros/semicolons canary + tps, appended to quality_results.csv
#   ./qwen4.sh {health|metrics|telemetry|syscheck}
set -Eeuo pipefail

# ---------- paths ----------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${QWEN4_LLAMA_ROOT:-$HOME/llama.cpp-qwen4}"
BUILD="${QWEN4_LLAMA_BUILD:-$ROOT/build}"
BIN="${QWEN4_BIN:-$BUILD/bin/llama-server}"
BENCH="${QWEN4_BENCH:-$(dirname "$BIN")/llama-bench}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-UD-IQ3_XXS}"
MODELS_GUFF_DIR="${MODELS_GUFF_DIR:-$HOME/models/models-guff}"
GUARD_PY="${GUARD_PY:-$SCRIPT_DIR/qwen4_guard.py}"
MODEL="${MODEL:-}"
MODEL_NAME="${MODEL_NAME:-Qwen 4 - 35B}"
BENCH_LOG_DIR="${BENCH_LOG_DIR:-$HOME/.cache/qwen4-bench}"
ROUTER_DIR="${ROUTER_DIR:-$HOME/.cache/qwen4-router}"
PRESET_FILE="${PRESET_FILE:-$ROUTER_DIR/models.ini}"
ROUTER_AUTOLOAD="${ROUTER_AUTOLOAD:-1}"         # 1 = auto-load on /v1/chat/completions (0 at startup via load-on-startup=false); 0 = --no-models-autoload

# ---------- server (local-only on isolated port 4026) ----------
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-4026}"
GUARD="${GUARD:-1}"
GUARD_PORT="${GUARD_PORT:-4026}"
UPSTREAM_PORT="${UPSTREAM_PORT:-4027}"
GUARD_COMPACT_AT="${GUARD_COMPACT_AT:-42000}"
GUARD_LOG="${GUARD_LOG:-$BENCH_LOG_DIR/guard.log}"
API_KEY="${QWEN4_API_KEY:-}"
PARALLEL="${PARALLEL:-1}"
TIMEOUT="${TIMEOUT:-600}"
LOG_FILE="${LOG_FILE:-}"
METRICS="${METRICS:-1}"
SLOTS="${SLOTS:-1}"
TELEMETRY_INTERVAL="${TELEMETRY_INTERVAL:-0}"
CLEAR_SWAP="${CLEAR_SWAP:-0}"                   # 1 = sudo swapoff -a && sudo swapon -a if SwapUsed>4096 & MemAvail>12288

# ---------- fixed 65K production setup (GPU / MoE / SSD Engram) ----------
# IMPORTANT: Keep mmap ON (never --no-mmap or --mlock) so Qwen4's 20B Engram table stays on NVMe SSD!
CTX="${CTX:-65000}"
THREADS="${THREADS:-6}"
THREADS_BATCH="${THREADS_BATCH:-12}"
BATCH="${BATCH:-2048}"
UBATCH="${UBATCH:-512}"
KV_TYPE_K="${KV_TYPE_K:-q8_0}"
KV_TYPE_V="${KV_TYPE_V:-q4_0}"
KV_UNIFIED="${KV_UNIFIED:-1}"
CTX_CHECKPOINTS="${CTX_CHECKPOINTS:-16}"

NGL="${NGL:-99}"
CPU_MOE="${CPU_MOE:-1}"
N_CPU_MOE="${N_CPU_MOE:-}"
MOE_CACHE_MIB="${MOE_CACHE_MIB:-3450}"          # Tuned by moe-cache-tune.py + 4K sweep (auto-clamped >=220 MiB free)
MOE_CACHE_CPU_SHARE="${MOE_CACHE_CPU_SHARE:-0.95}" # Compute cold MoE cache misses on Zen 4 AVX-512 (avoids 4 GiB/s PCIe stall)
LAZY_ENGRAM="${LAZY_ENGRAM:-1}"                 # 1 = --load-mode mmap --lazy-mode on
ENGRAM_CPU="${ENGRAM_CPU:-1}"                   # 1 = merge per_layer_token_embd=CPU into -ot
OVERRIDE_TENSOR="${OVERRIDE_TENSOR:-}"          # Optional extra -ot rules

CACHE_PROMPT="${CACHE_PROMPT:-1}"
CACHE_REUSE="${CACHE_REUSE:-256}"
CACHE_RAM_MIB="${CACHE_RAM_MIB:-1536}"
CONT_BATCHING="${CONT_BATCHING:-1}"
OP_OFFLOAD="${OP_OFFLOAD:-1}"
MTP_ENABLE="${MTP_ENABLE:-0}"
SPEC_TYPE="${SPEC_TYPE:-}"
MTP_N_MAX="${MTP_N_MAX:-1}"

PRIO="${PRIO:-0}"
PRIO_BATCH="${PRIO_BATCH:-0}"
POLL="${POLL:-100}"
CPU_RANGE="${CPU_RANGE:-}"
CPU_MASK="${CPU_MASK:-auto}"
CPU_RANGE_BATCH="${CPU_RANGE_BATCH:-}"
CPU_MASK_BATCH="${CPU_MASK_BATCH:-0xFFFF}"
CPU_STRICT="${CPU_STRICT:-1}"
CPU_STRICT_BATCH="${CPU_STRICT_BATCH:-}"

# ---------- 0-VRAM Vision ----------
VISION="${VISION:-1}"                           # 1 = load mmproj-BF16.gguf on CPU (--no-mmproj-offload)
MMPROJ="${MMPROJ:-}"                            # Explicit path to mmproj GGUF
MMPROJ_OFFLOAD="${MMPROJ_OFFLOAD:-0}"           # 0 = --no-mmproj-offload (0 MiB VRAM cost)
INCLUDE_VISION="${INCLUDE_VISION:-0}"           # 1 = also download mmproj-BF16.gguf during 'download'

# ---------- 3-bit quality-hardened sampling ----------
TEMP="${TEMP:-0.6}"
if [[ ! "$TEMP" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then echo "WARN: ignoring non-numeric TEMP='$TEMP' (generic env var); using 0.6. Set QWEN4_TEMP to override." >&2; TEMP="${QWEN4_TEMP:-0.6}"; fi
MIN_P="${MIN_P:-0.05}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"
DRY_MULTIPLIER="${DRY_MULTIPLIER:-0.0}"
DRY_BASE="${DRY_BASE:-1.75}"
DRY_ALLOWED_LENGTH="${DRY_ALLOWED_LENGTH:-2}"
DRY_PENALTY_LAST_N="${DRY_PENALTY_LAST_N:-4096}"
REPEAT_PENALTY="${REPEAT_PENALTY:-1.0}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-0.0}"
SEED="${SEED:--1}"
N_PREDICT="${N_PREDICT:-24576}"                               # must exceed REASONING_BUDGET by a wide margin so the answer/tool call still fits
REASONING="${REASONING:-}"
REASONING_FORMAT="${REASONING_FORMAT:-auto}"
REASONING_BUDGET="${REASONING_BUDGET:-8196}"                 # thinking-token cap per turn (-1 = unlimited, 0 = thinking off)
REASONING_BUDGET_MESSAGE="${REASONING_BUDGET_MESSAGE:-}"      # optional text injected before </think> when the budget is hit (A/B it; empty = plain cutoff)
CHAT_KWARGS="${CHAT_KWARGS:-}"

# ---------- build options ----------
BUILD_JOBS="${BUILD_JOBS:-$(nproc 2>/dev/null || echo 8)}"
CUDA_ARCH="${CUDA_ARCH:-native}"
CUDA_FA_ALL_QUANTS="${CUDA_FA_ALL_QUANTS:-ON}"

log()  { printf '\n\033[1;36m[qwen4]\033[0m %s\n' "$*" >&2; }
info() { printf '\033[0;32mINFO:\033[0m %s\n' "$*" >&2; }
warn() { printf '\033[1;33mWARN:\033[0m %s\n' "$*" >&2; }
die()  { printf '\n\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }
ctx_label() { echo "$(( (CTX + 500) / 1000 ))K"; }   # 65000 -> 65K (runtime labels follow $CTX)

need_ubuntu() { command -v apt-get >/dev/null || die "Ubuntu/Debian required (apt-get missing)."; }

resolve_model() {
  if [[ -n "$MODEL" ]]; then
    [[ -f "$MODEL" ]] || die "GGUF not found: $MODEL"
    return 0
  fi
  [[ -d "$MODEL_DIR" ]] || die "MODEL not set and MODEL_DIR not found: $MODEL_DIR (run: $0 download)"
  local sharded all_ggufs count
  sharded="$(find "$MODEL_DIR" -maxdepth 2 -type f -name '*-00001-of-*.gguf' ! -iname '*mmproj*' | sort | head -n1 || true)"
  if [[ -n "$sharded" ]]; then
    MODEL="$sharded"
    return 0
  fi
  all_ggufs="$(find "$MODEL_DIR" -maxdepth 2 -type f -name '*.gguf' ! -iname '*mmproj*' | sort || true)"
  [[ -n "$all_ggufs" ]] || die "No .gguf found in $MODEL_DIR (run: $0 download)"
  count="$(printf '%s\n' "$all_ggufs" | wc -l | tr -d ' ')"
  (( count == 1 )) || die "Multiple GGUF files in $MODEL_DIR and no *-00001-of-*.gguf shard; set MODEL= explicitly."
  MODEL="$all_ggufs"
}

resolve_mmproj() {
  if [[ -n "$MMPROJ" ]]; then
    [[ -f "$MMPROJ" ]] || die "mmproj GGUF not found: $MMPROJ"
    return 0
  fi
  if [[ "$VISION" == "1" ]]; then
    if [[ -f "$MODEL_DIR/mmproj-BF16.gguf" ]]; then
      MMPROJ="$MODEL_DIR/mmproj-BF16.gguf"
    else
      local found_mm
      found_mm="$(find "$MODEL_DIR" -maxdepth 2 -type f -iname '*mmproj*.gguf' | sort | head -n1 || true)"
      if [[ -n "$found_mm" ]]; then
        MMPROJ="$found_mm"
      else
        warn "VISION=1 but no mmproj*.gguf found in $MODEL_DIR (0-VRAM vision disabled; run '$0 download-vision' to enable)"
      fi
    fi
  fi
}

check_bin() {
  [[ -x "$BIN" ]] || die "llama-server not found or not executable: $BIN (run: $0 install)"
}

check_gpu() {
  command -v nvidia-smi >/dev/null || die "nvidia-smi missing. Install NVIDIA drivers first."
  nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version,temperature.gpu,power.draw --format=csv,noheader | head -n1
}

# ---------- hardened capability probe ----------
HELP_TXT=""
FLAG_TOKENS=""

load_help() {
  if [[ -z "$HELP_TXT" ]]; then
    check_bin
    HELP_TXT="$("$BIN" --help 2>&1 || true)"
    FLAG_TOKENS="$(printf '%s\n' "$HELP_TXT" | awk '
      /^[[:space:]]*--?[A-Za-z0-9]/ {
        line = $0
        sub(/^[[:space:]]+/, "", line)
        gsub(/,[[:space:]]+/, ",", line)
        split(line, cols, /[[:space:]]{2,}/)
        n = split(cols[1], toks, /[,[:space:]=]+/)
        for (i = 1; i <= n; i++) {
          if (toks[i] ~ /^--?[A-Za-z0-9][A-Za-z0-9_-]*$/) print toks[i]
        }
      }
    ' | sort -u)"
  fi
}

has_flag() { load_help; grep -qxF -- "$1" <<<"$FLAG_TOKENS"; }
fa_takes_value() { load_help; grep -qE '^[[:space:]]*(-fa,?[[:space:]]+)?--flash-attn[[:space:]]+[<[(a-z|]' <<<"$HELP_TXT"; }

ARGS=()
SKIPPED=()
TIER1_MISSING=()
TIER2_MISSING=()
add()             { local f=$1; shift; if has_flag "$f"; then ARGS+=("$f" "$@"); else TIER2_MISSING+=("$f"); SKIPPED+=("$f"); fi; }
add_switch()      { local f=$1; if has_flag "$f"; then ARGS+=("$f"); else TIER2_MISSING+=("$f"); SKIPPED+=("$f"); fi; }
add_crit()        { local f=$1; shift; if has_flag "$f"; then ARGS+=("$f" "$@"); else TIER1_MISSING+=("$f"); fi; }
add_crit_switch() { local f=$1; if has_flag "$f"; then ARGS+=("$f"); else TIER1_MISSING+=("$f"); fi; }
must()            { add_crit "$@"; }

enforce_contract() {
  if ((${#TIER1_MISSING[@]})); then
    if [[ "${ALLOW_DEGRADED:-0}" == "1" ]]; then
      warn "ALLOW_DEGRADED=1: topology-critical flags absent: ${TIER1_MISSING[*]}"
    else
      die "Topology-critical flags absent from this binary: ${TIER1_MISSING[*]}. Refusing to launch a silently different configuration. Rebuild or set ALLOW_DEGRADED=1."
    fi
  fi
  if ((${#TIER2_MISSING[@]})); then
    warn "PERFORMANCE-CRITICAL flags absent: ${TIER2_MISSING[*]} — expect major throughput loss."
    mkdir -p "$BENCH_LOG_DIR"
    printf '%s\n' "${TIER2_MISSING[@]}" > "$BENCH_LOG_DIR/degraded_$(date +%s).txt"
  fi
}

kv_bpp_x10() {
  case "$1" in
    f16|bf16)  echo 20 ;;
    q8_0)      echo 11 ;;
    q5_0|q5_1) echo 7 ;;
    q4_0|q4_1) echo 6 ;;
    iq4_nl)    echo 5 ;;
    *)         die "Unknown KV cache type: $1" ;;
  esac
}

# Calibrated KV + DeltaNet state estimate for Qwen4-35B-A3B (10 sparse-attn layers + 30 O(1) DeltaNet layers)
estimate_kv_mib() {
  local ctx="$1" tk="$2" tv="$3"
  local bk bv
  bk="$(kv_bpp_x10 "$tk")"
  bv="$(kv_bpp_x10 "$tv")"
  echo $(( (ctx * (bk + bv) * 5) / 10000 + 160 ))
}

gen_cpu_mask() {
  python3 - "$1" "${2:-1}" <<'PY'
import sys, glob, re, collections, subprocess
want, reserve = max(1, int(sys.argv[1])), max(0, int(sys.argv[2]))

# Primary: parse `lscpu -e=CPU,CORE` for physical primary thread per core
try:
    out = subprocess.check_output(['lscpu', '-e=CPU,CORE'], text=True, stderr=subprocess.DEVNULL)
    core_to_cpu = {}
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            cpu, core = int(parts[0]), int(parts[1])
            if core not in core_to_cpu or cpu < core_to_cpu[core]:
                core_to_cpu[core] = cpu
    if core_to_cpu:
        phys = [core_to_cpu[k] for k in sorted(core_to_cpu)]
        sel = phys[:max(1, len(phys) - reserve)][:want]
        print(hex(sum(1 << c for c in sel)), ','.join(map(str, sel)))
        sys.exit(0)
except Exception:
    pass

# Secondary: sysfs topology + L3 cache grouping
try:
    cores = {}
    for p in sorted(glob.glob('/sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list')):
        cpu = int(re.search(r'/cpu(\d+)/', p).group(1))
        sib = open(p).read().strip()
        first = int(sib.replace('-', ',').split(',')[0])
        l3 = ''
        for c in glob.glob(f'/sys/devices/system/cpu/cpu{cpu}/cache/index*/shared_cpu_list'):
            if open(c.replace('shared_cpu_list', 'level')).read().strip() == '3':
                l3 = open(c).read().strip()
        cores.setdefault((l3, first), []).append(cpu)
    if cores:
        groups = collections.defaultdict(list)
        for (l3, first), cpus in cores.items():
            groups[l3].append((first, min(cpus)))
        best = max(groups.values(), key=len)
        best.sort()
        sel = [c for _, c in best[:max(1, len(best) - reserve)][:want]]
        print(hex(sum(1 << c for c in sel)), ','.join(map(str, sel)))
        sys.exit(0)
except Exception:
    pass

# Safe fallback: first `want` logical CPUs
sel = list(range(want))
print(hex(sum(1 << c for c in sel)), ','.join(map(str, sel)))
PY
}

plan_vram() {
  local free_mib="$1"
  local planner="$HOME/bin/gguf_plan.py"
  [[ -f "$planner" ]] || return 0
  command -v python3 >/dev/null || return 0
  local plan
  plan="$(python3 "$planner" "$MODEL" --ctx "$CTX" --ctk "$KV_TYPE_K" --ctv "$KV_TYPE_V" 2>/dev/null || true)"
  [[ -n "$plan" ]] || return 0
  eval "$(python3 - "$plan" "$free_mib" "$BENCH_LOG_DIR/compute_buffer_mib" <<'PY'
import json, os, sys
p = json.loads(sys.argv[1])
free_mib = float(sys.argv[2])
cb_path = sys.argv[3]
compute = float(open(cb_path).read().strip()) if os.path.exists(cb_path) else 700.0
headroom = 320.0
kv = float(p['kv_total_MiB'])
dense = float(p['other_MiB']) + float(p['shared_experts_MiB'])
per = max(float(p['routed_expert_MiB_per_layer']), 1e-9)
nl = int(p['n_layer'])
gpu_exp = max(0, int((free_mib - kv - compute - headroom - dense) // per))
n_cpu_moe = max(0, min(nl, nl - gpu_exp))
print(f"PLANNED_KV_MIB={kv:.1f}")
print(f"PLANNED_COMPUTE_MIB={compute:.0f}")
print(f"PLANNED_DENSE_MIB={dense:.1f}")
print(f"PLANNED_PER_LAYER_MIB={per:.1f}")
print(f"PLANNED_N_LAYER={nl}")
print(f"PLANNED_N_CPU_MOE={n_cpu_moe}")
PY
)"
  info "GGUF Plan: kv=${PLANNED_KV_MIB} MiB | compute=${PLANNED_COMPUTE_MIB} MiB | dense=${PLANNED_DENSE_MIB} MiB | expert/layer=${PLANNED_PER_LAYER_MIB} MiB -> fallback N_CPU_MOE=${PLANNED_N_CPU_MOE}/${PLANNED_N_LAYER}"
  if (( MOE_CACHE_MIB == 0 )) && [[ -z "$N_CPU_MOE" ]] && [[ "$CPU_MOE" != "1" ]]; then
    N_CPU_MOE="$PLANNED_N_CPU_MOE"
  fi
}

clamp_moe_cache_mib() {
  local free_mib="$1"
  local est_kv scratch_mib non_moe_mib max_allowed
  est_kv="$(estimate_kv_mib "$CTX" "$KV_TYPE_K" "$KV_TYPE_V")"
  scratch_mib=$(( UBATCH >= 512 ? 768 : 480 ))
  non_moe_mib=1850
  max_allowed=$(( free_mib - non_moe_mib - est_kv - scratch_mib - 320 ))
  if [[ "${MOE_CACHE_MIB,,}" == "auto" ]]; then
    (( max_allowed < 512 )) && die "Insufficient free VRAM (${free_mib} MiB; max_allowed=${max_allowed} MiB < 512 MiB)."
    MOE_CACHE_MIB="$max_allowed"
    (( MOE_CACHE_MIB > 4600 )) && MOE_CACHE_MIB=4600
    info "Auto-sized MOE_CACHE_MIB=${MOE_CACHE_MIB} MiB (free=${free_mib}, est_kv=${est_kv}, scratch=${scratch_mib}, headroom>=320)"
  elif (( MOE_CACHE_MIB > max_allowed && free_mib >= 4000 )); then
    (( max_allowed < 512 )) && die "Insufficient free VRAM (${free_mib} MiB; max_allowed=${max_allowed} MiB < 512 MiB)."
    local clamped="$max_allowed"
    warn "Clamping MOE_CACHE_MIB ${MOE_CACHE_MIB} -> ${clamped} MiB to preserve >= 320 MiB VRAM headroom (free=${free_mib}, est_kv=${est_kv})."
    MOE_CACHE_MIB="$clamped"
  fi
}

# ---------- safe cleanup & full system checkup ----------
is_protected_proc() {
  local name="${1,,}"
  [[ "$name" =~ (xorg|xwayland|gnome-shell|kwin|plasmashell|systemd|dbus) ]]
}

kill_pid_gracefully() {
  local pid="$1" label="$2"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 0
  (( pid == $$ || pid == PPID )) && return 0
  if ! kill -0 "$pid" 2>/dev/null; then
    return 0
  fi
  local comm=""
  comm="$(ps -p "$pid" -o comm= 2>/dev/null | xargs || true)"
  if is_protected_proc "$comm"; then
    warn "Skipping protected system/desktop process PID $pid ($comm)"
    return 0
  fi
  warn "Stopping $label (PID $pid, $comm)..."
  kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 12); do
    kill -0 "$pid" 2>/dev/null || return 0
    sleep 0.25
  done
  if kill -0 "$pid" 2>/dev/null; then
    warn "Force-killing $label (PID $pid, $comm)"
    kill -KILL "$pid" 2>/dev/null || true
    sleep 0.5
  fi
}

cleanup_heavy_procs() {
  local pids=() p pname mem_mib svc

  if command -v systemctl >/dev/null; then
    for svc in sage.service ollama.service vllm.service; do
      if systemctl --user is-active --quiet "$svc" 2>/dev/null; then
        warn "Stopping user service $svc to free GPU VRAM..."
        systemctl --user stop "$svc" 2>/dev/null || true
      fi
    done
  fi

  if command -v nvidia-smi >/dev/null; then
    while IFS=',' read -r p pname mem_mib; do
      p="$(echo "${p:-}" | tr -dc '0-9')"
      pname="$(echo "${pname:-}" | xargs)"
      mem_mib="$(echo "${mem_mib:-0}" | tr -dc '0-9')"
      [[ -n "$p" ]] || continue
      if is_protected_proc "$pname"; then
        continue
      fi
      if [[ "${pname,,}" =~ (llama-server|ollama|vllm) ]]; then
        kill_pid_gracefully "$p" "GPU inference process (${pname}, ${mem_mib} MiB)"
      elif (( ${mem_mib:-0} > 500 )) && [[ "${CONFIRM_KILL:-0}" == "1" ]]; then
        kill_pid_gracefully "$p" "GPU process (${pname}, ${mem_mib} MiB, CONFIRM_KILL=1)"
      fi
    done < <(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null || true)
  fi

  if command -v ss >/dev/null; then
    while read -r p; do
      [[ -n "$p" ]] && kill_pid_gracefully "$p" "port $PORT listener"
    done < <(ss -ltnp "sport = :$PORT" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u || true)
  fi

  # Fallback sweep for any lingering llama-server / ollama / vllm processes
  while read -r p; do
    [[ -n "$p" ]] && kill_pid_gracefully "$p" "inference daemon"
  done < <(pgrep -x 'llama-server|ollama|vllm' 2>/dev/null || true)
}

perf_tune() {
  local gov epp swappiness can_sudo=0
  sudo -n true 2>/dev/null && can_sudo=1

  gov="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo 'unknown')"
  epp="$(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference 2>/dev/null || echo 'unknown')"
  if [[ "$gov" != "performance" ]]; then
    if (( can_sudo == 1 )); then
      echo performance | sudo -n tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null 2>&1 || true
      gov="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo 'unknown')"
    else
      warn "CPU governor is '${gov}' (not 'performance'); run 'echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor'."
    fi
  fi
  if [[ "$epp" != "performance" && "$epp" != "unknown" ]]; then
    if (( can_sudo == 1 )); then
      echo performance | sudo -n tee /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference >/dev/null 2>&1 || true
      epp="$(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference 2>/dev/null || echo 'unknown')"
    else
      warn "amd-pstate EPP is '${epp}' (not 'performance'); run 'echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference'."
    fi
  fi

  if command -v systemctl >/dev/null && ! systemctl is-active --quiet nvidia-powerd 2>/dev/null; then
    warn "nvidia-powerd service is inactive; GPU Dynamic Boost power limit may be capped."
  fi

  swappiness="$(cat /proc/sys/vm/swappiness 2>/dev/null || echo 'unknown')"
  if [[ "$swappiness" != "10" && "$swappiness" != "unknown" ]]; then
    if (( can_sudo == 1 )); then
      sudo -n sysctl -q -w vm.swappiness=10 2>/dev/null || true
      swappiness="$(cat /proc/sys/vm/swappiness 2>/dev/null || echo 'unknown')"
    else
      info "vm.swappiness=${swappiness} (recommend 10 for mmap SSD Engram; run 'sudo sysctl -w vm.swappiness=10' to lower)."
    fi
  fi
  info "Perf state: governor=${gov} | EPP=${epp} | vm.swappiness=${swappiness} | nvidia-powerd=$(systemctl is-active nvidia-powerd 2>/dev/null || echo 'unknown')"
}

preflight() {
  local do_cleanup="${1:-0}"
  resolve_model
  resolve_mmproj
  check_bin

  log "Full System Checkup ($(ctx_label) Production Profile)"
  perf_tune
  local cpu_model cpu_threads mem_total_mib mem_avail_mib swap_total_mib swap_used_mib
  cpu_model="$(awk -F: '/model name/{print $2; exit}' /proc/cpuinfo | xargs)"
  cpu_threads="$(nproc 2>/dev/null || echo '?')"
  mem_total_mib=$(( $(awk '/MemTotal/{print $2}' /proc/meminfo) / 1024 ))
  mem_avail_mib=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1024 ))
  swap_total_mib=$(( $(awk '/SwapTotal/{print $2}' /proc/meminfo) / 1024 ))
  swap_used_mib=$(( ( $(awk '/SwapTotal/{print $2}' /proc/meminfo) - $(awk '/SwapFree/{print $2}' /proc/meminfo) ) / 1024 ))

  info "CPU: ${cpu_model} (${cpu_threads} threads)"
  info "Memory: MemTotal=${mem_total_mib} MiB | MemAvailable=${mem_avail_mib} MiB | SwapUsed=${swap_used_mib}/${swap_total_mib} MiB"
  info "GPU: $(check_gpu)"

  local model_size_h model_fs
  model_size_h="$(du -sh "$MODEL_DIR" 2>/dev/null | awk '{print $1}' || echo '?')"
  model_fs="$(df -T "$MODEL_DIR" 2>/dev/null | awk 'NR==2{print $1 " (" $2 ")"}' || echo 'unknown')"
  info "NVMe Model: $MODEL (dir size=${model_size_h}, fs=${model_fs})"
  [[ -n "$MMPROJ" ]] && info "Vision mmproj: $MMPROJ (offload=${MMPROJ_OFFLOAD})"

  local port_used=0
  if command -v ss >/dev/null; then
    port_used="$(ss -ltnH "sport = :$PORT" 2>/dev/null | wc -l | tr -d ' ')"
  fi
  info "Port ${HOST}:${PORT}: $( (( port_used == 0 )) && echo 'free' || echo "in use (${port_used} listener(s))" )"

  if (( do_cleanup == 1 )); then
    cleanup_heavy_procs
  fi

  local free_mib
  free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  mem_avail_mib=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1024 ))
  swap_used_mib=$(( ( $(awk '/SwapTotal/{print $2}' /proc/meminfo) - $(awk '/SwapFree/{print $2}' /proc/meminfo) ) / 1024 ))

  if (( swap_used_mib > 4096 )); then
    warn "SwapUsed is ${swap_used_mib} MiB (>4096 MiB); SSD Engram mmap + MoE paging may stall throughput."
    if [[ "$CLEAR_SWAP" == "1" ]]; then
      if (( mem_avail_mib > 12288 )); then
        if sudo -n true 2>/dev/null; then
          log "CLEAR_SWAP=1 and MemAvailable (${mem_avail_mib} MiB) > 12288 MiB: resetting swap..."
          sudo -n swapoff -a && sudo -n swapon -a
          swap_used_mib=$(( ( $(awk '/SwapTotal/{print $2}' /proc/meminfo) - $(awk '/SwapFree/{print $2}' /proc/meminfo) ) / 1024 ))
          info "Swap reset complete (SwapUsed=${swap_used_mib} MiB)"
        else
          warn "CLEAR_SWAP=1 skipped: 'sudo -n' failed (password required); run 'sudo swapoff -a && sudo swapon -a' manually in an interactive shell."
        fi
      else
        warn "Skipping CLEAR_SWAP=1 because MemAvailable (${mem_avail_mib} MiB) <= 12288 MiB."
      fi
    elif (( mem_avail_mib > 12288 )); then
      info "Hint: MemAvailable (${mem_avail_mib} MiB) > 12288 MiB — re-run with CLEAR_SWAP=1 to reclaim swap via 'sudo swapoff -a && sudo swapon -a'."
    fi
  elif (( mem_avail_mib < 14000 )); then
    warn "MemAvailable (${mem_avail_mib} MiB) is under 14 GiB; close heavy apps so SSD Engram mmap + MoE weights don't swap."
  fi

  if (( free_mib < 6500 )); then
    if (( do_cleanup == 1 )); then
      die "Free VRAM (${free_mib} MiB) is still below 6500 MiB after cleanup; check 'nvidia-smi' and close GPU apps."
    else
      warn "Free VRAM (${free_mib} MiB) is below 6500 MiB (another GPU process is running; 'run' will auto-clean it)."
    fi
  fi

  if (( do_cleanup == 1 )) && command -v ss >/dev/null; then
    port_used="$(ss -ltnH "sport = :$PORT" 2>/dev/null | wc -l | tr -d ' ')"
    (( port_used == 0 )) || die "Port $PORT is still in use after cleanup."
  fi

  if [[ "${CPU_MASK,,}" == "auto" ]] || [[ -z "$CPU_MASK" ]]; then
    local derived_mask derived_cpus
    read -r derived_mask derived_cpus <<<"$(gen_cpu_mask "$THREADS" 1)"
    CPU_MASK="$derived_mask"
    info "Derived physical-core mask: $CPU_MASK (cpus $derived_cpus)"
  fi

  plan_vram "$free_mib"
  clamp_moe_cache_mib "$free_mib"
  local est_kv
  est_kv="${PLANNED_KV_MIB:-$(estimate_kv_mib "$CTX" "$KV_TYPE_K" "$KV_TYPE_V")}"
  info "Resolved $(ctx_label) plan: CTX=${CTX} | KV=${KV_TYPE_K}/${KV_TYPE_V} (~${est_kv} MiB) | MOE_CACHE_MIB=${MOE_CACHE_MIB} (cpu_share=${MOE_CACHE_CPU_SHARE}) | VRAM free=${free_mib} MiB"
}

build_args() {
  ARGS=(); SKIPPED=(); TIER1_MISSING=(); TIER2_MISSING=()

  must --model "$MODEL"
  add --alias "$MODEL_NAME"
  must --host "$HOST"
  must --port "$PORT"
  must --ctx-size "$CTX"
  must --threads "$THREADS"
  must --threads-batch "$THREADS_BATCH"
  must --batch-size "$BATCH"
  must --ubatch-size "$UBATCH"
  must --cache-type-k "$KV_TYPE_K"
  must --cache-type-v "$KV_TYPE_V"
  must -ngl "$NGL"
  must --jinja
  must --parallel "$PARALLEL"

  if has_flag --flash-attn; then
    if fa_takes_value; then ARGS+=(--flash-attn on); else ARGS+=(--flash-attn); fi
  elif has_flag -fa; then
    ARGS+=(-fa)
  else
    die "llama-server lacks --flash-attn / -fa"
  fi

  if (( MOE_CACHE_MIB > 0 )); then
    [[ "$CPU_MOE" == "1" ]] && add_crit_switch --cpu-moe
    [[ -n "$N_CPU_MOE" ]] && add_crit --n-cpu-moe "$N_CPU_MOE"
    add --moe-cache-mib "$MOE_CACHE_MIB"
    if [[ "$MOE_CACHE_CPU_SHARE" != "0" && "$MOE_CACHE_CPU_SHARE" != "0.0" ]]; then
      add --moe-cache-cpu-share "$MOE_CACHE_CPU_SHARE"
    fi
  else
    [[ "$CPU_MOE" == "1" ]] && add_crit_switch --cpu-moe
    [[ -n "$N_CPU_MOE" ]] && add_crit --n-cpu-moe "$N_CPU_MOE"
  fi

  if [[ "$LAZY_ENGRAM" == "1" ]]; then
    add --load-mode mmap
    add --lazy-mode on
  fi

  local merged_ot="$OVERRIDE_TENSOR"
  if [[ "$ENGRAM_CPU" == "1" ]]; then
    if [[ -z "$merged_ot" ]]; then
      merged_ot="per_layer_token_embd=CPU"
    elif [[ ",$merged_ot," != *",per_layer_token_embd="* ]]; then
      merged_ot="${merged_ot},per_layer_token_embd=CPU"
    fi
  fi
  [[ -n "$merged_ot" ]] && add_crit -ot "$merged_ot"

  if [[ -n "$MMPROJ" ]]; then
    add --mmproj "$MMPROJ"
    [[ "$MMPROJ_OFFLOAD" == "0" ]] && add_switch --no-mmproj-offload
  else
    add_switch --no-mmproj
  fi

  if [[ -n "$SPEC_TYPE" ]]; then
    add --spec-type "$SPEC_TYPE"
    add --spec-draft-n-max "$MTP_N_MAX"
  elif [[ "$MTP_ENABLE" == "1" ]]; then
    add --spec-type draft-mtp
    add --spec-draft-n-max "$MTP_N_MAX"
  fi

  [[ -n "$CPU_RANGE" ]] && add --cpu-range "$CPU_RANGE"
  [[ -n "$CPU_MASK" ]] && add --cpu-mask "$CPU_MASK"
  [[ -n "$CPU_RANGE_BATCH" ]] && add --cpu-range-batch "$CPU_RANGE_BATCH"
  [[ -n "$CPU_MASK_BATCH" ]] && add --cpu-mask-batch "$CPU_MASK_BATCH"
  [[ -n "$CPU_STRICT" ]] && add --cpu-strict "$CPU_STRICT"
  [[ -n "$CPU_STRICT_BATCH" ]] && add --cpu-strict-batch "$CPU_STRICT_BATCH"
  [[ -n "$PRIO" && "$PRIO" != "0" ]] && add --prio "$PRIO"
  [[ -n "$PRIO_BATCH" && "$PRIO_BATCH" != "0" ]] && add --prio-batch "$PRIO_BATCH"
  [[ -n "$POLL" && "$POLL" != "50" ]] && add --poll "$POLL"
  [[ "$KV_UNIFIED" == "1" ]] && add_switch --kv-unified
  [[ "$OP_OFFLOAD" == "0" ]] && add_switch --no-op-offload

  add --temp "$TEMP"
  add --min-p "$MIN_P"
  add --top-p "$TOP_P"
  add --top-k "$TOP_K"
  add --repeat-penalty "$REPEAT_PENALTY"
  [[ "$PRESENCE_PENALTY" != "0" && "$PRESENCE_PENALTY" != "0.0" ]] && add --presence-penalty "$PRESENCE_PENALTY"
  if [[ "$DRY_MULTIPLIER" != "0" && "$DRY_MULTIPLIER" != "0.0" ]]; then
    add --dry-multiplier "$DRY_MULTIPLIER"
    add --dry-base "$DRY_BASE"
    add --dry-allowed-length "$DRY_ALLOWED_LENGTH"
    add --dry-penalty-last-n "$DRY_PENALTY_LAST_N"
  fi
  add --seed "$SEED"
  add -n "$N_PREDICT"

  [[ -n "$REASONING" ]] && add --reasoning "$REASONING"
  add --reasoning-format "$REASONING_FORMAT"
  add --reasoning-budget "$REASONING_BUDGET"
  [[ -n "$REASONING_BUDGET_MESSAGE" ]] && add --reasoning-budget-message "$REASONING_BUDGET_MESSAGE"
  [[ -n "$CHAT_KWARGS" ]] && add --chat-template-kwargs "$CHAT_KWARGS"

  add --timeout "$TIMEOUT"
  [[ "$CACHE_PROMPT" == "0" ]] && add_switch --no-cache-prompt || add_switch --cache-prompt
  add --cache-reuse "$CACHE_REUSE"
  add --cache-ram "$CACHE_RAM_MIB"
  (( CTX_CHECKPOINTS > 0 )) && add --ctx-checkpoints "$CTX_CHECKPOINTS"
  [[ "$CONT_BATCHING" == "0" ]] && add_switch --no-cont-batching
  [[ "$METRICS" == "1" ]] && add_switch --metrics
  [[ "$SLOTS" == "0" ]] && add_switch --no-slots
  [[ -n "$API_KEY" ]] && add --api-key "$API_KEY"
  [[ -n "$LOG_FILE" ]] && add --log-file "$LOG_FILE"

  enforce_contract
}

print_command() {
  local redacted=() a
  for a in "${ARGS[@]}"; do
    if [[ -n "$API_KEY" && "$a" == "$API_KEY" ]]; then redacted+=("***"); else redacted+=("$a"); fi
  done
  printf '%q ' "$BIN" "${redacted[@]}"; printf '\n'
}

# ---------- install / build / download ----------
install_and_build() {
  need_ubuntu
  log "Installing build dependencies"
  sudo apt-get update
  sudo apt-get install -y build-essential git cmake ninja-build ccache curl jq \
    libcurl4-openssl-dev libgomp1 pkg-config python3 python3-venv
  local nvcc_bin="${CUDACXX:-}" cuda_root=""
  if [[ -z "$nvcc_bin" ]]; then
    for cand in /usr/local/cuda-13.1/bin/nvcc /usr/local/cuda-13.*/bin/nvcc /usr/local/cuda-12.8/bin/nvcc /usr/local/cuda-12.9/bin/nvcc /usr/local/cuda/bin/nvcc; do
      if [[ -x "$cand" ]]; then nvcc_bin="$cand"; break; fi
    done
  fi
  [[ -z "$nvcc_bin" ]] && nvcc_bin="$(command -v nvcc 2>/dev/null || true)"
  [[ -x "$nvcc_bin" ]] || die "CUDA Toolkit/nvcc missing (CUDA >= 12.8 required for Blackwell sm_120; CUDA >= 12.0 for Ampere/Ada)."

  cuda_root="$(dirname "$(dirname "$nvcc_bin")")"
  export PATH="${cuda_root}/bin:${PATH}"
  export CUDACXX="$nvcc_bin"
  info "Using nvcc: $nvcc_bin ($("$nvcc_bin" --version | tail -n 1))"

  if [[ -d "$ROOT/.git" ]]; then
    log "Updating mainline llama.cpp at $ROOT"
    git -C "$ROOT" fetch --prune origin
    git -C "$ROOT" checkout master
    git -C "$ROOT" pull --ff-only origin master
  else
    log "Cloning mainline llama.cpp into $ROOT"
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$ROOT"
  fi

  if [[ -f "$BUILD/CMakeCache.txt" ]] && ! grep -qF "CMAKE_CUDA_COMPILER:FILEPATH=$nvcc_bin" "$BUILD/CMakeCache.txt"; then
    warn "Clearing stale CMake build dir ($BUILD) to switch CUDA compiler to $nvcc_bin"
    rm -rf "$BUILD"
  fi

  log "Configuring CUDA Release build (arch=${CUDA_ARCH}, native CPU, FA_ALL_QUANTS=${CUDA_FA_ALL_QUANTS})"
  cmake -S "$ROOT" -B "$BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="$nvcc_bin" \
    -DCUDAToolkit_ROOT="$cuda_root" \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DGGML_NATIVE=ON \
    -DGGML_CUDA=ON \
    -DGGML_CUDA_FA_ALL_QUANTS="$CUDA_FA_ALL_QUANTS" \
    -DGGML_OPENMP=ON
  log "Building llama-server, llama-bench, llama-cli with ${BUILD_JOBS} jobs"
  cmake --build "$BUILD" --config Release -j "$BUILD_JOBS" --target llama-server llama-bench llama-cli
  check_bin
  "$BIN" --version || true
}

download_vision() {
  command -v hf >/dev/null || die "'hf' CLI not found."
  mkdir -p "$MODEL_DIR"
  local free_gb
  free_gb="$(df -BG --output=avail "$MODEL_DIR" | tail -n1 | tr -dc '0-9')"
  info "Free disk space at $MODEL_DIR: ${free_gb} GB (need ~1 GB for mmproj-BF16.gguf)"
  (( free_gb >= 2 )) || die "Insufficient disk space (${free_gb} GB < 2 GB)."

  log "Downloading mmproj-BF16.gguf (903 MB) from unsloth/Qwen4-35B-A3B-GGUF -> $MODEL_DIR"
  hf download unsloth/Qwen4-35B-A3B-GGUF \
    --include "*mmproj-BF16.gguf*" \
    --local-dir "$MODEL_DIR"
  if [[ ! -f "$MODEL_DIR/mmproj-BF16.gguf" ]]; then
    local sub_mm
    sub_mm="$(find "$MODEL_DIR" -maxdepth 2 -type f -name 'mmproj-BF16.gguf' | head -n1 || true)"
    [[ -n "$sub_mm" ]] && ln -sf "$sub_mm" "$MODEL_DIR/mmproj-BF16.gguf"
  fi
  ls -lh "$MODEL_DIR"/*mmproj* 2>/dev/null || ls -lh "$MODEL_DIR"
}

download_model() {
  command -v hf >/dev/null || die "'hf' CLI not found."
  mkdir -p "$MODEL_DIR"
  local free_gb
  free_gb="$(df -BG --output=avail "$MODEL_DIR" | tail -n1 | tr -dc '0-9')"
  info "Free disk space at $MODEL_DIR: ${free_gb} GB (need ~30 GB for UD-IQ3_XXS)"
  (( free_gb >= 30 )) || die "Insufficient disk space (${free_gb} GB < 30 GB)."

  log "Downloading unsloth/Qwen4-35B-A3B-GGUF (UD-IQ3_XXS) -> $MODEL_DIR"
  hf download unsloth/Qwen4-35B-A3B-GGUF \
    --include "*UD-IQ3_XXS*" \
    --local-dir "$MODEL_DIR"
  [[ "$INCLUDE_VISION" == "1" ]] && download_vision
  ls -lh "$MODEL_DIR"
}

syscheck() {
  log "Hardware & llama.cpp summary"
  echo "CPU: $(awk -F: '/model name/{print $2; exit}' /proc/cpuinfo | xargs) ($(nproc) threads)"
  free -h
  check_gpu
  echo "CUDA: $(nvcc --version 2>/dev/null | tail -n 1 || echo 'not found')"
  echo "llama.cpp commit: $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo 'unknown')"
}

# ---------- run / monitor / benchmark ----------
SERVER_PID=""
TELEM_PID=""

cleanup_server() {
  trap - INT TERM EXIT
  [[ -n "${TELEM_PID:-}" ]] && kill "$TELEM_PID" 2>/dev/null || true
  if [[ -n "${GUARD_PID:-}" ]] && kill -0 "$GUARD_PID" 2>/dev/null; then
    kill -TERM "$GUARD_PID" 2>/dev/null || true
    for _ in $(seq 1 12); do kill -0 "$GUARD_PID" 2>/dev/null || break; sleep 0.2; done
    kill -0 "$GUARD_PID" 2>/dev/null && kill -KILL "$GUARD_PID" 2>/dev/null || true
  fi
  if [[ -n "${SERVER_PID:-}" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.25; done
    kill -0 "$SERVER_PID" 2>/dev/null && kill -KILL "$SERVER_PID" 2>/dev/null || true
  fi
}

wait_ready() {
  local i code
  for i in $(seq 1 240); do
    code="$(NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost" curl -s -o /dev/null -w '%{http_code}' "http://$HOST:$PORT/health" || true)"
    [[ "$code" == "200" ]] && return 0
    sleep 1
  done
  return 1
}

verify_runtime() {
  local slog="$1" off kv fa cbuf
  [[ -f "$slog" ]] || { warn "verify_runtime: log file missing ($slog)"; return 0; }
  off="$(grep -oE 'offloaded [0-9]+/[0-9]+ layers to GPU' "$slog" | tail -1 || true)"
  kv="$(grep -oE 'KV self size *= *[0-9.]+ MiB' "$slog" | tail -1 || true)"
  fa="$(grep -oiE 'flash_?attn *= *[0-9a-z]+' "$slog" | tail -1 || true)"
  printf 'ASSERT offload : %s\n' "${off:-UNVERIFIED}"
  printf 'ASSERT kv      : %s\n' "${kv:-UNVERIFIED}"
  printf 'ASSERT fa      : %s\n' "${fa:-UNVERIFIED}"
  grep -oE '(CUDA0|CPU|CPU_Mapped)[A-Za-z_ ]*(model|compute|KV) buffer size *= *[0-9.]+ MiB' "$slog" | tail -8 || true
  cbuf="$(grep -oE 'CUDA0 compute buffer size *= *[0-9.]+' "$slog" | tail -1 | grep -oE '[0-9.]+$' || true)"
  if [[ -n "$cbuf" ]]; then
    mkdir -p "$BENCH_LOG_DIR"
    awk -v v="$cbuf" 'BEGIN { printf "%d\n", v + 64 }' > "$BENCH_LOG_DIR/compute_buffer_mib"
    info "Cached measured compute buffer: ${cbuf} MiB (+64 -> $(cat "$BENCH_LOG_DIR/compute_buffer_mib") MiB)"
  fi
  [[ -n "$off" ]] && [[ "${off%%/*}" != "offloaded 0" ]] || warn "No layers offloaded — GPU path inactive or unverified."
}

run_server() {
  preflight 1
  mkdir -p "$BENCH_LOG_DIR"
  local server_log="${LOG_FILE:-$BENCH_LOG_DIR/server_single_$(date +%Y%m%d_%H%M%S).log}"
  LOG_FILE="$server_log"
  build_args
  log "Launching ${MODEL_NAME} (Production) on http://$HOST:$PORT (log: $server_log)"
  print_command >&2

  trap cleanup_server INT TERM EXIT
  "$BIN" "${ARGS[@]}" &
  SERVER_PID=$!
  if wait_ready; then
    verify_runtime "$server_log"
  else
    warn "Server did not become ready on /health within 240s; skipping runtime assertions."
  fi

  if (( TELEMETRY_INTERVAL > 0 )); then
    local tlog="$BENCH_LOG_DIR/telemetry_$(ctx_label)_$(date +%Y%m%d_%H%M%S).csv"
    (
      echo "timestamp,vram_used_mib,vram_free_mib,gpu_util_pct,mem_util_pct,gpu_temp_c,power_w,clocks_sm_mhz,throttle_reasons,ram_avail_mib,swap_used_mib,majflt_s" > "$tlog"
      prev_mf="$(awk '{print $12}' "/proc/$SERVER_PID/stat" 2>/dev/null || echo 0)"
      while kill -0 "$SERVER_PID" 2>/dev/null; do
        sleep "$TELEMETRY_INTERVAL"
        kill -0 "$SERVER_PID" 2>/dev/null || break
        ts="$(date -Iseconds)"
        gline="$(nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu,utilization.memory,temperature.gpu,power.draw,clocks.sm,clocks_throttle_reasons.active --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
        ram_av=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1024 ))
        swap_us=$(( ( $(awk '/SwapTotal/{print $2}' /proc/meminfo) - $(awk '/SwapFree/{print $2}' /proc/meminfo) ) / 1024 ))
        cur_mf="$(awk '{print $12}' "/proc/$SERVER_PID/stat" 2>/dev/null || echo "$prev_mf")"
        majflt_s=$(( (cur_mf - prev_mf) / TELEMETRY_INTERVAL ))
        prev_mf="$cur_mf"
        printf '%s,%s,%s,%s,%s\n' "$ts" "$gline" "$ram_av" "$swap_us" "$majflt_s" >> "$tlog"
      done
    ) &
    TELEM_PID=$!
  fi
  wait "$SERVER_PID"
}

# ---------- multi-model on-demand router ----------
write_small_preset_section() {
  local name="$1" gguf="$2" spec="${3:-}"
  cat >> "$PRESET_FILE" <<EOF

[$name]
load-on-startup = false
model = $gguf
n-gpu-layers = 99
load-mode = mmap
flash-attn = on
jinja = true
ctx-size = 102400
parallel = 1
cache-type-k = q4_0
cache-type-v = q4_0
kv-unified = true
ctx-checkpoints = 16
batch-size = 512
ubatch-size = 128
threads = 6
threads-batch = 8
cpu-strict = 1
poll = 100
cache-prompt = true
cache-reuse = 256
cache-ram = 1024
reasoning-format = auto
n-predict = -1
EOF
  if [[ -n "$CPU_MASK" ]]; then
    printf 'cpu-mask = %s\n' "$CPU_MASK" >> "$PRESET_FILE"
  fi
  if [[ -n "$spec" ]]; then
    printf 'spec-type = %s\n' "$spec" >> "$PRESET_FILE"
  fi
}

# Qwen 4 - 35B router preset, derived from the same env vars/conditions as build_args()
# (single-model mode), so CTX / KV / threads / checkpoints / cache-ram / sampling / thinking budget /
# spec env overrides also reach the router. MOE_CACHE_MIB is already VRAM-clamped by preflight().
write_qwen_preset_section() {
  local mm="$1" ot="$OVERRIDE_TENSOR"
  if [[ "$ENGRAM_CPU" == "1" ]]; then
    if [[ -z "$ot" ]]; then
      ot="per_layer_token_embd=CPU"
    elif [[ ",$ot," != *",per_layer_token_embd="* ]]; then
      ot="${ot},per_layer_token_embd=CPU"
    fi
  fi
  local L=()
  L+=("[Qwen 4 - 35B]" "load-on-startup = true" "model = $MODEL")
  if [[ -n "$mm" && -f "$mm" ]]; then
    L+=("mmproj = $mm")
    [[ "$MMPROJ_OFFLOAD" == "0" ]] && L+=("no-mmproj-offload = true")
  elif [[ -n "$mm" ]]; then
    warn "Vision mmproj not found: $mm (0-VRAM vision disabled; run '$0 download-vision' to enable)"
  fi
  L+=("n-gpu-layers = $NGL" "ctx-size = $CTX" "parallel = $PARALLEL" "flash-attn = on" "jinja = true"
      "cache-type-k = $KV_TYPE_K" "cache-type-v = $KV_TYPE_V")
  [[ "$KV_UNIFIED" == "1" ]] && L+=("kv-unified = true")
  (( CTX_CHECKPOINTS > 0 )) && L+=("ctx-checkpoints = $CTX_CHECKPOINTS")
  [[ "$CPU_MOE" == "1" ]] && L+=("cpu-moe = true")
  [[ -n "$N_CPU_MOE" ]] && L+=("n-cpu-moe = $N_CPU_MOE")
  if (( MOE_CACHE_MIB > 0 )); then
    L+=("moe-cache-mib = $MOE_CACHE_MIB")
    if [[ "$MOE_CACHE_CPU_SHARE" != "0" && "$MOE_CACHE_CPU_SHARE" != "0.0" ]]; then
      L+=("moe-cache-cpu-share = $MOE_CACHE_CPU_SHARE")
    fi
  fi
  if [[ "$LAZY_ENGRAM" == "1" ]]; then
    L+=("load-mode = mmap" "lazy-mode = on")
  fi
  [[ -n "$ot" ]] && L+=("override-tensor = $ot")
  L+=("batch-size = $BATCH" "ubatch-size = $UBATCH" "threads = $THREADS" "threads-batch = $THREADS_BATCH")
  [[ -n "$CPU_RANGE" ]] && L+=("cpu-range = $CPU_RANGE")
  [[ -n "$CPU_MASK" ]] && L+=("cpu-mask = $CPU_MASK")
  [[ -n "$CPU_RANGE_BATCH" ]] && L+=("cpu-range-batch = $CPU_RANGE_BATCH")
  [[ -n "$CPU_MASK_BATCH" ]] && L+=("cpu-mask-batch = $CPU_MASK_BATCH")
  [[ -n "$CPU_STRICT" ]] && L+=("cpu-strict = $CPU_STRICT")
  [[ -n "$CPU_STRICT_BATCH" ]] && L+=("cpu-strict-batch = $CPU_STRICT_BATCH")
  [[ -n "$PRIO" && "$PRIO" != "0" ]] && L+=("prio = $PRIO")
  [[ -n "$PRIO_BATCH" && "$PRIO_BATCH" != "0" ]] && L+=("prio-batch = $PRIO_BATCH")
  [[ -n "$POLL" && "$POLL" != "50" ]] && L+=("poll = $POLL")
  [[ "$OP_OFFLOAD" == "0" ]] && L+=("no-op-offload = true")
  if [[ "$CACHE_PROMPT" == "0" ]]; then L+=("cache-prompt = false"); else L+=("cache-prompt = true"); fi
  L+=("cache-reuse = $CACHE_REUSE" "cache-ram = $CACHE_RAM_MIB")
  [[ "$CONT_BATCHING" == "0" ]] && L+=("no-cont-batching = true")
  L+=("temp = $TEMP" "min-p = $MIN_P" "top-p = $TOP_P" "top-k = $TOP_K" "repeat-penalty = $REPEAT_PENALTY")
  [[ "$PRESENCE_PENALTY" != "0" && "$PRESENCE_PENALTY" != "0.0" ]] && L+=("presence-penalty = $PRESENCE_PENALTY")
  if [[ "$DRY_MULTIPLIER" != "0" && "$DRY_MULTIPLIER" != "0.0" ]]; then
    L+=("dry-multiplier = $DRY_MULTIPLIER" "dry-base = $DRY_BASE" "dry-allowed-length = $DRY_ALLOWED_LENGTH" "dry-penalty-last-n = $DRY_PENALTY_LAST_N")
  fi
  [[ "$SEED" != "-1" ]] && L+=("seed = $SEED")
  [[ -n "$REASONING" ]] && L+=("reasoning = $REASONING")
  L+=("reasoning-format = $REASONING_FORMAT" "reasoning-budget = $REASONING_BUDGET")
  [[ -n "$REASONING_BUDGET_MESSAGE" ]] && L+=("reasoning-budget-message = $REASONING_BUDGET_MESSAGE")
  [[ -n "$CHAT_KWARGS" ]] && L+=("chat-template-kwargs = $CHAT_KWARGS")
  L+=("n-predict = $N_PREDICT")
  if [[ -n "$SPEC_TYPE" ]]; then
    L+=("spec-type = $SPEC_TYPE" "spec-draft-n-max = $MTP_N_MAX")
  elif [[ "$MTP_ENABLE" == "1" ]]; then
    L+=("spec-type = draft-mtp" "spec-draft-n-max = $MTP_N_MAX")
  fi
  printf '%s\n' "${L[@]}" > "$PRESET_FILE"
}

generate_models_preset() {
  resolve_model
  local qwen_mmproj=""
  if [[ "$VISION" != "0" ]]; then
    if [[ -n "$MMPROJ" && -f "$MMPROJ" ]]; then
      qwen_mmproj="$MMPROJ"
    elif [[ -f "$MODEL_DIR/mmproj-BF16.gguf" ]]; then
      qwen_mmproj="$MODEL_DIR/mmproj-BF16.gguf"
    else
      local found_mm
      found_mm="$(find "$MODEL_DIR" -maxdepth 2 -type f -iname '*mmproj*.gguf' | sort | head -n1 || true)"
      if [[ -n "$found_mm" ]]; then
        qwen_mmproj="$found_mm"
      else
        warn "Qwen4 mmproj not found in $MODEL_DIR (0-VRAM vision disabled; run '$0 download-vision' to enable)"
      fi
    fi
  fi

  local spark_gguf="$MODELS_GUFF_DIR/Spark-X2.6-4B-Q8_0.gguf"
  local minicpm_gguf="$MODELS_GUFF_DIR/MiniCPM5-2B-F16.gguf"
  local lfm_gguf="$MODELS_GUFF_DIR/LFM3-1.7B-BF16.gguf"

  mkdir -p "$(dirname "$PRESET_FILE")"
  write_qwen_preset_section "$qwen_mmproj"
  local small_spec="${SMALL_SPEC_TYPE:-ngram-mod}"
  local extra_models=()
  if [[ -f "$spark_gguf" ]]; then
    write_small_preset_section "Spark X - 4B" "$spark_gguf" "${SPARK_SPEC_TYPE:-$small_spec}"
    extra_models+=("Spark X - 4B")
  fi
  if [[ -f "$minicpm_gguf" ]]; then
    write_small_preset_section "MiniCPM - 2B" "$minicpm_gguf" "${MINICPM_SPEC_TYPE:-$small_spec}"
    extra_models+=("MiniCPM - 2B")
  fi
  if [[ -f "$lfm_gguf" ]]; then
    write_small_preset_section "LFM 2.5 - 1.7B" "$lfm_gguf" "${LFM_SPEC_TYPE:-$small_spec}"
    extra_models+=("LFM 2.5 - 1.7B")
  fi
  if (( ${#extra_models[@]} > 0 )); then
    info "Generated router preset: $PRESET_FILE (default: Qwen 4 - 35B on startup; on-demand: ${extra_models[*]})"
  else
    info "Generated router preset: $PRESET_FILE (default: Qwen 4 - 35B on startup; no optional small models found in $MODELS_GUFF_DIR)"
  fi
}

build_router_args() {
  ARGS=(); SKIPPED=()
  must --host "$HOST"
  must --port "$PORT"
  must --models-preset "$PRESET_FILE"
  must --models-max 1
  if [[ "$ROUTER_AUTOLOAD" == "0" ]]; then
    add_switch --no-models-autoload
  else
    add_switch --models-autoload
  fi
  has_flag --models-preset-only && ARGS+=(--models-preset-only)
  [[ "$METRICS" == "1" ]] && add_switch --metrics
  add --timeout "$TIMEOUT"
  [[ -n "$API_KEY" ]] && add --api-key "$API_KEY"
  [[ -n "$LOG_FILE" ]] && add --log-file "$LOG_FILE"

  enforce_contract
}

router_probe() {
  preflight 0
  generate_models_preset
  build_router_args
  log "Resolved Router command (not launched)"
  print_command
}

router_server() {
  pkill -TERM -f 'qwen4_guard\.py' 2>/dev/null || true
  sleep 0.3
  preflight 1
  generate_models_preset

  if [[ "$GUARD" == "1" ]]; then
    local guard_script="$GUARD_PY"
    [[ -f "$guard_script" ]] || die "GUARD=1 but guard proxy not found: $guard_script"
    local saved_port="$PORT"
    PORT="$UPSTREAM_PORT"
    build_router_args
    PORT="$saved_port"

    log "Launching Multi-Model Router on http://$HOST:$UPSTREAM_PORT + Guard Proxy on http://$HOST:$PORT (compact_at=${GUARD_COMPACT_AT})"
    print_command >&2

    mkdir -p "$BENCH_LOG_DIR"
    trap cleanup_server INT TERM EXIT
    "$BIN" "${ARGS[@]}" &
    SERVER_PID=$!

    local i code ready=0
    for i in $(seq 1 240); do
      kill -0 "$SERVER_PID" 2>/dev/null || die "Upstream router exited during startup."
      code="$(NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost" curl -s -o /dev/null -w '%{http_code}' "http://$HOST:$UPSTREAM_PORT/health" || true)"
      if [[ "$code" == "200" ]]; then ready=1; break; fi
      sleep 1
    done
    (( ready == 1 )) || die "Upstream router on $HOST:$UPSTREAM_PORT did not become ready within 240s."

    python3 "$guard_script" --host "$HOST" --port "$PORT" --upstream-host "$HOST" --upstream-port "$UPSTREAM_PORT" --ctx "$CTX" --compact-at "$GUARD_COMPACT_AT" >> "$GUARD_LOG" 2>&1 &
    GUARD_PID=$!
    log "Guard proxy started (PID $GUARD_PID, log: $GUARD_LOG)"

    if (( TELEMETRY_INTERVAL > 0 )); then
      local tlog="$BENCH_LOG_DIR/telemetry_router_$(date +%Y%m%d_%H%M%S).csv"
      (
        echo "timestamp,vram_used_mib,vram_free_mib,gpu_util_pct,mem_util_pct,gpu_temp_c,power_w,clocks_sm_mhz,throttle_reasons,ram_avail_mib,swap_used_mib" > "$tlog"
        while kill -0 "$SERVER_PID" 2>/dev/null; do
          ts="$(date -Iseconds)"
          gline="$(nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu,utilization.memory,temperature.gpu,power.draw,clocks.sm,clocks_throttle_reasons.active --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
          ram_av=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1024 ))
          swap_us=$(( ( $(awk '/SwapTotal/{print $2}' /proc/meminfo) - $(awk '/SwapFree/{print $2}' /proc/meminfo) ) / 1024 ))
          printf '%s,%s,%s,%s\n' "$ts" "$gline" "$ram_av" "$swap_us" >> "$tlog"
          sleep "$TELEMETRY_INTERVAL"
        done
      ) &
      TELEM_PID=$!
    fi
    wait "$GUARD_PID"
    return 0
  fi

  build_router_args
  log "Launching Multi-Model Router (default: Qwen 4 - 35B, others on-demand, max 1 active) on http://$HOST:$PORT"
  print_command >&2

  if (( TELEMETRY_INTERVAL > 0 )); then
    trap cleanup_server INT TERM EXIT
    "$BIN" "${ARGS[@]}" &
    SERVER_PID=$!
    mkdir -p "$BENCH_LOG_DIR"
    local tlog="$BENCH_LOG_DIR/telemetry_router_$(date +%Y%m%d_%H%M%S).csv"
    (
      echo "timestamp,vram_used_mib,vram_free_mib,gpu_util_pct,mem_util_pct,gpu_temp_c,power_w,clocks_sm_mhz,throttle_reasons,ram_avail_mib,swap_used_mib" > "$tlog"
      while kill -0 "$SERVER_PID" 2>/dev/null; do
        local ts gline ram_av swap_us
        ts="$(date -Iseconds)"
        gline="$(nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu,utilization.memory,temperature.gpu,power.draw,clocks.sm,clocks_throttle_reasons.active --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
        ram_av=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1024 ))
        swap_us=$(( ( $(awk '/SwapTotal/{print $2}' /proc/meminfo) - $(awk '/SwapFree/{print $2}' /proc/meminfo) ) / 1024 ))
        printf '%s,%s,%s,%s\n' "$ts" "$gline" "$ram_av" "$swap_us" >> "$tlog"
        sleep "$TELEMETRY_INTERVAL"
      done
    ) &
    TELEM_PID=$!
    wait "$SERVER_PID"
  else
    trap 'log "Received shutdown signal"; exit 0' INT TERM
    exec "$BIN" "${ARGS[@]}"
  fi
}

curl_auth_headers() {
  CURL_HDRS=()
  [[ -n "$API_KEY" ]] && CURL_HDRS=(-H "Authorization: Bearer $API_KEY")
  return 0
}

health()    { curl_auth_headers; NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost" curl -fsS "${CURL_HDRS[@]}" "http://$HOST:$PORT/health"; echo; }
metrics()   {
  curl_auth_headers
  NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost" curl -fsS "${CURL_HDRS[@]}" "http://$HOST:$PORT/metrics" \
    || NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost" curl -fsS "${CURL_HDRS[@]}" "http://$HOST:$UPSTREAM_PORT/metrics"
}
telemetry() {
  log "Live GPU & Host Memory Telemetry"
  nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total,utilization.gpu,utilization.memory,temperature.gpu,power.draw,clocks.sm,clocks.mem,clocks_throttle_reasons.active --format=csv
  awk '/MemTotal|MemAvailable|SwapTotal|SwapFree/{printf "%-15s %8.1f MiB\n", $1, $2/1024}' /proc/meminfo
  local swap_used_mib
  swap_used_mib=$(( ( $(awk '/SwapTotal/{print $2}' /proc/meminfo) - $(awk '/SwapFree/{print $2}' /proc/meminfo) ) / 1024 ))
  (( swap_used_mib > 4096 )) && warn "SwapUsed is ${swap_used_mib} MiB (>4096 MiB); SSD Engram / MoE paging may degrade throughput."
  return 0
}

bench_has_flag() {
  "$BENCH" --help 2>&1 | grep -qE "(^|[[:space:]])$1([[:space:],=]|$)"
}

bench() {
  resolve_model
  [[ -x "$BENCH" ]] || die "llama-bench not found: $BENCH"
  mkdir -p "$BENCH_LOG_DIR"
  local out_json="$BENCH_LOG_DIR/llama_bench_$(date +%Y%m%d_%H%M%S).json"
  local free_mib bench_extra=() fit_target="${BENCH_FIT_TARGET:-512}"
  free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  clamp_moe_cache_mib "$free_mib"
  if [[ "$LAZY_ENGRAM" == "1" ]]; then
    bench_has_flag "--load-mode" && bench_extra+=(-lm mmap)
    bench_has_flag "--lazy-mode" && bench_extra+=(-lzm on)
  fi
  if [[ "$ENGRAM_CPU" == "1" ]] && bench_has_flag "--override-tensor"; then
    local bench_ot="${OVERRIDE_TENSOR//,/;}"
    if [[ -z "$bench_ot" ]]; then
      bench_ot="per_layer_token_embd=CPU"
    elif [[ ";$bench_ot;" != *";per_layer_token_embd="* ]]; then
      bench_ot="${bench_ot};per_layer_token_embd=CPU"
    fi
    bench_extra+=(-ot "$bench_ot")
  fi
  if bench_has_flag "--cpu-moe" && bench_has_flag "--moe-cache-mib"; then
    bench_extra+=(--cpu-moe --moe-cache-mib "$MOE_CACHE_MIB")
    if [[ "$MOE_CACHE_CPU_SHARE" != "0" && "$MOE_CACHE_CPU_SHARE" != "0.0" ]]; then
      bench_has_flag "--moe-cache-cpu-share" && bench_extra+=(--moe-cache-cpu-share "$MOE_CACHE_CPU_SHARE")
    fi
  elif [[ -n "$N_CPU_MOE" ]] && bench_has_flag "-ncmoe"; then
    bench_extra+=(-ncmoe "$N_CPU_MOE")
  else
    bench_has_flag "-fitt" && bench_extra+=(-fitt "$fit_target")
    bench_has_flag "-fitc" && bench_extra+=(-fitc "$CTX")
  fi
  (bench_has_flag "-d" || bench_has_flag "--n-depth") && bench_extra+=(-d "${BENCH_DEPTHS:-0,16384,65536}")
  local fa_args=(-fa 1)
  if "$BENCH" --help 2>&1 | grep -qE -- '--flash-attn.*(on\|off\|auto|<)'; then
    fa_args=(-fa on)
  fi
  log "Running llama-bench (5 reps, p=512,4096, n=128, extra: ${bench_extra[*]:-none}) -> $out_json"
  "$BENCH" -m "$MODEL" -ngl "$NGL" -t "$THREADS" -tb "$THREADS_BATCH" -b "$BATCH" -ub "$UBATCH" \
    "${fa_args[@]}" -ctk "$KV_TYPE_K" -ctv "$KV_TYPE_V" "${bench_extra[@]}" -p 512,4096 -n 128 -r 5 -o json | tee "$out_json"
  telemetry
}

tune_moe_cache() {
  local tuner="$ROOT/scripts/moe-cache-tune.py"
  [[ -f "$tuner" ]] || die "moe-cache-tune.py not found at: $tuner"
  command -v python3 >/dev/null || die "python3 required for tune"
  preflight 1
  local saved_mib="$MOE_CACHE_MIB" saved_share="$MOE_CACHE_CPU_SHARE"
  MOE_CACHE_MIB=0
  MOE_CACHE_CPU_SHARE=0
  build_args
  MOE_CACHE_MIB="$saved_mib"
  MOE_CACHE_CPU_SHARE="$saved_share"

  mkdir -p "$BENCH_LOG_DIR"
  local tune_dir="$BENCH_LOG_DIR/moe_cache_tune_$(date +%Y%m%d_%H%M%S)"
  local max_mib="${TUNE_MAX_MIB:-}"
  local tune_opts=(--out "$tune_dir" --markdown)
  [[ -n "$max_mib" ]] && tune_opts+=(--max-mib "$max_mib")
  log "Running moe-cache-tune.py (output: $tune_dir)"
  NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost" \
    python3 "$tuner" "${tune_opts[@]}" -- "$BIN" "${ARGS[@]}"
}

api_bench() {
  command -v python3 >/dev/null || die "python3 required for api-bench"
  local runs="${BENCH_RUNS:-5}" max_toks="${BENCH_TOKENS:-256}" prompt_toks="${BENCH_PROMPT_TOKENS:-0}" bench_temp="${BENCH_TEMP:-0.0}" bench_cache="${BENCH_CACHE_PROMPT:-0}"
  mkdir -p "$BENCH_LOG_DIR"
  local out_csv="$BENCH_LOG_DIR/api_bench_$(date +%Y%m%d_%H%M%S).csv"
  log "Running end-to-end API benchmark (1 warm-up + ${runs} measured runs, model=${MODEL_NAME}, prompt_tokens=${prompt_toks:-short}, cache_prompt=${bench_cache}, temp=${bench_temp}) -> $out_csv"
  NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost" \
  python3 - "$HOST" "$PORT" "$API_KEY" "$runs" "$max_toks" "$prompt_toks" "$bench_temp" "$out_csv" "$MODEL_NAME" "$bench_cache" <<'PYEOF'
import csv, json, math, statistics, subprocess, sys, threading, time, urllib.request

host, port, api_key, runs, max_toks, prompt_toks, bench_temp, out_csv, model_name, bench_cache = (
    sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]),
    int(sys.argv[6]), float(sys.argv[7]), sys.argv[8], sys.argv[9], sys.argv[10] == "1"
)
url = f"http://{host}:{port}/v1/chat/completions"
if prompt_toks > 0:
    code_block = (
        "async def acquire_token(self, cost: float = 1.0) -> float:\n"
        "    async with self._lock:\n"
        "        now = time.monotonic()\n"
        "        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)\n"
        "        self.last = now\n"
        "        if self.tokens >= cost:\n"
        "            self.tokens -= cost\n"
        "            return 0.0\n"
        "        return (cost - self.tokens) / self.rate\n"
    )
    reps = max(1, (prompt_toks // 76))
    base_prompt = (code_block * reps) + "\nSummarize the concurrency invariants above and write a complete Python async token bucket rate limiter with unit tests."
else:
    base_prompt = "Write a concise Python async rate limiter using token bucket and explain its time complexity."

headers = {"Content-Type": "application/json"}
if api_key:
    headers["Authorization"] = f"Bearer {api_key}"

def sample_gpu_once():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks_throttle_reasons.active", "--format=csv,noheader,nounits"],
            text=True
        ).strip().splitlines()[0]
        parts = [x.strip() for x in out.split(",")]
        return (
            float(parts[0]),
            float(parts[1]),
            float(parts[2]),
            float(parts[3]),
            float(parts[4]),
            parts[5] if len(parts) > 5 else "NA",
        )
    except Exception:
        return None

def sample_swap():
    try:
        with open("/proc/meminfo") as mf:
            info = {}
            for line in mf:
                k, v = line.split(":", 1)
                info[k] = int(v.strip().split()[0])
            return str((info.get("SwapTotal", 0) - info.get("SwapFree", 0)) // 1024)
    except Exception:
        return "NA"

def sample_majflt():
    try:
        pids = subprocess.check_output(["pgrep", "-x", "llama-server"], text=True).split()
        total = 0
        for p in pids:
            with open(f"/proc/{p}/stat") as sf:
                total += int(sf.read().split()[11])
        return total
    except Exception:
        return 0

def run_one(run_idx):
    prompt = base_prompt if bench_cache else f"# nonce {time.time_ns()}\n{base_prompt}"
    payload_dict = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": bench_temp,
        "seed": 42,
        "max_tokens": max_toks,
        "ignore_eos": True,
        "cache_prompt": bench_cache,
        "timings_per_token": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if bench_temp == 0.0:
        payload_dict["top_k"] = 1
    body = json.dumps(payload_dict).encode()
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    samples = []
    stop_evt = threading.Event()

    def sampler():
        while not stop_evt.is_set():
            s = sample_gpu_once()
            if s is not None:
                samples.append(s)
            stop_evt.wait(0.35)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    mf0 = sample_majflt()
    t0 = time.perf_counter()
    ttft = None
    timings = {}
    usage = {}
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    break
                obj = json.loads(payload)
                if "timings" in obj:
                    timings = obj["timings"]
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        if ttft is None:
                            ttft = time.perf_counter() - t0
    finally:
        stop_evt.set()
        th.join(timeout=2.0)

    total_s = time.perf_counter() - t0
    dmaj = max(0, sample_majflt() - mf0)
    n_in = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    n_out = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
    pp_tps = float(timings.get("prompt_per_second") or 0.0)
    tg_tps = float(timings.get("predicted_per_second") or (n_out / max(total_s - (ttft or 0.0), 1e-6)))
    if not samples:
        s = sample_gpu_once()
        if s is not None:
            samples.append(s)

    if samples:
        vram = f"{max(s[0] for s in samples):.0f}"
        util = f"{max(s[1] for s in samples):.0f}"
        temp = f"{max(s[2] for s in samples):.2f}"
        power = f"{max(s[3] for s in samples):.2f}"
        sm_clk = f"{statistics.median(s[4] for s in samples):.0f}"
        throttles = sorted({s[5] for s in samples if s[5] not in ("0x0000000000000000", "None", "NA")})
        throttle = "|".join(throttles) if throttles else "0x0"
    else:
        vram = util = temp = power = sm_clk = throttle = "NA"
    swap_mib = sample_swap()
    return (ttft or 0.0, pp_tps, tg_tps, total_s, n_in, n_out, dmaj, vram, util, temp, power, sm_clk, throttle, swap_mib)

print("Warm-up run...")
run_one(0)

rows = []
for i in range(1, runs + 1):
    res = run_one(i)
    rows.append((i, *res))
    print(f"Run {i}: TTFT={res[0]:.3f}s | PP={res[1]:.2f} tok/s (in={res[4]}) | TG={res[2]:.2f} tok/s (out={res[5]}) | majflt+={res[6]} | VRAM={res[7]} MiB | GPU={res[8]}% | Temp={res[9]}C | Power={res[10]}W | SM={res[11]} MHz | Thr={res[12]} | Swap={res[13]} MiB")

def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(math.ceil(q * len(v)) - 1))]

tgs = [r[3] for r in rows]
pps = [r[2] for r in rows]
ttfts = [r[1] for r in rows]
tg_std = statistics.pstdev(tgs) if len(tgs) > 1 else 0.0

def safe_max(idx):
    vals = []
    for r in rows:
        try:
            vals.append(float(r[idx]))
        except Exception:
            pass
    return f"{max(vals):.1f}" if vals else "NA"

print(f"\nSUMMARY ({runs} runs): TG p50={pct(tgs,.5):.2f} p90={pct(tgs,.9):.2f} min={min(tgs):.2f} stdev={tg_std:.2f} tok/s | PP p50={pct(pps,.5):.2f} tok/s | TTFT p50={pct(ttfts,.5):.3f}s")
print(f"PEAKS: Max VRAM = {safe_max(8)} MiB | Max Temp = {safe_max(10)} C | Max Power = {safe_max(11)} W | Max SM = {safe_max(12)} MHz | Max majflt+ = {safe_max(7)} | Max SwapUsed = {safe_max(14)} MiB")

with open(out_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "ttft_s", "pp_tps", "tg_tps", "total_s", "prompt_tokens", "completion_tokens", "majflt_delta", "vram_used_mib", "gpu_util_pct", "gpu_temp_c", "power_w", "sm_clock_mhz", "throttle_reasons", "swap_used_mib"])
    w.writerows(rows)
PYEOF
}

# ---------- live session watcher (diagnose decode slowdown at depth) ----------
# Logs every WATCH_INTERVAL s: decode tok/s (from /metrics deltas), host RAM/page-cache/swap pressure,
# major-fault + disk-read rates, llama-server RssAnon (checkpoints/prompt cache) vs RssFile (mmap'd experts),
# CPU MHz, GPU SM clock/temp/power and decoded throttle reasons. Run it during a real agent session.
watch_session() {
  command -v python3 >/dev/null || die "python3 required for watch"
  mkdir -p "$BENCH_LOG_DIR"
  local out_csv="$BENCH_LOG_DIR/watch_$(date +%Y%m%d_%H%M%S).csv"
  log "Watching http://$HOST:$PORT every ${WATCH_INTERVAL:-2}s -> $out_csv (Ctrl-C to stop and print summary)"
  python3 - "$HOST" "$PORT" "$API_KEY" "${WATCH_INTERVAL:-2}" "$out_csv" "$MODEL_NAME" <<'PYEOF'
import csv, json, os, statistics, subprocess, sys, time, urllib.parse, urllib.request

host, port, api_key, interval, out_csv, model_name = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5], sys.argv[6]
base = f"http://{host}:{port}"
hdr = {"Authorization": f"Bearer {api_key}"} if api_key else {}
q = urllib.parse.quote(model_name)

def http_get(path, timeout=2.0):
    try:
        req = urllib.request.Request(base + path, headers=hdr)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode("utf-8", "ignore")
    except Exception:
        return None

def get_first(paths):
    for p in paths:
        t = http_get(p)
        if t:
            return t
    return None

def read_metrics():
    t = get_first(["/metrics", f"/metrics?model={q}"])
    out = {}
    if not t:
        return out
    for line in t.splitlines():
        if line.startswith("llamacpp:tokens_predicted_total "):
            out["tok"] = float(line.split()[-1])
        elif line.startswith("llamacpp:tokens_predicted_seconds_total "):
            out["sec"] = float(line.split()[-1])
    return out

def read_slot():
    t = get_first(["/slots", f"/slots?model={q}"])
    try:
        d = json.loads(t) if t else []
        s = d[0] if isinstance(d, list) and d else {}
        return int(bool(s.get("is_processing"))), s.get("n_ctx", "")
    except Exception:
        return "", ""

def read_kv(path, keys, sep=None):
    res = {}
    try:
        with open(path) as f:
            for line in f:
                parts = line.replace(":", " ").split()
                if parts and parts[0] in keys:
                    res[parts[0]] = float(parts[1])
    except Exception:
        pass
    return res

def llama_rss():
    anon = filec = 0.0
    n = 0
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().split(b"\0")
            if os.path.basename(cmd[0].decode("utf-8", "ignore")) != "llama-server":
                continue
            st = read_kv(f"/proc/{pid}/status", {"RssAnon", "RssFile"})
            anon += st.get("RssAnon", 0.0)
            filec += st.get("RssFile", 0.0)
            n += 1
        except Exception:
            continue
    return anon / 1024.0, filec / 1024.0, n

def cpu_mhz():
    vals = []
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("cpu MHz"):
                    vals.append(float(line.split(":")[1]))
    except Exception:
        pass
    return sum(vals) / len(vals) if vals else ""

THR_FIELD = None
for cand in ("clocks_event_reasons.active", "clocks_throttle_reasons.active"):
    try:
        subprocess.check_output(["nvidia-smi", f"--query-gpu={cand}", "--format=csv,noheader"], text=True, stderr=subprocess.DEVNULL)
        THR_FIELD = cand
        break
    except Exception:
        pass
THR_BITS = [(0x1, "Idle"), (0x2, "AppClocks"), (0x4, "SwPowerCap"), (0x8, "HwSlowdown"), (0x10, "SyncBoost"),
            (0x20, "SwThermal"), (0x40, "HwThermal"), (0x80, "HwPowerBrake"), (0x100, "DisplayClk")]

def gpu():
    fields = "memory.used,temperature.gpu,power.draw,clocks.sm,utilization.gpu" + ("," + THR_FIELD if THR_FIELD else "")
    try:
        out = subprocess.check_output(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                                      text=True, stderr=subprocess.DEVNULL).strip().splitlines()[0]
        p = [x.strip() for x in out.split(",")]
        names = ""
        if THR_FIELD and len(p) > 5:
            try:
                v = int(p[5], 16)
                names = "+".join(n for b, n in THR_BITS if v & b and n not in ("Idle", "AppClocks")) or "none"
            except Exception:
                names = p[5]
        return p[0], p[1], p[2], p[3], p[4], names
    except Exception:
        return ("NA",) * 5 + ("",)

cols = ["ts", "tg_tps", "slot_busy", "mem_avail_mib", "cached_mib", "swap_used_mib", "majflt_s", "diskread_mbs",
        "swapin_s", "rss_anon_mib", "rss_file_mib", "cpu_mhz", "vram_mib", "gpu_temp_c", "gpu_power_w", "sm_mhz", "gpu_util", "throttle"]
f = open(out_csv, "w", newline="")
w = csv.writer(f)
w.writerow(cols)
rows = []
prev_m, prev_v, prev_t = read_metrics(), read_kv("/proc/vmstat", {"pgmajfault", "pgpgin", "pswpin"}), time.time()
print("time      tg tok/s busy | avail MiB cached MiB swap | majflt/s diskMB/s | anon MiB file MiB | cpuMHz | smMHz T P  throttle")
try:
    while True:
        time.sleep(interval)
        now = time.time()
        dt = max(now - prev_t, 1e-6)
        m, v = read_metrics(), read_kv("/proc/vmstat", {"pgmajfault", "pgpgin", "pswpin"})
        tg = ""
        if "tok" in m and "tok" in prev_m and "sec" in m and "sec" in prev_m:
            dtok, dsec = m["tok"] - prev_m["tok"], m["sec"] - prev_m["sec"]
            if dtok > 0 and dsec > 0:
                tg = round(dtok / dsec, 2)
        busy, _ = read_slot()
        mi = read_kv("/proc/meminfo", {"MemAvailable", "Cached", "SwapTotal", "SwapFree"})
        swap_used = (mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)) / 1024.0
        majflt = (v.get("pgmajfault", 0) - prev_v.get("pgmajfault", 0)) / dt
        diskmb = (v.get("pgpgin", 0) - prev_v.get("pgpgin", 0)) / 1024.0 / dt
        swin = (v.get("pswpin", 0) - prev_v.get("pswpin", 0)) / dt
        anon, filec, _n = llama_rss()
        mhz = cpu_mhz()
        vram, temp, pw, sm, util, thr = gpu()
        row = [time.strftime("%H:%M:%S"), tg, busy, round(mi.get("MemAvailable", 0) / 1024), round(mi.get("Cached", 0) / 1024),
               round(swap_used), round(majflt, 1), round(diskmb, 1), round(swin, 1), round(anon), round(filec),
               round(mhz) if mhz != "" else "", vram, temp, pw, sm, util, thr]
        w.writerow(row)
        f.flush()
        rows.append(row)
        print(f"{row[0]}  {str(tg):>7} {str(busy):>4} | {row[3]:>9} {row[4]:>10} {row[5]:>4} | {row[6]:>8} {row[7]:>8} | {row[9]:>8} {row[10]:>8} | {row[11]!s:>6} | {sm:>5} {temp:>3} {pw:>5} {thr}")
        prev_m, prev_v, prev_t = m, v, now
except KeyboardInterrupt:
    pass
f.close()
tgs = [r[1] for r in rows if isinstance(r[1], float) and r[2] == 1]
print(f"\nSamples: {len(rows)} -> {out_csv}")
if tgs:
    k = max(1, len(tgs) // 4)
    print(f"Decode tok/s while busy: min={min(tgs):.1f} median={statistics.median(tgs):.1f} max={max(tgs):.1f} | first quarter median={statistics.median(tgs[:k]):.1f} -> last quarter median={statistics.median(tgs[-k:]):.1f}")
thr_n = sum(1 for r in rows if r[17] not in ("", "none"))
mf_n = sum(1 for r in rows if isinstance(r[6], float) and r[6] > 200)
print(f"Samples with GPU throttle (non-idle): {thr_n} | samples with >200 major faults/s: {mf_n} | peak swap: {max([r[5] for r in rows], default=0)} MiB")
print("Read it: tok/s falls with throttle>0 => thermal/power | falls with majflt/diskMB up + avail down => page-cache/RAM pressure (check anon MiB growth = checkpoints/cache-ram) | falls with neither => attention/KV kernel at depth.")
PYEOF
}

# ---------- quality bench (unit-tested coding tasks + zeros/semicolons canary) ----------
# Needs qwen4_quality.py next to this script (override: QUALITY_PY=/path/qwen4_quality.py).
# Typical A/B loop:  ./qwen4.sh probe-thinking   (once)  ->  start server with config X  ->
#                    QB_LABEL=X ./qwen4.sh quality-bench  ->  restart with config Y  ->  QB_LABEL=Y ./qwen4.sh quality-bench
#                    (results accumulate in $BENCH_LOG_DIR/quality_results.csv and are compared at the end of each run).
# Knobs: QB_N (samples/task, default 2) QB_TEMP (0.2) QB_THINK (auto|off|on|server) QB_THINK_BUDGET QB_MAX_TOKENS
#        QB_MIN_P / QB_TOP_P / QB_TOP_K (per-request overrides, no restart needed) QB_QUICK=1 QB_TASKS=id1,id2
quality_py() {
  local here py
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  py="${QUALITY_PY:-$here/qwen4_quality.py}"
  command -v python3 >/dev/null || die "python3 required"
  [[ -f "$py" ]] || die "qwen4_quality.py not found ($py); keep it next to qwen4.sh or set QUALITY_PY"
  printf '%s' "$py"
}

quality_bench() {
  local py label
  py="$(quality_py)"
  label="${QB_LABEL:-kv${KV_TYPE_K}-${KV_TYPE_V}_min${MIN_P}_ctx${CTX}_think${REASONING_BUDGET}}"
  mkdir -p "$BENCH_LOG_DIR"
  local args=(run --host "$HOST" --port "$PORT" --api-key "$API_KEY" --model "$MODEL_NAME" --out-dir "$BENCH_LOG_DIR"
              --label "$label" --n "${QB_N:-2}" --temp "${QB_TEMP:-0.2}" --think "${QB_THINK:-auto}")
  [[ -n "${QB_THINK_BUDGET:-}" ]] && args+=(--think-budget "$QB_THINK_BUDGET")
  [[ -n "${QB_MAX_TOKENS:-}" ]] && args+=(--max-tokens "$QB_MAX_TOKENS")
  [[ -n "${QB_MIN_P:-}" ]] && args+=(--min-p "$QB_MIN_P")
  [[ -n "${QB_TOP_P:-}" ]] && args+=(--top-p "$QB_TOP_P")
  [[ -n "${QB_TOP_K:-}" ]] && args+=(--top-k "$QB_TOP_K")
  [[ -n "${QB_TASKS:-}" ]] && args+=(--tasks "$QB_TASKS")
  [[ "${QB_QUICK:-0}" == "1" ]] && args+=(--quick)
  NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost" python3 "$py" "${args[@]}"
}

probe_thinking() {
  local py
  py="$(quality_py)"
  mkdir -p "$BENCH_LOG_DIR"
  NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost" \
    python3 "$py" probe-thinking --host "$HOST" --port "$PORT" --api-key "$API_KEY" --model "$MODEL_NAME" --out-dir "$BENCH_LOG_DIR"
}

quality_selftest() { python3 "$(quality_py)" selftest; }

case "${1:-}" in
  install)         install_and_build; syscheck ;;
  download)        download_model ;;
  download-vision) download_vision ;;
  syscheck)        syscheck ;;
  probe)           if [[ "${SINGLE_MODEL:-0}" == "1" ]]; then preflight 0; build_args; log "Resolved $(ctx_label) single-model command (not launched)"; print_command; else router_probe; fi ;;
  run)             if [[ "${SINGLE_MODEL:-0}" == "1" ]]; then run_server; else router_server; fi ;;
  probe-single)    preflight 0; build_args; log "Resolved $(ctx_label) single-model command (not launched)"; print_command ;;
  run-single)      run_server ;;
  router-probe)    router_probe ;;
  router)          router_server ;;
  tune)            tune_moe_cache ;;
  health)          health ;;
  metrics)         metrics ;;
  telemetry)       telemetry ;;
  bench)           bench ;;
  api-bench)       api_bench ;;
  watch)           watch_session ;;
  quality-bench)   quality_bench ;;
  probe-thinking)  probe_thinking ;;
  quality-selftest) quality_selftest ;;
  guard-selftest)  python3 "$GUARD_PY" selftest ;;
  prefetch)        resolve_model; python3 "$HOME/bin/gguf_residency.py" "$MODEL" --cold per_layer_token_embd ;;
  *)
    cat <<EOF
Usage: $0 <command>

Commands:
  install                  Build mainline llama.cpp (sm_120 + Zen 4) in ~/llama.cpp-qwen4
  download                 Download unsloth/Qwen4-35B-A3B-GGUF (UD-IQ3_XXS) to $MODEL_DIR
  download-vision          Download mmproj-BF16.gguf (903 MB) for 0-VRAM CPU vision
  probe                    Full system checkup, generate models.ini & print command (no launch)
  run                      Launch 4-model WebUI on http://$HOST:$PORT (Qwen 4 - 35B default, others on-demand)
  run-single | probe-single  Single-model Qwen 4 - 35B launch/probe without router
  tune                     Run llama.cpp scripts/moe-cache-tune.py to optimize MoE cache & CPU share
  bench                    Run 5-rep llama-bench (logs JSON)
  api-bench                Run 1 warm-up + 5 measured streaming runs (logs CSV)
  watch                    Live session monitor: tok/s vs RAM/page-cache/throttle/CPU (run during a real agent session)
  probe-thinking           Find the request payload that really turns thinking off on THIS server (no HTTP 500); saves it for quality-bench
  quality-bench            Unit-tested coding tasks + zeros/semicolons canary + tps; A/B configs via QB_LABEL (see comments above quality_bench)
  quality-selftest         Check the quality harness itself (no server needed)
  health | metrics | telemetry | syscheck
EOF
    exit 2
    ;;
esac
