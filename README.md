<div align="center">

# Qwen4-Local-Setup

**v3.0 (Pure Go): `qwen4ctl` Single-Binary Launcher, Self-Healing Guard Proxy, Live Dashboard, Project Memory & MCP Telemetry for `Qwen4-35B-A3B` (`65K` context) on 8 GB VRAM / 24 GB RAM**

[![v3.0 Pure Go](https://img.shields.io/badge/v3.0-Pure%20Go%20(Zero%20Deps)-00ADD8.svg)](go.mod)
[![AC Speed: 42.5 tok/s](https://img.shields.io/badge/AC%20Speed-42.5%20tok%2Fs-brightgreen.svg)](#verified-benchmarks)
[![Coding Pass: 100%](https://img.shields.io/badge/Coding%20Pass-100%25-brightgreen.svg)](#verified-benchmarks)
[![Corruption Hits: 0](https://img.shields.io/badge/Corruption%20Hits-0-blue.svg)](#verified-benchmarks)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA: sm_120 / native](https://img.shields.io/badge/CUDA-sm__120%20%7C%20native-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)

</div>

---

## Key Highlights (v3.0 Pure Go)

- **100% Pure Go Single Binary (`qwen4ctl`):** Built exclusively with the Go 1.22+ standard library (`go.mod` has zero external dependencies).
- **35B MoE on 8 GB VRAM:** Runs `Qwen4-35B-A3B` (`UD-IQ3_XXS`, ~28.7 GB) at **`42.5 tok/s` median TG on AC power** (`100.0%` coding pass rate, `0` corruption hits) using NVMe SSD lazy Engram (`mmap`) + dynamic VRAM MoE caching.
- **0-VRAM Vision:** Offloads `mmproj-BF16.gguf` (903 MB) to system RAM via `--no-mmproj-offload`, adding **0 MiB** of VRAM overhead.
- **Live Web Control Dashboard (`http://127.0.0.1:4026/dashboard`):** Single-file dark-mode UI (`//go:embed`) polling `GET /api/guard/status` every 2s, with `<canvas>` rolling sparklines, runtime `guard_enabled` / `compact_at` controls (`POST /api/guard/config`), 1-click router model switching, and a 50-event guard feed.
- **Self-Healing Tool-Call Validator:** Inspects non-streaming `tool_calls[].function.arguments` with `json.Valid` and automatically retries malformed tool-call JSON once at `temperature=0.1`, with zero buffering delay on SSE streams.
- **Persistent Project Memory (`qwen4ctl memory list|clear`):** Saves compacted summaries per workspace under `~/.cache/qwen4-memory` and restores `[Restored Project Memory]` on new sessions (< 7 days old).
- **Systemd User Service (`qwen4ctl service install|start|stop|status|logs`):** Installs and manages `qwen4ctl.service` as a background daemon under `systemd --user`.
- **MCP Server Endpoint (`POST http://127.0.0.1:4026/mcp`):** Built-in MCP JSON-RPC 2.0 endpoint exposing `get_runtime_health` (VRAM, RAM, Swap, active model, `tok/s`, context depth, and guard stats).
- **Optional Cloud Escalation:** Disabled by default; opt in via `CLOUD_API_URL` / `CLOUD_API_KEY` / `CLOUD_MODEL` (`CLOUD_ON_LOOP=true`) to escalate a single turn on `"model": "cloud-escalate"` or 3-strike loop break.

---

## System Architecture

```mermaid
flowchart LR
    A["Coding Agent<br/>(OpenCode / Cline / Aider / Hermes / Claude Code)"] -->|"http://127.0.0.1:4026/v1<br/>Model: Qwen 4 - 35B"| G
    A -.->|"Web UI: /dashboard<br/>MCP: POST /mcp"| G

    subgraph G["qwen4ctl (:4026 — Pure Go Guard Proxy, stdlib only)"]
        G1["Sanitizer + Self-Healing Tool Validator<br/>(reasoning_effort, max_tokens, JSON retry)"]
        G2["42K Auto-Compaction + Project Memory<br/>(& >12K Tool-Output Trimming)"]
        G3["Depth Thinking Budget (8196 -> 4096 -> 2048)<br/>+ 3-Strike Loop Breaker"]
        G4["Embedded Dashboard (/dashboard)<br/>Status (/api/guard/status) + MCP (/mcp)"]
    end

    G -->|"http://127.0.0.1:4027/v1<br/>SSE FlushInterval=-1 + Context Cancel"| R
    G -.->|"Optional 1-turn fallback<br/>(CLOUD_API_URL + CLOUD_API_KEY)"| C["Cloud LLM API<br/>(Disabled by default)"]

    subgraph R["llama-server Router (:4027 — --models-max 1)"]
        M1["Qwen 4 - 35B (Startup)<br/>SSD Lazy Engram (mmap) + VRAM MoE Cache<br/>+ CPU 0-VRAM Vision (mmproj-BF16)"]
        M2["Optional On-Demand Models<br/>Spark X - 4B | MiniCPM - 2B | LFM 2.5 - 1.7B"]
    end
```

> [!NOTE]
> Need raw `llama-server` without the guard proxy? Launch with `./qwen4ctl run --no-guard` (or `GUARD=0 ./qwen4ctl run`) to expose the router directly on `http://127.0.0.1:4026`.

---

## Verified Benchmarks

All measurements below were recorded on the **8 GB RTX 5050 Laptop (`sm_120`) + Ryzen 7 260 (8C/16T) + 22.3 GiB RAM + NVMe SSD** baseline.

### Throughput & Latency (`./qwen4ctl api-bench`)

| Workload / Milestone | Context | Prompt | TTFT | PP | TG Range / Median | VRAM Used | Source |
|---|---:|---:|---:|---:|---:|---:|---|
| **v3.0 Post-Reboot (`fac2b15` + `vm.swappiness=10`)** | 65K | 4K | **0.16s–0.18s** (warm) | 21,153–23,926 tok/s | **38.49 tok/s** med / **39.48 tok/s** peak | **7,037 MiB** | [`api_bench_20261205_224004.csv`](benchmarks/api_bench_20261205_224004.csv) |
| **`qwen4ctl` 4K AC-Power** | 65K | 4K | **0.16s** (warm prefix) | 18,974–23,478 tok/s | **36.92–39.73 tok/s** | **6,933 MiB** | [`api_bench_20261205_203554.csv`](benchmarks/api_bench_20261205_203554.csv) |
| **16K Peak Baseline** | 16K | 4K | — | — | **45.56 tok/s** peak | < 8 GiB | Tuned 16K sweep |
| **80K 4K-Prompt (Text-Only)** | 80K | ~4K | 15.33s | 340.97 tok/s | **38.48 tok/s** med | 7,377 MiB | [`api_bench_20261204_151047.csv`](benchmarks/api_bench_20261204_151047.csv) |
| **80K 4K-Prompt + 0-VRAM Vision** | 80K | ~4K | 14.55s | **359.62 tok/s** | **38.36 tok/s** med | 7,377 MiB | [`api_bench_20261204_153046.csv`](benchmarks/api_bench_20261204_153046.csv) |

### Coding Quality & Go Test Suite (`quality_results.csv` & `go test ./...`)

| Run Label | Thinking | Temp | Pass Rate | Canary Exact Lines | Corruption Hits | Median TG | Source |
|---|---|---:|---:|---:|---:|---:|---|
| **`v2_go_ac` (AC power)** | `off` | `0.2` | **100.0%** (`12/12`) | **100%** | **0** | **42.5 tok/s** | [`quality_results.csv`](benchmarks/quality_results.csv) |
| `v2_go_verify` | `off` | `0.2` | **100.0%** (`12/12`) | **100%** | **0** | 36.9 tok/s | [`quality_results.csv`](benchmarks/quality_results.csv) |

All Go packages (`internal/hardware`, `internal/preset`, `internal/guard`, `internal/memory`, `internal/service`) are verified offline via `go test -v ./...`.

---

## Engineering Rationale & OS Tuning Tips

1. **NVMe SSD Lazy Engram (`--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`)** — Leaves cold embedding pages on NVMe SSD instead of locking 20+ GB into RAM.
2. **OS Tuning (`vm.swappiness=10`)** — Prevents the Linux kernel from aggressively swapping out `mmap`-backed Engram pages and active workspace caches under 22–24 GB RAM:
   ```bash
   sudo sysctl -w vm.swappiness=10
   # Persist across reboots:
   echo 'vm.swappiness=10' | sudo tee /etc/sysctl.d/99-qwen4.conf
   ```
3. **Empirical MoE Cache + CPU Share (`--moe-cache-mib 3450 --moe-cache-cpu-share 0.95`)** — Keeps hot MoE experts in VRAM (clamped dynamically with `>= 512 MiB` headroom) and computes cold misses on CPU.
4. **Physical Core Pinning (`CPU_MASK=auto` via `lscpu -e=CPU,CORE`)** — Eliminates SMT contention during CPU MoE and AVX-512 matmuls.
5. **3-Bit Code Reliability (`DRY=0`, `min_p=0.05`, `temp=0.2` on tool turns + Self-Healing Validator)** — Prevents `'0'`/`.`;`` token drops and retries malformed tool-call JSON once at `temp=0.1`.
6. **0-VRAM Vision (`--no-mmproj-offload`)** — Loads `mmproj-BF16.gguf` into system RAM instead of VRAM.
7. **Persistent Memory + MCP Telemetry** — Preserves compacted project context across sessions and exposes `get_runtime_health` at `POST /mcp`.

---

## Hardware Compatibility & Scaling Guide

| Tier | Hardware | Recommended Quant & Env Overrides | Notes |
|---|---|---|---|
| **Minimum / Tested Baseline** | **8 GB VRAM** (RTX 5050 Laptop `sm_120` / 4060 / 3070)<br>**22–24 GB RAM** + NVMe SSD | `UD-IQ3_XXS` (default)<br>`MOE_CACHE_MIB=3450` (auto-clamped `>=512 MiB` free)<br>`CTX=65000`, `KV_TYPE_K=q8_0`, `KV_TYPE_V=q4_0` | Verified **42.5 tok/s** AC TG, **100.0%** coding pass rate. |
| **Mid-Range** | **12–16 GB VRAM**<br>**32 GB RAM** + NVMe SSD | `UD-IQ3_XXS`, `UD-Q3_K_XL`, or `UD-IQ4_XS`<br>`MOE_CACHE_MIB=8000`–`11000`<br>`CTX=65000`–`102400` | Higher VRAM MoE cache hit rate and larger context headroom. |
| **High-End** | **24 GB+ VRAM**<br>**32–64 GB RAM** | `UD-Q4_K_XL`<br>`MOE_CACHE_MIB=14000+` (or `CPU_MOE=0` when full model fits in VRAM) | Near-full or full GPU-resident MoE execution. |

---

## Quickstart & CLI Reference

**Requirements:** Go **1.22+** (zero external Go modules) and CUDA Toolkit.

```bash
git clone https://github.com/<your-username>/Qwen4-Local-Setup.git
cd Qwen4-Local-Setup

# 1. Build the single Go binary (qwen4ctl)
make build

# 2. Install build deps & compile mainline llama.cpp into ~/llama.cpp-qwen4
./qwen4ctl install

# 3. Download Qwen4-35B-A3B UD-IQ3_XXS (~28.7 GB) to ~/models/Qwen4-35B-A3B-UD-IQ3_XXS
./qwen4ctl download

# 4. Optional: Download mmproj-BF16.gguf (~903 MB) for 0-VRAM CPU vision
./qwen4ctl download-vision

# 5. Launch llama-server router (:4027) + Go Guard Proxy (:4026)
./qwen4ctl run
# Open http://127.0.0.1:4026/dashboard in your browser
```

<details>
<summary><strong><code>qwen4ctl</code> CLI, HTTP Endpoints &amp; Env Reference</strong></summary>

| Command | Description |
|---|---|
| `./qwen4ctl run [--no-guard]` | Cleanup GPU, tune perf, generate `models.ini`, and launch router (`:4027`) + guard proxy (`:4026`) |
| `./qwen4ctl probe` | Preflight check, generate `models.ini`, and print resolved `llama-server` command |
| `./qwen4ctl service {install\|start\|stop\|status\|logs}` | Install and manage `qwen4ctl.service` under `systemd --user` |
| `./qwen4ctl memory {list\|clear [key\|all]}` | Inspect or clear persisted per-project compacted summaries |
| `./qwen4ctl watch` | Live 2s terminal + CSV monitor (decode tok/s, RAM, swap, VRAM, SM clock, temp) |
| `./qwen4ctl api-bench` | 1 warm-up + 5 measured 4K streaming runs with background GPU sampling (logs CSV) |
| `./qwen4ctl telemetry` | One-shot snapshot of GPU, RAM, and `llama-server` `/metrics` |
| `./qwen4ctl health` | Query `/health` on `127.0.0.1:4026` |
| `./qwen4ctl install` | Clone/update mainline `llama.cpp` and build `llama-server`, `llama-bench`, `llama-cli` |
| `./qwen4ctl download` | Download `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ3_XXS`) |
| `./qwen4ctl download-vision` | Download `mmproj-BF16.gguf` for 0-VRAM CPU vision |
| `go test -v ./...` | Run all Go unit tests (`hardware`, `preset`, `guard`, `memory`, `service`) |

**Built-in HTTP / MCP Endpoints on `:4026`:**
- `GET http://127.0.0.1:4026/dashboard` — Embedded dark-mode Live Control Dashboard
- `GET http://127.0.0.1:4026/api/guard/status` — Live JSON telemetry (Guard stats, GPU, RAM/Swap, tok/s)
- `POST http://127.0.0.1:4026/api/guard/config` — Runtime update of `guard_enabled` (`bool`) and `compact_at` (`16000..60000`)
- `POST http://127.0.0.1:4026/mcp` — MCP JSON-RPC 2.0 (`initialize`, `tools/list`, `tools/call` → `get_runtime_health`)

**Optional v3.0 Env Vars:**
- `GUARD_SELF_HEAL=1` (default `1`) — Retry once at `temp=0.1` on invalid tool-call JSON
- `PROJECT_MEMORY=1` (default `1`) — Persist/restore compacted summaries per workspace
- `CLOUD_API_URL`, `CLOUD_API_KEY`, `CLOUD_MODEL`, `CLOUD_ON_LOOP` — Optional single-turn cloud fallback (disabled by default)

</details>

---

## Coding Agent Setup Guide

Point any OpenAI-compatible coding agent to the local guard proxy:

- **Base URL:** `http://127.0.0.1:4026/v1`
- **Model ID:** `Qwen 4 - 35B`
- **API Key:** `sk-local` (any non-empty string unless `QWEN4_API_KEY` is set)
- **MCP Telemetry URL (optional):** `http://127.0.0.1:4026/mcp` (`get_runtime_health`)

> [!WARNING]
> If your environment sets `HTTP_PROXY` / `HTTPS_PROXY`, bypass it for localhost so agent requests don't route through an external proxy:
> ```bash
> export NO_PROXY="127.0.0.1,localhost"
> export no_proxy="127.0.0.1,localhost"
> ```

---

## License

Released under the [MIT License](LICENSE).
