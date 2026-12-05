<div align="center">

# Qwen4-Local-Setup

**`qwen4ctl`: 100% Pure Go Single-Binary Launcher + Universal Guard Proxy + `0-VRAM` Vision for `Qwen4-35B-A3B` (`65K` context) on an 8 GB VRAM / 24 GB RAM Laptop**

[![Pure Go](https://img.shields.io/badge/Go-1.22%2B%20(Zero%20Deps)-00ADD8.svg)](go.mod)
[![AC Speed: 42.5 tok/s](https://img.shields.io/badge/AC%20Speed-42.5%20tok%2Fs-brightgreen.svg)](#verified-benchmarks)
[![Coding Pass: 100%](https://img.shields.io/badge/Coding%20Pass-100%25-brightgreen.svg)](#verified-benchmarks)
[![Corruption Hits: 0](https://img.shields.io/badge/Corruption%20Hits-0-blue.svg)](#verified-benchmarks)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA: sm_120 / native](https://img.shields.io/badge/CUDA-sm__120%20%7C%20native-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)

</div>

---

## Key Highlights

- **100% Pure Go Single Binary (`qwen4ctl`):** Built exclusively with the Go 1.22+ standard library (`go.mod` has zero external dependencies).
- **35B MoE on 8 GB VRAM:** Runs `Qwen4-35B-A3B` (`UD-IQ3_XXS`, ~28.7 GB) at **`42.5 tok/s` median TG on AC power** (`100.0%` coding pass rate, `0` corruption hits) without OOMing or thrashing swap by keeping the 20B Engram table lazily memory-mapped on NVMe SSD.
- **0-VRAM Vision:** Offloads `mmproj-BF16.gguf` (903 MB) to system RAM via `--no-mmproj-offload`, adding **0 MiB** of VRAM overhead while preserving full multimodal support.
- **Universal Coding-Agent Guard (`:4026`):** `qwen4ctl` embeds a streaming SSE reverse proxy (`internal/guard`) with `r.Context().Done()` upstream cancellation, **42K auto-compaction**, **depth-aware thinking budgets**, **tool-output trimming**, **3-strike loop breaking**, and **sampling hardening**.
- **On-Demand Multi-Model Router (`:4027`):** Loads `Qwen 4 - 35B` at startup and optionally serves `Spark X - 4B`, `MiniCPM - 2B`, and `LFM 2.5 - 1.7B` on demand (`--models-max 1`) when present in `$HOME/models/models-guff`.

---

## System Architecture

```mermaid
flowchart LR
    A["Coding Agent<br/>(OpenCode / Cline / Aider / Hermes / Claude Code)"] -->|"http://127.0.0.1:4026/v1<br/>Model: Qwen 4 - 35B"| G

    subgraph G["qwen4ctl (:4026 — Go Guard Proxy, stdlib only)"]
        G1["Parameter Sanitizer<br/>(reasoning_effort: max -> xhigh, max_tokens clamp)"]
        G2["42K Auto-Compaction<br/>& >12K Tool-Output Trimming"]
        G3["Depth Thinking Budget<br/>(8196 -> 4096 -> 2048)"]
        G4["Coding-Turn Sampling<br/>(temp=0.2, min_p=0.05) + 3-Strike Loop Breaker"]
    end

    G -->|"http://127.0.0.1:4027/v1<br/>SSE FlushInterval=-1 + Context Cancel"| R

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
| **`qwen4ctl` 4K AC-Power** | 65K | 4K | **0.16s** (warm prefix) | 18,974–23,478 tok/s | **36.92–39.73 tok/s** | **6,933 MiB** | [`api_bench_20261205_203554.csv`](benchmarks/api_bench_20261205_203554.csv) |
| **16K Peak Baseline** | 16K | 4K | — | — | **45.56 tok/s** peak | < 8 GiB | Tuned 16K sweep |
| **80K 4K-Prompt (Text-Only)** | 80K | ~4K | 15.33s | 340.97 tok/s | **38.48 tok/s** med | 7,377 MiB | [`api_bench_20261204_151047.csv`](benchmarks/api_bench_20261204_151047.csv) |
| **80K 4K-Prompt + 0-VRAM Vision** | 80K | ~4K | 14.55s | **359.62 tok/s** | **38.36 tok/s** med | 7,377 MiB | [`api_bench_20261204_153046.csv`](benchmarks/api_bench_20261204_153046.csv) |

### Coding Quality & Go Test Suite (`quality_results.csv` & `go test ./...`)

| Run Label | Thinking | Temp | Pass Rate | Canary Exact Lines | Corruption Hits | Median TG | Source |
|---|---|---:|---:|---:|---:|---:|---|
| **`v2_go_ac` (AC power)** | `off` | `0.2` | **100.0%** (`12/12`) | **100%** | **0** | **42.5 tok/s** | [`quality_results.csv`](benchmarks/quality_results.csv) |
| `v2_go_verify` | `off` | `0.2` | **100.0%** (`12/12`) | **100%** | **0** | 36.9 tok/s | [`quality_results.csv`](benchmarks/quality_results.csv) |

All Go packages (`internal/hardware`, `internal/preset`, `internal/guard`) are verified offline via `go test -v ./...`.

---

## Engineering Rationale ("Why Every Setting Matters")

1. **NVMe SSD Lazy Engram (`--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`)**
   Qwen4-35B-A3B stores a ~20B Engram token-embedding table. Keeping `mmap` enabled with `--lazy-mode on` and pinning `per_layer_token_embd=CPU` leaves cold embedding pages on NVMe SSD instead of locking 20+ GB into RAM.
2. **Empirical MoE Cache + CPU Share (`--moe-cache-mib 3450 --moe-cache-cpu-share 0.95`)**
   Hot MoE experts stay resident in VRAM (dynamically clamped by `qwen4ctl` to leave `>= 512 MiB` headroom), while cold cache misses compute on CPU rather than stalling across a PCIe 4.0 x8 bus.
3. **Physical Core Pinning (`CPU_MASK=auto` via `lscpu -e=CPU,CORE`)**
   Selects one primary thread per physical core (reserving a core for OS/GPU/NVMe IRQs), eliminating SMT contention during CPU MoE and AVX-512 matmuls.
4. **3-Bit Code Reliability (`DRY=0`, `min_p=0.05`, `temp=0.2` on tool turns)**
   Disabling DRY repetition penalties prevents 3-bit quants from dropping `'0'` or `';'` tokens in code (`0` corruption hits).
5. **0-VRAM Vision (`--no-mmproj-offload`)**
   Loads `mmproj-BF16.gguf` into system RAM instead of VRAM, preserving the full MoE cache budget on 8 GB GPUs.
6. **Universal Go Guard Proxy (`internal/guard`)**
   Enforces agent-agnostic **42K auto-compaction**, **depth-aware `thinking_budget_tokens` (`8196 -> 4096 -> 2048`)**, **>12K tool-output trimming**, **`reasoning_effort` sanitization** (`"max"` → `"xhigh"`), and **3-strike loop breaking**, with immediate `r.Context().Done()` cancellation on aborted client requests.

---

## Hardware Compatibility & Scaling Guide

| Tier | Hardware | Recommended Quant & Env Overrides | Notes |
|---|---|---|---|
| **Minimum / Tested Baseline** | **8 GB VRAM** (RTX 5050 Laptop `sm_120` / 4060 / 3070)<br>**22–24 GB RAM** + NVMe SSD | `UD-IQ3_XXS` (default)<br>`MOE_CACHE_MIB=3450` (auto-clamped `>=512 MiB` free)<br>`CTX=65000`, `KV_TYPE_K=q8_0`, `KV_TYPE_V=q4_0` | Verified **42.5 tok/s** AC TG, **100.0%** coding pass rate. |
| **Mid-Range** | **12–16 GB VRAM**<br>**32 GB RAM** + NVMe SSD | `UD-IQ3_XXS`, `UD-Q3_K_XL`, or `UD-IQ4_XS`<br>`MOE_CACHE_MIB=8000`–`11000`<br>`CTX=65000`–`102400` | Higher VRAM MoE cache hit rate and larger context headroom. |
| **High-End** | **24 GB+ VRAM**<br>**32–64 GB RAM** | `UD-Q4_K_XL`<br>`MOE_CACHE_MIB=14000+` (or `CPU_MOE=0` when full model fits in VRAM) | Near-full or full GPU-resident MoE execution. |

> [!TIP]
> On **RTX 30xx / 40xx / 50xx**, `./qwen4ctl install` defaults to `CUDA_ARCH=native`. For Blackwell (`sm_120`) laptops, CUDA Toolkit **>= 12.8** is required (`CUDA_ARCH=120 ./qwen4ctl install` pins `sm_120`).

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
```

<details>
<summary><strong><code>qwen4ctl</code> CLI & Test Reference</strong></summary>

| Command | Description |
|---|---|
| `./qwen4ctl run [--no-guard]` | Cleanup GPU, tune perf, generate `models.ini`, and launch router (`:4027`) + guard proxy (`:4026`) |
| `./qwen4ctl probe` | Preflight check, generate `models.ini`, and print resolved `llama-server` command |
| `./qwen4ctl watch` | Live 2s terminal + CSV monitor (decode tok/s, RAM, swap, VRAM, SM clock, temp) |
| `./qwen4ctl api-bench` | 1 warm-up + 5 measured 4K streaming runs with background GPU sampling (logs CSV) |
| `./qwen4ctl telemetry` | One-shot snapshot of GPU, RAM, and `llama-server` `/metrics` |
| `./qwen4ctl health` | Query `/health` on `127.0.0.1:4026` |
| `./qwen4ctl install` | Clone/update mainline `llama.cpp` and build `llama-server`, `llama-bench`, `llama-cli` |
| `./qwen4ctl download` | Download `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ3_XXS`) |
| `./qwen4ctl download-vision` | Download `mmproj-BF16.gguf` for 0-VRAM CPU vision |
| `go test -v ./...` | Run all Go unit tests (`hardware`, `preset`, `guard`) |

</details>

---

## Coding Agent Setup Guide

Point any OpenAI-compatible coding agent to the local guard proxy:

- **Base URL:** `http://127.0.0.1:4026/v1`
- **Model ID:** `Qwen 4 - 35B`
- **API Key:** `sk-local` (any non-empty string unless `QWEN4_API_KEY` is set)

> [!WARNING]
> If your environment sets `HTTP_PROXY` / `HTTPS_PROXY`, bypass it for localhost so agent requests don't route through an external proxy:
> ```bash
> export NO_PROXY="127.0.0.1,localhost"
> export no_proxy="127.0.0.1,localhost"
> ```

<details>
<summary><strong>Agent-Specific Snippets (OpenCode, Cline / Roo Code, Hermes, Aider)</strong></summary>

- **OpenCode (`opencode.json`):** Set provider `baseURL` to `http://127.0.0.1:4026/v1` and model to `Qwen 4 - 35B`.
- **Cline / Roo Code:** API Provider = `OpenAI Compatible`, Base URL = `http://127.0.0.1:4026/v1`, Model ID = `Qwen 4 - 35B`, API Key = `sk-local`.
- **Hermes Agent:** Configure `OPENAI_BASE_URL=http://127.0.0.1:4026/v1` and `OPENAI_API_KEY=sk-local` with model `Qwen 4 - 35B`.
- **Aider:**
  ```bash
  NO_PROXY=127.0.0.1,localhost aider \
    --openai-api-base http://127.0.0.1:4026/v1 \
    --openai-api-key sk-local \
    --model "openai/Qwen 4 - 35B"
  ```

</details>

---

## Troubleshooting

- **CUDA `nvcc` not found during `install`:** Export `CUDACXX=/usr/local/cuda/bin/nvcc` (or your CUDA >= 12.8 path) and re-run `./qwen4ctl install`.
- **Localhost connection errors (`502` / timeout):** Ensure `NO_PROXY=127.0.0.1,localhost` is set in the shell running your coding agent.
- **High swap usage after long sessions:** Lower swappiness (`sudo sysctl -w vm.swappiness=10`).
- **Need raw `llama-server` behavior:** Run `./qwen4ctl run --no-guard`.

---

## License

Released under the [MIT License](LICENSE).
