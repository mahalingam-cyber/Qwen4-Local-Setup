<div align="center">

# Qwen4-Local-Setup

**Run `Qwen4-35B-A3B` (`65K` context) + `0-VRAM` Vision + Universal Coding-Agent Guard Proxy on an 8 GB VRAM / 24 GB RAM Linux Laptop**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![OS: Ubuntu 26.04 / Linux](https://img.shields.io/badge/OS-Ubuntu%2026.04%20%7C%20Linux-E95420.svg)](https://ubuntu.com/)
[![CUDA: sm_120 / native](https://img.shields.io/badge/CUDA-sm__120%20%7C%20native-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Hardware: 8 GB VRAM + 24 GB RAM](https://img.shields.io/badge/Hardware-8%20GB%20VRAM%20%2B%2024%20GB%20RAM-6f42c1.svg)](#hardware-compatibility--scaling-guide)
[![Peak Speed: 45.5 tok/s](https://img.shields.io/badge/Peak%20Speed-45.5%20tok%2Fs-brightgreen.svg)](#verified-benchmarks)

</div>

---

## Key Highlights

- **35B MoE on 8 GB VRAM:** Runs `Qwen4-35B-A3B` (`UD-IQ3_XXS`, ~28.7 GB) at **`38.4–45.5 tok/s`** without OOMing or thrashing swap by keeping the 20B Engram table lazily memory-mapped on NVMe SSD.
- **0-VRAM Vision:** Offloads `mmproj-BF16.gguf` (903 MB) to system RAM via `--no-mmproj-offload`, adding **0 MiB** of VRAM overhead while preserving full multimodal support.
- **Universal Coding-Agent Guard (`:4026`):** Zero-dependency Python 3 stdlib proxy (`qwen4_guard.py`) that adds **42K auto-compaction**, **depth-aware thinking budgets**, **tool-output trimming**, **loop breaking**, and **sampling hardening** for any OpenAI-compatible client.
- **On-Demand Multi-Model Router (`:4027`):** Loads `Qwen 4 - 35B` at startup and optionally serves `Spark X - 4B`, `MiniCPM - 2B`, and `LFM 2.5 - 1.7B` on demand (`--models-max 1`) when present in `$HOME/models/models-guff`.
- **Portable & Reproducible:** Auto-detects CUDA architecture (`CUDA_ARCH=native`) and physical CPU cores (`CPU_MASK=auto` via `lscpu -e=CPU,CORE`), with built-in throughput and coding-quality benchmark harnesses.

---

## System Architecture

```mermaid
flowchart LR
    A["Coding Agents<br/>(OpenCode / Cline / Aider / Hermes / Claude Code)"] -->|"http://127.0.0.1:4026/v1<br/>Model: Qwen 4 - 35B"| G

    subgraph G["qwen4_guard.py (:4026 — Python 3 stdlib)"]
        G1["Parameter Sanitizer<br/>(reasoning_effort: max -> xhigh, max_tokens clamp)"]
        G2["42K Auto-Compaction<br/>& >12K Tool-Output Trimming"]
        G3["Depth Thinking Budget<br/>(8196 -> 4096 -> 2048)"]
        G4["Coding-Turn Sampling<br/>(temp=0.2, min_p=0.05) + Loop Breaker"]
    end

    G -->|"http://127.0.0.1:4027/v1"| R

    subgraph R["llama-server Router (:4027 — --models-max 1)"]
        M1["Qwen 4 - 35B (Startup)<br/>SSD Lazy Engram (mmap) + 3450–3520 MiB VRAM MoE Cache<br/>+ CPU 0-VRAM Vision (mmproj-BF16)"]
        M2["Optional On-Demand Models<br/>Spark X - 4B | MiniCPM - 2B | LFM 2.5 - 1.7B"]
    end
```

> [!NOTE]
> Need raw `llama-server` without the guard proxy? Launch with `GUARD=0 ./qwen4.sh run` to expose the router directly on `http://127.0.0.1:4026`.

---

## Verified Benchmarks

All measurements below were recorded on the **8 GB RTX 5050 Laptop (`sm_120`) + Ryzen 7 260 (8C/16T) + 22.3 GiB RAM + NVMe SSD** baseline.

### Throughput & Latency (`api-bench`)

| Workload / Milestone | Context | Prompt Tokens | Median PP | Median TG | Peak TG | VRAM Used | Source |
|---|---:|---:|---:|---:|---:|---:|---|
| **16K Peak Baseline** | 16K | 4K | — | — | **45.56 tok/s** | < 8 GiB | Tuned 16K sweep |
| **80K 4K-Prompt (Text-Only)** | 80K | ~4K | 340.97 tok/s | **38.48 tok/s** | 40.66 tok/s | 7,377 MiB | [`api_bench_20261204_151047.csv`](benchmarks/api_bench_20261204_151047.csv) |
| **80K 4K-Prompt + 0-VRAM Vision** | 80K | ~4K | **359.62 tok/s** | **38.36 tok/s** | 38.67 tok/s | 7,377 MiB | [`api_bench_20261204_153046.csv`](benchmarks/api_bench_20261204_153046.csv) |
| **Final Tuned Short-Prompt (`65K`)** | 65K | 61 | 58.71 tok/s | **42.58 tok/s** | **43.17 tok/s** | **7,095 MiB** | [`api_bench_20261205_182404.csv`](benchmarks/api_bench_20261205_182404.csv) |

### Coding Quality & Corruption Canary (`quality-bench`)

| Run Label | Thinking | Temp | `min_p` | Pass Rate | Canary Lines | Corruption Hits | Median TG | Source |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `baseline_min005_t02` | `off` | `0.2` | `0.05` | **96.7%** (`29/30`) | **100%** | **0** | **41.5 tok/s** | [`quality_results.csv`](benchmarks/quality_results.csv) |
| `guard_verify` (through `:4026`) | `off` | `0.2` | `0.05` | **100.0%** (`12/12`) | **100%** | **0** | 36.5 tok/s | [`quality_results.csv`](benchmarks/quality_results.csv) |

---

## Engineering Rationale ("Why Every Setting Matters")

1. **NVMe SSD Lazy Engram (`--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`)**
   Qwen4-35B-A3B stores a ~20B Engram token-embedding table. Keeping `mmap` enabled with `--lazy-mode on` and pinning `per_layer_token_embd=CPU` leaves cold embedding pages on NVMe SSD instead of locking 20+ GB into RAM, keeping a 22–24 GB laptop responsive without swap thrashing.
2. **Empirical MoE Cache + CPU Share (`--moe-cache-mib 3450..3520 --moe-cache-cpu-share 0.95`)**
   Hot MoE experts stay resident in the remaining ~3.5 GiB of GDDR7 VRAM, while cold cache misses are computed on CPU (`0.95` share) rather than stalling across a PCIe 4.0 x8 bus.
3. **Physical Core Pinning (`CPU_MASK=auto` via `lscpu -e=CPU,CORE`)**
   Automatically selects one primary thread per physical core (reserving a core for OS/GPU/NVMe IRQs), eliminating SMT contention during CPU MoE and AVX-512 matmuls.
4. **3-Bit Code Reliability (`DRY=0`, `min_p=0.05`, `temp=0.2` on tool turns)**
   Disabling DRY repetition penalties prevents 3-bit quants from dropping `'0'` or `';'` tokens in code (`0` corruption hits in `quality-bench`), while `qwen4_guard.py` tightens `temp=0.2` and `min_p=0.05` on tool continuations.
5. **0-VRAM Vision (`--no-mmproj-offload`)**
   Loads `mmproj-BF16.gguf` into system RAM instead of VRAM, preserving the full ~3.5 GiB MoE cache budget on 8 GB GPUs.
6. **Universal Guard Proxy (`qwen4_guard.py`)**
   Provides agent-agnostic **42K auto-compaction**, **depth-aware `thinking_budget_tokens` (`8196 -> 4096 -> 2048`)**, **>12K tool-output trimming**, **`reasoning_effort` sanitization** (`"max"` → `"xhigh"`), and **identical tool-call loop breaking** before requests ever hit `llama-server`.

---

## Hardware Compatibility & Scaling Guide

| Tier | Hardware | Recommended Quant & Env Overrides | Notes |
|---|---|---|---|
| **Minimum / Tested Baseline** | **8 GB VRAM** (RTX 5050 Laptop `sm_120` / 4060 / 3070)<br>**22–24 GB RAM** + NVMe SSD | `UD-IQ3_XXS` (default)<br>`MOE_CACHE_MIB=3450` (auto-clamped)<br>`CTX=65000`, `KV_TYPE_K=q8_0`, `KV_TYPE_V=q4_0` | Verified **38.4–45.5 tok/s** TG, **96.7%–100%** coding pass rate. |
| **Mid-Range** | **12–16 GB VRAM**<br>**32 GB RAM** + NVMe SSD | `UD-IQ3_XXS`, `UD-Q3_K_XL`, or `UD-IQ4_XS`<br>`MOE_CACHE_MIB=8000`–`11000`<br>`CTX=65000`–`102400` | Higher VRAM MoE cache hit rate and larger context headroom. |
| **High-End** | **24 GB+ VRAM**<br>**32–64 GB RAM** | `UD-Q4_K_XL`<br>`MOE_CACHE_MIB=14000+` (or `CPU_MOE=0` when full model fits in VRAM) | Near-full or full GPU-resident MoE execution. |

> [!TIP]
> On **RTX 30xx / 40xx / 50xx**, `./qwen4.sh install` defaults to `CUDA_ARCH=native`. For Blackwell (`sm_120`) laptops, CUDA Toolkit **>= 12.8** is required (you can also pin `CUDA_ARCH=120 ./qwen4.sh install`).

---

## Quickstart & CLI Reference

### 1. Install, Download, and Run

```bash
git clone https://github.com/<your-username>/Qwen4-Local-Setup.git
cd Qwen4-Local-Setup

# 1. Install build deps & compile mainline llama.cpp into ~/llama.cpp-qwen4
./qwen4.sh install

# 2. Download Qwen4-35B-A3B UD-IQ3_XXS (~28.7 GB) to ~/models/Qwen4-35B-A3B-UD-IQ3_XXS
./qwen4.sh download

# 3. Optional: Download mmproj-BF16.gguf (~903 MB) for 0-VRAM CPU vision
./qwen4.sh download-vision

# 4. Launch llama-server router (:4027) + qwen4_guard.py (:4026)
./qwen4.sh run
```

<details>
<summary><strong>Full CLI & Benchmark Command Reference</strong></summary>

| Command | Description |
|---|---|
| `./qwen4.sh probe` | Run preflight checks, generate `models.ini`, and print resolved `llama-server` command |
| `./qwen4.sh run` | Start 4-model router (`:4027`) + guard proxy (`:4026`) |
| `GUARD=0 ./qwen4.sh run` | Bypass guard proxy and expose `llama-server` directly on `:4026` |
| `./qwen4.sh run-single` | Launch single-model `Qwen 4 - 35B` without the router |
| `./qwen4.sh watch` | Live telemetry monitor (decode tok/s vs RAM, page-cache, swap, GPU throttle) |
| `BENCH_PROMPT_TOKENS=4096 ./qwen4.sh api-bench` | 1 warm-up + 5 measured streaming `/v1/chat/completions` runs (logs CSV) |
| `./qwen4.sh quality-bench` | Unit-tested coding tasks + corruption canary + median tok/s |
| `./qwen4.sh guard-selftest` | Offline unit tests for `qwen4_guard.py` |
| `./qwen4.sh quality-selftest` | Offline self-test for `qwen4_quality.py` |
| `./qwen4.sh syscheck` | Print CPU, RAM, GPU, CUDA, and `llama-server` status |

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

- **CUDA `nvcc` not found during `install`:** Export `CUDACXX=/usr/local/cuda/bin/nvcc` (or your CUDA >= 12.8 path) and re-run `./qwen4.sh install`.
- **Localhost connection errors (`502` / timeout):** Ensure `NO_PROXY=127.0.0.1,localhost` is set in the shell running your coding agent.
- **High swap usage after long sessions:** Lower swappiness (`sudo sysctl -w vm.swappiness=10`) or launch with `CLEAR_SWAP=1 ./qwen4.sh run`.
- **Need raw `llama-server` behavior:** Run `GUARD=0 ./qwen4.sh run` to disable `qwen4_guard.py`.

---

## License

Released under the [MIT License](LICENSE).
