# qwen4-rtx5050-setup

Run **Qwen4-35B-A3B (`UD-IQ3_XXS`)** with **65K context**, **0-VRAM CPU Vision**, and a zero-dependency **Universal Guard Proxy (`:4026`)** on an **8 GB VRAM / 22–24 GB RAM** Linux laptop.

Instead of OOM-ing or thrashing swap, `qwen4.sh` keeps Qwen4's 20B Engram table memory-mapped lazily on NVMe SSD (`--load-mode mmap --lazy-mode on` + `per_layer_token_embd=CPU`), caches hot MoE experts in VRAM (`--moe-cache-mib`), routes cold MoE cache misses to physical CPU cores (`--moe-cache-cpu-share`), and offloads `mmproj-BF16.gguf` to CPU (`--no-mmproj-offload`) so vision costs **0 MiB of VRAM**.

---

## Hardware Requirements & Scaling

| Tier | Hardware | Recommended Quant & Flags | Verified / Expected Performance |
|---|---|---|---|
| **Minimum / Tested Baseline** | **8 GB VRAM** (e.g. RTX 5050 Laptop `sm_120`)<br>**22–24 GB RAM** + **NVMe SSD** | `UD-IQ3_XXS` (default)<br>`MOE_CACHE_MIB=3450` (auto-clamped)<br>`CTX=65000`, `KV=q8_0/q4_0` | **38.4–41.5 tok/s** TG (up to **43.2 tok/s** short prompt)<br>**359.6 tok/s** 4K PP<br>**96.7%–100%** coding pass rate (`65K` ctx) |
| **Mid-Range** | **12–16 GB VRAM**<br>**32 GB RAM** + NVMe SSD | `UD-IQ3_XXS`, `UD-Q3_K_XL`, or `UD-IQ4_XS`<br>`MOE_CACHE_MIB=8000` to `11000`<br>`CTX=65000`–`102400` | Higher MoE cache hit rate, fewer PCIe/CPU misses, faster multi-turn prompt eval |
| **High-End** | **24 GB+ VRAM**<br>**32–64 GB RAM** | `UD-Q4_K_XL`<br>`MOE_CACHE_MIB=14000+` (or `CPU_MOE=0` for full VRAM offload when model fits) | Near-full or full GPU-resident MoE execution with maximum decode & PP throughput |

> **Note:** On **NVIDIA Blackwell (`sm_120`)**, CUDA Toolkit **>= 12.8** is required. By default `qwen4.sh install` uses `CUDA_ARCH=native` (works out of the box on RTX 30xx/40xx/50xx), and you can pin `CUDA_ARCH=120` explicitly if needed. Physical primary CPU cores are auto-detected via `CPU_MASK=auto` (`lscpu -e=CPU,CORE` with sysfs fallback).

---

## Architecture

```text
Coding Agent (OpenCode / Cline / Aider / Hermes / Roo / Claude Code)
        │  http://127.0.0.1:4026/v1  (Model: "Qwen 4 - 35B")
        ▼
:4026  qwen4_guard.py  (Python 3 stdlib only — zero external deps)
  ├─ Auto-Compact (42K): summarizes middle turns when prompt exceeds 42,000 tokens
  ├─ Depth Budget:       scales thinking_budget_tokens by agent depth (8196 / 4096 / 2048)
  ├─ Loop Breaker:       catches consecutive identical tool calls & breaks agent loops
  └─ Sanitizer:          maps reasoning_effort="max" -> "xhigh", trims >12K tool outputs,
                         clamps max_tokens, applies coding-turn sampling (temp=0.2, min_p=0.05)
        │
        ▼
:4027  llama-server Router  (--models-max 1, CUDA + SSD Lazy Engram + 0-VRAM Vision)
  ├─ Qwen 4 - 35B (loaded on startup: 65K ctx, mmap lazy Engram, CPU mmproj-BF16)
  └─ Optional on-demand small models in $HOME/models/models-guff (if present):
       Spark X - 4B | MiniCPM - 2B | LFM 2.5 - 1.7B
```

To bypass the guard proxy and expose `llama-server` directly on `:4026`, run `GUARD=0 ./qwen4.sh run`.

---

## Step-by-Step Quickstart

### 1. Clone & Build `llama.cpp`
```bash
git clone https://github.com/<your-username>/qwen4-rtx5050-setup.git
cd qwen4-rtx5050-setup

# Installs build deps and compiles mainline llama.cpp in ~/llama.cpp-qwen4
./qwen4.sh install
# Optional: pin Blackwell sm_120 explicitly
# CUDA_ARCH=120 ./qwen4.sh install
```

### 2. Download Model & 0-VRAM Vision Projector
```bash
# Downloads unsloth/Qwen4-35B-A3B-GGUF (UD-IQ3_XXS, ~28.7 GB) to ~/models/Qwen4-35B-A3B-UD-IQ3_XXS
./qwen4.sh download

# Optional: Downloads mmproj-BF16.gguf (~903 MB) for 0-VRAM CPU vision
./qwen4.sh download-vision
```

### 3. Launch the Server
```bash
# Verify system, VRAM budget, and generated router preset without launching
./qwen4.sh probe

# Start llama-server router (:4027) + qwen4_guard.py (:4026)
./qwen4.sh run
```

All paths are configurable via environment variables (`MODEL_DIR`, `MODELS_GUFF_DIR`, `QWEN4_LLAMA_ROOT`, `PORT`, `UPSTREAM_PORT`, `MOE_CACHE_MIB`, `CTX`, `CUDA_ARCH`, `CPU_MASK`).

---

## Coding Agent Integration

Point any OpenAI-compatible coding agent (**OpenCode**, **Cline**, **Roo**, **Aider**, **Hermes**, etc.) to the local guard endpoint:

```text
Base URL: http://127.0.0.1:4026/v1
Model:    Qwen 4 - 35B
API Key:  sk-local (any non-empty string unless QWEN4_API_KEY is set)
```

If your shell uses an HTTP/HTTPS proxy, bypass it for localhost so requests don't route externally:

```bash
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"
```

---

## Verification & Benchmarking Tools

All benchmark outputs in `benchmarks/` were recorded on the 8 GB RTX 5050 Laptop baseline:

| Command | Purpose | Verified Results (`benchmarks/`) |
|---|---|---|
| `./qwen4.sh watch` | Live session monitor: decode tok/s vs RAM, page-cache, swap, GPU throttle, and CPU residency; `Ctrl-C` prints summary | Real-time telemetry during agent sessions |
| `./qwen4.sh api-bench` | 1 warm-up + 5 measured streaming `/v1/chat/completions` runs; logs CSV (`ttft_s`, `pp_tps`, `tg_tps`, `majflt_delta`, `vram_used_mib`) | **41.2–43.2 tok/s** TG on short prompts ([`api_bench_20261205_182404.csv`](benchmarks/api_bench_20261205_182404.csv)); up to **359.6 tok/s** 4K PP & **38.4 tok/s** 4K TG |
| `./qwen4.sh quality-bench` | Unit-tested coding tasks + zeros/semicolons corruption canary + median tok/s; appends to `quality_results.csv` | **96.7%** (`29/30`, `41.5 tok/s`) baseline & **100.0%** (`12/12`) guard-verified, **100%** canary lines, **0** corruption hits ([`quality_results.csv`](benchmarks/quality_results.csv)) |
| `./qwen4.sh guard-selftest` | Offline unit tests for `qwen4_guard.py` (sanitizer, compaction, depth budget, loop breaker) | **All assertions pass** (no server required) |
| `./qwen4.sh quality-selftest` | Offline self-test for `qwen4_quality.py` harness | **All assertions pass** (no server required) |

---

## License

[MIT](LICENSE)
