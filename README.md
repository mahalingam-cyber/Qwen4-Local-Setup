<div align="center">

# Qwen4-Local-Setup

**v4.1.3 (Pure Go): Universal Local Agent Gateway — `qwen4ctl` Single-Binary Launcher, 100K Context, Append-Only KV-Cache + Instant Epoch Masking (`< 20 ms`), 1-URL Unified MCP Hub (`:4026/mcp`), Self-Healing Guard Proxy & React/Tailwind Dashboard for `Qwen4-35B-A3B` on 8 GB VRAM / 24 GB RAM**

[![v4.1.3 Pure Go](https://img.shields.io/badge/v4.1.3-Pure%20Go%20(Zero%20Deps)-00ADD8.svg)](go.mod)
[![Decode: 36.2–39.7 tok/s](https://img.shields.io/badge/Decode-36.2--39.7%20tok%2Fs-brightgreen.svg)](#verified-benchmarks)
[![Context: 100K](https://img.shields.io/badge/Context-100K-blue.svg)](#verified-benchmarks)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA: sm_120 / native](https://img.shields.io/badge/CUDA-sm__120%20%7C%20native-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)

</div>

---

## Key Highlights (v4.1.3 Pure Go)

- **100% Pure Go Single Binary (`qwen4ctl`):** Built exclusively with the Go 1.22+ standard library (`go.mod` has zero external dependencies). The dashboard is embedded via `//go:embed`, so `go build` needs **no Node.js**.
- **35B MoE on 8 GB VRAM:** Runs `Qwen4-35B-A3B` (`UD-IQ3_XXS`, ~28.7 GB) at **`36.2–39.7 tok/s`** streaming SSE chunk throughput (mean `37.92`, median `37.71`, peak `39.73`) using NVMe SSD lazy Engram (`mmap`) + dynamic VRAM MoE caching.
- **100K Context:** `CTX=100000` default with `q8_0`/`q4_0` KV cache and unified KV.
- **Append-Only KV Preservation + Instant Two-Stage Epoch Masking (`< 20 ms`):** Below `COMPACT_AT=30000`, historical `role:"tool"` messages and `messages[0]` are **never mutated**, keeping `llama-server`'s KV prefix cache warm across normal turns (and Turn-1 restored project memory is appended to the end of the Turn-1 user message). At `>= 30000` tokens:
  - **Stage A (Observation Masking):** Offloads old `role:"tool"` outputs (`> 4,000` chars, `> 2` messages old) verbatim to `~/.cache/qwen4-archive/<session_id>/tool_<id>.txt` and masks inline payloads to compact `recall_archive` pointer stubs while preserving the full reasoning/action chain.
  - **Stage B (Zero-LLM Binding-State Seed):** Only if still `>= 30000` after Stage A, appends dropped middle turns verbatim to `archive.jsonl` and extracts a deterministic Binding-State Seed (`< 3,500` chars, **0 LLM calls**, `< 20 ms`), leaving `messages[0]` and the last 4 turns untouched.
- **1-URL Unified MCP Hub (`POST http://127.0.0.1:4026/mcp`):** Exposes `get_runtime_health` and ranked `recall_archive` locally, and transparently discovers/proxies `repo_map`, `search_symbols`, and `get_slice` from `QWEN4_CODE_INDEX_MCP` (default `http://127.0.0.1:4028/mcp`, 60s tool-list cache, graceful fallback to the 2 local tools if `:4028` is down).
- **0-VRAM Vision:** Offloads `mmproj-BF16.gguf` (903 MB) to system RAM via `--no-mmproj-offload`, adding **0 MiB** of VRAM overhead.
- **React/Tailwind Live Dashboard (`http://127.0.0.1:4026/dashboard`):** TypeScript + React + Tailwind UI embedded in the binary, polling `GET /api/guard/status` (SSE-backed) with rolling sparklines, runtime `guard_enabled` / `compact_at` controls (`POST /api/guard/config`), 1-click router model switching, project-memory viewer, log tail, streaming prompt playground, and 10 color themes.
- **Self-Healing Tool-Call Validator:** Inspects non-streaming `tool_calls[].function.arguments` with `json.Valid` and automatically retries malformed tool-call JSON once at `temperature=0.1`, with zero buffering delay on SSE streams.
- **Persistent Project Memory (`qwen4ctl memory list|clear`):** Saves compacted summaries per workspace under `~/.cache/qwen4-memory` and restores `[Restored Project Memory]` on new sessions (< 7 days old).
- **Systemd User Service (`qwen4ctl service install|start|stop|status|logs`):** Installs and manages `qwen4ctl.service` as a background daemon under `systemd --user`.
- **Optional Cloud Escalation:** Disabled by default; opt in via `CLOUD_API_URL` / `CLOUD_API_KEY` / `CLOUD_MODEL` (`CLOUD_ON_LOOP=true`) to escalate a single turn on `"model": "cloud-escalate"` or 3-strike loop break.

---

## System Architecture

```mermaid
flowchart LR
    A["Coding Agent<br/>(OpenCode / Cline / Aider / Hermes / Claude Code)"] -->|"http://127.0.0.1:4026/v1<br/>Model: Qwen 4 - 35B"| G
    A -.->|"Web UI: /dashboard<br/>MCP: POST /mcp"| G

    subgraph G["qwen4ctl (:4026 — Pure Go Guard Proxy, stdlib only)"]
        G1["Sanitizer + Self-Healing Tool Validator<br/>(reasoning_effort, max_tokens, JSON retry)"]
        G2["Append-Only 0->30K + Two-Stage Epoch<br/>(Stage A: tool offload -> ~/.cache/qwen4-archive/<br/>Stage B: <20ms deterministic seed)"]
        G3["Depth Thinking Budget (8196 -> 4096 -> 2048)<br/>+ 3-Strike Loop Breaker"]
        G4["Embedded Dashboard (/dashboard)<br/>1-URL Unified MCP Hub (/mcp)<br/>(health, recall_archive, code-index proxy)"]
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

All measurements below were recorded on the **8 GB RTX 5050 Laptop (`sm_120`) + Ryzen 7 260 (8C/16T) + 22.3 GiB RAM + NVMe SSD** baseline, AC power, `vm.swappiness=10`.

### Throughput & Latency at 100K Context (`./qwen4ctl api-bench`)

| Run | Context | Prompt | TTFT | PP (est. tok/s) | TG (SSE chunks/s) | VRAM Used | Source |
|---|---:|---:|---:|---:|---|---:|---|
| **v4.0 Post-Reboot (`vm.swappiness=10`)** | 100K | 4K | **0.16s–0.18s** (warm) | 21,153–23,926 | **36.58–39.48** (median `38.49`, mean `38.07`, peak `39.48`) | **7,037 MiB** | [`api_bench_20261205_224004.csv`](benchmarks/api_bench_20261205_224004.csv) |
| **v4.0 AC-Power** | 100K | 4K | **0.16s–0.20s** (warm) | 18,974–23,478 | **36.18–39.73** (median `36.92`, mean `37.77`, peak `39.73`) | **6,933 MiB** | [`api_bench_20261205_203554.csv`](benchmarks/api_bench_20261205_203554.csv) |

Across all 10 measured runs: **mean `37.92 tok/s`**, median `37.71`, range `36.18–39.73`, warm-prefix TTFT `0.16s–0.20s`. Note: `./qwen4ctl api-bench` measures streaming SSE chunk throughput (`(chunks - 1) / decode_s`) over a warm-prefix 4K prompt after 1 warm-up run.

### Historical (v2.0 AC, 65K context)

| Run Label | Thinking | Temp | Pass Rate | Canary Exact Lines | Corruption Hits | Median TG | Source |
|---|---|---:|---:|---:|---:|---:|---|
| `v2_go_ac` | `off` | `0.2` | 100.0% (`12/12`) | 100% | 0 | 42.5 tok/s | [`quality_results.csv`](benchmarks/quality_results.csv) |
| `v2_go_verify` | `off` | `0.2` | 100.0% (`12/12`) | 100% | 0 | 36.9 tok/s | [`quality_results.csv`](benchmarks/quality_results.csv) |

> The `42.5 tok/s` figure is from the **v2.0** quality harness at 65K context. The v4.0 release runs at 100K context and is benchmarked with `api-bench` above. `quality_results.csv` is kept as a historical record; the external `quality-bench` subcommand was removed so the repo stays 100% pure Go.

### MoE Cache Tuning

See [`benchmarks/moe-cache-tune.md`](benchmarks/moe-cache-tune.md): `3072 MiB @ CPU share 0.95–0.98` is fastest with the lowest host RAM on an 8 GB card (25.9s / 5.9 GiB vs 28.9s / 44.5 GiB at share 0).

All Go packages (`internal/archive`, `internal/hardware`, `internal/preset`, `internal/guard`, `internal/memory`, `internal/service`) are verified offline via `go test -race ./...`.

---

## Engineering Rationale & OS Tuning Tips

1. **NVMe SSD Lazy Engram (`--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`)** — Leaves cold embedding pages on NVMe SSD instead of locking 20+ GB into RAM.
2. **OS Tuning (`vm.swappiness=10`)** — Prevents the Linux kernel from aggressively swapping out `mmap`-backed Engram pages and active workspace caches under 22–24 GB RAM:
   ```bash
   sudo sysctl -w vm.swappiness=10
   # Persist across reboots:
   echo 'vm.swappiness=10' | sudo tee /etc/sysctl.d/99-qwen4.conf
   ```
3. **Empirical MoE Cache + CPU Share (`MOE_CACHE_MIB=3450`, `MOE_CACHE_CPU_SHARE=0.98`)** — Keeps hot MoE experts in VRAM (clamped dynamically with `>= 512 MiB` headroom) and computes cold misses on CPU. Written into `models.ini` as `moe-cache-mib` / `moe-cache-cpu-share`.
4. **Physical Core Pinning (`CPU_MASK=auto` via `lscpu -e=CPU,CORE`)** — Eliminates SMT contention during CPU MoE and AVX-512 matmuls.
5. **3-Bit Code Reliability (`DRY=0`, `min_p=0.05`, `temp=0.2` on tool turns + Self-Healing Validator)** — Prevents `'0'`/`.`/``;`` token drops and retries malformed tool-call JSON once at `temp=0.1`.
6. **0-VRAM Vision (`--no-mmproj-offload`)** — Loads `mmproj-BF16.gguf` into system RAM instead of VRAM.
7. **Append-Only KV-Cache + Unified MCP Hub** — `< 30K` stays strictly append-only (`messages[0]` and historical tool outputs untouched); `>= 30K` runs Stage A observation masking then `< 20 ms` zero-LLM Binding-State Seed compaction (`~/.cache/qwen4-archive/<session>/`), and `POST /mcp` serves all 5 tools (`get_runtime_health`, `recall_archive`, `repo_map`, `search_symbols`, `get_slice`) from one URL.

---

## Hardware Compatibility & Scaling Guide

| Tier | Hardware | Recommended Quant & Env Overrides | Notes |
|---|---|---|---|
| **Minimum / Tested Baseline** | **8 GB VRAM** (RTX 5050 Laptop `sm_120` / 4060 / 3070)<br>**22–24 GB RAM** + NVMe SSD | `UD-IQ3_XXS` (default)<br>`MOE_CACHE_MIB=3450` (auto-clamped `>=512 MiB` free)<br>`CTX=100000`, `KV_TYPE_K=q8_0`, `KV_TYPE_V=q4_0` | Verified **36.2–39.7 tok/s** streaming SSE throughput at 100K. |
| **Mid-Range** | **12–16 GB VRAM**<br>**32 GB RAM** + NVMe SSD | `UD-IQ3_XXS`, `UD-Q3_K_XL`, or `UD-IQ4_XS`<br>`MOE_CACHE_MIB=8000`–`11000`<br>`CTX=100000`–`131072` | Higher VRAM MoE cache hit rate and larger context headroom. |
| **High-End** | **24 GB+ VRAM**<br>**32–64 GB RAM** | `UD-Q4_K_XL`<br>`MOE_CACHE_MIB=14000+` (or `CPU_MOE=0` when full model fits in VRAM) | Near-full or full GPU-resident MoE execution. |

---

## Quickstart & CLI Reference

**Requirements:** Go **1.22+** (zero external Go modules) and CUDA Toolkit. Node.js is **only** needed if you want to rebuild the dashboard (`make ui`); the committed `internal/guard/dist/` is embedded by `go build`.

```bash
git clone https://github.com/mahalingam-cyber/Qwen4-Local-Setup.git
cd Qwen4-Local-Setup

# 1. Build the single Go binary (qwen4ctl) — no Node.js required
make build

# 2. Install build deps & compile llama.cpp (pinned to LLAMA_REF=fac2b15; set LLAMA_REF=master for tip) into ~/llama.cpp-qwen4
./qwen4ctl install

# 3. Download Qwen4-35B-A3B UD-IQ3_XXS (~28.7 GB) to ~/models/Qwen4-35B-A3B-UD-IQ3_XXS
./qwen4ctl download

# 4. Optional: Download mmproj-BF16.gguf (~903 MB) for 0-VRAM CPU vision
./qwen4ctl download-vision

# 5. Launch llama-server router (:4027) + Go Guard Proxy (:4026)
./qwen4ctl run
# Open http://127.0.0.1:4026/dashboard in your browser
```

> Optional dashboard rebuild after editing `web/src/`: `make ui` (runs `npm install && npm run build`, output → `internal/guard/dist/`).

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
| `go test -race ./...` | Run all Go unit tests (`archive`, `hardware`, `preset`, `guard`, `memory`, `service`) |

**Built-in HTTP / MCP Endpoints on `:4026`:**
- `GET http://127.0.0.1:4026/dashboard` — Embedded React/Tailwind Live Control Dashboard
- `GET http://127.0.0.1:4026/api/guard/status` — Live JSON telemetry (Guard stats incl. `ctx`, GPU, RAM/Swap, tok/s)
- `POST http://127.0.0.1:4026/api/guard/config` — Runtime update of `guard_enabled` (`bool`) and `compact_at` (`16000..60000`)
- `POST http://127.0.0.1:4026/mcp` — Unified MCP Hub JSON-RPC 2.0 (`initialize`, `tools/list`, `tools/call` → `get_runtime_health`, `recall_archive`, plus proxied `repo_map`, `search_symbols`, `get_slice` from `QWEN4_CODE_INDEX_MCP`)

**v4.1 Env Vars:**
- `CTX` (default `100000`) — context window
- `COMPACT_AT` / `GUARD_COMPACT_AT` (default `30000`) — Stage A/B epoch compaction threshold
- `QWEN4_ARCHIVE_DIR` (default `~/.cache/qwen4-archive`) — verbatim archive root
- `QWEN4_CODE_INDEX_MCP` (default `http://127.0.0.1:4028/mcp`) — upstream code-index-mcp URL for the Unified MCP Hub
- `MOE_CACHE_MIB` (default `3450`), `MOE_CACHE_CPU_SHARE` (default `0.98`)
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
- **Unified MCP Hub URL:** `http://127.0.0.1:4026/mcp` (`get_runtime_health`, `recall_archive`, `repo_map`, `search_symbols`, `get_slice`)

> [!WARNING]
> If your environment sets `HTTP_PROXY` / `HTTPS_PROXY`, bypass it for localhost so agent requests don't route through an external proxy:
> ```bash
> export NO_PROXY="127.0.0.1,localhost"
> export no_proxy="127.0.0.1,localhost"
> ```

---

## License

Released under the [MIT License](LICENSE).
