<div align="center">

# Qwen4-Local-Setup

**v6.0.0 (Pure Go): Universal Local Agent Gateway — `qwen4ctl` Single-Binary Launcher, PolyStrata (`Qwen4-35B-A3B` `UD-Q3_K_XL` + Vision) Default Backend (`llama-server` Fallback), 80K Context, 40K Lossless Sticky Epoch Compaction (`< 20 ms`), Cross-Restart Slot Persistence, BM25 Lossless Archive, 1-URL Unified MCP Hub (`:4026/mcp`), Per-Turn JSONL Traces, Automated Eval Scorecard & React/Tailwind Dashboard on 8 GB VRAM / 24 GB RAM**

[![v6.0.0 Pure Go](https://img.shields.io/badge/v6.0.0-Pure%20Go%20(Zero%20Deps)-00ADD8.svg)](go.mod)
[![Backend: PolyStrata](https://img.shields.io/badge/Backend-PolyStrata%20UD--Q3__K__XL-8b5cf6.svg)](BENCHMARKS.md)
[![Context: 80K](https://img.shields.io/badge/Context-80K-blue.svg)](BENCHMARKS.md)
[![CI](https://img.shields.io/badge/CI-go%20vet%20%2B%20race%20test-success.svg)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

---

## System Architecture

```mermaid
flowchart LR
    A["Coding Agent<br/>(OpenCode / Cline / Aider / Hermes / Claude Code)"] -->|"http://127.0.0.1:4026/v1<br/>Model: Qwen 4 - 35B"| G
    A -.->|"Dashboard: /dashboard<br/>MCP: POST /mcp<br/>Traces: /api/guard/traces"| G

    subgraph G["qwen4ctl (:4026 — Pure Go Guard Proxy, stdlib only)"]
        G1["Security Gate + Self-Heal<br/>(Loopback Host/Origin/JSON CT, tool JSON retry)"]
        G2["Append-Only 0->40K + Sticky Epoch<br/>(Stage A: ~/.cache/qwen4-archive/<br/>Stage B: <20ms seed + BM25 code recall)"]
        G3["Cross-Restart KV Slots + Async Traces<br/>(~/.cache/qwen4-slots, ~/.cache/qwen4-traces)"]
        G4["Embedded Dashboard (/dashboard)<br/>1-URL MCP Hub (/mcp + <tool_data> isolation)"]
    end

    G -->|"http://127.0.0.1:4027/v1 (Proxy: nil)<br/>SSE Keepalive + Context Cancel"| R
    G -.->|"POST :child_port/slots/0?action=save|restore"| S["Slot Cache<br/>(~/.cache/qwen4-slots/*.slot)"]
    G -.->|"Optional MCP Sidecar (:4028)<br/>(repo_map, search_symbols, get_slice)"| M["code-index-mcp"]
    G -.->|"Optional 1-turn fallback<br/>(CLOUD_API_URL + CLOUD_API_KEY)"| C["Cloud LLM API<br/>(Disabled by default)"]

    subgraph R["PolyStrata (:4027 Default) / llama-server (Fallback)"]
        M1["Qwen 4 - 35B (UD-Q3_K_XL + Vision, 80K)<br/>Transparent Aliasing & Live TPS<br/>Fallback: QWEN4_BACKEND=llamacpp"]
        M2["Optional On-Demand Models (llamacpp)<br/>Spark X - 4B | MiniCPM - 2B | LFM 2.5 - 1.7B"]
    end
```

> [!NOTE]
> Need raw `llama-server` without the guard proxy? Launch with `./qwen4ctl run --no-guard` (or `GUARD=0 ./qwen4ctl run`) to expose the router directly on `http://127.0.0.1:4026`.

---

## Key Capabilities (`v6.0.0`)

- **100% Pure Go Single Binary (`qwen4ctl`):** Built exclusively with the Go 1.22+ standard library (`go.mod` has zero external dependencies). The dashboard is embedded via `//go:embed`, so `go build` needs **no Node.js**.
- **PolyStrata Default Backend (`UD-Q3_K_XL` + Vision, `80K` Context):** Defaults to `QWEN4_BACKEND=strata`, launching PolyStrata (`strata-poly` + `strata-vision` on `127.0.0.1:4027`) with `Qwen4-35B-A3B` `UD-Q3_K_XL` at `80,000` context within 8 GB VRAM, with transparent `"Qwen 4 - 35B"` ↔ upstream model aliasing and `QWEN4_BACKEND=llamacpp` fallback. See [`BENCHMARKS.md`](BENCHMARKS.md).
- **Append-Only KV Preservation + Sticky Epoch Compaction (`< 20 ms`):** Below `COMPACT_AT=40000`, `messages[0]` and historical `role:"tool"` messages stay untouched. At `>= 40K`, Stage A masks large tool outputs to `~/.cache/qwen4-archive/` (`0600`) and Stage B builds a zero-LLM Binding-State Seed (`< 3,500` chars) with sticky `epochCache` splicing so subsequent turns keep 95–99% KV-cache hits.
- **Cross-Restart KV-Cache Slot Persistence (`--slot-save-path`):** Emits `slot-save-path = ~/.cache/qwen4-slots` (`0700`) in `models.ini`, saves slots asynchronously after compaction or 60s session idle (`POST :child_port/slots/0?action=save`), and restores `<16-hex>.slot` on the first turn after a child restart (`POST :child_port/slots/0?action=restore`).
- **Pure-Go BM25 + Code-Tokenizer Recall (`< 50 ms`):** `recall_archive` tokenizes `CamelCase`, `snake_case`, and `kebab-case` identifiers (`VerifyJWTToken` → `verify`, `jwt`, `token`, `verifyjwttoken`) and ranks archived turns/tool outputs via BM25 (`k1=1.2, b=0.75`) + exact-phrase bonus + recency decay across a 16 MiB RAM hot cache and unbounded-line NVMe disk fallback.
- **1-URL Unified MCP Hub + Indirect Prompt-Injection Defense (`POST :4026/mcp`):** Exposes `get_runtime_health` and `recall_archive` locally while dynamically discovering/proxying `code-index-mcp` (`:4028`, 60s cache, graceful fallback). Untrusted tool outputs (`recall_archive`, `repo_map`, `search_symbols`, `get_slice`) are isolated inside `<tool_data source="..." trusted="false">...</tool_data>` with case-insensitive `</tool_data>` escaping.
- **Persistent JSONL Turn Traces & Live Dashboard (`GET /api/guard/traces`, `/dashboard`):** Async non-blocking writer (`chan TraceRecord`, buffer `256`) persists per-turn `ttft_ms`, `kv_hit_ratio`, `tokens_cached`, `decode_tps`, and compaction metrics to `~/.cache/qwen4-traces/YYYY-MM-DD.jsonl` (7-day retention), rendered live in the embedded dashboard with `p50/p95 TTFT` and `KV Hit %` badges.
- **Automated Eval Harness (`qwen4ctl eval`):** Runs deterministic Coding/`'0'`-Canary + Tool-Call JSON checks, 32K+ BSRR (`5/5` verbatim recovery in `< 50 ms`), and Security Gate assertions (`Origin` `403`, missing `Content-Type` `415`, `/api/guard/traces` `200`).
- **Hardened Loopback Security:** Rejects non-loopback `Host` headers (`403`), cross-site `Origin` headers (`403`), and non-JSON `POST` `Content-Type` (`415`), plus `0700`/`0600` confinement on archive, memory, slot, and trace stores.

---

## Architecture Decisions & Benchmarks

- **Benchmarks, Roofline & Ruled-Out Experiments:** [`BENCHMARKS.md`](BENCHMARKS.md) & [`benchmarks/moe-cache-tune.md`](benchmarks/moe-cache-tune.md)
- **ADR 001 — Pure Go Gateway & Rust AST Sidecar:** [`docs/adr/001-pure-go-gateway-and-rust-ast-sidecar.md`](docs/adr/001-pure-go-gateway-and-rust-ast-sidecar.md)
- **ADR 002 — Sticky Epoch Compaction & Lossless NVMe Archive:** [`docs/adr/002-sticky-epoch-compaction-and-lossless-nvme-archive.md`](docs/adr/002-sticky-epoch-compaction-and-lossless-nvme-archive.md)
- **ADR 003 — Heterogeneous MoE Cache & 0-VRAM Vision:** [`docs/adr/003-heterogeneous-moe-cache-and-0-vram-vision.md`](docs/adr/003-heterogeneous-moe-cache-and-0-vram-vision.md)

---

## Hardware Compatibility & Scaling Guide

| Tier | Hardware | Recommended Quant & Env Overrides | Notes |
|---|---|---|---|
| **Minimum / Tested Baseline** | **8 GB VRAM** (RTX 5050 Laptop `sm_120` / 4060 / 3070)<br>**22–24 GB RAM** + NVMe SSD | `QWEN4_BACKEND=strata` (default), `UD-Q3_K_XL` + Vision<br>`CTX=80000`, `COMPACT_AT=40000`<br>Fallback: `QWEN4_BACKEND=llamacpp`, `UD-IQ3_XXS`, `MOE_CACHE_MIB=3600` | PolyStrata `80K` + Vision loads in `7,258 / 8,151 MiB` VRAM; `llamacpp` fallback verified at **37.60 tok/s** median (`70K`). |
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

# 2. Install build deps & compile llama.cpp (pinned to LLAMA_REF=2ed8d09; set LLAMA_REF=master for tip) into ~/llama.cpp-qwen4
./qwen4ctl install

# 3. Download Qwen4-35B-A3B UD-IQ3_XXS (~28.7 GB) to ~/models/Qwen4-35B-A3B-UD-IQ3_XXS
./qwen4ctl download

# 4. Optional: Download mmproj-BF16.gguf (~903 MB) for 0-VRAM CPU vision
./qwen4ctl download-vision

# 5. Launch llama-server router (:4027) + Go Guard Proxy (:4026)
./qwen4ctl run
# Open http://127.0.0.1:4026/dashboard in your browser

# 6. Run automated Coding/Canary, BSRR (5/5), and Security Gate eval
./qwen4ctl eval --suite fast
```

<details>
<summary><strong><code>qwen4ctl</code> CLI, HTTP Endpoints &amp; Env Reference</strong></summary>

| Command | Description |
|---|---|
| `./qwen4ctl run [--no-guard]` | Cleanup GPU, tune perf, generate `models.ini`, and launch router (`:4027`) + guard proxy (`:4026`) |
| `./qwen4ctl eval [--suite fast\|full]` | Run Coding/Canary, 32K+ BSRR (`5/5 < 50ms`), and Security Gate scorecard |
| `./qwen4ctl status` | Show systemd service state & live guard, GPU, RAM, and TPS summary |
| `./qwen4ctl probe` | Preflight check, generate `models.ini`, and print resolved `llama-server` command |
| `./qwen4ctl service {install\|start\|stop\|status\|logs}` | Install and manage `qwen4ctl.service` under `systemd --user` |
| `./qwen4ctl memory {list\|clear [key\|all]}` | Inspect or clear persisted per-project compacted summaries |
| `./qwen4ctl watch` | Live 2s terminal + CSV monitor (decode tok/s, RAM, swap, VRAM, SM clock, temp) |
| `./qwen4ctl api-bench` | 1 warm-up + 5 measured 4K streaming runs with background GPU sampling (logs CSV) |
| `./qwen4ctl telemetry` | One-shot snapshot of GPU, RAM, and `llama-server` `/metrics` |
| `./qwen4ctl health` | Query `/health` on `127.0.0.1:4026` |
| `./qwen4ctl install` | Clone/update `llama.cpp` (`LLAMA_REF=2ed8d09` default) and build `llama-server`, `llama-bench`, `llama-cli` |
| `./qwen4ctl download` / `download-vision` | Download `UD-IQ3_XXS` or `mmproj-BF16.gguf` |
| `go test -race -count=1 ./...` | Run all Go unit tests (`archive`, `eval`, `guard`, `hardware`, `memory`, `preset`, `service`, `telemetry`) |

**Built-in HTTP / MCP Endpoints on `:4026`:**
- `GET http://127.0.0.1:4026/dashboard` — Embedded React/Tailwind Live Control Dashboard
- `GET http://127.0.0.1:4026/api/guard/status` — Live JSON telemetry (Guard stats incl. `ctx`, GPU, RAM/Swap, tok/s)
- `GET http://127.0.0.1:4026/api/guard/traces?limit=100` — Per-turn JSONL trace records & `p50/p95` TTFT / KV hit summary
- `POST http://127.0.0.1:4026/api/guard/config` — Runtime update of `guard_enabled` (`bool`) and `compact_at` (`16000..60000`)
- `POST http://127.0.0.1:4026/mcp` — Unified MCP Hub JSON-RPC 2.0 (`get_runtime_health`, `recall_archive`, plus proxied `repo_map`, `search_symbols`, `get_slice`, with `<tool_data>` isolation)

**Key Env Vars:**
- `CTX` (default `70000`), `COMPACT_AT` / `GUARD_COMPACT_AT` (default `30000`)
- `QWEN4_ARCHIVE_DIR` (`~/.cache/qwen4-archive`), `QWEN4_SLOT_DIR` (`~/.cache/qwen4-slots`), `QWEN4_TRACE_DIR` (`~/.cache/qwen4-traces`)
- `QWEN4_CODE_INDEX_MCP` (`http://127.0.0.1:4028/mcp`)
- `MOE_CACHE_MIB` (`3600`), `MOE_CACHE_CPU_SHARE` (`0.98`), `LLAMA_REF` (`2ed8d09`)
- `GUARD_SELF_HEAL=1`, `PROJECT_MEMORY=1`, `CLOUD_API_URL` / `CLOUD_API_KEY` / `CLOUD_MODEL` / `CLOUD_ON_LOOP`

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
