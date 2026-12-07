# Benchmarks & Roofline Analysis

All measurements below were recorded on the **8 GB NVIDIA GeForce RTX 5050 Laptop (`sm_120`, 55W TDP) + AMD Ryzen 7 260 (8C/16T) + 22.3 GiB single-channel DDR5-5600 (`44.8 GB/s`) + NVMe SSD** baseline, AC power, `vm.swappiness=10`, running `Qwen4-35B-A3B` (`UD-IQ3_XXS`, ~28.7 GB).

---

## Hardware Constraints & Physical Roofline Ceiling

Running a 35B MoE (`UD-IQ3_XXS`) model on an 8 GB VRAM / single-channel DDR5 laptop hits two hard physical bottlenecks:

1. **VRAM Budget (8,151 MiB total):**
   - Dense attention/norms + CUDA compute buffers: `~2,650 MiB` (calibrated in `ClampMoECacheMiB` for `v5.1.1+`)
   - 70K unified KV cache (`q8_0` K / `q4_0` V, `ctx-checkpoints = 2`): `~755 MiB`
   - Required stability headroom: `>= 512 MiB` (`ClampMoECacheMiB`)
   - Remaining VRAM for hot MoE experts: **`3,600 MiB`** (`MOE_CACHE_MIB=3600`, `moe-cache-cpu-share = 0.98`; `maxAllowed = 3,747 MiB` at `70K`, running live at **`7,317 / 8,151 MiB`** VRAM with `834 MiB` free)
2. **Host Memory Bandwidth (Single-Channel DDR5-5600, `44.8 GB/s`) & Anti-Thrash Tuning (`v5.1.1`):**
   - Cold MoE expert misses must either stream over PCIe or execute on CPU AVX-512.
   - Because single-channel DDR5 caps sustained host reads at `44.8 GB/s`, the residual per-token latency floor for uncached active weights is **`t_rest = 22.83 ms/tok` → `43.8 tok/s` physical roofline ceiling**.
   - **`llama.cpp` `2ed8d09` (PR #33698) + `LLAMA_MOE_CACHE_DIRECT_IO=1`:** Replaces the 512 MiB staging buffer with a **64 MiB** pinned ring (`-448 MiB` locked host RAM) and pipelines 8-thread `O_DIRECT` uploads for cold misses so GPU uploads stop evicting Shard 1 expert pages from the Linux page cache.
   - **Host `zram` (`12 GiB lz4`, prio `100` > NVMe `/swap.img`):** Absorbs idle desktop/IDE/daemon anonymous memory in compressed RAM so `llama-server` heap and Shard 1 weights stay off NVMe swap during multi-hour sessions.
   - Measured peak throughput (`39.48–39.73 tok/s`) reaches **`~90–92%` of the physical roofline ceiling** while staying inside `~7.0–7.6 GiB` VRAM and keeping active host working set resident.

---

### `v6.0.0` PolyStrata (`UD-Q3_K_XL` + Vision, `80K` Context, `40K` Sticky Epoch Compaction)

Measured on the same 8 GB RTX 5050 Laptop (`sm_120`, Battery · Performance) with `QWEN4_BACKEND=strata` (PolyStrata `v0.1.66` + `strata-poly` + `strata-vision` on `127.0.0.1:4027`) behind `qwen4ctl` (`127.0.0.1:4026`):

| Run | Context | Prompt | TTFT | PP (est. tok/s) | TG (SSE chunks/s) | VRAM Used |
|---|---:|---:|---:|---:|---|---:|
| **`v6.0.0` (`80K`, PolyStrata `UD-Q3_K_XL` + Vision)** | **80K** | 4K | **0.05s–0.06s** (warm) | **61,610–78,498** (warm) | **median `38.61`, peak `40.76`** | **7,200–7,236 MiB** |

- **Automated Eval (`./qwen4ctl eval --suite fast`):** Coding Pass `100.0% (6/6)`, BSRR `100.0% (5/5, max 1.57 ms)`, Security Gate `3/3 (403/415/200)`, Median TPS `45.3 tok/s`.

---

## Verified 70K & 100K Throughput & Latency (`llama.cpp` Fallback)

> **Methodology:** `./qwen4ctl api-bench` runs 1 warm-up turn followed by 5 measured 4K-prompt streaming turns and logs streaming SSE chunk throughput (`(chunks - 1) / decode_s`) alongside `nvidia-smi` telemetry.

| Run | Context | Prompt | TTFT | PP (est. tok/s) | TG (SSE chunks/s) | VRAM Used | Source |
|---|---:|---:|---:|---:|---|---:|---|
| **`v5.1.2` (`70K`, `moe-cache=3600`, `zram` + PR `#33698`)** | **70K** | 4K | **0.16s** (warm) | — | **median `37.60`, peak `38.52`** | **7,317 MiB** | Live verified `v5.1.2` target |
| **Post-Reboot (`vm.swappiness=10`)** | 100K | 4K | **0.16s–0.18s** (warm) | 21,153–23,926 | **36.58–39.48** (median `38.49`, mean `38.07`, peak `39.48`) | **7,037 MiB** | [`benchmarks/api_bench_20261205_224004.csv`](benchmarks/api_bench_20261205_224004.csv) |
| **AC-Power Baseline** | 100K | 4K | **0.16s–0.20s** (warm) | 18,974–23,478 | **36.18–39.73** (median `36.92`, mean `37.77`, peak `39.73`) | **6,933 MiB** | [`benchmarks/api_bench_20261205_203554.csv`](benchmarks/api_bench_20261205_203554.csv) |

Across all 10 measured runs: **mean `37.92 tok/s`**, median `37.71 tok/s`, range `36.18–39.73 tok/s`, warm-prefix TTFT `0.16s–0.20s`.

---

## MoE Cache Tuning (`moe-cache-mib` × `moe-cache-cpu-share`)

See [`benchmarks/moe-cache-tune.md`](benchmarks/moe-cache-tune.md) for the full parameter sweep. Summary (1024-token decode):

| `moe-cache-mib` | `moe-cache-cpu-share` | Decode ms | Host RAM MiB | Outcome |
|---:|---:|---:|---:|---|
| **3072** | **0.95** | **25,927** | **5,933** | Fastest + lowest host RAM (`0.98` shipped default) |
| 3072 | 0.50 | 26,915 | 19,880 | Slower, `~3.4×` host RAM |
| 1344 | 0.95 | 28,195 | 8,019 | Lower VRAM cache hit rate |
| 3072 | 0.00 | 28,902 | 44,470 | PCIe-bound + severe host RAM bloat |
| 1344 | 0.00 | 141,542 (4K tok) | 327,550 | Pathological paging — never use share `0` on 8 GB |

---

## Historical Quality Harness (v2.0 AC, 65K Context)

| Run Label | Thinking | Temp | Pass Rate | Canary Exact Lines | Corruption Hits | Median TG | Source |
|---|---|---:|---:|---:|---:|---:|---|
| `v2_go_ac` | `off` | `0.2` | 100.0% (`12/12`) | 100% | 0 | 42.5 tok/s | [`benchmarks/quality_results.csv`](benchmarks/quality_results.csv) |
| `v2_go_verify` | `off` | `0.2` | 100.0% (`12/12`) | 100% | 0 | 36.9 tok/s | [`benchmarks/quality_results.csv`](benchmarks/quality_results.csv) |

---

## Ruled-Out Experiments

| Experiment / Flag | Why Tested | Observed Failure / Regression | Shipped Decision |
|---|---|---|---|
| `MTP_ENABLE=1` | Speculative multi-token prediction | Requires extra VRAM draft/head buffers and degrades stability on 8 GB cards with 100K KV cache | Disabled (`MTP` off) |
| `SPEC_TYPE=ngram-mod` on Qwen 4 - 35B | Free n-gram draft speculation | Hurts MoE decode cadence and adds CPU branch overhead on cold expert turns | Disabled on `Qwen 4 - 35B` (kept only for small dense models) |
| `KV_TYPE_V=q8_0` | Higher V-cache precision | Doubles V-cache VRAM footprint vs `q4_0`, squeezing `moe-cache-mib` below the fast plateau at 100K context | `KV_TYPE_K=q8_0`, `KV_TYPE_V=q4_0` |
| `THREADS=8` | Use all 8 physical cores | Leaves zero headroom for CUDA driver/desktop/NVMe I/O threads, increasing tail latency and SMT/OS jitter | `THREADS=6` (with `CPU_MASK=auto`, reserving 1+ core) |
| `DRY_MULTIPLIER=0.5` | Penalize repetitive loops | Causes 3-bit (`UD-IQ3_XXS`) token corruption—dropping `'0'`, `'.'`, and `';'` in code | `DRY_MULTIPLIER=0.0`, replaced by `min_p=0.05` + 3-strike loop breaker |
| `UBATCH=256` | Smaller physical micro-batch | Cuts prompt-processing throughput without meaningful VRAM savings vs `512` | `UBATCH=512`, `BATCH=2048` |
| `GGML_CUDA_GRAPH_OPT=1` | Reduce CUDA kernel launch overhead | Incompatible / unstable with dynamic CPU-GPU MoE expert routing & variable-length offloading | Disabled |
| `CTX=100000` (100K default) | Larger raw context window | Squeezes `moe-cache-mib` below `3600` (`3492 MiB`) and increases KV pressure; Guard Sticky Epoch Compaction (`@ 30K`) already sustains infinite sessions inside `70K` | **`CTX=70000` + `MOE_CACHE_MIB=3600` unified default (`v5.1.2`)** |
