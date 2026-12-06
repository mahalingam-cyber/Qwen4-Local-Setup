# Benchmarks & Roofline Analysis

All measurements below were recorded on the **8 GB NVIDIA GeForce RTX 5050 Laptop (`sm_120`, 55W TDP) + AMD Ryzen 7 260 (8C/16T) + 22.3 GiB single-channel DDR5-5600 (`44.8 GB/s`) + NVMe SSD** baseline, AC power, `vm.swappiness=10`, running `Qwen4-35B-A3B` (`UD-IQ3_XXS`, ~28.7 GB).

---

## Hardware Constraints & Physical Roofline Ceiling

Running a 35B MoE (`UD-IQ3_XXS`) model on an 8 GB VRAM / single-channel DDR5 laptop hits two hard physical bottlenecks:

1. **VRAM Budget (8,151 MiB total):**
   - Dense attention/norms + CUDA compute buffers: `~3,155 MiB`
   - 100K unified KV cache (`q8_0` K / `q4_0` V, `ctx-checkpoints = 2`): `~1,497 MiB`
   - Required stability headroom: `>= 512 MiB` (`ClampMoECacheMiB`)
   - Remaining VRAM for hot MoE experts: `~2,987–3,450 MiB` (`moe-cache-mib` + `moe-cache-cpu-share = 0.98`)
2. **Host Memory Bandwidth (Single-Channel DDR5-5600, `44.8 GB/s`):**
   - Cold MoE expert misses must either stream over PCIe or execute on CPU AVX-512.
   - Because single-channel DDR5 caps sustained host reads at `44.8 GB/s`, the residual per-token latency floor for uncached active weights is **`t_rest = 22.83 ms/tok` → `43.8 tok/s` physical roofline ceiling**.
   - Measured peak throughput (`39.48–39.73 tok/s`) reaches **`~90–92%` of the physical roofline ceiling** while staying inside `~7.0 GiB` VRAM and `~6 GiB` active host RSS.

---

## Verified 100K Throughput & Latency (`./qwen4ctl api-bench`)

> **Methodology:** `./qwen4ctl api-bench` runs 1 warm-up turn followed by 5 measured 4K-prompt streaming turns and logs streaming SSE chunk throughput (`(chunks - 1) / decode_s`) alongside `nvidia-smi` telemetry.

| Run | Context | Prompt | TTFT | PP (est. tok/s) | TG (SSE chunks/s) | VRAM Used | Source |
|---|---:|---:|---:|---:|---|---:|---|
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
| `CTX=70000` (70K cap) | Conservative 8 GB VRAM cap | Unnecessary once `KV_TYPE_V=q4_0` + `CTX_CHECKPOINTS=2` + `ClampMoECacheMiB` freed headroom | `CTX=100000` default |
