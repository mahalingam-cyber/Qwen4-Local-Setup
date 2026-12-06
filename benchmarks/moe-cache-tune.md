# MoE Cache Tuning (8 GB VRAM / 22–24 GB RAM)

Findings from `moe-cache-tune.py` on **Qwen4-35B-A3B UD-IQ3_XXS** (8 GB RTX 5050 Laptop `sm_120`, Ryzen 7 260, 22.3 GiB RAM, NVMe SSD).

The tuner sweeps the router preset keys `moe-cache-mib` (hot MoE experts kept in VRAM) and `moe-cache-cpu-share` (fraction of cold-expert matmul computed on CPU instead of streamed over PCIe). `qwen4ctl` writes both into `~/.cache/qwen4-router/models.ini`; override with `MOE_CACHE_MIB` and `MOE_CACHE_CPU_SHARE`.

## Results (1024-token decode)

| Cache MiB | CPU share | Decode ms | Host RAM MiB | Notes |
|---:|---:|---:|---:|---|
| **3072** | **0.95** | **25,927** | **5,933** | **Fastest, lowest host RAM — recommended** |
| 3072 | 0.5 | 26,915 | 19,880 | Slower, ~3.4× host RAM |
| 1344 | 0.95 | 28,195 | 8,019 | Smaller cache, slightly slower |
| 3072 | 0.0 | 28,902 | 44,470 | No CPU offload — PCIe-bound, huge host RAM |
| 1344 | 0.0 | 141,542 (4096 tok) | 327,550 | Pathological — never use share 0 on 8 GB |

**Conclusion:** `3072 MiB @ CPU share 0.95–0.98` gives the best decode throughput with the least host RAM on an 8 GB card. The shipped default (`MOE_CACHE_MIB=3450`, `MOE_CACHE_CPU_SHARE=0.98`) sits at the top of that plateau; `ClampMoECacheMiB` keeps ≥ 512 MiB VRAM headroom automatically.

## Reproducing (no absolute paths)

The direct `llama-server` invocation used for the sweep (the tuner varies the two preset keys per run):

```bash
LLAMA_SERVER="${QWEN4_BIN:-$HOME/llama.cpp-qwen4/build/bin/llama-server}"
MODEL="${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-UD-IQ3_XXS}/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"

"$LLAMA_SERVER" \
  -m "$MODEL" \
  -ngl 99 --cpu-moe \
  --load-mode mmap --lazy-mode on \
  -ot per_layer_token_embd=CPU \
  -c 100000 -b 2048 -ub 512 -fa on \
  --cache-type-k q8_0 --cache-type-v q4_0 --kv-unified \
  -t 6 -tb 12 --cpu-mask 0x555 --cpu-strict 1 --poll 100
```

Then sweep `moe-cache-mib` / `moe-cache-cpu-share` in the router preset (or via the env vars above) and record `hits`, `misses`, `cpu`, `up_mib`, and decode `ms` per run.
