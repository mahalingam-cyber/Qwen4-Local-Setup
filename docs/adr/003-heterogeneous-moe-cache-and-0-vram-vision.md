# ADR 003: Heterogeneous MoE Cache and 0-VRAM CPU Vision

- **Status:** Accepted (`v4.0`–`v5.0`)
- **Context:** `Qwen4-35B-A3B` (`UD-IQ3_XXS`) is ~28.7 GB on disk, whereas the target laptop baseline has **8 GB VRAM** and **22.3 GiB single-channel DDR5-5600 RAM**. Loading all weights or `mmproj-BF16.gguf` (903 MB) into VRAM causes CUDA OOM or forces aggressive Linux swap thrashing.
- **Decision:**
  1. **SSD Lazy Engram (`load-mode = mmap`, `lazy-mode = on`, `-ot per_layer_token_embd=CPU`):** Leaves cold per-layer token embeddings memory-mapped on NVMe SSD rather than pinning ~20 GB in RAM (`vm.swappiness=10` prevents kernel swap-out of hot working pages).
  2. **Empirical MoE Cache + CPU Share (`MOE_CACHE_MIB=3450`, `MOE_CACHE_CPU_SHARE=0.98`):** Keeps hot MoE experts in VRAM—dynamically clamped by `ClampMoECacheMiB` to always leave `>= 512 MiB` VRAM headroom—while computing cold misses on pinned physical CPU cores (`CPU_MASK=auto`, reserving 1 core for OS/CUDA/I/O) instead of streaming cold experts over PCIe (`share=0.0` caused `44.5 GiB` host RAM usage).
  3. **0-VRAM Vision (`--no-mmproj-offload`):** Loads `mmproj-BF16.gguf` into system RAM by default (`VISION=1`), adding **0 MiB** of VRAM overhead while preserving full multimodal image understanding.
  4. **Quantized Unified 100K KV Cache:** Uses `cache-type-k = q8_0`, `cache-type-v = q4_0`, `kv-unified = true`, `ctx-checkpoints = 2`, and `cache-ram = 512` to fit `CTX=100000` comfortably inside 8 GB VRAM.
- **Consequences:** Sustained `36.2–39.7 tok/s` (`~90–92%` of the single-channel DDR5 physical roofline) with `~7.0 GiB` VRAM, `~6–7 GiB` active host RAM, and zero-VRAM vision support.
