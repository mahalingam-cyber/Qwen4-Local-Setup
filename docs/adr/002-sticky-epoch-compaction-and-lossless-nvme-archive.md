# ADR 002: Sticky Epoch Compaction and Lossless NVMe Archive

- **Status:** Accepted (`v4.1`–`v5.0`)
- **Context:** Traditional LLM proxy compaction calls an LLM to summarize older turns every time context exceeds a threshold, causing 10–30s stalls, loss of exact file paths/error codes, and **total KV-cache invalidation** (forcing full multi-second prompt re-processing on every subsequent turn).
- **Decision:**
  1. **Strictly Append-Only `< 30K`:** Below `COMPACT_AT=30000`, `qwen4ctl` never mutates `messages[0]` or historical `role:"tool"` outputs. Turn-1 project memory restoration appends only to the tail of the Turn-1 user message.
  2. **Two-Stage Instant Compaction (`>= 30K`):**
     - **Stage A (Observation Masking):** Offloads historical `role:"tool"` outputs (`> 4,000` chars, `> 2` turns old) verbatim to `~/.cache/qwen4-archive/<session_id>/tool_<sha256>.txt` (`0600`) and replaces inline payloads with `recall_archive(ref=...)` pointers.
     - **Stage B (Zero-LLM Binding-State Seed):** Only if still `>= 30K`, appends dropped middle turns verbatim to `archive.jsonl` and deterministically extracts a `< 3,500`-char Binding-State Seed (`Goal`, `Hard Constraints`, `Touched File Paths`, `Tool Outcomes`, `archive_refs`) in `< 20 ms` with **0 LLM calls**.
  3. **Sticky `epochCache` + Cross-Restart Slot Persistence:** Records `(CutIndex, SeedMsg, AckMsg)` per session in an LRU `epochCache` so subsequent turns splice `[sysPrefix, SeedMsg, AckMsg, messages[CutIndex:]...]` **byte-for-byte identically**, preserving 95–99% `llama.cpp` KV-cache hits across turns—backed by `--slot-save-path` (`~/.cache/qwen4-slots`) save/restore across `llama-server` restarts.
  4. **Sub-50 ms BM25 + Code-Tokenizer Recall:** `archive.Store` maintains a bounded 16 MiB RWMutex hot cache with `tokenizeCode` (CamelCase/`snake_case`/`kebab-case`) and BM25 (`k1=1.2, b=0.75`) scoring, falling back losslessly to NVMe disk on misses.
- **Consequences:** Zero-stall compaction (`< 20 ms`), high KV-cache hit ratios at 30K–100K conversations, and 100% verbatim recovery (`BSRR = 100%`) of compacted facts via `recall_archive`.
