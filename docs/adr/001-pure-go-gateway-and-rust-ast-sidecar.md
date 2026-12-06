# ADR 001: Pure Go Gateway (`qwen4ctl`) and Rust AST Sidecar (`:4028`)

- **Status:** Accepted (`v4.1`–`v5.0`)
- **Context:** Running a local 35B MoE coding assistant requires process supervision, GPU/VRAM headroom clamping, OpenAI proxy guardrails, SSE keepalives, an embedded live dashboard, and an MCP server—while leaving as much host RAM and CPU cache as possible for `llama-server`. Early Python/Node wrapper stacks consumed hundreds of MB of RSS, suffered from `HTTP_PROXY` localhost routing bugs, and broke single-binary deployment.
- **Decision:**
  1. Consolidate the entire launcher, guard proxy, telemetry store, slot manager, archive store, eval harness, and React dashboard (`//go:embed`) into a **100% Go stdlib-only binary** (`go.mod` has zero external dependencies).
  2. Enforce `Transport.Proxy = nil` on every internal HTTP client and `NO_PROXY=127.0.0.1,localhost,::1` in `systemd --user` so local loopback traffic never hits system proxies.
  3. Expose a **1-URL Unified MCP Hub** (`POST :4026/mcp`) that serves `get_runtime_health` and `recall_archive` directly in Go while optionally discovering and proxying repository AST tools (`repo_map`, `search_symbols`, `get_slice`) from an out-of-process Rust/native `code-index-mcp` sidecar (`:4028`), degrading gracefully to the 2 local tools if `:4028` is down.
  4. Wrap all untrusted MCP tool outputs (`recall_archive` and proxied code-index tools) in `<tool_data source="..." trusted="false">...</tool_data>` with case-insensitive `</tool_data>` escaping to mitigate indirect prompt injection.
- **Consequences:** Single-command `make build` produces a self-contained static binary with `< 15 MiB` RSS overhead, zero external supply-chain risk in Go, and optional sidecar extensibility without coupling AST parsing into the inference gateway.
