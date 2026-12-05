#!/usr/bin/env python3
"""Zero-dependency Python 3 Guard Proxy for Qwen 4 - 35B on llama-server."""
import argparse
import hashlib
import http.client
import http.server
import json
import sys
import threading
import urllib.parse

HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
}

TOOL_TRIM_THRESHOLD = 12000
TOOL_TRIM_EDGE = 4000
TOOL_TRIM_MARKER = "\n[...truncated by qwen4_guard...]\n"
LOOP_REMINDER = (
    "Stop repeating the same failing tool call; inspect the error and try a different approach."
)

_LOOP_LOCK = threading.Lock()
_LOOP_HISTORY = {}


def is_qwen4_model(model_name: str) -> bool:
    if not model_name:
        return True
    norm = model_name.strip().lower()
    return norm == "qwen 4 - 35b" or norm.startswith("qwen 4") or norm.startswith("qwen4")


def estimate_tokens(messages, tools=None) -> int:
    payload = {"messages": messages}
    if tools:
        payload["tools"] = tools
    raw = json.dumps(payload, ensure_ascii=False)
    return max(1, int(len(raw) / 3.4))


def trim_tool_outputs(messages):
    cutoff = max(0, len(messages) - 2)
    for i in range(cutoff):
        m = messages[i]
        if m.get("role") != "tool":
            continue
        content = m.get("content")
        if isinstance(content, str) and len(content) > TOOL_TRIM_THRESHOLD:
            m["content"] = content[:TOOL_TRIM_EDGE] + TOOL_TRIM_MARKER + content[-TOOL_TRIM_EDGE:]
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    txt = part.get("text", "")
                    if isinstance(txt, str) and len(txt) > TOOL_TRIM_THRESHOLD:
                        part["text"] = txt[:TOOL_TRIM_EDGE] + TOOL_TRIM_MARKER + txt[-TOOL_TRIM_EDGE:]


def _tool_call_sig(msg):
    tcs = msg.get("tool_calls")
    if not isinstance(tcs, list) or not tcs:
        return None
    norm = []
    for tc in tcs:
        fn = tc.get("function") or {}
        norm.append((fn.get("name", ""), fn.get("arguments", "")))
    return hashlib.sha256(json.dumps(norm, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def check_and_break_loop(messages):
    sigs = []
    for m in messages:
        if m.get("role") == "assistant":
            sig = _tool_call_sig(m)
            if sig:
                sigs.append(sig)
    consec = 0
    if sigs:
        last = sigs[-1]
        for s in reversed(sigs):
            if s == last:
                consec += 1
            else:
                break

    prefix_src = json.dumps(messages[:2], sort_keys=True, ensure_ascii=False) if messages else ""
    prefix_key = hashlib.sha256(prefix_src.encode("utf-8")).hexdigest()[:16]
    if sigs:
        with _LOOP_LOCK:
            hist = _LOOP_HISTORY.setdefault(prefix_key, [])
            hist.append(sigs[-1])
            if len(hist) > 12:
                del hist[:-12]
            if consec < 3:
                h_consec = 0
                for s in reversed(hist):
                    if s == sigs[-1]:
                        h_consec += 1
                    else:
                        break
                consec = max(consec, h_consec)

    if consec >= 3:
        if not (messages and messages[-1].get("role") == "system" and LOOP_REMINDER in str(messages[-1].get("content", ""))):
            messages.append({"role": "system", "content": LOOP_REMINDER})


def summarize_middle(upstream_host: str, upstream_port: int, middle_msgs):
    text_blob = json.dumps(middle_msgs, ensure_ascii=False)
    if len(text_blob) > 48000:
        text_blob = text_blob[:24000] + "\n[...]\n" + text_blob[-24000:]
    req_body = json.dumps({
        "model": "Qwen 4 - 35B",
        "messages": [
            {
                "role": "system",
                "content": (
                    "Summarize the earlier coding conversation concisely. Preserve file paths, "
                    "symbols, decisions, errors, and test results. Do not invent facts."
                ),
            },
            {"role": "user", "content": text_blob},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0.2,
        "max_tokens": 1200,
        "stream": False,
    }).encode("utf-8")
    conn = http.client.HTTPConnection(upstream_host, upstream_port, timeout=120)
    try:
        conn.request("POST", "/v1/chat/completions", body=req_body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            return None
        data = json.loads(raw.decode("utf-8", "replace"))
        choices = data.get("choices") or []
        if not choices:
            return None
        msg = choices[0].get("message") or {}
        return (msg.get("content") or "").strip() or None
    finally:
        conn.close()


def apply_guard_rules(body: dict, upstream_host: str, upstream_port: int, ctx_limit: int, compact_at: int) -> dict:
    model = body.get("model", "")
    if not is_qwen4_model(model):
        return body

    messages = body.get("messages")
    tools = body.get("tools")
    if isinstance(messages, list):
        trim_tool_outputs(messages)
        check_and_break_loop(messages)

        est = estimate_tokens(messages, tools)
        sys_prefix = []
        idx = 0
        if messages and messages[0].get("role") == "system":
            sys_prefix = [messages[0]]
            idx = 1
        non_sys_count = len(messages) - idx

        if est > compact_at and non_sys_count >= 6:
            middle = messages[idx:-4]
            tail = messages[-4:]
            summary = None
            try:
                summary = summarize_middle(upstream_host, upstream_port, middle)
            except Exception as e:
                print(f"[guard] compaction upstream error: {e}", file=sys.stderr, flush=True)
            if summary:
                compacted = sys_prefix + [
                    {"role": "user", "content": f"[Context Compacted Summary]\n{summary}"},
                    {
                        "role": "assistant",
                        "content": "Understood. I have the compacted context summary and will continue from the latest messages.",
                    },
                ] + tail
                new_est = estimate_tokens(compacted, tools)
                print(f"[guard] compacted ~{est} -> ~{new_est} tokens", file=sys.stderr, flush=True)
                messages = compacted
                body["messages"] = messages
                est = new_est
    else:
        est = estimate_tokens([], tools)

    if body.get("reasoning_effort") == "max":
        body["reasoning_effort"] = "xhigh"

    avail = max(512, ctx_limit - est - 512)
    for k in ("max_tokens", "max_completion_tokens"):
        if k in body and isinstance(body[k], int):
            if body[k] > avail:
                body[k] = avail
            if body[k] < 512:
                body[k] = 512

    ctk = body.get("chat_template_kwargs")
    thinking_off = (isinstance(ctk, dict) and ctk.get("enable_thinking") is False) or (
        body.get("reasoning_effort") == "none"
    )
    if not thinking_off:
        if est < 25000:
            budget = 8196
        elif est <= 45000:
            budget = 4096
        else:
            budget = 2048
        if not isinstance(ctk, dict):
            ctk = {}
            body["chat_template_kwargs"] = ctk
        ctk["thinking_budget_tokens"] = budget

    if isinstance(messages, list) and messages and messages[-1].get("role") == "tool":
        temp = body.get("temperature")
        if temp is None or (isinstance(temp, (int, float)) and temp >= 0.5):
            body["temperature"] = 0.2
        if "min_p" not in body:
            body["min_p"] = 0.05

    return body


class GuardHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        return

    def _forward(self, method: str):
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw_body = self.rfile.read(length) if length > 0 else None

        parsed = urllib.parse.urlsplit(self.path)
        if method == "POST" and parsed.path == "/v1/chat/completions" and raw_body:
            try:
                body_obj = json.loads(raw_body.decode("utf-8"))
                if isinstance(body_obj, dict):
                    body_obj = apply_guard_rules(
                        body_obj,
                        self.server.upstream_host,
                        self.server.upstream_port,
                        self.server.ctx_limit,
                        self.server.compact_at,
                    )
                    raw_body = json.dumps(body_obj, ensure_ascii=False).encode("utf-8")
            except Exception as e:
                print(f"[guard] request parse/guard fallback: {e}", file=sys.stderr, flush=True)

        fwd_headers = {}
        for k, v in self.headers.items():
            kl = k.lower()
            if kl in HOP_BY_HOP or kl == "host":
                continue
            fwd_headers[k] = v
        if raw_body is not None:
            fwd_headers["Content-Length"] = str(len(raw_body))
        fwd_headers["Connection"] = "close"

        conn = http.client.HTTPConnection(self.server.upstream_host, self.server.upstream_port, timeout=600)
        try:
            conn.request(method, self.path, body=raw_body, headers=fwd_headers)
            resp = conn.getresponse()
            self.send_response(resp.status, resp.reason)

            is_sse = False
            resp_cl = None
            for k, v in resp.getheaders():
                kl = k.lower()
                if kl == "content-type" and "text/event-stream" in v.lower():
                    is_sse = True
                if kl == "content-length":
                    resp_cl = v
                    continue
                if kl in HOP_BY_HOP:
                    continue
                self.send_header(k, v)

            if is_sse:
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    self.wfile.write(line)
                    self.wfile.flush()
            else:
                data = resp.read()
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                if data and method != "HEAD":
                    self.wfile.write(data)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            try:
                err_b = json.dumps({"error": {"message": f"guard upstream error: {e}", "type": "guard_error"}}).encode("utf-8")
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_b)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(err_b)
                self.wfile.flush()
            except Exception:
                pass
        finally:
            conn.close()
            self.close_connection = True

    def do_GET(self):
        self._forward("GET")

    def do_POST(self):
        self._forward("POST")

    def do_OPTIONS(self):
        self._forward("OPTIONS")

    def do_PUT(self):
        self._forward("PUT")

    def do_DELETE(self):
        self._forward("DELETE")

    def do_HEAD(self):
        self._forward("HEAD")


class GuardServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr, handler, upstream_host, upstream_port, ctx_limit, compact_at):
        self.upstream_host = upstream_host
        self.upstream_port = upstream_port
        self.ctx_limit = ctx_limit
        self.compact_at = compact_at
        super().__init__(addr, handler)


def run_selftest() -> int:
    captured = []

    class MockUpstream(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            return

        def do_GET(self):
            body = json.dumps({"status": "ok"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0") or "0")
            obj = json.loads(self.rfile.read(n).decode("utf-8"))
            captured.append(obj)
            if obj.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for chunk in (
                    b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n',
                    b"data: [DONE]\n\n",
                ):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            else:
                out = json.dumps({
                    "choices": [{"message": {"role": "assistant", "content": "compacted summary"}}],
                    "echo": obj,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

    up = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
    up_port = up.server_address[1]
    guard = GuardServer(("127.0.0.1", 0), GuardHandler, "127.0.0.1", up_port, 65000, 42000)
    g_port = guard.server_address[1]

    t_up = threading.Thread(target=up.serve_forever, daemon=True)
    t_gd = threading.Thread(target=guard.serve_forever, daemon=True)
    t_up.start()
    t_gd.start()

    def post_chat(payload):
        conn = http.client.HTTPConnection("127.0.0.1", g_port, timeout=10)
        try:
            conn.request("POST", "/v1/chat/completions", body=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            raw = r.read()
            return r.status, raw
        finally:
            conn.close()

    try:
        # (a) reasoning_effort="max" -> "xhigh" + (b1) <25K -> 8196
        captured.clear()
        st, _ = post_chat({
            "model": "Qwen 4 - 35B",
            "reasoning_effort": "max",
            "max_tokens": 90000,
            "messages": [{"role": "user", "content": "hello"}],
        })
        assert st == 200 and captured[-1]["reasoning_effort"] == "xhigh", f"a failed: {captured[-1]}"
        assert captured[-1]["chat_template_kwargs"]["thinking_budget_tokens"] == 8196
        assert captured[-1]["max_tokens"] <= 65000 - 512

        # (b2) 25K..45K -> 4096 (~30K tokens = ~102K chars)
        captured.clear()
        st, _ = post_chat({
            "model": "Qwen 4 - 35B",
            "messages": [{"role": "user", "content": "x" * 102000}],
        })
        assert st == 200 and captured[-1]["chat_template_kwargs"]["thinking_budget_tokens"] == 4096

        # (c) oversized historical tool output truncated, newest tool turn sampling adjusted
        captured.clear()
        st, _ = post_chat({
            "model": "Qwen 4 - 35B",
            "temperature": 0.7,
            "messages": [
                {"role": "user", "content": "run"},
                {"role": "tool", "content": "A" * 15000},
                {"role": "assistant", "content": "next"},
                {"role": "tool", "content": "B" * 200},
            ],
        })
        assert st == 200
        old_tool = captured[-1]["messages"][1]["content"]
        assert "[...truncated by qwen4_guard...]" in old_tool and len(old_tool) < 9000
        assert captured[-1]["temperature"] == 0.2 and captured[-1]["min_p"] == 0.05

        # (d) auto-compaction > 42K (~150K chars) + (b3) >45K budget if still >45K
        captured.clear()
        big_msgs = [{"role": "system", "content": "sys"}]
        for i in range(6):
            big_msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i} " + ("Z" * 26000)})
        st, _ = post_chat({"model": "Qwen 4 - 35B", "messages": big_msgs})
        assert st == 200 and len(captured) == 2, f"expected summary + main call, got {len(captured)}"
        assert "[Context Compacted Summary]" in captured[1]["messages"][1]["content"]

        # (b3) >45K tokens with <6 non-system messages -> 2048 budget
        captured.clear()
        st, _ = post_chat({
            "model": "Qwen 4 - 35B",
            "messages": [{"role": "user", "content": "Y" * 160000}],
        })
        assert st == 200 and captured[-1]["chat_template_kwargs"]["thinking_budget_tokens"] == 2048

        # (e) streaming SSE passthrough
        captured.clear()
        st, raw = post_chat({
            "model": "Qwen 4 - 35B",
            "stream": True,
            "messages": [{"role": "user", "content": "stream"}],
        })
        assert st == 200 and b"data: [DONE]" in raw

        # (f) small model Spark X - 4B untouched
        captured.clear()
        st, _ = post_chat({
            "model": "Spark X - 4B",
            "reasoning_effort": "max",
            "messages": [{"role": "user", "content": "small"}],
        })
        assert st == 200 and captured[-1]["reasoning_effort"] == "max"
        assert "chat_template_kwargs" not in captured[-1]

        print("SELFTEST_OK: all 6 checks passed (a, b1/b2/b3, c, d, e, f)")
        return 0
    finally:
        guard.shutdown()
        up.shutdown()
        guard.server_close()
        up.server_close()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        sys.exit(run_selftest())

    ap = argparse.ArgumentParser(description="Qwen4 Guard Proxy")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=4026)
    ap.add_argument("--upstream-host", default="127.0.0.1")
    ap.add_argument("--upstream-port", type=int, default=4027)
    ap.add_argument("--ctx", type=int, default=65000)
    ap.add_argument("--compact-at", type=int, default=42000)
    args = ap.parse_args()

    srv = GuardServer(
        (args.host, args.port),
        GuardHandler,
        args.upstream_host,
        args.upstream_port,
        args.ctx,
        args.compact_at,
    )
    print(
        f"[guard] listening on http://{args.host}:{args.port} -> upstream http://{args.upstream_host}:{args.upstream_port} (ctx={args.ctx}, compact_at={args.compact_at})",
        file=sys.stderr,
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
