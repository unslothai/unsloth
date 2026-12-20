# SPDX-License-Identifier: AGPL-3.0-only
"""Observe a dedicated local Studio instance. Never persist prompts or headers."""

import contextlib
import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from harbor import WINNER


def request_stats(body, code):
    history = json.dumps(body.get("messages", body.get("input", [])))
    return dict(
        chars = len(history),
        cap = body.get(
            "max_tokens", body.get("max_completion_tokens", body.get("max_output_tokens"))
        ),
        recall = all(s in history for s in (WINNER, code, "Best Duo")),
        tools = bool(body.get("tools")),
        usage = {},
    )


def observe_line(row, line):
    try:
        part = json.loads(line.removeprefix(b"data:").strip())
    except ValueError:
        return
    if not isinstance(part, dict):
        return
    for event in (part, part.get("response"), part.get("message")):
        if isinstance(event, dict) and isinstance(event.get("usage"), dict):
            row["usage"].update(event["usage"])
    block = part.get("content_block") or part.get("item") or {}
    if block.get("type") in ("tool_use", "function_call") and part.get("type") in (
        "content_block_start",
        "response.output_item.added",
    ):
        row["chosen"] = row.get("chosen", 0) + 1
    for choice in part.get("choices") or []:
        for call in (choice.get("delta") or choice.get("message") or {}).get("tool_calls") or []:
            if call.get("id"):
                row["chosen"] = row.get("chosen", 0) + 1


def metrics(rows):
    primary = [r for r in rows if r["tools"]]
    caps = [r["cap"] for r in primary if r["cap"] is not None]
    usages = [r["usage"] for r in rows]
    inputs = [u.get("prompt_tokens", u.get("input_tokens")) for u in usages]
    outputs = [u.get("completion_tokens", u.get("output_tokens")) for u in usages]
    cached = [
        (u.get("prompt_tokens_details") or u.get("input_tokens_details") or {}).get("cached_tokens")
        for u in usages
    ]
    # Anthropic reports cache reads separately from input_tokens.
    for i, u in enumerate(usages):
        if "cache_read_input_tokens" in u and inputs[i] is not None:
            cached[i] = u["cache_read_input_tokens"]
            inputs[i] += cached[i] + u.get("cache_creation_input_tokens", 0)

    def total(values):
        return sum(values) if values and None not in values else None

    count, hits = total(inputs), total(cached)
    return dict(
        requests = len(rows),
        min_output_cap = min(caps, default = None),
        history_shrinks = sum(b["chars"] < a["chars"] for a, b in zip(primary, primary[1:])),
        final_request_recall = primary[-1]["recall"] if primary else None,
        tools_chosen = sum(r.get("chosen", 0) for r in rows) or None,
        input_tokens = count,
        output_tokens = total(outputs),
        cached_tokens = hits,
        evaluated_tokens = count - hits if count is not None and hits is not None else None,
    )


@contextlib.contextmanager
def monitor(url, rows, code, timeout):
    target = urlsplit(url)
    if (
        target.scheme != "http"
        or target.hostname not in ("127.0.0.1", "localhost")
        or target.path.strip("/")
    ):
        raise ValueError("Use a dedicated loopback HTTP Studio URL.")

    class Relay(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            row = None
            if (
                self.path.split("?")[0]
                .rstrip("/")
                .endswith(("/chat/completions", "/messages", "/responses"))
                and data
            ):
                row = request_stats(json.loads(data), code)
                rows.append(row)
            headers = {
                k: v
                for k, v in self.headers.items()
                if k.lower() not in ("host", "connection", "accept-encoding")
            }
            with contextlib.closing(
                http.client.HTTPConnection(target.hostname, target.port, timeout = timeout)
            ) as conn:
                conn.request(self.command, self.path, data, headers)
                response = conn.getresponse()
                self.send_response(response.status)
                for k, v in response.getheaders():
                    if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                        self.send_header(k, v)
                self.end_headers()
                for line in response:
                    if row is not None:
                        observe_line(row, line)
                    self.wfile.write(line)

        do_POST = do_GET

    with ThreadingHTTPServer(("127.0.0.1", 0), Relay) as server:
        thread = threading.Thread(target = server.serve_forever, daemon = True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()
