# SPDX-License-Identifier: AGPL-3.0-only
"""Opt-in compatibility checks for explicitly supplied CLI binaries."""

import argparse
import json
import os
import queue
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODEL = "fixture/awards-GGUF"
PROMPTS = [
    "Which band won the fictional Dawn Award?",
    "Name their winning song.",
    "Wait for a correction.",
]
ANSWERS = ["The Lanterns", "Violet Sky"]


def launch():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from unsloth_cli.commands import start

    _, _, base, window, agent, index = sys.argv
    entry = dict(id = MODEL, context_length = int(window))
    start._connect = lambda *a, **kw: (base, "fixture-only", entry)
    start._model_status = lambda *a, **kw: dict(is_gguf = True)
    args = (
        ["app-server"]
        if agent == "codex"
        else ["--print", "--output-format", "json", PROMPTS[int(index)]]
    )
    if int(index):
        args.append("--continue")
    start.start_app(args = [agent, "--lean", *args])


def responses(index):
    item = dict(
        type = "message",
        id = f"msg_{index}",
        role = "assistant",
        status = "completed",
        content = [dict(type = "output_text", text = ANSWERS[index], annotations = [])],
    )
    response = dict(id = f"resp_{index}", status = "in_progress", output = [])
    yield dict(type = "response.created", response = response)
    yield dict(
        type = "response.output_item.added",
        output_index = 0,
        item = {**item, "status": "in_progress", "content": []},
    )
    yield dict(
        type = "response.output_text.delta",
        item_id = item["id"],
        output_index = 0,
        content_index = 0,
        delta = ANSWERS[index],
    )
    yield dict(type = "response.output_item.done", output_index = 0, item = item)
    usage = dict(
        input_tokens = 100,
        output_tokens = 12,
        total_tokens = 112,
        output_tokens_details = dict(reasoning_tokens = 5),
    )
    yield dict(
        type = "response.completed",
        response = {**response, "status": "completed", "output": [item], "usage": usage},
    )


def messages(index):
    usage = dict(input_tokens = 100, output_tokens = 0)
    message = dict(
        type = "message",
        role = "assistant",
        model = MODEL,
        id = f"msg_{index}",
        content = [],
        stop_reason = None,
        usage = usage,
    )
    yield dict(type = "message_start", message = message)
    yield dict(type = "content_block_start", index = 0, content_block = dict(type = "text", text = ""))
    yield dict(
        type = "content_block_delta", index = 0, delta = dict(type = "text_delta", text = ANSWERS[index])
    )
    yield dict(type = "content_block_stop", index = 0)
    yield dict(
        type = "message_delta",
        delta = dict(stop_reason = "end_turn", stop_sequence = None),
        usage = dict(output_tokens = 12),
    )
    yield dict(type = "message_stop")


class Fixture(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        server = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        i = len(server.requests)
        server.requests.append(body)
        codex = server.agent == "codex"
        path = "/v1/responses" if codex else "/v1/messages"
        if (
            self.path.partition("?")[0] != path
            or body.get("model") != MODEL
            or not body.get("stream")
            or i >= len(PROMPTS)
        ):
            self.send_error(400)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if codex and i == 2:
            server.waiting.set()
            server.release.wait(30)
            return
        for event in responses(i) if codex else messages(i):
            self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())


def codex_session(process, server, window):
    lines = queue.Queue()

    def read():
        for line in process.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target = read, daemon = True).start()
    events = []

    def send(
        method,
        params,
        idx = None,
    ):
        data = dict(method = method, params = params)
        if idx is not None:
            data["id"] = idx
        process.stdin.write(json.dumps(data) + "\n")
        process.stdin.flush()

    def until(target):
        deadline = time.monotonic() + 30
        while True:
            line = lines.get(timeout = max(0, deadline - time.monotonic()))
            if not line:
                raise RuntimeError(f"closed before {target}")
            msg = json.loads(line)
            if "error" in msg or msg.get("method") == "error":
                raise RuntimeError(str(msg)[:400])
            events.append(msg)
            if msg.get("method", msg.get("id")) == target:
                return msg.get("result", msg.get("params"))

    send("initialize", dict(clientInfo = dict(name = "fixture", version = "1.0")), 1)
    until(1)
    send("initialized", {})
    send("model/list", dict(includeHidden = True), 2)
    assert any(m["model"] == MODEL for m in until(2)["data"]), "model discovery"
    send("mcpServerStatus/list", {}, 3)
    assert until(3)["data"] == [], "unexpected MCP server"
    send("thread/start", dict(sandbox = "read-only", approvalPolicy = "never", ephemeral = True), 4)
    thread = until(4)
    assert thread["model"] == MODEL and thread["modelProvider"] == "unsloth_api"
    tid = thread["thread"]["id"]
    for i, prompt in enumerate(PROMPTS):
        events.clear()
        send("turn/start", dict(threadId = tid, input = [dict(type = "text", text = prompt)]), 5 + i)
        turn = until(5 + i)["turn"]["id"]
        if i == 2:
            assert server.waiting.wait(15), "cancelled before inference"
            send("turn/interrupt", dict(threadId = tid, turnId = turn), 8)
        completed = until("turn/completed")
        assert completed["threadId"] == tid and completed["turn"]["id"] == turn
        assert completed["turn"]["status"] == ("interrupted" if i == 2 else "completed")
        if i == 2:
            break
        deltas = [
            e["params"]["delta"] for e in events if e.get("method") == "item/agentMessage/delta"
        ]
        assert "".join(deltas) == ANSWERS[i], "streamed answer"
        usage = next(
            e["params"]["tokenUsage"]
            for e in events
            if e.get("method") == "thread/tokenUsage/updated"
        )
        assert usage["modelContextWindow"] == window * 95 // 100, usage
        assert (
            usage["last"]["reasoningOutputTokens"] == 5 and usage["last"]["totalTokens"] == 112
        ), usage
    process.stdin.close()
    assert process.wait(timeout = 10) == 0


def run(agent, binary, window, home, server):
    (home / "tmp").mkdir()
    (home / ".git").mkdir()
    (home / agent).symlink_to(binary)
    env = dict(
        PATH = str(home) + os.pathsep + os.environ["PATH"],
        HOME = str(home),
        TMPDIR = str(home / "tmp"),
        UNSLOTH_STUDIO_HOME = str(home / "studio"),
        CUDA_VISIBLE_DEVICES = "",
        PYTHONDONTWRITEBYTECODE = "1",
    )
    version = subprocess.check_output(
        [binary, "--version"], stdin = subprocess.DEVNULL, cwd = home, env = env, text = True, timeout = 15
    ).strip()
    print(version, flush = True)
    server.agent = agent
    server.requests = []
    server.waiting = threading.Event()
    server.release = threading.Event()
    threading.Thread(target = server.serve_forever, daemon = True).start()
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "launch",
        f"http://127.0.0.1:{server.server_port}",
        str(window),
        agent,
    ]
    try:
        for i in range(1 if agent == "codex" else 2):
            check_process(cmd + [str(i)], env, home, server, window, i)
        assert len(server.requests) == (3 if agent == "codex" else 2)
        for i, r in enumerate(server.requests):
            history = json.dumps(r.get("input", r.get("messages")))
            assert PROMPTS[i] in history and (not i or ANSWERS[i - 1] in history), "lost history"
    finally:
        server.release.set()
        server.shutdown()


def check_process(cmd, env, home, server, window, index):
    with (home / "stderr").open("w") as err:
        p = subprocess.Popen(
            cmd,
            stdin = subprocess.PIPE,
            stdout = subprocess.PIPE,
            stderr = err,
            text = True,
            cwd = home,
            env = env,
            start_new_session = True,
        )
        try:
            if server.agent == "codex":
                codex_session(p, server, window)
            else:
                out, _ = p.communicate(timeout = 60)
                result = next((json.loads(s) for s in out.splitlines() if s.startswith("{")), None)
                assert result, "Claude returned no JSON result"
                assert (
                    p.returncode == 0
                    and not result["is_error"]
                    and result["result"] == ANSWERS[index]
                )
                assert result["usage"]["output_tokens"] == 12
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            if p.returncode:
                print((home / "stderr").read_text()[-700:])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--client", action = "append", required = True, metavar = "AGENT:CHANNEL=/ABS/PATH"
    )
    parser.add_argument("--window", action = "append", type = int)
    args = parser.parse_args()
    failures = 0
    for spec in args.client:
        label, _, path = spec.partition("=")
        agent, _, channel = label.partition(":")
        binary = Path(path)
        if (
            agent not in ("codex", "claude")
            or channel not in ("minimum", "stable", "latest", "preview")
            or not binary.is_absolute()
            or not binary.is_file()
            or not os.access(binary, os.X_OK)
        ):
            parser.error(f"Invalid client: {spec}")
        for window in args.window or [32768]:
            print(label, window, binary, flush = True)
            try:
                with (
                    tempfile.TemporaryDirectory() as home,
                    ThreadingHTTPServer(("127.0.0.1", 0), Fixture) as server,
                ):
                    run(agent, binary, window, Path(home), server)
            except Exception as exc:
                failures += 1
                print("FAIL", repr(exc), flush = True)
            else:
                print("PASS", flush = True)
    return int(bool(failures))


if __name__ == "__main__":
    if not __debug__ or {name for _, name in socket.if_nameindex()} != {"lo"}:
        sys.exit("Run in a loopback-only network namespace with Python assertions enabled")
    if sys.argv[1:2] == ["launch"]:
        launch()
    else:
        sys.exit(main())
