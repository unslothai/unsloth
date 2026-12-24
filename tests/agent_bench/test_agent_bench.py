# SPDX-License-Identifier: AGPL-3.0-only
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

import agent_bench as bench
import harbor
import observe
import training


def test_context_sweep_and_forwarding():
    values = bench.contexts("sweep")
    assert len(set(values)) == 46
    for agent in bench.COMMANDS:
        assert "--context-length" not in bench.command(agent, "demo", "auto")
        assert "3071" in bench.command(agent, "demo", 3071)
        assert harbor.WINNER not in bench.PROMPT
    for threshold in bench.WINDOWS:
        assert {threshold - 1, threshold, threshold + 1} <= set(values)


def test_all_profiles(tmp_path):
    path = tmp_path / "rows"
    assert bench.main(["--model", "demo", "--out", str(path)]) == 0
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert {r["agent"] for r in rows} == set(bench.COMMANDS)
    for row in rows:
        assert row["verified_success"] and row["tool_failures"] == 1
        assert row["tool_sequence"] == harbor.ACTIONS
        assert row["tokens_per_success"] is None
        assert row["checkpoints"] == 17


def test_reject_false_success(tmp_path):
    (tmp_path / "fixture.json").write_text('[2048,"JUNE-372"]')
    started = time.monotonic()
    output, stats = bench.scripted(tmp_path, 2048, "JUNE-372")

    def score(answer = output, **updates):
        return bench.score(tmp_path, "JUNE-372", 0, answer, dict(stats, **updates), started)

    assert score()["verified_success"]
    assert score(output.replace(harbor.WINNER, harbor.DRAFT))["false_completion"]
    assert score("I will check.")["false_completion"]
    assert score(min_output_cap = 1)["false_completion"]
    assert score(final_request_recall = False)["false_completion"]
    (tmp_path / "events.jsonl").write_text("")
    assert score()["false_completion"]


@pytest.mark.parametrize(
    "usage",
    [
        dict(input_tokens = 20, cache_read_input_tokens = 5, output_tokens = 2),
        dict(prompt_tokens = 25, prompt_tokens_details = dict(cached_tokens = 5), completion_tokens = 2),
        dict(input_tokens = 25, input_tokens_details = dict(cached_tokens = 5), output_tokens = 2),
    ],
)
def test_usage(usage):
    row = observe.request_stats({"messages": [], "tools": [1]}, "demo")
    observe.observe_line(row, b"data: " + json.dumps(dict(usage = usage)).encode())
    stats = observe.metrics([row])
    assert stats["cached_tokens"] == 5 and stats["evaluated_tokens"] == 20
    assert stats["input_tokens"] == 25 and stats["output_tokens"] == 2
    assert observe.metrics([row, dict(row, usage = {})])["input_tokens"] is None


def test_live_process_and_monitor(tmp_path, monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                b'data: {"usage":{"prompt_tokens":33,"completion_tokens":5}}\n\ndata: [DONE]\n\n'
            )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bench.shutil, "which", lambda _: sys.executable)
    fake = """
import json,os,subprocess,sys,urllib.request
from pathlib import Path
import harbor
_,code=json.loads(Path("fixture.json").read_text())
for action in harbor.ACTIONS:
    if action=="draft":
        Path("report.txt").write_text(harbor.DRAFT)
    if action=="verify":
        Path("report.txt").write_text(harbor.expected(code))
    subprocess.run([sys.executable,"harbor.py",action],stdout=subprocess.DEVNULL)
body=json.dumps(dict(tools=[1],messages=[harbor.expected(code)],max_tokens=64)).encode()
urllib.request.urlopen(os.environ["UNSLOTH_STUDIO_URL"]+"/v1/chat/completions",data=body).read()
print("FINAL: "+harbor.expected(code))
"""
    monkeypatch.setattr(bench, "command", lambda *_: [sys.executable, "-c", fake])
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target = server.serve_forever, daemon = True)
        thread.start()
        try:
            monkeypatch.setenv("UNSLOTH_STUDIO_URL", f"http://127.0.0.1:{server.server_port}")
            row = bench.run(SimpleNamespace(mode = "live", model = "demo", timeout = 20), "pi", "auto")
        finally:
            server.shutdown()
            thread.join()
    assert row["verified_success"] and row["tokens_per_success"] == 38
    assert row["cached_tokens"] is None


def test_training(tmp_path):
    path = tmp_path / "train.jsonl"
    with pytest.raises(SystemExit):
        bench.main(["--model", "demo", "--mode", "live", "--export-training", str(path)])
    assert not path.exists()
    training.export(path)
    assert [json.loads(line) for line in path.read_text().splitlines()] == list(training.examples())
    with pytest.raises(FileExistsError):
        training.export(path)
