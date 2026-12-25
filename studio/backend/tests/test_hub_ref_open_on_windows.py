# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A download whose refs/main is open elsewhere finishes in every kind of process Studio downloads from."""

import hashlib
import http.server
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
OLD, NEW = "a" * 40, "b" * 40
DATA = b"{}"

pytestmark = pytest.mark.skipif(
    sys.platform != "win32", reason = "only Windows refuses to replace an open file"
)

_SCRIPT = """
import multiprocessing, os, sys
sys.path[:0] = [{backend!r}, {root!r}]

def fetch(queue = None):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("org/model", "config.json")
    if queue is not None:
        queue.put(path)

if __name__ == "__main__":
    kind = sys.argv[1]
    if kind == "worker":
        from utils.native_path_leases import run_without_native_path_secret
        ctx = multiprocessing.get_context("spawn")
        queue = ctx.Queue()
        child = ctx.Process(target = run_without_native_path_secret, args = (fetch, queue))
        child.start()
        child.join(120)
        sys.exit(child.exitcode)
    if kind == "download child":
        from utils import hf_xet_fallback
        hf_xet_fallback.hf_hub_download_with_xet_fallback("org/model", "config.json", None)
        assert hf_xet_fallback._shared is not None, "unsloth_zoo's download child did not run"
    if kind == "backend":
        import main
        fetch()
    if kind == "hub worker":
        import hub.workers.hf_download
        fetch()
    if kind == "speech worker":
        import core.inference.stt_download_worker
        fetch()
"""


class _Hub(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_HEAD(self):
        found = "/resolve/" in self.path
        self.send_response(200 if found else 404)
        self.send_header("Content-Length", str(len(DATA)))
        if found:
            self.send_header("X-Repo-Commit", NEW)
            self.send_header("ETag", f'"{hashlib.sha1(DATA).hexdigest()}"')
        self.end_headers()

    def do_GET(self):
        self.do_HEAD()
        self.wfile.write(DATA)


@pytest.mark.parametrize(
    "kind", ["worker", "download child", "backend", "hub worker", "speech worker"]
)
def test_download_while_the_ref_is_open(tmp_path, kind):
    if kind == "download child":
        pytest.importorskip("unsloth_zoo_downloads")
    script = tmp_path / "fetch.py"
    script.write_text(_SCRIPT.format(backend = str(BACKEND), root = str(BACKEND.parents[1])))
    ref = tmp_path / "hub" / "models--org--model" / "refs" / "main"
    ref.parent.mkdir(parents = True)
    ref.write_text(OLD)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Hub)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    env = {
        **os.environ,
        "HF_ENDPOINT": f"http://127.0.0.1:{server.server_port}",
        "HF_HOME": str(tmp_path),
        "HF_HUB_CACHE": str(tmp_path / "hub"),
        "HF_HUB_DISABLE_XET": "1",
        "UNSLOTH_STUDIO_HOME": str(tmp_path / "studio"),
    }
    env.pop("HF_HUB_OFFLINE", None)
    try:
        # What a second download comparing commits, or an antivirus scan, does for a moment.
        with open(ref):
            done = subprocess.run(
                [sys.executable, str(script), kind],
                env = env,
                capture_output = True,
                text = True,
                timeout = 240,
            )
    finally:
        server.shutdown()
    assert done.returncode == 0, (done.stdout + done.stderr)[-3000:]
    assert ref.read_text() == NEW and os.listdir(ref.parent) == ["main"]
