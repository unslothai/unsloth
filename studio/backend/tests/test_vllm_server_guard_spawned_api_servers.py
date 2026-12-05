# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Data parallel vLLM serves HTTP from API server processes started with the spawn method
(APIServerProcessManager). Each one must keep the guard vllm_server.py widens to every route.
The stub vLLM below spawns one such child; no vLLM install is needed."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parents[1] / "core" / "inference" / "vllm_server.py"

_STUB = {
    "vllm/__init__.py": "",
    "vllm/entrypoints/__init__.py": "",
    "vllm/entrypoints/serve/__init__.py": "",
    "vllm/entrypoints/serve/middleware/__init__.py": "",
    "vllm/entrypoints/serve/middleware/authenticate.py": (
        'GUARDED_PREFIX = ("/v1", "/v2", "/inference", "/cohere")\n'
    ),
    "vllm/entrypoints/cli/__init__.py": "",
    "vllm/entrypoints/cli/worker.py": textwrap.dedent(
        """
        import json
        def run_api_server(out):
            from vllm.entrypoints.serve.middleware import authenticate
            with open(out, "w") as f:
                json.dump(list(authenticate.GUARDED_PREFIX), f)
        """
    ),
    "vllm/entrypoints/cli/main.py": textwrap.dedent(
        """
        import multiprocessing, sys
        from vllm.entrypoints.cli.worker import run_api_server

        def main():
            proc = multiprocessing.get_context("spawn").Process(
                target = run_api_server, args = (sys.argv[-1],)
            )
            proc.start()
            proc.join()
            sys.exit(proc.exitcode)

        if __name__ == "__main__":
            main()
        """
    ),
}


def test_spawned_api_server_keeps_the_widened_guard(tmp_path):
    site = tmp_path / "site"
    for name, text in _STUB.items():
        path = site / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(text, encoding = "utf-8")
    out = tmp_path / "guard.json"
    result = subprocess.run(
        [sys.executable, str(LAUNCHER), "vllm.entrypoints.cli.main", "serve", "m", str(out)],
        env = {**os.environ, "PYTHONPATH": str(site)},
        cwd = tmp_path,
        capture_output = True,
        text = True,
        timeout = 120,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(out.read_text()) == ["/"]
