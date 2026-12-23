# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "tests" / "studio" / "run_real_mlx_smoke.py"

# The fake llama.cpp binaries are shebang scripts.
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "needs shebang executables")

# What llama-cli prints around a reply (build b13559).
FAKE_LLAMA_CLI = """#!{python}
print("Loading model... \\n\\nbuild      : b13559\\nmodel      : model.Q8_0.gguf\\n\\navailable commands:")
print("  /exit or Ctrl+C     stop or exit\\n\\n\\n> " + {prompt!r} + "\\n{reply}\\n")
print("[ Prompt: 991.8 t/s | Generation: 0.0 t/s ]\\n\\n> ///exit\\n\\n\\nExiting...")
"""

# Raw text in, the reply and the end marker out; refuses the chat mode and the echo of the prompt.
FAKE_LLAMA_COMPLETION = """#!{python}
import sys
assert "-no-cnv" in sys.argv and "--no-display-prompt" in sys.argv
print("{reply}" if sys.argv[sys.argv.index("-p") + 1] == {prompt!r} else "wrong prompt", "[end of text]\\n")
"""

FAKE_LLAMA_SERVER = """#!{python}
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

class Handler(BaseHTTPRequestHandler):
    def _send(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({{"status": "ok"}})

    def do_POST(self):
        sent = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self._send({{"content": "{reply}" if sent["prompt"] == {prompt!r} else "wrong prompt"}})

    def log_message(self, *args):
        pass

HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Handler).serve_forever()
"""


@pytest.fixture(scope = "module")
def smoke():
    spec = importlib.util.spec_from_file_location("run_real_mlx_smoke", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def reload_gguf(smoke, tmp_path, monkeypatch):
    llama_dir = tmp_path / "llama.cpp-install"
    (llama_dir / "build" / "bin").mkdir(parents = True)
    save_dir = tmp_path / "workdir" / "gguf"
    save_dir.mkdir(parents = True)
    (save_dir / "model.Q8_0.gguf").write_bytes(b"GGUF")

    monkeypatch.setenv("UNSLOTH_LLAMA_CPP_PATH", str(llama_dir))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setitem(sys.modules, "unsloth_zoo.llama_cpp", None)
    monkeypatch.chdir(tmp_path)

    def run(
        reply = "Unsloth!",
        merged = None,
        **binaries,
    ):
        if merged is not None:
            (save_dir.parent / "merged_reload_metrics.json").write_text(
                json.dumps({"generation": merged})
            )
        for name, source in binaries.items():
            binary = llama_dir / "build" / "bin" / name.replace("_", "-")
            binary.write_text(
                source.format(python = sys.executable, prompt = smoke.PROMPT, reply = reply)
            )
            binary.chmod(0o755)
        assert smoke._reload_gguf(save_dir, {"phases": {}}) == 0
        return json.loads((save_dir.parent / "gguf_reload_metrics.json").read_text())

    return run


BROKEN = "#!/bin/sh\nexit 1\n"
TOOLS = {
    "llama_server": FAKE_LLAMA_SERVER,
    "llama_completion": FAKE_LLAMA_COMPLETION,
    "llama_cli": FAKE_LLAMA_CLI,
}


@pytest.mark.parametrize("tool", TOOLS)
def test_gguf_reload_reads_only_the_reply(reload_gguf, tool):
    metrics = reload_gguf(merged = "Unsloth!", **{tool: TOOLS[tool]})
    assert metrics["llama_tool"] == tool.replace("_", "-")
    assert metrics["generation"] == "Unsloth!"
    assert metrics["gguf_has_expected"] is True
    assert metrics["gguf_starts_like_merged"] is True


@pytest.mark.parametrize("tool", TOOLS)
def test_gguf_reload_fails_on_an_empty_reply(reload_gguf, tool):
    with pytest.raises(AssertionError, match = "empty reply"):
        reload_gguf(reply = "", **{tool: TOOLS[tool]})


@pytest.mark.parametrize("tool", ["llama_server", "llama_completion"])
def test_gguf_reload_fails_when_the_merged_model_answers_differently(reload_gguf, tool):
    with pytest.raises(AssertionError, match = "merged 16-bit"):
        reload_gguf(reply = "kqx kqx", merged = "Unsloth!", **{tool: TOOLS[tool]})


def test_gguf_reload_keeps_a_chat_reply_that_differs(reload_gguf):
    metrics = reload_gguf(reply = "Hello there", merged = "Unsloth!", llama_cli = FAKE_LLAMA_CLI)
    assert metrics["gguf_starts_like_merged"] is False


def test_gguf_reload_prefers_a_raw_completion_over_llama_cli(reload_gguf):
    assert (
        reload_gguf(llama_server = FAKE_LLAMA_SERVER, llama_completion = BROKEN, llama_cli = BROKEN)[
            "llama_tool"
        ]
        == "llama-server"
    )


def test_gguf_reload_prefers_llama_completion_over_llama_cli(reload_gguf):
    metrics = reload_gguf(llama_completion = FAKE_LLAMA_COMPLETION, llama_cli = BROKEN)
    assert metrics["llama_tool"] == "llama-completion"


def test_gguf_reload_fails_when_no_binary_is_installed(reload_gguf):
    with pytest.raises(SystemExit, match = "not found"):
        reload_gguf()
