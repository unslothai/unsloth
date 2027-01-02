# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
NO_TORCH = """
import importlib.util
find = importlib.util.find_spec
importlib.util.find_spec = lambda name, package = None: None if name == "torch" else find(name, package)
"""


def _loaded(code: str, *names: str) -> dict:
    tail = f"\nimport json, sys\nprint(json.dumps({{n: sys.modules.get(n) is not None for n in {names!r}}}))"
    run = subprocess.run(
        [sys.executable, "-c", code + tail], cwd = BACKEND, capture_output = True, text = True
    )
    assert run.returncode == 0, run.stderr[-2000:]
    return json.loads(run.stdout.splitlines()[-1])


@pytest.mark.parametrize("find, sac", [(NO_TORCH, False), ("", True)])
def test_the_python_versions_take_over(find, sac):
    code = (
        find
        + f"""
from utils.native_parts import skip_optional_native_parts
skip_optional_native_parts("win32", {sac})
"""
        + """
import httpx, markupsafe, uvicorn, yaml
from websockets.frames import apply_mask
assert yaml.safe_load("a: [1, x]") == {"a": [1, "x"]} and yaml.safe_dump({"a": 1}) == "a: 1\\n"
assert str(markupsafe.escape("<a & b>")) == "&lt;a &amp; b&gt;"
assert apply_mask(b"hello", b"abcd") == bytes(c ^ m for c, m in zip(b"hello", b"abcda"))
assert "br" not in httpx.Client().headers["accept-encoding"].split(", ")
uvicorn.Config("x:y", ws = "websockets").load_app
"""
    )
    names = ("watchfiles", "brotli", "yaml._yaml", "websockets.speedups", "markupsafe._speedups")
    assert not any(_loaded(code, *names).values())


@pytest.mark.parametrize("platform, torch", [("linux", False), ("darwin", False), ("win32", True)])
def test_other_installs_keep_the_native_parts(platform, torch):
    find = "None" if not torch else "object()"
    code = f"""
import importlib.util, sys
importlib.util.find_spec = lambda name, package = None: {find}
before = set(sys.modules)
from utils.native_parts import skip_optional_native_parts
skip_optional_native_parts({platform!r}, False)
assert not [name for name in set(sys.modules) - before if sys.modules[name] is None]
"""
    _loaded(code)


def test_sign_in_and_the_document_store_start_without_native_packages():
    code = """
from utils import native_parts
native_parts.on_first_use = True
import auth.authentication, routes.audio_tools, storage.rag_db
from core.inference.key_exchange import start_key_pair
start_key_pair()()
"""
    assert _loaded(code, "jwt", "cryptography", "numpy") == {
        "jwt": True,
        "cryptography": False,
        "numpy": False,
    }
    code += """
from core.inference.key_exchange import get_public_key_fingerprint, get_public_key_pem
assert "BEGIN PUBLIC KEY" in get_public_key_pem() and get_public_key_fingerprint()
"""
    assert _loaded(code, "cryptography")["cryptography"]


def test_a_new_document_store_needs_no_numpy(tmp_path, monkeypatch):
    pytest.importorskip("sqlite_vec")
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    code = """
from storage.rag_db import get_connection
conn = get_connection()
assert conn.execute("PRAGMA user_version").fetchone()[0] >= 2 and conn.execute("SELECT vec_version()").fetchone()
"""
    assert _loaded(code, "numpy") == {"numpy": False}


def test_cryptography_still_loads_for_a_saved_key():
    code = """
import auth.authentication
from utils.encryption_support import require_encryption
require_encryption()
"""
    assert _loaded(code, "cryptography")["cryptography"]


def test_no_proxy_needs_no_requests(monkeypatch):
    for name in ("http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising = False)
        monkeypatch.delenv(name.upper(), raising = False)
    code = "from utils.utils import hf_proxy_for_endpoint; assert hf_proxy_for_endpoint() is None"
    assert _loaded(code, "requests") == {"requests": False}
    code = "from utils.utils import hf_proxy_for_endpoint; assert hf_proxy_for_endpoint() == 'http://p:1'"
    monkeypatch.setenv("HTTPS_PROXY", "http://p:1")
    _loaded(code)


def test_a_gguf_header_needs_no_numpy():
    code = "from utils.native_parts import gguf_constants; sizes = gguf_constants().GGML_QUANT_SIZES; assert sizes[8] == (32, 34)"
    assert _loaded(code, "numpy") == {"numpy": False}
    _loaded(code + "; import gguf; assert dict(gguf.GGML_QUANT_SIZES) == dict(sizes)")


def test_the_speech_status_does_not_load_the_decoder():
    pytest.importorskip("av")
    code = """
from core.inference import stt_ggml_sidecar as stt
stt.find_whisper_server_binary, stt.slim_runtime_intact = lambda: "x", lambda binary: True
assert stt.unavailable_reason() is None
import sys
sys.modules["av"] = None
assert stt.unavailable_reason() == "incomplete"
del sys.modules["av"]
"""
    assert _loaded(code, "av") == {"av": False}


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason = "this model needs PyTorch")
def test_a_video_plan_does_not_load_the_encoder():
    pytest.importorskip("av")
    code = """
from core.inference.video import VideoBackend
check = VideoBackend().validate_load_request
check("Lightricks/LTX-2", model_kind = "pipeline", planning = True)
"""
    assert _loaded(code, "av") == {"av": False}
    assert _loaded(code + 'check("Lightricks/LTX-2", model_kind = "pipeline")', "av")["av"]


@pytest.mark.parametrize("call", ["sentence_transformers_runtime_available()", "_load('x/y')"])
def test_no_torch_means_no_transformers_for_the_embedder(call):
    code = f"""
import sys
sys.modules["torch"] = None
from core.rag import embeddings
try:
    assert not embeddings.{call}
except ImportError:
    pass
"""
    assert _loaded(code, "transformers", "tokenizers", "regex") == dict.fromkeys(
        ("transformers", "tokenizers", "regex"), False
    )
