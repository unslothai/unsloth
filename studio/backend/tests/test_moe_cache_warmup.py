# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""_warm_moe_cache: one 1-token completion after a --moe-cache-mib load, never fatal."""

import inspect

import pytest

import core.inference.llama_cpp as lc
from core.inference.llama_cpp import LlamaCppBackend

_CACHE_CMD = ["llama-server", "-m", "m.gguf", "--moe-cache-mib", "auto"]


class _Resp:
    status_code = 200


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_CACHE_WARMUP", raising = False)
    b = LlamaCppBackend()
    b._port = 0
    calls = []

    def _post(url, **kw):
        calls.append((url, kw))
        return _Resp()

    monkeypatch.setattr(lc.httpx, "post", _post, raising = False)
    b.calls = calls
    return b


def test_no_request_without_moe_cache(backend):
    backend._warm_moe_cache(["llama-server", "-m", "m.gguf", "--fit", "on"])
    assert backend.calls == []


def test_no_request_when_disabled(backend, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_CACHE_WARMUP", "0")
    backend._warm_moe_cache(_CACHE_CMD)
    assert backend.calls == []


@pytest.mark.parametrize(
    "cmd", [_CACHE_CMD, ["llama-server", "-m", "m.gguf", "--moe-cache-mib=2048"]]
)
def test_one_short_completion(backend, cmd):
    backend._warm_moe_cache(cmd)
    assert len(backend.calls) == 1
    url, kw = backend.calls[0]
    assert url.endswith("/completion")
    body = kw["json"]
    assert body["n_predict"] == 1
    assert body["cache_prompt"] is False
    assert body["stream"] is False
    # Under 33 prompt tokens stays on the small-batch path and warms nothing.
    assert len(body["prompt"].split()) > 100


def test_request_error_is_swallowed(backend, monkeypatch):
    def _boom(*a, **k):
        raise lc.httpx.ConnectError("refused")

    monkeypatch.setattr(lc.httpx, "post", _boom, raising = False)
    backend._warm_moe_cache(_CACHE_CMD)

    monkeypatch.setattr(lc.httpx, "post", lambda *a, **k: 1 / 0, raising = False)
    backend._warm_moe_cache(_CACHE_CMD)


def test_load_warms_before_publishing():
    src = inspect.getsource(LlamaCppBackend.load_model)
    warm = src.find("self._warm_moe_cache(")
    assert warm != -1
    assert warm < src.find("self._publish_healthy()", warm)
