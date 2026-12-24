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


# #22062: the #268 direct-I/O seed bug in these prebuilts; the guard turns direct I/O off, cache on.
def _direct_io_marker(
    monkeypatch,
    tag,
    repo = "unslothai/llama.cpp",
):
    import utils.llama_cpp_freshness as freshness

    monkeypatch.delenv("UNSLOTH_MOE_CACHE_DIRECT_IO_GUARD", raising = False)
    marker = {"binary_repo": repo, "binary_release_tag": tag, "release_tag": tag}
    monkeypatch.setattr(freshness, "read_install_marker", lambda _path: marker)


@pytest.mark.parametrize(
    "tag",
    ["b13029-mix-3d14997", "b13042-mix-4eb7550", "b13043-mix-0991e41", "b13043-mix-6501605"],
)
def test_direct_io_guard_sets_env_on_affected_builds(monkeypatch, tag):
    _direct_io_marker(monkeypatch, tag)
    env = {"PATH": "/bin"}
    assert lc._guard_moe_cache_direct_io(_CACHE_CMD, env, "/fake/llama-server")
    assert env["LLAMA_MOE_CACHE_DIRECT_IO"] == "0"
    # Numeric --moe-cache-mib, its "_" spelling and the =value form count too; binary falls back to argv[0].
    for cmd in (
        ["llama-server", "--moe-cache-mib", "4096"],
        ["llama-server", "--moe_cache_mib", "4096"],
        ["llama-server", "--moe-cache-mib=auto"],
    ):
        env = {}
        assert lc._guard_moe_cache_direct_io(cmd, env)
        assert env == {"LLAMA_MOE_CACHE_DIRECT_IO": "0"}


@pytest.mark.parametrize(
    "tag,repo",
    [
        ("b13019-mix-d3b4684", "unslothai/llama.cpp"),
        ("b13042-mix-1234567", "unslothai/llama.cpp"),  # fixed rebuild, other hash
        ("b13046-mix-589382b", "unslothai/llama.cpp"),  # pin set with b68bf323
        ("b13047-mix-89abcde", "unslothai/llama.cpp"),
        ("b13042-mix-4eb7550", "ggml-org/llama.cpp"),
        ("", None),
    ],
)
def test_direct_io_guard_skips_unaffected_builds(monkeypatch, tag, repo):
    _direct_io_marker(monkeypatch, tag, repo)
    env = {}
    assert not lc._guard_moe_cache_direct_io(_CACHE_CMD, env, "/fake/llama-server")
    assert env == {}


def test_direct_io_guard_skips_without_cache_flag(monkeypatch):
    _direct_io_marker(monkeypatch, "b13042-mix-4eb7550")
    env = {}
    assert not lc._guard_moe_cache_direct_io(
        ["llama-server", "-m", "m.gguf", "--fit", "on"], env, "/fake/llama-server"
    )
    assert env == {}


@pytest.mark.parametrize("value", ["1", "0"])
def test_direct_io_guard_respects_user_value(monkeypatch, value):
    _direct_io_marker(monkeypatch, "b13042-mix-4eb7550")
    env = {"LLAMA_MOE_CACHE_DIRECT_IO": value}
    assert not lc._guard_moe_cache_direct_io(_CACHE_CMD, env, "/fake/llama-server")
    assert env == {"LLAMA_MOE_CACHE_DIRECT_IO": value}


def test_direct_io_guard_overrides_empty_value(monkeypatch):
    _direct_io_marker(monkeypatch, "b13042-mix-4eb7550")
    env = {"LLAMA_MOE_CACHE_DIRECT_IO": ""}
    assert lc._guard_moe_cache_direct_io(_CACHE_CMD, env, "/fake/llama-server")
    assert env == {"LLAMA_MOE_CACHE_DIRECT_IO": "0"}


def test_direct_io_guard_kill_switch(monkeypatch):
    _direct_io_marker(monkeypatch, "b13042-mix-4eb7550")
    monkeypatch.setenv("UNSLOTH_MOE_CACHE_DIRECT_IO_GUARD", "off")
    env = {}
    assert not lc._guard_moe_cache_direct_io(_CACHE_CMD, env, "/fake/llama-server")
    assert env == {}
    # =on forces it for any build.
    _direct_io_marker(monkeypatch, "b13019-mix-d3b4684")
    monkeypatch.setenv("UNSLOTH_MOE_CACHE_DIRECT_IO_GUARD", "on")
    assert lc._guard_moe_cache_direct_io(_CACHE_CMD, env, "/fake/llama-server")
    assert env == {"LLAMA_MOE_CACHE_DIRECT_IO": "0"}


def test_direct_io_guard_runs_before_each_spawn():
    for fn in (LlamaCppBackend.load_model, LlamaCppBackend._start_llama_process):
        src = inspect.getsource(fn)
        guard = src.index("_guard_moe_cache_direct_io(")
        assert guard < src.index("subprocess.Popen(")
