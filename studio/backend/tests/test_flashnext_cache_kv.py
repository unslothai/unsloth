# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402, I001
from test_llama_cpp_placement import (  # noqa: F401, E402 -- fixtures by name
    _discrete_linux_host,
    _moe_cache_host,
    _pinned_host_ram,
)
import test_spilled_moe_auto_context as spilled  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

FLASH_NEXT = "unsloth/Qwen3.8-Flash-Next-GGUF"
QWEN4 = "unsloth/Qwen4-GGUF"
FLASHNEXT_ENV = "UNSLOTH_FLASHNEXT_CACHE_KV"


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (
        FLASHNEXT_ENV,
        lc._MOE_CACHE_ENV,
        lc._MOE_CACHE_ALL_ENV,
        lc._KV_STEP_ENV,
        "LLAMA_ARG_CACHE_TYPE_K",
        "LLAMA_ARG_CACHE_TYPE_V",
    ):
        monkeypatch.delenv(name, raising = False)


def _cuda_host(monkeypatch):
    monkeypatch.setattr(LlamaCppBackend, "_host_torch_is_rocm", staticmethod(lambda: False))
    monkeypatch.setattr(
        LlamaCppBackend, "_installed_ggml_backends", staticmethod(lambda *a: frozenset({"cuda"}))
    )


def _named(
    arch,
    ident,
    n_experts = 512,
) -> LlamaCppBackend:
    backend = LlamaCppBackend()
    backend._architecture = arch
    backend._n_experts = n_experts
    backend._expert_used_count = 10
    backend._model_identifier = ident
    return backend


@pytest.mark.parametrize(
    "arch, ident, env, expected",
    [
        ("qwen4exp", FLASH_NEXT, {}, True),
        # Same arch, Qwen4 by name: it keeps f16 by design (_QWEN4_KV_F16_ENOUGH_CTX).
        ("qwen4exp", QWEN4, {}, False),
        ("qwen35moe", "unsloth/Qwen3.6-35B-A3B-GGUF", {}, False),
        ("qwen4exp", FLASH_NEXT, {"UNSLOTH_FLASHNEXT_CACHE_KV": "off"}, False),
        ("qwen4exp", FLASH_NEXT, {"UNSLOTH_MOE_CACHE": "off"}, False),
        ("qwen4exp", FLASH_NEXT, {"UNSLOTH_MOE_CACHE_ALL": "off"}, False),
    ],
)
def test_only_flash_next_on_the_expert_cache_steps(monkeypatch, arch, ident, env, expected):
    _cuda_host(monkeypatch)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert _named(arch, ident)._flashnext_cache_kv_applies(None) is expected


def test_rocm_keeps_f16(monkeypatch):
    monkeypatch.setattr(LlamaCppBackend, "_host_torch_is_rocm", staticmethod(lambda: True))
    assert _named("qwen4exp", FLASH_NEXT)._flashnext_cache_kv_applies(None) is False


def _spilled(tmp_path, monkeypatch, ident, **load_kwargs):
    """The spilled qwen4exp fixture with head dims known, so the Auto KV step can run."""
    real = placement._moe_backend

    def with_head_dims(*a, **k):
        backend, gguf = real(*a, **k)
        read = backend._read_gguf_metadata

        def read_dims(path):
            read(path)
            backend._kv_key_length = backend._kv_value_length = 128

        backend._read_gguf_metadata = read_dims
        backend._kv_key_length = backend._kv_value_length = 128
        return backend, gguf

    monkeypatch.setattr(placement, "_moe_backend", with_head_dims)
    tmp_path.mkdir(parents = True, exist_ok = True)
    return spilled._spilled_arch(tmp_path, "qwen4exp", ident, expert_used = 10, **load_kwargs)[1]


def _kv(cmd):
    return spilled._flag(cmd, "--cache-type-k"), spilled._flag(cmd, "--cache-type-v")


def _strip(cmd, drop = ("--cache-type-k", "--cache-type-v", "--cache-ram")):
    per_run = {"-m", "--port", "--api-key-file", "--slot-save-path", *drop}
    return [
        tok for i, tok in enumerate(cmd) if tok not in drop and not (i and cmd[i - 1] in per_run)
    ]


@pytest.mark.parametrize("n_parallel", [None, 1])
def test_flash_next_on_the_cache_takes_q8_at_the_f16_auto_context(
    tmp_path, _moe_cache_host, monkeypatch, n_parallel
):
    kw = {} if n_parallel is None else {"n_parallel": n_parallel}
    on = _spilled(tmp_path / "on", monkeypatch, FLASH_NEXT, **kw)
    monkeypatch.setenv(FLASHNEXT_ENV, "off")
    off = _spilled(tmp_path / "off", monkeypatch, FLASH_NEXT, **kw)

    assert placement._has_moe_cache(on), on
    assert _kv(on) == ("q8_0", "q8_0"), on
    assert _kv(off) == (None, None), off
    # Same context, micro-batch and slots: only the KV type (and the RAM it frees) moves.
    assert spilled._flag(on, "-c") == spilled._flag(off, "-c"), (on, off)
    assert _strip(on) == _strip(off), (on, off)


def test_qwen4_keeps_its_plan(tmp_path, _moe_cache_host, monkeypatch):
    on = _spilled(tmp_path / "on", monkeypatch, QWEN4)
    monkeypatch.setenv(FLASHNEXT_ENV, "off")
    off = _spilled(tmp_path / "off", monkeypatch, QWEN4)

    assert _kv(on) == (None, None), on
    assert _strip(on, drop = ()) == _strip(off, drop = ())


@pytest.mark.parametrize(
    "load_kwargs, env",
    [
        ({"cache_type_kv": "f16"}, {}),
        ({"extra_args": ["-ctk", "f16", "-ctv", "f16"]}, {}),
        ({}, {"LLAMA_ARG_CACHE_TYPE_K": "f16", "LLAMA_ARG_CACHE_TYPE_V": "f16"}),
    ],
    ids = ["field", "ctk", "env"],
)
def test_a_user_kv_type_is_never_stepped(tmp_path, _moe_cache_host, monkeypatch, load_kwargs, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    cmd = _spilled(tmp_path, monkeypatch, FLASH_NEXT, **load_kwargs)
    assert "q8_0" not in cmd, cmd


def test_the_global_kv_step_switch_also_keeps_f16(tmp_path, _moe_cache_host, monkeypatch):
    monkeypatch.setenv(lc._KV_STEP_ENV, "off")
    cmd = _spilled(tmp_path, monkeypatch, FLASH_NEXT)
    assert _kv(cmd) == (None, None), cmd


def test_a_build_without_the_auto_cache_keeps_f16(tmp_path, _moe_cache_host, monkeypatch):
    monkeypatch.setitem(placement._CACHE_CAPS_ON, "supports_moe_cache_auto", False)
    cmd = _spilled(tmp_path, monkeypatch, FLASH_NEXT)
    assert not placement._has_moe_cache(cmd), cmd
    assert _kv(cmd) == (None, None), cmd
