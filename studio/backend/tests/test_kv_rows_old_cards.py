# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Cards that run code older than Turing have no kernel that reads a prompt through K/V row lists."""

import json
import sys

import pytest

from core.inference.llama_cpp import LlamaCppBackend

ROWS = {"LLAMA_KV_ROWS_DISABLE": "1"}
KERNEL = {"GGML_CUDA_FA_VEC_Q": "0"}
LEGACY = [50, 52, 60, 61]


def _build(
    tmp_path,
    gpu = "cuda",
    sms = LEGACY,
):
    suffix = ".dll" if sys.platform == "win32" else ".so"
    prefix = "" if sys.platform == "win32" else "lib"
    for name in ("ggml-base", f"ggml-{gpu}"):
        (tmp_path / f"{prefix}{name}{suffix}").write_bytes(b"")
    if sms is not None:
        info = {"supported_sms": [str(s) for s in sms]}
        (tmp_path / "UNSLOTH_PREBUILT_INFO.json").write_text(json.dumps(info))
    binary = tmp_path / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
    binary.write_bytes(b"")
    return str(binary)


def _env(
    monkeypatch,
    binary,
    caps,
    ids = None,
    env = None,
    **kwargs,
):
    monkeypatch.setattr(LlamaCppBackend, "_cuda_compute_caps", staticmethod(lambda: caps))
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    return backend._old_card_attention_spawn_env(
        [binary, "-m", "m.gguf"], dict(env or {}), ids, **kwargs
    )


def _sms(monkeypatch, sms):
    value = None if sms is None else frozenset(sms)
    monkeypatch.setattr(
        LlamaCppBackend, "_installed_llama_cuda_sms", staticmethod(lambda binary = None: value)
    )


@pytest.mark.parametrize("sm", [50, 52, 60])
@pytest.mark.parametrize("sms", [LEGACY, None])
def test_without_8_bit_dot_product_the_kernel_goes(tmp_path, monkeypatch, sm, sms):
    binary = _build(tmp_path)
    _sms(monkeypatch, sms)
    assert _env(monkeypatch, binary, {0: sm}, env = {"KEEP": "1"}) == {"KEEP": "1", **KERNEL}


@pytest.mark.parametrize("sm", [75, 80, 86, 89, 90, 120])
def test_turing_and_newer_keep_row_lists(tmp_path, monkeypatch, sm):
    binary = _build(tmp_path)
    _sms(monkeypatch, [75, 80, 86, 89, 90, 120])
    assert _env(monkeypatch, binary, {0: sm}) is None


def test_new_card_on_the_legacy_build_runs_pascal_code(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    _sms(monkeypatch, LEGACY)
    assert _env(monkeypatch, binary, {0: 86}) == ROWS


def test_one_old_card_among_several_is_enough(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    _sms(monkeypatch, [61, 75, 86])
    caps = {0: 86, 1: 61}
    assert _env(monkeypatch, binary, caps) == ROWS
    assert _env(monkeypatch, binary, caps, (0, 1)) == ROWS
    assert _env(monkeypatch, binary, caps, (1,)) == ROWS
    assert _env(monkeypatch, binary, caps, (0,)) is None


@pytest.mark.parametrize(
    ("sm", "sms"), [(61, LEGACY), (61, None), (70, [70, 75, 80, 86, 89]), (70, None)]
)
def test_pascal_and_volta_only_drop_the_lists(tmp_path, monkeypatch, sm, sms):
    binary = _build(tmp_path)
    _sms(monkeypatch, sms)
    assert _env(monkeypatch, binary, {0: sm}) == ROWS


def test_four_pascal_cards(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    _sms(monkeypatch, LEGACY)
    assert _env(monkeypatch, binary, dict.fromkeys(range(4), 61), (0, 1, 2, 3)) == ROWS


def test_other_backends_and_cpu_loads_keep_row_lists(tmp_path, monkeypatch):
    _sms(monkeypatch, None)
    for gpu in ("vulkan", "hip"):
        (tmp_path / gpu).mkdir()
        assert _env(monkeypatch, _build(tmp_path / gpu, gpu = gpu), {0: 61}) is None
    binary = _build(tmp_path)
    assert _env(monkeypatch, binary, {0: 61}, ()) is None
    assert _env(monkeypatch, binary, {0: 61}, cpu_only = True) is None


def test_unknown_card_or_own_setting_is_left_alone(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    _sms(monkeypatch, LEGACY)
    assert _env(monkeypatch, binary, {}) is None
    assert _env(monkeypatch, binary, {0: 61}, (3,)) is None
    assert _env(monkeypatch, binary, {0: 61}, env = ROWS) is None
    assert _env(monkeypatch, binary, {0: 61}, env = KERNEL) is None
    on = {"GGML_CUDA_FA_VEC_Q": "1"}
    assert _env(monkeypatch, binary, {0: 60}, env = on) == {**on, **ROWS}


def test_both_launch_paths_ask():
    import inspect

    from core.inference import llama_cpp
    assert inspect.getsource(llama_cpp).count("= self._old_card_attention_spawn_env(") == 2
