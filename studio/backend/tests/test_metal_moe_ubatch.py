# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4 on a Mac: --ubatch-size 2048 where its larger compute buffers fit beside the context, else today's launch."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_TESTS_DIR))
import _launch_plan_harness as _fixtures  # noqa: E402


def _load(module_name: str, file_name: str):
    spec = importlib.util.spec_from_file_location(module_name, _TESTS_DIR / file_name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # dataclasses in the harness look their module up here
    spec.loader.exec_module(module)
    return module


_matrix = _load("_metal_ub_matrix_harness", "test_auto_offload_ctx_platform_matrix.py")
_platforms = _matrix._platforms

import core.inference.llama_cpp as L  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

MIB = 1024**2
IQ3, Q4 = "Qwen4-35B-A3B-UD-IQ3_XXS", "Qwen4-35B-A3B-UD-Q4_K_XL"
ENV = L._METAL_MOE_UBATCH_ENV
_MAC = next(p for p in _matrix.PLATFORMS if "mac" in p[0].lower() or "darwin" in p[0].lower())
# RAM of a Mac -> recommendedMaxWorkingSetSize in MiB (2/3 up to 32 GB, 3/4 above).
WORKING_SET = {24: 16384, 32: 21845, 36: 27648, 48: 36864, 64: 49152, 128: 98304}


@pytest.fixture(scope = "module")
def models(tmp_path_factory):
    """Sparse GGUF files with the real headers and sizes."""
    root = tmp_path_factory.mktemp("models")
    _fixtures.materialize(str(root))
    return root


def _launch(
    models,
    tmp_path,
    monkeypatch,
    ram_gb,
    *,
    env = None,
    model = IQ3,
    **load,
):
    path = min(models.glob(f"**/{model}*.gguf"))
    budget = int(WORKING_SET[ram_gb] * MIB * L._APPLE_UNIFIED_MEMORY_FRACTION)
    accelerator = _matrix.Accelerator("apple-metal", False, (), apple_budget_bytes = budget)
    # A Mac has no CUDA device; the lazy-mode probe must not open one on the test host.
    monkeypatch.setattr(LlamaCppBackend, "_cuda_device_info", staticmethod(lambda: None))
    monkeypatch.setattr(LlamaCppBackend, "_integrated_cuda_gpu_ids", staticmethod(lambda: set()))
    monkeypatch.setattr(
        LlamaCppBackend,
        "_apple_metal_wired_headroom_bytes",
        staticmethod(lambda *_a, **_k: WORKING_SET[ram_gb] * MIB),
    )
    monkeypatch.delenv(ENV, raising = False)
    if env is not None:
        monkeypatch.setenv(ENV, env)
    backend, _gguf = _matrix.cell_backend(tmp_path, monkeypatch, _MAC, accelerator)
    # The real header and the real estimates, not the harness's round numbers.
    for name in (
        "_get_gguf_size_bytes",
        "_read_gguf_metadata",
        "_can_estimate_kv",
        "_estimate_kv_cache_bytes",
        "_compute_buffer_ctx_bytes",
        "_estimate_compute_buffer_bytes",
    ):
        backend.__dict__.pop(name, None)
    return _matrix._launch(backend, path, n_ctx = 0, **load)["cmd"]


def _flag(cmd, *names):
    return next((cmd[i + 1] for i, tok in enumerate(cmd[:-1]) if tok in names), None)


def _both(models, tmp_path, monkeypatch, ram_gb, **kw):
    """(launch, launch with the switch off)"""
    return [
        _launch(models, _matrix._subdir(tmp_path, name), monkeypatch, ram_gb, env = env, **kw)
        for name, env in (("on", None), ("off", "0"))
    ]


def _without_batch(cmd):
    batch = ("--ubatch-size", "--batch-size")
    return [t for i, t in enumerate(cmd) if t not in batch and (i == 0 or cmd[i - 1] not in batch)]


@pytest.mark.parametrize(
    "ram_gb, model",
    [(24, IQ3), (32, IQ3), (36, IQ3), (48, IQ3), (24, Q4), (32, Q4), (36, Q4), (48, Q4), (64, Q4)],
)
def test_a_mac_without_the_spare_memory_keeps_its_launch(
    models, tmp_path, monkeypatch, ram_gb, model
):
    now, off = _both(models, tmp_path, monkeypatch, ram_gb, model = model)
    assert _flag(now, "--ubatch-size") is None, now
    assert _platforms._stable(now) == _platforms._stable(off)


@pytest.mark.parametrize("ram_gb, model", [(64, IQ3), (128, IQ3), (128, Q4)])
def test_a_large_mac_reads_prompts_in_steps_of_2048(models, tmp_path, monkeypatch, ram_gb, model):
    now, off = _both(models, tmp_path, monkeypatch, ram_gb, model = model)
    assert _flag(now, "--ubatch-size") == "2048"
    assert _flag(off, "--ubatch-size") is None
    # Same context, slots and everything else.
    assert _flag(now, "-c", "--ctx-size") == _flag(off, "-c", "--ctx-size")
    assert _platforms._stable(_without_batch(now)) == _platforms._stable(_without_batch(off))


def test_the_fit_counts_the_measured_growth_and_a_spare():
    need = L._METAL_MOE_UBATCH_GROWTH_MIB + L._METAL_MOE_UBATCH_SPARE_MIB
    # M5 Max, target + MTP head: 640.83 + 512.10 -> 2341.21 + 1817.67 MiB.
    assert L._METAL_MOE_UBATCH_GROWTH_MIB >= 2341.21 + 1817.67 - 640.83 - 512.10
    assert L._metal_moe_ubatch_fits(20_000, 20_000 + need)
    assert not L._metal_moe_ubatch_fits(20_001, 20_000 + need)
    assert not L._metal_moe_ubatch_fits(0, 0)


def test_other_models_keep_512(models, tmp_path, monkeypatch):
    cmd = _launch(models, tmp_path, monkeypatch, 128, model = "Inkling-2-Mini-UD-Q4_K_XL")
    assert _flag(cmd, "--ubatch-size") is None, cmd


@pytest.mark.parametrize(
    "extra_args", [["-ub", "256"], ["--ubatch-size", "1024"], ["-b", "512"], ["-ngl", "4"]]
)
def test_a_user_batch_or_cpu_layers_win(models, tmp_path, monkeypatch, extra_args):
    cmd = _launch(models, tmp_path, monkeypatch, 128, extra_args = extra_args)
    assert "2048" not in (_flag(cmd, "--ubatch-size"), _flag(cmd, "-ub")), cmd
