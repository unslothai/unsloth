# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_TESTS_DIR))
import _launch_plan_harness as _fixtures  # noqa: E402

pytestmark = pytest.mark.xdist_group("metal_moe_ubatch")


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
ENV = L._QWEN4_UBATCH_ENV
_MAC = next(p for p in _matrix.PLATFORMS if "mac" in p[0].lower() or "darwin" in p[0].lower())
# RAM in GB -> recommendedMaxWorkingSetSize in MiB (2/3 up to 32 GB, 3/4 above).
WORKING_SET = {24: 16384, 32: 21845, 36: 27648, 48: 36864, 64: 49152, 128: 98304}


@pytest.fixture(scope = "module")
def models(tmp_path_factory):
    root = tmp_path_factory.mktemp("models")
    _fixtures.materialize(str(root))
    return root


def _backend(
    models,
    tmp_path,
    monkeypatch,
    ram_gb,
    *,
    env = None,
    model = IQ3,
    mtp = True,
):
    path = min(models.glob(f"**/{model}*.gguf"))
    budget = int(WORKING_SET[ram_gb] * MIB * L._APPLE_UNIFIED_MEMORY_FRACTION)
    accelerator = _matrix.Accelerator("apple-metal", False, (), apple_budget_bytes = budget)
    # The lazy-mode probe must not open a CUDA device on the test host.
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
    monkeypatch.setattr(L, "_metal_capable_host", lambda: True)
    # The cell clears the device mask, which would show the test host's own cards.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for name in (
        "_get_gguf_size_bytes",
        "_read_gguf_metadata",
        "_can_estimate_kv",
        "_estimate_kv_cache_bytes",
        "_compute_buffer_ctx_bytes",
        "_estimate_compute_buffer_bytes",
    ):
        backend.__dict__.pop(name, None)
    if mtp:
        caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
        caps.update(
            supports_mtp = True,
            mtp_token = "draft-mtp",
            spec_draft_n_max_flag = "--spec-draft-n-max",
            supports_spec_draft_n_ubatch = True,
            supports_kv_unified = True,
            supports_load_mode = True,
            supports_lazy_mode = True,
            supports_cache_ram = True,
        )
        backend.probe_server_capabilities = lambda _binary = None: caps
    return backend, path


def _launch(
    models,
    tmp_path,
    monkeypatch,
    ram_gb,
    *,
    env = None,
    model = IQ3,
    mtp = True,
    **load,
):
    backend, path = _backend(models, tmp_path, monkeypatch, ram_gb, env = env, model = model, mtp = mtp)
    load = {
        "n_ctx": 0,
        "n_parallel": 4,
        "n_parallel_from_default": True,
        "speculative_type": "auto",
        **load,
    }
    cmd = _matrix._launch(backend, path, **load)["cmd"]
    assert ("draft-mtp" in (_flag(cmd, "--spec-type") or "")) == (mtp and model in (IQ3, Q4)), cmd
    return cmd


def _flag(cmd, *names):
    return next((cmd[i + 1] for i, tok in enumerate(cmd[:-1]) if tok in names), None)


def _both(models, tmp_path, monkeypatch, ram_gb, **kw):
    return [
        _launch(models, _matrix._subdir(tmp_path, name), monkeypatch, ram_gb, env = env, **kw)
        for name, env in (("on", None), ("off", "0"))
    ]


def _without_batch(cmd):
    batch = ("--ubatch-size", "--batch-size", "--spec-draft-n-ubatch")
    kept = [t for i, t in enumerate(cmd) if t not in batch and (i == 0 or cmd[i - 1] not in batch)]
    return _platforms._stable(kept)


@pytest.mark.parametrize("mtp", [True, False])
@pytest.mark.parametrize(
    "ram_gb, model",
    [(24, IQ3), (32, IQ3), (36, IQ3), (48, IQ3), (24, Q4), (32, Q4), (36, Q4), (48, Q4)],
)
def test_a_mac_without_the_spare_memory_keeps_its_launch(
    models, tmp_path, monkeypatch, ram_gb, model, mtp
):
    now, off = _both(models, tmp_path, monkeypatch, ram_gb, model = model, mtp = mtp)
    assert _flag(now, "--ubatch-size") is None, now
    assert _platforms._stable(now) == _platforms._stable(off)


@pytest.mark.parametrize("mtp", [True, False])
@pytest.mark.parametrize(
    "ram_gb, model, n_ctx",
    [(64, IQ3, 0), (128, IQ3, 0), (128, Q4, 0), (48, IQ3, 32768), (64, Q4, 131072)],
)
def test_a_mac_with_the_memory_reads_prompts_in_steps_of_2048(
    models, tmp_path, monkeypatch, ram_gb, model, n_ctx, mtp
):
    now, off = _both(models, tmp_path, monkeypatch, ram_gb, model = model, n_ctx = n_ctx, mtp = mtp)
    assert _flag(now, "--ubatch-size") == "2048"
    assert _flag(off, "--ubatch-size") is None
    assert _flag(now, "--spec-draft-n-ubatch") == ("512" if mtp else None)
    assert _flag(now, "-c", "--ctx-size") == _flag(off, "-c", "--ctx-size")
    assert _without_batch(now) == _without_batch(off)


@pytest.mark.parametrize(
    "n_ctx, mtp, before, after",
    [
        (262144, True, 1226.83 + 291.13, 4463.23 + 1119.52),
        (131072, True, 640.83 + 155.63, 2341.23 + 600.02),
        (32768, True, 201.33 + 54.01, 749.73 + 210.40),
        (262144, False, 543.58 + 87.88, 2051.98 + 340.27),
        (32768, False, 144.46 + 28.60, 555.86 + 112.99),
    ],
)
def test_the_raise_is_priced_above_the_buffers_a_mac_allocated(
    models, tmp_path, monkeypatch, n_ctx, mtp, before, after
):
    """MTL0 + CPU target compute buffers in MiB, M5 Max, llama.cpp b13171, 4 slots (MTP) or 1."""
    lines = []
    monkeypatch.setattr(L.logger, "info", lambda msg, *a, **_k: lines.append(msg % a if a else msg))
    slots = 4 if mtp else 1
    _launch(models, tmp_path, monkeypatch, 128, model = Q4, n_ctx = n_ctx, mtp = mtp, n_parallel = slots)
    (line,) = [x for x in lines if x.startswith("Qwen4 on Metal: raising")]
    priced = float(re.search(r"\+(\d+) MiB of compute buffers", line)[1])
    assert after - before <= priced <= 2 * (after - before), line


def test_the_switch_can_force_the_larger_step(models, tmp_path, monkeypatch):
    cmd = _launch(models, tmp_path, monkeypatch, 48, env = "1")
    assert _flag(cmd, "--ubatch-size") == "2048", cmd


def test_other_models_keep_512(models, tmp_path, monkeypatch):
    cmd = _launch(models, tmp_path, monkeypatch, 128, model = "Inkling-2-Mini-UD-Q4_K_XL")
    assert _flag(cmd, "--ubatch-size") is None, cmd


@pytest.mark.parametrize(
    "extra_args", [["-ub", "256"], ["--ubatch-size", "1024"], ["-b", "512"], ["-ngl", "4"]]
)
def test_a_user_batch_or_cpu_layers_win(models, tmp_path, monkeypatch, extra_args):
    cmd = _launch(models, tmp_path, monkeypatch, 128, extra_args = extra_args)
    assert "2048" not in (_flag(cmd, "--ubatch-size"), _flag(cmd, "-ub")), cmd


def test_buffers_that_do_not_allocate_retry_at_the_default(models, tmp_path, monkeypatch):
    backend, path = _backend(models, tmp_path, monkeypatch, 128)
    crash = "graph_reserve: failed to allocate compute buffers"
    spawned = []
    real_popen = subprocess.Popen

    def fake_popen(cmd, **kwargs):
        if not cmd or str(cmd[0]) != "/fake/llama-server":
            return real_popen(cmd, **kwargs)
        spawned.append(list(cmd))
        rc = 1 if len(spawned) == 1 else None
        return type(
            "Process",
            (),
            {
                "pid": 100 + len(spawned),
                "stdout": iter([crash + "\n"] if rc else ()),
                "returncode": rc,
                "poll": lambda self: rc,
                "terminate": lambda self: None,
                "wait": lambda self, timeout = None: rc or 0,
                "kill": lambda self: None,
            },
        )()

    def health(*_a, **_kw):
        if len(spawned) == 1:
            backend._stdout_lines = [crash]
        return len(spawned) > 1

    backend._wait_for_health = health
    with patch.object(subprocess, "Popen", side_effect = fake_popen):
        try:
            backend.load_model(
                L.GgufLoadIntent(gguf_path = str(path), model_identifier = "Qwen4", n_ctx = 0)
            )
        except Exception:
            pass

    assert _flag(spawned[0], "--ubatch-size") == "2048", spawned[0]
    assert len(spawned) > 1 and _flag(spawned[1], "--ubatch-size") is None, spawned
    first = [
        t
        for i, t in enumerate(spawned[0])
        if "--lazy-mode" not in spawned[0][max(0, i - 1) : i + 1]
    ]
    assert _without_batch(first) == _without_batch(spawned[1])


@pytest.mark.parametrize("ub", [1024, 1536])
def test_a_smaller_step_set_by_hand_keeps_the_rest_of_autos_launch(
    models, tmp_path, monkeypatch, ub
):
    auto, small = (
        _launch(models, _matrix._subdir(tmp_path, name), monkeypatch, 64, **load)
        for name, load in (("auto", {}), ("small", {"n_ubatch": ub}))
    )
    assert (_flag(auto, "--ubatch-size"), _flag(small, "--ubatch-size")) == ("2048", str(ub))
    auto[auto.index("--ubatch-size") + 1] = str(ub)
    assert _platforms._stable(small) == _platforms._stable(auto)
