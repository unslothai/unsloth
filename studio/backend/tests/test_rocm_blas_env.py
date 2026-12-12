# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows ROCm training worker: TORCH_BLAS_PREFER_HIPBLASLT=1 only for measured-faster configs."""

import ast
import sys
import types
from pathlib import Path

import pytest

from core.training import rocm_blas_env as rbe

ENV = {"TORCH_BLAS_PREFER_HIPBLASLT": "1"}
B17 = 1_720_565_760  # Qwen3-1.7B
B4 = 4_022_456_320  # Qwen3-4B
B06 = 596_041_728  # Qwen3-0.6B


def fake_torch(
    arches = ("gfx1151:xnack-",),
    hip = "7.14.60850",
    available = True,
):
    props = [types.SimpleNamespace(gcnArchName = a) for a in arches]
    cuda = types.SimpleNamespace(
        is_available = lambda: available,
        device_count = lambda: len(props),
        get_device_properties = lambda i: props[i],
    )
    return types.SimpleNamespace(version = types.SimpleNamespace(hip = hip), cuda = cuda)


def cfg(
    training_type = "LoRA/QLoRA",
    load_in_4bit = False,
    seq = 2048,
    **extra,
):
    return {
        "model_name": "unsloth/Qwen3-1.7B",
        "training_type": training_type,
        "load_in_4bit": load_in_4bit,
        "max_seq_length": seq,
        **extra,
    }


def decide(
    config,
    params = B17,
    platform = "win32",
    environ = None,
    torch_module = None,
):
    calls = []

    def params_fn(c, token):
        calls.append(c)
        if isinstance(params, Exception):
            raise params
        return params

    out = rbe.worker_blas_env(
        config,
        platform = platform,
        environ = {} if environ is None else environ,
        torch_module = fake_torch() if torch_module is None else torch_module,
        params_fn = params_fn,
    )
    return out, calls


@pytest.mark.parametrize("load_in_4bit", [False, True])
@pytest.mark.parametrize("seq", [512, 1024, 2048])
@pytest.mark.parametrize("params", [B17, B4])
def test_windows_gfx1151_lora_qlora_from_1_7b_sets_hipblaslt(load_in_4bit, seq, params):
    assert decide(cfg(load_in_4bit = load_in_4bit, seq = seq), params = params)[0] == ENV


@pytest.mark.parametrize(
    "config, params",
    [
        (cfg(), B06),  # 0.6B LoRA measured slower at seq 1024 / 2048
        (cfg(load_in_4bit = True), B06),  # 0.6B QLoRA measured slower
        (cfg("Full Finetuning"), B06),
        (cfg("Full Finetuning"), B17),
        (cfg("Full Finetuning"), B4),
        (cfg("Continued Pretraining"), B4),  # not measured
        (cfg(), None),  # size unknown (or MoE)
        (cfg(), 1_500_000_000),  # below the smallest measured-faster size
        (cfg(batch_members = [{"run_id": "a"}]), B4),
        (cfg(is_embedding = True), B4),
        (cfg(is_decision = True), B4),
        (cfg(is_dataset_image = True), B4),
        (cfg(is_dataset_audio = True), B4),
    ],
)
def test_unmeasured_or_slower_configs_keep_rocblas(config, params):
    assert decide(config, params = params)[0] == {}


@pytest.mark.parametrize("platform", ["linux", "darwin", "cygwin_not_win"])
def test_non_windows_is_untouched(platform):
    out, calls = decide(cfg(), params = B4, platform = platform)
    assert out == {} and calls == []


def test_linux_gfx1151_rocm_is_untouched_even_with_kill_switch_off():
    out, calls = decide(cfg(), B4, platform = "linux", environ = {"UNSLOTH_ROCM_PREFER_ROCBLAS": "0"})
    assert out == {} and calls == []


def test_cuda_torch_on_windows_is_untouched():
    out, calls = decide(cfg(), B4, torch_module = fake_torch(arches = (), hip = None))
    assert out == {} and calls == []
    out, _ = decide(
        cfg(), B4, environ = {"UNSLOTH_ROCM_PREFER_ROCBLAS": "0"}, torch_module = fake_torch(hip = None)
    )
    assert out == {}


def test_no_torch_or_no_gpu_is_untouched(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising = False)
    assert rbe.worker_blas_env(cfg(), platform = "win32", environ = {}, params_fn = lambda c, t: B4) == {}
    assert decide(cfg(), B4, torch_module = fake_torch(available = False))[0] == {}


@pytest.mark.parametrize(
    "arches", [("gfx1100",), ("gfx1201",), ("gfx1150",), ("gfx1151", "gfx1201"), ("gfx942",)]
)
def test_unmeasured_arches_keep_rocblas(arches):
    assert decide(cfg(), B4, torch_module = fake_torch(arches = arches))[0] == {}


@pytest.mark.parametrize("attr", ["gcn_arch_name", "arch_name", "gfx_arch_name"])
def test_arch_read_from_sdk_wheel_spellings(attr):
    # AMD SDK / Radeon wheels leave gcnArchName empty and carry the arch under another name.
    props = types.SimpleNamespace(gcnArchName = "", **{attr: "GFX1151:xnack-"})
    torch_module = fake_torch()
    torch_module.cuda.get_device_properties = lambda i: props
    assert decide(cfg(), B4, torch_module = torch_module)[0] == {rbe.ENV: "1"}


def test_old_hip_keeps_rocblas():
    assert decide(cfg(), B4, torch_module = fake_torch(hip = "7.12.1"))[0] == {}
    assert decide(cfg(), B4, torch_module = fake_torch(hip = "garbage"))[0] == {}


@pytest.mark.parametrize(
    "environ",
    [
        {"TORCH_BLAS_PREFER_HIPBLASLT": "0"},
        {"TORCH_BLAS_PREFER_HIPBLASLT": "1"},
        {"TORCH_BLAS_PREFER_HIPBLASLT": ""},
        {"TORCH_BLAS_PREFER_CUBLASLT": "0"},
    ],
)
def test_user_value_is_never_overridden(environ):
    # Nothing added: the worker inherits the user's own value unchanged.
    out, calls = decide(cfg(), B4, environ = environ)
    assert out == {} and calls == []


@pytest.mark.parametrize("value", ["1", "true", "ON", "yes"])
def test_kill_switch_keeps_rocblas(value):
    assert decide(cfg(), B4, environ = {"UNSLOTH_ROCM_PREFER_ROCBLAS": value})[0] == {}


@pytest.mark.parametrize("value", ["0", "false", "off"])
def test_explicit_hipblaslt_request_applies_to_every_config_on_windows_rocm(value):
    environ = {"UNSLOTH_ROCM_PREFER_ROCBLAS": value}
    assert decide(cfg("Full Finetuning"), B06, environ = environ)[0] == ENV
    assert (
        decide(cfg(), B4, environ = environ, torch_module = fake_torch(arches = ("gfx1100",)))[0] == ENV
    )


def test_unrecognised_kill_switch_value_uses_the_rule():
    environ = {"UNSLOTH_ROCM_PREFER_ROCBLAS": "maybe"}
    assert decide(cfg(), B4, environ = environ)[0] == ENV
    assert decide(cfg(), B06, environ = environ)[0] == {}


def test_failures_never_raise_and_keep_rocblas():
    assert decide(cfg(), RuntimeError("hub down"))[0] == {}
    broken = types.SimpleNamespace(version = types.SimpleNamespace(hip = "7.14"), cuda = None)
    assert decide(cfg(), B4, torch_module = broken)[0] == {}


def test_model_params_reads_dense_config_and_skips_moe(monkeypatch):
    import utils.hardware.hardware as hw
    import utils.hardware.vram_estimation as ve

    seen = {}
    monkeypatch.setattr(
        hw, "_resolve_model_identifier_for_gpu_estimate", lambda n, hf_token = None: n
    )

    def load(name, hf_token = None):
        seen["name"] = name
        return object()

    monkeypatch.setattr(hw, "_load_config_for_gpu_estimate", load)
    monkeypatch.setattr(ve, "compute_total_params", lambda arch: B4)
    monkeypatch.setattr(
        ve, "extract_arch_config", lambda c: types.SimpleNamespace(num_experts = None)
    )
    assert rbe._model_params(cfg(model_snapshot_path = "/snap/q4"), None) == B4
    assert seen["name"] == "/snap/q4"
    monkeypatch.setattr(ve, "extract_arch_config", lambda c: types.SimpleNamespace(num_experts = 128))
    assert rbe._model_params(cfg(), None) is None
    monkeypatch.setattr(ve, "extract_arch_config", lambda c: None)
    assert rbe._model_params(cfg(), None) is None


def _calls_in_order(func_node):
    names = []
    for node in ast.walk(func_node):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            names.append((node.lineno, name))
    return [n for _, n in sorted(names)]


def test_both_worker_spawn_sites_add_the_env_before_spawning():
    src = Path(__file__).resolve().parents[1] / "core" / "training" / "training.py"
    tree = ast.parse(src.read_text(encoding = "utf-8"))
    sites = 0
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        calls = _calls_in_order(fn)
        if "Process" not in calls or "child_environment_for_spawn" not in calls:
            continue
        assert "worker_blas_env" in calls, fn.name
        assert calls.index("worker_blas_env") < calls.index("child_environment_for_spawn"), fn.name
        sites += 1
    assert sites == 2
