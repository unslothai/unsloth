# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The int8 LoRA base on AMD: RDNA4 (gfx12, which ROCm reports as capability 12.x) runs the torch._int_mm route
and has its own GPU class; every other AMD GPU keeps the refusal. ROCm is simulated, so this runs on CPU."""

import types

import pytest
import torch

from unsloth import precision as P
from unsloth.kernels import int8_lora as i8
from unsloth.models import float8_training as f8t


def _amd(monkeypatch, arch, capability):
    props = types.SimpleNamespace(gcnArchName = f"{arch}:sramecc-:xnack-", name = "AMD Radeon")
    monkeypatch.setattr(i8, "_ROCM", True)
    monkeypatch.setattr(i8, "is_rocm_torch", lambda _torch = None: True)
    monkeypatch.setattr(i8, "triton", i8.triton or object())
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device = None: props)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: capability)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(i8, "_ARCH", {})
    monkeypatch.setattr(i8.os, "name", "posix")  # the Linux ROCm route; Windows is refused


def test_rocm_gpu_classes():
    assert P.gpu_class((12, 0), hip = True) == "rocm_gfx12"
    # gfx1250 (Instinct, 12.5) is not RDNA4.
    for cc in ((12, 5), (11, 0), (11, 5), (10, 3), (9, 4)):
        assert P.gpu_class(cc, hip = True) == "rocm"
    assert P.gpu_class((12, 0)) == "sm120"


def test_gfx12_gate_falls_back_to_rocm_where_a_recipe_has_none():
    int8 = P.get_recipe("int8_lora_rotated")
    assert int8.gate("rocm_gfx12").status == "explicit" and int8.gate("rocm_gfx12").evidence
    assert int8.gate("rocm").status == "refused"
    fp8 = P.get_recipe("fp8_lora_tensorwise")
    assert fp8.gate("rocm_gfx12").status == "refused" and "slower" in fp8.gate("rocm_gfx12").reason
    # A recipe without a gfx12 gate shares the ROCm one.
    bf16 = next(r for r in P.RECIPES.values() if "rocm" in r.gates and "rocm_gfx12" not in r.gates)
    assert bf16.gate("rocm_gfx12") == bf16.gate("rocm")
    assert int8.gate("sm_unknown").status == "unprobed"


@pytest.mark.parametrize("arch, capability", [("gfx1201", (12, 0)), ("gfx1200", (12, 0))])
def test_rdna4_runs_the_int_mm_route(monkeypatch, arch, capability):
    _amd(monkeypatch, arch, capability)
    assert i8.int8_lora_supported(torch.device("cuda", 0)) is None
    arch_cfg = i8._arch(torch.device("cuda", 0))
    # Every GEMM on torch._int_mm: never the NVIDIA tile table picked by capability 12.0.
    assert arch_cfg.cublas and not arch_cfg.prefetch_off
    assert i8._device_refusal(torch.device("cuda", 0)) is None


@pytest.mark.parametrize(
    "arch, capability",
    [
        ("gfx1100", (11, 0)),
        ("gfx1151", (11, 5)),
        ("gfx1030", (10, 3)),
        ("gfx942", (9, 4)),
        ("gfx1250", (12, 5)),
    ],
)
def test_other_amd_gpus_stay_refused(monkeypatch, arch, capability):
    _amd(monkeypatch, arch, capability)
    why = i8.int8_lora_supported(torch.device("cuda", 0))
    assert why is not None and "gfx12" in why and arch in why


def test_rocm_kill_switch(monkeypatch):
    _amd(monkeypatch, "gfx1201", (12, 0))
    monkeypatch.setattr(i8, "_ROCM_INT8", False)
    assert "UNSLOTH_INT8_LORA_ROCM=0" in i8.int8_lora_supported(torch.device("cuda", 0))


def test_windows_rocm_stays_refused(monkeypatch):
    _amd(monkeypatch, "gfx1201", (12, 0))
    monkeypatch.setattr(i8.os, "name", "nt")
    assert "Windows" in i8.int8_lora_supported(torch.device("cuda", 0))


def test_rdna4_resolves_by_explicit_request(monkeypatch):
    _amd(monkeypatch, "gfx1201", (12, 0))
    monkeypatch.setattr(P, "current_gpu_class", lambda device = None: "rocm_gfx12")
    assert f8t.resolve_fp8_lora("int8_lora", dtype = torch.bfloat16) == "int8_lora_rotated"
    assert f8t.int8_lora_unavailable("rocm_gfx12", device = torch.device("cuda", 0)) is None
    # fp8 LoRA keeps the ROCm refusal on RDNA4.
    with pytest.raises(P.PrecisionRefused, match = "rocm_gfx12"):
        f8t.resolve_fp8_lora("fp8_lora", dtype = torch.bfloat16, gpu = "rocm_gfx12")


def test_automatic_int8_never_picks_an_amd_gpu():
    assert not any(c.startswith("rocm") for c in f8t.INT8_LORA_AUTO_CLASSES)


def test_availability_helpers_without_a_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for fn in (P.int8_lora_available, P.fp8_lora_available):
        ok, why = fn()
        assert ok is False and "no CUDA or ROCm GPU" in why


def test_availability_helpers_answer_from_the_loader_checks(monkeypatch):
    _amd(monkeypatch, "gfx1201", (12, 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    import unsloth.precision.availability as av

    monkeypatch.setattr(av, "_gpu_class_of", lambda device: "rocm_gfx12")
    assert P.int8_lora_available() == (True, "")
    assert P.int8_lora_available(0) == (True, "")
    ok, why = P.fp8_lora_available("cuda:0")
    assert ok is False and "rocm_gfx12" in why
    _amd(monkeypatch, "gfx1100", (11, 0))
    monkeypatch.setattr(av, "_gpu_class_of", lambda device: "rocm")
    ok, why = P.int8_lora_available()
    assert ok is False and "gfx12" in why
    ok, why = P.int8_lora_available("cuda:3")
    assert ok is False and "no GPU 3" in why


def test_rocm_min_hidden_is_measured_wider(monkeypatch):
    # Qwen3-1.7B (2048) measured slower than bf16 on RDNA4, Qwen3-4B (2560) faster: a model on an AMD GPU converts
    # from 2560; CPU and NVIDIA keep 2048.
    monkeypatch.setattr(i8, "MIN_HIDDEN", 2048)
    monkeypatch.setattr(i8, "ROCM_MIN_HIDDEN", 2560)
    monkeypatch.setattr(i8, "is_rocm_torch", lambda _torch = None: True)
    assert i8.min_hidden(torch.device("cuda", 0)) == 2560
    assert i8.min_hidden(torch.device("cpu")) == 2048 and i8.min_hidden(None) == 2048
    # UNSLOTH_INT8_LORA_ROCM_MIN_HIDDEN=0 forces it on AMD, as the loader's message says.
    monkeypatch.setattr(i8, "ROCM_MIN_HIDDEN", 0)
    assert i8.min_hidden(torch.device("cuda", 0)) == 0
    monkeypatch.setattr(i8, "is_rocm_torch", lambda _torch = None: False)
    assert i8.min_hidden(torch.device("cuda", 0)) == 2048


def test_explicit_request_reads_the_amd_gpu_class(monkeypatch):
    # UNSLOTH_LORA_BASE_INT8=1 on gfx12 (capability 12.0): the gate is read for rocm_gfx12, never as an NVIDIA sm120.
    _amd(monkeypatch, "gfx1201", (12, 0))
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8", "1")
    monkeypatch.setattr(f8t, "_is_rocm_torch", lambda _torch = None: True)
    seen = []
    real = f8t.int8_lora_unavailable
    monkeypatch.setattr(
        f8t,
        "int8_lora_unavailable",
        lambda gpu = "current", device = None: seen.append(gpu) or real(gpu, device = device),
    )
    assert f8t.int8_lora_auto_expected(device = 0) is True
    assert seen == ["rocm_gfx12"]


def test_rocm_sdk_wheel_without_version_hip_reads_as_amd(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (11, 0))
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch, "__version__", "2.9.0+rocmsdk20251116")
    assert P.current_gpu_class() == "rocm"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (12, 0))
    assert P.current_gpu_class() == "rocm_gfx12"


def test_explicit_request_checks_the_gpu_the_model_loads_to(monkeypatch):
    # cuda:0 (current) is a gfx1100, cuda:1 a gfx1201: device_map = {"": 1} resolves on cuda:1.
    archs = {0: ("gfx1100", (11, 0)), 1: ("gfx1201", (12, 0))}

    def _index(device = None):
        if device is None:
            return 0
        return (
            torch.device("cuda", device).index
            if isinstance(device, int)
            else (torch.device(device).index or 0)
        )

    _amd(monkeypatch, "gfx1100", (11, 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device = None: types.SimpleNamespace(
            gcnArchName = archs[_index(device)][0], name = "AMD Radeon"
        ),
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device = None: archs[_index(device)][1]
    )
    monkeypatch.setattr(torch.version, "hip", "7.13")
    assert f8t._target_cuda_index({"": 1}) == 1
    assert f8t.resolve_fp8_lora("int8_lora", dtype = torch.bfloat16, device = 1) == "int8_lora_rotated"
    for device in ("cuda:1", torch.device("cuda", 1)):
        assert (
            f8t.resolve_fp8_lora("int8_lora", dtype = torch.bfloat16, device = device)
            == "int8_lora_rotated"
        )
    assert f8t.int8_lora_unavailable(device = torch.device("cuda", 1)) is None
    assert f8t.int8_lora_unavailable(device = torch.device("cuda", 0)).startswith("rocm:")
    with pytest.raises(P.PrecisionRefused, match = "gfx1100"):
        f8t.resolve_fp8_lora("int8_lora", dtype = torch.bfloat16, device = 0)


def test_mixed_amd_host_defers_the_check_to_the_resolved_map(monkeypatch):
    # cuda:0 (current) is a gfx1100; max_memory puts an automatic map on cuda:1 (gfx1201).
    archs = {0: ("gfx1100", (11, 0)), 1: ("gfx1201", (12, 0))}

    def _index(device = None):
        if device is None:
            return 0
        return device if isinstance(device, int) else (torch.device(device).index or 0)

    _amd(monkeypatch, "gfx1100", (11, 0))
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device = None: types.SimpleNamespace(
            gcnArchName = archs[_index(device)][0], name = "AMD Radeon"
        ),
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device = None: archs[_index(device)][1]
    )
    monkeypatch.setattr(torch.version, "hip", "7.13")
    device = f8t._target_cuda_index("auto")
    assert device is None
    assert (
        f8t.resolve_fp8_lora("int8_lora", dtype = torch.bfloat16, device = device)
        == "int8_lora_rotated"
    )
    model = types.SimpleNamespace(hf_device_map = {"model": 1, "lm_head": "cuda:1"})
    f8t.check_int8_lora_model_gpus(model, "int8_lora_rotated")
    model.hf_device_map = {"model": 0, "lm_head": "cpu"}
    with pytest.raises(P.PrecisionRefused, match = "gfx1100"):
        f8t.check_int8_lora_model_gpus(model, "int8_lora_rotated")
    f8t.check_int8_lora_model_gpus(model, None)
    # No visible GPU can run it: still refused before the load.
    archs[1] = ("gfx1100", (11, 0))
    with pytest.raises(P.PrecisionRefused, match = "gfx1100"):
        f8t.resolve_fp8_lora("int8_lora", dtype = torch.bfloat16, device = device)


def test_nvidia_automatic_map_still_resolves_on_the_current_gpu(monkeypatch):
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(f8t, "_is_rocm_torch", lambda _torch = None: False)
    assert f8t._target_cuda_index("auto") == 0
    f8t.check_int8_lora_model_gpus(
        types.SimpleNamespace(hf_device_map = {"": 0}), "int8_lora_rotated"
    )


def test_torchrun_automatic_map_resolves_on_the_local_rank(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    from unsloth.models import loader_utils as _lu

    monkeypatch.setattr(
        _lu, "_visible_device_count", lambda: 2
    )  # a 1-GPU host would wrap rank 1 to 0
    from unsloth.models import loader_utils

    assert f8t._target_cuda_index(loader_utils.DEFAULT_DEVICE_MAP) == 1
    assert f8t._target_cuda_index("auto") == 1
    assert f8t._target_cuda_index({"": 0}) == 0


def test_rocm_keeps_int8_dgrad_with_the_sm75_switch_off(monkeypatch):
    # UNSLOTH_INT8_LORA_SM75_DGRAD=0 is the sm_75 knob: the ROCm route keeps torch._int_mm for the input gradient.
    monkeypatch.setattr(i8, "_ROCM", True)
    monkeypatch.setattr(i8, "_SM75_INT8_DGRAD", False)
    monkeypatch.setattr(i8, "_arch", lambda device: i8._ROCM_ARCH)
    monkeypatch.setattr(i8, "_dgrad_cublas", lambda *a: "int8")
    dy = torch.zeros((2, 4), dtype = torch.bfloat16)
    wq = torch.zeros((4, 4), dtype = torch.int8)
    assert i8.int8_lora_dgrad(dy, wq, torch.ones(4), None, None) == "int8"


def test_int8_lora_keyword_counts_as_an_explicit_request(monkeypatch):
    # float8_training = "int8_lora" reads like UNSLOTH_LORA_BASE_INT8=1 in the pre-load estimate (on AMD the automatic
    # pick never fires, so without this the FP8 checkpoint check would load the larger 16-bit copy).
    _amd(monkeypatch, "gfx1201", (12, 0))
    monkeypatch.delenv("UNSLOTH_LORA_BASE_INT8", raising = False)
    monkeypatch.setattr(f8t, "_is_rocm_torch", lambda _torch = None: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert f8t.int8_lora_auto_expected(device = 0) is False
    assert f8t.int8_lora_auto_expected(device = 0, explicit = True) is True


def test_explicit_keyword_is_not_cancelled_by_the_auto_opt_out(monkeypatch):
    _amd(monkeypatch, "gfx1201", (12, 0))
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8", "0")
    monkeypatch.setattr(f8t, "_is_rocm_torch", lambda _torch = None: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert f8t.int8_lora_auto_expected(device = 0) is False
    assert f8t.int8_lora_auto_expected(device = 0, explicit = True) is True


def test_fp8_availability_query_prints_nothing(monkeypatch, capsys):
    import unsloth.precision.availability as av

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(av, "_gpu_class_of", lambda device: "sm100")
    P.fp8_lora_available()
    assert capsys.readouterr().out == ""


def test_resolver_refuses_a_non_gpu_device():
    with pytest.raises(P.PrecisionRefused, match = "not a CUDA or ROCm GPU"):
        f8t.resolve_fp8_lora("int8_lora", dtype = torch.bfloat16, device = "cpu")


def test_cpu_dequantize_takes_the_torch_path_on_rocm(monkeypatch):
    # A CPU weight never reaches the Triton dequant kernel, whatever the current GPU's arch says.
    monkeypatch.setattr(i8, "_arch", lambda device: i8._ROCM_ARCH)
    w = torch.randn(256, 256)
    wq, ws = i8.quantize_weight(w) if hasattr(i8, "quantize_weight") else (None, None)
    if wq is None or wq.is_cuda:
        pytest.skip("quantize_weight runs on CUDA here")
    out = i8.dequantize_weight(wq, ws, torch.bfloat16)
    assert out.dtype == torch.bfloat16 and out.shape == w.shape


def _lora_operands(
    M = 64,
    K = 256,
    N = 128,
    R = 16,
):
    xq = torch.zeros((M, K), dtype = torch.int8)
    XA = torch.zeros((M, R), dtype = torch.bfloat16)
    Bt = torch.zeros((R, N), dtype = torch.bfloat16)
    dY = torch.zeros((M, N), dtype = torch.bfloat16)
    L = torch.zeros((M, R), dtype = torch.bfloat16)
    Rm = torch.zeros((R, K), dtype = torch.bfloat16)
    return xq, XA, Bt, dY, L, Rm


def test_rdna4_runs_the_lora_term_in_the_int8_epilogue(monkeypatch):
    # The base GEMMs stay on torch._int_mm, but the forward and input-gradient LoRA terms take the fused Triton
    # epilogue kernels instead of a separate LoRA GEMM.
    _amd(monkeypatch, "gfx1201", (12, 0))
    xq, XA, Bt, dY, L, Rm = _lora_operands()
    assert i8._arch(torch.device("cuda", 0)).cublas
    assert i8._fused_lora_ok(xq, XA, Bt)
    assert i8._fused_dgrad_lora_ok(dY, L, Rm, 1.0)


def test_rdna4_fused_lora_switch(monkeypatch):
    _amd(monkeypatch, "gfx1201", (12, 0))
    monkeypatch.setattr(i8, "_ROCM_FUSED_LORA", False)
    xq, XA, Bt, dY, L, Rm = _lora_operands()
    assert not i8._fused_lora_ok(xq, XA, Bt)
    assert not i8._fused_dgrad_lora_ok(dY, L, Rm, 1.0)


def test_sm75_keeps_the_separate_lora_term(monkeypatch):
    # NVIDIA sm_75 has no Triton int8 MMA: the ROCm switch must not reach it.
    monkeypatch.setattr(i8, "_ROCM", False)
    monkeypatch.setattr(i8, "_ARCH", {})
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (7, 5))
    xq, XA, Bt, dY, L, Rm = _lora_operands()
    assert not i8._fused_lora_ok(xq, XA, Bt)
    assert not i8._fused_dgrad_lora_ok(dY, L, Rm, 1.0)
    monkeypatch.setattr(i8, "_ARCH", {})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (8, 9))
    assert i8._fused_lora_ok(xq, XA, Bt)
    assert i8._fused_dgrad_lora_ok(dY, L, Rm, 1.0)
