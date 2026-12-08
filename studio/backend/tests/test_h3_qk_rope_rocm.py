# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The MiniMax-H3 fused q/k RMSNorm + RoPE kernel on ROCm: the HIP build (cross-compiled for gfx1151, no FMA
contraction), the ROCm gate and its kill switch, the device check's float64-oracle bound (ROCm only; NVIDIA stays
bit-exact), and the H3-Image install route on a ROCm card. CPU only."""

from __future__ import annotations

import re
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from core.inference import video_minimax_h3_qknorm as Q  # noqa: E402


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    monkeypatch.setattr(Q, "_VERDICTS", {})
    monkeypatch.setattr(Q, "_BATCH_VERDICTS", {})
    monkeypatch.setattr(Q, "STATS", dict.fromkeys(Q.STATS, 0))
    for env in (Q.QK_ROPE_MODE_ENV, "UNSLOTH_H3_QK_ROPE_ROCM", Q.QK_ROPE_ENV):
        monkeypatch.delenv(env, raising = False)


def _rocm(monkeypatch, on: bool):
    monkeypatch.setattr(Q, "is_rocm_torch", lambda t = None: on)


def _fake_x(shape = (1, 64, 8, 128)):
    return types.SimpleNamespace(
        is_cuda = True,
        dtype = torch.bfloat16,
        shape = shape,
        dim = lambda: 4,
        stride = lambda i: 1,
    )


def _build(monkeypatch, ptx: bool):
    """The kernel factory's fresh build with ``exact_rounding_ptx`` forced; the module globals it publishes are
    restored so the cached build is unaffected."""
    monkeypatch.setattr(Q, "exact_rounding_ptx", lambda: ptx)
    before = dict(vars(Q))
    try:
        return Q._kernels.__wrapped__()
    finally:
        for name in set(vars(Q)) - set(before):
            delattr(Q, name)
        for name, value in before.items():
            setattr(Q, name, value)


# ---------------------------------------------------------------------------------------------------------------
# the HIP build


@pytest.mark.parametrize("ptx", [True, False])
def test_div_and_eps_add_come_from_the_backend(monkeypatch, ptx):
    pytest.importorskip("triton")
    from triton.language.extra import libdevice

    single, _batched = _build(monkeypatch, ptx)
    names = dict(
        zip(single.fn.__code__.co_freevars, (c.cell_contents for c in single.fn.__closure__))
    )
    if ptx:
        assert names["_add"] is libdevice.add_rn and names["_div"] is libdevice.div_rn
    else:
        # HIP's libdevice has neither: the stub fails only when the HIP JIT resolves it
        assert (
            names["_add"] is not libdevice.add_rn and getattr(names["_add"], "fn", None) is not None
        )
        assert names["_div"] is not libdevice.div_rn


@pytest.mark.parametrize("ptx", [True, False])
def test_build_args_keep_the_nvidia_launch_and_turn_off_fusion_elsewhere(monkeypatch, ptx):
    monkeypatch.setattr(Q, "exact_rounding_ptx", lambda: ptx)
    if ptx:
        # NVIDIA: the inline PTX rounding and tl.sum, and no new compile option (the same PTX as before)
        assert Q._build_args() == {"TREE": False, "RN": True}
    else:
        assert Q._build_args() == {"TREE": True, "RN": False, "enable_fp_fusion": False}


def _hip_compile(
    monkeypatch,
    batched: bool,
    once: bool,
    norm: bool = True,
):
    triton = pytest.importorskip("triton")
    try:
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
    except Exception:  # noqa: BLE001
        pytest.skip("this Triton has no cross-compile API")
    if "amd" not in getattr(triton.backends, "backends", {}):
        pytest.skip("this Triton ships no AMD backend")
    single, batch_kernel = _build(monkeypatch, False)
    sig = {
        "x_ptr": "*bf16",
        "w_ptr": "*bf16",
        "cos_ptr": "*fp32",
        "sin_ptr": "*fp32",
        "out_ptr": "*bf16",
        "n_rows": "i32",
        "n_heads": "i32",
        "stride_s": "i32",
        "stride_h": "i32",
        "cos_stride": "i32",
        "eps": "fp32",
    }
    if batched:
        sig["stride_b"] = "i32"
    args = dict(Q._build_args())
    options = {"num_warps": 4, "enable_fp_fusion": args.pop("enable_fp_fusion")}
    const = {"D": 128, "HALF": 48, "ROWS": 16, "NORM": norm, "G": 1, "ONCE": once, **args}
    sig.update(dict.fromkeys(const, "constexpr"))
    try:
        return triton.compile(
            ASTSource(batch_kernel if batched else single, sig, const),
            target = GPUTarget("hip", "gfx1151", 32),
            options = options,
        )
    except Exception as exc:  # noqa: BLE001
        if "AttributeError" in type(exc).__name__ or "has no attribute" in str(exc):
            raise
        pytest.skip(f"no HIP toolchain here: {type(exc).__name__}")


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("norm", [True, False])
def test_eager_rounding_compiles_for_rdna_without_fma(monkeypatch, batched, norm):
    monkeypatch.setattr(Q, "exact_rounding_ptx", lambda: False)
    compiled = _hip_compile(monkeypatch, batched, once = False, norm = norm)
    llir = compiled.asm.get("llir", "")
    amdgcn = compiled.asm.get("amdgcn", "")
    assert "fadd" in llir and "fmul" in llir
    assert "llvm.fma" not in llir and "fmuladd" not in llir and not re.search(r"\bcontract\b", llir)
    assert not re.search(r"\bv_(?:dual_)?(?:fma|fmac|mad|mac|pk_fma)_f32", amdgcn)
    # a v_fma_mix* with a zero addend is a product converted to fp16 (fmul + fptrunc), not a contraction
    assert not re.search(r"\bv_fma_mix\w*\s+\w+,\s*\S+,\s*\S+,\s*(?!(?:neg\()?0\b)\S+", amdgcn)


@pytest.mark.parametrize("batched", [False, True])
def test_once_rounding_keeps_only_its_own_fma_on_rdna(monkeypatch, batched):
    """The reference rotation is one explicit fma per element; nothing else is contracted into another."""
    monkeypatch.setattr(Q, "exact_rounding_ptx", lambda: False)
    compiled = _hip_compile(monkeypatch, batched, once = True)
    llir = compiled.asm.get("llir", "")
    amdgcn = compiled.asm.get("amdgcn", "")
    calls = len(re.findall(r"call [^\n]*@llvm\.fma\.f32", llir))
    assert calls > 0 and "fmuladd" not in llir and not re.search(r"\bcontract\b", llir)
    # gfx11 issues some of them as dual-issue v_dual_fmac_f32
    assert len(re.findall(r"\bv_(?:dual_)?(?:fma|fmac)_f32", amdgcn)) == calls


# ---------------------------------------------------------------------------------------------------------------
# the gate and the kill switch


def test_rocm_runs_the_kernel_by_default(monkeypatch):
    pytest.importorskip("triton")
    _rocm(monkeypatch, True)
    assert Q._triton_ok(_fake_x()) is True
    assert Q.rocm_qk_rope_enabled() is True


def test_rocm_admits_bf16_only(monkeypatch):
    """gfx1151 fp16 misses the stock chain's double rounding: fp16 keeps the stock math on ROCm, not on NVIDIA."""
    pytest.importorskip("triton")
    fp16 = _fake_x()
    fp16.dtype = torch.float16
    _rocm(monkeypatch, True)
    assert Q._triton_ok(fp16) is False and Q._triton_ok(_fake_x()) is True
    _rocm(monkeypatch, False)
    assert Q._triton_ok(fp16) is True


@pytest.mark.parametrize("value", ["0", "off", "False", "no"])
def test_rocm_kill_switch_keeps_the_stock_math(monkeypatch, value):
    pytest.importorskip("triton")
    _rocm(monkeypatch, True)
    monkeypatch.setenv(Q.QK_ROPE_ROCM_ENV, value)
    assert Q._triton_ok(_fake_x()) is False
    assert Q.rocm_qk_rope_enabled() is False
    x = torch.randn(1, 9, 2, 64).to(torch.bfloat16)
    monkeypatch.setattr(Q, "_launch", lambda *a, **k: pytest.fail("launched under the kill switch"))
    w = torch.ones(64, dtype = torch.bfloat16)
    ang = torch.rand(9, 16)
    ang = torch.cat((ang, ang), -1)
    out = Q.qk_norm_rope_impl(x, w, ang.cos(), ang.sin(), 1e-6)
    assert torch.equal(out, Q.reference_qk_norm_rope(x, w, ang.cos(), ang.sin(), 1e-6))


def test_the_rocm_kill_switch_is_rocm_only(monkeypatch):
    pytest.importorskip("triton")
    _rocm(monkeypatch, False)
    monkeypatch.setenv(Q.QK_ROPE_ROCM_ENV, "0")
    assert Q._triton_ok(_fake_x()) is True
    assert Q.rocm_qk_rope_enabled() is False  # not a ROCm build


def test_the_global_switch_also_turns_rocm_off(monkeypatch):
    pytest.importorskip("triton")
    _rocm(monkeypatch, True)
    monkeypatch.setenv(Q.QK_ROPE_ENV, "0")
    assert Q.rocm_qk_rope_enabled() is False


def test_a_triton_stub_is_no_triton(monkeypatch):
    _rocm(monkeypatch, True)
    monkeypatch.setitem(sys.modules, "triton", types.ModuleType("triton"))
    assert Q._triton_ok(_fake_x()) is False
    assert Q.rocm_qk_rope_enabled() is False


# ---------------------------------------------------------------------------------------------------------------
# the device check: strict on NVIDIA, float64-oracle bound on ROCm


def _one_ulp_off(
    form,
    x,
    w,
    cos,
    sin,
    eps,
    rounding = Q.ROUNDING_EAGER,
):
    """The reference with one small element moved one bf16 step: an alternate rounding of the same math."""
    out = Q.reference_qk_norm_rope(x, w, cos, sin, eps, rounding, exact = True).clone()
    flat = out.view(-1)
    mag = flat.float().abs()
    i = int(torch.where(mag > 1e-3, mag, torch.full_like(mag, float("inf"))).argmin())
    flat.view(torch.int16)[i] += 1
    return out


def _wrong_sign(
    form,
    x,
    w,
    cos,
    sin,
    eps,
    rounding = Q.ROUNDING_EAGER,
):
    out = Q.reference_qk_norm_rope(x, w, cos, sin, eps, rounding, exact = True).clone()
    out[..., 0] = -out[..., 0]
    return out


def _check(
    monkeypatch,
    run_form,
    rocm: bool,
    rounding = Q.ROUNDING_EAGER,
):
    """``_check`` with each kernel form standing in as ``run_form`` (the stock chain stays the real one)."""
    _rocm(monkeypatch, rocm)
    monkeypatch.setattr(Q, "_run_form", run_form)
    monkeypatch.setattr(Q, "torch_fused_rms_norm_on_cuda", lambda: True)
    monkeypatch.setattr(
        Q, "_race_ms", lambda form, *a, **k: {"stock": 1.0, "fused": 0.3, "rope": 0.5}[form]
    )
    return Q._check("cpu", torch.bfloat16, 128, 96, rounding)


@pytest.mark.parametrize("rounding", Q.ROUNDINGS)
def test_rocm_accepts_a_rounding_step_within_the_oracle_bound(monkeypatch, rounding):
    got = _check(monkeypatch, _one_ulp_off, rocm = True, rounding = rounding)
    assert got["fused"] and got["rope"] and got["order"] == ["fused", "rope"]
    assert got["exact"] == {"fused": False, "rope": False}
    for err_kernel, err_stock in got["oracle"].values():
        assert 0 < err_kernel <= err_stock * 1.5 + 1e-3


@pytest.mark.parametrize("rounding", Q.ROUNDINGS)
def test_nvidia_stays_bit_exact(monkeypatch, rounding):
    got = _check(monkeypatch, _one_ulp_off, rocm = False, rounding = rounding)
    assert got == {"fused": False, "rope": False, "order": [], "ms": {}}


def test_rocm_rejects_a_wrong_kernel(monkeypatch):
    got = _check(monkeypatch, _wrong_sign, rocm = True)
    assert not got["fused"] and not got["rope"] and got["order"] == []


def test_rocm_records_an_exact_kernel_as_exact(monkeypatch):
    def exact(
        form,
        x,
        w,
        cos,
        sin,
        eps,
        rounding = Q.ROUNDING_EAGER,
    ):
        return Q.reference_qk_norm_rope(x, w, cos, sin, eps, rounding, exact = True)

    got = _check(monkeypatch, exact, rocm = True)
    assert got["fused"] and got["rope"] and got["exact"] == {"fused": True, "rope": True}
    assert got["oracle"] == {"fused": [0.0, 0.0], "rope": [0.0, 0.0]}


def test_rocm_rejects_a_non_finite_kernel(monkeypatch):
    def nan(
        form,
        x,
        w,
        cos,
        sin,
        eps,
        rounding = Q.ROUNDING_EAGER,
    ):
        out = _one_ulp_off(form, x, w, cos, sin, eps, rounding)
        out.view(-1)[3] = float("nan")
        return out

    got = _check(monkeypatch, nan, rocm = True)
    assert not got["fused"] and not got["rope"]


@pytest.mark.parametrize("err, stock, want", [(0.0, 0.0, True), (0.0015, 0.0, False), (0.03, 0.02, True),
                                              (0.0315, 0.02, False), (float("inf"), 0.01, False)])  # fmt: skip
def test_oracle_bound(err, stock, want):
    assert Q.within_oracle(err, stock) is want


@pytest.mark.parametrize("rounding", Q.ROUNDINGS)
def test_the_stock_chain_is_within_a_rounding_step_of_the_oracle(rounding):
    for x, w, cos, sin, eps in Q._probe_inputs("cpu", torch.bfloat16, 128, 96, 11):
        ref = Q.reference_qk_norm_rope(x, w, cos, sin, eps, rounding, exact = True).double()
        oracle = Q.oracle_qk_norm_rope(x, w, cos, sin, eps)
        # the same math: the chain's bf16 roundings stay within a few steps of the largest value
        assert (ref - oracle).abs().max() <= oracle.abs().max() * 2.0**-5


# ---------------------------------------------------------------------------------------------------------------
# the H3-Image install route on a ROCm card


def test_h3_image_rocm_route_installs_the_fused_op_over_the_stock_dispatch(monkeypatch):
    pytest.importorskip("diffusers")
    pytest.importorskip("accelerate")
    import test_h3_image_blackwell_strided as base
    import test_h3_image_rocm_rdna_strided as rdna_tests
    from core.inference import diffusion_minimax_h3_image_speed as S
    from core.inference import video_minimax_h3_attn as A

    monkeypatch.setenv("UNSLOTH_H3_IMAGE_SOURCE_RESIZE", "0")
    base._fake_card(monkeypatch, rdna_tests.T4)
    rdna_tests._fake_rocm_kernels(monkeypatch)
    monkeypatch.setattr(Q, "rocm_qk_rope_enabled", lambda: True)
    model = base._model()
    stock = base._model()
    levers = rdna_tests._install(model)
    assert "h3_strided_attn" in levers and "h3_qk_rope" in levers
    assert (
        "h3_qk_rope_once" not in levers
    )  # diffusers' rounding: an exact kernel keeps the stock bytes
    procs = rdna_tests._block_procs(model)
    assert procs and all(
        p._unsloth_stock_dispatch
        and p._unsloth_qk_rope
        and not p._unsloth_qk_rope_once
        and not p._unsloth_shared_qkv
        for p in procs
    )
    inputs = base._inputs(model)
    out, census = base._census(monkeypatch, model, inputs)
    # CPU: the op takes its stock math (eager rounding), the same bytes as the stock processors
    # every q / k norm that has a rotation goes through the op (the rest keep the stock norm, as on NVIDIA)
    assert census["strided_sdpa"] == 0 and census["qk_rope_op"] > 0
    assert census["qk_rope_op"] + census["stock_norm"] == 2 * len(A._h3_attention_modules(model))
    with torch.no_grad():
        assert torch.equal(out, stock(**inputs)[0])
    assert S._on_rocm("cuda")


@pytest.mark.parametrize("native_qkv", [False, True])
def test_h3_image_rocm_kill_switch_restores_the_main_route(monkeypatch, native_qkv):
    pytest.importorskip("diffusers")
    pytest.importorskip("accelerate")
    import test_h3_image_blackwell_strided as base
    import test_h3_image_rocm_rdna_strided as rdna_tests

    monkeypatch.setenv("UNSLOTH_H3_IMAGE_SOURCE_RESIZE", "0")
    real = Q.rocm_qk_rope_enabled
    base._fake_card(monkeypatch, rdna_tests.T4)
    rdna_tests._fake_rocm_kernels(monkeypatch)
    monkeypatch.setattr(Q, "rocm_qk_rope_enabled", real)  # the real gate, under the kill switch
    _rocm(monkeypatch, True)
    monkeypatch.setenv(Q.QK_ROPE_ROCM_ENV, "0")
    model = rdna_tests._native_model(native = native_qkv)
    levers = rdna_tests._install(model)
    assert "h3_qk_rope" not in levers
    if native_qkv:
        procs = rdna_tests._block_procs(model)
        assert all(p._unsloth_stock_dispatch and not p._unsloth_qk_rope for p in procs)
    else:
        assert "h3_strided_attn" not in levers


def test_h3_image_rdna_qkv_route_takes_the_fused_op_on_rocm(monkeypatch):
    pytest.importorskip("diffusers")
    pytest.importorskip("accelerate")
    import test_h3_image_blackwell_strided as base
    import test_h3_image_rocm_rdna_strided as rdna_tests

    monkeypatch.setenv("UNSLOTH_H3_IMAGE_SOURCE_RESIZE", "0")
    base._fake_card(monkeypatch, rdna_tests.T4)
    rdna_tests._fake_rocm_kernels(monkeypatch)
    monkeypatch.setattr(Q, "rocm_qk_rope_enabled", lambda: True)
    model = rdna_tests._native_model()
    levers = rdna_tests._install(model)
    assert "h3_qk_rope" in levers and "h3_shared_qkv_quant" in levers
    procs = rdna_tests._block_procs(model)
    assert all(
        p._unsloth_stock_dispatch and p._unsloth_shared_qkv and p._unsloth_qk_rope for p in procs
    )
