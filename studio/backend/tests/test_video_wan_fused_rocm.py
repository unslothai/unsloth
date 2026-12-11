# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""video_wan_fused on ROCm: the gate (measured arch, Triton 3.6 / 3.8+, kill switch, NVIDIA unchanged), the per-call
card / kill-switch guard, the ROCm kernel build (no PTX; multiply and add separately rounded on gfx1151 and RDNA4,
compiled offline with Triton's AMD backend) and the fused block against the stock block through the Triton
interpreter."""

import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformer_wan = pytest.importorskip("diffusers.models.transformers.transformer_wan")

from core.inference import video_wan_fused as wf  # noqa: E402

WanTransformerBlock = transformer_wan.WanTransformerBlock
BACKEND = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for env in (wf.WAN_FUSED_ENV, wf.WAN_FUSED_BF16_ENV, wf.WAN_FUSED_ROCM_ENV):
        monkeypatch.delenv(env, raising = False)
    wf.uninstall()
    stock = WanTransformerBlock.forward
    yield
    wf.uninstall()
    wf._rocm_card_ok.cache_clear()
    assert WanTransformerBlock.forward is stock


@pytest.fixture
def rocm(monkeypatch):
    """A Linux ROCm build on gfx1151 with Triton 3.6, faked on any host (Windows needs 3.8+)."""
    state = {"arch": "gfx1151", "triton": (3, 6)}
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(wf, "is_rocm_torch", lambda *_a, **_k: True)
    monkeypatch.setattr(wf, "_gfx_arch", lambda *_a: state["arch"])
    monkeypatch.setattr(wf, "_triton_version", lambda: state["triton"])
    monkeypatch.setattr(wf, "_rocm_toolchain_ok", lambda: True)
    monkeypatch.setattr(wf, "_kernels", lambda: {"modnorm": None})
    wf._rocm_card_ok.cache_clear()
    return state


def _cached(state, **kw):
    state.update(kw)
    wf._rocm_card_ok.cache_clear()


def test_rocm_gfx1151_installs(rocm):
    assert wf.install(torch.bfloat16, "cuda") is True
    assert wf.is_installed()
    wf.uninstall()
    assert wf.install(torch.float16, "cuda:0") is True


# R9700, measured: self-check and per-block fused == stock bit for bit, Studio render faster
MEASURED_RDNA = ["gfx1201"]


@pytest.mark.parametrize("arch", MEASURED_RDNA)
def test_rocm_measured_rdna_archs_install(rocm, arch):
    _cached(rocm, arch = arch)
    assert wf.install(torch.bfloat16, "cuda") is True
    wf.uninstall()
    assert wf.install(torch.float16, "cuda:0") is True


@pytest.mark.parametrize(
    "arch",
    [
        "gfx1200",
        "gfx1100",
        "gfx1101",
        "gfx1102",
        "gfx1030",
        "gfx1031",
        "gfx1032",
        "gfx1150",
        "gfx1152",
        "gfx942",
        "gfx90a",
        "",
    ],
)
def test_rocm_other_archs_keep_stock(rocm, arch):
    _cached(rocm, arch = arch)
    stock = WanTransformerBlock.forward
    assert wf.install(torch.bfloat16, "cuda") is False
    assert WanTransformerBlock.forward is stock and not wf.is_installed()


@pytest.mark.parametrize(
    "version, ok",
    [
        ((3, 5), False),
        ((3, 6), True),
        ((3, 7), False),
        ((3, 8), True),
        ((3, 9), True),
        ((4, 0), True),
        ((0, 0), False),
    ],
)
def test_rocm_triton_versions(rocm, version, ok):
    rocm["triton"] = version
    assert wf.install(torch.bfloat16, "cuda") is ok


@pytest.mark.parametrize("version, ok", [((3, 6), False), ((3, 8), True)])
def test_rocm_windows_needs_triton_3_8(rocm, monkeypatch, version, ok):
    # Windows triton 3.6 ships no HIP headers: every JIT would fail, so only 3.8+ fuses there
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(wf, "_rocm_toolchain_ok", lambda: True)
    rocm["triton"] = version
    assert wf.install(torch.bfloat16, "cuda") is ok


def test_triton_version_parse(monkeypatch):
    for text, want in (
        ("3.6.0", (3, 6)),
        ("3.7.1+rocm", (3, 7)),
        ("3.8.0.post1", (3, 8)),
        ("junk", (0, 0)),
    ):
        monkeypatch.setitem(sys.modules, "triton", types.SimpleNamespace(__version__ = text))
        assert wf._triton_version() == want


@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
def test_rocm_kill_switch(rocm, monkeypatch, value):
    monkeypatch.setenv(wf.WAN_FUSED_ROCM_ENV, value)
    assert wf.install(torch.bfloat16, "cuda") is False


def test_rocm_fp32_and_cpu_keep_stock(rocm):
    assert wf.install(torch.float32, "cuda") is False
    assert wf.install(torch.bfloat16, "cpu") is False


def test_rocm_switch_and_arch_do_not_touch_nvidia(monkeypatch):
    # NVIDIA build: neither the ROCm kill switch nor the arch / Triton gates are consulted
    monkeypatch.setattr(wf, "is_rocm_torch", lambda *_a, **_k: False)
    monkeypatch.setattr(wf, "_kernels", lambda: {"modnorm": None})
    monkeypatch.setattr(wf, "_gfx_arch", lambda *_a: pytest.fail("arch read on NVIDIA"))
    monkeypatch.setattr(wf, "_triton_version", lambda: (3, 7))
    monkeypatch.setenv(wf.WAN_FUSED_ROCM_ENV, "0")
    assert wf.install(torch.bfloat16, "cuda") is True


def test_install_reads_the_target_card(rocm, monkeypatch):
    seen = []
    monkeypatch.setattr(
        wf,
        "_gfx_arch",
        lambda index = None: seen.append(index) or ("gfx1151" if index == 1 else "gfx1100"),
    )
    assert wf.install(torch.bfloat16, "cuda:0") is False
    assert wf.install(torch.bfloat16, "cuda:1") is True
    assert seen == [0, 1]


def _x(index):
    return types.SimpleNamespace(device = types.SimpleNamespace(index = index))


def test_per_call_guard_card_and_kill_switch(rocm, monkeypatch):
    monkeypatch.setattr(wf, "_gfx_arch", lambda index = None: "gfx1151" if index == 0 else "gfx1100")
    assert wf._rocm_call_ok(_x(0))
    assert not wf._rocm_call_ok(_x(1))  # a second, unmeasured card of a mixed host
    monkeypatch.setenv(wf.WAN_FUSED_ROCM_ENV, "0")  # set after load
    assert not wf._rocm_call_ok(_x(0))


def test_eligible_consults_the_rocm_guard(rocm, monkeypatch):
    calls = []
    monkeypatch.setattr(wf, "_rocm_call_ok", lambda x: calls.append(x) or False)
    fake = types.SimpleNamespace(dtype = torch.bfloat16, is_cuda = True, dim = lambda: 3)
    monkeypatch.setattr(torch, "is_tensor", lambda t: True)
    assert wf._eligible(object(), fake, None, None) is False
    assert calls == [fake]


class _FakeX:
    dtype = torch.bfloat16
    is_cuda = True
    requires_grad = False
    shape = (1, 8, 64)
    device = types.SimpleNamespace(index = 0)

    def __init__(self, ptr = 4096):
        self.ptr = ptr

    def dim(self):
        return 3

    def data_ptr(self):
        return self.ptr


def _reaches_later_checks(monkeypatch, x):
    reached = []
    monkeypatch.setattr(torch, "is_tensor", lambda t: True)
    # _traced reads the same per-thread probe first; a plain eager call is not traced, so only the later check counts.
    monkeypatch.setattr(wf, "_traced", lambda x: False)
    monkeypatch.setattr(wf, "_thread_compiling", lambda: reached.append(True) or True)
    assert wf._eligible(torch.nn.Module(), x, None, None) is False
    return bool(reached)


def test_rocm_grad_mode_keeps_stock(rocm, monkeypatch):
    # the kernels' outputs carry no autograd graph: a trainable attn / ffn child would silently lose its gradient
    with torch.no_grad():
        assert _reaches_later_checks(monkeypatch, _FakeX())
    with torch.inference_mode():
        assert _reaches_later_checks(monkeypatch, _FakeX())
    with torch.enable_grad():
        assert not _reaches_later_checks(monkeypatch, _FakeX())


def test_rocm_misaligned_rows_keep_stock(rocm, monkeypatch):
    with torch.no_grad():
        assert not _reaches_later_checks(monkeypatch, _FakeX(ptr = 4096 + 2))
        assert _reaches_later_checks(monkeypatch, _FakeX(ptr = 4096 + 16))


def test_nvidia_eligibility_is_unchanged(monkeypatch):
    # NVIDIA: grad mode with frozen params and an offset view still reach the later checks, exactly as before
    monkeypatch.setattr(wf, "is_rocm_torch", lambda *_a, **_k: False)
    monkeypatch.setattr(wf, "_rocm_call_ok", lambda x: pytest.fail("ROCm guard read on NVIDIA"))
    with torch.enable_grad():
        assert _reaches_later_checks(monkeypatch, _FakeX(ptr = 4096 + 2))


def _amd_compile(
    rocm_variant: bool,
    cache_dir,
    monkeypatch,
    arch = "gfx1151",
):
    """amdgcn assembly of each fused kernel for ``arch``, built offline by Triton's AMD backend (own cache dir: the
    two _mul_rn variants are closures, which Triton's on-disk cache key does not tell apart)."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_dir))
    triton = pytest.importorskip("triton")
    try:
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        import triton.backends.amd  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no Triton AMD backend: {exc}")  # CPU-only Triton builds lack the hip target
    sigs = {
        "modnorm": (
            {
                "X": "*bf16",
                "MEAN": "*fp32",
                "RSTD": "*fp32",
                "T": "*bf16",
                "TBL": "*fp32",
                "OUT": "*bf16",
                "D": "i32",
                "L": "i32",
                "stb": "i32",
                "stl": "i32",
                "stk": "i32",
                "sbk": "i32",
                "K_SHIFT": "constexpr",
                "K_SCALE": "constexpr",
                "BLOCK": "constexpr",
            },
            {"K_SHIFT": 0, "K_SCALE": 1, "BLOCK": 1024},
        ),
        "gate_residual": (
            {
                "X": "*bf16",
                "A": "*bf16",
                "T": "*bf16",
                "TBL": "*fp32",
                "OUT": "*bf16",
                "D": "i32",
                "L": "i32",
                "stb": "i32",
                "stl": "i32",
                "stk": "i32",
                "sbk": "i32",
                "K_GATE": "constexpr",
                "BLOCK": "constexpr",
            },
            {"K_GATE": 2, "BLOCK": 1024},
        ),
        "affine_norm": (
            {
                "X": "*bf16",
                "MEAN": "*fp32",
                "RSTD": "*fp32",
                "W": "*fp32",
                "BIAS": "*fp32",
                "OUT": "*bf16",
                "D": "i32",
                "BLOCK": "constexpr",
            },
            {"BLOCK": 1024},
        ),
        "rope": (
            {
                "X": "*bf16",
                "COS": "*fp32",
                "SIN": "*fp32",
                "OUT": "*bf16",
                "L": "i32",
                "scl": "i32",
                "ssl": "i32",
                "PAIRS": "constexpr",
                "HALF": "constexpr",
                "BLOCK": "constexpr",
            },
            {"PAIRS": 1536, "HALF": 64, "BLOCK": 2048},
        ),
    }
    real_is_rocm = wf.is_rocm_torch
    wf._kernels.cache_clear()
    # the closure publisher leaves the first build's _mul_rn as a module global; drop it so each build hashes its own
    wf.__dict__.pop("_mul_rn", None)
    wf.is_rocm_torch = lambda *_a, **_k: rocm_variant
    try:
        k = wf._kernels()
    finally:
        wf.is_rocm_torch = real_is_rocm
        wf._kernels.cache_clear()
        wf.__dict__.pop(
            "_mul_rn", None
        )  # the cache is cleared too: the next build republishes its own
    out = {}
    for name, (sig, cx) in sigs.items():
        jit = next(
            c.cell_contents
            for c in k[name].__closure__
            if isinstance(c.cell_contents, triton.runtime.jit.JITFunction)
        )
        compiled = triton.compile(
            ASTSource(jit, sig, cx),
            target = GPUTarget("hip", arch, 32),
            options = {"enable_fp_fusion": False, "num_warps": 4},
        )
        out[name] = compiled.asm["amdgcn"]
    return out


# GFX11 / GFX12 VOPD also dual-issues fma as v_dual_fmac / fmaak / fmamk_f32
_F32_FMA = re.compile(r"\bv_(?:pk_|dual_)?fma(?:c|mk|ak)?_f32|\bv_(?:mac|mad)_f32")


@pytest.mark.parametrize(
    "line, fma",
    [
        ("v_fma_f32 v1, v2, v3, v4", True),
        ("v_fmac_f32_e32 v1, v2, v3", True),
        ("v_pk_fma_f32 v[0:1], v[2:3], v[4:5], v[6:7]", True),
        ("v_dual_mul_f32 v1, v2, v3 :: v_dual_fmac_f32 v4, v5, v6", True),
        ("v_dual_fmaak_f32 v1, v2, v3, 0x3f800000 :: v_dual_mov_b32 v4, v5", True),
        ("v_dual_fmamk_f32 v1, v2, 0x3f800000, v3 :: v_dual_add_f32 v4, v5, v6", True),
        ("v_dual_mul_f32 v1, v2, v3 :: v_dual_add_f32 v4, v5, v6", False),
        ("v_mul_f32_e32 v1, v2, v3", False),
        ("v_fma_mix_f32 v1, v2, v3, v4", False),
    ],
)
def test_fma_pattern_covers_gfx12_dual_issue(line, fma):
    assert bool(_F32_FMA.search(line)) is fma


def _skip_without_amd_linker(exc):
    # Triton wheels without a bundled ld.lld (e.g. 3.2 on Linux) name TRITON_HIP_LLD_PATH when the lookup fails
    if "TRITON_HIP_LLD_PATH" in str(exc):
        pytest.skip(f"no AMD linker for the offline build: {exc}")


@pytest.mark.parametrize("arch", ["gfx1151", "gfx1200", *MEASURED_RDNA])
def test_rocm_kernels_build_without_fused_multiply_add(tmp_path, monkeypatch, arch):
    try:
        asm = _amd_compile(True, tmp_path, monkeypatch, arch)
    except Exception as exc:  # noqa: BLE001
        _skip_without_amd_linker(exc)
        raise
    # stock rounds every multiply and add separately (separate PyTorch ops): no contraction may appear
    for name in ("modnorm", "gate_residual", "rope"):
        assert not _F32_FMA.search(asm[name]), name
        assert re.search(r"\bv_(?:pk_)?mul_f32", asm[name]), name
    # PyTorch's affine layer norm is gamma * y + beta in one fma (hipcc contracts it too): kept explicit
    assert _F32_FMA.search(asm["affine_norm"])


def test_nvidia_kernels_keep_the_ptx_multiply(tmp_path, monkeypatch):
    # the CUDA build is unchanged: its inline PTX multiply cannot target AMDGPU, which is why ROCm needs its own
    with pytest.raises(Exception, match = "LLD|mul.rn|invalid instruction") as info:
        _amd_compile(False, tmp_path, monkeypatch)
    _skip_without_amd_linker(info.value)


def test_nvidia_and_rocm_kernels_hash_apart():
    # distinct Triton cache keys per variant (fresh processes: one variant per build, as in Studio)
    script = r"""
import sys
sys.path.insert(0, sys.argv[1])
import triton
from core.inference import video_wan_fused as wf
wf.is_rocm_torch = lambda *a, **k: sys.argv[2] == "rocm"
k = wf._kernels()
print(",".join(next(c.cell_contents for c in k[n].__closure__ if isinstance(c.cell_contents,
      triton.runtime.jit.JITFunction)).cache_key for n in ("modnorm", "gate_residual", "affine_norm", "rope")))
"""
    pytest.importorskip("triton")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""}
    keys = {}
    for variant in ("cuda", "rocm"):
        r = subprocess.run(
            [sys.executable, "-c", script, str(BACKEND), variant],
            capture_output = True,
            text = True,
            env = env,
            timeout = 300,
        )
        assert r.returncode == 0, r.stderr[-3000:]
        keys[variant] = r.stdout.strip().splitlines()[-1].split(",")
    assert all(a != b for a, b in zip(keys["cuda"], keys["rocm"]))


_INTERP_CHILD = r"""
import sys
sys.path.insert(0, sys.argv[1])
import torch
from core.inference import video_wan_fused as wf
from diffusers.models.transformers.transformer_wan import WanTransformerBlock
wf.is_rocm_torch = lambda *_a, **_k: True
wf._kernels.cache_clear()
k = wf._kernels()
assert k is not None
torch.manual_seed(0)
DT = getattr(torch, sys.argv[2])
fails = []
for cross, per_token in ((True, True), (False, False)):
    blk = WanTransformerBlock(64, 128, 2, "rms_norm_across_heads", cross, 1e-6, None).to(DT).eval()
    with torch.no_grad():
        blk.scale_shift_table.data = torch.randn(1, 6, 64) / 8
        if cross:
            blk.norm2.weight.data = 1 + 0.1 * torch.randn(64)
            blk.norm2.bias.data = 0.1 * torch.randn(64)
    B, L, D = 1, 24, 64
    x = torch.randn(B, L, D).to(DT)
    enc = torch.randn(B, 8, D).to(DT)
    temb = (torch.randn(B, L, 6, D) if per_token else torch.randn(B, 6, D)).mul(0.3).to(DT)
    table = blk.scale_shift_table
    with torch.no_grad():
        mean, rstd = wf._stats(x, 1e-6)
        t = temb if per_token else temb.unsqueeze(1)
        sh, sc = (table.unsqueeze(0) + t.float()).chunk(6, dim = 2)[:2] if per_token else \
                 (table + temb.float()).chunk(6, dim = 1)[:2]
        # the GPU layer norm's (x - mean) * rstd (PyTorch's CPU kernel rounds x * rstd - mean * rstd instead)
        ln = (x.float() - mean.view(B, L, 1)) * rstd.view(B, L, 1)
        stock_n = (ln * (1 + sc.squeeze(2) if per_token else 1 + sc) +
                   (sh.squeeze(2) if per_token else sh)).type_as(x)
        got_n = k["modnorm"](x, mean, rstd, temb, table, 0, 1)
        d = (stock_n.float() - got_n.float()).abs().max().item()
        if d != 0:
            fails.append(("modnorm", cross, per_token, d))
        a = torch.randn(B, L, D).to(DT)
        g = (table.unsqueeze(0) + t.float()).chunk(6, dim = 2)[2].squeeze(2) if per_token else \
            (table + temb.float()).chunk(6, dim = 1)[2]
        stock_r = (x.float() + a * g).type_as(x)
        got_r = k["gate_residual"](x, a, temb, table, 2)
        d = (stock_r.float() - got_r.float()).abs().max().item()
        if d != 0:
            fails.append(("gate_residual", cross, per_token, d))
        if cross:
            m2, r2 = wf._stats(x, blk.norm2.eps)
            got_a = k["affine_norm"](x, m2, r2, blk.norm2.weight, blk.norm2.bias)
            ref_a = blk.norm2(x.float()).type_as(x)
            d = (ref_a.float() - got_a.float()).abs().max().item()
            # one bf16 ulp at most: the CPU reference may or may not contract gamma * y + beta
            if d > 2 ** -6 * ref_a.float().abs().max().item():
                fails.append(("affine_norm", d))
print("FAILS", fails) if fails else print("OK")
"""


# The kernels' own rounding (every multiply and add separately, one final store) against the same op chain in PyTorch;
# fp16, as the interpreter's bf16 store rounds differently from a device's (numpy has no bf16). The device-level match
# against the stock block is the per-device self-check (_verify) on the card.
def test_rocm_kernels_match_the_stock_chain_in_the_interpreter(tmp_path):
    pytest.importorskip("triton")
    script = tmp_path / "child.py"
    script.write_text(_INTERP_CHILD, encoding = "utf-8")
    env = {
        **os.environ,
        "TRITON_INTERPRET": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "",
    }
    r = subprocess.run(
        [sys.executable, str(script), str(BACKEND), "float16"],
        capture_output = True,
        text = True,
        env = env,
        timeout = 600,
    )
    if "TRITON_INTERPRET" in r.stderr and "not supported" in r.stderr:
        pytest.skip("Triton interpreter unavailable")  # Triton < 3.x ships no interpreter
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]


@pytest.mark.parametrize("rocm_build, want", [(True, "stock"), (False, "lean")])
@pytest.mark.parametrize("kill_switch", [True, False])
def test_rocm_fallback_is_the_diffusers_forward(monkeypatch, rocm_build, want, kill_switch):
    # ROCm never takes the lean variant: every fallback is the forward ROCm ran before; NVIDIA keeps lean
    monkeypatch.setattr(wf, "_is_rocm", lambda: rocm_build)
    monkeypatch.setattr(wf, "_lean_ok", lambda *_a: True)
    monkeypatch.setattr(wf, "_lean_block", lambda *_a: "lean")
    if kill_switch:
        monkeypatch.setenv(wf.WAN_FUSED_ROCM_ENV, "0")
    else:
        monkeypatch.delenv(wf.WAN_FUSED_ROCM_ENV, raising = False)
    assert wf._stock_call(lambda *_a: "stock", object(), 1, 2, 3, 4) == want


@pytest.mark.parametrize("rocm_build, checks", [(True, 2), (False, 1)])
def test_rocm_self_check_verdict_is_per_width(monkeypatch, rocm_build, checks):
    monkeypatch.setattr(wf, "_is_rocm", lambda: rocm_build)
    monkeypatch.setattr(wf, "_kernels", lambda: {})
    monkeypatch.setattr(wf, "_eligible", lambda *_a: True)
    monkeypatch.setattr(wf, "_fused_forward", lambda *_a: "fused")
    seen = []
    monkeypatch.setattr(
        wf, "_verify", lambda blk, args, stock: seen.append(args[0].shape[-1]) or True
    )
    fwd = wf._make_forward(lambda *_a: "stock")
    blk = types.SimpleNamespace(norm2 = types.SimpleNamespace(weight = None))
    temb = types.SimpleNamespace(dim = lambda: 4, dtype = torch.bfloat16)
    wf._VERIFIED.clear()
    for d in (3072, 5120, 3072):
        x = types.SimpleNamespace(
            device = types.SimpleNamespace(index = 0),
            dtype = torch.bfloat16,
            shape = (1, 8, d),
            numel = lambda: 8,
        )
        assert fwd(blk, x, None, temb, None) == "fused"
    wf._VERIFIED.clear()
    assert len(seen) == checks


def test_rocm_affine_norm_guard():
    # gamma / beta must sit on x's card, 16-byte aligned, and not behind an offload hook (the kernel reads them directly)
    x = types.SimpleNamespace(device = torch.device("cpu"))
    norm = torch.nn.LayerNorm(64)
    assert wf._rocm_affine_ok(norm, x)
    storage = torch.zeros(65)
    norm.weight = torch.nn.Parameter(storage[1:])  # 4 bytes into its storage
    assert not wf._rocm_affine_ok(norm, x)
    norm = torch.nn.LayerNorm(64)
    assert not wf._rocm_affine_ok(norm, types.SimpleNamespace(device = torch.device("meta")))
    norm._hf_hook = object()
    assert not wf._rocm_affine_ok(norm, x)
    norm = torch.nn.LayerNorm(64)
    norm._diffusers_hook = types.SimpleNamespace(hooks = {"group_offloading": object()})
    assert not wf._rocm_affine_ok(norm, x)


def test_eligible_consults_the_affine_guard_on_rocm_only():
    import inspect

    # whitespace-collapsed: the formatter may wrap the condition
    src = " ".join(inspect.getsource(wf._eligible).split())
    assert (
        "is_rocm_torch(torch) and not isinstance(norm2, torch.nn.Identity) and not _rocm_affine_ok(norm2, x)"
        in src
    )


def test_gfx_arch_reads_the_fallback_property_names(monkeypatch):
    # AMD SDK / Radeon wheels can leave gcnArchName empty and report the arch under another name
    props = types.SimpleNamespace(gcnArchName = "", gcn_arch_name = "gfx1151:sramecc-:xnack-")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props)
    assert wf._gfx_arch() == "gfx1151"
    assert wf._gfx_arch(0) == "gfx1151"


def test_rocm_fake_tensors_keep_stock_without_reading_a_pointer(rocm, monkeypatch):
    # make_fx / export hand fake tensors: no data_ptr() read, no self-check verdict cached from a fake call
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x = torch.empty(1, 8, 64, dtype = torch.bfloat16, device = "cuda")
    monkeypatch.setattr(
        type(x), "data_ptr", lambda *_a: pytest.fail("data_ptr read on a fake tensor")
    )
    with torch.no_grad():
        assert wf._eligible(torch.nn.Module(), x, None, None) is False


def test_rocm_vmap_tensors_keep_stock(rocm):
    seen = []

    def probe(x):
        seen.append(wf._traced(x))
        return x

    torch.func.vmap(probe)(torch.zeros(2, 4, 8))
    plain = torch.zeros(4, 8)
    torch.func.vmap(lambda t: seen.append(wf._traced(plain)) or t)(
        torch.zeros(2, 3)
    )  # only another input batched
    assert seen == [True, True]
    assert not wf._traced(torch.zeros(4, 8))


def test_rocm_hooked_attention_keeps_stock():
    # a diffusers attention-cache hook (pyramid attention broadcast) must see every block call: stock path
    blk = types.SimpleNamespace(attn1 = torch.nn.Module(), attn2 = torch.nn.Module())
    assert not wf._hooked_attention(blk)
    blk.attn2._diffusers_hook = types.SimpleNamespace(hooks = {})
    assert not wf._hooked_attention(blk)
    blk.attn2._diffusers_hook = types.SimpleNamespace(
        hooks = {"pyramid_attention_broadcast": object()}
    )
    assert wf._hooked_attention(blk)


def test_rocm_forward_ad_and_proxy_tracing_keep_stock():
    import torch.autograd.forward_ad as fwAD
    from torch.fx.experimental.proxy_tensor import make_fx

    x = torch.zeros(4, 8)
    with fwAD.dual_level():
        assert wf._traced(fwAD.make_dual(x, torch.ones_like(x)))
    seen = []
    make_fx(lambda t: seen.append(wf._traced(t)) or t)(x)
    assert seen == [True]


def test_rocm_attention_torch_hooks_and_sequence_parallel_keep_stock():
    blk = types.SimpleNamespace(attn1 = torch.nn.Module(), attn2 = torch.nn.Module())
    blk.attn1.register_forward_hook(lambda *a: None)
    assert wf._hooked_attention(blk)
    blk = types.SimpleNamespace(attn1 = torch.nn.Module(), attn2 = torch.nn.Module())
    blk.attn1.processor = types.SimpleNamespace(_parallel_config = None)
    assert not wf._hooked_attention(blk)
    blk.attn1.processor._parallel_config = object()
    assert wf._hooked_attention(blk)


@pytest.mark.parametrize("child", ["norm1", "norm2", "norm3", "attn1", "attn2"])
def test_rocm_hooked_children_keep_stock(child):
    names = ("norm1", "norm2", "norm3", "attn1", "attn2")
    blk = types.SimpleNamespace(**{n: torch.nn.Module() for n in names})
    assert not wf._hooked_attention(blk)
    getattr(blk, child).register_forward_pre_hook(lambda *a: None)
    assert wf._hooked_attention(blk)
    blk = types.SimpleNamespace(**{n: torch.nn.Module() for n in names})
    getattr(blk, child)._hf_hook = object()  # accelerate add_hook_to_module
    assert wf._hooked_attention(blk)


def test_rocm_global_and_nested_hooks_keep_stock():
    blk = torch.nn.Module()
    blk.ffn = torch.nn.Sequential(torch.nn.Linear(4, 4))
    blk.register_forward_hook(
        lambda *a: None
    )  # the block's own hooks run around the patched forward: fine
    assert not wf._hooked_attention(blk)
    h = blk.ffn[0].register_forward_hook(lambda *a: None)
    assert wf._hooked_attention(blk)
    h.remove()
    g = torch.nn.modules.module.register_module_forward_hook(lambda *a: None)
    try:
        assert wf._hooked_attention(blk)
    finally:
        g.remove()
    assert not wf._hooked_attention(blk)


def test_rocm_active_fake_mode_with_real_inputs_keeps_stock():
    from torch._subclasses.fake_tensor import FakeTensorMode

    x = torch.zeros(4, 8)
    assert not wf._traced(x)
    with FakeTensorMode(allow_non_fake_inputs = True):
        assert wf._traced(x)
