# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""``flux_convrot_fused_load``: FLUX.3 eager RDNA W8A8 loads share the ConvRot quant. CPU: RDNA kernels are their
references, counted per call."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import core.inference.diffusion_int8_gemm as gemm
import core.inference.diffusion_native_quant as nq
import core.inference.diffusion_native_w8a8_rdna as rdna
from core.inference.diffusion_autoopt import apply as ao
from core.inference.diffusion_autoopt import patches as ap

_LOAD_SPEC = "flux_convrot_fused_load"
_COMPILE_SPEC = "flux_convrot_fused"


@pytest.fixture()
def rdna_cpu(monkeypatch):
    calls = {"rotq": 0, "mm": 0}

    def rotq(x2, group):
        calls["rotq"] += 1
        return rdna.reference_rotq(x2, group)

    def mm(xq, xs, wq, ws, bias, out_dtype):
        calls["mm"] += 1
        return rdna.reference_mm(xq, xs, wq, ws, bias, out_dtype)

    monkeypatch.setattr(
        rdna, "_STATE", {"devices": {}, "on": {None: True}, "broken": None, "rotq": rotq, "mm": mm}
    )
    monkeypatch.setattr(rdna, "prepare", lambda device = None: True)
    cls = nq.native_linear_class()
    monkeypatch.setattr(cls, "_rdna_on", lambda self, x: bool(self._rdna))
    return cls, calls


@pytest.fixture()
def flux3(monkeypatch):
    pytest.importorskip("diffusers")
    f3 = pytest.importorskip("diffusers.models.transformers.transformer_flux3")
    from core.inference import diffusion_flux_convrot_fused as fused

    for env in (
        fused.FLUX_CONVROT_FUSED_ENV,
        "UNSLOTH_DIFFUSION_PATCH_FLUX_CONVROT_FUSED",
        "UNSLOTH_DIFFUSION_PATCH_FLUX_CONVROT_FUSED_LOAD",
    ):
        monkeypatch.delenv(env, raising = False)
    fused.uninstall()
    built = {s.name: s for s in ap.specs()}
    assert _COMPILE_SPEC in built
    monkeypatch.setattr(
        ap, "_REGISTRY", [built[n] for n in (_LOAD_SPEC, _COMPILE_SPEC) if n in built]
    )
    monkeypatch.setattr(ap, "_BUILTIN_DONE", True)
    yield f3, fused
    fused.uninstall()


def _native(
    cls,
    lin,
    rdna_on = True,
):
    layer = cls(lin, nq.NATIVE_INT8, act_int8 = True, rot_group = 256)
    layer._rdna = rdna_on
    return layer


def _block(
    f3,
    cls,
    kind,
    native = True,
):
    dim, heads, hd = 512, 4, 128
    torch.manual_seed(0)
    block = (
        f3.Flux3ModeTransformerBlock(dim, heads, hd)
        if kind == "mode"
        else f3.Flux3SingleTransformerBlock(dim, heads, hd)
    ).eval()
    if not native:
        return block
    attn, ff = block.attn, block.ff
    for owner, name in (
        (attn, "to_q"),
        (attn, "to_k"),
        (attn, "to_v"),
        (ff, "linear_in"),
        (ff, "linear_out"),
    ):
        setattr(owner, name, _native(cls, getattr(owner, name)))
    attn.to_out[0] = _native(cls, attn.to_out[0])
    return block


class Flux3Transformer2DModel(torch.nn.Module):
    def __init__(self, *blocks):
        super().__init__()
        self.blocks = torch.nn.ModuleList(blocks)


def _rope(seq, dim):
    g = torch.Generator().manual_seed(1)
    ang = torch.rand(seq, dim, generator = g) * 3
    return ang.cos(), ang.sin()


def _call(block, kind):
    dim = 512
    g = torch.Generator().manual_seed(2)
    hs, enc = torch.randn(1, 12, dim, generator = g), torch.randn(1, 5, dim, generator = g)
    mod = torch.randn(1, 1, 3 * dim, generator = g) * 0.1
    cmod = torch.randn(1, 1, 3 * dim, generator = g) * 0.1
    with torch.no_grad():
        if kind == "mode":
            out = block(hs, mod, _rope(12, 128))
        else:
            out = block(hs, enc, mod, cmod, _rope(17, 128))
    return (out,) if torch.is_tensor(out) else tuple(out)


def _load(
    pipe,
    speed = "eager",
    explicit_off = False,
):
    audit = ao.new_audit(backend = "image", family = None)
    out = ao.install_patches(
        ap.STAGE_LOAD,
        pipe = pipe,
        speed_mode = speed,
        backend = "image",
        audit = audit,
        explicit_off = explicit_off,
    )
    return out, audit


@pytest.mark.parametrize("kind", ["mode", "single"])
def test_eager_load_shares_the_quant_bit_identically(rdna_cpu, flux3, kind):
    cls, calls = rdna_cpu
    f3, fused = flux3
    block = _block(f3, cls, kind)
    pipe = types.SimpleNamespace(transformer = Flux3Transformer2DModel(block))
    ref = _call(block, kind)
    assert (
        calls["rotq"] == 6
    )  # stock: Q, K, V, MLP in, attention out, MLP out quantize their own input
    before = fused.call_counts()["block"]
    out, audit = _load(pipe)
    assert audit.status("patch:" + _LOAD_SPEC) == "engaged"
    assert out[_LOAD_SPEC]["rdna_native"] == 6
    assert fused.is_installed()
    calls.update(rotq = 0, mm = 0)
    got = _call(block, kind)
    assert calls == {"rotq": 3, "mm": 6}  # Q / K / V / MLP in share one quant
    assert fused.call_counts()["block"] == before + 1
    assert len(ref) == len(got) and all(torch.equal(a, b) for a, b in zip(ref, got))


def test_compile_path_install_after_load_adds_no_second_wrapper(rdna_cpu, flux3):
    cls, calls = rdna_cpu
    f3, fused = flux3
    block = _block(f3, cls, "mode")
    transformer = Flux3Transformer2DModel(block)
    stock_forward = f3.Flux3ModeTransformerBlock.forward
    stock_proj = f3._get_projections
    ref = _call(block, "mode")
    _load(types.SimpleNamespace(transformer = transformer))
    loaded_forward = f3.Flux3ModeTransformerBlock.forward
    loaded_proj = f3._get_projections
    assert loaded_forward is not stock_forward and loaded_proj is not stock_proj
    ao.install_compile_patches(
        ap.STAGE_PRE_COMPILE,
        transformer,
        None,
        offload_active = False,
        denoiser_offloaded = None,
    )
    assert f3.Flux3ModeTransformerBlock.forward is loaded_forward
    assert f3._get_projections is loaded_proj
    calls.update(rotq = 0, mm = 0)
    got = _call(block, "mode")
    assert calls == {"rotq": 3, "mm": 6}
    assert all(torch.equal(a, b) for a, b in zip(ref, got))
    ap.uninstall_group(ap.GROUP_FUSED_DIT)
    assert f3.Flux3ModeTransformerBlock.forward is stock_forward
    assert f3._get_projections is stock_proj
    assert not fused.is_installed()


@pytest.mark.parametrize(
    "env",
    [
        "UNSLOTH_DIFFUSION_FLUX_CONVROT_FUSED",
        "UNSLOTH_DIFFUSION_PATCH_FLUX_CONVROT_FUSED",
        "UNSLOTH_DIFFUSION_PATCH_FLUX_CONVROT_FUSED_LOAD",
    ],
)
def test_kill_switches_keep_the_stock_forwards(rdna_cpu, flux3, monkeypatch, env):
    cls, calls = rdna_cpu
    f3, fused = flux3
    monkeypatch.setenv(env, "0")
    block = _block(f3, cls, "mode")
    _out, audit = _load(types.SimpleNamespace(transformer = Flux3Transformer2DModel(block)))
    assert audit.status("patch:" + _LOAD_SPEC) == "declined"
    assert not fused.is_installed()
    calls.update(rotq = 0, mm = 0)
    _call(block, "mode")
    assert calls["rotq"] == 6


@pytest.mark.parametrize("explicit_off", [True, None])
def test_speed_off_keeps_the_stock_forwards(rdna_cpu, flux3, explicit_off):
    cls, _calls = rdna_cpu
    f3, fused = flux3
    block = _block(f3, cls, "mode")
    pipe = types.SimpleNamespace(transformer = Flux3Transformer2DModel(block))
    _load(pipe)
    assert fused.is_installed()
    _out, audit = _load(pipe, speed = "off", explicit_off = explicit_off)
    assert audit.status("patch:" + _LOAD_SPEC) == "declined"
    assert not fused.is_installed()


@pytest.mark.parametrize(
    "env", ["UNSLOTH_DIFFUSION_FLUX_CONVROT_FUSED", "UNSLOTH_DIFFUSION_PATCH_FLUX_CONVROT_FUSED"]
)
def test_kill_switch_after_an_install_restores_the_stock_forwards(
    rdna_cpu, flux3, monkeypatch, env
):
    cls, _calls = rdna_cpu
    f3, fused = flux3
    pipe = types.SimpleNamespace(transformer = Flux3Transformer2DModel(_block(f3, cls, "mode")))
    _load(pipe)
    assert fused.is_installed()
    monkeypatch.setenv(env, "0")
    _load(pipe)
    assert not fused.is_installed()


def test_declines_without_native_rdna_linears(rdna_cpu, flux3):
    cls, _calls = rdna_cpu
    f3, fused = flux3
    # bf16 Linears (dense load): nothing to share
    dense = Flux3Transformer2DModel(_block(f3, cls, "mode", native = False))
    _out, audit = _load(types.SimpleNamespace(transformer = dense))
    assert audit.status("patch:" + _LOAD_SPEC) == "declined" and not fused.is_installed()
    # native W8A8 Linears off the RDNA kernels (probe failed): each keeps its own forward
    off = _block(f3, cls, "mode")
    for m in off.modules():
        if gemm.rdna_native_rotated(m):
            m._rdna = False
    _out, audit = _load(types.SimpleNamespace(transformer = Flux3Transformer2DModel(off)))
    assert audit.status("patch:" + _LOAD_SPEC) == "declined" and not fused.is_installed()


def test_other_denoisers_are_not_touched(rdna_cpu, flux3):
    cls, _calls = rdna_cpu
    f3, fused = flux3

    class Flux2Transformer2DModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = _block(f3, cls, "mode")

    _out, audit = _load(types.SimpleNamespace(transformer = Flux2Transformer2DModel()))
    assert audit.status("patch:" + _LOAD_SPEC) is None  # class gated: the spec never ran
    assert not fused.is_installed()
