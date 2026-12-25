# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.1 / FLUX.2 / FLUX.3 int8 ConvRot blocks with a baked LoRA: one shared rotation + act quant per block while the
LoRA is on, and every kernel of a load without a LoRA while its strength is 0. CPU: native int8 Linears on the RDNA
kernels' reference math, or swapped Linears with the CUDA kernel bodies stubbed."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("peft")

import torch.nn.functional as F  # noqa: E402

from core.inference import diffusion_flux3_step_kernels as step  # noqa: E402
from core.inference import diffusion_flux_convrot_fused as fused  # noqa: E402
from core.inference import diffusion_int8_fused as i8f  # noqa: E402
from core.inference import diffusion_int8_gemm as gemm  # noqa: E402
from core.inference import diffusion_lora_addmm as addmm  # noqa: E402

QKV = ("to_q", "to_k", "to_v")
ALL_F3 = (*QKV, "to_out.0", "linear_in", "linear_out")
MERGED = (torch.zeros(1), torch.zeros(1), 3, True)


@pytest.fixture(autouse = True)
def clean(monkeypatch):
    from peft.tuners.lora.layer import Linear

    fused.uninstall()
    for env in (
        fused.FLUX_CONVROT_FUSED_ENV,
        fused.FLUX3_FUSED_QKV_ENV,
        "UNSLOTH_DIFFUSION_PATCH_FLUX_CONVROT_FUSED",
        "UNSLOTH_DIFFUSION_PATCH_FLUX_CONVROT_FUSED_LOAD",
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setattr(Linear, "forward", Linear.forward)  # undone after the test
    assert addmm.install()  # every Studio LoRA load runs PEFT's layers with this epilogue
    gemm.resolve_peft_forward()
    monkeypatch.setattr(i8f, "resident_cuda_cards", lambda _t: (0,))
    yield
    fused.uninstall()
    torch._dynamo.reset()


def _lora(
    module,
    targets,
    names = ("style",),
    dtype = None,
):
    """``names`` adapters on ``targets``, their strengths pinned as tensors as a Studio load leaves them."""
    from core.inference.diffusion_lora_files import _native_layers_as_linears
    from peft import LoraConfig, inject_adapter_in_model

    for name in names:
        cfg = LoraConfig(r = 4, lora_alpha = 4, target_modules = list(targets), init_lora_weights = False)
        with _native_layers_as_linears(module):
            inject_adapter_in_model(cfg, module, adapter_name = name)
    for m in _layers(module):
        m.set_adapter(list(names))
        for name in names:
            m.scaling[name] = torch.tensor(0.8)
            if dtype is not None:
                m.lora_A[name].to(dtype)
                m.lora_B[name].to(dtype)
    return module


def _layers(module):
    return [m for m in module.modules() if isinstance(m.__dict__.get("scaling"), dict)]


def _switch(module, off):
    for m in _layers(module):
        m.__dict__["_disable_adapters"] = off


def _swap(module):
    """Every Linear that is not an adapter counts as a swapped rotated int8 Linear."""
    for name, sub in module.named_modules():
        if isinstance(sub, torch.nn.Linear) and "lora_" not in name:
            fwd = types.MethodType(gemm._linear_forward, sub)
            sub.__dict__.update(
                {
                    gemm._REC: ("v2", 256, True, sub.weight, True),
                    gemm._MARK: None,
                    gemm._FWD: fwd,
                    "forward": fwd,
                }
            )
    return module


def _swapped(m):
    return gemm._swapped_rec(m) is not None


@pytest.fixture()
def calls(monkeypatch):
    """Kernel launches: the bodies are stubbed, the checks in front of them are the real ones."""
    n = {"shared": 0, "merged": 0, "producer": 0, "gelu": 0}
    real = gemm.shared_rotq_linears

    def count(key, by = 1):
        if n:  # emptied by a test that counts graphs: a traced read of a count is a guard
            n[key] += by

    def shared(
        x,
        linears,
        merged = None,
    ):
        if not all(_swapped(m) for m in linears):
            return real(x, linears, merged)
        count("shared")
        count("merged", merged is not None)
        return [F.linear(x, m.weight, m.bias) for m in linears]

    def body(key, act):
        def run(down, prefix, *halves):
            split = gemm.lora_split(down)
            if split is None or split[1] or not _swapped(split[0]):
                return None
            count(key)
            h = act(*halves)
            if prefix is not None:
                h = torch.cat([prefix.flatten(2, 3), h], dim = -1)
            return F.linear(h, split[0].weight, split[0].bias)

        return run

    monkeypatch.setattr(gemm, "shared_rotq_linears", shared)
    monkeypatch.setattr(gemm, "producer_linear", body("producer", lambda g, v: F.silu(g) * v))
    monkeypatch.setattr(gemm, "gelu_linear", body("gelu", lambda g: F.gelu(g, approximate = "tanh")))
    monkeypatch.setattr(
        gemm, "merge_payloads", lambda ls, logger = None: MERGED if all(map(_swapped, ls)) else None
    )
    return n


def _rope(seq, dim):
    ang = torch.rand(seq, dim, generator = torch.Generator().manual_seed(1)) * 3
    return ang.cos(), ang.sin()


def _f3_block(
    kind,
    dtype = torch.float32,
    dim = 64,
    heads = 2,
):
    f3 = pytest.importorskip("diffusers.models.transformers.transformer_flux3")
    torch.manual_seed(0)
    hd = dim // heads
    x, ctx = torch.randn(2, 12, dim, dtype = dtype), torch.randn(2, 5, dim, dtype = dtype)
    mod, cmod = (torch.randn(2, 1, 3 * dim, dtype = dtype) * 0.1 for _ in range(2))
    if kind == "mode":
        block = f3.Flux3ModeTransformerBlock(dim, heads, hd)
        return block.eval().to(dtype), lambda m: (m(x, mod, _rope(12, hd)),)
    block = f3.Flux3SingleTransformerBlock(dim, heads, hd)
    return block.eval().to(dtype), lambda m: m(x, ctx, mod, cmod, _rope(17, hd))


def _install_f3(block):
    class Flux3Transformer2DModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = block

    assert all(fused._install_patches().values())
    return fused.merge_qkv(Flux3Transformer2DModel())


def _compiled(block, graphs):
    return torch.compile(block, backend = lambda gm, _x: graphs.append(gm) or gm, fullgraph = True)


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("kind", ["mode", "single"])
@pytest.mark.parametrize("names", [("style",), ("style", "detail")])
def test_flux3_native_int8_with_a_lora_quantizes_the_block_input_once(monkeypatch, kind, names):
    """The real shared path on Radeon's Linears: same bits as the layers one by one."""
    from core.inference import diffusion_native_quant as nq
    from core.inference import diffusion_native_w8a8_rdna as rdna

    quants = []
    state = {
        "devices": {},
        "on": {None: True},
        "broken": None,
        "rotq": lambda x, g: quants.append(1) or rdna.reference_rotq(x, g),
        "mm": rdna.reference_mm,
    }
    monkeypatch.setattr(rdna, "_STATE", state)
    monkeypatch.setattr(rdna, "prepare", lambda device = None: True)
    native = nq.native_linear_class()
    monkeypatch.setattr(native, "_rdna_on", lambda self, x: bool(self._rdna))
    block, run = _f3_block(kind, torch.bfloat16, dim = 512, heads = 4)
    for owner, name in (
        *((block.attn, n) for n in QKV),
        (block.ff, "linear_in"),
        (block.ff, "linear_out"),
        (block.attn.to_out, "0"),
    ):
        layer = native(getattr(owner, name), nq.NATIVE_INT8, act_int8 = True, rot_group = 256)
        layer._rdna = True
        setattr(owner, name, layer)

    def once():
        quants.clear()
        with torch.no_grad():
            return run(block), len(quants)

    plain, n = once()
    assert n == 6
    _lora(block, ALL_F3, names, torch.bfloat16)
    want, n = once()
    assert n == 6 and not _same(want, plain)
    _install_f3(block)
    got, n = once()
    assert n == 3 and _same(got, want)
    _switch(block, True)
    got, n = once()
    assert n == 3 and _same(got, plain)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("kind", ["mode", "single"])
@pytest.mark.parametrize("targets", [ALL_F3, QKV, ("linear_in", "linear_out")])
def test_flux3_swapped_int8_with_a_lora(calls, kind, targets, compiled):
    """On, off and on again through one compiled block: no stale path, and one Q / K / V GEMM throughout."""
    block, run = _f3_block(kind)
    _swap(_lora(block, targets))
    want = {}
    for off in (True, False):
        _switch(block, off)
        with torch.no_grad():
            want[off] = run(block)
    assert _install_f3(block) == 1
    target = _compiled(block, []) if compiled else block
    for off in (False, True, False):
        _switch(block, off)
        before = dict(calls)
        with torch.no_grad():
            got = run(target)
        assert _same(got, want[off])
        new = {k: calls[k] - before[k] for k in calls}
        fused_down = off or "linear_out" not in targets
        assert new == {"shared": 1, "merged": 1, "producer": int(fused_down), "gelu": 0}


def test_a_strength_change_compiles_nothing_and_a_switch_compiles_once(calls):
    calls.clear()
    block, run = _f3_block("mode")
    _swap(_lora(block, ALL_F3))
    _install_f3(block)
    graphs = []
    target = _compiled(block, graphs)
    with torch.no_grad():
        first = run(target)
        for m in _layers(block):
            m.scaling["style"].fill_(0.3)
        got = run(target)
        assert len(graphs) == 1
        assert not _same(got, first) and _same(got, run(block))
        for off in (True, False, True):
            _switch(block, off)
            assert _same(run(target), run(block)) and len(graphs) == 2


@pytest.mark.parametrize("change", ["merged", "hook", "dora"])
def test_a_lora_layer_the_shared_path_cannot_reproduce_keeps_its_own_forward(calls, change):
    block, run = _f3_block("mode")
    _swap(_lora(block, ALL_F3))
    q = block.attn.to_q
    if change == "merged":
        q.merge()
    elif change == "hook":
        q.register_forward_hook(lambda m, a, out: out * 2)
    else:
        q.use_dora["style"] = True
        q.lora_variant = {"style": object()}
        q.__class__ = type("Dora", (type(q),), {"forward": lambda self, x: self.base_layer(x) * 3})
    with torch.no_grad():
        want = run(block)
        assert _install_f3(block) == 0
        assert _same(run(block), want) and calls["shared"] == 0


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("model", ["flux2-double", "flux2-single", "flux1-mlp", "flux1-single"])
def test_flux2_and_flux1_blocks_with_a_lora(calls, model, compiled):
    f1 = pytest.importorskip("diffusers.models.transformers.transformer_flux")
    f2 = pytest.importorskip("diffusers.models.transformers.transformer_flux2")
    from diffusers.models.attention import FeedForward

    torch.manual_seed(0)
    dim, rope = 64, _rope(17, 32)
    x, ctx, temb = torch.randn(1, 12, dim), torch.randn(1, 5, dim), torch.randn(1, dim)
    mod = torch.randn(1, 6 * dim) * 0.1
    block, run, key, shares = {
        "flux2-double": lambda: (
            f2.Flux2TransformerBlock(dim, 2, 32),
            lambda m: m(x, ctx, mod, mod, image_rotary_emb = rope),
            "producer",
            2,
        ),
        "flux2-single": lambda: (
            f2.Flux2SingleTransformerBlock(dim, 2, 32),
            lambda m: m(x, ctx, mod[:, : 3 * dim], image_rotary_emb = rope, split_hidden_states = True),
            "producer",
            0,
        ),
        "flux1-mlp": lambda: (
            FeedForward(dim, activation_fn = "gelu-approximate"),
            lambda m: (m(x),),
            "gelu",
            0,
        ),
        "flux1-single": lambda: (
            f1.FluxSingleTransformerBlock(dim, 2, 32),
            lambda m: m(x, ctx, temb, rope),
            "gelu",
            1,
        ),
    }[model]()
    names = {
        n
        for n, m in block.named_modules()
        if isinstance(m, torch.nn.Linear) and not n.startswith("norm")
    }
    _swap(_lora(block.eval(), names))
    root = torch.nn.ModuleList([block])
    want = {}
    for off in (True, False):
        _switch(block, off)
        with torch.no_grad():
            want[off] = run(block)
    assert all(fused._install_patches().values()) and all(fused._install_f1_patches().values())
    fused._mark_f1(root)
    target = _compiled(block, []) if compiled else block
    for off in (False, True):
        _switch(block, off)
        before = dict(calls)
        with torch.no_grad():
            assert _same(run(target), want[off])
        assert calls["shared"] - before["shared"] == shares
        assert calls[key] - before[key] == (off and (2 if model == "flux2-double" else 1))


def test_the_fused_down_projections_read_the_base_of_a_switched_off_lora(monkeypatch):
    root = _lora(torch.nn.Sequential(torch.nn.Linear(16, 16, bias = False)), ("0",))
    seen = []
    monkeypatch.setattr(gemm, "_swapped_rec", lambda m: seen.append(m))
    h = torch.randn(2, 16)
    for run in (
        lambda: gemm.producer_linear(root[0], None, h, h),
        lambda: gemm.gelu_linear(root[0], None, h),
    ):
        _switch(root, False)
        assert run() is None and seen == []
        _switch(root, True)
        assert run() is None and seen == [root[0].base_layer]
        seen.clear()


def test_flux3_step_kernels_take_a_block_only_while_its_lora_is_off(calls, monkeypatch):
    """Their install reads the base layers; per call they need every adapter of the block off."""
    from core.inference import diffusion_int8_attention as i8a

    lin = lambda i, o: torch.nn.Linear(i, o, bias = False, dtype = torch.bfloat16)  # noqa: E731

    class Flux3SingleTransformerBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LayerNorm(step.DIM, elementwise_affine = False, eps = 1e-6)
            self.attn, self.ff = torch.nn.Module(), torch.nn.Module()
            for name in QKV:
                setattr(self.attn, name, lin(step.DIM, step.DIM))
            self.attn.to_out = torch.nn.ModuleList([lin(step.DIM, step.DIM)])
            self.attn.norm_q, self.attn.norm_k = (torch.nn.RMSNorm(128, eps = 1e-6) for _ in "qk")
            self.attn.heads = step.DIM // step.HEAD
            self.attn.processor = types.SimpleNamespace(
                _unsloth_route = lambda tokens, device = None: ("int8", True),
                _unsloth_int8_sinks = False,
            )
            self.ff.linear_in, self.ff.linear_out = lin(step.DIM, 512), lin(256, step.DIM)

    class Flux3Transformer2DModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = _swap(
                _lora(Flux3SingleTransformerBlock(), ("to_k",), dtype = torch.bfloat16)
            )

    model = Flux3Transformer2DModel()
    monkeypatch.setattr(step, "levers", lambda _i: step.LEVERS)
    monkeypatch.setattr(step, "_check", lambda *_a: True)
    monkeypatch.setattr(step, "_card", lambda _x: True)
    monkeypatch.setattr(
        gemm, "_payload", lambda _k, w: (w.to(torch.int8), torch.ones(w.shape[0], 1))
    )
    assert step.install(model) == 1
    reached = []
    monkeypatch.setattr(
        i8a, "int8_attention_call", lambda *_a: reached.append(1) or (_ for _ in ()).throw(KeyError)
    )
    monkeypatch.setattr(step, "_PRE_OP", lambda c, x, *_a: (torch.zeros(17, step.DIM), None))
    monkeypatch.setattr(step, "_QKV_OP", lambda c, *_a: torch.zeros(c.shape[0], 3 * step.DIM))
    x, ctx = (torch.zeros(1, n, step.DIM, dtype = torch.bfloat16) for n in (12, 5))
    mod = torch.zeros(1, 1, 3 * step.DIM, dtype = torch.bfloat16)
    with torch.no_grad():
        assert step.run(model.block, ctx, x, mod, mod, (None, None)) is None and not reached
        _switch(model, True)
        with pytest.raises(KeyError):
            step.run(model.block, ctx, x, mod, mod, (None, None))
    assert reached
