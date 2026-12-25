# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A baked LoRA as extra columns of its int8 GEMM: the sum against the exact one, the strength read at run time, the views
the other paths keep, and the FLUX.3 step kernels on the widened weights. CPU: the kernels' reference math."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("peft")

from core.inference import diffusion_convrot_quant as rotq  # noqa: E402
from core.inference import diffusion_flux3_step_kernels as step  # noqa: E402
from core.inference import diffusion_flux_convrot_fused as fused  # noqa: E402
from core.inference import diffusion_int8_gemm as gemm  # noqa: E402
from core.inference import diffusion_int8_lora_columns as cols  # noqa: E402
from core.inference import diffusion_lora_addmm as addmm  # noqa: E402

BF = torch.bfloat16
K = 512
STRENGTH = 0.8


def _quant(x):
    return step._row_quant(step._rotate(x.float()))


class Weight:
    """What the paths read of a torchao Int8Tensor."""

    def __init__(
        self,
        weight,
        group = 256,
    ):
        w = cols._rotated(weight.detach(), group)
        self.scale = (w.abs().amax(1, keepdim = True) / 127.5).float()
        self.qdata = (w / self.scale).round().clamp(-128, 127).to(torch.int8)


def _swap(linear):
    w = Weight(linear.weight)
    linear.weight = None
    linear.__dict__["weight"] = w
    del linear._parameters["weight"]
    fwd = types.MethodType(gemm._linear_forward, linear)
    linear.__dict__.update(
        {gemm._REC: ("v2", 256, True, w, True), gemm._MARK: None, gemm._FWD: fwd, "forward": fwd}
    )


def _attn(
    targets = ("to_q", "to_k", "to_v"),
    names = ("style",),
    rank = 16,
    n = 256,
    size = 0.002,
):
    from peft import LoraConfig, inject_adapter_in_model

    torch.manual_seed(0)
    m = torch.nn.Module()
    for name in ("to_q", "to_k", "to_v", "to_out"):
        setattr(m, name, torch.nn.Linear(K, n, bias = False))
    for name in names:
        inject_adapter_in_model(
            LoraConfig(r = rank, lora_alpha = rank, target_modules = list(targets)), m, name
        )
    layers = {t: getattr(m, t) for t in ("to_q", "to_k", "to_v", "to_out")}
    for t, layer in layers.items():
        if t in targets:
            layer.set_adapter(list(names))
            for name in names:
                layer.lora_A[name].to(BF)
                layer.lora_B[name].to(BF)
                torch.nn.init.normal_(layer.lora_B[name].weight, std = size)
                layer.scaling[name] = torch.tensor(STRENGTH)
        _swap(layer.base_layer if t in targets else layer)
    return m


@pytest.fixture(autouse = True)
def cpu(monkeypatch):
    from peft.tuners.lora.layer import Linear

    monkeypatch.setattr(Linear, "forward", Linear.forward)
    assert addmm.install()
    gemm.resolve_peft_forward()
    monkeypatch.setattr(cols, "on_card", lambda _x: True)
    monkeypatch.setattr(cols, "_HANDLE", cols._op())
    monkeypatch.setattr(cols, "_QUANT_HANDLE", cols._quant_op())
    monkeypatch.setattr(rotq, "_rotq_run", lambda x, group, v2, v2d = None, tail = 0: _quant(x))
    monkeypatch.setattr(gemm, "_MIN_ROWS", 1)
    monkeypatch.setattr(cols, "WIDE_K", {})
    monkeypatch.setattr(gemm, "_LORA_WIDE_K", cols.WIDE_K)
    monkeypatch.setattr(gemm, "_OP_HANDLE", gemm.reference)
    monkeypatch.setattr(
        rotq,
        "convrot_act_quant",
        lambda x, group, v2, exact = False, columns = None: (
            _quant(x) if columns is None else cols.quant(-1, x, None, None, group, v2, columns)
        ),
    )
    monkeypatch.setattr("core.inference.diffusion_int8_fused.resident_cuda_cards", lambda _t: (0,))
    yield
    torch._dynamo.reset()


def _x(rows = 80):
    return torch.randn(1, rows, K, generator = torch.Generator().manual_seed(3)).to(BF)


def _exact(
    m,
    x,
    names,
    strength = STRENGTH,
    parts = ("to_q", "to_k", "to_v"),
):
    """The int8 base in fp64 plus the 16-bit adapters in fp64."""
    q, xs = _quant(x[0])
    out = []
    for p in parts:
        layer = getattr(m, p)
        base = gemm.lora_base(layer)
        w = base.weight
        y = (q.double() @ w.qdata.double().T) * xs.double()[:, None] * w.scale.double().T
        for name in names if base is not layer else ():
            y += strength * (
                x[0].double()
                @ layer.lora_A[name].weight.double().T
                @ layer.lora_B[name].weight.double().T
            )
        out.append(y)
    return out


def _separate(m, x, parts):
    """The layers as they run without columns: the int8 GEMM, then Studio's addmm of the adapters."""
    q, xs = _quant(x[0])
    out = []
    for p in parts:
        layer = getattr(m, p)
        w = gemm.lora_base(layer).weight
        y = gemm.reference(q, w.qdata, xs, w.scale.reshape(-1), None)[None]
        out.append(y if gemm.lora_base(layer) is layer else addmm.add_adapters(layer, x, y))
    return out


def _err(ys, exact):
    a, b = torch.cat([y[0].double() for y in ys], 1), torch.cat(exact, 1)
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize("names", [("style",), ("style", "detail")])
@pytest.mark.parametrize("targets", [("to_q", "to_k", "to_v"), ("to_k",)])
def test_the_sum_is_closer_to_the_exact_one_than_separate_products(names, targets):
    m, x = _attn(targets, names), _x()
    linears = (m.to_q, m.to_k, m.to_v)
    with torch.no_grad():
        exact = _exact(m, x, names)
        before = _separate(m, x, ("to_q", "to_k", "to_v"))
        assert cols.install(m) == len(targets)
        after = gemm.shared_rotq_linears(x, linears)
    assert cols.group_of(linears) is not None
    assert _err(after, exact) <= _err(before, exact)
    assert _err(after, exact) < 0.0025  # one bf16 rounding is 0.0017


def test_a_single_layer_takes_its_columns_through_the_wrapper():
    m, x = _attn(("to_out",)), _x()
    with torch.no_grad():
        exact = _exact(m, x, ("style",), parts = ("to_out",))
        before, seen = _separate(m, x, ("to_out",)), cols.CALLS[0]
        assert cols.install(m) == 1
        after = m.to_out(x)
    assert cols.CALLS[0] == seen + 1
    assert _err([after], exact) <= _err(before, exact)


def test_a_new_strength_is_read_at_run_time_and_zero_is_the_plain_layer():
    m, x = _attn(), _x()
    linears = (m.to_q, m.to_k, m.to_v)
    pinned = [layer.scaling for layer in linears]
    with torch.no_grad():
        cols.install(m)
        graphs = []
        run = torch.compile(
            lambda t: gemm.shared_rotq_linears(t, linears),
            backend = lambda gm, _e: graphs.append(gm) or gm,
            fullgraph = True,
        )
        run(x)
        for scaling in pinned:
            scaling["style"].fill_(0.3)  # what a strength change does
        assert _err(run(x), _exact(m, x, ("style",), 0.3)) < 0.0025
        assert len(graphs) == 1
        for layer in linears:
            layer.__dict__["_disable_adapters"] = True
        plain = [y[0].double() for y in run(x)]
    want = [y.to(BF).double() for y in _exact(m, x, ())]
    assert max(float((a - b).abs().max() / b.abs().max()) for a, b in zip(plain, want)) < 2**-7
    assert len(graphs) == 2


def test_every_weight_stays_readable_at_its_own_width():
    m = _attn()
    before = [
        gemm.lora_base(getattr(m, t)).weight.qdata.clone()
        for t in ("to_q", "to_k", "to_v", "to_out")
    ]
    with torch.no_grad():
        cols.install(m)
    after = [gemm.lora_base(getattr(m, t)).weight.qdata for t in ("to_q", "to_k", "to_v", "to_out")]
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    assert cols.REC not in m.to_out.__dict__ and after[0].stride(0) == K + 64
    assert cols.WIDE_K == {K + 64: K}
    assert gemm._cut_key(256, K + 64, BF, BF, False) == gemm._cut_key(256, K, BF, BF, False)


@pytest.mark.parametrize("change", ["dora", "dropout", "float", "off", "env"])
def test_an_adapter_the_columns_cannot_hold_keeps_its_own_products(monkeypatch, change):
    m, x = _attn(), _x()
    if change == "dora":
        m.to_k.use_dora["style"] = True
    elif change == "dropout":
        m.to_k.lora_dropout["style"] = torch.nn.Dropout(0.1)
    elif change == "float":
        m.to_k.scaling["style"] = 0.8
    elif change == "env":
        monkeypatch.setenv(cols.ENV, "0")
    else:
        m.to_k.lora_B["style"].weight.data.mul_(1e6)  # more than MAX_COPIES columns per rank
    with torch.no_grad():
        n = cols.install(m)
        assert (n == 0) if change == "env" else (cols.REC not in m.to_k.__dict__)
        assert cols.group_of((m.to_q, m.to_k, m.to_v)) is None
        if change == "float":
            got = _separate(m, x, ("to_q",))
            assert _err(got, _exact(m, x, ("style",), parts = ("to_q",))) < 0.004


def test_a_strong_adapter_takes_more_columns_and_does_not_saturate():
    m, x = _attn(rank = 8, size = 0.02), _x()
    with torch.no_grad():
        assert cols.install(m) == 3
        group = cols.group_of((m.to_q, m.to_k, m.to_v))
        assert group.copies > 1
        codes, _xs = _quant(x[0])
        assert int(cols.widen(codes, group)[:, K:].abs().max()) < 127


@pytest.mark.parametrize("kind", ["Flux3ModeTransformerBlock", "Flux3SingleTransformerBlock"])
@pytest.mark.parametrize("could_merge", [True, False])
def test_the_step_kernels_run_on_the_widened_weights(monkeypatch, kind, could_merge):
    """With the columns a FLUX.3 block keeps its fused start, Q / K / V and SwiGLU kernels while the LoRA is on."""
    from core.inference import diffusion_int8_attention as i8a

    lin = lambda i, o: torch.nn.Linear(i, o, bias = False)  # noqa: E731

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LayerNorm(step.DIM, elementwise_affine = False, eps = 1e-6)
            self.attn, self.ff = torch.nn.Module(), torch.nn.Module()
            for name in ("to_q", "to_k", "to_v"):
                setattr(self.attn, name, lin(step.DIM, step.DIM))
            self.attn.to_out = torch.nn.ModuleList([lin(step.DIM, step.DIM)])
            self.attn.norm_q, self.attn.norm_k = (torch.nn.RMSNorm(128, eps = 1e-6) for _ in "qk")
            self.attn.heads = step.DIM // step.HEAD
            self.attn.processor = types.SimpleNamespace(
                _unsloth_route = lambda tokens, device = None: ("int8", True),
                _unsloth_int8_sinks = False,
            )
            self.ff.linear_in, self.ff.linear_out = lin(step.DIM, 512), lin(256, step.DIM)

    from peft import LoraConfig, inject_adapter_in_model

    Block.__name__ = kind
    block = Block()
    targets = ["to_q", "to_k", "to_v", "to_out.0", "linear_in", "linear_out"]
    inject_adapter_in_model(LoraConfig(r = 32, lora_alpha = 32, target_modules = targets), block, "style")
    for layer in [x for x in block.modules() if isinstance(x.__dict__.get("scaling"), dict)]:
        layer.lora_A.to(BF)
        layer.lora_B.to(BF)
        layer.scaling["style"] = torch.tensor(STRENGTH)
        _swap(layer.base_layer)

    class Flux3Transformer2DModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = block

    model = Flux3Transformer2DModel()
    monkeypatch.setattr(step, "levers", lambda _i: step.LEVERS)
    monkeypatch.setattr(step, "_check", lambda *_a: True)
    monkeypatch.setattr(step, "_card", lambda _x: True)
    parts = (block.attn.to_q, block.attn.to_k, block.attn.to_v)
    with torch.no_grad():
        block.attn.__dict__[fused._QKV_ATTR] = (
            *parts,
            gemm.merge_payloads([p.base_layer for p in parts]),
        )
        assert step.install(model) == 1
        if (
            not could_merge
        ):  # a first start: a race that waits for the first image held this block's weights
            block.attn.__dict__.pop(fused._QKV_ATTR)
            block.__dict__.pop(step.REC_QKV)
            block.__dict__[step.REC] = ("pre", "gate")
            other = torch.nn.Module()
            other.__dict__[step.REC] = step.LEVERS
            monkeypatch.setattr(
                step, "_layers", lambda b, real = step._layers: real(b) if b is block else (b,)
            )
            model.other = other
        assert cols.install(model) == 6
        assert len(block.attn.to_q.__dict__[cols.REC].layers) == 4
        assert block.attn.to_q.__dict__[cols.REC].merged is not None
        assert block.__dict__[step.REC] == step.LEVERS
        assert block.__dict__[step.REC_QKV][1].numel() == 3 * step.DIM
        seen = {}

        def pre(c, x, *_a):
            rows = x.shape[0] + (0 if c is None else c.shape[0])
            return torch.zeros(rows, step.DIM, dtype = torch.int8), torch.ones(rows)

        def qkv(codes, _xs, w, *_a):
            seen["qkv"] = (tuple(codes.shape), tuple(w.shape), w.is_contiguous())
            return torch.zeros(codes.shape[0], 3 * step.DIM, dtype = BF)

        def gate(codes, _xs, w, *_a):
            seen["gate"] = (tuple(codes.shape), tuple(w.shape), w.is_contiguous())
            return torch.zeros(codes.shape[0], 256, dtype = BF)

        monkeypatch.setattr(step, "_PRE_OP", pre)
        monkeypatch.setattr(step, "_QKV_OP", qkv)
        monkeypatch.setattr(step, "_GATE_OP", gate)
        monkeypatch.setattr(i8a, "int8_attention_call", lambda q, *_a: q)
        x, ctx = (torch.zeros(1, n, step.DIM, dtype = BF) for n in (12, 5))
        mod = torch.zeros(1, 1, 3 * step.DIM, dtype = BF)
        for off in (False, True):
            for layer in [
                x_ for x_ in block.modules() if isinstance(x_.__dict__.get("scaling"), dict)
            ]:
                layer.__dict__["_disable_adapters"] = off
            text = () if "Mode" in kind else (ctx, mod)
            args = (text[0], x, text[1]) if text else (None, x, None)
            assert step.run(block, *args, mod, (None, None)) is not None
            wide, rows = step.DIM + 128, 17 if text else 12
            assert seen == {
                "qkv": ((rows, wide), (3 * step.DIM, wide), True),
                "gate": ((rows, wide), (512, wide), True),
            }
            seen.clear()


def test_a_strength_that_is_no_longer_a_tensor_leaves_the_columns():
    m, x = _attn(), _x()
    with torch.no_grad():
        cols.install(m)
        assert cols.forward(m.to_q, x) is not None
        m.to_q.scaling["style"] = 0.5
        assert cols.forward(m.to_q, x) is None
        assert cols.group_of((m.to_q, m.to_k, m.to_v)) is None


def test_a_copy_on_another_card_builds_its_own_columns():
    """The CFG copy: its records are dropped, its weights merge again and are widened on its own card."""
    import copy

    m, x = _attn(), _x()
    with torch.no_grad():
        cols.install(m)
        assert cols.is_replica_record(cols.REC, m.to_q.__dict__[cols.REC])
        replica = _attn()
        for t in ("to_q", "to_k", "to_v"):
            w = gemm.lora_base(getattr(replica, t)).weight
            w.qdata = copy.deepcopy(gemm.lora_base(getattr(m, t)).weight.qdata)
            assert not w.qdata.is_contiguous()
        cols.before_replica_rebuild(m, replica)
        assert all(
            gemm.lora_base(getattr(replica, t)).weight.qdata.is_contiguous()
            for t in ("to_q", "to_k", "to_v")
        )
        assert cols.rebuild_replica(m, replica) == 3
        assert replica.to_q.__dict__[cols.REC] is not m.to_q.__dict__[cols.REC]
        assert torch.equal(cols.forward(replica.to_q, x), cols.forward(m.to_q, x))
    assert cols.rebuild_replica(_attn(), _attn()) == 0
