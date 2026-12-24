# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Qwen4's n-gram layer runs with autocast off. With LoRA on the int8 base its block compile was refused ("Global
autocast(cuda)_enabled state changed while dynamo tracing"), and every linear attention layer after it stayed eager."""

import importlib

import pytest
import torch
import unsloth  # noqa: F401

from unsloth.kernels import fast_lora as FL
from unsloth.kernels import int8_lora as IL
from unsloth.models import _block_compile as M
from unsloth.models import _dynamo_abandoned_contexts as contexts


@pytest.fixture
def compiled(monkeypatch):
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)  # CI sets it for the whole run
    if not contexts.close_abandoned_contexts():
        pytest.skip("this torch does not trace a backward twice")
    torch._dynamo.reset()
    monkeypatch.setitem(contexts.ABANDONED, "traces", 0)
    real = torch.compile
    # Unsloth lets a refused compile fall back to eager; here it has to show.
    with torch._dynamo.config.patch(suppress_errors = False):
        yield lambda fn: real(fn, backend = "aot_eager")


def _grads(function, leaves):
    for leaf in leaves:
        leaf.grad = None
    with torch.autocast("cpu", dtype = torch.bfloat16):
        out = function(*leaves)
    out.float().square().sum().backward()
    assert not torch.is_autocast_enabled("cpu")
    return [out.detach().clone()] + [leaf.grad.clone() for leaf in leaves]


def _same(got, want):
    assert len(got) == len(want)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol = 0, atol = 0)


class ReadsStride(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type = "cpu")
    def forward(ctx, x, w):
        ctx.save_for_backward(w)
        return x @ w

    @staticmethod
    @torch.amp.custom_bwd(device_type = "cpu")
    def backward(ctx, grad):
        (w,) = ctx.saved_tensors
        dx = grad @ w.t()
        return dx if dx.stride(-1) == 1 else dx.contiguous(), None


def test_a_backward_traced_twice_keeps_the_autocast_state(compiled):
    w = torch.randn(4, 4)

    def block(x):
        with torch.autocast("cpu", enabled = False):
            y = ReadsStride.apply(x, w).sin()
        return (y @ w) + 1

    x = torch.randn(4, 4, requires_grad = True)
    want = _grads(block, [x])
    _same(_grads(compiled(block), [x]), want)
    assert contexts.ABANDONED["traces"] >= 1  # the case under test did happen


class _Trace:
    """What the fix sees of Dynamo's translator: the list of contexts still to leave."""

    def __init__(self):
        self.output = self
        self.cleanup_hooks = []


@pytest.mark.parametrize(
    "torch_does", ["leaves the context", "leaves it and forgets the hook", "nothing"]
)
def test_the_fix_adds_nothing_when_torch_leaves_the_context_itself(torch_does):
    class GivenUp(Exception):
        pass

    left, tx, depth = [], _Trace(), [1]

    def leave():  # torch's own hooks do nothing the second time too
        if depth[0] == 1:
            depth[0] = 0
            left.append("autocast")

    def speculate(tx):
        tx.output.cleanup_hooks.append(leave)
        if torch_does != "nothing":
            leave()
        if torch_does == "leaves it and forgets the hook":
            tx.output.cleanup_hooks.pop()
        raise GivenUp

    outer = lambda: left.append("outer")
    tx.output.cleanup_hooks.append(outer)
    with pytest.raises(GivenUp):
        contexts._closing(speculate, GivenUp)(tx)
    assert left == ["autocast"]  # once, whoever did it
    assert tx.output.cleanup_hooks == [outer]  # contexts opened before the backward stay open


def test_the_fix_is_absent_where_torch_never_gives_up_a_trace(monkeypatch):
    exc = pytest.importorskip("torch._dynamo.exc")
    ops = pytest.importorskip("torch._dynamo.variables.higher_order_ops")
    monkeypatch.delattr(exc, "UnknownPropertiesDuringBackwardTrace", raising = False)
    before = getattr(ops, "speculate_subgraph", None)
    assert contexts.close_abandoned_contexts() is False
    assert getattr(ops, "speculate_subgraph", None) is before


def _torch_int8_kernels(monkeypatch):
    """The int8 GEMMs in plain torch, so that the traced LoRA backward runs without a GPU."""
    if IL.triton is None:
        pytest.skip("the int8 LoRA base needs Triton")
    rotation = lambda like: IL._hadamard_pm1(like.device, torch.float32) / IL.GROUP**0.5

    def codes(x):
        scale = x.abs().amax(1).clamp_min(1e-30) / 127.0
        return torch.round(x / scale[:, None]).clamp(-127, 127).to(torch.int8), scale

    @torch.autocast("cpu", enabled = False)
    def rotate(x):
        return (x.float().reshape(-1, IL.GROUP) @ rotation(x)).view(x.shape)

    exact = torch.autocast(
        "cpu", enabled = False
    )  # autocast does not reach the Triton kernels either

    @exact
    def forward(xq, xs, wq, ws, XA, Bt, alpha, dtype):
        base = xs[:, None] * (xq.float() @ wq.float().t()) * ws
        return (base + alpha * (XA.float() @ Bt.float())).to(dtype)

    @exact
    def dgrad(
        dyq,
        dys,
        wqt,
        delta,
        dtype,
        lora = None,
    ):
        rows = dys[:, None] * (dyq.float() @ wqt.float().t())
        out = (rows.reshape(-1, IL.GROUP) @ rotation(rows).t()).view(rows.shape)
        if lora is not None:
            left, right, alpha = lora
            out = out + alpha * (left.float() @ right.float())
        return (out if delta is None else out + delta.float()).to(dtype)

    arch = IL._Arch((False, IL._DGRAD_TILE, True, True, False))
    monkeypatch.setattr(IL, "_arch", lambda device: arch)
    monkeypatch.setattr(IL, "_ROCM", False)
    monkeypatch.setattr(IL, "_SHARE_XQ", False)
    monkeypatch.setattr(IL, "_warm_activation_consts", lambda *args: None, raising = False)
    monkeypatch.setattr(IL, "quantize_rotated_rows", lambda x: codes(rotate(x)))
    monkeypatch.setattr(IL, "quantize_rows_scaled", lambda x, scale: codes(x.float() * scale))
    monkeypatch.setattr(IL, "_mm_lora", forward)
    monkeypatch.setattr(IL, "_dgrad_mm", dgrad)
    monkeypatch.setattr(IL._fp8, "fp8_transpose", lambda w: w.t().contiguous())


@pytest.mark.skipif(not FL.TRACE_LORA_FUNCTIONS, reason = "older torch runs LoRA functions eagerly")
@pytest.mark.parametrize("autocast_off", [True, False])
def test_int8_lora_backward_is_traced_once(monkeypatch, compiled, autocast_off):
    _torch_int8_kernels(monkeypatch)
    torch.manual_seed(0)
    size, rank = 2 * IL.GROUP, 8
    weight = torch.nn.Parameter(torch.randn(size, size, dtype = torch.bfloat16), False)
    state = IL.Int8LoRABaseState(weight)
    A = torch.nn.Parameter(torch.randn(rank, size) * 0.1)
    B = torch.nn.Parameter(torch.randn(size, rank) * 0.1)
    used, kernel = [], IL._dgrad_mm
    monkeypatch.setattr(
        IL,
        "_dgrad_mm",
        lambda *a, lora = None: (used.append(lora is not None), kernel(*a, lora = lora))[1],
    )

    def block(x):
        with torch.autocast("cpu", enabled = not autocast_off, dtype = torch.bfloat16):
            y = FL._apply(FL.LoRA_W, x.to(torch.bfloat16), weight, state, A, B, 2.0)
        return y.float() + 1

    x = torch.randn(1, 2 * IL._MIN_ROWS, size, requires_grad = True)
    eager = _grads(lambda x, A, B: block(x), [x, A, B])
    assert used == [True]  # the int8 input gradient ran, with the LoRA term inside
    _same(_grads(lambda x, A, B: compiled(block)(x), [x, A, B]), eager)
    assert used == [True, True]
    assert contexts.ABANDONED["traces"] == 0


class Int8LoRALinear(torch.nn.Module):
    """A projection as LoRA training runs it on the int8 base."""

    def __init__(self, linear):
        super().__init__()
        self.weight = torch.nn.Parameter(linear.weight.detach().to(torch.bfloat16), False)
        self.state = IL.Int8LoRABaseState(self.weight)
        out, into = linear.weight.shape
        self.A = torch.nn.Parameter(torch.randn(8, into) * 0.1)
        self.B = torch.nn.Parameter(torch.randn(out, 8) * 0.1)

    def forward(self, x):
        return FL._apply(FL.LoRA_W, x, self.weight, self.state, self.A, self.B, 2.0)


NGRAM_LAYERS = {
    "Qwen4-35B-A3B": ("qwen4_moe", "Qwen4Moe"),
    "Qwen3.8-Flash-Next": ("qwen4_exp", "Qwen4Exp"),
}


@pytest.mark.skipif(not FL.TRACE_LORA_FUNCTIONS, reason = "older torch runs LoRA functions eagerly")
@pytest.mark.parametrize("model", NGRAM_LAYERS)
def test_the_real_ngram_layers_compile_on_the_int8_base(monkeypatch, compiled, model):
    """The families whose LoRA projections sit in a part that runs with autocast off."""
    family, prefix = NGRAM_LAYERS[model]
    path = f"transformers.models.{family}."
    modeling = pytest.importorskip(path + f"modeling_{family}")
    patches = pytest.importorskip("unsloth_zoo.temporary_patches.qwen4_exp")
    if not hasattr(modeling, f"{prefix}TextPLELayer"):
        pytest.skip("this Transformers has no n-gram layer here")
    patches._patch_qwen4_family(modeling, prefix)
    _torch_int8_kernels(monkeypatch)
    config = getattr(
        importlib.import_module(path + f"configuration_{family}"), f"{prefix}TextConfig"
    )(
        vocab_size = 100,
        hidden_size = IL.GROUP,
        hc_count = 2,
        num_attention_heads = 4,
        num_hidden_layers = 1,
        layer_types = ["linear_attention"],
        ple_layer_ids = [1],
        ple_embed_dim = 2 * IL.GROUP,
        ngram_size = 3,
        heads_per_ngram = 8,
        ngram_vocab_size_base = 50,
        make_ngram_vocab_size_divisible_by = 8,
        eos_token_id = 0,
    )
    torch.manual_seed(0)
    layer = getattr(modeling, f"{prefix}TextPLELayer")(config, 0, 0).to(torch.bfloat16)
    assert layer.forward.__func__ is patches.qwen4_exp_ple_layer_forward
    layer.requires_grad_(False)
    layer.key_proj, layer.value_proj = (
        Int8LoRALinear(layer.key_proj),
        Int8LoRALinear(layer.value_proj),
    )
    ids = torch.randint(1, 100, (1, 2 * IL._MIN_ROWS))
    x = torch.randn(1, ids.shape[1], 2 * IL.GROUP, dtype = torch.bfloat16)
    x.requires_grad_(True)
    used, kernel = [], IL._mm_lora
    monkeypatch.setattr(IL, "_mm_lora", lambda *a: (used.append(1), kernel(*a))[1])
    weight = torch.randn(2 * IL.GROUP, 2 * IL.GROUP)

    def block(x):
        return (x + layer(x, ids, None)) @ weight  # the matmul after it needs autocast back on

    leaves = [x] + [p for p in layer.parameters() if p.requires_grad]
    run = lambda fn: _grads(lambda x, *rest: fn(x), leaves)
    want = run(block)
    assert len(used) == 2 and want[0].dtype == torch.bfloat16  # both projections on the int8 base
    _same(run(compiled(block)), want)
    assert contexts.ABANDONED["traces"] == 0


def test_deepseek_v41_is_never_block_compiled():
    """Its fp32 projections run with autocast off too, but hold no LoRA, and the layer is not compiled as a whole."""
    from unsloth.models.deepseek_v41 import modeling
    assert modeling.DeepseekV41DecoderLayer.__name__ in M._SKIP


class Attention(torch.nn.Module):
    def forward(self, x):
        return x


class LinearAttentionLayer(torch.nn.Module):
    def __init__(
        self,
        extra = None,
        attention = "linear_attn",
    ):
        super().__init__()
        self.proj = torch.nn.Linear(8, 8)
        setattr(self, attention, Attention())
        self.extra = extra

    def forward(self, hidden_states, **kwargs):
        if self.extra is not None:
            hidden_states = self.extra(hidden_states)
        return hidden_states + self.proj(hidden_states)


@pytest.fixture
def attempts(monkeypatch):
    """Every block that is compiled; one with an extra part fails."""
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)
    tried = []

    def fake_compile(fn, **kwargs):
        def region(self, *args, **kw):
            tried.append((self, M._IN_BLOCK[0]))
            if self.extra is not None:
                raise RuntimeError("refused")
            return fn(self, *args, **kw)

        return region

    monkeypatch.setattr(torch, "compile", fake_compile)
    return tried


def test_one_failing_layer_leaves_the_others_compiled(attempts, capsys):
    cls = LinearAttentionLayer
    original = cls.forward
    try:
        M._wrap(cls, {})
        first, ngram, later = cls(), cls(extra = torch.nn.Linear(8, 8)), cls()
        x = torch.randn(2, 4, 8, requires_grad = True)
        for layer in (first, ngram, later):
            layer.train()(x).sum().backward()
        assert first._unsloth_block_mode == later._unsloth_block_mode == M._FULL
        assert ngram._unsloth_block_mode == M._OFF
        # No attention module: a second compile with flex_attention outside could not differ.
        assert [mode for layer, mode in attempts if layer is ngram] == [M._FULL]
        assert "retrying with flex_attention" not in capsys.readouterr().out
    finally:
        cls.forward = original


def test_a_layer_with_attention_still_retries_with_flex_outside(attempts):
    cls = LinearAttentionLayer
    original = cls.forward
    try:
        M._wrap(cls, {})
        layer = cls(extra = torch.nn.Linear(8, 8), attention = "self_attn").train()
        layer(torch.randn(2, 4, 8, requires_grad = True)).sum().backward()
        assert [mode for _, mode in attempts] == [M._FULL, M._SPLIT]
    finally:
        cls.forward = original


@pytest.mark.parametrize("attention, tries", [("linear_attn", 1), ("self_attn", 2)])
def test_a_failing_kind_is_tried_once_however_many_layers_it_has(attempts, attention, tries):
    cls = LinearAttentionLayer
    original = cls.forward
    try:
        M._wrap(cls, {})
        extra = lambda i: torch.nn.Linear(8, 8) if i % 2 else None
        layers = [cls(extra = extra(i), attention = attention).train() for i in range(8)]
        x = torch.randn(2, 4, 8, requires_grad = True)
        for step in range(3):
            y = x
            for layer in layers:
                y = layer(y)
            y.sum().backward()
        failed = [layer for layer, _ in attempts if layer.extra is not None]
        assert failed == layers[1:2] * tries  # the first of its kind only, in the first step only
        assert [layer._unsloth_block_mode for layer in layers] == [M._FULL, M._OFF] * 4
    finally:
        cls.forward = original


def test_layers_with_the_same_parts_are_one_kind():
    plain, other = LinearAttentionLayer(), LinearAttentionLayer()
    other._modules["extra"] = None  # registered, but absent
    assert M._layer_kind(plain) == M._layer_kind(other)
    assert M._layer_kind(plain) != M._layer_kind(LinearAttentionLayer(extra = Attention()))
