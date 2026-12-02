# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""PrefixGrouper on LFM2 (attention + short convolution hybrid) must match unshared rows in fp64: a completion's
first convolution taps read its own prompt's tail, never another completion."""

import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

transformers = pytest.importorskip("transformers")
try:
    from transformers import Lfm2Config, Lfm2ForCausalLM
except Exception:  # pragma: no cover
    pytest.skip("transformers without LFM2", allow_module_level = True)

import unsloth  # noqa: F401
from unsloth.utils import prefix_grouper as pg
from unsloth.utils import prefix_grouper_hf as pghf
from unsloth.utils import prefix_grouper_kernel as pgk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
assert os.path.abspath(pghf.__file__).startswith(ROOT), pghf.__file__

if not pgk.TORCH_SUPPORTS_PREFIX_GROUPER:
    pytest.skip("flex attention PrefixGrouper needs torch >= 2.7", allow_module_level = True)

DEVICE = torch.device("cpu")
VOCAB = 128
LAYERS = ("conv", "conv", "full_attention", "conv", "full_attention", "conv")


def _config():
    config = Lfm2Config(
        vocab_size = VOCAB,
        hidden_size = 64,
        intermediate_size = 96,
        num_hidden_layers = len(LAYERS),
        layer_types = list(LAYERS),
        num_attention_heads = 4,
        num_key_value_heads = 2,
        conv_L_cache = 3,
        conv_bias = True,
        max_position_embeddings = 512,
        tie_word_embeddings = False,
    )
    config._attn_implementation = "sdpa"
    return config


def _model(seed = 0, std = 0.2):
    torch.manual_seed(seed)
    model = Lfm2ForCausalLM(_config()).eval().to(DEVICE, torch.float64)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1 or p.numel() > 1:
                torch.nn.init.normal_(p, std = std)
    return model


def _groups(seed = 1, spec = ((40, (7, 12, 5)), (14, (9, 3, 30)))):
    g = torch.Generator().manual_seed(seed)
    out = []
    for P, Rs in spec:
        prompt = torch.randint(1, VOCAB, (P,), generator = g)
        out.append((prompt, [torch.randint(1, VOCAB, (r,), generator = g) for r in Rs]))
    return out


def _row_logps(model, prompt, comp):
    ids = torch.cat([prompt, comp]).unsqueeze(0).to(DEVICE)
    logits = model(input_ids = ids, use_cache = False).logits
    P = prompt.numel()
    lp = torch.log_softmax(logits[0, P - 1 : -1].to(torch.float64), dim = -1)
    return lp.gather(-1, comp.to(DEVICE).unsqueeze(-1)).squeeze(-1)


def _pg_logps(model, groups):
    specs = [(p.numel(), [c.numel() for c in cs]) for p, cs in groups]
    seg, meta = pgk.build_seg_info_multigroup(specs, DEVICE)
    flat, pos = [], []
    for p, cs in groups:
        flat.append(p)
        pos.append(torch.arange(p.numel()))
        for c in cs:
            flat.append(c)
            pos.append(torch.arange(p.numel(), p.numel() + c.numel()))
    logits = model(
        input_ids = torch.cat(flat).unsqueeze(0),
        position_ids = torch.cat(pos).unsqueeze(0),
        prefix_seg_info = seg,
        use_cache = False,
    ).logits
    lp_all = torch.log_softmax(logits[0].to(torch.float64), dim = -1)
    out = []
    for (p, cs), gm in zip(groups, meta):
        rows = []
        for c, (s, e) in zip(cs, gm["suffix_slices"]):
            pred = torch.tensor([gm["prefix_last_index"]] + list(range(s, e - 1)))
            rows.append(lp_all[pred].gather(-1, c.unsqueeze(-1)).squeeze(-1))
        out.append(rows)
    return out


def _dense_reference_kernel(groups):
    labels = []
    for gi, (p, cs) in enumerate(groups):
        labels += [(gi, -1)] * p.numel()
        for si, c in enumerate(cs):
            labels += [(gi, si)] * c.numel()
    T = len(labels)
    allow = torch.zeros(T, T, dtype = torch.bool)
    for qi, (gq, sq) in enumerate(labels):
        for ki in range(qi + 1):
            gk, sk = labels[ki]
            allow[qi, ki] = gq == gk and (sk == -1 or sk == sq)
    calls = []

    def kernel(
        Q,
        K,
        V,
        seg,
        scale = None,
        block_mask = None,
        compiled = True,
    ):
        calls.append(1)
        q, k, v = (x.transpose(1, 2) for x in (Q, K, V))
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask = allow, scale = scale, enable_gqa = q.shape[1] != k.shape[1]
        )
        return out.transpose(1, 2).contiguous()

    return kernel, calls


@pytest.fixture
def exact_ops(monkeypatch):
    monkeypatch.setenv(pghf.LFM2_ENV, "1")
    monkeypatch.setattr(pgk, "_COMPILE_CHECK_ON", False)
    # RMSNorm and rotary tables upcast to fp32; keep them fp64 or both arms round to fp32.
    to_float, to = torch.Tensor.float, torch.Tensor.to

    def as_fp64(self, *args, **kwargs):
        return to_float(self) if self.is_complex() else to(self, torch.float64)

    def keep_fp64(self, *args, **kwargs):
        target = kwargs.get("dtype", args[0] if args and isinstance(args[0], torch.dtype) else None)
        if target is torch.float32 and self.dtype == torch.float64:
            return self
        return to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "float", as_fp64)
    monkeypatch.setattr(torch.Tensor, "to", keep_fp64)
    yield monkeypatch


def _lora(model, targets = ("q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3")):
    from peft import LoraConfig, get_peft_model

    peft_model = get_peft_model(
        model, LoraConfig(r = 4, lora_alpha = 8, target_modules = list(targets), lora_dropout = 0.0)
    )
    with torch.no_grad():
        for name, p in peft_model.named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(p, std = 0.1)
    return peft_model


def _grads(model, fn):
    model.zero_grad(set_to_none = True)
    fn().backward()
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def _counts(model, groups, kernel_calls):
    before = pghf.SHORT_CONV_TREE_CALLS["count"]
    with torch.no_grad():
        _pg_logps(model, groups)
    return pghf.SHORT_CONV_TREE_CALLS["count"] - before, len(kernel_calls)


def test_opt_in_gate(monkeypatch):
    monkeypatch.delenv(pghf.LFM2_ENV, raising = False)
    assert pg.prefix_seg_info_applied(_model()) is False
    monkeypatch.setenv(pghf.LFM2_ENV, "1")
    assert pg.prefix_seg_info_applied(_model()) is True


def test_every_layer_routes_the_table(exact_ops):
    model = _model()
    assert pg.prefix_seg_info_applied(model) is True
    groups = _groups()
    kernel, calls = _dense_reference_kernel(groups)
    exact_ops.setattr(pgk, "flex_shared_prefix_attention", kernel)
    convs, attns = _counts(model, groups, calls)
    assert convs == LAYERS.count("conv") and attns == LAYERS.count("full_attention")
    # Without the table, the stock forward runs: no tree convolution.
    before = pghf.SHORT_CONV_TREE_CALLS["count"]
    with torch.no_grad():
        _row_logps(model, *(lambda g: (g[0], g[1][0]))(groups[0]))
    assert pghf.SHORT_CONV_TREE_CALLS["count"] == before


@pytest.mark.parametrize(
    "spec",
    [
        ((40, (7, 12, 5)), (14, (9, 3, 30))),
        ((1, (1, 2)), (2, (1, 1))),  # prompts and completions shorter than the convolution window
        ((65, (66, 1, 20)),),
    ],
)
def test_fp64_logps_and_lora_grads_match_unshared_rows(exact_ops, spec):
    model = _lora(_model())
    model.train()
    assert pg.prefix_seg_info_applied(model) is True
    groups = _groups(seed = 3, spec = spec)
    kernel, _ = _dense_reference_kernel(groups)
    exact_ops.setattr(pgk, "flex_shared_prefix_attention", kernel)
    g = torch.Generator().manual_seed(9)
    weights = [
        [torch.randn(c.numel(), generator = g, dtype = torch.float64) for c in cs] for _, cs in groups
    ]

    def pg_loss():
        return sum(
            (r * w).sum()
            for rs, ws in zip(_pg_logps(model, groups), weights)
            for r, w in zip(rs, ws)
        )

    def row_loss():
        return sum(
            (_row_logps(model, p, c) * w).sum()
            for (p, cs), ws in zip(groups, weights)
            for c, w in zip(cs, ws)
        )

    with torch.no_grad():
        worst_lp = max(
            float((r - _row_logps(model, p, c)).abs().max())
            for (p, cs), rows in zip(groups, _pg_logps(model, groups))
            for c, r in zip(cs, rows)
        )
    g_pg, g_row = _grads(model, pg_loss), _grads(model, row_loss)
    assert (
        set(g_pg) == set(g_row)
        and any("in_proj" in n for n in g_pg)
        and any("q_proj" in n for n in g_pg)
    )
    worst_grad = max(float((g_pg[n] - g_row[n]).norm() / (g_row[n].norm() + 1e-300)) for n in g_row)
    print(
        f"[pg-lfm2] fp64 max |PG - row| logp = {worst_lp:.3e}, LoRA grad max rel-L2 = {worst_grad:.3e}"
    )
    assert worst_lp < 1e-10 and worst_grad < 1e-10


def test_no_leak_across_completions(exact_ops):
    model = _model()
    assert pg.prefix_seg_info_applied(model) is True
    groups = _groups(seed = 5)
    kernel, _ = _dense_reference_kernel(groups)
    exact_ops.setattr(pgk, "flex_shared_prefix_attention", kernel)
    with torch.no_grad():
        base = _pg_logps(model, groups)
        p, cs = groups[0]
        cs2 = list(cs)
        cs2[0] = (cs[0] + 17) % (VOCAB - 1) + 1
        moved = _pg_logps(model, [(p, cs2)] + groups[1:])
    for idx in (1, 2):
        assert torch.equal(base[0][idx], moved[0][idx])
    for a, b in zip(base[1], moved[1]):
        assert torch.equal(a, b)
    assert not torch.allclose(base[0][0], moved[0][0], rtol = 0, atol = 1e-3)


def test_adapted_or_instance_bound_convolutions_stay_off(exact_ops):
    # A wrapped convolution (anything but a plain Conv1d, e.g. an adapter) is not applied by the tree path.
    class _Wrapped(torch.nn.Conv1d):
        pass

    model = _model()
    short = next(m for m in model.modules() if type(m).__name__ == "Lfm2ShortConv")
    old = short.conv
    short.conv = _Wrapped(
        old.in_channels, old.out_channels, old.kernel_size, groups = old.groups, padding = old.padding
    )
    assert pg.prefix_seg_info_applied(model) is False
    model = _model()
    conv = next(m for m in model.modules() if type(m).__name__ == "Lfm2ShortConv")
    conv.forward = conv.forward
    assert pg.prefix_seg_info_applied(model) is False


def test_a_layer_that_drops_the_table_raises(exact_ops):
    model = _model()
    assert pg.prefix_seg_info_applied(model) is True
    groups = _groups()
    kernel, _ = _dense_reference_kernel(groups)
    exact_ops.setattr(pgk, "flex_shared_prefix_attention", kernel)
    layer = next(
        m for m in model.modules() if any(type(c).__name__ == "Lfm2ShortConv" for c in m.children())
    )
    conv = layer.conv

    class _Skip(torch.nn.Module):
        def forward(
            self,
            hidden_states = None,
            **kwargs,
        ):
            return hidden_states

    layer.conv = _Skip()  # the layer no longer calls its short convolution
    layer.add_module("unused_conv", conv)
    with pytest.raises(RuntimeError, match = "did not run its short convolution"):
        with torch.no_grad():
            _pg_logps(model, groups)
