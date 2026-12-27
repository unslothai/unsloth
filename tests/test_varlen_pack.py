# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1] / "unsloth"


def _load():
    pkg = "_varlen_test_pkg"
    if pkg not in sys.modules:
        root = types.ModuleType(pkg)
        root.__path__ = [str(_ROOT)]
        sys.modules[pkg] = root
        for sub in ("utils", "models"):
            m = types.ModuleType(f"{pkg}.{sub}")
            m.__path__ = [str(_ROOT / sub)]
            sys.modules[f"{pkg}.{sub}"] = m
    out = []
    for name in ("varlen_pack", "dpo_prefix_share"):
        full = f"{pkg}.models.{name}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(full, _ROOT / "models" / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[full] = module
            spec.loader.exec_module(module)
        out.append(sys.modules[full])
    return out


vp, dps = _load()

V, D, H, LAYERS = 64, 16, 2, 2
HD = D // H
PAD = 0


def _params(seed = 0):
    g = torch.Generator().manual_seed(seed)

    def p(*shape, scale = 0.3):
        return (torch.randn(*shape, generator = g, dtype = torch.float64) * scale).requires_grad_(True)

    params = {"emb": p(V, D, scale = 1.0), "out": p(D, V)}
    for i in range(LAYERS):
        for name in ("q", "k", "v", "o"):
            params[f"{name}{i}"] = p(D, D)
        params[f"up{i}"] = p(D, 2 * D)
        params[f"down{i}"] = p(2 * D, D)
    return params


def _rope(x, pos):
    half = HD // 2
    freq = 1.0 / (10000 ** (torch.arange(half, dtype = torch.float64) / half))
    ang = pos.to(torch.float64)[:, None] * freq[None, :]
    cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim = -1)


def _stack(params, ids, pos, mask):
    h = params["emb"][ids]
    for i in range(LAYERS):
        T = h.shape[0]
        q = _rope((h @ params[f"q{i}"]).view(T, H, HD), pos)
        k = _rope((h @ params[f"k{i}"]).view(T, H, HD), pos)
        v = (h @ params[f"v{i}"]).view(T, H, HD)
        s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(HD)
        s = s.masked_fill(~mask[None], float("-inf"))
        a = torch.softmax(s, dim = -1).nan_to_num(0.0)
        h = h + torch.einsum("hqk,khd->qhd", a, v).reshape(T, D) @ params[f"o{i}"]
        h = h + torch.tanh(h @ params[f"up{i}"]) @ params[f"down{i}"]
    return h


def _padded_hidden(params, input_ids, attention_mask):
    rows, L = input_ids.shape
    out = []
    for r in range(rows):
        keep = attention_mask[r].bool()
        mask = torch.ones(L, L, dtype = torch.bool).tril() & keep[None, :] & keep[:, None]
        mask = mask | torch.eye(L, dtype = torch.bool)
        out.append(_stack(params, input_ids[r], torch.arange(L), mask))
    return torch.stack(out)


def _block_mask(lengths, leak = False):
    T = int(sum(lengths))
    seg = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
    causal = torch.ones(T, T, dtype = torch.bool).tril()
    return causal if leak else causal & (seg[:, None] == seg[None, :])


def _packed_hidden(
    params,
    layout,
    leak = False,
    shift_boundary = False,
):
    lengths = layout.lengths.tolist()
    if shift_boundary:
        lengths[0] += 1
        lengths[1] -= 1
    pos = layout.position_ids[0]
    h = _stack(params, layout.flat_ids[0], pos, _block_mask(lengths, leak))
    return vp.gather_back(h.unsqueeze(0), layout)


def _seq_logps(params, hidden, input_ids, score_mask):
    logits = hidden[:, :-1] @ params["out"]
    logps = torch.log_softmax(logits, dim = -1).gather(-1, input_ids[:, 1:, None]).squeeze(-1)
    return (logps * score_mask[:, 1:]).sum(-1)


def _batch(
    lengths,
    L,
    left = False,
    seed = 0,
):
    g = torch.Generator().manual_seed(seed)
    ids = torch.full((len(lengths), L), PAD, dtype = torch.long)
    am = torch.zeros(len(lengths), L, dtype = torch.long)
    for r, n in enumerate(lengths):
        cols = slice(L - n, L) if left else slice(0, n)
        ids[r, cols] = torch.randint(1, V, (n,), generator = g)
        am[r, cols] = 1
    return ids, am


_CASES = [
    ("right", [9, 4, 12, 6], 12, False),
    ("left", [9, 4, 12, 6], 12, True),
    ("one_full_row", [16, 3], 16, False),
    ("many_short", [2, 3, 2, 5, 2, 7], 11, False),
]


@pytest.mark.parametrize("name, lengths, L, left", _CASES)
def test_packed_forward_matches_padded(name, lengths, L, left):
    ids, am = _batch(lengths, L, left)
    layout = vp.build_varlen_layout(ids, am)
    assert layout is not None and layout.flat_ids.shape == (1, sum(lengths))
    assert layout.lengths.tolist() == lengths
    keep = am.bool()
    params = _params()
    want = _padded_hidden(params, ids, am)
    got = _packed_hidden(params, layout)
    torch.testing.assert_close(got[keep], want[keep], rtol = 1e-10, atol = 1e-12)
    assert torch.isfinite(got).all()

    score = torch.zeros_like(am)
    score[:, 1:] = am[:, 1:] * am[:, :-1]
    lp_want = _seq_logps(params, want, ids, score)
    g_want = torch.autograd.grad(lp_want.sum() * 0.7 + lp_want[0], list(params.values()))
    lp_got = _seq_logps(params, got, ids, score)
    g_got = torch.autograd.grad(lp_got.sum() * 0.7 + lp_got[0], list(params.values()))
    torch.testing.assert_close(lp_got, lp_want, rtol = 1e-10, atol = 1e-12)
    for a, b in zip(g_got, g_want):
        torch.testing.assert_close(a, b, rtol = 1e-9, atol = 1e-11)


def _swapped_gather(layout):
    g = layout.gather.clone().view(layout.rows, layout.L)
    g[[0, 1]] = g[[1, 0]]
    layout.gather = g.reshape(-1)
    return layout


@pytest.mark.parametrize("fault", ["leak", "boundary", "gather"])
def test_fault_injection_is_caught(fault):
    ids, am = _batch([9, 4, 12, 6], 12)
    layout = vp.build_varlen_layout(ids, am)
    params = _params()
    want = _padded_hidden(params, ids, am)
    if fault == "gather":
        layout = _swapped_gather(layout)
    got = _packed_hidden(params, layout, leak = fault == "leak", shift_boundary = fault == "boundary")
    keep = am.bool()
    assert not torch.allclose(got[keep], want[keep], rtol = 1e-6, atol = 1e-8)


def test_declines():
    ids, am = _batch([5, 3], 8)
    assert vp.build_varlen_layout(ids, am) is not None
    hole = am.clone()
    hole[0, 2] = 0
    assert vp.build_varlen_layout(ids, hole) is None
    empty = am.clone()
    empty[1] = 0
    assert vp.build_varlen_layout(ids, empty) is None
    assert vp.build_varlen_layout(ids[:1], am[:1]) is None
    full = torch.ones_like(am)
    assert vp.build_varlen_layout(ids, full).flat_ids.shape[1] == ids.numel()
    assert vp.build_varlen_layout(ids.float(), am) is None
    assert vp.build_varlen_layout(ids, am, max_row_length = 4) is None
    assert vp.build_varlen_layout(ids, am[:, :4]) is None


def test_pad_columns_read_the_rows_last_token():
    ids, am = _batch([3, 5], 6, left = False)
    layout = vp.build_varlen_layout(ids, am)
    assert layout.gather.view(2, 6).tolist() == [[0, 1, 2, 2, 2, 2], [3, 4, 5, 6, 7, 7]]
    assert layout.position_ids[0].tolist() == [0, 1, 2, 0, 1, 2, 3, 4]
    ids, am = _batch([3, 5], 6, left = True)
    layout = vp.build_varlen_layout(ids, am)
    assert layout.gather.view(2, 6).tolist() == [[0, 0, 0, 0, 1, 2], [3, 3, 4, 5, 6, 7]]


class _Backbone(torch.nn.Module):
    def __init__(
        self,
        ignore_packing = False,
        rounding = 0.0,
        faint_leak = 0.0,
    ):
        super().__init__()
        self.params = _params()
        self.rounding, self.faint_leak = rounding, faint_leak
        self.embed_tokens = torch.nn.Embedding(V, D)
        self.layers = torch.nn.ModuleList()
        self.ignore_packing = ignore_packing
        self.calls = []

    def forward(
        self,
        *,
        input_ids,
        attention_mask = None,
        position_ids = None,
        packed_seq_lengths = None,
        prefix_seg_info = None,
        use_cache = None,
        logits_to_keep = 0,
    ):
        self.calls.append("packed" if packed_seq_lengths is not None else "padded")
        if packed_seq_lengths is None:
            return (_padded_hidden(self.params, input_ids, attention_mask),)
        lengths = packed_seq_lengths.tolist()
        pos = position_ids[0] if position_ids is not None else torch.arange(input_ids.shape[1])
        mask = _block_mask(lengths, leak = self.ignore_packing)
        hidden = _stack(self.params, input_ids[0], pos, mask)
        # One token of the last text: off by a fixed amount, as from another kernel, or by what the first text says.
        hidden[sum(lengths) - 1] *= 1 + self.rounding
        hidden[sum(lengths) - 1] += self.faint_leak * hidden[: lengths[0]].mean(dim = 0)
        return (hidden.unsqueeze(0),)


class _CausalLM(torch.nn.Module):
    base_model_prefix = "model"

    def __init__(
        self,
        ignore_packing = False,
        **fault,
    ):
        super().__init__()
        self.model = _Backbone(ignore_packing, **fault)
        self.config = types.SimpleNamespace()

    def get_input_embeddings(self):
        return self.model.embed_tokens


def _hook(lm, pair_share = False):
    backbone = lm.model
    setattr(backbone, dps._STATE, dps._HookState(lm, pair_share = pair_share, varlen = True))
    handles = (
        backbone.register_forward_pre_hook(dps._pre_hook, with_kwargs = True),
        backbone.register_forward_hook(dps._post_hook, with_kwargs = True),
    )
    return backbone, handles


@pytest.mark.parametrize("left", [False, True])
def test_hooks_pack_verify_and_match(monkeypatch, left):
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_VERIFY", "1")
    lm = _CausalLM().eval()
    backbone, _ = _hook(lm)
    ids, am = _batch([9, 4, 12, 6], 12, left)
    engaged = vp.ENGAGED_COUNT
    with torch.no_grad():
        got = backbone(input_ids = ids, attention_mask = am)[0]
        got2 = backbone(input_ids = ids, attention_mask = am)[0]
    assert backbone.calls == ["packed", "padded", "packed"]
    assert vp.ENGAGED_COUNT == engaged + 2
    assert vp.LAST_VERIFY["max_rel"] < 1e-10
    assert getattr(backbone, vp._VERIFIED, False) and not getattr(backbone, vp._UNSAFE, False)
    want = _padded_hidden(lm.model.params, ids, am)
    keep = am.bool()
    torch.testing.assert_close(got[keep], want[keep], rtol = 1e-10, atol = 1e-12)
    torch.testing.assert_close(got2, got, rtol = 0, atol = 0)


def test_backbone_that_ignores_packing_is_turned_off(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_VERIFY", "1")
    lm = _CausalLM(ignore_packing = True).eval()
    backbone, _ = _hook(lm)
    ids, am = _batch([9, 4, 12, 6], 12)
    with torch.no_grad():
        got = backbone(input_ids = ids, attention_mask = am)[0]
        backbone(input_ids = ids, attention_mask = am)
    assert getattr(backbone, vp._UNSAFE, False)
    assert backbone.calls == ["packed", "padded", "padded", "padded"]
    want = _padded_hidden(lm.model.params, ids, am)
    keep = am.bool()
    torch.testing.assert_close(got[keep], want[keep], rtol = 0, atol = 0)


def _checked(**fault):
    lm = _CausalLM(**fault).train()
    backbone, _ = _hook(lm)
    ids, am = _batch([9, 4, 12, 6], 12)
    backbone(input_ids = ids, attention_mask = am)
    return backbone, vp.LAST_VERIFY


def test_one_rounded_token_does_not_turn_packing_off(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_VERIFY", "1")
    backbone, seen = _checked(rounding = 0.6)
    assert seen["max_rel"] > dps._VERIFY_MAX_TOL and seen["mean_rel"] < dps._VERIFY_MEAN_TOL
    assert getattr(backbone, vp._VERIFIED, False) and not getattr(backbone, vp._UNSAFE, False)
    assert seen["other_texts_move"] is False
    # The check, then the same row again with another first text.
    assert backbone.calls == ["packed", "padded", "packed", "packed"]


def test_one_token_that_reads_another_text_turns_packing_off(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_VERIFY", "1")
    size = 1.0
    while True:  # as far off as above: too much for one token, too little for the average
        backbone, seen = _checked(faint_leak = size)
        if seen["max_rel"] > dps._VERIFY_MAX_TOL:
            break
        size *= 1.5
    assert seen["mean_rel"] < dps._VERIFY_MEAN_TOL
    assert seen["other_texts_move"] is True
    assert getattr(backbone, vp._UNSAFE, False) and not getattr(backbone, vp._VERIFIED, False)


def test_first_call_check_ignores_dropout(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_VERIFY", "1")
    lm = _CausalLM().train()
    lm.model.drop = torch.nn.Dropout(0.5)
    lm.model.register_forward_hook(lambda m, args, out: (m.drop(out[0]),))
    backbone, _ = _hook(lm)
    ids, am = _batch([9, 4, 12, 6], 12)
    with torch.no_grad():
        got = backbone(input_ids = ids, attention_mask = am)[0]
    assert backbone.calls == ["packed", "padded", "packed"]
    assert getattr(backbone, vp._VERIFIED, False) and not getattr(backbone, vp._UNSAFE, False)
    assert vp.LAST_VERIFY["max_rel"] < 1e-10
    assert backbone.drop.training and (got == 0).any()


def test_hooks_train_grads_match_padded(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_VERIFY", "0")
    lm = _CausalLM().train()
    backbone, _ = _hook(lm)
    ids, am = _batch([7, 3, 10, 5], 10, seed = 3)
    score = am.clone()
    score[:, :2] = 0
    params = list(lm.model.params.values())
    lp = _seq_logps(lm.model.params, backbone(input_ids = ids, attention_mask = am)[0], ids, score)
    g_got = torch.autograd.grad(lp.sum(), params)
    assert backbone.calls == ["packed"]
    lp_want = _seq_logps(lm.model.params, _padded_hidden(lm.model.params, ids, am), ids, score)
    g_want = torch.autograd.grad(lp_want.sum(), params)
    torch.testing.assert_close(lp, lp_want, rtol = 1e-10, atol = 1e-12)
    for a, b in zip(g_got, g_want):
        torch.testing.assert_close(a, b, rtol = 1e-9, atol = 1e-11)


def test_pair_declined_batch_runs_packed(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_VERIFY", "0")
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_MIN_SAVED", "100000")
    lm = _CausalLM().eval()
    backbone, _ = _hook(lm, pair_share = True)
    ids, am = _batch([9, 4, 12, 6], 12)
    with torch.no_grad():
        backbone(input_ids = ids, attention_mask = am)
    assert backbone.calls == ["packed"]


def test_neftune_and_padded_kwargs_stay_padded(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_VERIFY", "0")
    lm = _CausalLM().train()
    backbone, _ = _hook(lm)
    ids, am = _batch([9, 4, 12, 6], 12)
    lm.model.embed_tokens.neftune_noise_alpha = 5.0
    with torch.no_grad():
        backbone(input_ids = ids, attention_mask = am)
    del lm.model.embed_tokens.neftune_noise_alpha
    with torch.no_grad():
        backbone(input_ids = ids, attention_mask = am, position_ids = torch.arange(12).expand(4, 12))
        backbone(input_ids = ids, attention_mask = am, use_cache = True)
        backbone(input_ids = ids, attention_mask = am)
    assert backbone.calls == ["padded", "padded", "padded", "packed"]


def test_kill_switch_and_scope(monkeypatch):
    monkeypatch.setenv("UNSLOTH_PREFERENCE_ROWS_ALONE", "0")
    lm = _CausalLM().eval()
    trainer = types.SimpleNamespace(model = lm, ref_model = None, args = None)
    monkeypatch.setattr(vp, "varlen_model_eligible", lambda *a, **k: True)
    monkeypatch.setattr(dps, "_cp_active", lambda: False)
    with dps.varlen_scope(trainer):
        state = getattr(lm.model, dps._STATE)
        assert state.varlen and not state.pair_share
    assert getattr(lm.model, dps._STATE) is None
    assert not lm.model._forward_pre_hooks and not lm.model._forward_hooks
    monkeypatch.setenv("UNSLOTH_VARLEN_PACKING", "0")
    with dps.varlen_scope(trainer):
        assert getattr(lm.model, dps._STATE, None) is None


def test_varlen_model_eligible_needs_cuda_and_the_switch(monkeypatch):
    lm = _CausalLM()
    monkeypatch.setattr(vp, "_fast_backbone", lambda backbone: True)
    assert not vp.varlen_model_eligible(lm, lm.model, torch.device("cpu"))
    lm.config = types.SimpleNamespace(num_experts = 8)
    assert not vp.varlen_model_eligible(lm, lm.model, torch.device("cuda", 0))
    gemma2 = _CausalLM()
    gemma2.config = types.SimpleNamespace(attn_logit_softcapping = 50.0)
    assert not vp.varlen_model_eligible(gemma2, gemma2.model, torch.device("cuda", 0))
    granite = _CausalLM()
    granite.config = types.SimpleNamespace(attention_dropout = 0.1)
    assert not vp.varlen_model_eligible(granite, granite.model, torch.device("cuda", 0))
    lm2 = _CausalLM()
    assert vp.varlen_model_eligible(lm2, lm2.model, torch.device("cuda", 0))
    monkeypatch.setenv("UNSLOTH_VARLEN_PACKING", "0")
    assert not vp.varlen_model_eligible(lm2, lm2.model, torch.device("cuda", 0))


def test_wrap_varlen_trainer_scopes_kto_methods():
    seen = []

    class KTO:
        def compute_loss(
            self,
            model,
            inputs,
            return_outputs = False,
            num_items_in_batch = None,
        ):
            seen.append(model)
            return 1

        def compute_reference_log_probs(self, padded_batch):
            return 2

        def compute_ref_log_probs(self, model, inputs):
            return 3

    assert sorted(dps.wrap_varlen_trainer(KTO)) == [
        "compute_loss",
        "compute_ref_log_probs",
        "compute_reference_log_probs",
    ]
    first = KTO.compute_loss
    dps.wrap_varlen_trainer(KTO)
    assert KTO.compute_loss is first
    t = KTO()
    t.model = t.ref_model = None
    assert t.compute_loss("m", {}) == 1 and seen == ["m"]
    assert t.compute_reference_log_probs({}) == 2 and t.compute_ref_log_probs("m", {}) == 3


def test_wrap_varlen_trainer_on_trl_kto():
    trl = pytest.importorskip("trl")
    try:
        from trl import KTOTrainer
    except Exception:
        pytest.skip("this TRL has no KTOTrainer")
    Sub = type("UnslothKTOTrainer", (KTOTrainer,), {})
    wrapped = dps.wrap_varlen_trainer(Sub)
    assert "compute_loss" in wrapped
    assert any(name in wrapped for name in ("compute_ref_log_probs", "compute_reference_log_probs"))


def test_distillation_logits_to_keep_packs_but_never_shares(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_VERIFY", "0")
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_MIN_SAVED", "0")
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_TOKR", "1.0")
    for pair_share in (False, True):
        lm = _CausalLM().eval()
        backbone, _ = _hook(lm, pair_share = pair_share)
        ids, am = _batch([9, 4, 12, 6], 12, left = True)
        with torch.no_grad():
            got = backbone(input_ids = ids, attention_mask = am, logits_to_keep = 5, use_cache = False)[0]
        assert backbone.calls == ["packed"]
        want = _padded_hidden(lm.model.params, ids, am)
        keep = am.bool()
        torch.testing.assert_close(got[keep], want[keep], rtol = 1e-10, atol = 1e-12)


def test_bucket_extends_the_row_by_one_document():
    ids, am = _batch([9, 4, 12, 6], 12)
    plain = vp.build_varlen_layout(ids, am)
    layout = vp.build_varlen_layout(ids, am, bucket = lambda total: 40)
    assert layout.flat_ids.shape == layout.position_ids.shape == (1, 40)
    assert layout.lengths.tolist() == [9, 4, 12, 6, 9]
    assert layout.position_ids[0, 31:].tolist() == list(range(9))
    assert torch.equal(layout.flat_ids[:, :31], plain.flat_ids)
    assert torch.equal(layout.gather, plain.gather)
    assert vp.build_varlen_layout(ids, am, bucket = lambda total: total).lengths.numel() == 4


@pytest.mark.parametrize(
    "graphs_possible, varlen, packs",
    [(True, False, False), (False, False, True), (True, True, True)],
)
def test_rows_stay_padded_only_while_padded_rows_alone_can_get_graphs(
    monkeypatch, graphs_possible, varlen, packs
):
    from importlib import import_module

    bc = import_module("_varlen_test_pkg.models._block_compile")
    monkeypatch.setattr(bc, "graph_buckets_wanted", lambda: graphs_possible)
    monkeypatch.setattr(bc, "_packed_rows_graphable_here", lambda: varlen)
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "auto")
    lm = _CausalLM().eval()
    backbone, _ = _hook(lm, pair_share = False)
    ids, am = _batch([9, 4, 12, 6], 12)
    with torch.no_grad():
        got = backbone(input_ids = ids, attention_mask = am, use_cache = False)[0]
    assert ("packed" in backbone.calls) is packs
    want = _padded_hidden(lm.model.params, ids, am)
    keep = am.bool()
    torch.testing.assert_close(got[keep], want[keep], rtol = 1e-10, atol = 1e-12)
    assert bc.packed_row_bucket()(31) == (
        bc.graph_bucket_length(31) if graphs_possible and varlen else 31
    )


def test_policy_and_reference_take_the_same_path_when_graphs_switch_off_in_between(monkeypatch):
    from importlib import import_module

    bc = import_module("_varlen_test_pkg.models._block_compile")
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_VERIFY", "0")
    graphs_possible = [True]
    monkeypatch.setattr(bc, "graph_buckets_wanted", lambda: graphs_possible[0])
    monkeypatch.setattr(bc, "_packed_rows_graphable_here", lambda: False)
    lm = _CausalLM().eval()
    backbone, handles = _hook(lm)
    ids, am = _batch([9, 4, 12, 6], 12)
    with torch.no_grad():
        backbone(input_ids = ids, attention_mask = am, use_cache = False)
        graphs_possible[0] = False
        backbone(input_ids = ids, attention_mask = am, use_cache = False)
    assert backbone.calls == ["padded", "padded"]
    for handle in handles:
        handle.remove()
    _hook(lm)
    with torch.no_grad():
        backbone(input_ids = ids, attention_mask = am, use_cache = False)
        graphs_possible[0] = True
        backbone(input_ids = ids, attention_mask = am, use_cache = False)
    assert backbone.calls == ["padded", "padded", "packed", "packed"]


@pytest.mark.parametrize("pair_share", [False, True])
def test_the_reference_pass_reads_no_lengths_again(monkeypatch, pair_share):
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_VERIFY", "0")
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_MIN_SAVED", "100000")
    built = []
    for module, name in ((vp, "build_varlen_layout"), (dps, "build_pair_layout")):
        build = getattr(module, name)
        monkeypatch.setattr(
            module,
            name,
            lambda *a, _build = build, _name = name, **k: built.append(_name) or _build(*a, **k),
        )
    lm = _CausalLM().eval()
    backbone, _ = _hook(lm, pair_share = pair_share)
    ids, am = _batch([9, 4, 12, 6], 12)
    with torch.no_grad():
        first = backbone(input_ids = ids, attention_mask = am)[0]
        again = backbone(input_ids = ids, attention_mask = am)[0]
        once = list(built)
        other = backbone(input_ids = ids.clone(), attention_mask = am)[0]
    assert once == ["build_pair_layout"] * pair_share + ["build_varlen_layout"]
    assert len(built) == 2 * len(once)
    for got in (again, other):
        torch.testing.assert_close(got, first, rtol = 0, atol = 0)
    assert backbone.calls == ["packed"] * 3


def test_a_model_that_fails_the_sharing_check_still_packs_the_reference_pass(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_VERIFY", "0")
    lm = _CausalLM().eval()
    backbone, _ = _hook(lm, pair_share = True)
    ids, am = _batch([9, 4, 12, 6], 12)
    state = getattr(backbone, dps._STATE)
    # The policy pass shared its prompts, then the check turned sharing off.
    state.shared_layouts[(id(ids), id(am))] = (object(), ids, am)
    setattr(backbone, dps._UNSAFE, True)
    with torch.no_grad():
        backbone(input_ids = ids, attention_mask = am)
    assert backbone.calls == ["packed"]


def test_gemma4_text_dpo_packs_on_cards_before_sm80(monkeypatch):
    gemma = pytest.importorskip("transformers.models.gemma4.modeling_gemma4")
    from transformers import Gemma4Config, Gemma4TextConfig

    text = Gemma4TextConfig(
        vocab_size = V,
        hidden_size = 64,
        intermediate_size = 96,
        num_hidden_layers = 4,
        layer_types = ["sliding_attention", "full_attention"] * 2,
        num_kv_shared_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        global_head_dim = 16,
        hidden_size_per_layer_input = 16,
        vocab_size_per_layer_input = V,
        sliding_window = 8,
        attn_implementation = "sdpa",
    )
    text.rope_parameters["full_attention"]["partial_rotary_factor"] = 1.0
    config = Gemma4Config(
        text_config = text,
        vision_config = dict(
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 8,
        ),
        image_token_id = V + 1,
        video_token_id = V + 2,
        audio_token_id = V + 3,
    )
    with torch.random.fork_rng(devices = []):
        torch.manual_seed(3407)
        lm = gemma.Gemma4ForConditionalGeneration(config).train()
    trainer = types.new_class("UnslothDPOTrainer")()
    trainer.model, trainer._is_vision_dataset = lm, False
    trainer.args = types.SimpleNamespace(
        gradient_accumulation_steps = 4, per_device_train_batch_size = 2
    )
    monkeypatch.setenv("UNSLOTH_VARLEN_PACKING", "1")
    monkeypatch.setattr(dps, "_packed_bucket", lambda: int)
    monkeypatch.setattr(dps, "_before_sm80", lambda device: True)
    # Leave the global attention registry alone in this standalone test.
    packed = importlib.import_module(f"{dps.__package__.split('.')[0]}.utils.hf_packed_attention")
    monkeypatch.setattr(packed, "enable_hf_packed_attention", lambda: True)
    ids, am = _batch([21, 4, 11, 5], 21)

    def run():
        hidden = lm.model(input_ids = ids, attention_mask = am, use_cache = False).last_hidden_state
        keep = hidden[am.bool()]
        grad = torch.autograd.grad(keep[:, 0].sum(), lm.get_input_embeddings().weight)[0]
        return keep.detach(), grad

    fast = {}

    def accepted(module, args, kwargs):
        if kwargs.get("packed_seq_lengths") is not None:
            ends = torch.tensor([0, 21, 25, 36, 41])
            window = packed._sliding_window(module, kwargs)
            mask = kwargs["attention_mask"]
            fast[module.layer_idx] = packed._mask_is_block_causal(mask, ends, 41, window)

    for layer in lm.model.language_model.layers:
        layer.self_attn.register_forward_pre_hook(accepted, with_kwargs = True)
    expected = run()
    before = vp.ENGAGED_COUNT
    with dps.preference_prefix_share(trainer):
        actual = run()
        assert vp.ENGAGED_COUNT == before + 1
        assert fast == dict.fromkeys(range(4), True)
        for a, b in zip(actual, expected):
            assert (a - b).norm() < 1e-4 * b.norm()
        lm.model(input_ids = ids, attention_mask = torch.ones_like(am), use_cache = False)
        assert vp.ENGAGED_COUNT == before + 1
    # A call that cannot pack keeps the retry one answer at a time.
    alone = vp.ALONE_COUNT
    with monkeypatch.context() as patch:
        patch.setattr(vp, "rows_alone_eligible", lambda *a: True)
        patch.setenv("UNSLOTH_PREFERENCE_ROWS_ALONE", "on")
        with dps.preference_prefix_share(trainer):
            lm.model(input_ids = ids, attention_mask = am)
    assert (vp.ALONE_COUNT, vp.ENGAGED_COUNT) == (alone + 1, before + 1)
    # The additional document used to reach a graph bucket counts toward the limit.
    monkeypatch.setattr(dps, "_packed_bucket", lambda: lambda n: 64)
    with dps.preference_prefix_share(trainer):
        run()
        assert vp.ENGAGED_COUNT == before + 1
    # Newer cards and KTO keep the padded batch.
    kto = types.new_class("UnslothKTOTrainer")()
    kto.__dict__.update(trainer.__dict__)
    for other, old_card in ((trainer, False), (kto, True)):
        monkeypatch.setattr(dps, "_before_sm80", lambda device, old_card = old_card: old_card)
        with dps.preference_prefix_share(other):
            assert getattr(lm.model, dps._STATE, None) is None
    monkeypatch.setattr(dps, "_before_sm80", lambda device: True)
    trainer._is_vision_dataset = True
    with dps.preference_prefix_share(trainer):
        assert getattr(lm.model, dps._STATE, None) is None
