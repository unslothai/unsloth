# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import importlib.util
import math
import random
import sys
import types
from pathlib import Path

import pytest
import torch
from real_accelerator import has_real_cuda  # tests/_shared, on sys.path via tests/conftest.py

pytest.importorskip("torch.nn.attention.flex_attention")  # PrefixGrouper's kernel (torch >= 2.5)

_ROOT = Path(__file__).resolve().parents[1] / "unsloth"


def _load():
    pkg = "_dps_test_pkg"
    if pkg not in sys.modules:
        root = types.ModuleType(pkg)
        root.__path__ = [str(_ROOT)]
        sys.modules[pkg] = root
        for sub in ("utils", "models"):
            m = types.ModuleType(f"{pkg}.{sub}")
            m.__path__ = [str(_ROOT / sub)]
            sys.modules[f"{pkg}.{sub}"] = m
    out = []
    for sub, name in (
        ("utils", "prefix_grouper_kernel"),
        ("models", "dpo_prefix_share"),
    ):
        full = f"{pkg}.{sub}.{name}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(full, _ROOT / sub / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[full] = module
            spec.loader.exec_module(module)
        out.append(sys.modules[full])
    return out


pgk, dps = _load()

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
    """ids [T], pos [T], mask [T, T] bool (q, kv) -> final hidden [T, D]."""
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


def _unshared_hidden(params, input_ids, attention_mask):
    rows, L = input_ids.shape
    out = []
    for r in range(rows):
        keep = attention_mask[r].bool()
        causal = torch.ones(L, L, dtype = torch.bool).tril()
        mask = causal & keep[None, :] & keep[:, None]
        mask = mask | torch.eye(L, dtype = torch.bool)  # pad rows see themselves (ignored)
        out.append(_stack(params, input_ids[r], torch.arange(L), mask))
    return torch.stack(out)


def _dense_mask(seg, mask_mod = None):
    T = seg.T
    q = torch.arange(T)[:, None].expand(T, T)
    kv = torch.arange(T)[None, :].expand(T, T)
    mod = (mask_mod or pgk._make_mask_mod)(seg.group_of_kv, seg.is_prefix, seg.suffix_of_kv)
    return mod(0, 0, q, kv)


def _shared_hidden(
    params,
    layout,
    mask_mod = None,
    gather = None,
    positions = None,
):
    mask = _dense_mask(layout.prefix_seg_info, mask_mod)
    pos = layout.position_ids[0] if positions is None else positions
    h = _stack(params, layout.flat_ids[0], pos, mask)
    g = layout.gather if gather is None else gather
    return h.index_select(0, g).view(layout.rows, layout.L, D)


def _seq_logps(params, hidden, input_ids, completion_mask):
    logits = hidden[:, :-1] @ params["out"]
    logps = torch.log_softmax(logits, dim = -1)
    tgt = input_ids[:, 1:]
    tok = logps.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return (tok * completion_mask[:, 1:]).sum(-1)


def _batch(
    prompts,
    chosens,
    rejecteds,
    extra_pad = 0,
):
    """TRL 1.x DataCollatorForPreference layout: [prompt + chosen ; prompt + rejected], right padded."""
    rows = [p + c for p, c in zip(prompts, chosens)] + [p + r for p, r in zip(prompts, rejecteds)]
    cmask = [[0] * len(p) + [1] * len(c) for p, c in zip(prompts, chosens)] + [
        [0] * len(p) + [1] * len(r) for p, r in zip(prompts, rejecteds)
    ]
    L = max(len(r) for r in rows) + extra_pad
    ids = torch.full((len(rows), L), PAD, dtype = torch.long)
    am = torch.zeros((len(rows), L), dtype = torch.long)
    cm = torch.zeros((len(rows), L), dtype = torch.long)
    for i, (r, m) in enumerate(zip(rows, cmask)):
        ids[i, : len(r)] = torch.tensor(r)
        am[i, : len(r)] = 1
        cm[i, : len(m)] = torch.tensor(m)
    return ids, am, cm


def _rand_tokens(rng, n):
    return [rng.randrange(1, V) for _ in range(n)]


def _cases():
    rng = random.Random(0)
    cases = []
    for B in (1, 2, 3, 4):
        for _ in range(3):
            P = [rng.randint(1, 40) for _ in range(B)]
            prompts = [_rand_tokens(rng, p) for p in P]
            ch = [_rand_tokens(rng, rng.randint(1, 30)) for _ in range(B)]
            rj = [_rand_tokens(rng, rng.randint(1, 30)) for _ in range(B)]
            cases.append((f"rand_B{B}", prompts, ch, rj, rng.choice([0, 0, 5])))
    p = _rand_tokens(rng, 12)
    c = _rand_tokens(rng, 7)
    cases.append(("identical_rows", [p], [c], [list(c)], 0))
    cases.append(("one_token_prompt", [[5]], [_rand_tokens(rng, 6)], [_rand_tokens(rng, 3)], 0))
    cases.append(("one_token_completions", [p], [[7]], [[9]], 0))
    shared_head = _rand_tokens(rng, 4)
    cases.append(("completions_share_head", [p], [shared_head + [11, 12]], [shared_head + [13]], 0))
    cases.append(("chosen_prefix_of_rejected", [p], [[3, 4]], [[3, 4, 5, 6]], 2))
    cases.append(("rejected_prefix_of_chosen", [p], [[3, 4, 5, 6]], [[3, 4]], 0))
    cases.append(("same_first_token", [p], [[8, 1, 2]], [[8, 3]], 0))
    cases.append(("long_prompt_short_comp", [_rand_tokens(rng, 150)], [[1]], [[2, 3]], 0))
    cases.append(
        (
            "t_crosses_128",
            [_rand_tokens(rng, 100)],
            [_rand_tokens(rng, 20)],
            [_rand_tokens(rng, 9)],
            0,
        )
    )
    return cases


_CASES = _cases()


def _compare(ids, am, cm, layout, **fault):
    params = _params()
    ref = _seq_logps(params, _unshared_hidden(params, ids, am), ids, cm)
    w = torch.linspace(0.5, 1.5, ref.numel(), dtype = torch.float64)
    g_ref = torch.autograd.grad((ref * w).sum(), list(params.values()))
    got = _seq_logps(params, _shared_hidden(params, layout, **fault), ids, cm)
    g_got = torch.autograd.grad((got * w).sum(), list(params.values()))
    logp_err = float((ref - got).abs().max())
    grad_err = max(float((a - b).abs().max()) for a, b in zip(g_ref, g_got))
    return logp_err, grad_err


@pytest.mark.parametrize(
    "name,prompts,chosens,rejecteds,extra_pad", _CASES, ids = [c[0] for c in _CASES]
)
def test_shared_forward_matches_unshared(name, prompts, chosens, rejecteds, extra_pad):
    ids, am, cm = _batch(prompts, chosens, rejecteds, extra_pad)
    layout = dps.build_pair_layout(ids, am, min_tok_r = 1.0, min_saved = 0)
    assert layout is not None, name
    B = len(prompts)
    flat = layout.flat_ids[0]
    pos = layout.position_ids[0]
    g = layout.gather.view(2 * B, -1)
    keep = am.bool()
    assert torch.equal(flat[g][keep], ids[keep])
    cols = torch.arange(ids.shape[1]).expand_as(ids)
    assert torch.equal(pos[g][keep], cols[keep])
    # T = sum(real) - sum(shared): each pair's prompt is stored once.
    assert layout.flat_ids.shape[1] == int(am.sum()) - sum(layout.shared)
    for i in range(B):
        assert (
            layout.shared[i] >= len(prompts[i])
            or layout.shared[i]
            == min(len(prompts[i]) + len(chosens[i]), len(prompts[i]) + len(rejecteds[i])) - 1
        )
    logp_err, grad_err = _compare(ids, am, cm, layout)
    assert logp_err < 1e-10, (name, logp_err)
    assert grad_err < 1e-10, (name, grad_err)


def _leaky_mask(group_of_kv, is_prefix, suffix_of_kv):
    def mask_mod(b, h, q_idx, kv_idx):
        return (group_of_kv[q_idx] == group_of_kv[kv_idx]) & (kv_idx <= q_idx)

    return mask_mod


def _noncausal_prefix_mask(group_of_kv, is_prefix, suffix_of_kv):
    good = pgk._make_mask_mod(group_of_kv, is_prefix, suffix_of_kv)

    def mask_mod(b, h, q_idx, kv_idx):
        both_prefix = (
            is_prefix[q_idx] & is_prefix[kv_idx] & (group_of_kv[q_idx] == group_of_kv[kv_idx])
        )
        return good(b, h, q_idx, kv_idx) | both_prefix

    return mask_mod


def _shifted_positions(layout):
    pos = layout.position_ids[0].clone()
    pos[~layout.prefix_seg_info.is_prefix[: layout.prefix_seg_info.T]] += 1
    return pos


def _swapped_gather(layout):
    rows = layout.rows
    g = layout.gather.view(rows, -1).clone()
    B = rows // 2
    g[[0, B]] = g[[B, 0]]
    return g.view(-1)


@pytest.mark.parametrize(
    "fault",
    ["leaky_mask", "noncausal_prefix", "shifted_positions", "swapped_gather"],
)
def test_fault_injection_is_caught(fault):
    rng = random.Random(1)
    prompts = [_rand_tokens(rng, 9), _rand_tokens(rng, 5)]
    chosens = [_rand_tokens(rng, 6), _rand_tokens(rng, 4)]
    rejecteds = [_rand_tokens(rng, 5), _rand_tokens(rng, 7)]
    ids, am, cm = _batch(prompts, chosens, rejecteds)
    layout = dps.build_pair_layout(ids, am, min_tok_r = 1.0, min_saved = 0)
    kwargs = {
        "leaky_mask": dict(mask_mod = _leaky_mask),
        "noncausal_prefix": dict(mask_mod = _noncausal_prefix_mask),
        "shifted_positions": dict(positions = _shifted_positions(layout)),
        "swapped_gather": dict(gather = _swapped_gather(layout)),
    }[fault]
    logp_err, _ = _compare(ids, am, cm, layout, **kwargs)
    assert logp_err > 1e-3, (fault, logp_err)


def test_declines():
    rng = random.Random(2)
    p, c, r = _rand_tokens(rng, 10), _rand_tokens(rng, 4), _rand_tokens(rng, 5)
    ids, am, _ = _batch([p], [c], [r])
    assert dps.build_pair_layout(ids, am, min_tok_r = 1.0, min_saved = 0) is not None
    assert dps.build_pair_layout(ids[:1], am[:1], min_tok_r = 1.0, min_saved = 0) is None
    left_ids = torch.cat([torch.zeros(2, 3, dtype = torch.long), ids], dim = 1)
    left_am = torch.cat([torch.zeros(2, 3, dtype = torch.long), am], dim = 1)
    assert dps.build_pair_layout(left_ids, left_am, min_tok_r = 1.0, min_saved = 0) is None
    holed = am.clone()
    holed[0, 2] = 0
    assert dps.build_pair_layout(ids, holed, min_tok_r = 1.0, min_saved = 0) is None
    diff = ids.clone()
    diff[1, 0] = (diff[0, 0] % (V - 1)) + 1
    assert dps.build_pair_layout(diff, am, min_tok_r = 1.0, min_saved = 0) is None
    ids2, am2, _ = _batch([[3]], [_rand_tokens(rng, 40)], [_rand_tokens(rng, 40)])
    assert dps.build_pair_layout(ids2, am2, min_tok_r = 1.1, min_saved = 0) is None
    assert dps.build_pair_layout(ids, am, min_tok_r = 1.0, min_saved = 11) is None
    assert dps.build_pair_layout(ids, am, min_tok_r = 1.0, min_saved = 10) is not None
    assert dps.build_pair_layout(ids, am, min_tok_r = 1.0, min_saved = 0, max_segment_cap = 12) is None
    assert (
        dps.build_pair_layout(ids, am, min_tok_r = 1.0, min_saved = 0, max_segment_cap = 15) is not None
    )
    assert dps.build_pair_layout(ids.float(), am, min_tok_r = 1.0, min_saved = 0) is None
    assert dps.build_pair_layout(ids, am[:, :-1], min_tok_r = 1.0, min_saved = 0) is None


@pytest.mark.parametrize(
    "trainer_flag, arg_flag, active",
    [(False, True, True), (True, True, False), (True, False, False), (None, True, False)],
)
def test_padding_free_follows_the_trainer(monkeypatch, trainer_flag, arg_flag, active):
    monkeypatch.setattr(dps, "prefix_share_mode", lambda: "auto")
    monkeypatch.setattr(dps, "_cp_active", lambda: False)
    trainer = types.SimpleNamespace(args = types.SimpleNamespace(padding_free = arg_flag))
    if trainer_flag is not None:
        trainer.padding_free = trainer_flag
    with dps.preference_prefix_share(trainer):
        seen = bool(getattr(trainer, dps._ACTIVE, False))
    assert seen is active


def test_token_ratio():
    # P = 200, C = 300 -> 2(P + C) / (P + 2C) = 1000 / 800.
    rng = random.Random(3)
    ids, am, _ = _batch(
        [_rand_tokens(rng, 200)], [_rand_tokens(rng, 300)], [_rand_tokens(rng, 300)]
    )
    layout = dps.build_pair_layout(ids, am, min_tok_r = 1.0, min_saved = 0)
    # The completions may share leading tokens by chance; at most a few.
    assert abs(layout.tok_r - 1000 / 800) < 0.02
    assert layout.flat_ids.shape[1] <= 800


def test_default_gate(monkeypatch):
    # P = 200 saves 800 tokens, too few to engage; P = 512 saves 2048.
    rng = random.Random(4)
    for P, engaged in ((200, False), (512, True)):
        ids, am, _ = _batch(
            [_rand_tokens(rng, P) for _ in range(4)],
            [_rand_tokens(rng, 300) for _ in range(4)],
            [_rand_tokens(rng, 300) for _ in range(4)],
        )
        monkeypatch.delenv("UNSLOTH_DPO_PREFIX_SHARE_MIN_SAVED", raising = False)
        monkeypatch.delenv("UNSLOTH_DPO_PREFIX_SHARE_TOKR", raising = False)
        assert (dps.build_pair_layout(ids, am) is not None) == engaged, P


def test_mode_parsing(monkeypatch):
    for value, mode in (("0", "off"), ("off", "off"), ("1", "on"), ("auto", "auto"), ("", "auto")):
        monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE", value)
        assert dps.prefix_share_mode() == mode
    monkeypatch.delenv("UNSLOTH_DPO_PREFIX_SHARE")
    assert dps.prefix_share_mode() == "auto"


def test_wrap_preference_trainer_scopes_model_methods():
    calls = []

    class Base:
        def _compute_loss(self, model, inputs, return_outputs):
            calls.append(("loss", model))
            return 1

        def compute_ref_log_probs(self, model, inputs):
            return 2

        def concatenated_forward(
            self,
            model,
            batch,
            is_ref_model = False,
        ):
            return 3

    class OldDPO:
        def compute_ref_log_probs(self, batch):  # TRL < 1.0: no model argument
            return 4

    assert sorted(dps.wrap_preference_trainer(Base)) == [
        "_compute_loss",
        "compute_ref_log_probs",
        "concatenated_forward",
    ]
    assert dps.wrap_preference_trainer(OldDPO) == []
    first = Base._compute_loss
    dps.wrap_preference_trainer(Base)
    assert Base._compute_loss is first
    assert Base()._compute_loss("m", {}, False) == 1 and calls == [("loss", "m")]


def test_flex_compile_failure_reruns_the_forward_unshared():
    calls = []

    class Trainer:
        def _compute_loss(
            self,
            model,
            inputs,
            return_outputs = False,
        ):
            calls.append(model)
            if len(calls) == 1:
                raise pgk.PrefixGrouperCompileError("flex does not compile")
            return 7

    class Other:
        def _compute_loss(self, model, inputs):
            raise ValueError("unrelated")

    dps.wrap_preference_trainer(Trainer)
    dps.wrap_preference_trainer(Other)
    assert Trainer()._compute_loss("m", {}) == 7 and calls == ["m", "m"]
    with pytest.raises(ValueError):
        Other()._compute_loss("m", {})


def test_neftune_declines_in_train_mode_only():
    rng = random.Random(6)
    ids, am, _ = _batch([_rand_tokens(rng, 30)], [_rand_tokens(rng, 5)], [_rand_tokens(rng, 6)])

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(V, D)

    class CausalLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Backbone()

        def get_input_embeddings(self):
            return self.model.embed_tokens

    lm = CausalLM()
    backbone = lm.model
    setattr(backbone, dps._STATE, dps._HookState(lm))
    kwargs = {"input_ids": ids, "attention_mask": am}

    def shared():
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("UNSLOTH_DPO_PREFIX_SHARE_TOKR", "1.0")
            mp.setenv("UNSLOTH_DPO_PREFIX_SHARE_MIN_SAVED", "0")
            out = dps._pre_hook(backbone, (), dict(kwargs))
        getattr(backbone, dps._STATE).pending.clear()
        return out is not None

    lm.train()
    assert shared()
    lm.model.embed_tokens.neftune_noise_alpha = 5.0
    assert not shared()
    lm.eval()
    assert shared()
    lm.train()
    del lm.model.embed_tokens.neftune_noise_alpha
    assert shared()


def test_training_dropout_is_detected():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.1))
    assert dps._dropout_active(model) is True
    model.eval()
    assert dps._dropout_active(model) is False
    off = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.0))
    assert dps._dropout_active(off) is False


@pytest.mark.parametrize("warm_training", [True, False])
def test_prefix_share_declines_dropout_added_by_peft(monkeypatch, warm_training):
    peft = pytest.importorskip("peft")
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_TOKR", "1.0")
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_MIN_SAVED", "0")
    rng = random.Random(8)
    ids, mask, _ = _batch([_rand_tokens(rng, 30)], [_rand_tokens(rng, 5)], [_rand_tokens(rng, 6)])

    base = torch.nn.Sequential(torch.nn.Linear(4, 4))
    adapter = peft.get_peft_model(
        base, peft.LoraConfig(r = 2, target_modules = ["0"], lora_dropout = 0.0)
    )
    state = dps._HookState(adapter.get_base_model())
    monkeypatch.setattr(base, dps._STATE, state, raising = False)

    def shares_prefix():
        result = dps._pre_hook(base, (), {"input_ids": ids, "attention_mask": mask})
        state.pending.clear()
        return result is not None

    adapter.train(warm_training)
    assert shares_prefix()

    adapter.add_adapter(
        "with_dropout", peft.LoraConfig(r = 2, target_modules = ["0"], lora_dropout = 0.5)
    )
    adapter.set_adapter("with_dropout")
    base[0].lora_dropout["with_dropout"].train()
    assert not shares_prefix()

    adapter.eval()
    assert shares_prefix()

    adapter.set_adapter("default")
    adapter.delete_adapter("with_dropout")
    adapter.train()
    assert shares_prefix()


def test_length_dependent_rope_declines():
    from types import SimpleNamespace as NS

    rope = dps._length_dependent_rope
    assert rope(NS(rope_scaling = {"type": "longrope", "short_factor": [1.0]}))
    assert rope(NS(rope_scaling = {"rope_type": "dynamic", "factor": 2.0}))
    assert rope(NS(rope_parameters = {"full_attention": {"rope_type": "longrope"}}))
    assert not rope(NS(rope_scaling = {"rope_type": "llama3", "factor": 8.0}))
    assert not rope(NS(rope_parameters = {"rope_type": "default", "rope_theta": 1e6}))
    assert not rope(NS(rope_scaling = None))


_QWEN3_06B = types.SimpleNamespace(
    hidden_size = 1024,
    num_attention_heads = 16,
    num_key_value_heads = 8,
    head_dim = 128,
    intermediate_size = 3072,
)


def test_cost_gate_min_saved(monkeypatch):
    # Qwen3-0.6B: 15.7M weights per layer; 500 us of GEMM time per layer at 300 TFLOP/s = 4769 tokens.
    lm = torch.nn.Module()
    lm.config = _QWEN3_06B
    assert dps._layer_params(lm) == 15_728_640
    monkeypatch.setattr(dps, "_matmul_flops", lambda device: 300e12)
    for name in ("MIN_SAVED", "LAYER_US"):
        monkeypatch.delenv(f"UNSLOTH_DPO_PREFIX_SHARE_{name}", raising = False)
    device = torch.device("cuda", 0)
    assert dps._effective_min_saved(lm, device) == 4769
    # A slower GPU moves the break-even down to the 2048 token floor.
    lm._unsloth_dpo_prefix_share_cost_min = None
    monkeypatch.setattr(dps, "_matmul_flops", lambda device: 100e12)
    assert dps._effective_min_saved(lm, device) == 2048
    lm._unsloth_dpo_prefix_share_cost_min = None
    monkeypatch.setattr(dps, "_matmul_flops", lambda device: 300e12)
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_LAYER_US", "0")
    assert dps._effective_min_saved(lm, device) == 2048
    monkeypatch.delenv("UNSLOTH_DPO_PREFIX_SHARE_LAYER_US")
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_MIN_SAVED", "0")
    assert dps._effective_min_saved(lm, device) == 0
    monkeypatch.delenv("UNSLOTH_DPO_PREFIX_SHARE_MIN_SAVED")
    monkeypatch.setattr(dps, "_matmul_flops", lambda device: pytest.fail("probed"))
    assert dps._effective_min_saved(torch.nn.Linear(2, 2), device) == 2048


def test_cost_gate_keeps_small_batches_unshared(monkeypatch):
    # 2400 saved tokens pass the 2048 floor but not the fast GPU's cost gate of 4769.
    for name in ("MIN_SAVED", "LAYER_US", "TOKR"):
        monkeypatch.delenv(f"UNSLOTH_DPO_PREFIX_SHARE_{name}", raising = False)
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_VERIFY", "0")
    rng = random.Random(11)
    ids, am, _ = _batch(
        [_rand_tokens(rng, 600) for _ in range(4)],
        [_rand_tokens(rng, 20) for _ in range(4)],
        [_rand_tokens(rng, 20) for _ in range(4)],
    )

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(V, D)

        def forward(
            self,
            *,
            input_ids,
            attention_mask = None,
            position_ids = None,
            prefix_seg_info = None,
        ):
            return (self.embed_tokens(input_ids),)

    class CausalLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Backbone()
            self.config = _QWEN3_06B

        def get_input_embeddings(self):
            return self.model.embed_tokens

    lm = CausalLM().eval()
    backbone = lm.model
    setattr(backbone, dps._STATE, dps._HookState(lm))
    backbone.register_forward_pre_hook(dps._pre_hook, with_kwargs = True)
    backbone.register_forward_hook(dps._post_hook, with_kwargs = True)
    for flops, shared in ((300e12, False), (100e12, True)):
        lm._unsloth_dpo_prefix_share_cost_min = None
        monkeypatch.setattr(dps, "_matmul_flops", lambda device, flops = flops: flops, raising = False)
        engaged, cost_declined = dps.ENGAGED_COUNT, getattr(dps, "COST_DECLINED_COUNT", 0)
        with torch.no_grad():
            out = backbone(input_ids = ids, attention_mask = am)[0]
        assert out.shape[:2] == ids.shape
        assert dps.ENGAGED_COUNT - engaged == int(shared), flops
        assert getattr(dps, "COST_DECLINED_COUNT", 0) - cost_declined == int(not shared), flops


@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA device")
def test_matmul_flops_probe():
    device = torch.device("cuda", torch.cuda.current_device())
    dps._MATMUL_FLOPS.pop(str(device), None)
    rng = torch.cuda.get_rng_state(device)
    flops = dps._matmul_flops(device)
    assert flops is not None and 1e12 < flops < 1e17
    # The probe must not move the training RNG.
    assert torch.equal(torch.cuda.get_rng_state(device), rng)
    assert dps._matmul_flops(device) == flops


@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA device")
def test_verify_with_hidden_states_on_another_device(monkeypatch):
    # With device_map, hidden states and the attention mask can sit on different devices.
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_TOKR", "1.0")
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_MIN_SAVED", "0")
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_VERIFY", "1")
    rng = random.Random(7)
    ids, am, _ = _batch(
        [_rand_tokens(rng, 30), _rand_tokens(rng, 12)],
        [_rand_tokens(rng, 5)] * 2,
        [_rand_tokens(rng, 6)] * 2,
    )
    out_device = torch.device("cuda", 1) if torch.cuda.device_count() > 1 else torch.device("cpu")

    class Backbone(torch.nn.Module):
        # Per-token embedding only, so the shared stream equals the padded rows exactly.
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(V, D, device = out_device)

        def forward(
            self,
            *,
            input_ids,
            attention_mask = None,
            position_ids = None,
            prefix_seg_info = None,
        ):
            return (self.embed_tokens(input_ids.to(out_device)),)

    class CausalLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Backbone()

        def get_input_embeddings(self):
            return self.model.embed_tokens

    lm = CausalLM().eval()
    backbone = lm.model
    setattr(backbone, dps._STATE, dps._HookState(lm))
    backbone.register_forward_pre_hook(dps._pre_hook, with_kwargs = True)
    backbone.register_forward_hook(dps._post_hook, with_kwargs = True)
    ids, am = ids.cuda(), am.cuda()
    engaged = dps.ENGAGED_COUNT
    with torch.no_grad():
        got = backbone(input_ids = ids, attention_mask = am)[0]
        setattr(backbone, dps._STATE, None)
        want = backbone(input_ids = ids, attention_mask = am)[0]
    assert dps.ENGAGED_COUNT == engaged + 1
    assert not getattr(backbone, dps._UNSAFE, False)
    assert dps.LAST_VERIFY["max_rel"] == 0.0
    keep = am.to(device = got.device, dtype = torch.bool)
    torch.testing.assert_close(got[keep], want[keep], rtol = 0, atol = 0)


def _checked_shared_forward(
    monkeypatch,
    rounding = 0.0,
    faint_leak = 0.0,
):
    """The first shared batch of a small decoder whose last token is off by a fixed amount, as from another kernel, or
    by what the first answer says."""
    for name, value in (("TOKR", "1.0"), ("MIN_SAVED", "0"), ("VERIFY", "1")):
        monkeypatch.setenv(f"UNSLOTH_DPO_PREFIX_SHARE_{name}", value)
    rng = random.Random(7)
    prompts, answers = [_rand_tokens(rng, 30), _rand_tokens(rng, 22)], []
    for n in (5, 9, 6, 11):
        answers.append(_rand_tokens(rng, n))
    ids, am, _ = _batch(prompts, answers[:2], answers[2:])
    params = _params()

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(V, D)
            self.calls = []

        def forward(
            self,
            input_ids = None,
            attention_mask = None,
            position_ids = None,
            prefix_seg_info = None,
        ):
            self.calls.append("unshared" if prefix_seg_info is None else "shared")
            if prefix_seg_info is None:
                return (_unshared_hidden(params, input_ids, attention_mask),)
            hidden = _stack(params, input_ids[0], position_ids[0], _dense_mask(prefix_seg_info))
            hidden[-1] = hidden[-1] * (1 + rounding) + faint_leak * hidden[30:35].mean(dim = 0)
            return (hidden.unsqueeze(0),)

    lm = torch.nn.Module()
    lm.model = Backbone()
    lm.get_input_embeddings = lambda: lm.model.embed_tokens
    setattr(lm.model, dps._STATE, dps._HookState(lm))
    lm.model.register_forward_pre_hook(dps._pre_hook, with_kwargs = True)
    lm.model.register_forward_hook(dps._post_hook, with_kwargs = True)
    with torch.no_grad():
        lm.model(input_ids = ids, attention_mask = am)
    return lm.model, dps.LAST_VERIFY


def test_one_rounded_token_does_not_turn_sharing_off(monkeypatch):
    backbone, seen = _checked_shared_forward(monkeypatch, rounding = 0.6)
    assert seen["max_rel"] > dps._VERIFY_MAX_TOL and seen["mean_rel"] < dps._VERIFY_MEAN_TOL
    assert not getattr(backbone, dps._UNSAFE, False)
    assert seen["other_texts_move"] is False
    # The check, then the same row again with another first answer.
    assert backbone.calls == ["shared", "unshared", "shared", "shared"]


def test_one_token_that_reads_another_answer_turns_sharing_off(monkeypatch):
    size = 1.0
    while True:  # as far off as above: too much for one token, too little for the average
        backbone, seen = _checked_shared_forward(monkeypatch, faint_leak = size)
        if seen["max_rel"] > dps._VERIFY_MAX_TOL:
            break
        size *= 1.5
    assert seen["mean_rel"] < dps._VERIFY_MEAN_TOL
    assert getattr(backbone, dps._UNSAFE, False) and seen["other_texts_move"] is True


@pytest.mark.parametrize("zero3", [False, True])
def test_collective_forwards_decline(monkeypatch, zero3):
    # Under ZeRO-3 a rank-local flex compile rerun desyncs all-gathers across ranks.
    import torch.distributed as dist
    import unsloth_zoo.temporary_patches.utils as zoo_utils

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: 2)
    monkeypatch.setattr(zoo_utils, "zero3_partitioned_training", lambda *a, **k: zero3)
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE", "1")
    model = torch.nn.Linear(2, 2)
    model._unsloth_dpo_prefix_share_eligible = True
    monkeypatch.setattr(pgk, "_COMPILE_FAILURE", None)
    assert dps._model_eligible(model, torch.device("cuda", 0)) is (not zero3)


def _hooked_qwen_sized_backbone():
    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(V, D)

        def forward(
            self,
            *,
            input_ids,
            attention_mask = None,
            position_ids = None,
            prefix_seg_info = None,
        ):
            return (self.embed_tokens(input_ids),)

    class CausalLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Backbone()
            self.config = _QWEN3_06B

        def get_input_embeddings(self):
            return self.model.embed_tokens

    lm = CausalLM().eval()
    setattr(lm.model, dps._STATE, dps._HookState(lm))
    lm.model.register_forward_pre_hook(dps._pre_hook, with_kwargs = True)
    lm.model.register_forward_hook(dps._post_hook, with_kwargs = True)
    return lm


def test_the_reference_pass_shares_without_reading_lengths_again(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_VERIFY", "0")
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_MIN_SAVED", "0")
    backbone = _hooked_qwen_sized_backbone().model
    rng = random.Random(3)
    ids, am, _ = _batch(
        [_rand_tokens(rng, 40) for _ in range(2)],
        [_rand_tokens(rng, 5), _rand_tokens(rng, 9)],
        [_rand_tokens(rng, 7), _rand_tokens(rng, 4)],
    )
    build, built = dps.build_pair_layout, []
    monkeypatch.setattr(
        dps, "build_pair_layout", lambda *args, **kwargs: built.append(1) or build(*args, **kwargs)
    )
    engaged = dps.ENGAGED_COUNT
    policy = backbone(input_ids = ids, attention_mask = am)[0]
    reference = backbone(input_ids = ids, attention_mask = am)[0]
    assert len(built) == 1 and dps.ENGAGED_COUNT - engaged == 2
    assert torch.equal(reference, policy)
    backbone(input_ids = ids.clone(), attention_mask = am)
    assert len(built) == 2


def test_cost_probe_runs_only_for_a_batch_that_would_share(monkeypatch):
    for name in ("MIN_SAVED", "LAYER_US", "TOKR"):
        monkeypatch.delenv(f"UNSLOTH_DPO_PREFIX_SHARE_{name}", raising = False)
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_VERIFY", "0")
    probes = []
    monkeypatch.setattr(dps, "_matmul_flops", lambda device: probes.append(device) or 100e12)
    lm = _hooked_qwen_sized_backbone()
    rng = random.Random(5)
    few_saved = _batch(  # 4 x 100 shared tokens: under the 2048 floor
        [_rand_tokens(rng, 100) for _ in range(4)],
        [_rand_tokens(rng, 20) for _ in range(4)],
        [_rand_tokens(rng, 20) for _ in range(4)],
    )
    low_tokr = _batch(  # 2600 shared tokens, but long completions: tok_r under 1.3
        [_rand_tokens(rng, 650) for _ in range(4)],
        [_rand_tokens(rng, 2000) for _ in range(4)],
        [_rand_tokens(rng, 2000) for _ in range(4)],
    )
    engaged = dps.ENGAGED_COUNT
    with torch.no_grad():
        for ids, am, _ in (few_saved, low_tokr):
            assert lm.model(input_ids = ids, attention_mask = am)[0].shape[:2] == ids.shape
    assert probes == [] and dps.ENGAGED_COUNT == engaged
    ids, am, _ = _batch(
        [_rand_tokens(rng, 600) for _ in range(4)],
        [_rand_tokens(rng, 20) for _ in range(4)],
        [_rand_tokens(rng, 20) for _ in range(4)],
    )
    with torch.no_grad():
        lm.model(input_ids = ids, attention_mask = am)
        lm.model(input_ids = ids, attention_mask = am)
    assert len(probes) == 1 and dps.ENGAGED_COUNT - engaged == 2


class _FakeEvent:
    def __init__(self, **kwargs):
        pass

    def record(self):
        pass

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return 1.0  # ms


def _fake_cuda_probe(monkeypatch, fail_first):
    """Fakes the CUDA probe on CPU; the first fail_first allocations raise out of memory."""
    requested, made = [], []
    real_full = torch.full

    def full(size, value, **kwargs):
        requested.append((tuple(size), kwargs.get("dtype")))
        if len(requested) <= fail_first:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 32.00 MiB")
        kwargs["device"] = "cpu"
        t = real_full((64, 64), value, **kwargs)
        made.append(t)
        return t

    monkeypatch.setattr(torch, "full", full)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    return requested, made


def test_matmul_flops_out_of_memory_is_not_cached(monkeypatch):
    device = torch.device("cuda", 7)
    monkeypatch.setattr(dps, "_MATMUL_FLOPS", {})
    requested, _ = _fake_cuda_probe(monkeypatch, fail_first = 1)
    assert dps._matmul_flops(device) is None
    assert dps._MATMUL_FLOPS == {}
    flops = dps._matmul_flops(device)
    assert flops is not None and dps._MATMUL_FLOPS == {str(device): flops}
    calls = len(requested)
    assert dps._matmul_flops(device) == flops and len(requested) == calls


def test_cost_gate_out_of_memory_is_not_cached_on_the_model(monkeypatch):
    for name in ("MIN_SAVED", "LAYER_US"):
        monkeypatch.delenv(f"UNSLOTH_DPO_PREFIX_SHARE_{name}", raising = False)
    device = torch.device("cuda", 7)
    monkeypatch.setattr(dps, "_MATMUL_FLOPS", {})
    requested, _ = _fake_cuda_probe(monkeypatch, fail_first = 1)
    lm = torch.nn.Module()
    lm.config = _QWEN3_06B
    assert dps._effective_min_saved(lm, device) == 2048  # no cost answer: token gates only
    assert getattr(lm, "_unsloth_dpo_prefix_share_cost_min", None) is None
    calls = len(requested)
    dps._effective_min_saved(lm, device)
    assert len(requested) > calls
    assert lm._unsloth_dpo_prefix_share_cost_min[0] == str(device)


def test_matmul_flops_probe_buffers_are_bounded_and_freed(monkeypatch):
    import weakref

    monkeypatch.setattr(dps, "_MATMUL_FLOPS", {})
    requested, made = _fake_cuda_probe(monkeypatch, fail_first = 0)
    assert dps._matmul_flops(torch.device("cuda", 7)) is not None
    # 2 bytes per element, plus one product per operand: at most 64 MiB.
    operand_bytes = sum(math.prod(shape) * 2 for shape, _ in requested)
    assert 2 * operand_bytes <= 64 * 2**20, requested
    refs = [weakref.ref(t) for t in made]
    made.clear()
    assert all(r() is None for r in refs)


def _rm_loss(
    params,
    hidden,
    input_ids,
    score,
    margin = None,
    center = None,
):
    """TRL RewardTrainer.compute_loss on transformers' sequence-classifier pooling (last non-pad token)."""
    logits = hidden @ score
    idx = torch.arange(input_ids.shape[1])
    last = (idx * (input_ids != PAD)).argmax(-1)
    rewards = logits[torch.arange(input_ids.shape[0]), last].squeeze(-1)
    chosen, rejected = torch.chunk(rewards, chunks = 2)
    diff = chosen - rejected - (margin if margin is not None else 0.0)
    loss = -torch.nn.functional.logsigmoid(diff).mean()
    if center is not None:
        loss = loss + center * torch.mean((chosen + rejected) ** 2)
    return loss, rewards


@pytest.mark.parametrize(
    "name,prompts,chosens,rejecteds,extra_pad", _CASES, ids = [c[0] for c in _CASES]
)
def test_reward_loss_matches_unshared_fp64(name, prompts, chosens, rejecteds, extra_pad):
    ids, am, _ = _batch(prompts, chosens, rejecteds, extra_pad)
    layout = dps.build_pair_layout(ids, am, min_tok_r = 1.0, min_saved = 0, count_padding = True)
    assert layout is not None, name
    params = _params()
    score = (
        torch.randn(D, 1, generator = torch.Generator().manual_seed(1), dtype = torch.float64)
    ).requires_grad_(True)
    B = len(prompts)
    margin = torch.linspace(-0.5, 0.5, B, dtype = torch.float64)
    leaves = [p for name, p in params.items() if name != "out"] + [
        score
    ]  # no LM head on a classifier
    for kw in ({"margin": margin, "center": 0.01},):
        ref_loss, ref_r = _rm_loss(params, _unshared_hidden(params, ids, am), ids, score, **kw)
        got_loss, got_r = _rm_loss(params, _shared_hidden(params, layout), ids, score, **kw)
        g_ref = torch.autograd.grad(ref_loss, leaves)
        g_got = torch.autograd.grad(got_loss, leaves)
        assert float((ref_r - got_r).abs().max()) < 1e-10, name
        assert abs(float(ref_loss - got_loss)) < 1e-10, name
        assert max(float((a - b).abs().max()) for a, b in zip(g_ref, g_got)) < 1e-10, name


def test_count_padding_gate():
    rng = random.Random(6)
    prompts = [_rand_tokens(rng, 30) for _ in range(2)]
    ids, am, _ = _batch(
        prompts,
        [_rand_tokens(rng, 400), _rand_tokens(rng, 10)],
        [_rand_tokens(rng, 20), _rand_tokens(rng, 15)],
    )
    real = int(am.sum())
    assert dps.build_pair_layout(ids, am, min_tok_r = 1.3, min_saved = 0) is None
    layout = dps.build_pair_layout(ids, am, min_tok_r = 1.3, min_saved = 0, count_padding = True)
    assert layout is not None
    flat = layout.flat_ids.shape[1]
    assert flat == real - sum(layout.shared)
    assert layout.tok_r == ids.numel() / flat
    assert dps._LAST_SIZED == (ids.numel() - flat, layout.tok_r)
    dps.build_pair_layout(ids, am, min_tok_r = 1.0, min_saved = 0)
    assert dps._LAST_SIZED[0] == sum(layout.shared)


def _seq_cls_with_positional_backbone():
    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(V, D)

        def forward(
            self,
            input_ids = None,
            attention_mask = None,
            position_ids = None,
            prefix_seg_info = None,
            use_cache = None,
        ):
            h = self.embed_tokens(input_ids)
            pos = (
                position_ids if position_ids is not None else torch.arange(input_ids.shape[1])[None]
            )
            return (h + pos[..., None].to(h.dtype),)

    class SeqCls(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Backbone()
            self.score = torch.nn.Linear(D, 1, bias = False)
            self.config = _QWEN3_06B

        def get_input_embeddings(self):
            return self.model.embed_tokens

        def forward(
            self,
            input_ids,
            attention_mask = None,
            use_cache = None,
        ):
            hidden = self.model(input_ids, attention_mask = attention_mask, use_cache = use_cache)[0]
            idx = torch.arange(input_ids.shape[1])
            last = (idx * (input_ids != PAD)).argmax(-1)
            return self.score(hidden)[torch.arange(input_ids.shape[0]), last]

    return SeqCls().eval()


def test_positional_input_ids_share(monkeypatch):
    # Positional input_ids must share, not decline.
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_VERIFY", "1")
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE_MIN_SAVED", "0")
    lm = _seq_cls_with_positional_backbone()
    rng = random.Random(7)
    ids, am, _ = _batch(
        [_rand_tokens(rng, 40) for _ in range(3)],
        [_rand_tokens(rng, rng.randint(1, 30)) for _ in range(3)],
        [_rand_tokens(rng, rng.randint(1, 30)) for _ in range(3)],
        extra_pad = 7,
    )
    with torch.no_grad():
        ref = lm(ids, attention_mask = am)
    setattr(lm.model, dps._STATE, dps._HookState(lm, count_padding = True))
    pre = lm.model.register_forward_pre_hook(dps._pre_hook, with_kwargs = True)
    post = lm.model.register_forward_hook(dps._post_hook, with_kwargs = True)
    seen = []
    tap = lm.model.embed_tokens.register_forward_hook(lambda m, a, o: seen.append(a[0].shape))
    engaged = dps.ENGAGED_COUNT
    try:
        with torch.no_grad():
            got = lm(ids, attention_mask = am)
    finally:
        pre.remove(), post.remove(), tap.remove()
        setattr(lm.model, dps._STATE, None)
    assert dps.ENGAGED_COUNT - engaged == 1
    assert dps.LAST_VERIFY["max_rel"] == 0.0
    assert seen[0] == (1, int(am.sum()) - 3 * 40) and seen[1] == ids.shape
    assert torch.equal(got, ref)


def _reward_cls(qualname, body = None):
    def compute_loss(
        self,
        model,
        inputs,
        return_outputs = False,
        num_items_in_batch = None,
    ):
        if body is not None:
            return body(self, model, inputs)
        return ("loss", model)

    compute_loss.__qualname__ = qualname
    return type(qualname.split(".")[0], (), {"compute_loss": compute_loss})


def test_wrap_reward_trainer_scopes_single_forward_compute_loss(monkeypatch):
    monkeypatch.setattr(dps, "_trl_version", lambda: (1, 19))
    Trl = _reward_cls("RewardTrainer.compute_loss")
    Copy = _reward_cls("_UnslothRewardTrainer.compute_loss")
    Custom = _reward_cls("MyRewardTrainer.compute_loss")

    class Child(Trl):
        pass

    class UnslothReward(Copy):
        pass

    assert dps.wrap_reward_trainer(Custom) == []
    assert dps.wrap_reward_trainer(Child) == ["compute_loss"]
    assert dps.wrap_reward_trainer(UnslothReward) == ["compute_loss"]
    assert getattr(Child.compute_loss, "_unsloth_dpo_prefix_share", False)
    assert not getattr(Trl.compute_loss, "_unsloth_dpo_prefix_share", False)
    first = Child.compute_loss
    dps.wrap_reward_trainer(Child)
    assert Child.compute_loss is first
    assert Child().compute_loss("m", {}) == ("loss", "m")
    monkeypatch.setattr(dps, "_trl_version", lambda: (0, 23))
    assert dps.wrap_reward_trainer(type("Old", (Trl,), {})) == []
    monkeypatch.setattr(dps, "_trl_version", lambda: None)
    assert dps.wrap_reward_trainer(type("Unknown", (Trl,), {})) == []


def test_wrap_reward_trainer_ignores_source_text(monkeypatch):
    import textwrap

    monkeypatch.setattr(dps, "_trl_version", lambda: (1, 19), raising = False)
    namespace = {}
    exec(
        textwrap.dedent(
            """
            class RewardTrainer:
                def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                    rewards_chosen, rewards_rejected = torch.chunk(model(**inputs).logits.squeeze(-1), 2)
                    return model
            """
        ),
        {"torch": torch},
        namespace,
    )
    assert dps.wrap_reward_trainer(
        type("UnslothRewardTrainer", (namespace["RewardTrainer"],), {})
    ) == ["compute_loss"]
    reworded = _reward_cls(
        "RewardTrainer.compute_loss", lambda self, model, inputs: torch.tensor_split(inputs, 2)
    )
    assert dps.wrap_reward_trainer(type("UnslothRewardTrainer", (reworded,), {})) == [
        "compute_loss"
    ]


def test_wrap_reward_trainer_warns_once_on_decline(monkeypatch):
    import warnings

    monkeypatch.setattr(dps, "_trl_version", lambda: (1, 19))
    monkeypatch.setattr(dps, "_REWARD_DECLINE_WARNED", set())
    Custom = _reward_cls("MyRewardTrainer.compute_loss")
    monkeypatch.delenv("UNSLOTH_REWARD_PREFIX_SHARE", raising = False)
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        assert dps.wrap_reward_trainer(Custom) == []
    assert caught == []
    monkeypatch.setenv("UNSLOTH_REWARD_PREFIX_SHARE", "1")
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        assert dps.wrap_reward_trainer(Custom) == []
        assert dps.wrap_reward_trainer(type("Again", (Custom,), {})) == []
    assert len(caught) == 1 and "overridden" in str(caught[0].message)


def test_reward_share_engages_on_installed_trl(monkeypatch):
    trl = pytest.importorskip("trl")
    from trl import RewardTrainer

    from packaging.version import Version

    if Version(trl.__version__).release[:2] < (0, 24):
        pytest.skip(f"TRL {trl.__version__} runs two reward forwards")
    entered = []

    @contextlib.contextmanager
    def fake_share(
        trainer,
        *models,
        count_padding = False,
    ):
        entered.append(count_padding)
        yield

    monkeypatch.setattr(dps, "preference_prefix_share", fake_share)
    monkeypatch.setenv("UNSLOTH_REWARD_PREFIX_SHARE", "1")
    # An imported unsloth has already wrapped its copy of compute_loss.
    owner = next(k for k in RewardTrainer.__mro__ if "compute_loss" in k.__dict__)
    function = owner.__dict__["compute_loss"]
    while getattr(function, "_unsloth_dpo_prefix_share", False):
        function = function.__wrapped__
    assert function.__qualname__ in (
        "RewardTrainer.compute_loss",
        "_UnslothRewardTrainer.compute_loss",
    )
    base = type(owner.__name__, (owner,), {"compute_loss": function})
    cls = type("UnslothRewardTrainer", (base,), {})
    assert dps.wrap_reward_trainer(cls) == ["compute_loss"]
    assert cls.__dict__["compute_loss"] is not function

    class Model(torch.nn.Module):
        def forward(
            self,
            input_ids,
            attention_mask = None,
            use_cache = None,
        ):
            return types.SimpleNamespace(logits = input_ids.float().sum(-1, keepdim = True))

    model = Model().eval()
    trainer = cls.__new__(cls)
    trainer.__dict__.update(
        model = model,
        args = types.SimpleNamespace(center_rewards_coefficient = None),
        accelerator = types.SimpleNamespace(gather = lambda x: x, gather_for_metrics = lambda x: x),
        _metrics = {"eval": __import__("collections").defaultdict(list)},
        _total_train_tokens = 0,
        _tp_size = 1,
    )
    ids = torch.tensor([[1, 2, 3], [1, 2, 4], [1, 2, 0], [1, 2, 1]])
    loss = trainer.compute_loss(model, {"input_ids": ids, "attention_mask": torch.ones_like(ids)})
    assert entered == [True] and torch.isfinite(loss)


def test_reward_share_is_opt_in(monkeypatch):
    entered = []

    @contextlib.contextmanager
    def fake_share(
        trainer,
        *models,
        count_padding = False,
    ):
        entered.append(count_padding)
        yield

    monkeypatch.setattr(dps, "_trl_version", lambda: (1, 19))
    Reward = _reward_cls(
        "RewardTrainer.compute_loss",
        lambda self, model, inputs: (torch.chunk(inputs, chunks = 2), model)[1],
    )
    monkeypatch.setattr(dps, "preference_prefix_share", fake_share)
    assert dps.wrap_reward_trainer(Reward) == ["compute_loss"]
    monkeypatch.delenv("UNSLOTH_REWARD_PREFIX_SHARE", raising = False)
    assert Reward().compute_loss("m", torch.zeros(2)) == "m" and entered == []
    monkeypatch.setenv("UNSLOTH_REWARD_PREFIX_SHARE", "1")
    assert Reward().compute_loss("m", torch.zeros(2)) == "m" and entered == [True]
