# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""PrefixGrouper on Qwen4 / Qwen4-Exp / Qwen4-MoE must match unshared rows."""

import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

transformers = pytest.importorskip("transformers")
try:
    import transformers.models.qwen4.modeling_qwen4 as qwen4_modeling
    import transformers.models.qwen4_exp.modeling_qwen4_exp as qwen4_exp_modeling
    import transformers.models.qwen4_moe.modeling_qwen4_moe as qwen4_moe_modeling
    from transformers import (
        Qwen4ExpForCausalLM,
        Qwen4ExpTextConfig,
        Qwen4ForCausalLM,
        Qwen4MoeForCausalLM,
        Qwen4MoeTextConfig,
        Qwen4TextConfig,
    )
except Exception:  # pragma: no cover
    pytest.skip("transformers without Qwen4", allow_module_level = True)

import unsloth  # noqa: F401  (unsloth.models.rl holds the tree wrappers)
from unsloth.utils import prefix_grouper as pg
from unsloth.utils import prefix_grouper_hf as pghf
from unsloth.utils import prefix_grouper_kernel as pgk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
assert os.path.abspath(pghf.__file__).startswith(ROOT), pghf.__file__

if not pgk.TORCH_SUPPORTS_PREFIX_GROUPER:
    pytest.skip("flex attention PrefixGrouper needs torch >= 2.7", allow_module_level = True)

DEVICE = torch.device("cpu")
VOCAB = 160
EOS = VOCAB - 1
BUDGET, RATIO = 64, 4
LAYERS = (
    "linear_attention",
    "linear_attention",
    "indexed_attention",
    "linear_attention",
    "indexed_attention",
)
FAMILIES = ("qwen4", "qwen4_exp", "qwen4_moe")
MODELING = {
    "qwen4": qwen4_modeling,
    "qwen4_exp": qwen4_exp_modeling,
    "qwen4_moe": qwen4_moe_modeling,
}


def recurrent_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size = 64,
    initial_state = None,
    output_final_state = False,
    use_qk_l2norm_in_kernel = False,
    **kwargs,
):
    dtype = query.dtype
    if key.shape[2] != value.shape[2]:
        query = query.repeat_interleave(value.shape[2] // key.shape[2], dim = 2)
        key = key.repeat_interleave(value.shape[2] // key.shape[2], dim = 2)
    q, k, v, b, d = (x.transpose(1, 2) for x in (query, key, value, beta, g))
    if use_qk_l2norm_in_kernel:
        q = q * torch.rsqrt((q * q).sum(-1, keepdim = True) + 1e-6)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim = True) + 1e-6)
    q = q * q.shape[-1] ** -0.5
    B, H, T, dk = k.shape
    S = (
        torch.zeros(B, H, dk, v.shape[-1], dtype = dtype, device = q.device)
        if initial_state is None
        else initial_state.to(dtype)
    )
    outs = []
    for t in range(T):
        S = S * d[:, :, t].exp()[..., None, None]
        mem = (S * k[:, :, t, :, None]).sum(-2)
        delta = (v[:, :, t] - mem) * b[:, :, t, None]
        S = S + k[:, :, t, :, None] * delta[:, :, None, :]
        outs.append((S * q[:, :, t, :, None]).sum(-2))
    out = torch.stack(outs, dim = 2).transpose(1, 2).contiguous()
    return out, (S if output_final_state else None)


def _config(
    family,
    ngram_size = 3,
    ple_layer_ids = (1, 4),
    budget = BUDGET,
):
    common = dict(
        vocab_size = VOCAB,
        hidden_size = 64,
        num_hidden_layers = len(LAYERS),
        layer_types = list(LAYERS),
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        linear_num_value_heads = 4,
        linear_num_key_heads = 2,
        linear_key_head_dim = 16,
        linear_value_head_dim = 16,
        linear_conv_kernel_dim = 4,
        max_position_embeddings = 512,
        tie_word_embeddings = False,
        eos_token_id = EOS,
        bos_token_id = EOS,
        hc_count = 2,
        hc_lowrank = 8,
        indexer_n_heads = 2,
        indexer_kv_heads = 1,
        indexer_head_dim = 16,
        indexer_budget = budget,
        indexer_compress_ratio = RATIO,
        rope_parameters = dict(
            rope_type = "default",
            rope_theta = 10000.0,
            partial_rotary_factor = 0.5,
            mrope_section = [1, 1, 0],
            mrope_interleaved = True,
        ),
    )
    if family == "qwen4":
        config = Qwen4TextConfig(intermediate_size = 96, **common)
    else:
        cls = Qwen4ExpTextConfig if family == "qwen4_exp" else Qwen4MoeTextConfig
        config = cls(
            moe_intermediate_size = 32,
            shared_expert_intermediate_size = 32,
            num_experts = 4,
            num_experts_per_tok = 2,
            ngram_size = ngram_size,
            heads_per_ngram = 2,
            ngram_vocab_size_base = 97,
            make_ngram_vocab_size_divisible_by = 8,
            ple_embed_dim = 48,  # divisible by (ngram_size - 1) * heads_per_ngram for ngram_size 2-4
            ple_conv_kernel_size = 4,
            ple_layer_ids = list(ple_layer_ids),
            **common,
        )
    config._attn_implementation = "sdpa"
    return config


def _model(
    family,
    dtype = torch.float64,
    seed = 0,
    std = 0.2,
    **kw,
):
    torch.manual_seed(seed)
    cls = {
        "qwen4": Qwen4ForCausalLM,
        "qwen4_exp": Qwen4ExpForCausalLM,
        "qwen4_moe": Qwen4MoeForCausalLM,
    }[family]
    model = cls(_config(family, **kw)).eval().to(DEVICE, dtype)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1 or p.numel() > 1:
                torch.nn.init.normal_(p, std = std)
    return model


def _groups(
    seed = 1,
    spec = ((40, (7, 12, 5)), (14, (9, 3, 30))),
    eos_rate = 0.0,
):
    g = torch.Generator().manual_seed(seed)

    def draw(n):
        ids = torch.randint(1, VOCAB - 1, (n,), generator = g)
        if eos_rate:
            ids[torch.rand(n, generator = g) < eos_rate] = EOS
        return ids

    return [(draw(P), [draw(r) for r in Rs]) for P, Rs in spec]


def _row_logps(model, prompt, comp):
    ids = torch.cat([prompt, comp]).unsqueeze(0).to(DEVICE)
    logits = model(input_ids = ids, use_cache = False).logits
    P = prompt.numel()
    lp = torch.log_softmax(logits[0, P - 1 : -1].to(torch.float64), dim = -1)
    return lp.gather(-1, comp.to(DEVICE).unsqueeze(-1)).squeeze(-1)


def _stream(groups):
    specs = [(p.numel(), [c.numel() for c in cs]) for p, cs in groups]
    seg, meta = pgk.build_seg_info_multigroup(specs, DEVICE)
    flat, pos = [], []
    for p, cs in groups:
        P = p.numel()
        flat.append(p)
        pos.append(torch.arange(P))
        for c in cs:
            flat.append(c)
            pos.append(torch.arange(P, P + c.numel()))
    return (
        seg,
        meta,
        torch.cat(flat).unsqueeze(0).to(DEVICE),
        torch.cat(pos).unsqueeze(0).to(DEVICE),
    )


def _pg_logps(model, groups):
    seg, meta, ids, position_ids = _stream(groups)
    logits = model(
        input_ids = ids, position_ids = position_ids, prefix_seg_info = seg, use_cache = False
    ).logits
    lp_all = torch.log_softmax(logits[0].to(torch.float64), dim = -1)
    out = []
    for (p, cs), gm in zip(groups, meta):
        rows = []
        for c, (s, e) in zip(cs, gm["suffix_slices"]):
            pred = torch.tensor([gm["prefix_last_index"]] + list(range(s, e - 1)), device = DEVICE)
            rows.append(lp_all[pred].gather(-1, c.to(DEVICE).unsqueeze(-1)).squeeze(-1))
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
            q, k, v, attn_mask = allow.to(q.device), scale = scale, enable_gqa = q.shape[1] != k.shape[1]
        )
        return out.transpose(1, 2).contiguous()

    return kernel, calls


@pytest.fixture
def exact_ops(monkeypatch):
    for module in MODELING.values():
        monkeypatch.setattr(module, "torch_chunk_gated_delta_rule", recurrent_gated_delta_rule)
    monkeypatch.setattr(pgk, "_COMPILE_CHECK_ON", False)
    # Qwen4 upcasts gates, norms and rotary tables to fp32; keep them fp64 or both arms round to fp32.
    to_float, to = torch.Tensor.float, torch.Tensor.to

    def as_fp64(self, *args, **kwargs):
        return to_float(self) if self.is_complex() else to(self, torch.float64)

    def keep_fp64(self, *args, **kwargs):
        target = kwargs.get("dtype", args[0] if args and isinstance(args[0], torch.dtype) else None)
        if target is torch.float32 and self.dtype == torch.float64:
            return self
        return to(self, *args, **kwargs)

    # The MoE routers softmax in fp32 on purpose; in fp64 runs keep that fp64 too.
    softmax = torch.nn.functional.softmax

    def softmax_fp64(
        input,
        *args,
        dtype = None,
        **kwargs,
    ):
        if dtype is torch.float32 and input.dtype == torch.float64:
            dtype = torch.float64
        return softmax(input, *args, dtype = dtype, **kwargs)

    monkeypatch.setattr(torch.Tensor, "float", as_fp64)
    monkeypatch.setattr(torch.Tensor, "to", keep_fp64)
    monkeypatch.setattr(torch.nn.functional, "softmax", softmax_fp64)
    yield monkeypatch


def _grads(model, fn):
    model.zero_grad(set_to_none = True)
    fn().backward()
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def _rel(a, b):
    return float((a - b).norm() / (b.norm() + 1e-300))


def _parity(model, groups):
    g = torch.Generator().manual_seed(9)
    weights = [
        [torch.randn(c.numel(), generator = g, dtype = torch.float64) for c in cs] for _, cs in groups
    ]

    def pg_loss():
        rows = _pg_logps(model, groups)
        return sum((r * w).sum() for rs, ws in zip(rows, weights) for r, w in zip(rs, ws))

    def row_loss():
        return sum(
            (_row_logps(model, p, c) * w).sum()
            for (p, cs), ws in zip(groups, weights)
            for c, w in zip(cs, ws)
        )

    with torch.no_grad():
        pgl = _pg_logps(model, groups)
        worst_lp = max(
            float((r - _row_logps(model, p, c)).abs().max())
            for (p, cs), rows in zip(groups, pgl)
            for c, r in zip(cs, rows)
        )
    g_pg = _grads(model, pg_loss)
    g_row = _grads(model, row_loss)
    assert set(g_pg) == set(g_row) and g_pg
    worst_grad = max(_rel(g_pg[n], g_row[n]) for n in g_row)
    return worst_lp, worst_grad, g_pg


def _use_dense(exact_ops, groups):
    kernel, calls = _dense_reference_kernel(groups)
    exact_ops.setattr(pgk, "flex_shared_prefix_attention", kernel)
    return calls


@pytest.mark.parametrize("family", FAMILIES)
def test_gate_marks_qwen4_and_counts_dispatches(exact_ops, family):
    model = _model(family)
    assert pg.prefix_seg_info_applied(model) is True
    from unsloth.models.rl import _ASYNC_GRPO_TREE_RECURRENT_COUNTS as counts

    groups = _groups()
    calls = _use_dense(exact_ops, groups)
    before, shifts = dict(counts), pghf.PLE_TREE_CALLS["ngram_shift"]
    with torch.no_grad():
        _pg_logps(model, groups)
    gdn = sum(t == "linear_attention" for t in LAYERS)
    ple = 0 if family == "qwen4" else len(model.config.ple_layer_ids)
    assert counts["causal_conv1d_fn"] - before["causal_conv1d_fn"] == gdn + ple
    assert counts["torch_chunk_gated_delta_rule"] - before["torch_chunk_gated_delta_rule"] == gdn
    assert pghf.PLE_TREE_CALLS["ngram_shift"] - shifts == ple * 2
    assert len(calls) == len(LAYERS) - gdn
    if family != "qwen4":
        assert getattr(model, pghf.MOE_OK_ATTR, False) is True


def _compile_after_tree_run(exact_ops, model, modeling, model_type):
    """GRPO leaves tree wrappers in the modeling namespace. The next Unsloth compile of this family reads the
    module's functions as their own source, so a wrapper still there would replace the conv and delta rule in
    every model of the family in the process (Qwen4: logits 49% off). It must read the real kernels."""
    import inspect

    from unsloth.models import _utils as unsloth_utils

    import functools

    assert pg.prefix_seg_info_applied(model) is True
    names = ("causal_conv1d_fn", "torch_chunk_gated_delta_rule")
    assert all(getattr(getattr(modeling, n), "_unsloth_tree_recurrent", False) for n in names)
    # Block compile puts a functools.wraps adapter over the conv; zoo's rebind would unwrap it to the tree
    # wrapper and re-decorate that, keeping only the keywords of its (*args, **kwargs) signature.
    tree_conv = modeling.causal_conv1d_fn

    @functools.wraps(tree_conv, updated = ())
    def adapter(*args, **kwargs):
        return tree_conv(*args, **kwargs)

    exact_ops.setattr(modeling, "causal_conv1d_fn", adapter)
    seen = {}

    def compile_family(model_type, **kwargs):
        seen[model_type] = {n: getattr(modeling, n) for n in names}

    for name, value in (
        ("_unsloth_compile_transformers", compile_family),
        ("_run_temporary_patches", lambda *args, **kwargs: None),
        ("_start_layernorm_check", lambda: None),
        ("_finish_layernorm_check", lambda *args: None),
        ("patch_fla_rocm_autotune", lambda: None),
    ):
        exact_ops.setattr(unsloth_utils, name, value)
    unsloth_utils.unsloth_compile_transformers(torch.float32, "tiny", [model_type])
    for name, fn in seen[model_type].items():
        chain = [fn]
        while callable(getattr(chain[-1], "__wrapped__", None)) and len(chain) < 8:
            chain.append(chain[-1].__wrapped__)
        assert not any(getattr(f, "_unsloth_tree_recurrent", False) for f in chain), name
        if inspect.isfunction(fn):  # with `kernels` installed, a Func module
            assert "tree_segment_parents" not in inspect.getsource(fn), name
    # The next tree forward reinstalls them.
    assert pg.prefix_seg_info_applied(model) is True
    assert all(getattr(getattr(modeling, n), "_unsloth_tree_recurrent", False) for n in names)


@pytest.mark.parametrize("family", FAMILIES)
def test_a_later_compile_reads_the_real_kernels(exact_ops, family):
    model = _model(family)
    _compile_after_tree_run(exact_ops, model, MODELING[family], family)
    from unsloth.models.rl import _ASYNC_GRPO_TREE_RECURRENT_COUNTS as counts

    groups = _groups()
    _use_dense(exact_ops, groups)
    before = dict(counts)
    with torch.no_grad():
        _pg_logps(model, groups)
    gdn = sum(t == "linear_attention" for t in LAYERS)
    assert counts["torch_chunk_gated_delta_rule"] - before["torch_chunk_gated_delta_rule"] == gdn


SPECS = [
    ((40, (7, 12, 5)), (14, (9, 3, 30))),
    ((23, (6, 11)), (9, (4, 2))),
    ((30, (5, 1, 9, 13)),),
    (
        (1, (1, 2)),
        (2, (3,)),
        (5, (4, 1)),
    ),
    ((7, (64 - 7, 1)),),
]


@pytest.mark.parametrize(
    "family, spec",
    [("qwen4_moe", spec) for spec in SPECS] + [("qwen4", SPECS[0]), ("qwen4_exp", SPECS[3])],
)
def test_fp64_logps_and_grads_match_unshared_rows(exact_ops, family, spec):
    model = _model(family)
    model.train()
    assert pg.prefix_seg_info_applied(model) is True
    groups = _groups(seed = 3, spec = spec)
    _use_dense(exact_ops, groups)
    worst_lp, worst_grad, g_pg = _parity(model, groups)
    assert any("in_proj_qkv" in n for n in g_pg) and any("q_proj" in n for n in g_pg)
    if family != "qwen4":
        assert any("ple.conv1d" in n for n in g_pg) and any("ngram_embedding" in n for n in g_pg)
    print(
        f"[pg-qwen4] {family} fp64 max |PG - row| logp = {worst_lp:.3e}, grad max rel-L2 = {worst_grad:.3e}"
    )
    assert worst_lp < 1e-10
    assert worst_grad < 1e-10


@pytest.mark.parametrize("ngram_size", [2, 4])
def test_fp64_other_ngram_sizes_and_eos_in_prompts(exact_ops, ngram_size):
    model = _model("qwen4_moe", ngram_size = ngram_size, ple_layer_ids = (1, 2, 4))
    model.train()
    assert pg.prefix_seg_info_applied(model) is True
    groups = _groups(seed = 21, spec = ((12, (5, 3, 9)), (3, (6, 2)), (1, (4,))), eos_rate = 0.25)
    groups[0][0][-1] = EOS
    groups[1][0][-2] = EOS
    _use_dense(exact_ops, groups)
    worst_lp, worst_grad, _ = _parity(model, groups)
    assert worst_lp < 1e-10 and worst_grad < 1e-10


@pytest.mark.parametrize("family", ["qwen4", "qwen4_moe"])
def test_no_leak_across_completions(exact_ops, family):
    model = _model(family)
    assert pg.prefix_seg_info_applied(model) is True
    groups = _groups(seed = 5)
    _use_dense(exact_ops, groups)
    with torch.no_grad():
        base = _pg_logps(model, groups)
        p, cs = groups[0]
        cs2 = list(cs)
        cs2[1] = (cs[1] + 17) % (VOCAB - 2) + 1
        moved = _pg_logps(model, [(p, cs2)] + groups[1:])
    for idx in (0, 2):
        assert torch.allclose(base[0][idx], moved[0][idx], rtol = 0, atol = 1e-12)
    for a, b in zip(base[1], moved[1]):
        assert torch.allclose(a, b, rtol = 0, atol = 1e-12)
    assert not torch.allclose(base[0][1], moved[0][1], rtol = 0, atol = 1e-3)


@pytest.mark.parametrize(
    "broken",
    [
        "flat_ngram",
        "flat_conv",
        "undilated",
    ],
)
def test_parity_catches_a_flat_ple(exact_ops, broken):
    model = _model("qwen4_moe")
    assert pg.prefix_seg_info_applied(model) is True
    groups = _groups(seed = 3, spec = ((10, (6, 5, 7)), (2, (5, 4))))
    _use_dense(exact_ops, groups)
    if broken == "flat_ngram":
        flat = lambda tree, device: torch.arange(
            -1, int(tree["tree_cu_seqlens_q"][-1]) - 1, device = device
        )
        original = pghf.tree_shift_right_ignore_eos

        def shift(token_ids, n, eos, **tree):
            exact_ops.setattr(pghf, "_tree_previous", flat)
            try:
                return original(token_ids, n, eos, **tree)
            finally:
                exact_ops.setattr(pghf, "_tree_previous", previous)

        previous = pghf._tree_previous
        exact_ops.setattr(pghf, "tree_shift_right_ignore_eos", shift)
    elif broken == "flat_conv":
        original = pghf.torch_tree_causal_conv1d

        def conv(
            op,
            hidden_states,
            weight,
            bias = None,
            activation = None,
            dilation = 1,
            **tree,
        ):
            if dilation == 1:
                return original(op, hidden_states, weight, bias, activation, dilation, **tree)
            return op(hidden_states, weight, bias, activation = activation, dilation = dilation)

        exact_ops.setattr(pghf, "torch_tree_causal_conv1d", conv)
    else:
        original = pghf.torch_tree_causal_conv1d
        exact_ops.setattr(
            pghf,
            "torch_tree_causal_conv1d",
            lambda op, h, w, b = None, activation = None, dilation = 1, **tree: original(
                op, h, w, b, activation, 1, **tree
            ),
        )
    with torch.no_grad():
        pgl = _pg_logps(model, groups)
        worst = max(
            float((r - _row_logps(model, p, c)).abs().max())
            for (p, cs), rows in zip(groups, pgl)
            for c, r in zip(cs, rows)
        )
    assert worst > 1e-4, worst


def test_span_past_indexer_budget_is_refused(exact_ops):
    # Past budget // ratio blocks the indexer drops blocks, which the shared-prefix kernel cannot reproduce.
    model = _model("qwen4_moe")
    assert pg.prefix_seg_info_applied(model) is True
    groups = _groups(seed = 3, spec = ((8, (BUDGET + RATIO - 8, 2)),))
    _use_dense(exact_ops, groups)
    with pytest.raises(RuntimeError, match = "indexer budget"):
        with torch.no_grad():
            _pg_logps(model, groups)
    groups = _groups(seed = 3, spec = ((8, (BUDGET + RATIO - 9, 2)),))
    _use_dense(exact_ops, groups)
    worst_lp, _, _ = _parity(model, groups)
    assert worst_lp < 1e-10


def test_dilated_tree_conv_matches_per_row_conv():
    torch.manual_seed(0)
    seg, _ = pgk.build_seg_info_multigroup([(2, [5, 1, 7]), (11, [3, 9])], DEVICE)
    tree = pghf._tree_kwargs(seg, DEVICE)
    C, width, dilation = 6, 4, 3
    x = torch.randn(1, C, int(seg.T), dtype = torch.float64)
    w = torch.randn(C, width, dtype = torch.float64)
    out = pghf.torch_tree_causal_conv1d(None, x, w, None, "silu", dilation, **tree)

    def ref(row):
        y = torch.nn.functional.conv1d(
            row, w.unsqueeze(1), padding = (width - 1) * dilation, groups = C, dilation = dilation
        )
        return torch.nn.functional.silu(y[..., : row.shape[-1]])

    offsets, parents = pghf._tree_segments(tree)
    for s, p in enumerate(parents):
        a, b = offsets[s], offsets[s + 1]
        if p < 0:
            torch.testing.assert_close(out[..., a:b], ref(x[..., a:b]), rtol = 0, atol = 1e-12)
        else:
            pa, pb = offsets[p], offsets[p + 1]
            row = torch.cat([x[..., pa:pb], x[..., a:b]], dim = -1)
            torch.testing.assert_close(out[..., a:b], ref(row)[..., pb - pa :], rtol = 0, atol = 1e-12)


def _swap_ple_conv_class(
    model,
    name,
    base = torch.nn.Conv1d,
):
    cls = type(name, (base,), {"forward": lambda self, x: base.forward(self, x)})
    plas = [m for m in model.modules() if type(m).__name__ in pghf._PLE_FAMILIES]
    assert plas
    for m in plas:
        m.conv1d.__class__ = cls
    return model


def test_zoo_dilated_conv_subclass_keeps_qwen4_on(exact_ops):
    model = _swap_ple_conv_class(_model("qwen4_moe"), "UnslothDilatedDepthwiseConv1d")
    assert pg.prefix_seg_info_applied(model) is True
    groups = _groups(seed = 3, spec = SPECS[0])
    _use_dense(exact_ops, groups)
    worst_lp, worst_grad, _ = _parity(model, groups)
    assert worst_lp < 1e-10
    assert worst_grad < 1e-10


def test_unknown_ple_conv_subclass_keeps_qwen4_off():
    model = _swap_ple_conv_class(_model("qwen4_moe"), "SomeOtherConv1d")
    assert pg.prefix_seg_info_applied(model) is False


def test_kill_switch_keeps_qwen4_off(monkeypatch):
    monkeypatch.setenv(pghf.GDN_ENV, "0")
    assert pg.prefix_seg_info_applied(_model("qwen4_moe")) is False


def test_routing_replay_keeps_qwen4_moe_off(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GRPO_ROUTING_REPLAY", "1")
    assert pg.prefix_seg_info_applied(_model("qwen4_moe")) is False


def test_fp32_real_flex_kernel_matches_rows(monkeypatch):
    # Real flex kernel, not the dense stand-in: its compile probe runs a backward, which CPU flex lacks.
    monkeypatch.setattr(pgk, "_COMPILE_CHECK_ON", False)
    model = _model("qwen4_moe", dtype = torch.float32, std = 0.05)
    assert pg.prefix_seg_info_applied(model) is True
    groups = _groups(seed = 7, spec = ((20, (6, 9)), (5, (4, 3))))
    with torch.no_grad():
        pgl = _pg_logps(model, groups)
        worst = max(
            float((r - _row_logps(model, p, c)).abs().max())
            for (p, cs), rows in zip(groups, pgl)
            for c, r in zip(cs, rows)
        )
    print(f"[pg-qwen4] fp32 flex max |PG - row| logp = {worst:.3e}")
    assert worst < 1e-3


def _stock_conv(fn):
    # Undo the tree wrappers an earlier test left on the module namespace.
    while getattr(fn, "_unsloth_tree_recurrent", False):
        fn = dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in fn.__closure__)))["op"]
    return fn


def test_ple_conv_in_another_namespace_behind_packing_wrapper(exact_ops, monkeypatch):
    from types import FunctionType

    from unsloth.utils import packing

    cls = qwen4_moe_modeling.Qwen4MoeTextPLELayer
    original = cls.__dict__["_short_conv"]
    stock = _stock_conv(qwen4_moe_modeling.causal_conv1d_fn)

    def causal_conv1d_fn(*args, **kwargs):
        return stock(*args, **kwargs)

    space = dict(qwen4_moe_modeling.__dict__, causal_conv1d_fn = causal_conv1d_fn)
    moved = FunctionType(
        original.__code__, space, original.__name__, original.__defaults__, original.__closure__
    )
    monkeypatch.setattr(cls, "_short_conv", moved)
    model = _model("qwen4_moe")
    ples = [m for m in model.modules() if type(m) is cls]
    assert ples
    for m in ples:
        packing._wrap_ple_boundaries(m)
        m._unsloth_varlen = None
    model.train()
    assert pg.prefix_seg_info_applied(model) is True
    assert getattr(space["causal_conv1d_fn"], "_unsloth_tree_recurrent", False)
    groups = _groups(seed = 3, spec = SPECS[0])
    _use_dense(exact_ops, groups)
    worst_lp, worst_grad, _ = _parity(model, groups)
    assert worst_lp < 1e-10
    assert worst_grad < 1e-10


def test_attention_forward_reading_the_indexer_budget(exact_ops, monkeypatch):
    cls = qwen4_moe_modeling.Qwen4MoeTextAttention
    stock = cls.forward
    stock = getattr(stock, pghf._ORIGINAL, stock)
    reads = []

    def budget_forward(self, hidden_states, *args, **kwargs):
        budget = self.indexer.token_budget + self.indexer.compress_ratio
        reads.append(budget)
        if hidden_states.shape[1] > budget:
            raise AssertionError("took the sparse path under PrefixGrouper")
        return stock(self, hidden_states, *args, **kwargs)

    monkeypatch.setattr(cls, "forward", budget_forward)
    model = _model("qwen4_moe")
    model.train()
    assert pg.prefix_seg_info_applied(model) is True
    groups = _groups(seed = 3, spec = SPECS[0])
    _use_dense(exact_ops, groups)
    worst_lp, worst_grad, _ = _parity(model, groups)
    assert reads
    assert worst_lp < 1e-10
    assert worst_grad < 1e-10
