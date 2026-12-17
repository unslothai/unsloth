# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""PrefixGrouper on Qwen3.5 (gated DeltaNet hybrid) must match unshared rows; in fp64 both arms use exact stand-in kernels."""

import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

transformers = pytest.importorskip("transformers")
try:
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    import transformers.models.qwen3_5.modeling_qwen3_5 as qwen3_5_modeling
except Exception:  # pragma: no cover
    pytest.skip("transformers without Qwen3.5", allow_module_level = True)

import unsloth  # noqa: F401  (unsloth.models.rl holds the tree wrappers)
from unsloth.utils import prefix_grouper as pg
from unsloth.utils import prefix_grouper_hf as pghf
from unsloth.utils import prefix_grouper_kernel as pgk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
assert os.path.abspath(pghf.__file__).startswith(ROOT), pghf.__file__

if not pgk.TORCH_SUPPORTS_PREFIX_GROUPER:
    pytest.skip("flex attention PrefixGrouper needs torch >= 2.7", allow_module_level = True)

CUDA = torch.cuda.is_available() and os.environ.get("PG_TREE_TEST_DEVICE", "") != "cpu"
DEVICE = torch.device("cuda" if CUDA else "cpu")
VOCAB = 128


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
        # Newer transformers (5.24) expands k heads inside the op, as torch_chunk_gated_delta_rule does.
        query = query.repeat_interleave(value.shape[2] // key.shape[2], dim = 2)
        key = key.repeat_interleave(value.shape[2] // key.shape[2], dim = 2)
    q, k, v, b, d = (x.transpose(1, 2) for x in (query, key, value, beta, g))
    if use_qk_l2norm_in_kernel:
        q = q * torch.rsqrt((q * q).sum(-1, keepdim = True) + 1e-6)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim = True) + 1e-6)
    q = q * q.shape[-1] ** -0.5
    B, H, T, dk = k.shape
    dv = v.shape[-1]
    S = (
        torch.zeros(B, H, dk, dv, dtype = dtype, device = q.device)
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
    layer_types = ("linear_attention", "linear_attention", "full_attention", "linear_attention"),
):
    config = Qwen3_5TextConfig(
        vocab_size = VOCAB,
        hidden_size = 64,
        intermediate_size = 96,
        num_hidden_layers = len(layer_types),
        layer_types = list(layer_types),
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        linear_num_value_heads = 4,
        linear_num_key_heads = 2,
        linear_key_head_dim = 16,
        linear_value_head_dim = 16,
        linear_conv_kernel_dim = 4,
        max_position_embeddings = 256,
        tie_word_embeddings = False,
    )
    config._attn_implementation = "sdpa"
    return config


def _model(
    dtype,
    seed = 0,
    std = 0.2,
    **kw,
):
    torch.manual_seed(seed)
    model = Qwen3_5ForCausalLM(_config(**kw)).eval().to(DEVICE, dtype)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() > 1:
                torch.nn.init.normal_(p, std = std)
    return model


def _groups(seed = 1, spec = ((70, (7, 12, 5)), (14, (9, 3, 66)))):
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
    monkeypatch.setattr(
        qwen3_5_modeling, "torch_chunk_gated_delta_rule", recurrent_gated_delta_rule
    )
    monkeypatch.setattr(pgk, "_COMPILE_CHECK_ON", False)
    # Qwen3.5 upcasts gates, norms and rotary tables to fp32; keep them fp64 or both arms round to fp32.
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


def _lora(model):
    from peft import LoraConfig, get_peft_model

    targets = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
        "out_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    peft_model = get_peft_model(
        model, LoraConfig(r = 4, lora_alpha = 8, target_modules = targets, lora_dropout = 0.0)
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


def _rel(a, b):
    return float((a - b).norm() / (b.norm() + 1e-300))


def _parity(
    model,
    groups,
    kernel_patch = None,
):
    g = torch.Generator().manual_seed(9)
    weights = [
        [torch.randn(c.numel(), generator = g, dtype = torch.float64).to(DEVICE) for c in cs]
        for _, cs in groups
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


def test_main_gate_marks_qwen3_5_and_counts_dispatches(exact_ops):
    model = _model(torch.float64)
    assert pg.prefix_seg_info_applied(model) is True
    from unsloth.models.rl import _ASYNC_GRPO_TREE_RECURRENT_COUNTS as counts

    kernel, calls = _dense_reference_kernel(_groups())
    exact_ops.setattr(pgk, "flex_shared_prefix_attention", kernel)
    before = dict(counts)
    with torch.no_grad():
        _pg_logps(model, _groups())
    gdn_layers = sum(t == "linear_attention" for t in model.config.layer_types)
    assert counts["causal_conv1d_fn"] - before["causal_conv1d_fn"] == gdn_layers
    assert (
        counts["torch_chunk_gated_delta_rule"] - before["torch_chunk_gated_delta_rule"]
        == gdn_layers
    )
    assert len(calls) == model.config.num_hidden_layers - gdn_layers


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


def test_a_later_compile_reads_the_real_kernels(exact_ops):
    model = _model(torch.float64)
    _compile_after_tree_run(exact_ops, model, qwen3_5_modeling, "qwen3_5")
    from unsloth.models.rl import _ASYNC_GRPO_TREE_RECURRENT_COUNTS as counts

    groups = _groups()
    kernel, calls = _dense_reference_kernel(groups)
    exact_ops.setattr(pgk, "flex_shared_prefix_attention", kernel)
    before = dict(counts)
    with torch.no_grad():
        _pg_logps(model, groups)
    gdn = sum(t == "linear_attention" for t in model.config.layer_types)
    assert counts["torch_chunk_gated_delta_rule"] - before["torch_chunk_gated_delta_rule"] == gdn


@pytest.mark.parametrize(
    "spec",
    [
        (
            (70, (7, 12, 5)),
            (14, (9, 3, 66)),
        ),
        (
            (1, (1, 2)),
            (3, (1,)),
        ),  # one-token prompt: conv tail is shorter than its window
        ((129, (130, 1, 64)),),
    ],
)
def test_fp64_logps_and_lora_grads_match_unshared_rows(exact_ops, spec):
    model = _lora(_model(torch.float64))
    model.train()
    assert pg.prefix_seg_info_applied(model) is True
    groups = _groups(seed = 3, spec = spec)
    kernel, _ = _dense_reference_kernel(groups)
    exact_ops.setattr(pgk, "flex_shared_prefix_attention", kernel)
    worst_lp, worst_grad, g_pg = _parity(model, groups)
    assert any("in_proj_qkv" in n for n in g_pg) and any("q_proj" in n for n in g_pg)
    print(
        f"[pg-gdn] fp64 {DEVICE.type} max |PG - row| logp = {worst_lp:.3e}, LoRA grad max rel-L2 = {worst_grad:.3e}"
    )
    assert worst_lp < 1e-10
    assert worst_grad < 1e-10


def test_no_leak_across_completions(exact_ops):
    model = _model(torch.float64)
    assert pg.prefix_seg_info_applied(model) is True
    groups = _groups(seed = 5)
    kernel, _ = _dense_reference_kernel(groups)
    exact_ops.setattr(pgk, "flex_shared_prefix_attention", kernel)
    with torch.no_grad():
        base = _pg_logps(model, groups)
        p, cs = groups[0]
        cs2 = list(cs)
        cs2[1] = (cs[1] + 17) % (VOCAB - 1) + 1
        moved = _pg_logps(model, [(p, cs2)] + groups[1:])
    for idx in (0, 2):
        assert torch.allclose(base[0][idx], moved[0][idx], rtol = 0, atol = 1e-12)
    for a, b in zip(base[1], moved[1]):
        assert torch.allclose(a, b, rtol = 0, atol = 1e-12)
    assert not torch.allclose(base[0][1], moved[0][1], rtol = 0, atol = 1e-3)


def test_kill_switch_keeps_hybrids_off(monkeypatch):
    monkeypatch.setenv(pghf.GDN_ENV, "0")
    model = _model(torch.float64)
    assert pg.prefix_seg_info_applied(model) is False


def test_instance_bound_kernels_stay_off():
    model = _model(torch.float64)
    for layer in model.model.layers:
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.chunk_gated_delta_rule = recurrent_gated_delta_rule
    assert pg.prefix_seg_info_applied(model) is False


def test_tree_kwargs_from_signature():
    seg, _ = pgk.build_seg_info_multigroup([(5, [3, 0, 2]), (4, [1])], torch.device("cpu"))
    tree = pghf._tree_kwargs(seg, torch.device("cpu"))
    assert tree["tree_cu_seqlens_q"].tolist() == [0, 5, 8, 10, 14, 15]
    assert tree["tree_segment_parents"].tolist() == [-1, 0, 0, -1, 3]
    assert tree["tree_segment_depths"].tolist() == [0, 1, 1, 0, 1]
    assert tree["tree_level_sizes"] == [2, 3]
    assert tree["tree_n_chunks"] == 5


def _cuda_parity(monkeypatch, dtype):
    torch.backends.cuda.matmul.allow_tf32 = False
    model = _lora(_model(dtype, std = 0.02))
    model.train()
    assert pg.prefix_seg_info_applied(model) is True
    from unsloth.models.rl import _ASYNC_GRPO_TREE_RECURRENT_COUNTS as counts

    groups = _groups(seed = 3)
    before = counts["torch_chunk_gated_delta_rule"]
    worst_lp, worst_grad, g_pg = _parity(model, groups)
    assert counts["torch_chunk_gated_delta_rule"] > before
    monkeypatch.setattr(pghf, "_use_trl_kernel", lambda tensor: False)
    aa_lp, aa_grad, g_aa = _parity(model, groups)
    monkeypatch.undo()
    return worst_lp, worst_grad, aa_lp, aa_grad


@pytest.mark.skipif(not CUDA, reason = "TRL's tree kernels are Triton")
def test_cuda_fp32_runs_the_exact_torch_tree(monkeypatch):
    worst_lp, worst_grad, aa_lp, aa_grad = _cuda_parity(monkeypatch, torch.float32)
    print(
        f"[pg-gdn] cuda fp32 torch tree vs rows: logp {worst_lp:.3e}, grad rel-L2 {worst_grad:.3e}"
    )
    assert worst_lp <= 1e-4 and worst_grad <= 5e-3


@pytest.mark.skipif(not CUDA, reason = "TRL's tree kernels are Triton")
def test_cuda_bf16_trl_tree_kernels_within_aa(monkeypatch):
    worst_lp, worst_grad, aa_lp, aa_grad = _cuda_parity(monkeypatch, torch.bfloat16)
    print(
        f"[pg-gdn] cuda bf16 PG (TRL tree) vs rows: logp {worst_lp:.3e}, grad rel-L2 {worst_grad:.3e}; "
        f"A/A PG (stock kernel per segment) vs rows: logp {aa_lp:.3e}, grad rel-L2 {aa_grad:.3e}"
    )
    assert worst_lp <= max(2 * aa_lp, 1e-2)
    assert worst_grad <= max(2 * aa_grad, 2e-2)


def test_fp64_image_text_checkpoint_runs_text_only(exact_ops):
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    text = _config().to_dict()
    vision = dict(
        depth = 1,
        hidden_size = 32,
        intermediate_size = 64,
        num_heads = 2,
        out_hidden_size = 64,
        patch_size = 4,
        temporal_patch_size = 1,
        spatial_merge_size = 1,
    )
    config = Qwen3_5Config(text_config = text, vision_config = vision)
    config._attn_implementation = "sdpa"
    config.get_text_config()._attn_implementation = "sdpa"
    torch.manual_seed(0)
    model = Qwen3_5ForConditionalGeneration(config).eval().to(DEVICE, torch.float64)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                torch.nn.init.normal_(p, std = 0.2)
    assert pg.prefix_seg_info_applied(model) is True
    groups = _groups(seed = 13, spec = ((20, (5, 9)), (6, (4,))))
    kernel, calls = _dense_reference_kernel(groups)
    exact_ops.setattr(pgk, "flex_shared_prefix_attention", kernel)
    with torch.no_grad():
        pgl = _pg_logps(model, groups)
        worst = max(
            float((r - _row_logps(model, p, c)).abs().max())
            for (p, cs), rows in zip(groups, pgl)
            for c, r in zip(cs, rows)
        )
    assert calls
    print(f"[pg-gdn] fp64 image-text checkpoint max |PG - row| logp = {worst:.3e}")
    assert worst < 1e-10


def test_instance_forward_override_still_routes(exact_ops):
    model = _model(torch.float64)
    for layer in model.model.layers:
        if hasattr(layer, "linear_attn"):
            gdn = layer.linear_attn
            original = gdn.forward

            def forward(
                *args,
                _original = original,
                **kwargs,
            ):
                return _original(*args, **kwargs)

            gdn.forward = forward
    assert pg.prefix_seg_info_applied(model) is True
    groups = _groups(seed = 17, spec = ((30, (8, 5)),))
    kernel, _ = _dense_reference_kernel(groups)
    exact_ops.setattr(pgk, "flex_shared_prefix_attention", kernel)
    with torch.no_grad():
        pgl = _pg_logps(model, groups)
        worst = max(
            float((r - _row_logps(model, p, c)).abs().max())
            for (p, cs), rows in zip(groups, pgl)
            for c, r in zip(cs, rows)
        )
    assert worst < 1e-10


@pytest.mark.skipif(not CUDA, reason = "flex tiles are a CUDA compile option")
@pytest.mark.parametrize("level", [2, 3])
def test_cuda_smaller_flex_tiles_match_default_tiles(monkeypatch, level):
    torch.manual_seed(0)
    seg, _ = pgk.build_seg_info_multigroup([(300, [70, 129, 5]), (40, [64, 1])], DEVICE)
    T = seg.T
    q = torch.randn(1, T, 8, 256, device = DEVICE, dtype = torch.bfloat16)
    k = torch.randn(1, T, 2, 256, device = DEVICE, dtype = torch.bfloat16)
    v = torch.randn(1, T, 2, 256, device = DEVICE, dtype = torch.bfloat16)
    ref = pgk.flex_shared_prefix_attention(q, k, v, seg, scale = 0.0625).float()
    key = (str(q.device), q.dtype, 8, 2, 256, 0.0625)
    monkeypatch.setitem(pgk._TILE_LEVELS, key, level)
    monkeypatch.setattr(pgk, "_ONE_STAGE_KEYS", pgk._ONE_STAGE_KEYS | {key})
    out = pgk.flex_shared_prefix_attention(q, k, v, seg, scale = 0.0625).float()
    assert float((out - ref).abs().max()) < 2e-2
