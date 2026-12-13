# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["UNSLOTH_ZOO_DISABLE_GPU_INIT"] = "1"

import ast  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import QWEN3, build, tpn  # noqa: E402

TEMPERATURE, SCALE, SOFTCAP = 0.7, 0.9, 3.0


def _build(head):
    targets = ["q_proj", "v_proj", "down_proj"] + (["lm_head"] if head == "lora" else [])
    model = build(QWEN3, {}, target_modules = targets)
    lm_head = tpn._unwrap(model).get_output_embeddings()
    if head == "full":
        lm_head.weight.requires_grad_(True)
    if head == "lora":
        with (
            torch.no_grad()
        ):  # nonzero lora_B, else the adapter is a no-op and lora_A gets no gradient
            for p in lm_head.lora_B.parameters():
                p.normal_(0, 0.5)
    return model


def _head(model):
    return tpn._unwrap(model).get_output_embeddings()


def _inputs(
    model,
    rows = 2,
    cols = 5,
    seed = 1,
):
    hidden = tpn._unwrap(model).config.hidden_size
    vocab = _head(model).weight.shape[0]
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(rows, cols, hidden, generator = g) * 2.0
    t = torch.randint(0, vocab, (rows, cols), generator = g)
    w_logp = torch.randn(rows, cols, generator = g)
    w_ent = torch.randn(rows, cols, generator = g)
    return h, t, w_logp, w_ent


def _transform(
    z,
    temperature = TEMPERATURE,
    scale = SCALE,
    softcap = SOFTCAP,
):
    if scale:
        z = z * scale
    if softcap:
        z = softcap * torch.tanh(z / softcap)
    return z / temperature


def _head_grads(model):
    return {
        n: tpn._full(p.grad, p).detach().double().clone()
        for n, p in _head(model).named_parameters()
        if p.grad is not None
    }


# float32 unit roundoff and the probabilistic rounding-error constant (Higham and Mary 2019: a length-K float32
# dot product errs by about lambda * sqrt(K) * u * sum |terms|, lambda a few units with high probability).
_U32, _LAMBDA = 2.0**-24, 8.0


def _vocab_reduction_slack(head, grad_logits, h):
    """Rounding the float32 gradients' reductions over the vocab may add, per element, from the float64 run.

    The hidden gradient sums grad_logits[v] * W[v] (and, through LoRA, grad_logits[v] * lora_B[v]) over every
    vocab id. Its float32 rounding scales with sum |terms|, not with the result: on a token whose terms cancel
    (LoRA: 20x to 70x here) the error relative to the gradient grows, and how much depends on the BLAS kernel's
    summation order (MKL_CBWR=COMPATIBLE or MKL_ENABLE_INSTRUCTIONS=SSE4_2 make it 40x worse than AVX-512).
    A wrong slice, scale or missing LoRA term is a relative error of the gradient itself, far above this.
    """
    g = grad_logits.detach().abs().reshape(-1, grad_logits.shape[-1])
    x = h.detach().double().abs().reshape(-1, h.shape[-1])
    lora = "lora_A" in head._modules
    weight = head.base_layer.weight if lora else head.weight
    hidden = g @ weight.detach().double().abs()
    slack = {}
    if lora:
        A, B = head.lora_A["default"].weight, head.lora_B["default"].weight
        s = head.scaling["default"]
        gb = g @ B.detach().double().abs()
        hidden = hidden + s * gb @ A.detach().double().abs()
        # lora_A.grad = scaling * (grad_logits @ lora_B)^T @ h: the same vocab-long reduction.
        slack["lora_A.default.weight"] = s * gb.T @ x
    slack["hidden_grad"] = hidden.reshape(h.shape)
    factor = _LAMBDA * _U32 * grad_logits.shape[-1] ** 0.5
    return {name: factor * value for name, value in slack.items()}


def _scorer_slack(head, h, t, w_logp, w_ent):
    """Rounding slack for the scorers' gradients, from a float64 upper bound on |d loss / d logits|.

    The scorers weight log p by w_logp and entropy (or mean logits) by w_ent, with or without the logit
    transforms; the sum of the terms' absolute gradients bounds every case. Both sides there are float32.
    """
    y0 = head(h).detach().double()
    slack = {}
    for transform in ((TEMPERATURE, SCALE, SOFTCAP), (1.0, 0.0, 0.0)):
        y = y0.clone().requires_grad_(True)
        z = _transform(y, *transform)
        logp_all = torch.log_softmax(z, -1)
        terms = (
            logp_all.gather(-1, t.unsqueeze(-1)).squeeze(-1),
            -(logp_all.exp() * logp_all).sum(-1),
            z.mean(-1),
        )
        grads = [torch.autograd.grad(term.sum(), y, retain_graph = True)[0].abs() for term in terms]
        bound = w_logp.abs().unsqueeze(-1) * grads[0] + w_ent.abs().unsqueeze(-1) * (
            grads[1] + grads[2]
        )
        for name, value in _vocab_reduction_slack(head, bound, h).items():
            slack[name] = 2 * value if name not in slack else torch.maximum(slack[name], 2 * value)
    return slack


def _case_parity(rank, world, tmp, head):
    from torch.distributed.device_mesh import init_device_mesh

    ref, model = _build(head), _build(head)
    ref = ref.double()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"], config = tpn.TPConfig(vocab_parallel_head = True))
    assert tpn.vocab_parallel_active(_head(model))
    h, t, w_logp, w_ent = _inputs(model)
    out = {}

    hr = h.double().requires_grad_(True)
    y = _head(ref)(hr).double()
    y.retain_grad()
    z = _transform(y)
    logp_all = torch.log_softmax(z, -1)
    logp = logp_all.gather(-1, t.unsqueeze(-1)).squeeze(-1)
    ent = -(logp_all.exp() * logp_all).sum(-1)
    ((logp * w_logp.double()).sum() + (ent * w_ent.double()).sum()).backward()
    out["ref"] = {
        "logp": logp.detach(),
        "entropy": ent.detach(),
        "hidden_grad": hr.grad.detach().clone(),
        "head_grads": _head_grads(ref),
        "mean": z.detach().mean(-1),
        "lssp": torch.logsumexp(2 * logp_all.detach(), -1),
        "top1": z.detach().argmax(-1) == t,
        "slack": _vocab_reduction_slack(_head(ref), y.grad, h),
    }

    gathers = tpn.VOCAB_PARALLEL_CALLS["gather"]
    ht = h.clone().requires_grad_(True)
    stats = tpn.vocab_parallel_log_probs_and_entropy(
        _head(model),
        ht,
        t,
        temperature = TEMPERATURE,
        logit_scale_multiply = SCALE,
        logit_softcapping = SOFTCAP,
        tile_rows = 3,
        return_stats = ("entropy", "mean_logits", "log_sum_sq_probs", "is_top1"),
    )
    ((stats["logps"] * w_logp).sum() + (stats["entropy"] * w_ent).sum()).backward()
    out["tp"] = {
        "logp": stats["logps"].detach().double(),
        "entropy": stats["entropy"].detach().double(),
        "hidden_grad": ht.grad.detach().double().clone(),
        "head_grads": _head_grads(model),
        "mean": stats["mean_logits"].double(),
        "lssp": stats["log_sum_sq_probs"].double(),
        "top1": stats["is_top1"],
    }
    out["gathers"] = tpn.VOCAB_PARALLEL_CALLS["gather"] - gathers
    out["log_probs"] = tpn.VOCAB_PARALLEL_CALLS["log_probs"]

    # confident target: 1 - p_t is lost to float32 rounding; -expm1(log p) must keep its gradient.
    zc = torch.zeros(1, _head(model).weight.shape[0], dtype = torch.float64)
    zc[0, 7] = 25.0
    ref_grad = torch.autograd.functional.jacobian(lambda v: torch.log_softmax(v, -1)[0, 7], zc)[
        0, 7
    ]
    lo, width, vocab = _head(model).__dict__["_unsloth_vocab_rows"]
    local = zc[:, lo : lo + width].float().requires_grad_(True)
    owned = torch.tensor([lo <= 7 < lo + width])
    want = {name: False for name in tpn._VOCAB_STATS}
    lp = tpn._VocabParallelSoftmaxStats.apply(
        local,
        torch.tensor([7 - lo if owned else 0]),
        owned,
        _head(model).__dict__["_unsloth_tp_group"],
        vocab,
        want,
    )[0]
    lp.sum().backward()
    out["confident"] = (float(ref_grad), float(local.grad[0, 7 - lo]) if owned else None)
    return out


def _case_scorers(rank, world, tmp, head):
    from torch.distributed.device_mesh import init_device_mesh

    ref, model = _build(head), _build(head)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"], config = tpn.TPConfig(vocab_parallel_head = True))
    import unsloth_zoo.fused_losses.fused_linear as fused_linear
    import unsloth_zoo.fused_losses.preference_loss as preference_loss
    import unsloth_zoo.rl_replacements as zoo_rl

    vp_head, ref_head = _head(model), _head(ref)
    weight = vp_head.weight
    h, t, w_logp, w_ent = _inputs(model)
    mask = torch.ones_like(t, dtype = torch.bool)
    mask[1, 3:] = False
    out = {"tp": {}, "ref": {}, "slack": _scorer_slack(ref_head, h, t, w_logp, w_ent)}
    start = dict(tpn.VOCAB_PARALLEL_CALLS)

    def run(name, fn, m, lm_weight):
        m.zero_grad(set_to_none = True)
        x = h.clone().requires_grad_(True)
        res = fn(x, lm_weight)
        res = res if isinstance(res, tuple) else (res,)
        loss = sum((r.float() * w).sum() for r, w in zip(res, (w_logp, w_ent)) if r.requires_grad)
        if torch.is_tensor(loss):
            loss.backward()
        grads = {
            n: tpn._full(p.grad, p).detach().clone()
            for n, p in _head(m).named_parameters()
            if p.grad is not None
        }
        side = "tp" if m is model else "ref"
        out[side][name] = (
            tuple(r.detach() for r in res),
            None if x.grad is None else x.grad.detach().clone(),
            grads,
        )

    def ref_weight():
        if head != "lora":
            return ref_head.weight
        A, B = ref_head.lora_A["default"].weight, ref_head.lora_B["default"].weight
        return ref_head.base_layer.weight + (B @ A) * ref_head.scaling["default"]

    cases = {
        "grpo_logps": lambda x, w: zoo_rl.grpo_chunked_hidden_states_logprobs(
            x, w, t, 4, SCALE, 0.0, SOFTCAP, TEMPERATURE
        ),
        "selective": lambda x, w: zoo_rl.chunked_hidden_states_selective_log_softmax(
            x, w, t, 4, SCALE, 0.0, SOFTCAP, TEMPERATURE, fused_linear = False
        ),
        "recompute_entropy": lambda x,
        w: zoo_rl.chunked_hidden_states_selective_log_softmax_recompute(
            x, w, t, 4, SCALE, 0.0, SOFTCAP, TEMPERATURE, return_entropy = True, fused_linear = False
        ),
        "dpo_stats": lambda x, w: fused_linear.fused_linear_logprobs(
            x,
            w,
            t,
            mask = mask,
            return_entropy = True,
            return_mean_logits = True,
            return_log_sum_sq_probs = True,
            return_is_top1 = True,
            entropy_requires_grad = False,
        ),
        "dpo_token_logps": lambda x, w: tuple(
            preference_loss.fused_linear_token_logps(
                x, w, None, t, mask, return_mean_logits = True, return_log_sum_sq_probs = True
            ).values()
        ),
    }
    for name, fn in cases.items():
        run(name, fn, model, weight)
    after_native = dict(tpn.VOCAB_PARALLEL_CALLS)
    # support_top_k has no vocab-parallel form: it gathers the whole weight once, never the logits.
    support = lambda x, w: zoo_rl.chunked_hidden_states_selective_log_softmax(  # noqa: E731
        x, w, t, 4, 0.0, 0.0, 0.0, 1.0, support_top_k = 5, fused_linear = False
    )
    run("support_top_k", support, model, weight)
    cases["support_top_k"] = support
    for name, fn in cases.items():
        run(name, fn, ref, ref_weight())
    out["calls"] = {k: tpn.VOCAB_PARALLEL_CALLS[k] - start[k] for k in start}
    out["native_calls"] = {k: after_native[k] - start[k] for k in start}
    out["fused_route_ok"] = zoo_rl.grpo_fused_route_ok({}, lm_head = weight)
    out["keeps_logits"] = zoo_rl.grpo_scorer_keeps_logits({"support_top_k": 5}, lm_head = weight)
    out["use_fused_linear"] = preference_loss._use_fused_linear(weight)

    # GRPO's hooked-head check is inlined into generated trainers, so load it from source.
    path = os.path.join(os.path.dirname(tpn.__file__), "rl_replacements.py")
    tree = ast.parse(open(path, encoding = "utf-8").read())
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_unsloth_grpo_head_hooked"
    )
    scope = {"torch": torch}
    exec(compile(ast.Module([fn], []), path, "exec"), scope)
    out["hooked_tp"] = scope["_unsloth_grpo_head_hooked"](tpn._unwrap(model))

    import unsloth.models.dpo as dpo

    trainer = types.SimpleNamespace(accelerator = types.SimpleNamespace(unwrap_model = lambda m: m))
    unwrapped, dpo_head = dpo._output_head(trainer, model)
    out["dpo_admitted"] = dpo_head is not None and dpo_head[0] is weight and dpo_head[1] is None
    gathers = tpn.VOCAB_PARALLEL_CALLS["gather"]
    with torch.no_grad():
        lp, mean, lssp = dpo._token_logps(
            h, True, dpo_head, (0.0, 0.0, 0.0), t, mask, want_lssp = True
        )
        stats = dpo._token_logps_and_stats(
            h, True, dpo_head, (0.0, 0.0, 0.0), t, mask, want_lssp = True
        )
    out["dpo_v1"] = (lp, mean, lssp, None if stats is None else stats[0])
    with torch.no_grad():
        zr = ref_head(h).double()
        lr = torch.log_softmax(zr, -1).gather(-1, t.unsqueeze(-1)).squeeze(-1)
        out["dpo_v1_ref"] = (torch.where(mask, lr, 0.0), torch.where(mask, zr.mean(-1), 0.0))

    if "unsloth.models.rl_replacements" not in sys.modules:
        stub = types.ModuleType("unsloth.models.rl_replacements")
        stub._unsloth_pref_logit_transforms = lambda m: (0.0, 0.0, 0.0)
        sys.modules["unsloth.models.rl_replacements"] = stub
    import unsloth.models._on_policy_distillation as opd

    route = opd._vocab_parallel_route(model)
    out["opd_route"] = route is not None and route[0] is vp_head
    if route is not None:
        with torch.no_grad():
            out["opd_logps"] = opd._hidden_state_logps(route, h, t, mask, 1.0)
    out["dpo_opd_gathers"] = tpn.VOCAB_PARALLEL_CALLS["gather"] - gathers

    # teacher_model="base": the teacher's head projects with the adapter off.
    if head == "lora":
        teacher_route = opd._vocab_parallel_route(opd.AdapterOffTeacher(model))
        with torch.no_grad():
            out["opd_teacher_logps"] = opd._hidden_state_logps(teacher_route, h, t, mask, 1.0)
            zb = ref_head.base_layer(h).double()
            lb = torch.log_softmax(zb, -1).gather(-1, t.unsqueeze(-1)).squeeze(-1)
            out["opd_teacher_ref"] = torch.where(mask, lb, 0.0)
    os.environ["UNSLOTH_TP_VOCAB_PARALLEL_LOGPROBS"] = "0"
    try:
        out["opd_route_opt_out"] = opd._vocab_parallel_route(model)
    finally:
        del os.environ["UNSLOTH_TP_VOCAB_PARALLEL_LOGPROBS"]

    prompt = torch.randint(
        0, vp_head.weight.shape[0], (2, 3), generator = torch.Generator().manual_seed(5)
    )
    completion = t[:, :4].clone()
    completion[0, 2] = completion[1, 1] = 7
    cmask = torch.ones_like(completion)
    terminal = torch.tensor([7, 11])
    for side, m in (("tp", model), ("ref", ref)):
        out[f"opd_terminal_{side}"] = opd.score_completion_logps(
            m, prompt, torch.ones_like(prompt), completion, cmask, terminal_ids = terminal
        )

    handle = vp_head.register_forward_hook(lambda mod, args, output: output)
    try:
        out["hooked_with_hook"] = scope["_unsloth_grpo_head_hooked"](tpn._unwrap(model))
    finally:
        handle.remove()

    # a dtype cast of the head's weight resolves to the head; a same-layout look-alike does not.
    from torch.distributed.tensor import distribute_tensor

    look_alike = distribute_tensor(
        torch.randn(tuple(weight.shape), generator = torch.Generator().manual_seed(9)),
        weight.device_mesh,
        weight.placements,
    ).to(weight.dtype)
    out["head_for_cast"] = tpn.vocab_parallel_head_for(weight.detach().double()) is vp_head
    out["head_for_look_alike"] = tpn.vocab_parallel_head_for(look_alike)

    z_full = torch.tensor([[32.0, 18.0, 0.0, -1.0]])
    width = 4 // world
    z = z_full[:, rank * width : (rank + 1) * width].clone().requires_grad_(True)
    target = torch.tensor([2])
    local = target - rank * width
    owned = (local >= 0) & (local < width)
    want = {"entropy": True, "mean_logits": False, "log_sum_sq_probs": False, "is_top1": False}
    _, entropy, *_ = tpn._VocabParallelSoftmaxStats.apply(
        z, local, owned, vp_head.__dict__["_unsloth_tp_group"], 4, want
    )
    entropy.sum().backward()
    z64 = z_full.double().requires_grad_(True)
    p64 = torch.log_softmax(z64, -1)
    (-(p64.exp() * p64).sum()).backward()
    out["entropy_grad"] = (z.grad.double(), z64.grad[:, rank * width : (rank + 1) * width])

    masked_rows = []
    for bad in (float("nan"), float("inf"), float("-inf")):
        for terms in ("logp", "entropy", "both"):
            tile = torch.cat([z.detach(), torch.full_like(z, bad)]).requires_grad_(True)
            lp, ent, *_ = tpn._VocabParallelSoftmaxStats.apply(
                tile,
                local.repeat(2),
                owned.repeat(2),
                vp_head.__dict__["_unsloth_tp_group"],
                4,
                dict(want, entropy = terms != "logp"),
            )
            loss = {"logp": lp, "entropy": ent, "both": lp + ent}[terms][0]
            loss.backward()
            masked_rows.append(
                bool(torch.isfinite(tile.grad).all())
                and int(torch.count_nonzero(tile.grad[1])) == 0
            )
    out["masked_rows_clean"] = masked_rows

    # Tied maxima: argmax takes the lowest id, so only target 0 of [1, 0 | 1, 0] is top-1.
    want = {"entropy": False, "mean_logits": False, "log_sum_sq_probs": False, "is_top1": True}
    z_tie = torch.tensor([[1.0, 0.0, 1.0, 0.0]] * 2)[:, rank * width : (rank + 1) * width]
    tie_targets = torch.tensor([0, 2])
    tie_local = tie_targets - rank * width
    tie_owned = (tie_local >= 0) & (tie_local < width)
    out["tie_top1"] = tpn._VocabParallelSoftmaxStats.apply(
        z_tie, tie_local, tie_owned, vp_head.__dict__["_unsloth_tp_group"], 4, want
    )[4]

    # Keyword calls bind like the zoo helpers' own signatures, on sharded and dense weights.
    with torch.no_grad():
        kw = preference_loss.fused_linear_token_logps(
            hidden_states = h, lm_head_weight = weight, lm_head_bias = None, labels = t, mask = mask
        )["per_token_logps"]
        pos = preference_loss.fused_linear_token_logps(h, weight, None, t, mask)["per_token_logps"]
        dense = preference_loss.linear_mean_logits(hidden_states = h, lm_head_weight = ref_weight())
    out["keyword_calls"] = (kw, pos, dense.shape == t.shape)

    # A backward pre-hook on the head also keeps GRPO and DPO on the head's own forward.
    handle = vp_head.register_full_backward_pre_hook(lambda mod, grad_output: grad_output)
    try:
        out["hooked_with_bwd_pre_hook"] = scope["_unsloth_grpo_head_hooked"](tpn._unwrap(model))
        out["dpo_with_bwd_pre_hook"] = dpo._output_head(trainer, model)[1]
    finally:
        handle.remove()
    out["explicit_fp32"] = tpn._vocab_scorer_dtype(vp_head, weight, True)

    # The same cast weight twice: the second lookup hits the identity cache.
    cast = weight.detach().double()
    out["cast_twice"] = [tpn.vocab_parallel_head_for(cast) is vp_head for _ in range(2)]

    # A detached trainable copy (zoo's offloaded recompute) gets its gradient through the gathered fallback.
    copy = weight.detach().clone().requires_grad_(True)
    lp_copy = zoo_rl.chunked_hidden_states_selective_log_softmax(
        h, copy, t, 4, 0.0, 0.0, 0.0, 1.0, support_top_k = 5, fused_linear = False
    )
    (grad_copy,) = torch.autograd.grad(lp_copy.float().sum(), copy)
    out["copy_grad_norm"] = float(tpn._full(grad_copy, copy).norm())

    # Head LoRA dropout in training keeps GRPO on the head's own forward.
    if head == "lora":
        saved, was_training = vp_head.lora_dropout["default"], vp_head.training
        vp_head.lora_dropout["default"] = torch.nn.Dropout(0.1)
        vp_head.train()
        try:
            out["hooked_with_dropout"] = scope["_unsloth_grpo_head_hooked"](tpn._unwrap(model))
        finally:
            vp_head.lora_dropout["default"] = saved
            vp_head.train(was_training)

    # Kept-set recompute off: the offloaded scorer sees only the base weight, so a LoRA head keeps its forward.
    os.environ["UNSLOTH_GRPO_KEPT_SET_RECOMPUTE"] = "0"
    try:
        out["hooked_kept_set_off"] = scope["_unsloth_grpo_head_hooked"](tpn._unwrap(model))
    finally:
        del os.environ["UNSLOTH_GRPO_KEPT_SET_RECOMPUTE"]
    os.environ["UNSLOTH_TP_VOCAB_PARALLEL_LOGPROBS"] = "0"
    try:
        out["hooked_opt_out"] = scope["_unsloth_grpo_head_hooked"](tpn._unwrap(model))
    finally:
        del os.environ["UNSLOTH_TP_VOCAB_PARALLEL_LOGPROBS"]

    # The gathered fallback merges head LoRA in float32; fp32 flags resolve like the zoo's.
    out["fallback_dtype"] = tpn.vocab_parallel_full_weight(vp_head, weight.dtype).dtype
    out["fp32_flags"] = (
        tpn._vocab_fp32_head(vp_head, {"fp32_lm_head": True}),
        tpn._vocab_fp32_head(vp_head, {"fp32_lm_head": False}),
    )

    # is_top1_half_logits: 1.0 and 1.001 tie once rounded to bfloat16, so target 0 is argmax there only.
    want = {"entropy": False, "mean_logits": False, "log_sum_sq_probs": False, "is_top1": True}
    z_half = torch.tensor([[1.0, 1.001, 0.0, -1.0]])[:, rank * width : (rank + 1) * width]
    half_local = torch.tensor([0]) - rank * width
    half_owned = (half_local >= 0) & (half_local < width)
    group = vp_head.__dict__["_unsloth_tp_group"]
    out["top1_half"] = [
        bool(
            tpn._VocabParallelSoftmaxStats.apply(
                z_half, half_local, half_owned, group, 4, dict(want, top1_dtype = dtype)
            )[4][0]
        )
        for dtype in (None, torch.bfloat16)
    ]

    out["row_cap"] = (tpn._vocab_row_cap(vp_head, 32), tpn._vocab_row_cap(vp_head, 0) > 32)
    os.environ["UNSLOTH_TP_VOCAB_PARALLEL_LOGPROBS"] = "0"
    try:
        out["dpo_opt_out"] = dpo._output_head(trainer, model)[1]
    finally:
        del os.environ["UNSLOTH_TP_VOCAB_PARALLEL_LOGPROBS"]
    with torch.no_grad():
        out["opd_temperature_none"] = (
            opd._hidden_state_logps(route, h, t, mask, None),
            opd._hidden_state_logps(route, h, t, mask, 1.0),
        )

    # RLOO / PPO fused_head: admitted only when asked, then scored per vocab slice.
    import unsloth.models._fused_rl_logprobs as fused_rl

    rl_module = sys.modules["unsloth.models.rl_replacements"]
    for name, value in (
        ("_unsloth_get_model_config", lambda m: getattr(m, "config", None)),
        ("_unsloth_gkd_dense_head", lambda m: None),
        ("_unsloth_text_configs", lambda c: [c]),
        ("_unsloth_pref_returns_hidden_states", lambda m, x, w: x.shape[-1] == w.shape[1]),
    ):
        if not hasattr(rl_module, name):  # the stub above
            setattr(rl_module, name, value)

    out["fused_head_default"] = fused_rl.fused_head(model)[0] is vp_head
    head_info = fused_rl.fused_head(model, vocab_parallel = True)
    out["fused_head_vocab"] = head_info[0] is vp_head
    gathers = tpn.VOCAB_PARALLEL_CALLS["gather"]
    with torch.no_grad():
        rloo = fused_rl.score_hidden_states(model, h, t, 1.0, mask = mask, head_info = head_info)
    out["rloo_logps"] = None if rloo is None else rloo[0]
    out["rloo_gathers"] = tpn.VOCAB_PARALLEL_CALLS["gather"] - gathers
    return out


def _case_padded_opd(rank, world, tmp):
    """A head padded past unpadded_vocab_size, sharded by vocab rows: distillation scores normalize over the logical
    vocabulary, not the padding rows."""
    from torch.distributed.device_mesh import init_device_mesh

    if "unsloth.models.rl_replacements" not in sys.modules:
        stub = types.ModuleType("unsloth.models.rl_replacements")
        stub._unsloth_pref_logit_transforms = lambda m: (0.0, 0.0, 0.0)
        sys.modules["unsloth.models.rl_replacements"] = stub
    import unsloth.models._on_policy_distillation as opd

    ref, model = _build("frozen"), _build("frozen")
    rows = _head(model).weight.shape[0]
    logical = rows - 6
    for m in (ref, model):
        tpn._unwrap(m).config.unpadded_vocab_size = logical
        with torch.no_grad():
            _head(m).weight[logical:] *= 2000  # padding rows that would dominate the softmax
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"], config = tpn.TPConfig(vocab_parallel_head = True))
    g = torch.Generator().manual_seed(3)
    prompt = torch.randint(0, logical, (2, 4), generator = g)
    completion = torch.randint(0, logical, (2, 3), generator = g)
    pmask, cmask = torch.ones_like(prompt), torch.ones_like(completion)
    route = opd._vocab_parallel_route(model)
    out = {"route": route is not None}
    with torch.no_grad():
        out["tp"] = opd.score_completion_logps(model, prompt, pmask, completion, cmask)
        ids = torch.cat([prompt, completion], 1)
        h = tpn._unwrap(ref).model(input_ids = ids).last_hidden_state[:, prompt.shape[1] - 1 : -1]
        lp = torch.log_softmax(_head(ref)(h).double()[..., :logical], -1)
        out["ref"] = lp.gather(-1, completion.unsqueeze(-1)).squeeze(-1)
        if route is not None:  # the hidden-state route an Unsloth forward would take
            out["route_logps"] = opd._hidden_state_logps(
                route, h, completion, torch.ones_like(completion, dtype = torch.bool), 1.0
            )
    return out


def _case_masked_hidden(rank, world, tmp):
    from torch.distributed.device_mesh import init_device_mesh

    model = _build("lora")
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"], config = tpn.TPConfig(vocab_parallel_head = True))
    head = _head(model)
    h, t, w_logp, w_ent = _inputs(model, rows = 1, cols = 3)
    mask = torch.tensor([[True, False, True]])
    out = {}
    for fill in (None, float("nan"), float("inf")):
        model.zero_grad(set_to_none = True)
        x = h.clone()
        if fill is not None:
            x[0, 1] = fill
        x.requires_grad_(True)
        lp, ent = tpn.vocab_parallel_masked_logprobs(
            x, head.weight, t, mask = mask, head = head, return_entropy = True
        )
        ((lp * w_logp).sum() + (ent * w_ent).sum()).backward()
        out[str(fill)] = (
            lp.detach(),
            x.grad.clone(),
            {
                n: tpn._local(p.grad).clone()
                for n, p in head.named_parameters()
                if p.grad is not None
            },
        )
    return out


def _case_full_weight(rank, world, tmp, head):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    model = _build(head)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"], config = tpn.TPConfig(vocab_parallel_head = True))
    vp = _head(model)

    def merged(dtype):
        local = tpn._local(vp.weight)
        local = local.to(dtype) if dtype is not None else local
        if head == "lora":
            A = tpn._local(vp.lora_A["default"].weight).float()
            B = tpn._local(vp.lora_B["default"].weight).float()
            local = local.float() + (B @ A) * vp.scaling["default"]
        return local

    out = {}
    for dtype in (None, torch.float64):
        with torch.no_grad():
            W0 = tpn.vocab_parallel_full_weight(vp, dtype)
            local = merged(dtype)
            parts = [torch.empty_like(local) for _ in range(world)]
            dist.all_gather(parts, local.contiguous())
            whole = torch.cat(parts)
        with torch.inference_mode():
            Wi = tpn.vocab_parallel_full_weight(vp, dtype)
        model.zero_grad(set_to_none = True)
        W = tpn.vocab_parallel_full_weight(vp, dtype)
        rows = W.shape[0] // world
        upstream = torch.randn(W.shape, generator = torch.Generator().manual_seed(11)).to(W.dtype)
        if W.requires_grad:
            (W * upstream).sum().backward()
        got = {
            n: tpn._local(p.grad).clone() for n, p in vp.named_parameters() if p.grad is not None
        }
        # reference: the column-major local gradient the transposed gather handed back
        model.zero_grad(set_to_none = True)
        local = merged(dtype)
        if local.requires_grad:
            local.backward(upstream[rank * rows : (rank + 1) * rows].t().contiguous().t())
        want = {
            n: tpn._local(p.grad).clone() for n, p in vp.named_parameters() if p.grad is not None
        }
        out[str(dtype)] = dict(
            no_grad_row_major = all(w.is_contiguous() and torch.equal(w, whole) for w in (W0, Wi)),
            grad_column_major = W.t().is_contiguous() and torch.equal(W.detach(), whole),
            grads_equal = got.keys() == want.keys()
            and all(torch.equal(got[n], want[n]) for n in got),
            n_grads = len(got),
        )
    return out


def _case_masked_rows(rank, world, tmp, head):
    """DPO-style mask (prompt / padding rows off): only the kept rows are scored, outputs and grads unchanged."""
    from torch.distributed.device_mesh import init_device_mesh

    model = _build(head)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"], config = tpn.TPConfig(vocab_parallel_head = True))
    lm_head = _head(model)
    h, t, w_logp, w_ent = _inputs(model, rows = 2, cols = 6)
    t[1, 5] = -100  # an invalid target inside the mask stays masked
    masks = {
        "prompt": torch.tensor(
            [[False, False, False, True, True, True], [False, False, True, True, True, True]]
        ),
        "dense": torch.ones(2, 6, dtype = torch.bool),
        "empty": torch.zeros(2, 6, dtype = torch.bool),
    }
    out = {}
    for compact in ("1", "0"):
        os.environ["UNSLOTH_TP_VOCAB_CE_COMPACT"] = compact
        for name, mask in masks.items():
            model.zero_grad(set_to_none = True)
            x = h.clone().requires_grad_(True)
            before = tpn.VOCAB_PARALLEL_CALLS["log_prob_rows"]
            lp, ent, mean, lssp, top1 = tpn.vocab_parallel_masked_logprobs(
                x,
                lm_head.weight,
                t,
                mask = mask,
                head = lm_head,
                return_entropy = True,
                return_mean_logits = True,
                return_log_sum_sq_probs = True,
                return_is_top1 = True,
            )
            ((lp * w_logp).sum() + (ent * w_ent).sum() + mean.sum() + lssp.sum()).backward()
            out[(compact, name)] = dict(
                rows = tpn.VOCAB_PARALLEL_CALLS["log_prob_rows"] - before,
                values = [v.detach().clone() for v in (lp, ent, mean, lssp, top1)],
                hidden_grad = x.grad.clone(),
                head_grads = {
                    n: tpn._local(p.grad).clone()
                    for n, p in lm_head.named_parameters()
                    if p.grad is not None
                },
            )
    os.environ.pop("UNSLOTH_TP_VOCAB_CE_COMPACT", None)
    return out


CASES = {
    "parity": _case_parity,
    "scorers": _case_scorers,
    "padded_opd": _case_padded_opd,
    "masked_hidden": _case_masked_hidden,
    "full_weight": _case_full_weight,
    "masked_rows": _case_masked_rows,
}


def _worker(rank, world, port, case, tmp, kwargs):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    finished = False
    try:
        res = CASES[case](rank, world, tmp, **kwargs)
        torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
        finished = True
    finally:
        dist.destroy_process_group()
    if finished:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def _spawn(case, world, **kwargs):
    from tests._rendezvous_port import free_port

    ctx = multiprocessing.get_context("spawn")
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, case, tmp, kwargs))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        codes = [p.exitcode for p in procs]
        assert codes == [0] * world, f"rank exit codes {codes}"
        return [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(world)
        ]


def _close(
    actual,
    expected,
    name,
    rtol = 2e-5,
    slack = None,
):
    actual, expected = actual.double(), expected.double()
    atol = max(1e-6, rtol * float(expected.abs().max()))
    if slack is None:
        torch.testing.assert_close(
            actual, expected, rtol = rtol, atol = atol, msg = lambda m: f"{name}: {m}"
        )
        return
    # per element: the usual tolerance plus the float32 rounding the element's vocab reduction may carry.
    assert actual.shape == expected.shape == slack.shape, (
        name,
        actual.shape,
        expected.shape,
        slack.shape,
    )
    slack = slack.double()
    diff = (actual - expected).abs()
    allowed = atol + rtol * expected.abs() + slack
    # NaN compares False against every bound: reject non-finite values explicitly.
    bad = (
        ~(diff <= allowed)
        | ~torch.isfinite(actual)
        | ~torch.isfinite(expected)
        | ~torch.isfinite(slack)
    )
    assert not bad.any(), (
        f"{name}: {int(bad.sum())} / {diff.numel()} elements off; greatest difference "
        f"{float(diff.max()):.3g}, greatest difference / allowed {float((diff / allowed).max()):.3g}, "
        f"rounding slack up to {float(slack.max()):.3g}"
    )


@pytest.mark.parametrize("head", ["frozen", "lora", "full"])
def test_vocab_parallel_log_probs_match_float64(head):
    for rank, res in enumerate(_spawn("parity", 2, head = head)):
        assert res["gathers"] == 0
        tp, ref = res["tp"], res["ref"]
        slack = ref["slack"]
        for name in ("logp", "entropy", "hidden_grad", "mean", "lssp"):
            _close(tp[name], ref[name], f"rank {rank} {name}", slack = slack.get(name))
        assert torch.equal(tp["top1"], ref["top1"])
        assert set(tp["head_grads"]) == set(ref["head_grads"])
        if head != "frozen":
            assert tp["head_grads"], "the trainable head / LoRA got no gradient"
        for name, grad in ref["head_grads"].items():
            _close(tp["head_grads"][name], grad, f"rank {rank} {name}.grad", slack = slack.get(name))
        ref_grad, tp_grad = res["confident"]
        if tp_grad is not None:
            assert ref_grad > 0 and abs(tp_grad - ref_grad) <= 1e-3 * ref_grad, (tp_grad, ref_grad)


@pytest.mark.parametrize("head", ["frozen", "lora"])
def test_rl_scorers_route_a_vocab_parallel_head(head):
    results = _spawn("scorers", 2, head = head)
    for rank, res in enumerate(results):
        assert res["calls"]["gather"] == 0, res["calls"]
        assert res["native_calls"]["weight_gather"] == 0 and res["native_calls"]["log_probs"] >= 5
        assert res["calls"]["weight_gather"] == 1
        assert res["fused_route_ok"] is False and res["keeps_logits"] is False
        assert res["use_fused_linear"] is True
        assert res["hooked_tp"] is False
        for name, (values, hidden_grad, grads) in res["tp"].items():
            ref_values, ref_hidden_grad, ref_grads = res["ref"][name]
            for i, (a, b) in enumerate(zip(values, ref_values)):
                if a.dtype == torch.bool:
                    assert torch.equal(a, b), f"{name}[{i}]"
                else:
                    _close(a, b, f"rank {rank} {name}[{i}]", rtol = 1e-4)
            if ref_hidden_grad is not None:
                _close(
                    hidden_grad,
                    ref_hidden_grad,
                    f"rank {rank} {name} hidden grad",
                    rtol = 1e-4,
                    slack = res["slack"]["hidden_grad"],
                )
            if head == "lora":
                lora = {n: g for n, g in grads.items() if "lora_" in n}
                assert lora, f"{name}: no LoRA gradient on the head"
                ref_lora = {n: g for n, g in ref_grads.items() if "lora_" in n}
                for n in lora:
                    _close(
                        lora[n],
                        ref_lora[n],
                        f"rank {rank} {name} {n}.grad",
                        rtol = 1e-4,
                        slack = res["slack"].get(n),
                    )
        assert res["dpo_admitted"] and res["opd_route"]
        assert res["dpo_opd_gathers"] == 0
        lp, mean, lssp, stats_lp = res["dpo_v1"]
        _close(lp, res["dpo_v1_ref"][0], "dpo logps", rtol = 1e-4)
        _close(mean, res["dpo_v1_ref"][1], "dpo mean logits", rtol = 1e-4)
        if stats_lp is not None:
            _close(stats_lp, res["dpo_v1_ref"][0], "dpo stats logps", rtol = 1e-4)
        _close(res["opd_logps"], res["dpo_v1_ref"][0], "opd logps", rtol = 1e-4)
        if head == "lora":
            _close(
                res["opd_teacher_logps"],
                res["opd_teacher_ref"],
                "opd base teacher logps",
                rtol = 1e-4,
            )
        assert res["opd_route_opt_out"] is None
        _close(res["opd_terminal_tp"], res["opd_terminal_ref"], "opd terminal logps", rtol = 1e-4)
        assert res["hooked_with_hook"] is True
        assert res["head_for_cast"] is True and res["head_for_look_alike"] is None
        assert res["tie_top1"].tolist() == [True, False]
        kw, pos, dense_ok = res["keyword_calls"]
        assert torch.equal(kw, pos) and dense_ok
        assert res["hooked_with_bwd_pre_hook"] is True and res["dpo_with_bwd_pre_hook"] is None
        assert res["explicit_fp32"] is torch.float32
        assert res["cast_twice"] == [True, True]
        assert res["copy_grad_norm"] > 0
        if head == "lora":
            assert res["hooked_with_dropout"] is True
        assert res["hooked_kept_set_off"] is (head == "lora")
        assert res["hooked_opt_out"] is True  # the opt-out keeps GRPO on the logits route
        if head == "lora":
            assert res["fallback_dtype"] == torch.float32
        assert res["fp32_flags"] == (True, False)
        assert res["top1_half"] == [False, True]
        assert res["row_cap"] == (32, True)
        assert res["dpo_opt_out"] is None
        assert torch.equal(*res["opd_temperature_none"])
        assert res["fused_head_default"] is False and res["fused_head_vocab"] is True
        assert res["rloo_logps"] is not None and res["rloo_gathers"] == 0
        _close(res["rloo_logps"], res["dpo_v1_ref"][0], "rloo logps", rtol = 1e-4)
        _close(*res["entropy_grad"], "confident-row entropy grad", rtol = 1e-4)
        assert all(res["masked_rows_clean"]), res["masked_rows_clean"]


def test_opd_padded_vocab_parallel_head_scores_the_logical_vocab():
    for rank, res in enumerate(_spawn("padded_opd", 2)):
        _close(res["tp"], res["ref"], f"rank {rank} padded opd logps", rtol = 1e-4)
        if res["route"]:
            _close(res["route_logps"], res["ref"], f"rank {rank} padded opd route logps", rtol = 1e-4)
        assert (
            res["route"] is False
        )  # padded: scored from the gathered logits, sliced to the logical width


def test_masked_row_with_nonfinite_hidden_leaves_head_grads_untouched():
    for res in _spawn("masked_hidden", 2):
        clean_lp, clean_x, clean_head = res["None"]
        assert clean_head
        for fill in ("nan", "inf"):
            lp, x_grad, head_grads = res[fill]
            assert torch.equal(lp, clean_lp), fill
            assert torch.equal(x_grad, clean_x), fill
            assert head_grads.keys() == clean_head.keys()
            for name, grad in head_grads.items():
                assert torch.equal(grad, clean_head[name]), (fill, name)


@pytest.mark.parametrize("head", ["frozen", "lora", "full"])
def test_dense_full_weight_gathers_rows_and_keeps_grads_bitwise(head):
    for rank, res in enumerate(_spawn("full_weight", 2, head = head)):
        for dtype, r in res.items():
            assert r["no_grad_row_major"] and r["grad_column_major"] and r["grads_equal"], (
                rank,
                dtype,
                r,
            )
            assert r["n_grads"] == {"frozen": 0, "lora": 2, "full": 1}[head], (rank, dtype, r)


@pytest.mark.parametrize("head", ["frozen", "lora", "full"])
def test_masked_scorer_projects_only_the_kept_rows(head):
    for rank, res in enumerate(_spawn("masked_rows", 2, head = head)):
        # 6 of 12 prompt-mask rows are kept (one more masked by its invalid target); all 12 with compaction off.
        assert res[("1", "prompt")]["rows"] == 6, res[("1", "prompt")]["rows"]
        assert res[("0", "prompt")]["rows"] == 12
        assert res[("1", "dense")]["rows"] == 11 and res[("1", "empty")]["rows"] == 12
        for name in ("prompt", "dense", "empty"):
            new, ref = res[("1", name)], res[("0", name)]
            for i, (a, b) in enumerate(zip(new["values"], ref["values"])):
                if a.dtype == torch.bool:
                    assert torch.equal(a, b), (rank, name, i)
                else:
                    _close(a, b, f"rank {rank} {name} stat {i}", rtol = 1e-5)
            _close(
                new["hidden_grad"], ref["hidden_grad"], f"rank {rank} {name} hidden grad", rtol = 1e-5
            )
            assert new["head_grads"].keys() == ref["head_grads"].keys()
            for n, g in ref["head_grads"].items():
                _close(new["head_grads"][n], g, f"rank {rank} {name} {n}.grad", rtol = 1e-5)
