# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Vocab-parallel RL log-probs / entropy (tp_native.vocab_parallel_log_probs_and_entropy) on a 2-rank gloo CPU world
vs the same untied model in one process in float64: log-probs, entropy, the DPO statistics, and hidden-state /
lm_head / LoRA gradients; the GRPO / RLOO, DPO and on-policy distillation scorers route a vocab-parallel head there
and never all-gather the whole logits (VOCAB_PARALLEL_CALLS["gather"] stays 0)."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts
    os.environ["UNSLOTH_ZOO_DISABLE_GPU_INIT"] = (
        "1"  # unsloth_zoo's scorers import on a CPU-only rank
    )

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
        ):  # a nonzero lora_B, so the adapter changes the logits and gets a lora_A gradient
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


def _ref_logits(
    head,
    h,
    temperature = TEMPERATURE,
    scale = SCALE,
    softcap = SOFTCAP,
):
    z = head(h).double()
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


def _case_parity(rank, world, tmp, head):
    from torch.distributed.device_mesh import init_device_mesh

    ref, model = _build(head), _build(head)
    ref = ref.double()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"], config = tpn.TPConfig(vocab_parallel_head = True))
    assert tpn.vocab_parallel_active(_head(model))
    h, t, w_logp, w_ent = _inputs(model)
    out = {}

    # Reference: whole logits in float64.
    hr = h.double().requires_grad_(True)
    z = _ref_logits(_head(ref), hr)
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
    }

    # Vocab-parallel, tiled (3 rows a tile over 10 rows), float32.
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

    # A confident target: 1 - p_t underflows in float32 arithmetic; -expm1(log p) keeps its gradient.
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
    """The RL entry points a trainer uses, on a vocab-parallel head: zoo GRPO scorers, DPO's head and kernels,
    the OPD route, and the GRPO hooked-head check."""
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
    out = {"tp": {}, "ref": {}}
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

    # The unsharded reference runs the same zoo function on the plain (LoRA-merged for "lora") weight.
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
    # A sampler-support option has no vocab-parallel form: one gathered whole weight, still no gathered logits.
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

    # GRPO's hooked-head check (inlined into generated trainers, so run from its source).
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

    # DPO (TRL 0.22 - 0.28 route): the head is admitted and scored without gathered logits.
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

    # On-policy distillation route.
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

    # teacher_model = "base": the head projects with the adapter off, as the teacher's forward ran.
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

    # Terminal tokens: the per-terminal-id path, never a column gather on the sharded weight.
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

    # A user hook on the head keeps GRPO on the head's own forward.
    handle = vp_head.register_forward_hook(lambda mod, args, output: output)
    try:
        out["hooked_with_hook"] = scope["_unsloth_grpo_head_hooked"](tpn._unwrap(model))
    finally:
        handle.remove()

    # Head lookup: a cast of the head's weight resolves to it, a look-alike DTensor of the same layout does not.
    from torch.distributed.tensor import distribute_tensor

    look_alike = distribute_tensor(
        torch.randn(tuple(weight.shape), generator = torch.Generator().manual_seed(9)),
        weight.device_mesh,
        weight.placements,
    ).to(weight.dtype)
    out["head_for_cast"] = tpn.vocab_parallel_head_for(weight.detach().double()) is vp_head
    out["head_for_look_alike"] = tpn.vocab_parallel_head_for(look_alike)

    # Entropy gradient on a confident row: [32, 18, 0, -1] split over the ranks, against float64.
    z_full = torch.tensor([[32.0, 18.0, 0.0, -1.0]])
    width = 4 // world
    z = z_full[:, rank * width : (rank + 1) * width].clone().requires_grad_(True)
    target = torch.tensor([2])
    local = target - rank * width
    owned = (local >= 0) & (local < width)
    want = {"entropy": True, "mean_logits": False, "log_sum_sq_probs": False, "is_top1": False}
    _, entropy, *_ = tpn._VocabParallelSoftmaxStats.apply(
        z, torch.where(owned, local, 0), owned, vp_head.__dict__["_unsloth_tp_group"], 4, want
    )
    entropy.sum().backward()
    z64 = z_full.double().requires_grad_(True)
    p64 = torch.log_softmax(z64, -1)
    (-(p64.exp() * p64).sum()).backward()
    out["entropy_grad"] = (z.grad.double(), z64.grad[:, rank * width : (rank + 1) * width])
    return out


CASES = {"parity": _case_parity, "scorers": _case_scorers}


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
):
    actual, expected = actual.double(), expected.double()
    atol = max(1e-6, rtol * float(expected.abs().max()))
    torch.testing.assert_close(actual, expected, rtol = rtol, atol = atol, msg = lambda m: f"{name}: {m}")


@pytest.mark.parametrize("head", ["frozen", "lora", "full"])
def test_vocab_parallel_log_probs_match_float64(head):
    for rank, res in enumerate(_spawn("parity", 2, head = head)):
        assert res["gathers"] == 0
        tp, ref = res["tp"], res["ref"]
        for name in ("logp", "entropy", "hidden_grad", "mean", "lssp"):
            _close(tp[name], ref[name], f"rank {rank} {name}")
        assert torch.equal(tp["top1"], ref["top1"])
        assert set(tp["head_grads"]) == set(ref["head_grads"])
        if head != "frozen":
            assert tp["head_grads"], "the trainable head / LoRA got no gradient"
        for name, grad in ref["head_grads"].items():
            _close(tp["head_grads"][name], grad, f"rank {rank} {name}.grad")
        ref_grad, tp_grad = res["confident"]
        if tp_grad is not None:
            assert ref_grad > 0 and abs(tp_grad - ref_grad) <= 1e-3 * ref_grad, (tp_grad, ref_grad)


@pytest.mark.parametrize("head", ["frozen", "lora"])
def test_rl_scorers_route_a_vocab_parallel_head(head):
    results = _spawn("scorers", 2, head = head)
    for rank, res in enumerate(results):
        assert res["calls"]["gather"] == 0, res["calls"]
        assert res["native_calls"]["weight_gather"] == 0 and res["native_calls"]["log_probs"] >= 5
        assert res["calls"]["weight_gather"] == 1  # only the support_top_k call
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
                _close(hidden_grad, ref_hidden_grad, f"rank {rank} {name} hidden grad", rtol = 1e-4)
            if head == "lora":
                lora = {n: g for n, g in grads.items() if "lora_" in n}
                assert lora, f"{name}: no LoRA gradient on the head"
                ref_lora = {n: g for n, g in ref_grads.items() if "lora_" in n}
                for n in lora:
                    _close(lora[n], ref_lora[n], f"rank {rank} {name} {n}.grad", rtol = 1e-4)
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
        _close(*res["entropy_grad"], "confident-row entropy grad", rtol = 1e-4)
