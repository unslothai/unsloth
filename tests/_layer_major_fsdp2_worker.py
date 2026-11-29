# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""One gloo rank for test_layer_major_fsdp2_gloo.py: layer-major gradient accumulation windows over sharded native
FSDP2 units (tiny Qwen3 / Qwen3-MoE, fp32, reentrant gradient checkpointing, GA 4) against standard accumulation on
the same sharded model. Prints one RANK_REPORT line per rank.

Arms (each builds, shards and trains its own model from the same seed):
- skip: LoRA, standard accumulation without a reduce-scatter until the last micro-batch (UNSLOTH_FSDP2_GA_SYNC=skip,
  the sharded LoRA default); windows must give bitwise losses, gradients and weights after 2 optimizer steps, with
  2 x L + 1 all-gathers per step instead of N x (2 x L) (the root once per micro-batch);
- dropout: the same with attention / LoRA dropout 0.1 (random draws in standard order through the rng plan);
- moe: Qwen3-MoE with the router load-balancing loss, LoRA on attention;
- each: full fine-tuning, standard accumulation reduce-scattering every micro-batch (the sharded full fine-tune
  default); the window reduces once per unit: gradients within the derived floating-point bound;
- dropped_reduce: the provider's per-unit reduce-scatter removed: the comparison must fail;
- rank1_forward_abort / rank1_backward_veto / rank1_commit_veto: one rank stops (forward, before the decoder
  backward, after it); every rank rolls back and runs the step the standard way, bitwise, with no hang."""

import datetime
import importlib.util
import json
import os
import sys
import types

import torch
import torch.distributed as dist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS, GA, PER_RANK, SEQ, LR = 2, 4, 2, 12, 0.5
LAYERS = 4


def load(zoo_dir):
    path = os.path.join(zoo_dir, "unsloth_zoo", "block_swap_layer_major.py")
    spec = importlib.util.spec_from_file_location("unsloth_zoo.block_swap_layer_major", path)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    sys.modules["unsloth_zoo.block_swap_layer_major"] = engine
    pkg = types.ModuleType("unsloth")
    pkg.__path__ = [os.path.join(ROOT, "unsloth")]
    models = types.ModuleType("unsloth.models")
    models.__path__ = [os.path.join(ROOT, "unsloth", "models")]
    sys.modules.setdefault("unsloth", pkg)
    sys.modules.setdefault("unsloth.models", models)
    loaded = {}
    for name, rel in (
        ("unsloth.fsdp2_launch", ("unsloth", "fsdp2_launch.py")),
        ("unsloth.models.fsdp2_native", ("unsloth", "models", "fsdp2_native.py")),
        ("unsloth.models._layer_major_fsdp2", ("unsloth", "models", "_layer_major_fsdp2.py")),
    ):
        spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, *rel))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        loaded[name.rsplit(".", 1)[-1]] = module
    return engine, loaded["fsdp2_native"], loaded["_layer_major_fsdp2"]


def build(
    native,
    kind,
    dropout = 0.0,
    prefetch = 0,
):
    import transformers

    torch.manual_seed(0)
    common = dict(
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = LAYERS,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        vocab_size = 256,
        max_position_embeddings = 128,
        tie_word_embeddings = kind == "full_tied",
        attention_dropout = dropout,
    )
    if kind == "moe":
        cfg = transformers.Qwen3MoeConfig(
            **common,
            moe_intermediate_size = 32,
            num_experts = 4,
            num_experts_per_tok = 2,
            decoder_sparse_step = 1,
            output_router_logits = True,
            router_aux_loss_coef = 0.05,
        )
        model = transformers.Qwen3MoeForCausalLM(cfg)
    else:
        cfg = transformers.Qwen3Config(**common)
        model = transformers.Qwen3ForCausalLM(cfg)
    cfg._attn_implementation = "eager"
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": True})
    if kind == "full_mixed":
        # bfloat16 weights, float32 norms: native FSDP2 keeps the minority dtype replicated, all-reduced through
        # fsdp2_save's gradient hooks (one deferred callback per backward).
        model = model.to(torch.bfloat16)
        for name, module in model.named_modules():
            if "norm" in type(module).__name__.lower():
                module.float()
    if kind not in ("full", "full_mixed", "full_tied"):
        import peft

        targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
        if kind != "moe":
            targets += ["gate_proj", "up_proj", "down_proj"]
        model = peft.get_peft_model(
            model,
            peft.LoraConfig(
                r = 4,
                lora_alpha = 8,
                lora_dropout = dropout,
                init_lora_weights = False,
                target_modules = targets,
            ),
        )
        model.enable_input_require_grads()
    model.train()
    cfg2 = native.FSDP2Config(
        param_dtype = torch.bfloat16 if kind == "full_mixed" else torch.float32,
        fit_layout = False,
        shard_frozen = True,
        device = "cpu",
        forward_prefetch = prefetch,
        backward_prefetch = prefetch,
    )
    sharded = native.shard_model(model, cfg2)
    sharded._lmfsdp2_mixed = kind == "full_mixed"
    return sharded


def batches(step):
    g = torch.Generator().manual_seed(100 + 10 * step + dist.get_rank())
    out = []
    for _ in range(GA):
        ids = torch.randint(3, 256, (PER_RANK, SEQ), generator = g)
        mask = torch.ones_like(ids)
        mask[0, SEQ - 1 - int(torch.randint(0, 4, (1,), generator = g)) :] = 0
        out.append(
            {"input_ids": ids, "attention_mask": mask, "labels": ids.masked_fill(mask == 0, -100)}
        )
    return out


class Counter:
    """FSDP2's all-gathers and reduce-scatters, at the param group's call sites (every torch version)."""

    def __init__(self):
        from torch.distributed.fsdp._fully_shard import _fsdp_param_group as pg

        self.pg, self.gathers, self.reduces = pg, 0, 0
        self.real_ag, self.real_rs = pg.foreach_all_gather, pg.foreach_reduce

        def ag(*a, **k):
            self.gathers += 1
            return self.real_ag(*a, **k)

        def rs(*a, **k):
            self.reduces += 1
            return self.real_rs(*a, **k)

        pg.foreach_all_gather, pg.foreach_reduce = ag, rs

    def close(self):
        self.pg.foreach_all_gather, self.pg.foreach_reduce = self.real_ag, self.real_rs


def full_grads(model):
    from torch.distributed.tensor import DTensor

    out = {}
    for n, p in model.named_parameters():
        if p.requires_grad:
            g = p.grad
            out[n] = (
                None
                if g is None
                else (g.full_tensor() if isinstance(g, DTensor) else g).detach().clone()
            )
    return out


def full_weights(model):
    from torch.distributed.tensor import DTensor
    return {
        n: (p.full_tensor() if isinstance(p, DTensor) else p).detach().clone()
        for n, p in model.named_parameters()
        if p.requires_grad
    }


def micro_loss(model, b, n):
    import contextlib

    # Mixed bfloat16 / float32 weights run under autocast, as a trainer's mixed precision does.
    mixed = getattr(model, "_lmfsdp2_mixed", False)
    with torch.autocast("cpu", dtype = torch.bfloat16) if mixed else contextlib.nullcontext():
        out = model(**b)
        loss = out.loss / n
    loss.backward()
    return loss.detach()


def train(
    engine,
    native,
    lmf,
    kind,
    window,
    sync = "skip",
    dropout = 0.0,
    inject = None,
    prefetch = 0,
):
    model = build(native, kind, dropout = dropout, prefetch = prefetch)
    layers = lmf.fsdp2_decoder_units(model)
    assert layers is not None and len(layers) == LAYERS
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr = LR)
    counter = Counter()
    engine.layer_major_stats(reset = True)
    for k in lmf.FSDP2_STATS:
        lmf.FSDP2_STATS[k] = 0
    losses, grads, per_step, abort_reasons, why_list = [], [], [], [], []
    rng_cons = None
    torch.manual_seed(1234 + dist.get_rank())
    try:
        for step in range(STEPS):
            bs = batches(step)
            g0, r0 = counter.gathers, counter.reduces
            ran = False
            # A standard first step (FSDP2's lazy init, and the draws each micro-batch makes).
            if window and step > 0:
                blocker = lmf.fsdp2_layer_major_blocker(model, layers)
                assert blocker is None, blocker
                provider = lmf.FSDP2LayerMajorProvider(model, layers)
                plan = [rng_cons] * (GA - 1) if rng_cons is not None else None

                def agree(ok, stage):
                    if inject is not None:
                        ok = inject.vote(ok, stage)
                    t = torch.tensor([int(bool(ok))], dtype = torch.int32)
                    dist.all_reduce(t, op = dist.ReduceOp.MIN)
                    return bool(t.item())

                fns = [lambda b = b: micro_loss(model, b, GA) for b in bs]
                if inject is not None:
                    inject.arm(engine, lmf)
                if sync == "skip":
                    model.set_requires_gradient_sync(False)
                try:
                    res, why = engine.run_layer_major(
                        layers, fns, model = model, agree = agree, rng_plan = plan, provider = provider
                    )
                finally:
                    model.set_requires_gradient_sync(True)
                    if inject is not None:
                        inject.disarm(engine, lmf)
                why_list.append(why)
                if res is not None:
                    ran = True
                    step_losses = [float(x) for x in res]
            if not ran:
                step_losses = []
                for m, b in enumerate(bs):
                    if sync == "skip":
                        model.set_requires_gradient_sync(m == GA - 1)
                    before = engine.rng_snapshot()
                    step_losses.append(float(micro_loss(model, b, GA)))
                    if m == 0:
                        rng_cons = engine.rng_consumption(before, engine.rng_snapshot())
                model.set_requires_gradient_sync(True)
            losses.append(step_losses)
            grads.append(full_grads(model))
            per_step.append({"gathers": counter.gathers - g0, "reduces": counter.reduces - r0})
            opt.step()
            opt.zero_grad(set_to_none = True)
    finally:
        counter.close()
    stats = engine.layer_major_stats()
    return {
        "losses": losses,
        "grads": grads,
        "weights": full_weights(model),
        "per_step": per_step,
        "windows": stats["windows"],
        "aborts": stats["aborts"],
        "last_abort": stats["last_abort"],
        "why": why_list,
        "fsdp2": dict(lmf.FSDP2_STATS),
        "draws": None if rng_cons is None else rng_cons != engine.ZERO_CONSUMPTION,
        "replicated": sum(
            bool(getattr(p, "_unsloth_grad_all_reduce", False)) for p in model.parameters()
        ),
    }


class ForwardAbort:
    """Rank 1 stops at decoder layer 0 of micro-batch 1 (rank-local, before the forward vote): units 2 and 3 are
    not gathered yet there, so rank 1 drains them."""

    def __init__(self):
        self.real = None

    def vote(self, ok, stage):
        return ok

    def arm(self, engine, lmf):
        if dist.get_rank() != 1:
            return
        self.real = engine._Window.layer_call
        real = self.real

        def call(window, layer, orig_call, args, kwargs):
            from unsloth_zoo.block_swap_layer_major import _TLS
            if window.index.get(id(layer)) == 0 and getattr(_TLS, "micro", None) == 1:
                window._abort("injected rank-local forward abort")
            return real(window, layer, orig_call, args, kwargs)

        engine._Window.layer_call = call

    def disarm(self, engine, lmf):
        if self.real is not None:
            engine._Window.layer_call = self.real
            self.real = None


class StageVeto(ForwardAbort):
    """Rank 1 votes False at `stage` ("backward": before the decoder backward, "commit": after it)."""

    def __init__(self, stage):
        super().__init__()
        self.stage = stage

    def vote(self, ok, stage):
        return ok and not (dist.get_rank() == 1 and stage == self.stage)

    def arm(self, engine, lmf):
        pass


class DropReduce(ForwardAbort):
    """The provider's reductions removed: units released without a reduce-scatter, and the end of the window with
    reduction off (so the leftover unsharded gradients are not reduced there either)."""

    def arm(self, engine, lmf):
        cls = lmf.FSDP2LayerMajorProvider
        self.real = (cls.backward_end, cls._restore_flags)

        def backward_end(provider, l):
            provider.units[l].reshard()

        def restore_flags(
            provider,
            saved,
            reduce = None,
        ):
            return self.real[1](provider, saved, reduce = False if reduce is True else reduce)

        cls.backward_end, cls._restore_flags = backward_end, restore_flags

    def disarm(self, engine, lmf):
        if self.real is not None:
            cls = lmf.FSDP2LayerMajorProvider
            cls.backward_end, cls._restore_flags = self.real
            self.real = None


def bitwise(a, b):
    def eq(x, y):
        if x is None or y is None:
            return x is y
        return torch.equal(x, y)

    return len(a) == len(b) and all(
        x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x) for x, y in zip(a, b)
    )


def max_diff(a, b):
    return max(
        (
            (x[k] - y[k]).abs().max().item()
            for x, y in zip(a, b)
            for k in x
            if x[k] is not None and y[k] is not None
        ),
        default = 0.0,
    )


def main(zoo_dir):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout = datetime.timedelta(seconds = 300))
    sys.path.insert(0, zoo_dir)
    engine, native, lmf = load(zoo_dir)
    rank = dist.get_rank()
    report = {}

    def compare(name, base, head):
        report[name] = {
            "windows": head["windows"],
            "aborts": head["aborts"],
            "last_abort": head["last_abort"],
            "why": head["why"],
            "fsdp2": head["fsdp2"],
            "base_per_step": base["per_step"],
            "head_per_step": head["per_step"],
            "losses_equal": head["losses"] == base["losses"],
            "grads_bitwise": bitwise(head["grads"], base["grads"]),
            "weights_bitwise": bitwise([head["weights"]], [base["weights"]]),
            "max_grad_diff": max_diff(head["grads"], base["grads"]),
            "max_weight_diff": max_diff([head["weights"]], [base["weights"]]),
            "draws": head.get("draws"),
            "replicated": head.get("replicated"),
        }

    for name, kind, dropout, prefetch in (
        ("skip", "lora", 0.0, 0),
        (
            "prefetch2",
            "lora",
            0.0,
            2,
        ),  # explicit prefetch two units ahead / behind (fsdp2_perf's pre-hooks)
        ("dropout", "lora", 0.1, 0),
        ("moe", "moe", 0.0, 0),
        (
            "full_mixed",
            "full_mixed",
            0.0,
            0,
        ),  # full fine-tuning, reductions deferred to the last micro-batch
    ):
        base = train(engine, native, lmf, kind, window = False, dropout = dropout, prefetch = prefetch)
        head = train(engine, native, lmf, kind, window = True, dropout = dropout, prefetch = prefetch)
        compare(name, base, head)
        if name == "skip":
            skip_base = base
            for arm, inject in (
                ("dropped_reduce", DropReduce()),
                ("rank1_forward_abort", ForwardAbort()),
                ("rank1_backward_veto", StageVeto("backward")),
                ("rank1_commit_veto", StageVeto("commit")),
            ):
                compare(
                    arm, skip_base, train(engine, native, lmf, kind, window = True, inject = inject)
                )
    # Full fine-tuning, reduce-scatter every micro-batch (standard) vs once per unit (window): one optimizer step.
    base = train(engine, native, lmf, "full", window = False, sync = "each")
    head = train(engine, native, lmf, "full", window = True, sync = "each")
    compare("each", base, head)
    report["each"]["bound"] = None
    try:
        # The bound for step 1 (the window step): |g| sums of each rank's micro-batches at step 1's weights.
        sums = each_bound(engine, native, lmf)
        u = 2.0**-24
        n_terms = GA * dist.get_world_size()
        gamma = n_terms * u / (1 - n_terms * u)
        worst, ok = 0.0, True
        g_head, g_base = head["grads"][1], base["grads"][1]
        for k, total in sums.items():
            if g_head.get(k) is None:
                continue
            # Each arm's sum is within gamma * sum|terms| (/ world for FSDP2's average) of the exact one, plus the
            # final division's rounding: the two arms differ by at most twice that.
            diff = (g_head[k] - g_base[k]).abs().reshape(-1)
            bound = 2 * gamma * total / dist.get_world_size() + 2 * u * g_base[k].abs().reshape(-1)
            worst = max(worst, float((diff / bound.clamp_min(1e-30)).max()))
            ok = ok and bool((diff <= bound).all())
        report["each"]["bound"] = {"within": ok, "worst_ratio": worst}
    except Exception as e:  # reported, the test fails on None
        report["each"]["bound_error"] = f"{type(e).__name__}: {e}"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else None
    if out_dir:
        with open(os.path.join(out_dir, f"RANK_REPORT_{rank}.json"), "w") as f:
            json.dump(report, f)
    else:
        print(f"RANK_REPORT {rank} {json.dumps(report)}", flush = True)
    dist.destroy_process_group()


def each_bound(engine, native, lmf):
    """|g| sums (over ranks and micro-batches) at the window step of the "each" arms: replay step 0 the standard
    way, then capture each micro-batch's unreduced gradients of step 1."""
    model = build(native, "full")
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr = LR)
    for b in batches(0):
        micro_loss(model, b, GA)
    opt.step()
    opt.zero_grad(set_to_none = True)
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group as pg

    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    by_id = {id(p): n for n, p in named}
    real = pg.foreach_reduce
    total = {}

    def capture(fsdp_params, unsharded_grads, *a, **k):
        for fp, g in zip(fsdp_params, unsharded_grads):
            name = by_id.get(id(fp.sharded_param))
            if name is not None:
                a_ = g.detach().abs().clone()
                total[name] = a_ if name not in total else total[name] + a_
        return real(fsdp_params, unsharded_grads, *a, **k)

    pg.foreach_reduce = capture
    try:
        for b in batches(1):
            micro_loss(model, b, GA)
    finally:
        pg.foreach_reduce = real
    out = {}
    for n, _ in named:
        if n in total:
            t = total[n].contiguous()
            dist.all_reduce(t)
            out[n] = t.reshape(-1)
    return out


if __name__ == "__main__":
    main(sys.argv[1])
