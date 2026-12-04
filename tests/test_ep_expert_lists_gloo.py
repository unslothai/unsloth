# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Expert parallel over per-expert ModuleList experts (the transformers 4.x MoE layout, the block loops over its
experts itself): gloo CPU, fp32, 2 or 3 ranks, each its own rows, vs one process on all of them. LoRA on every
Linear (attention, routers, shared experts and each routed expert). Loss, every gradient (the per-expert ones
gathered by name), the clipped norm, and the adapter save_pretrained writes on rank 0 (bitwise the one-process
adapter). Runs on the transformers in the environment; families whose experts are fused there are skipped."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    from real_accelerator import hide_accelerators
    hide_accelerators()  # spawned gloo ranks: CPU only, also on GPU / XPU hosts

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))

from test_ep_moe_families_gloo import FAMILIES, _local_config, _rows, _sum_loss  # noqa: E402

_SHARED = ("shared_expert", "shared_experts", "shared_mlp")
SHARED_FAMILIES = ("qwen2_moe", "glm4_moe", "deepseek_v3", "qwen3_next", "hunyuan_v1_moe")

LIST_FAMILIES = (
    "mixtral",
    "olmoe",
    "qwen2_moe",
    "qwen3_moe",
    "glm4_moe",
    "deepseek_v3",
    "qwen3_next",
    "hunyuan_v1_moe",
)


def _modules():
    from test_tp_native_oracle import build, tpn
    from unsloth_models_loader import load_models_module
    return build, tpn, load_models_module("ep_native")


def _spec(family):
    spec = FAMILIES[family]
    return dict(spec) if isinstance(spec, dict) else dict(repo = spec)


def _build(
    build,
    repo,
    overrides,
    gc,
    experts_and_router_only = False,
):
    model = build(repo, overrides = overrides).train()
    if experts_and_router_only:
        for name, p in model.named_parameters():
            p.requires_grad_("lora_" in name and (".experts." in name or ".gate." in name))
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():  # lora_B = 0 would leave every lora_A gradient of the first step at 0
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator = g) * 0.02)
    if gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
        model.enable_input_require_grads()
    return model


def _case_list_family(
    rank,
    world,
    tmp,
    repo = None,
    overrides = None,
    config = None,
    experts = None,
    gc = False,
    experts_and_router_only = False,
    warm = False,
    shared_dropout = False,
):
    import torch.distributed as dist
    from peft import get_peft_model_state_dict
    from torch.distributed.device_mesh import init_device_mesh
    from torch.nn.parallel import DistributedDataParallel

    build, tpn, epn = _modules()
    lists = epn._lists()
    shared_calls = {"ref": 0, "ep": 0}

    def count_shared(model, key):
        # `warm`: one no-grad forward first so pass 1 learns which children it may skip.
        if not warm:
            return
        with torch.no_grad():
            model(input_ids = rows[rank][0], use_cache = False)
        if (
            shared_dropout
        ):  # after the warm forward, as PEFT set_adapter to an adapter with LoRA dropout would
            for block in tpn.moe_blocks_with_experts(model):
                for name in _SHARED:
                    for m in getattr(block, name, torch.nn.Module()).modules():
                        for adapter in list(getattr(m, "lora_dropout", {}).keys()):
                            m.lora_dropout[adapter] = torch.nn.Dropout(0.0).train()
                            m.lora_dropout[
                                adapter
                            ].p = 1e-9  # active, draws randomness, numerically a no-op
        for block in tpn.moe_blocks_with_experts(model):
            for name in _SHARED:
                child = block._modules.get(name)
                if child is not None:
                    child.register_forward_hook(
                        lambda *a: shared_calls.__setitem__(key, shared_calls[key] + 1)
                    )

    if config is not None:
        repo = _local_config(tmp, rank, config)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    ref = _build(build, repo, overrides, gc, experts_and_router_only)
    blocks = tpn.moe_blocks_with_experts(ref)
    if not blocks or any(lists.list_shard_problem(b, world) is not None for b in blocks):
        return {
            "skip": f"no per-expert ModuleList experts here ({[lists.list_shard_problem(b, world) for b in blocks][:1]})"
        }
    vocab = tpn._text_config(ref).vocab_size
    rows = [_rows(vocab, r) for r in range(world)]
    n = sum(int((lab[:, 1:] != -100).sum()) for _, lab in rows)
    count_shared(ref, "ref")
    for ids, lab in rows:
        (_sum_loss(ref, ids, lab) / n).backward()
    ref_calls = shared_calls["ref"]
    want = {k: p.grad.detach().clone() for k, p in ref.named_parameters() if p.grad is not None}
    want_loss = sum(float(_sum_loss(ref, i, lab).detach()) for i, lab in rows) / n
    want_norm = float(
        torch.nn.utils.clip_grad_norm_([p for p in ref.parameters() if p.grad is not None], 1e9)
    )
    want_adapter = {k: v.detach().clone() for k, v in get_peft_model_state_dict(ref).items()}

    model = _build(build, repo, overrides, gc, experts_and_router_only)
    import contextlib
    import io

    printed, device_bytes = io.StringIO(), epn._device_total_bytes
    epn._device_total_bytes = (
        lambda: 2**40
    )  # a GPU the tiny model fits: the rank-0 hint toward data parallel
    try:
        with contextlib.redirect_stdout(printed):
            epn.apply_expert_parallel(model, mesh)
    finally:
        epn._device_total_bytes = device_bytes
    listed = lists.list_blocks(model)
    group = epn._mesh(model).get_group()
    count_shared(model, "ep")
    ddp = DistributedDataParallel(model)
    loss = _sum_loss(ddp, *rows[rank]) * world / n
    loss.backward()
    ep_calls = shared_calls["ep"]
    epn.ep_sync_expert_grads(model)
    value = loss.detach() / world
    dist.all_reduce(value)
    mine = {
        k: p.grad.detach().clone()
        for k, p in model.named_parameters()
        if p.grad is not None and getattr(p, epn._EP, (None,))[0] == lists.LIST
    }
    parts = [None] * world
    dist.all_gather_object(parts, mine, group = group)
    got = {
        k: p.grad.detach().clone()
        for k, p in model.named_parameters()
        if p.grad is not None and k not in mine
    }
    for part in parts:
        got.update(part)
    norm = float(
        epn.ep_clip_grad_norm_(
            [p for p in model.parameters() if p.grad is not None], 1e9, group = group
        )
    )
    out_dir = os.path.join(tmp, "adapter")
    model.save_pretrained(out_dir)
    dist.barrier()
    saved = None
    if rank == 0:
        from safetensors.torch import load_file
        saved = load_file(os.path.join(out_dir, "adapter_model.safetensors"))
    held = sorted(
        {
            int(k.split(".experts.")[1].split(".")[0])
            for k, _ in model.named_parameters()
            if ".experts." in k
        }
    )
    shard = listed[0].__dict__[lists._SHARD]
    return {
        "loss": (float(value), want_loss),
        "norm": (norm, want_norm),
        "grads": (got, want),
        "adapter": (saved, {k: v for k, v in want_adapter.items()}),
        "blocks": len(listed),
        "moe_blocks": len(blocks),
        "held": held,
        "range": (shard.lo, shard.hi, shard.experts),
        "calls": shard.calls,
        "shared_calls": (ep_calls, ref_calls / world),
        "pass1_skips": {k: [n for n, _ in v] for k, v in getattr(shard, "skip", {}).items()},
        "hint": "transformers 4.x per-expert modules" in printed.getvalue(),
    }


def _case_portable(
    rank,
    world,
    tmp,
    repo,
    overrides = None,
):
    """Resume on another layout (portable_resume) with per-expert modules: the 1-GPU optimizer state gathered from
    an ep 2 step equals one process' after the same step, and a 1-GPU adapter loads into each rank's experts."""
    import torch.distributed as dist
    from peft import get_peft_model_state_dict
    from torch.distributed.device_mesh import init_device_mesh
    from torch.nn.parallel import DistributedDataParallel
    from unsloth_models_loader import load_models_module

    build, tpn, epn = _modules()
    portable = load_models_module("portable_resume")
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    ref = _build(build, repo, overrides, False)
    blocks = tpn.moe_blocks_with_experts(ref)
    if not blocks or epn._lists().list_shard_problem(blocks[0], world) is not None:
        return {"skip": "no per-expert ModuleList experts here"}
    vocab = tpn._text_config(ref).vocab_size
    rows = [_rows(vocab, r) for r in range(world)]
    n = sum(int((lab[:, 1:] != -100).sum()) for _, lab in rows)

    def adam(model):
        return torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr = 1e-2, foreach = False
        )

    ref_opt = adam(ref)
    for ids, lab in rows:
        (_sum_loss(ref, ids, lab) / n).backward()
    ref_opt.step()
    names = {id(p): k for k, p in ref.named_parameters()}
    want = {names[id(p)]: {k: v.clone() for k, v in st.items()} for p, st in ref_opt.state.items()}
    model = _build(build, repo, overrides, False)
    epn.apply_expert_parallel(model, mesh)
    opt = adam(model)
    ddp = DistributedDataParallel(model)
    (_sum_loss(ddp, *rows[rank]) * world / n).backward()
    epn.ep_sync_expert_grads(model)
    opt.step()
    state, why = portable.portable_optimizer_state(model, opt)
    worst, missing = 0.0, []
    if rank == 0:
        got = state["state"]
        missing = sorted(set(want) ^ set(got))
        for k in set(want) & set(got):
            for key in ("exp_avg", "exp_avg_sq"):
                worst = max(worst, float((got[k][key] - want[k][key]).abs().max()))
    ckpt = os.path.join(tmp, "ckpt")
    if rank == 0:
        ref.save_pretrained(ckpt)
    dist.barrier()
    fresh = _build(build, repo, overrides, False)
    epn.apply_expert_parallel(fresh, mesh)
    portable.portable_load_weights(fresh, ckpt)
    ref_sd = {k: v for k, v in ref.named_parameters()}
    load_worst = max(
        float((p.detach() - ref_sd[k].detach()).abs().max())
        for k, p in fresh.named_parameters()
        if p.requires_grad and "lora_" in k
    )
    experts_loaded = sum(
        1 for k, p in fresh.named_parameters() if ".experts." in k and "lora_" in k
    )
    order = [names[id(p)] for p in ref_opt.param_groups[0]["params"]]
    portable_order = state["param_groups"][0]["params"] if rank == 0 else None
    fresh_opt = adam(fresh)
    portable.portable_load_optimizer(fresh, fresh_opt, ref_opt.state_dict())
    fresh_names = {id(p): k for k, p in fresh.named_parameters()}
    positional_worst = max(
        float((st["exp_avg"] - want[fresh_names[id(p)]]["exp_avg"]).abs().max())
        for p, st in fresh_opt.state.items()
    )
    return {
        "why": why,
        "missing": missing,
        "worst": worst,
        "load_worst": load_worst,
        "experts_loaded": experts_loaded,
        "order_ok": portable_order is None or portable_order == order,
        "positional_worst": positional_worst,
        "positional_n": len(fresh_opt.state),
    }


class _RandomRouterMoE(torch.nn.Module):
    """A block that loops its experts, with a sampling router (noise drawn every forward) and dropout inside each
    expert, recording the router's draws: both passes of a forward must draw the same noise."""

    def __init__(
        self,
        E = 4,
        H = 8,
    ):
        super().__init__()
        self.gate = torch.nn.Linear(H, E)
        self.experts = torch.nn.ModuleList(
            torch.nn.Sequential(torch.nn.Linear(H, H), torch.nn.Dropout(0.5)) for _ in range(E)
        )
        self.draws = []

    def forward(self, x):
        noise = torch.rand(x.shape[0], 1)
        self.draws.append(noise.clone())
        top = self.gate(x * (1 + noise)).softmax(-1).topk(2, dim = -1)
        out = torch.zeros_like(x)
        for e in range(len(self.experts)):
            token, slot = torch.where(top.indices == e)
            if token.numel():
                out = out.index_add(
                    0, token, self.experts[e](x[token]) * top.values[token, slot, None]
                )
        return out


def _case_random_router(rank, world, tmp):
    from torch.distributed.device_mesh import init_device_mesh

    _, tpn, epn = _modules()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    torch.manual_seed(0)
    model = torch.nn.Sequential(_RandomRouterMoE()).train()
    epn.apply_expert_parallel(model, mesh)
    block = model[0]
    torch.manual_seed(10 + rank)
    same = []
    for step in range(3):
        block.draws.clear()
        model(torch.randn(6, 8)).sum().backward()
        # Step 0 adds one no-grad pass 1 (skip learning).
        same.append(
            len(block.draws) == (3 if step == 0 else 2)
            and all(torch.equal(block.draws[0], d) for d in block.draws)
        )
    return {"same": same}


def _case_generate(
    rank,
    world,
    tmp,
    repo,
    overrides = None,
):
    """generate under expert parallel: each rank its own prompt and max_new_tokens (rank 1 stops 3 tokens early);
    synced_gpus keeps the finished rank stepping, every rank's tokens equal one process' greedy decode."""
    from torch.distributed.device_mesh import init_device_mesh

    build, tpn, epn = _modules()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    ref = _build(build, repo, overrides, False).eval()
    model = _build(build, repo, overrides, False).eval()
    epn.apply_expert_parallel(model, mesh)
    if not epn._lists().list_blocks(model):
        return {"skip": "fused experts here"}
    vocab = tpn._text_config(ref).vocab_size
    prompt = torch.randint(
        1, vocab, (1, 3 + rank), generator = torch.Generator().manual_seed(40 + rank)
    )
    kw = dict(max_new_tokens = 6 - 3 * rank, do_sample = False, pad_token_id = 0, eos_token_id = None)
    with torch.no_grad():
        want = ref.generate(input_ids = prompt, **kw)
        got = model.generate(input_ids = prompt, **kw)
    return {"want": want, "got": got}


def _gpt_oss_linear_lists(gc = False):
    """A tiny gpt-oss whose experts are unsloth_zoo's GptOssExpertsBnb4bit (the load_in_4bit layout: one fused
    experts call over per-expert Linear lists), here with plain fp32 Linears; LoRA on every Linear."""
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    os.environ.setdefault("UNSLOTH_FORCE_CPU", "1")
    import transformers
    from peft import LoraConfig, get_peft_model

    try:
        from unsloth_zoo.temporary_patches.gpt_oss import GptOssExpertsBnb4bit, GptOssTopKRouter
    except Exception as exc:
        return None, f"unsloth_zoo GptOssExpertsBnb4bit unavailable: {type(exc).__name__}: {exc}"[
            :400
        ]
    config = transformers.GptOssConfig(
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 16,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 16,
        num_local_experts = 4,
        num_experts_per_tok = 2,
        sliding_window = 8,
        layer_types = ["sliding_attention", "full_attention"],
        tie_word_embeddings = False,
    )
    config.dtype = torch.float32
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(config, dtype = torch.float32)
    g = torch.Generator().manual_seed(7)
    for layer in model.model.layers:
        experts = GptOssExpertsBnb4bit(config)
        with torch.no_grad():
            for p in experts.parameters():
                p.copy_(torch.randn(p.shape, generator = g) * 0.1)
        layer.mlp.experts = experts
        # The zoo's router too: its dense [tokens, E] scores are what GptOssExpertsBnb4bit indexes (transformers
        # 5's own router returns [tokens, top_k]).
        router = GptOssTopKRouter(config)
        with torch.no_grad():
            router.weight.copy_(layer.mlp.router.weight)
            router.bias.copy_(layer.mlp.router.bias)
        layer.mlp.router = router
    model = get_peft_model(
        model, LoraConfig(r = 4, lora_alpha = 8, target_modules = "all-linear", init_lora_weights = False)
    )
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator = g) * 0.02)
    if gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
        model.enable_input_require_grads()
    return model.train(), None


def _case_fused_lists(
    rank,
    world,
    tmp,
    gc = False,
):
    import torch.distributed as dist
    from peft import get_peft_model_state_dict
    from torch.distributed.device_mesh import init_device_mesh
    from torch.nn.parallel import DistributedDataParallel

    _, tpn, epn = _modules()
    lists = epn._lists()
    ref, why = _gpt_oss_linear_lists(gc)
    if ref is None:
        return {"skip": why}
    block = tpn.moe_blocks_with_experts(ref)[0]
    assert tpn.expert_shard_problem(block, world).startswith(
        "per-expert Linear lists"
    ), tpn.expert_shard_problem(block, world)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    rows = [_rows(128, r) for r in range(world)]
    n = sum(int((lab[:, 1:] != -100).sum()) for _, lab in rows)
    for ids, lab in rows:
        (_sum_loss(ref, ids, lab) / n).backward()
    want = {k: p.grad.detach().clone() for k, p in ref.named_parameters() if p.grad is not None}
    want_loss = sum(float(_sum_loss(ref, i, lab).detach()) for i, lab in rows) / n
    want_norm = float(
        torch.nn.utils.clip_grad_norm_([p for p in ref.parameters() if p.grad is not None], 1e9)
    )
    want_adapter = {k: v.detach().clone() for k, v in get_peft_model_state_dict(ref).items()}
    model, _ = _gpt_oss_linear_lists(gc)
    epn.ep_refuse_per_expert_lists(model)
    epn.apply_expert_parallel(model, mesh)
    group = epn._mesh(model).get_group()
    ddp = DistributedDataParallel(model)
    loss = _sum_loss(ddp, *rows[rank]) * world / n
    loss.backward()
    value = loss.detach() / world
    dist.all_reduce(value)
    mine = {
        k: p.grad.detach().clone()
        for k, p in model.named_parameters()
        if p.grad is not None and getattr(p, epn._EP, (None,))[0] == lists.LIST
    }
    parts = [None] * world
    dist.all_gather_object(parts, mine, group = group)
    got = {
        k: p.grad.detach().clone()
        for k, p in model.named_parameters()
        if p.grad is not None and k not in mine
    }
    for part in parts:
        got.update(part)
    norm = float(
        epn.ep_clip_grad_norm_(
            [p for p in model.parameters() if p.grad is not None], 1e9, group = group
        )
    )
    out_dir = os.path.join(tmp, "adapter")
    model.save_pretrained(out_dir)
    dist.barrier()
    saved = None
    if rank == 0:
        from safetensors.torch import load_file
        saved = load_file(os.path.join(out_dir, "adapter_model.safetensors"))
    held = sorted(
        {
            int(k.split("_projs.")[1].split(".")[0])
            for k, _ in model.named_parameters()
            if "_projs." in k
        }
    )
    exchange = lists.list_blocks(model)[0].__dict__["_unsloth_tp_expert_shard"]
    return {
        "loss": (float(value), want_loss),
        "norm": (norm, want_norm),
        "grads": (got, want),
        "adapter": (saved, want_adapter),
        "blocks": len(lists.list_blocks(model)),
        "moe_blocks": len(tpn.moe_blocks_with_experts(model)),
        "held": held,
        "range": (exchange.lo, exchange.hi, exchange.experts),
        "calls": exchange.calls,
    }


def _case_fused_lists_idle_rank(
    rank,
    world,
    tmp,
    wide_out = False,
    experts_only = False,
):
    """Rank 1's experts (2, 3) are never routed: AdamW must skip them. wide_out: experts return a wider dtype than the input.
    experts_only: only expert LoRA trains, so the exchanged rows carry no grad."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    _, tpn, epn = _modules()
    lists = epn._lists()
    if wide_out:
        import functools

        os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
        os.environ.setdefault("UNSLOTH_FORCE_CPU", "1")
        from unsloth_zoo.temporary_patches.gpt_oss import GptOssExpertsBnb4bit

        stock = GptOssExpertsBnb4bit.forward

        @functools.wraps(stock)
        def forward(self, *args, **kwargs):
            out = stock(self, *args, **kwargs)
            return out.double() if self.training else out

        GptOssExpertsBnb4bit.forward = forward

    def build():
        model, why = _gpt_oss_linear_lists()
        if model is None:
            return None, why
        with torch.no_grad():
            for layer in model.base_model.model.model.layers:
                layer.mlp.router.bias[2:] = -1e4
                if wide_out:  # the real block's residual keeps the model dtype
                    layer.mlp.register_forward_hook(
                        lambda m, args, out: (out[0].to(args[0].dtype), *out[1:])
                        if isinstance(out, tuple)
                        else out.to(args[0].dtype)
                    )
        if experts_only:
            for k, p in model.named_parameters():
                p.requires_grad_("lora_" in k and ".experts." in k)
        return model, None

    def idle_factors(model):
        return {
            k: p.detach().clone()
            for k, p in model.named_parameters()
            if "lora_" in k and any(f"_projs.{e}." in k for e in (2, 3))
        }

    def step(model, rows, scale):
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr = 1e-2, weight_decay = 0.1
        )
        for _ in range(3):
            opt.zero_grad(set_to_none = True)
            for ids, lab in rows:
                (_sum_loss(model, ids, lab) * scale).backward()
            opt.step()
        return opt

    ref, why = build()
    if ref is None:
        return {"skip": why}
    rows = [_rows(128, r) for r in range(world)]
    n = sum(int((lab[:, 1:] != -100).sum()) for _, lab in rows)
    before = idle_factors(ref)
    with torch.no_grad():
        ref_loss = [float(_sum_loss(ref, ids, lab)) for ids, lab in rows]
    step(ref, rows, 1 / n)
    ref_moved = max(float((p - before[k]).abs().max()) for k, p in idle_factors(ref).items())

    model, _ = build()
    epn.ep_refuse_per_expert_lists(model)
    epn.apply_expert_parallel(
        model, init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    )
    mine_before = idle_factors(model)
    with torch.no_grad():
        loss = float(_sum_loss(model, *rows[rank]))
    opt = step(model, [rows[rank]], 1 / n)
    moved = max(
        (float((p - mine_before[k]).abs().max()) for k, p in idle_factors(model).items()),
        default = 0.0,
    )
    exchange = lists.list_blocks(model)[0].__dict__["_unsloth_tp_expert_shard"]
    stepped = sum(
        int(opt.state[p]["step"]) if p in opt.state else 0
        for k, p in model.named_parameters()
        if "lora_" in k and any(f"_projs.{e}." in k for e in (2, 3))
    )
    return {
        "ref_moved": ref_moved,
        "moved": moved,
        "idle_held": len(idle_factors(model)),
        "stepped": stepped,
        "idle_skips": getattr(exchange, "idle_skips", None),
        "range": (exchange.lo, exchange.hi),
        "loss": (loss, ref_loss[rank]),
    }


def _case_refuse_stacked_read(rank, world, tmp, repo):
    """A block forward that reads an expert's weights instead of calling it is refused on every rank."""
    from torch.distributed.device_mesh import init_device_mesh

    build, tpn, epn = _modules()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    model = _build(build, repo, None, False)
    block = tpn.moe_blocks_with_experts(model)[0]
    if epn._lists().list_shard_problem(block, world) is not None:
        return {"skip": "fused experts here"}
    epn.apply_expert_parallel(model, mesh)
    lists = epn._lists()
    inner = type(block).forward

    def reading(*a, **k):
        _ = block.experts[0].weight_of_a_fused_path
        return inner(block, *a, **k)

    block.forward = lists._list_forward(block.__dict__[lists._SHARD], reading)
    ids, lab = _rows(tpn._text_config(model).vocab_size, rank)
    try:
        model(input_ids = ids, use_cache = False)
        return {"refused": None}
    except RuntimeError as exc:
        return {"refused": str(exc)}


def _worker(rank, world, tmp, case, kwargs):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = 300),
    )
    try:
        res = globals()[case](rank, world, tmp, **kwargs)
    except BaseException as exc:
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-4000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


class _FixedRouterMoE(torch.nn.Module):
    def __init__(
        self,
        active,
        E = 16,
        H = 8,
    ):
        super().__init__()
        self.gate = torch.nn.Linear(H, E)
        self.experts = torch.nn.ModuleList(
            torch.nn.Sequential(
                torch.nn.Linear(H, 2 * H), torch.nn.SiLU(), torch.nn.Linear(2 * H, H)
            )
            for _ in range(E)
        )
        self.active = list(active)

    def forward(self, x):
        t = torch.arange(x.shape[0])
        second = 8 + (t * 3) % 8
        if self.active:
            first = torch.tensor(self.active)[t % len(self.active)]
        else:
            first = 8 + (t * 5 + 1) % 8  # odd vs even offset: never the second expert
        ids = torch.stack((first, second), 1)
        w = self.gate(x).softmax(-1).gather(1, ids)
        out = torch.zeros_like(x)
        for e in range(len(self.experts)):
            token, slot = torch.where(ids == e)
            if token.numel():
                out = out.index_add(0, token, self.experts[e](x[token]) * w[token, slot, None])
        return out


class _CountOps:
    def __init__(self, op):
        from torch.utils._python_dispatch import TorchDispatchMode

        counter = self

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(
                self,
                func,
                types,
                args = (),
                kwargs = None,
            ):
                if func is op:
                    counter.n += 1
                return func(*args, **(kwargs or {}))

        self.n, self.mode = 0, Mode()

    def __enter__(self):
        self.mode.__enter__()
        return self

    def __exit__(self, *exc):
        return self.mode.__exit__(*exc)


def _case_active_experts(rank, world, tmp, active):
    import copy

    from torch.distributed.device_mesh import init_device_mesh

    _, _, epn = _modules()
    lists = epn._lists()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    torch.manual_seed(0)
    model = torch.nn.Sequential(_FixedRouterMoE(active)).train()
    ref = copy.deepcopy(model)
    xs = [
        torch.randn(12, 8, generator = torch.Generator().manual_seed(100 + r)) for r in range(world)
    ]
    proj = torch.randn(12, 8, generator = torch.Generator().manual_seed(7))
    ref_x = [x.clone().requires_grad_() for x in xs]
    ref_out = [ref(x) for x in ref_x]
    sum((y * proj).sum() for y in ref_out).backward()
    epn.apply_expert_parallel(model, mesh)
    block = model[0]
    shard = block.__dict__[lists._SHARD]
    worst = {"out": 0.0, "x": 0.0, "experts": 0.0}
    gathers = []
    for step in range(2):
        for p in model.parameters():
            p.grad = None
        x = xs[rank].clone().requires_grad_()
        with _CountOps(torch.ops.aten.index_select.default) as count:
            out = model(x)
        gathers.append(count.n)
        (out * proj).sum().backward()
        worst["out"] = max(worst["out"], float((out - ref_out[rank]).detach().abs().max()))
        worst["x"] = max(worst["x"], float((x.grad - ref_x[rank].grad).abs().max()))
    routed, grads = [], []
    for e in range(shard.lo, shard.hi):
        mine = block.experts._modules[str(e)]
        want = ref[0].experts[e]
        for p, q in zip(mine.parameters(), want.parameters()):
            assert (p.grad is None) == (q.grad is None), (e, p.grad is None, q.grad is None)
            if q.grad is not None:
                # The ep exchange averages expert grads over ranks, as DDP does for all grads.
                worst["experts"] = max(
                    worst["experts"], float((p.grad - q.grad / world).abs().max())
                )
        if want[0].weight.grad is not None:
            routed.append(e)
    return {
        "worst": worst,
        "routed": routed,
        "list_calls": getattr(shard, "list_calls", 0),
        "range": (shard.lo, shard.hi),
        "gathers": gathers,
    }


def _spawn(
    case,
    world = 2,
    **kwargs,
):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, tmp, case, kwargs)) for r in range(world)
        ]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 600
        while any(p.is_alive() for p in procs) and time.monotonic() < deadline:
            time.sleep(0.2)
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join(30)
        out = []
        for r in range(world):
            path = os.path.join(tmp, f"result_{r}.pt")
            out.append(torch.load(path, weights_only = False) if os.path.exists(path) else None)
        return out


def _check(results, world):
    assert all(r is not None and "error" not in r for r in results), results
    if any("skip" in r for r in results):
        pytest.skip(results[0]["skip"])
    held = []
    for r in results:
        assert r["blocks"] == r["moe_blocks"] >= 1, r
        assert r["calls"] >= 1, r
        got, want = r["loss"]
        assert got == pytest.approx(want, rel = 1e-6), r["loss"]
        got, want = r["norm"]
        assert got == pytest.approx(want, rel = 1e-5), r["norm"]
        got, want = r["grads"]
        assert set(got) == set(want), sorted(set(got) ^ set(want))[:6]
        assert any(".experts." in k and "lora_" in k for k in want)
        for k in want:
            torch.testing.assert_close(got[k], want[k], rtol = 1e-5, atol = 1e-6, msg = k)
        held.append(r["held"])
    lo, hi, E = results[0]["range"]
    assert sorted(e for h in held for e in h) == list(range(E)), held
    saved, want = results[0]["adapter"]
    assert set(saved) == set(want), sorted(set(saved) ^ set(want))[:6]
    for k in want:
        assert torch.equal(saved[k], want[k]), k


@pytest.mark.parametrize("family", LIST_FAMILIES)
def test_ep_expert_lists_match_one_process(family):
    results = _spawn("_case_list_family", **_spec(family))
    _check(results, 2)
    # rank 0 alone points a model that fits one GPU to data parallel / transformers 5
    assert [r["hint"] for r in results] == [True, False], [r["hint"] for r in results]


def test_list_exchange_hint_only_when_the_whole_model_fits_one_gpu(monkeypatch):
    _, _, epn = _modules()
    model = torch.nn.Linear(4, 4)  # 80 bytes of fp32 parameters
    monkeypatch.setattr(epn, "_device_total_bytes", lambda: 1000)
    hint = epn._list_exchange_hint(model, 2, 2)
    assert "2 mixture-of-experts blocks" in hint and "UNSLOTH_EP_SIZE" in hint, hint
    assert (
        epn._list_exchange_hint(model, 0, 2) is None
    )  # fused experts only: no per-expert exchange
    setattr(
        model.weight, epn._EP, ("list", 4, 2)
    )  # a sharded expert tensor counts ep times: 64 * 8 + 16 bytes
    monkeypatch.setattr(epn, "_device_total_bytes", lambda: 800)
    assert epn._list_exchange_hint(model, 2, 8) is None
    assert epn._list_exchange_hint(model, 2, 2) is not None
    monkeypatch.setattr(epn, "_device_total_bytes", lambda: None)  # no GPU to compare with
    assert epn._list_exchange_hint(model, 2, 2) is None


def test_list_exchange_hint_survives_an_unreadable_current_device(monkeypatch):
    # gfx1151 Windows: a CPU-mesh rank whose current device is not a real card raised "Invalid device id" out of
    # apply_expert_parallel; the advisory hint must give none instead.
    _, _, epn = _modules()

    def _invalid(*args, **kwargs):
        raise AssertionError("Invalid device id")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _invalid)
    assert epn._device_total_bytes() is None
    assert epn._list_exchange_hint(torch.nn.Linear(4, 4), 2, 2) is None


@pytest.mark.parametrize("family", ("mixtral", "qwen2_moe"))
def test_ep_expert_lists_with_checkpointing_match_one_process(family):
    _check(_spawn("_case_list_family", gc = True, **_spec(family)), 2)


@pytest.mark.parametrize("family", SHARED_FAMILIES)
@pytest.mark.parametrize("gc", (False, True))
def test_ep_expert_lists_run_the_shared_expert_once(family, gc):
    """After the first forward, pass 1 skips the shared expert: calls and results match one process."""
    if gc and family not in ("qwen2_moe", "deepseek_v3"):
        pytest.skip("checkpointing: two families are enough")
    results = _spawn("_case_list_family", gc = gc, warm = True, **_spec(family))
    _check(results, 2)
    for r in results:
        got, want = r["shared_calls"]
        assert want > 0 and got == want, r["shared_calls"]
        assert any(r["pass1_skips"].values()), r["pass1_skips"]


def test_ep_expert_lists_run_the_shared_expert_in_pass1_while_its_dropout_draws():
    """A shared expert dropout enabled after warmup still runs in pass 1, keeping the RNG in sync."""
    results = _spawn("_case_list_family", warm = True, shared_dropout = True, **_spec("qwen2_moe"))
    _check(results, 2)
    for r in results:
        got, want = r["shared_calls"]
        assert want > 0 and got == 2 * want, r["shared_calls"]


def test_ep_expert_lists_watch_only_shared_expert_children():
    """A router as wide as the hidden size is H to H too, but only the shared expert children are candidates."""
    from unsloth.models import ep_expert_lists as lists

    block = torch.nn.Module()
    block.gate = torch.nn.Linear(4, 4)
    block.shared_expert = torch.nn.Linear(4, 4)
    block.experts = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
    with lists._watch_shapes(block) as found:
        x = torch.randn(3, 4)
        block.gate(x), block.shared_expert(x), block.experts[0](x)
    assert found == {"shared_expert": torch.float32}, found


def test_ep_expert_lists_three_ranks_one_without_experts():
    # 4 experts over 3 ranks: rank 2 holds none but still exchanges.
    _check(_spawn("_case_list_family", world = 3, **_spec("olmoe")), 3)


def test_ep_expert_lists_three_ranks_only_experts_and_routers_train():
    _check(_spawn("_case_list_family", world = 3, experts_and_router_only = True, **_spec("olmoe")), 3)


def test_ep_expert_lists_refuse_a_block_reading_expert_weights():
    results = _spawn("_case_refuse_stacked_read", repo = FAMILIES["mixtral"])
    assert all(r is not None and "error" not in r for r in results), results
    if any("skip" in r for r in results):
        pytest.skip(results[0]["skip"])
    for r in results:
        assert "read `weight_of_a_fused_path` of expert 0 directly" in (r["refused"] or ""), r


@pytest.mark.parametrize("family", ("mixtral", "deepseek_v3"))
def test_ep_expert_lists_generate_with_uneven_lengths_matches_one_process(family):
    results = _spawn("_case_generate", **_spec(family))
    assert all(r is not None and "error" not in r for r in results), results
    if any("skip" in r for r in results):
        pytest.skip(results[0]["skip"])
    for r in results:
        assert torch.equal(r["got"], r["want"]), r


@pytest.mark.parametrize("gc", (False, True))
def test_ep_gpt_oss_linear_lists_match_one_process(gc):
    _check(_spawn("_case_fused_lists", gc = gc), 2)


@pytest.mark.parametrize("wide_out, experts_only", [(False, False), (True, False), (False, True)])
def test_ep_idle_rank_leaves_unrouted_list_experts_untouched_by_adamw(wide_out, experts_only):
    results = _spawn("_case_fused_lists_idle_rank", wide_out = wide_out, experts_only = experts_only)
    assert all(r is not None and "error" not in r for r in results), results
    if any("skip" in r for r in results):
        pytest.skip(f"gpt-oss list experts unavailable: {results[0]['skip']}")
    assert results[0]["ref_moved"] == 0.0
    idle = results[1]
    assert idle["range"] == (2, 4) and idle["idle_held"] > 0
    assert idle["moved"] == 0.0, idle["moved"]
    assert idle["stepped"] == 0, idle["stepped"]
    assert idle["idle_skips"] >= 1
    for r in results:
        assert r["moved"] == 0.0
        got, want = r["loss"]
        assert got == pytest.approx(want, rel = 1e-6), r["loss"]


def test_ep_expert_lists_portable_resume_matches_one_process():
    results = _spawn("_case_portable", **_spec("mixtral"))
    assert all(r is not None and "error" not in r for r in results), results
    if any("skip" in r for r in results):
        pytest.skip(results[0]["skip"])
    assert results[0]["why"] is None and not results[0]["missing"], results[0]
    assert results[0]["worst"] <= 1e-6, results[0]
    for r in results:
        assert r["experts_loaded"] > 0 and r["load_worst"] == 0.0, r
        assert r["order_ok"], r
        assert r["positional_n"] > 0 and r["positional_worst"] == 0.0, r


def test_ep_expert_lists_both_passes_draw_the_same_router_randomness():
    results = _spawn("_case_random_router")
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        assert r["same"] == [True, True, True], r


@pytest.mark.parametrize("active", ((), (3,), tuple(range(8))), ids = ("0", "1", "8"))
def test_ep_expert_lists_assemble_any_number_of_active_local_experts(active):
    results = _spawn("_case_active_experts", active = active)
    assert all(r is not None and "error" not in r for r in results), results
    assert [r["range"] for r in results] == [(0, 8), (8, 16)], results
    assert results[0]["routed"] == list(active), results[0]
    assert results[1]["routed"] == list(range(8, 16)), results[1]
    assert (results[0]["list_calls"] > 0) == bool(active), results[0]
    assert results[1]["list_calls"] > 0, results[1]
    assert results[0]["gathers"] == [1 if active else 0] * 2, results[0]
    assert results[1]["gathers"] == [1, 1], results[1]
    for r in results:
        for what, worst in r["worst"].items():
            assert worst <= 1e-6, (what, r)


def _case_zoo_fast_paths(rank, world, tmp, repo):
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    os.environ.setdefault("UNSLOTH_FORCE_CPU", "1")
    build, tpn, epn = _modules()
    lists = epn._lists()
    try:
        from unsloth_zoo.temporary_patches import moe_grouped_modulelist as zoo
    except Exception as exc:
        return {"skip": f"unsloth_zoo moe_grouped_modulelist unavailable: {type(exc).__name__}"}
    model = _build(build, repo, None, False)
    block = tpn.moe_blocks_with_experts(model)[0]
    spec = zoo._BLOCK_SPECS.get(type(block).__name__)
    if type(block._modules.get("experts")) is not torch.nn.ModuleList:
        return {"skip": "no per-expert ModuleList experts here"}
    if spec is None:
        return {"skip": f"no zoo grouped spec for {type(block).__name__}"}
    before = lists.list_shard_problem(block, world)
    block._orig_moe_forward = block.forward
    grouped = lists.list_shard_problem(block, world)
    del block._orig_moe_forward
    stacked = zoo._stack_block_lora(block, spec)
    return {
        "before": before,
        "grouped": grouped,
        "stacked": stacked,
        "after": lists.list_shard_problem(block, world),
    }


def test_ep_expert_lists_refuse_the_zoo_stacked_lora_and_grouped_forward():
    out = _spawn("_case_zoo_fast_paths", world = 1, repo = FAMILIES["mixtral"])[0]
    assert out is not None and "error" not in out, out
    if "skip" in out:
        pytest.skip(out["skip"])
    assert out["before"] is None, out
    assert "UNSLOTH_MOE_GROUPED=0" in out["grouped"], out
    assert out["stacked"] >= 1, out
    assert "UNSLOTH_MOE_STACKED_LORA=0" in out["after"], out


def test_ep_env_load_keeps_the_zoo_per_expert_paths(monkeypatch):
    _, _, epn = _modules()
    monkeypatch.delenv("UNSLOTH_MOE_STACKED_LORA", raising = False)
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED", "1")
    assert epn.ep_env_load(lambda: "loaded", (), {}, False) == "loaded"
    assert os.environ["UNSLOTH_MOE_STACKED_LORA"] == "0"
    assert os.environ["UNSLOTH_MOE_GROUPED"] == "1"


def test_ep_expert_lists_grouped_experts_only_for_standard_expert_mlps():
    """The grouped local experts take only the 4.x expert MLPs whose forward is down(act(gate(x)) * up(x)), untouched;
    off the GPU (or fp32) every block keeps the per-expert loop and says why."""
    import types

    import transformers.models.qwen3_moe.modeling_qwen3_moe as qwen3_moe
    from transformers import Qwen3MoeConfig
    from unsloth.models import ep_expert_lists as lists

    config = Qwen3MoeConfig(hidden_size = 16, moe_intermediate_size = 8, intermediate_size = 8)
    lst = torch.nn.Module()
    for e in range(4):
        lst.add_module(str(e), qwen3_moe.Qwen3MoeMLP(config, intermediate_size = 8))
    saved = os.environ.pop(lists._GROUPED_ENV, None)  # the caller's kill switch must not leak in
    try:
        shard = types.SimpleNamespace(lo = 2, hi = 4)
        experts, names = lists._grouped_spec(shard, lst, [3, 1])
        assert list(experts) == [lst._modules["2"], lst._modules["3"]]
        assert names == ("gate_proj", "up_proj", "down_proj")
        assert lists._grouped_spec(shard, lst, [3, 1])[0] is experts  # the ModuleList is reused
        # Only experts that received rows: one with none keeps unset gradients, as in the loop.
        assert list(lists._grouped_spec(shard, lst, [0, 2])[0]) == [lst._modules["3"]]
        rows = torch.randn(3, 16)
        assert lists._grouped_locals(shard, lst, rows, torch.arange(3), [2, 1]) is None
        assert shard.grouped_declined == "cpu torch.float32 rows", shard.grouped_declined
        assert lists._grouped_locals(shard, lst, rows, torch.arange(3), [2, 1]) is None
        assert lists._grouped_locals(shard, lst, rows[:0], torch.arange(0), [0, 0]) is None
        assert shard.grouped_declines == {"cpu torch.float32 rows": 2}, shard.grouped_declines
        handle = lst._modules["3"].register_full_backward_hook(lambda *a: None)
        assert "hooks" in lists._grouped_spec(shard, lst, [3, 1])
        handle.remove()
        handle = lst._modules["2"].register_full_backward_pre_hook(lambda *a: None)
        assert "hooks" in lists._grouped_spec(shard, lst, [3, 1])
        handle.remove()
        handle = lst._modules["3"].up_proj.register_full_backward_hook(lambda *a: None)
        assert "projections" in lists._grouped_spec(shard, lst, [3, 1])
        handle.remove()
        handle = torch.nn.modules.module.register_module_full_backward_hook(lambda *a: None)
        try:
            assert "hooks" in lists._grouped_spec(shard, lst, [3, 1])
        finally:
            handle.remove()
        assert not isinstance(lists._grouped_spec(shard, lst, [3, 1]), str)
        lst._modules["3"].register_forward_hook(lambda *a: None)
        assert "hooks" in lists._grouped_spec(shard, lst, [3, 1])
        lst._modules["0"].forward = lambda x: x
        assert "hooks" in lists._grouped_spec(types.SimpleNamespace(lo = 0, hi = 2), lst, [1, 1])
        fresh = torch.nn.Module()
        for e in range(2):
            fresh.add_module(str(e), qwen3_moe.Qwen3MoeMLP(config, intermediate_size = 8))
        fresh._modules["1"].down_proj.weight_fake_quantizer = torch.nn.Identity()
        assert "QAT" in lists._grouped_spec(types.SimpleNamespace(lo = 0, hi = 2), fresh, [1, 1])
        del fresh._modules["1"].down_proj.weight_fake_quantizer
        fresh._modules["1"].down_proj.register_forward_hook(lambda m, a, out: out * 2)
        assert "projections" in lists._grouped_spec(
            types.SimpleNamespace(lo = 0, hi = 2), fresh, [1, 1]
        )
        os.environ[lists._GROUPED_ENV] = "0"
        assert (
            lists._grouped_spec(types.SimpleNamespace(lo = 2, hi = 4), lst, [1, 1])
            == f"{lists._GROUPED_ENV}=0"
        )
    finally:
        os.environ.pop(lists._GROUPED_ENV, None)
        if saved is not None:
            os.environ[lists._GROUPED_ENV] = saved


def test_ep_grouped_expert_mlps_have_the_grouped_forward():
    import importlib
    import inspect
    import re

    from unsloth.models import ep_expert_lists as lists

    modules = {
        "Qwen3MoeMLP": "qwen3_moe",
        "Qwen2MoeMLP": "qwen2_moe",
        "OlmoeMLP": "olmoe",
        "MixtralBlockSparseTop2MLP": "mixtral",
        "DeepseekV3MLP": "deepseek_v3",
        "Glm4MoeMLP": "glm4_moe",
        "Qwen3NextMLP": "qwen3_next",
        "HunYuanMoEV1MLP": "hunyuan_v1_moe",
    }
    assert set(modules) == set(lists._GROUPED_MLPS)
    checked = 0
    for name, (gate, up, down) in lists._GROUPED_MLPS.items():
        try:
            mod = importlib.import_module(
                f"transformers.models.{modules[name]}.modeling_{modules[name]}"
            )
        except ImportError:
            continue
        kind = getattr(mod, name, None)
        if kind is None:  # transformers 5.x fused the experts: nothing to group per module
            continue
        body = "".join(inspect.getsource(kind.forward).split("\n", 1)[1].split())
        arg = "hidden_states" if "(hidden_states)" in body else "x"
        g, u, d = (re.escape(f"self.{p}") for p in (gate, up, down))
        act = rf"self\.act_fn\({g}\({arg}\)\)\*{u}\({arg}\)"
        one = rf"{d}\({act}\)"
        two = rf"(?P<y>\w+)={act}(?P=y)={d}\((?P=y)\)return(?P=y)"
        ok = re.fullmatch(rf"return{one}|(?P<v>\w+)={one}return(?P=v)|{two}", body)
        assert ok, (name, body)
        checked += 1
    assert checked or not hasattr(
        importlib.import_module("transformers.models.mixtral.modeling_mixtral"),
        "MixtralBlockSparseTop2MLP",
    ), checked


def _case_cast_after_shard(
    rank,
    world,
    tmp,
    mixed = False,
):
    # The CPU trainer (and a resume) upcast bf16 LoRA in place after sharding, leaving frozen experts and
    # buffers as they are when `mixed`: the gather follows each expert's live dtype, also on a rank holding none
    # of the experts, and never reinterprets float32 bytes as bf16.
    from torch.distributed.device_mesh import init_device_mesh

    _, _, epn = _modules()
    lists = epn._lists()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    torch.manual_seed(0)
    model = torch.nn.Sequential(_FixedRouterMoE([], E = 4)).to(torch.bfloat16)
    for expert in model[0].experts:
        expert.register_buffer("scale", torch.ones(3, dtype = torch.bfloat16))
    epn.apply_expert_parallel(model, mesh)
    shard = model[0].__dict__[lists._SHARD]
    live = {}
    g = torch.Generator().manual_seed(rank)
    with torch.no_grad():
        for n, t in list(model.named_parameters()) + list(model.named_buffers()):
            e = int(n.split(".experts.")[1].split(".")[0]) if ".experts." in n else 0
            if (
                not mixed or e < 2
            ):  # mixed: experts 0, 1 (rank 0) float32, 2, 3 (rank 1) bf16, one slot each
                t.data = t.data.float()
            t.copy_(
                torch.randn(t.shape, generator = g) * 1e-3 + 0.1
            )  # low bits a bf16 copy would lose
            if ".experts." in n:
                live[n] = t.detach().clone()
    merged = lists.gather_list_state(model, mesh.get_group(), dst = 0)
    # Experts holding different buffers: an adapter save gathers no buffers, so it neither reads nor needs them.
    if shard.lo < shard.hi:
        del model[0].experts._modules[str(shard.lo)]._buffers["scale"]
    shard.uniform_buffers = False
    adapter = lists.gather_list_state(model, mesh.get_group(), dst = 0, adapter = True)
    return {"range": (shard.lo, shard.hi), "live": live, "merged": merged, "adapter": adapter}


def _case_agree_upcast(rank, world, tmp):
    # A rank loading no float32 LoRA (one holding no experts) upcasts its replicated adapters with the others.
    os.environ["UNSLOTH_FORCE_CPU"] = "1"  # unsloth_zoo's cast helper, imported on CPU-only ranks
    _, _, epn = _modules()
    model = torch.nn.Module()
    model.q = torch.nn.Module()
    model.q.lora_A = torch.nn.ParameterDict(
        {"default": torch.nn.Parameter(torch.zeros(4, 8, dtype = torch.bfloat16))}
    )
    model._unsloth_cpu_lora_dtype = torch.bfloat16
    dtype = torch.bfloat16 if rank == world - 1 else torch.float32
    epn._float32_lora_for(model, {"q.lora_A.default": torch.ones(4, 8, dtype = dtype)})
    first = model.q.lora_A["default"].dtype
    # The CPU trainer clears the marker on a rank with no bf16 adapter (no experts of an expert-only LoRA): it
    # still joins the vote instead of leaving the others waiting.
    model.q.lora_A["default"].data = model.q.lora_A["default"].data.to(torch.bfloat16)
    if rank == world - 1:
        model._unsloth_cpu_lora_dtype = None
        model.q.lora_A["default"].requires_grad_(False)
    epn._float32_lora_for(model, {"q.lora_A.default": torch.ones(4, 8, dtype = dtype)})
    return {"dtype": first, "unmarked_vote": model.q.lora_A["default"].dtype}


@pytest.mark.parametrize("mixed", [False, True])
def test_ep_expert_lists_gather_follows_a_cast_after_sharding(mixed):
    results = _spawn("_case_cast_after_shard", world = 3, mixed = mixed)
    assert all(r is not None and "error" not in r for r in results), results
    assert results[2]["range"][0] == results[2]["range"][1]  # a rank without experts
    merged = results[0]["merged"]
    live = {k: v for r in results for k, v in r["live"].items()}
    assert len(merged) == len(live) == 4 * 5, (sorted(merged), sorted(live))
    assert {v.dtype for v in live.values()} == (
        {torch.float32, torch.bfloat16} if mixed else {torch.float32}
    )
    for k, v in live.items():
        assert merged[k].dtype == v.dtype, k
        assert torch.equal(merged[k], v), k
    adapter = results[0]["adapter"]
    assert set(adapter) == {k for k in live if not k.endswith(".scale")}
    for k, v in adapter.items():
        assert torch.equal(v, live[k]), k


def test_ep_resume_upcast_is_agreed_across_ranks():
    results = _spawn("_case_agree_upcast", world = 3)
    assert all(r is not None and "error" not in r for r in results), results
    assert [r["dtype"] for r in results] == [torch.float32] * 3
    assert [r["unmarked_vote"] for r in results] == [torch.float32] * 2 + [torch.bfloat16]


def _case_frozen_float8_experts(rank, world, tmp):
    # Frozen base weights stored as float8 on some experts, bf16 on others: the adapter save sends only the
    # trainable tensors; a whole-model save refuses on every rank (float8 promotes to nothing) instead of hanging.
    from torch.distributed.device_mesh import init_device_mesh

    _, _, epn = _modules()
    lists = epn._lists()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    torch.manual_seed(0)
    model = torch.nn.Sequential(_FixedRouterMoE([], E = 4)).to(torch.bfloat16)
    for e, expert in enumerate(model[0].experts):
        for linear in (expert[0], expert[2]):
            linear.weight.requires_grad_(False)
            if e < 2:
                linear.weight.data = linear.weight.data.to(torch.float8_e4m3fn)
    epn.apply_expert_parallel(model, mesh)
    live = {
        n: p.detach().clone()
        for n, p in model.named_parameters()
        if ".experts." in n and p.requires_grad
    }
    adapter = lists.gather_list_state(model, mesh.get_group(), dst = 0, adapter = True)
    try:
        lists.gather_list_state(model, mesh.get_group(), dst = 0)
        whole = "gathered"
    except NotImplementedError as exc:
        whole = str(exc)
    return {"live": live, "adapter": adapter, "whole": whole}


def test_ep_expert_lists_frozen_float8_experts_save_the_adapter():
    results = _spawn("_case_frozen_float8_experts")
    assert all(r is not None and "error" not in r for r in results), results
    live = {k: v for r in results for k, v in r["live"].items()}
    assert set(results[0]["adapter"]) == set(live)
    for k, v in live.items():
        assert torch.equal(results[0]["adapter"][k], v), k
    assert all("stored as both" in r["whole"] for r in results), [r["whole"] for r in results]
