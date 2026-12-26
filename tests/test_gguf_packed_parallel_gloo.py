# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""`gguf_packed = True` models under DDP, native FSDP2, pipeline parallel and (MoE) expert parallel, gloo world
of 2 on the CPU: the
packed weights (UnslothGGUFLinear uint8 blocks, GgufExpertParam expert stacks) stay packed and run, and the loss
and LoRA gradients of one step match the same model in one process.

Two models: a GGUF file written here and loaded through Unsloth's packed loader (transformers' llama), and a
Qwen3-MoE built in memory whose attention Linears are UnslothGGUFLinear and whose expert stacks are
GgufExpertParam (the expert hook runs them packed, LoRA on the stacks included)."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    from real_accelerator import hide_accelerators

    hide_accelerators()
    os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    os.environ.setdefault(
        "UNSLOTH_GGUF_KERNELS", "reference"
    )  # the pure torch decode: faster on the CPU

import importlib.machinery  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "_shared"))

ROUTES = ("ddp", "fsdp2", "pp")
_SEQ = (9, 7)


def _stub_packages():
    """unsloth / unsloth.kernels / unsloth.models as bare packages: a spawned rank must not run unsloth/__init__."""
    for name, path in (
        ("unsloth", os.path.join(_REPO, "unsloth")),
        ("unsloth.kernels", os.path.join(_REPO, "unsloth", "kernels")),
        ("unsloth.models", os.path.join(_REPO, "unsloth", "models")),
    ):
        if name in sys.modules:
            continue
        module = types.ModuleType(name)
        module.__path__ = [path]
        module.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package = True)
        module.__spec__.submodule_search_locations = module.__path__
        sys.modules[name] = module


def _gp():
    from unsloth.models import gguf_packed
    return gguf_packed


# ------------------------------------------------------------------------------------------ the two models


def _llama_from_gguf(path, **kwargs):
    from transformers import AutoModelForCausalLM
    gp = _gp()
    with gp.gguf_packed_load(path):
        return AutoModelForCausalLM.from_pretrained(
            os.path.dirname(path),
            gguf_file = os.path.basename(path),
            dtype = torch.float32,
            attn_implementation = "eager",
            quantization_config = gp.gguf_packed_quantization_config(),
            **kwargs,
        )


def _moe_backend():
    """unsloth_zoo's MoE backend on the transformers 5 Qwen3-MoE experts, as Unsloth installs it."""
    from transformers.models.qwen3_moe import modeling_qwen3_moe as mod
    from unsloth_zoo.temporary_patches import moe_utils as mu
    from unsloth_zoo.temporary_patches import mxfp4 as mx

    mx.patch_peft_param_wrapper_mxfp4()
    assert mu.patch_param_wrapper_for_moe()
    mu._TORCH_GROUPED_MM_SUPPORTED = True

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return mu.forward_moe_backend(self, hidden_states, top_k_index, top_k_weights)

    mod.Qwen3MoeExperts.forward = forward
    try:  # the Qwen3.6 (qwen35moe) GGUF file case
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as mod35
        mod35.Qwen3_5MoeExperts.forward = forward
    except ImportError:
        pass


def _blocks(type_name, lead, rows, cols, seed):
    from test_gguf_packed_lora import _blocks as blocks
    out = [blocks(type_name, rows, cols, seed + i, scale = 1e-3) for i in range(lead or 1)]
    return torch.stack(out) if lead else out[0]


def _packed_moe():
    """Qwen3-MoE with packed GGUF attention projections (Q4_K / Q8_0) and packed GGUF expert stacks."""
    from test_gguf_packed_lora import ref
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    gp = _gp()
    Expert = gp.gguf_expert_param_class()
    config = Qwen3MoeConfig(
        vocab_size = 128,
        hidden_size = 256,
        intermediate_size = 256,
        moe_intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 32,
        num_experts = 4,
        num_experts_per_tok = 2,
        decoder_sparse_step = 1,
        mlp_only_layers = [],
        tie_word_embeddings = False,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = Qwen3MoeForCausalLM(config).float()
    q4k, q8 = ref.GGML_TYPE_IDS["Q4_K"], ref.GGML_TYPE_IDS["Q8_0"]
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        for j, name in enumerate(("q_proj", "k_proj", "v_proj", "o_proj")):
            dense = getattr(attn, name)
            kind, t = ("Q8_0", q8) if name == "o_proj" else ("Q4_K", q4k)
            blocks = _blocks(kind, 0, dense.out_features, dense.in_features, 100 * i + 10 * j)
            setattr(
                attn,
                name,
                gp.UnslothGGUFLinear.from_packed(
                    blocks, t, dense.in_features, dense.out_features, compute_dtype = torch.float32
                ),
            )
        experts = layer.mlp.experts
        for j, (name, kind, t) in enumerate(
            (("gate_up_proj", "Q4_K", q4k), ("down_proj", "Q8_0", q8))
        ):
            E, N, K = experts._parameters[name].shape
            experts._parameters[name] = Expert(
                _blocks(kind, E, N, K, 1000 + 100 * i + 10 * j),
                ggml_type = t,
                packed_cols = K,
                packed_dtype = torch.float32,
            )
    return model


_BUILT = {}


def _build(kind, path):
    """A fresh LoRA model per call: the first is built, later ones are deep copies of it (PEFT's wrap reads every
    packed base weight, a dequantization each, which is most of a CPU build)."""
    import copy

    if kind not in _BUILT:
        _BUILT[kind] = _build_new(kind, path)
    return copy.deepcopy(_BUILT[kind])


def _build_new(
    kind,
    path,
    model = None,
):
    """`model`: a base already loaded (expert parallel loading's per-rank model), wrapped like the others."""
    from peft import LoraConfig, get_peft_model

    gp = _gp()
    gp.patch_peft_for_gguf_packed_linears()
    if kind == "llama":
        if model is None:
            model = _llama_from_gguf(path)
        lora = LoraConfig(r = 4, lora_alpha = 8, target_modules = "all-linear", init_lora_weights = False)
    elif kind == "moe_file":
        _moe_backend()
        if model is None:
            model = _llama_from_gguf(path)  # the packed loader, here on a qwen35moe GGUF
        lora = LoraConfig(
            r = 4,
            lora_alpha = 8,
            target_modules = ["q_proj", "o_proj", "in_proj_qkv", "out_proj"],
            target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
            init_lora_weights = False,
        )
    else:
        _moe_backend()
        model = _packed_moe()
        lora = LoraConfig(
            r = 4,
            lora_alpha = 8,
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
            target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
            init_lora_weights = False,
        )
    torch.manual_seed(1)
    model = get_peft_model(model, lora)
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, p in sorted(model.named_parameters()):
            if "lora_" in name:
                p.copy_(torch.randn(p.shape, generator = g) * 0.05)
    return model.train()


def _packed_census(model):
    """(packed GGUF Linears still holding uint8 blocks, GgufExpertParam stacks) on this rank."""
    gp = _gp()
    Expert = gp.gguf_expert_param_class()
    linears = sum(
        isinstance(m, gp.UnslothGGUFLinear) and m._parameters["weight_packed"].dtype == torch.uint8
        for m in model.modules()
    )
    stacks = sum(Expert is not None and isinstance(p, Expert) for p in model.parameters())
    return linears, stacks


_CALLS = {"linear": 0, "experts": 0}


def _count_packed_calls():
    """Engagement: forwards of a packed GGUF Linear, and packed GGUF expert stack calls (hook or decode)."""
    gp = _gp()
    if not getattr(gp.UnslothGGUFLinear.forward, "_counted", False):
        forward = gp.UnslothGGUFLinear.forward

        def counted(self, *args, **kwargs):
            _CALLS["linear"] += 1
            return forward(self, *args, **kwargs)

        counted._counted = True
        gp.UnslothGGUFLinear.forward = counted
        Expert = gp.gguf_expert_param_class()
        if Expert is not None:
            decode = Expert._decode

            def counted_decode(self, *args, **kwargs):
                _CALLS["experts"] += 1
                return decode(self, *args, **kwargs)

            Expert._decode = counted_decode
    calls = dict(_CALLS)
    try:
        from unsloth_zoo.packed_experts import PACKED_EXPERT_STATS
        calls["experts"] += PACKED_EXPERT_STATS[
            "calls"
        ]  # the zoo's packed grouped linear (expert hook)
    except ImportError:
        pass
    return calls


# ------------------------------------------------------------------------------------------------ the routes


def _rows(vocab, rank):
    ids = torch.randint(
        0, vocab, (2, _SEQ[rank]), generator = torch.Generator().manual_seed(20 + rank)
    )
    labels = ids.clone()
    labels[0, :2] = -100
    return ids, labels


def _sum_loss(model, ids, labels):
    logits = model(input_ids = ids, use_cache = False).logits
    return torch.nn.functional.cross_entropy(
        logits[:, :-1].flatten(0, 1).float(),
        labels[:, 1:].flatten(),
        ignore_index = -100,
        reduction = "sum",
    )


def _clean(name):
    name = name.replace("_checkpoint_wrapped_module.", "")
    return name[len("module.") :] if name.startswith("module.") else name


def _grads(model):
    return {
        _clean(k): p.grad.detach().clone()
        for k, p in model.named_parameters()
        if p.grad is not None
    }


def _compare(got, want):
    keys = sorted(set(got) | set(want))
    missing = [k for k in keys if k not in got or k not in want]
    diffs = {k: float((got[k] - want[k]).abs().max()) for k in keys if k not in missing}
    worst = max(diffs, key = diffs.get, default = None)
    return {
        "missing": missing[:6],
        "n": len(keys),
        "maxdiff": diffs.get(worst),
        "scale": max((float(want[k].abs().max()) for k in want), default = 0.0),
        "worst": worst,
        "worst_scale": None if worst is None else float(want[worst].abs().max()),
    }


def _data_parallel_reference(kind, path, world):
    """One process over both ranks' rows: summed loss / all supervised tokens."""
    ref = _build(kind, path)
    vocab = ref.config.vocab_size
    rows = [_rows(vocab, r) for r in range(world)]
    n = sum(int((lab[:, 1:] != -100).sum()) for _, lab in rows)
    for ids, lab in rows:
        (_sum_loss(ref, ids, lab) / n).backward()
    with torch.no_grad():
        loss = sum(float(_sum_loss(ref, ids, lab)) for ids, lab in rows) / n
    return rows, n, loss, _grads(ref)


def _run_ddp(kind, path, rank, world, rows, n):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    model = _build(kind, path)
    census = _packed_census(model)
    wrapped = DistributedDataParallel(
        model
    )  # broadcasts every parameter, the frozen packed ones included
    before = _count_packed_calls()
    loss = _sum_loss(wrapped, *rows[rank]) * world / n
    loss.backward()
    after = _count_packed_calls()
    value = loss.detach() / world
    dist.all_reduce(value)
    return model, float(value), _grads(model), census, before, after


def _run_fsdp2(kind, path, rank, world, rows, n):
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor
    from unsloth_models_loader import load_models_module

    native = load_models_module("fsdp2_native")
    model = _build(kind, path)
    model = native.shard_model(
        model, native.FSDP2Config(param_dtype = torch.float32, shard_frozen = True)
    )
    census = _packed_census(model)
    stacks = sum(
        isinstance(p, DTensor) and p.dtype == torch.uint8 and p.dim() == 3
        for p in model.parameters()
    )
    census = (census[0], max(census[1], stacks)) + tuple(census[2:])
    before = _count_packed_calls()
    loss = _sum_loss(model, *rows[rank]) * world / n
    loss.backward()
    after = _count_packed_calls()
    value = loss.detach() / world
    dist.all_reduce(value)
    got = {}
    for k, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad
        if isinstance(g, DTensor):
            g = g.full_tensor()
        else:
            g = g.clone()
            dist.all_reduce(g)
        got[_clean(k)] = g.detach().clone()
    sharded = sum(isinstance(p, DTensor) for p in model.parameters())
    return model, float(value), got, census + (sharded,), before, after


def _run_fsdp2_packed(kind, path, rank, world, rows, n):
    from torch.distributed.tensor import DTensor

    os.environ["UNSLOTH_FSDP2_SHARD_PACKED"] = "1"
    try:
        model, loss, got, census, before, after = _run_fsdp2(kind, path, rank, world, rows, n)
    finally:
        os.environ.pop("UNSLOTH_FSDP2_SHARD_PACKED", None)
    codes = [p for p in model.parameters() if p.dtype == torch.uint8]
    sharded_codes = [p for p in codes if isinstance(p, DTensor)]
    local = sum(p.to_local().numel() for p in sharded_codes)
    full = sum(p.numel() for p in sharded_codes)
    linears, stacks, sharded = census
    # Sharded expert stacks are DTensors on this rank: count them as the packed stacks they hold.
    stacks = max(stacks, sum(p.dim() == 3 for p in sharded_codes))
    return (
        model,
        loss,
        got,
        (linears, stacks, sharded, len(sharded_codes), len(codes), local, full),
        before,
        after,
    )


def _run_fsdp2_default(kind, path, rank, world, rows, n):
    """UNSLOTH_FSDP2_SHARD_PACKED unset on a CPU mesh: no device memory to judge, so GGUF blocks stay whole."""
    os.environ.pop("UNSLOTH_FSDP2_SHARD_PACKED", None)
    return _run_fsdp2_codes(kind, path, rank, world, rows, n)


def _run_fsdp2_capacity(kind, path, rank, world, rows, n):
    """UNSLOTH_FSDP2_SHARD_PACKED unset with only rank 0 short of memory: the agreed decision shards on every rank."""
    from unsloth_models_loader import load_models_module

    native = load_models_module("fsdp2_native")
    perf = load_models_module("fsdp2_perf")
    os.environ.pop("UNSLOTH_FSDP2_SHARD_PACKED", None)
    saved = perf._device_free_bytes, native.GGUF_SHARD_USABLE_FRACTION
    perf._device_free_bytes = lambda device = None: 1 << 20
    native.GGUF_SHARD_USABLE_FRACTION = 1e-6 if rank == 0 else 1e6
    try:
        return _run_fsdp2_codes(kind, path, rank, world, rows, n)
    finally:
        perf._device_free_bytes, native.GGUF_SHARD_USABLE_FRACTION = saved


def _run_fsdp2_replicated(kind, path, rank, world, rows, n):
    os.environ["UNSLOTH_FSDP2_SHARD_PACKED"] = "0"
    try:
        return _run_fsdp2_codes(kind, path, rank, world, rows, n)
    finally:
        os.environ.pop("UNSLOTH_FSDP2_SHARD_PACKED", None)


def _run_fsdp2_codes(kind, path, rank, world, rows, n):
    from torch.distributed.tensor import DTensor

    model, loss, got, census, before, after = _run_fsdp2(kind, path, rank, world, rows, n)
    codes = [p for p in model.parameters() if p.dtype == torch.uint8]
    sharded_codes = [p for p in codes if isinstance(p, DTensor)]
    local = sum((p.to_local() if isinstance(p, DTensor) else p).numel() for p in codes)
    full = sum(p.numel() for p in codes)
    return model, loss, got, census + (len(sharded_codes), len(codes), local, full), before, after


def _run_ep(
    kind,
    path,
    rank,
    world,
    rows,
    n,
    model = None,
):
    """Expert parallel: each rank keeps its half of every packed GGUF expert stack (still packed), DDP over the
    rest; expert gradients are gathered back to the full stack for the comparison. `model`: a LoRA model to use
    instead of a fresh copy."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.nn.parallel import DistributedDataParallel
    from unsloth_models_loader import load_models_module

    epn = load_models_module("ep_native")
    tpn = load_models_module("tp_native")
    model = _build(kind, path) if model is None else model
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    epn.apply_expert_parallel(model, mesh)
    blocks = tpn.moe_blocks_with_experts(model)
    shards = [b.__dict__.get("_unsloth_tp_expert_shard") for b in blocks]
    census = _packed_census(model)
    wrapped = DistributedDataParallel(model)
    before = _count_packed_calls()
    loss = _sum_loss(wrapped, *rows[rank]) * world / n
    loss.backward()
    epn.ep_sync_expert_grads(model)
    after = _count_packed_calls()
    value = loss.detach() / world
    dist.all_reduce(value)
    group = epn._mesh(model).get_group()
    got = {
        _clean(k): (epn._gather_expert(p, group, p.grad) if getattr(p, epn._EP, None) else p.grad)
        .detach()
        .clone()
        for k, p in model.named_parameters()
        if p.grad is not None
    }
    sharded = sum(s is not None for s in shards)
    Expert = _gp().gguf_expert_param_class()
    local_experts = sorted({int(p.shape[0]) for p in model.parameters() if isinstance(p, Expert)})
    return model, float(value), got, census + (sharded, len(blocks), local_experts), before, after


def _run_ep_load(kind, path, rank, world, rows, n):
    """Expert parallel loading (UNSLOTH_EP_SIZE's from_pretrained): each rank reads only its experts' rows of every
    packed GGUF expert stack, bitwise the whole stack's rows, then trains as the ep route."""
    from torch.distributed.device_mesh import init_device_mesh
    from unsloth_models_loader import load_models_module

    epn = load_models_module("ep_native")
    tpn = load_models_module("tp_native")
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    Expert = _gp().gguf_expert_param_class()
    with epn.expert_parallel_loading(mesh):
        base = _llama_from_gguf(path)
    whole = dict(_llama_from_gguf(path).named_parameters())
    loaded = [(k, p) for k, p in base.named_parameters() if isinstance(p, Expert)]
    exact = 0
    for k, p in loaded:
        per = p.shape[0]
        exact += bool(torch.equal(p.data, whole[k].data[rank * per : (rank + 1) * per]))
    read = (
        len(loaded),
        sorted({int(p.shape[0]) for _, p in loaded}),
        sum(p.numel() for _, p in loaded),
        sum(whole[k].numel() for k, _ in loaded),
        exact,
        sorted({getattr(p, tpn._EXPERT_PRELOAD, None) for _, p in loaded}),
    )
    lora = _build_new(
        kind, path, model = base
    )  # not a deep copy: that drops the load's per-rank marks
    model, value, got, census, before, after = _run_ep(kind, path, rank, world, rows, n, model = lora)
    return model, value, got, census + (read,), before, after


def _held_bytes(model):
    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.is_meta or t.untyped_storage().data_ptr() in seen:
            continue
        seen.add(t.untyped_storage().data_ptr())
        total += t.untyped_storage().nbytes()
    return total


def _run_fsdp2_load(kind, path, rank, world, rows, n):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor
    from unsloth_models_loader import load_models_module

    load = load_models_module("fsdp2_load")
    native = load_models_module("fsdp2_native")
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("fsdp",))["fsdp"]
    with load.fsdp2_sharded_loading(mesh):
        base = _llama_from_gguf(path)
    whole = _llama_from_gguf(path)
    full = dict(whole.named_parameters())
    chunks = [(k, p) for k, p in base.named_parameters() if load._preload(p) is not None]
    exact = 0
    for k, p in chunks:
        start, stop = load._preload(p)["rows"]
        exact += bool(p.dtype == torch.uint8 and torch.equal(p.data, full[k].data[start:stop]))
    kept = sum(p.numel() for _, p in chunks)
    read = (
        len(chunks),
        exact,
        kept,
        sum(full[k].numel() for k, _ in chunks),
        _held_bytes(base),
        _held_bytes(whole),
        base.__dict__.get("_unsloth_fsdp2_load_stats", {}).get("gguf_packed", False),
    )
    del whole, full
    model = _build_new(kind, path, model = base)
    model = native.shard_model(model, native.FSDP2Config(param_dtype = torch.float32))
    census = _packed_census(model)
    codes = [p for p in model.parameters() if p.dtype == torch.uint8]
    sharded_codes = [p for p in codes if isinstance(p, DTensor)]
    stacks = max(census[1], sum(p.dim() == 3 for p in sharded_codes))
    before = _count_packed_calls()
    loss = _sum_loss(model, *rows[rank]) * world / n
    loss.backward()
    after = _count_packed_calls()
    value = loss.detach() / world
    dist.all_reduce(value)
    got = {}
    for k, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad
        if isinstance(g, DTensor):
            g = g.full_tensor()
        else:
            g = g.clone()
            dist.all_reduce(g)
        got[_clean(k)] = g.detach().clone()
    census = (census[0], stacks, len(sharded_codes), len(codes), read)
    return model, float(value), got, census, before, after


def _run_fsdp2_load_replicated(kind, path, rank, world, rows, n):
    os.environ["UNSLOTH_FSDP2_SHARD_PACKED"] = "0"
    try:
        return _run_fsdp2_load(kind, path, rank, world, rows, n)
    finally:
        os.environ.pop("UNSLOTH_FSDP2_SHARD_PACKED", None)


def _run_tp(
    kind,
    path,
    rank,
    world,
    rows,
    n,
    model = None,
    swapped = False,
):
    """Tensor parallel: every rank reads all rows and runs its own blocks (whole rows of q / k / v / gate / up,
    whole blocks of each row of o / down) in a stand-in UnslothGGUFLinear."""
    from torch.distributed.device_mesh import init_device_mesh
    from unsloth.models import tp_native as tpn

    gp = _gp()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    model = _build(kind, path) if model is None else model
    tpn.apply_tensor_parallel(model, mesh["tp"])
    bases = [m for m in model.modules() if isinstance(m, gp.UnslothGGUFLinear)]
    cut = [m for m in bases if tpn._local_base(m) is not None]
    # The tiny file has one key / value head: k / v stay whole, and each rank runs the head's rows.
    whole = [m for m in cut if tpn._local_base(m).shape == m.shape]
    assert len(whole) == 2 * model.config.num_hidden_layers
    if swapped:
        from test_tp_low_precision_gloo import swap_first_layer
        assert swap_first_layer(model, model.base_model.model.model.layers, tpn)
    cut = [m for m in cut if tpn._local_base(m).shape != m.shape]
    held = sum(tpn._local(m.weight_packed).numel() for m in cut)
    census = (len(cut), 0, held, sum(m.weight_packed.numel() for m in cut))
    before = _count_packed_calls()
    loss = sum(_sum_loss(model, *row) for row in rows) / n
    loss.backward()
    after = _count_packed_calls()
    grads = {
        _clean(k): tpn._full(p.grad, p).detach().clone()
        for k, p in model.named_parameters()
        if p.grad is not None
    }
    return model, float(loss.detach()), grads, census, before, after


def _run_tp_load(kind, path, rank, world, rows, n):
    """The same from a load that keeps this rank's blocks only, with offload_layers over the first layer."""
    from torch.distributed.device_mesh import init_device_mesh
    from unsloth.models import tp_native as tpn

    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))["tp"]
    with tpn.sharded_loading(mesh) as state:
        base = _llama_from_gguf(path)
    stats = dict(state["models"][0].__dict__["_unsloth_tp_load_stats"])
    out = _run_tp(kind, path, rank, world, rows, n, _build_new(kind, path, base), swapped = True)
    return (*out[:3], (*out[3], stats), *out[4:])


def _run_pp(kind, path, rank, world):
    from torch.distributed.device_mesh import init_device_mesh
    from unsloth_models_loader import load_models_module

    ppn = load_models_module("pp_native")
    ref = _build(kind, path)
    vocab = ref.config.vocab_size
    ids = torch.cat([_rows(vocab, r)[0][:, :7] for r in range(world)])
    labels = torch.cat([_rows(vocab, r)[1][:, :7] for r in range(world)])
    # The reference runs pp.step's two micro-batches (rows 0-1, 2-3) itself: the packed expert grouped GEMM
    # rounds like bf16 even in float32, so a whole-batch reference would differ from any micro-batched run.
    n = int((labels[:, 1:] != -100).sum())
    ref_loss = 0.0
    for half in (slice(0, 2), slice(2, 4)):
        loss = _sum_loss(ref, ids[half], labels[half]) / n
        loss.backward()
        ref_loss += float(loss.detach())
    want = _grads(ref)
    model = _build(kind, path)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("pp",))
    pp = ppn.apply_pipeline_parallel(model, mesh["pp"], n_microbatches = 2)
    census = _packed_census(model)
    before = _count_packed_calls()
    loss = float(pp.step(ids, labels))
    after = _count_packed_calls()
    got = _grads(model)
    want = {k: v for k, v in want.items() if k in got}  # this stage's parameters
    return ref_loss, loss, got, want, census + (tuple(pp.bounds),), before, after


def _case_routes(rank, world, tmp, kind, path, routes):
    import torch.distributed as dist

    if kind in ("moe", "moe_file"):
        _moe_backend()
    out = {}
    rows, n, want_loss, want = _data_parallel_reference(kind, path, world)
    for route in routes:
        dist.barrier()
        try:
            if route == "pp":
                ref_loss, loss, got, want_pp, census, before, after = _run_pp(
                    kind, path, rank, world
                )
                cmp = _compare(got, want_pp)
                out[route] = dict(loss = (loss, ref_loss), **cmp)
            else:
                run = {
                    "ddp": _run_ddp,
                    "fsdp2": _run_fsdp2,
                    "fsdp2_packed": _run_fsdp2_packed,
                    "fsdp2_default": _run_fsdp2_default,
                    "fsdp2_capacity": _run_fsdp2_capacity,
                    "fsdp2_replicated": _run_fsdp2_replicated,
                    "ep": _run_ep,
                    "ep_load": _run_ep_load,
                    "fsdp2_load": _run_fsdp2_load,
                    "tp": _run_tp,
                    "tp_load": _run_tp_load,
                    "fsdp2_load_replicated": _run_fsdp2_load_replicated,
                }[route]
                _, loss, got, census, before, after = run(kind, path, rank, world, rows, n)
                out[route] = dict(loss = (loss, want_loss), **_compare(got, want))
            out[route].update(
                census = census,
                linear_calls = after["linear"] - before["linear"],
                expert_calls = after["experts"] - before["experts"],
                lora_expert_grads = sum(".experts." in k and "lora_" in k for k in got),
            )
        except Exception as exc:  # noqa: BLE001 - one route's failure must not hide the others
            import traceback
            out[route] = {
                "error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-2500:]
            }
    return out


def _case_offload_maps(rank, world, tmp, path, maps):
    """Expert parallel loading under each device map: how many GGUF expert stacks this rank read for its experts
    only (sharded_expert_stacks), the experts' leading dims, and whether a forward matches the whole load."""
    from torch.distributed.device_mesh import init_device_mesh
    from unsloth_models_loader import load_models_module

    epn = load_models_module("ep_native")
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    Expert = _gp().gguf_expert_param_class()
    out = {}
    for label, device_map in maps.items():
        kwargs = (
            {}
            if device_map is None
            else {
                "device_map": device_map,
                "offload_folder": os.path.join(tmp, f"off_{rank}_{label}"),
            }
        )
        with epn.expert_parallel_loading(mesh):
            base = _llama_from_gguf(path, **kwargs)
        stats = base.__dict__.get("_unsloth_tp_load_stats") or {}
        out[label] = {
            "sharded_expert_stacks": stats.get("sharded_expert_stacks", 0),
            "experts": sorted(
                {int(p.shape[0]) for _, p in base.named_parameters() if isinstance(p, Expert)}
            ),
        }
    return out


def _case_int8_codes_on_shard(rank, world, tmp, path):
    """int8 codes prepared before shard_model (get_peft_model runs before the Trainer shards): sharding the blocks
    frees them, so the next prepare decides again and refuses the DTensor."""
    from unsloth_models_loader import load_models_module

    gp = _gp()
    native = load_models_module("fsdp2_native")
    model = _build("llama", path)
    # LoRA bases only, as prepare_gguf_int8 picks them: shard_model decodes a packed output head.
    bases = [
        m._modules["base_layer"]
        for m in model.modules()
        if isinstance(m._modules.get("base_layer"), gp.UnslothGGUFLinear)
    ]
    for m in bases:
        packed = m._parameters["weight_packed"]
        m.__dict__["_unsloth_gguf_int8_ok"] = True
        m.__dict__["_unsloth_gguf_int8_codes"] = (
            packed,
            packed._version,
            torch.zeros(m.shape, dtype = torch.int8),
            torch.ones(m.shape[0]),
        )
    os.environ["UNSLOTH_FSDP2_SHARD_PACKED"] = "1"
    try:
        native.shard_model(model, native.FSDP2Config(param_dtype = torch.float32, shard_frozen = True))
    finally:
        os.environ.pop("UNSLOTH_FSDP2_SHARD_PACKED", None)
    from torch.distributed.tensor import DTensor

    sharded = [m for m in bases if isinstance(m._parameters["weight_packed"], DTensor)]
    return {
        "layers": len(bases),
        "sharded": len(sharded),
        "kept": sum(
            "_unsloth_gguf_int8_ok" in m.__dict__ or "_unsloth_gguf_int8_codes" in m.__dict__
            for m in sharded
        ),
        "refusals": sorted({gp._gguf_int8_refusal(m) for m in sharded}),
    }


def _case_replicated_offload_on_shard(rank, world, tmp, path):
    """Offloaded blocks kept replicated (UNSLOTH_FSDP2_SHARD_PACKED=0) leave the offload in shard_model."""
    from unsloth_models_loader import load_models_module

    gp = _gp()
    native = load_models_module("fsdp2_native")
    model = _build("llama", path)
    bases = [
        m._modules["base_layer"]
        for m in model.modules()
        if isinstance(m._modules.get("base_layer"), gp.UnslothGGUFLinear)
    ]
    for m in bases:
        # As _offload_gguf_packed leaves a layer (CPU ranks: home is the CPU).
        m.__dict__["_unsloth_gguf_packed_home"] = m._parameters["weight_packed"].device
        gp._GGUF_OFFLOADED_LAYERS.add(m)
    os.environ["UNSLOTH_FSDP2_SHARD_PACKED"] = "0"
    try:
        native.shard_model(model, native.FSDP2Config(param_dtype = torch.float32, shard_frozen = True))
    finally:
        os.environ.pop("UNSLOTH_FSDP2_SHARD_PACKED", None)
    from torch.distributed.tensor import DTensor

    offloaded = sum(
        "_unsloth_gguf_packed_home" in m.__dict__ or m in gp._GGUF_OFFLOADED_LAYERS for m in bases
    )
    rollout = gp.restore_offloaded_gguf_packed(model, keep_host = True)
    return {
        "layers": len(bases),
        "replicated": sum(not isinstance(m._parameters["weight_packed"], DTensor) for m in bases),
        "offloaded": offloaded,
        "rollout_copies": len(rollout),
        "host_copies": sum("_unsloth_gguf_packed_host" in m.__dict__ for m in bases),
    }


def _tiny_packed_lora_model(
    gp,
    layers = 2,
    dim = 64,
):
    """UnslothGGUFLinear blocks under a LoRA-style wrapper, built in memory (no GGUF loader / transformers)."""
    q8_0 = gp._ref.GGML_TYPE_IDS["Q8_0"]
    row_bytes = gp._ref.row_bytes(q8_0, dim)

    class Lora(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base_layer = gp.UnslothGGUFLinear.from_packed(
                torch.zeros(dim, row_bytes, dtype = torch.uint8),
                q8_0,
                in_features = dim,
                out_features = dim,
            )
            self.lora_a = torch.nn.Parameter(torch.full((4, dim), 0.01))
            self.lora_b = torch.nn.Parameter(torch.zeros(dim, 4))

        def forward(self, x):
            return self.base_layer(x) + (x @ self.lora_a.t()) @ self.lora_b.t()

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = Lora()
            self.o_proj = Lora()

        def forward(self, x):
            return self.o_proj(self.q_proj(x))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Block() for _ in range(layers)])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    return Model()


def _case_replicated_offload_other_home(rank, world, tmp):
    """Blocks offloaded from another device (home cuda:0) and kept replicated on a CPU mesh go straight to the shard
    device: nothing is copied to home, the int8 codes keyed on home are dropped, and a host copy kept by an earlier
    rollout (no home) is released."""
    from unsloth_models_loader import load_models_module

    gp = _gp()
    native = load_models_module("fsdp2_native")
    model = _tiny_packed_lora_model(gp)
    bases = [
        m._modules["base_layer"]
        for m in model.modules()
        if isinstance(m._modules.get("base_layer"), gp.UnslothGGUFLinear)
    ]
    offloaded, kept = bases[::2], bases[1::2]
    home = torch.device("cuda", 0)
    for m in offloaded:
        # As _offload_gguf_packed leaves a layer prepared on cuda:0: blocks in host RAM, codes keyed on home.
        packed = m._parameters["weight_packed"]
        m.__dict__["_unsloth_gguf_packed_home"] = home
        m.__dict__["_unsloth_gguf_int8_codes"] = (
            packed,
            gp._packed_version(packed),
            torch.empty(0, device = "meta"),
        )
        m.__dict__["_unsloth_gguf_int8_ok"] = True
        gp._GGUF_OFFLOADED_LAYERS.add(m)
    for m in kept:
        # As restore_offloaded_gguf_packed(keep_host = True) leaves a layer: no home, the host copy kept.
        packed = m._parameters["weight_packed"]
        m.__dict__["_unsloth_gguf_packed_host"] = (packed.data.clone(), packed._version)
    targets = []
    to = torch.Tensor.to

    def spy(self, *args, **kwargs):
        if self.dtype == torch.uint8:
            target = kwargs.get("device", args[0] if args else None)
            if isinstance(target, (str, torch.device)):
                targets.append(str(target))
        return to(self, *args, **kwargs)

    os.environ["UNSLOTH_FSDP2_SHARD_PACKED"] = "0"
    torch.Tensor.to = spy
    try:
        native.shard_model(
            model,
            native.FSDP2Config(
                device = torch.device("cpu"), param_dtype = torch.float32, shard_frozen = True
            ),
        )
    finally:
        torch.Tensor.to = to
        os.environ.pop("UNSLOTH_FSDP2_SHARD_PACKED", None)
    rollout = gp.restore_offloaded_gguf_packed(model, keep_host = True)
    return {
        "layers": len(bases),
        "home_copies": [t for t in targets if t.startswith("cuda")],
        "devices": sorted({str(m._parameters["weight_packed"].device) for m in bases}),
        "offloaded": sum(
            "_unsloth_gguf_packed_home" in m.__dict__ or m in gp._GGUF_OFFLOADED_LAYERS
            for m in bases
        ),
        "codes": sum("_unsloth_gguf_int8_codes" in m.__dict__ for m in offloaded),
        "int8_ok": [m.__dict__.get("_unsloth_gguf_int8_ok") for m in offloaded],
        "host_copies": sum("_unsloth_gguf_packed_host" in m.__dict__ for m in bases),
        "rollout_copies": len(rollout),
    }


def _case_replicated_int8_rank_parity(rank, world, tmp):
    """Every replicated packed layer leaves shard_model in the same int8 state on every rank. Layer 0: offloaded,
    home is the shard device on rank 0 only (as a model prepared on cuda:0 and sharded onto cuda:LOCAL_RANK).
    Layer 1: not offloaded (rollout with keep_host, or UNSLOTH_GGUF_LORA_INT8_OFFLOAD=0), its codes made on another
    device ("meta" stands for cuda:0). Layer 2: codes on the shard device on every rank, nothing moves."""
    from unsloth_models_loader import load_models_module

    gp = _gp()
    native = load_models_module("fsdp2_native")
    model = _tiny_packed_lora_model(gp)
    bases = [
        m._modules["base_layer"]
        for m in model.modules()
        if isinstance(m._modules.get("base_layer"), gp.UnslothGGUFLinear)
    ][:3]

    def codes(packed, device):
        return (
            packed,
            gp._packed_version(packed),
            torch.empty((2, 2), dtype = torch.int8, device = device),
            torch.empty(2, device = device),
        )

    offloaded, rolled, settled = bases
    packed = offloaded._parameters["weight_packed"]
    offloaded.__dict__["_unsloth_gguf_packed_home"] = (
        torch.device("cpu") if rank == 0 else torch.device("cuda", 0)
    )
    offloaded.__dict__["_unsloth_gguf_int8_codes"] = codes(packed, "cpu" if rank == 0 else "meta")
    offloaded.__dict__["_unsloth_gguf_int8_ok"] = True
    gp._GGUF_OFFLOADED_LAYERS.add(offloaded)
    packed = rolled._parameters["weight_packed"]
    rolled.__dict__["_unsloth_gguf_packed_host"] = (packed.data.clone(), packed._version)
    rolled.__dict__["_unsloth_gguf_int8_codes"] = codes(packed, "meta")
    rolled.__dict__["_unsloth_gguf_int8_ok"] = True
    packed = settled._parameters["weight_packed"]
    settled.__dict__["_unsloth_gguf_int8_codes"] = codes(packed, "cpu")
    settled.__dict__["_unsloth_gguf_int8_ok"] = True
    os.environ["UNSLOTH_FSDP2_SHARD_PACKED"] = "0"
    try:
        native.shard_model(
            model,
            native.FSDP2Config(
                device = torch.device("cpu"), param_dtype = torch.float32, shard_frozen = True
            ),
        )
    finally:
        os.environ.pop("UNSLOTH_FSDP2_SHARD_PACKED", None)
    return {
        "codes": ["_unsloth_gguf_int8_codes" in m.__dict__ for m in bases],
        "int8_ok": [m.__dict__.get("_unsloth_gguf_int8_ok") for m in bases],
        "devices": [str(m._parameters["weight_packed"].device) for m in bases],
        "offloaded": ["_unsloth_gguf_packed_home" in m.__dict__ for m in bases],
        "host_copies": ["_unsloth_gguf_packed_host" in m.__dict__ for m in bases],
    }


def _case_any_rank_mesh_scope(rank, world, tmp):
    """Pipeline x data parallel: each rank is its own data parallel group (a "pp" x "dp" = 2 x 1 mesh)."""
    from torch.distributed.device_mesh import init_device_mesh
    from unsloth_models_loader import load_models_module

    native = load_models_module("fsdp2_native")
    cpu = torch.device("cpu")
    dp = init_device_mesh("cpu", (world, 1), mesh_dim_names = ("pp", "dp"))["dp"]
    return {
        "dp": native._any_rank([rank == 0, False], cpu, dp),
        "world": native._any_rank([rank == 0, False], cpu, init_device_mesh("cpu", (world,))),
    }


def _case_replicated_int8_refusal_reset(rank, world, tmp):
    """Rank 0 made int8 codes on the shared device and stays there; rank 1 refused int8 there (no room on a
    shared cuda:0) and moves to its own device ("cuda:1" here: a layer without home moves no data in the restore).
    The layer changes device on one rank, so every rank must end undecided, the refusal included."""
    from unsloth_models_loader import load_models_module

    gp = _gp()
    native = load_models_module("fsdp2_native")
    model = _tiny_packed_lora_model(gp, layers = 1)
    bases = [
        m._modules["base_layer"]
        for m in model.modules()
        if isinstance(m._modules.get("base_layer"), gp.UnslothGGUFLinear)
    ]
    for m in bases:
        packed = m._parameters["weight_packed"]
        if rank == 0:
            m.__dict__["_unsloth_gguf_int8_codes"] = (
                packed,
                gp._packed_version(packed),
                torch.empty((2, 2), dtype = torch.int8),
                torch.empty(2),
            )
            m.__dict__["_unsloth_gguf_int8_ok"] = True
        else:
            m.__dict__["_unsloth_gguf_int8_ok"] = False
    device = torch.device("cpu") if rank == 0 else torch.device("cuda", 1)
    params = [m._parameters["weight_packed"] for m in bases]
    native._restore_offloaded_replicated(model, params, device)
    return {
        "codes": ["_unsloth_gguf_int8_codes" in m.__dict__ for m in bases],
        "int8_ok": [m.__dict__.get("_unsloth_gguf_int8_ok") for m in bases],
    }


def _worker(rank, world, tmp, case, kwargs):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
    import datetime

    import torch.distributed as dist

    _stub_packages()
    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = 600),
    )
    try:
        res = globals()[case](rank, world, tmp, **kwargs)
    except BaseException as exc:  # a rank must report, not vanish
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-4000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


def _spawn(
    case,
    tmp,
    world = 2,
    **kwargs,
):
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target = _worker, args = (r, world, tmp, case, kwargs)) for r in range(world)]
    for p in procs:
        p.start()
    deadline = time.monotonic() + 900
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


# --------------------------------------------------------------------------------------------------- tests


def _requirements(kind):
    pytest.importorskip("peft")
    from unsloth.models import gguf_packed as gp

    if gp.gguf_packed_supported() is not None:
        pytest.skip(f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}")
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch without gloo")
    if kind == "moe":
        if gp.gguf_expert_param_class() is None:
            pytest.skip("unsloth_zoo without the packed GGUF expert hook")
        try:
            torch._grouped_mm(
                torch.randn(4, 32),
                torch.randn(2, 32, 16),
                offs = torch.tensor([2, 4], dtype = torch.int32),
            )
        except Exception:
            pytest.skip("no CPU torch._grouped_mm")


def _routes():
    """FSDP2 keeps packed weights replicated through fully_shard(ignored_params) (torch 2.7+); pipeline parallel
    needs torch.distributed.pipelining. A route this torch cannot run is checked elsewhere (its refusal)."""
    import inspect

    routes = ["ddp"]
    try:
        from torch.distributed.fsdp import fully_shard
        if "ignored_params" in inspect.signature(fully_shard).parameters:
            routes.append("fsdp2")
    except ImportError:
        pass
    from unsloth_models_loader import load_models_module

    try:
        load_models_module("pp_native")._check_torch_pipelining()
        routes.append("pp")
    except RuntimeError:
        pass
    return tuple(routes)


def _check(results, routes, kind):
    for rank, res in enumerate(results):
        assert res is not None and "error" not in res, (rank, res)
        for route in routes:
            r = res[route]
            assert "error" not in r, (rank, route, r["error"] if "error" in r else r)
            got, want = r["loss"]
            # Packed expert stacks compute in bf16 (W4A16, never float32), and expert parallel regroups each
            # expert's rows over both ranks: bf16-level agreement there, float32-level everywhere else.
            loose = route in ("ep", "ep_load")
            assert got == pytest.approx(want, rel = 1e-4 if loose else 1e-5, abs = 1e-6), (
                rank,
                route,
                r["loss"],
            )
            assert not r["missing"] and r["n"] > 0, (rank, route, r["missing"])
            tol = 3e-2 if loose else 1e-4
            assert r["maxdiff"] <= tol * max(r["scale"], 1e-3) + 1e-7, (
                rank,
                route,
                r["worst"],
                r["maxdiff"],
                r["worst_scale"],
            )
            linears, stacks = r["census"][:2]
            # The packed weights stay packed on every rank (pp: on this rank's stage) and run.
            assert linears > 0 and r["linear_calls"] > 0, (
                rank,
                route,
                r["census"],
                r["linear_calls"],
            )
            if kind in ("moe", "moe_file"):
                assert stacks > 0 and r["expert_calls"] > 0, (
                    rank,
                    route,
                    r["census"],
                    r["expert_calls"],
                )
                assert r["lora_expert_grads"] > 0, (rank, route)
            if route == "fsdp2":
                assert r["census"][2] > 0, (rank, "nothing sharded")
            if route in ("tp", "tp_load"):
                assert 2 * r["census"][2] == r["census"][3], (rank, r["census"])
            if route == "tp_load":
                stats = r["census"][4]
                assert stats["sharded_tensors"] == r["census"][0], (rank, r["census"])
                assert stats["loaded_bytes"] - stats["kept_bytes"] == r["census"][2], (rank, stats)
            if route in ("fsdp2_packed", "fsdp2_capacity"):
                _, _, _, sharded_codes, codes, local, full = r["census"]
                assert sharded_codes == codes > 0, (rank, route, r["census"])
                assert 2 * local <= full + 64 * codes, (rank, route, r["census"])
            if route in ("fsdp2_replicated", "fsdp2_default"):
                _, _, _, sharded_codes, codes, local, full = r["census"]
                assert sharded_codes == 0 and codes > 0 and local == full, (rank, r["census"])
            if route in ("ep", "ep_load"):
                _, _, sharded, blocks, local_experts = r["census"][:5]
                assert sharded == blocks > 0 and local_experts == [2], (rank, r["census"])
                assert r["lora_expert_grads"] > 0, (rank, route)
            if route == "fsdp2_load_replicated":
                _, _, sharded_codes, codes, read = r["census"]
                assert read[0] > 0 and read[1] == read[0], (rank, read)
                assert sharded_codes == 0 and codes > 0, (rank, r["census"])
            if route == "fsdp2_load":
                _, _, sharded_codes, codes, read = r["census"]
                tensors, exact, kept, full, held, held_whole, flagged = read
                assert tensors > 0 and exact == tensors and flagged, (rank, read)
                assert 2 * kept <= full + 64 * tensors, (rank, read)
                assert held < held_whole, (rank, read)
                assert sharded_codes == codes > 0, (rank, r["census"])
            if route == "ep_load":
                # Read at load: half of every stack's packed bytes, bitwise the whole stack's rows of this rank,
                # marked for apply_expert_parallel (4 experts over ranks (0, 1)).
                stacks_read, experts, kept, full, exact, marks = r["census"][5]
                assert stacks_read > 0 and experts == [2] and 2 * kept == full, (
                    rank,
                    r["census"][5],
                )
                assert exact == stacks_read and marks == [(4, 2, (0, 1))], (rank, r["census"][5])


def test_packed_gguf_llama_from_the_loader_matches_one_process(tmp_path):
    _requirements("llama")
    from test_gguf_packed_lora import _write_llama_gguf

    path = tmp_path / "tiny.gguf"
    _write_llama_gguf(path)
    routes = _routes()
    with tempfile.TemporaryDirectory() as tmp:
        results = _spawn("_case_routes", tmp, kind = "llama", path = str(path), routes = routes)
    _check(results, routes, "llama")


def test_packed_gguf_llama_under_tensor_parallel_matches_one_process(tmp_path, monkeypatch):
    """tp: loaded whole, then cut. tp_load: only this rank's blocks are kept while the file is read."""
    _requirements("llama")
    import test_gguf_packed_lora as writer

    # Wide enough that half of every row is whole blocks (256 inputs) of each type.
    for name, value in dict(_HIDDEN = 512, _HEAD_DIM = 256, _FFN = 1024).items():
        monkeypatch.setattr(writer, name, value)
    path = tmp_path / "tiny.gguf"
    writer._write_llama_gguf(path)
    routes = ("tp", "tp_load")
    with tempfile.TemporaryDirectory() as tmp:
        results = _spawn("_case_routes", tmp, kind = "llama", path = str(path), routes = routes)
    _check(results, routes, "llama")


def test_packed_gguf_linears_and_expert_stacks_match_one_process():
    _requirements("moe")
    routes = _routes() + ("ep",)
    with tempfile.TemporaryDirectory() as tmp:
        results = _spawn("_case_routes", tmp, kind = "moe", path = None, routes = routes)
    _check(results, routes, "moe")


def test_packed_gguf_moe_file_under_expert_parallel_matches_one_process(tmp_path):
    """A Qwen3.6 (qwen35moe) GGUF written here, loaded packed, then cut by expert: every packed GGUF stack has an
    empty per-expert scale companion, which expert parallel used to refuse. ep_load: expert parallel loading reads
    only each rank's experts of the GGUF (half the expert bytes per rank), and still matches one process."""
    _requirements("moe")
    pytest.importorskip("transformers.models.qwen3_5_moe")
    pytest.importorskip("gguf")
    from test_gguf_packed_moe_export import _write_qwen35moe_gguf

    path = tmp_path / "tiny-moe.gguf"
    _write_qwen35moe_gguf(path)
    routes = ("ddp", "ep", "ep_load")
    with tempfile.TemporaryDirectory() as tmp:
        results = _spawn("_case_routes", tmp, kind = "moe_file", path = str(path), routes = routes)
    _check(results, routes, "moe_file")


@pytest.mark.parametrize("kind", ["llama", "moe"])
def test_packed_gguf_sharded_under_fsdp2_matches_one_process(kind, tmp_path):
    _requirements(kind)
    if "fsdp2" not in _routes():
        pytest.skip("torch without fully_shard(ignored_params)")
    path = None
    if kind == "llama":
        from test_gguf_packed_lora import _write_llama_gguf

        path = tmp_path / "tiny.gguf"
        _write_llama_gguf(path)
        path = str(path)
    with tempfile.TemporaryDirectory() as tmp:
        routes = ("fsdp2_packed", "fsdp2_capacity", "fsdp2_default", "fsdp2_replicated")
        results = _spawn("_case_routes", tmp, kind = kind, path = path, routes = routes)
    _check(results, routes, kind)


def test_fsdp2_sharding_frees_int8_codes_prepared_before_it(tmp_path):
    _requirements("llama")
    if "fsdp2" not in _routes():
        pytest.skip("torch without fully_shard(ignored_params)")
    from test_gguf_packed_lora import _write_llama_gguf

    path = tmp_path / "tiny.gguf"
    _write_llama_gguf(path)
    with tempfile.TemporaryDirectory() as tmp:
        results = _spawn("_case_int8_codes_on_shard", tmp, path = str(path))
    for res in results:
        assert res is not None and "error" not in res, res
        assert res["sharded"] and res["sharded"] == res["layers"], res
        assert res["kept"] == 0, res
        assert res["refusals"] == ["weight is a DTensor"], res


def test_fsdp2_replicated_blocks_leave_the_host_ram_offload(tmp_path):
    _requirements("llama")
    if "fsdp2" not in _routes():
        pytest.skip("torch without fully_shard(ignored_params)")
    from test_gguf_packed_lora import _write_llama_gguf

    path = tmp_path / "tiny.gguf"
    _write_llama_gguf(path)
    with tempfile.TemporaryDirectory() as tmp:
        results = _spawn("_case_replicated_offload_on_shard", tmp, path = str(path))
    for res in results:
        assert res is not None and "error" not in res, res
        assert res["layers"] and res["replicated"] == res["layers"], res
        assert res["offloaded"] == 0, res
        assert res["rollout_copies"] == 0 and res["host_copies"] == 0, res


def test_fsdp2_replicated_offload_from_another_device_goes_to_the_shard_device():
    """home != shard device (prepared on cuda:0, sharded on a CPU mesh or onto cuda:LOCAL_RANK): the offloaded blocks
    go straight to the shard device, never through home, and the codes keyed on home are dropped."""
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch without gloo")
    if "fsdp2" not in _routes():
        pytest.skip("torch without fully_shard(ignored_params)")
    with tempfile.TemporaryDirectory() as tmp:
        results = _spawn("_case_replicated_offload_other_home", tmp)
    for res in results:
        assert res is not None and "error" not in res, res
        assert res["layers"] == 4, res
        assert res["home_copies"] == [], res
        assert res["devices"] == ["cpu"], res
        assert res["offloaded"] == 0 and res["codes"] == 0, res
        # Undecided again: the next prepare_gguf_int8 (for_training) decides on the shard device.
        assert res["int8_ok"] == [None, None], res
        assert res["host_copies"] == 0 and res["rollout_copies"] == 0, res


def test_fsdp2_replicated_int8_state_matches_on_every_rank():
    """A layer whose codes or blocks change device on any rank drops its codes and int8 decision on every rank
    (rank 0 kept int8 and both copies of the weight while the other ranks ran the packed path); codes made on
    another device without an offload are dropped too; codes already on the shard device everywhere stay."""
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch without gloo")
    if "fsdp2" not in _routes():
        pytest.skip("torch without fully_shard(ignored_params)")
    with tempfile.TemporaryDirectory() as tmp:
        results = _spawn("_case_replicated_int8_rank_parity", tmp)
    for res in results:
        assert res is not None and "error" not in res, res
    assert results[0] == results[1], results
    res = results[0]
    assert res["codes"] == [False, False, True], res
    assert res["int8_ok"] == [None, None, True], res
    assert res["devices"] == ["cpu", "cpu", "cpu"], res
    assert not any(res["offloaded"]) and not any(res["host_copies"]), res


def test_fsdp2_replicated_restore_leaves_non_gguf_packed_layers_alone():
    """An MXFP4 packed Linear also holds a uint8 `weight_packed` (kept replicated) but has no ggml_type: the GGUF
    restore / retag never touches it, so placing it on another device does not raise."""
    from unsloth_models_loader import load_models_module

    native = load_models_module("fsdp2_native")
    mx = load_models_module("mxfp4_compressed_linear")
    gp = _gp()
    model = torch.nn.Sequential(
        mx.make_mxfp4_packed_linear(64, 64, device = "cpu"), _tiny_packed_lora_model(gp)
    )
    params = [
        m._parameters["weight_packed"] for m in model.modules() if "weight_packed" in m._parameters
    ]
    retag = native._restore_offloaded_replicated(model, params, torch.device("meta"))
    assert retag and all(isinstance(m, gp.UnslothGGUFLinear) for m in retag), retag
    native._retag_replicated(retag)


def test_fsdp2_replicated_int8_any_rank_stays_in_the_shard_mesh():
    """The int8 drop decision is OR-ed over the shard mesh only: a pipeline stage's layers never follow another
    stage's (its replicated layer list differs, so a world-wide reduction would mismatch)."""
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch without gloo")
    with tempfile.TemporaryDirectory() as tmp:
        results = _spawn("_case_any_rank_mesh_scope", tmp)
    for res in results:
        assert res is not None and "error" not in res, res
    assert [r["dp"] for r in results] == [[True, False], [False, False]], results
    assert [r["world"] for r in results] == [[True, False], [True, False]], results


def test_fsdp2_replicated_int8_refusal_on_one_rank_resets_every_rank():
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch without gloo: the 2-rank case needs the gloo backend")
    with tempfile.TemporaryDirectory() as tmp:
        results = _spawn("_case_replicated_int8_refusal_reset", tmp)
    for res in results:
        assert res is not None and "error" not in res, res
    assert results[0] == results[1], results
    assert results[0] == {"codes": [False, False], "int8_ok": [None, None]}, results


def test_fsdp2_replicated_cpu_refusal_is_decided_again_after_the_move():
    """A CPU prepare_gguf_int8 refuses int8 (weight not on CUDA); shard_model moving the layer to the GPU must leave
    it undecided so for_training can enable int8 there. Offloaded blocks restored onto a CPU mesh land on the CPU
    also under another default device."""
    _stub_packages()
    from unsloth_models_loader import load_models_module

    gp = _gp()
    native = load_models_module("fsdp2_native")
    model = _tiny_packed_lora_model(gp, layers = 1)
    bases = [
        m._modules["base_layer"]
        for m in model.modules()
        if isinstance(m._modules.get("base_layer"), gp.UnslothGGUFLinear)
    ]
    params = [m._parameters["weight_packed"] for m in bases]
    for m in bases:
        m.__dict__["_unsloth_gguf_int8_ok"] = False
    native._restore_offloaded_replicated(model, params, torch.device("cuda", 0))
    assert [m.__dict__.get("_unsloth_gguf_int8_ok") for m in bases] == [None, None]
    for m in bases:
        m.__dict__["_unsloth_gguf_packed_home"] = torch.device("cuda", 0)
        gp._GGUF_OFFLOADED_LAYERS.add(m)
    try:
        with torch.device("meta"):
            native._restore_offloaded_replicated(model, params, torch.device("cpu"))
    finally:
        for m in bases:
            gp._GGUF_OFFLOADED_LAYERS.discard(m)
    assert [str(m._parameters["weight_packed"].device) for m in bases] == ["cpu", "cpu"]
    assert not any("_unsloth_gguf_packed_home" in m.__dict__ for m in bases)


@pytest.mark.parametrize("kind", ["llama", "moe_file"])
def test_packed_gguf_fsdp2_sharded_load_matches_one_process(kind, tmp_path):
    _requirements("moe" if kind == "moe_file" else kind)
    if "fsdp2" not in _routes():
        pytest.skip("torch without fully_shard(ignored_params)")
    if kind == "moe_file":
        pytest.importorskip("transformers.models.qwen3_5_moe")
        pytest.importorskip("gguf")
        from test_gguf_packed_moe_export import _write_qwen35moe_gguf

        path = tmp_path / "tiny-moe.gguf"
        _write_qwen35moe_gguf(path)
    else:
        from test_gguf_packed_lora import _write_llama_gguf
        path = tmp_path / "tiny.gguf"
        _write_llama_gguf(path)
    routes = ("fsdp2_load", "fsdp2_load_replicated") if kind == "moe_file" else ("fsdp2_load",)
    with tempfile.TemporaryDirectory() as tmp:
        results = _spawn("_case_routes", tmp, kind = kind, path = str(path), routes = routes)
    _check(results, routes, kind)


def test_ep_load_gguf_cut_follows_the_per_module_offload_predicate(tmp_path):
    """A dict device map is decided per experts module: an all-CPU map dispatches nothing, so each rank still reads
    only its experts' GGUF rows (it used to read every expert). The accelerator + offloaded head / expert maps are
    unit-checked in test_ep_gguf_cut_offload_predicate (GGUF refuses disk offload, so a CPU world cannot load them)."""
    _requirements("moe")
    pytest.importorskip("transformers.models.qwen3_5_moe")
    pytest.importorskip("gguf")
    from test_gguf_packed_moe_export import _write_qwen35moe_gguf

    path = tmp_path / "tiny-moe.gguf"
    _write_qwen35moe_gguf(path)
    maps = {"none": None, "all_cpu": {"": "cpu"}, "split_cpu": {"model": "cpu", "lm_head": "cpu"}}
    with tempfile.TemporaryDirectory() as tmp:
        results = _spawn("_case_offload_maps", tmp, path = str(path), maps = maps)
    for rank, res in enumerate(results):
        assert res is not None and "error" not in res, (rank, res)
        for label in maps:
            assert res[label]["sharded_expert_stacks"] > 0 and res[label]["experts"] == [2], (
                rank,
                label,
                res,
            )


def test_ep_gguf_cut_offload_predicate():
    """_offloads_experts: an offloaded lm_head / embedding (beside an accelerator) keeps the cut; an offloaded
    experts module, its ancestor, or the root refuses it; string maps keep _keeps_experts_on_device's answer."""
    from unsloth_models_loader import load_models_module

    tpn = load_models_module("tp_native")
    root = torch.nn.Module()
    root.model = torch.nn.Module()
    root.model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(2)])
    for layer in root.model.layers:
        layer.mlp = torch.nn.Module()
        layer.mlp.experts = torch.nn.Module()
    root.lm_head = torch.nn.Linear(2, 2)
    experts = root.model.layers[1].mlp.experts

    def offloads(device_map):
        return tpn._offloads_experts({"device_map": device_map}, root, experts)

    # Another layer's offloaded experts leave every stack whole (never a mix of cut and whole stacks).
    tpn_blocks = tpn.moe_blocks_with_experts
    tpn.moe_blocks_with_experts = lambda model: [layer.mlp for layer in model.model.layers]
    tpn_chain = tpn._experts_chain
    tpn._experts_chain = lambda block: [block.experts]
    try:
        assert offloads({"model.layers.0": "cpu", "": 0})
        assert not offloads({"model": 0, "lm_head": "cpu"})
    finally:
        tpn.moe_blocks_with_experts, tpn._experts_chain = tpn_blocks, tpn_chain

    assert not offloads({"model": 0, "lm_head": "cpu"})
    assert not offloads({"model.embed_tokens": "cpu", "model.layers": 0, "lm_head": "cpu"})
    assert not offloads({"": "cpu"}) and not offloads({"model.layers.0.mlp": "cpu", "": "cpu"})
    assert offloads({"model.layers.1.mlp": "cpu", "": 0})
    assert offloads({"model.layers.1": "disk", "": "cpu"})
    assert offloads({"model.layers.1.mlp.experts.gate_up_proj": "cpu", "": 0})
    assert offloads({"": "cpu", "lm_head": 0})
    assert not offloads(None) and not offloads("cuda:0")
    allowed = tpn._cut_allowed_by_map
    assert allowed({"model": 0, "lm_head": "cpu"}) and allowed({"": "cpu"}) and allowed(None)
    assert not allowed("auto") and not allowed("cpu") and not allowed({"": "auto"})
