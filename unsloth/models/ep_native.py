# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Expert parallel: data parallel ranks that each keep only E / ep of every MoE block's routed experts.

    UNSLOTH_PARALLEL="ep=2" torchrun --nproc-per-node 2 train.py      # ep = world
    UNSLOTH_PARALLEL="ep=4" torchrun --nproc-per-node 8 train.py      # 2 replica groups of 4 expert ranks

    with expert_parallel_loading(ep_mesh):           # optional: 4-bit quantize-on-load keeps this rank's experts
        model, tokenizer = FastModel.from_pretrained(name, load_in_4bit = True)
    model = FastModel.get_peft_model(model, ...)
    apply_expert_parallel(model, mesh)               # 1-D ep mesh, or 2-D (replicas, "ep"), ep innermost

Every rank reads its own batches (DDP), or with Ulysses context parallel (UNSLOTH_PARALLEL="ep=2,cp=2") its shard
of each row's sequence: the experts are token-local, so a cp shard's tokens dispatch like a data parallel row's.
Everything but the routed experts stays whole and data parallel: DDP averages its gradients. Within an ep group rank r owns the contiguous experts [r E / ep, (r + 1) E / ep) and their
LoRA factors (sliced from the 1-GPU init, so the adapter equals one GPU's). Each experts call sends every token
once to each rank of its group owning one of its top-k experts (all-to-all), that rank runs its experts on the
(token, slot) pairs it got and the weighted outputs come back the same way, summed per token; the backward is the
same exchange reversed. The expert parameters are kept out of DDP: their gradients are divided by the world size
(DDP's average) and, with replica groups, summed over the groups holding the same experts. Clipping counts each
expert once, and a non-finite expert gradient on one rank makes every rank skip the fp16 step.

Any block the tensor parallel expert shard accepts (fused stacks with the expert on dim 0, biases included; the
experts call (hidden_states, top_k_index, top_k_weights) or gpt-oss' (router_indices, routing_weights)). A block
forward that computes its experts without that call (a fused / decode-only path) raises instead of silently using
E / ep experts. The 4-bit expert stacks reuse the tensor parallel expert-index slicing: bitwise the same bytes.
Collective: every rank must run the same number of MoE forwards; generate defaults to synced_gpus = True, so ranks
that finish first keep stepping. save_model writes the 1-GPU adapter (expert LoRA gathered). Trainer checkpoints
add each rank's trainable tensors and optimizer state (unsloth_ep/rankNNNNN.pt), which resume_from_checkpoint restores
on the same layout, and the 1-GPU optimizer.pt, which resumes on another layout or one GPU (portable_resume.py).
Merged / GGUF exports are refused under expert parallel."""

from __future__ import annotations

import contextlib
import functools
import inspect
import itertools
import os
import sys
import threading
import weakref

import torch
import torch.nn as nn

from .fsdp2_load import _BYTE_GATHER_DTYPES

__all__ = [
    "apply_expert_parallel",
    "expert_parallel_loading",
    "is_expert_parallel",
    "ep_full_adapter_state_dict",
    "ep_clip_grad_norm_",
    "ep_env_size",
    "ep_env_mesh",
    "ep_env_load",
    "ep_refuse_fast_inference",
    "ep_vllm_enabled",
    "ep_vllm_load_problem",
    "ep_vllm_family_problem",
    "ep_mark_vllm_local_experts",
    "ep_rank_local_full_lora",
    "ep_refuse_composition",
    "ep_refuse_per_expert_lists",
    "ep_refuse_trainer_fsdp",
    "ep_env_apply",
    "ep_trainer_setup",
    "ep_sync_expert_grads",
]

_EP = "_unsloth_ep"  # on each expert parameter: its gather layout; on the model: the mesh
_EP_ENV = "UNSLOTH_EP_SIZE"
_EP_REP = "_unsloth_ep_replicas"  # on the model: the replica mesh (ep < world), or None
_EP_LORA_B = "_unsloth_ep_lora_b_layout"  # on each sharded expert lora_B: the UNSLOTH_MOE_LORA_B_LAYOUT it was cut by


def fsdp2_offload_hint(model):
    ep = ep_env_size()
    if ep <= 1 or not getattr(model, "peft_config", None):
        return None
    return (
        f'Unsloth: on GPUs linked by PCIe, UNSLOTH_PARALLEL="ep={ep}" with offload_layers = N in from_pretrained saves '
        "about as much GPU memory as fsdp=1 and takes less time per step, if the system RAM holds those layers."
    )


def ep_env_size():
    try:
        return int(os.environ.get(_EP_ENV, "1") or 1)
    except ValueError:
        raise ValueError(f"Unsloth: {_EP_ENV}={os.environ.get(_EP_ENV)!r} is not an integer.")


def _env_size(name):
    try:
        return int(os.environ.get(name, "1") or 1)
    except ValueError:
        return 1  # parallel_env refuses it


def ep_env_group():
    return ep_env_size() * _env_size("UNSLOTH_TP_SIZE")


_ENV_MESH = []


def ep_env_mesh():
    """UNSLOTH_EP_SIZE / UNSLOTH_PARALLEL="ep=N": the 1-D ep mesh over every rank, or the 2-D (ep_rep, ep) mesh
    when ep divides the world (ep innermost: adjacent ranks share an expert group). Made once."""
    if not _ENV_MESH:
        import torch.distributed as dist
        from torch.distributed.device_mesh import init_device_mesh

        cuda = torch.cuda.is_available()
        if cuda and not dist.is_initialized() and not dist.is_nccl_available():
            raise RuntimeError(
                f"Unsloth: {_EP_ENV}={ep_env_size()} (expert parallel) runs its collectives over NCCL on CUDA GPUs, "
                "but this PyTorch build has no NCCL backend (torch.distributed.is_nccl_available() is False; "
                "native Windows builds ship without it). Use a PyTorch build with NCCL (Linux or WSL), or "
                "train on one GPU."
            )
        if cuda:
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        if not dist.is_initialized():
            # As parallel_env.ParallelLayout.mesh (torchrun's environment); the Trainer's accelerate reuses it.
            from ..nccl_env import init_default_process_group
            init_default_process_group("nccl" if cuda else "gloo")
        ep, world = ep_env_size(), dist.get_world_size()
        tp, pp = _env_size("UNSLOTH_TP_SIZE"), _env_size("UNSLOTH_PP_SIZE")
        if world % (ep * tp * pp):
            axes = f" x UNSLOTH_TP_SIZE={tp}" if tp > 1 else ""
            axes += f" x UNSLOTH_PP_SIZE={pp}" if pp > 1 else ""
            raise ValueError(f"Unsloth: {_EP_ENV}={ep}{axes} must divide WORLD_SIZE = {world}.")
        # tp (innermost in parallel_env's root mesh): ep data parallel rows of tp ranks share the experts.
        ep *= tp
        device = "cuda" if cuda else "cpu"
        if pp > 1:
            # The ranks of one pipeline stage (pp outermost, as parallel_env's root mesh).
            shape, names = (pp, world // (pp * ep), ep), ("ep_pp", "ep_rep", "ep")
            mesh = init_device_mesh(device, shape, mesh_dim_names = names)
            mesh = mesh["ep"] if shape[1] == 1 else mesh["ep_rep", "ep"]
        elif world == ep:
            mesh = init_device_mesh(device, (ep,), mesh_dim_names = ("ep",))["ep"]
        else:
            mesh = init_device_mesh(device, (world // ep, ep), mesh_dim_names = ("ep_rep", "ep"))
        _ENV_MESH.append(mesh)
    return _ENV_MESH[0]


def ep_env_load(fn, args, kwargs, sharded):
    """from_pretrained under UNSLOTH_EP_SIZE; `sharded` False (adapter or QAT load) loads in full."""
    _lists().keep_zoo_expert_loops()
    if not sharded:
        return fn(*args, **kwargs)
    try:
        with expert_parallel_loading(_split_mesh(ep_env_mesh())[0]):
            return fn(*args, **kwargs)
    except _tpn().HFDistributedKwargsError:
        raise  # a whole load would forward the same kwarg to transformers
    except ValueError as exc:
        if not str(exc).startswith("Unsloth:") or "sharded loading" not in str(exc):
            raise
        import torch.distributed as dist

        if dist.get_rank() == 0:
            print(
                f"{exc} Loading in full on every rank instead; get_peft_model shards the experts."
            )
        return fn(*args, **kwargs)


def ep_env_apply(model, preflight = None):
    """get_peft_model / Trainer.__init__ under UNSLOTH_EP_SIZE, on every rank (see apply_expert_parallel).
    preflight: a rank-local refusal (Trainer's prebuilt optimizer check) run inside the vote, so a rank it
    refuses still votes and its peers raise with it instead of waiting in the vote for it."""
    # Already expert parallel models go through too: apply_expert_parallel's vote returns them unchanged when
    # every rank agrees, and refuses on every rank when only some ranks hold one.
    if ep_env_size() > 1 and isinstance(model, nn.Module):
        _apply_expert_parallel(model, ep_env_mesh(), preflight)
    elif preflight is not None:
        preflight()
    return model


def _tp_left_experts(model):
    return any(
        getattr(m.__dict__.get("_unsloth_tp_plan"), "expert_parallel", 0) for m in _levels(model)
    )


def _tp_share(model):
    mesh = _tpn()._tp_meshes(model)[0] if _tpn().is_tensor_parallel(model) else None
    if mesh is None or mesh.size() == 1:
        return None
    return mesh.get_group(), mesh.get_local_rank(), mesh.size()


def _stage_group(model):
    """The process group of a pipeline stage's DDP-style replicas (UNSLOTH_PP_SIZE), which share its experts; None
    for a whole model, whose experts are shared by the world."""
    pp_native = sys.modules.get(f"{__package__}.pp_native")
    stage = None if pp_native is None else pp_native.pipeline_stage_of(model)
    if stage is None or stage.ddp_mesh is None:
        return None
    return stage.ddp_mesh.get_group()


def ep_refuse_composition(model):
    """Before apply_expert_parallel changes anything: a pipeline stage, a tensor parallel model or a live vLLM
    engine (its LoRA sync would send one rank's expert slice)."""
    levels = _levels(model)
    if _stage_group(model) is None and any(
        m.__dict__.get("_unsloth_pp") is not None or m.__dict__.get("_unsloth_pp_stage")
        for m in levels
    ):
        raise NotImplementedError(
            "Unsloth: expert parallel cannot be applied to a pipeline parallel stage (apply_pipeline_parallel): "
            "ep with pipeline parallel is not supported."
        )
    if _tpn().is_tensor_parallel(model) and not _tp_left_experts(model):
        raise NotImplementedError(
            "Unsloth: expert parallel cannot be applied to a tensor parallel model (apply_tensor_parallel) that "
            "already split its experts over the tp ranks; pass TPConfig(expert_parallel = <ep x tp>) or set "
            'UNSLOTH_PARALLEL="ep=N,tp=M".'
        )
    from .layout_offload import refuse_swapped

    refuse_swapped(model, "expert parallel")
    if any(
        getattr(m, "vllm_engine", None) is not None
        and getattr(m.vllm_engine, "_unsloth_expert_parallel", None) is None
        for m in levels
    ):
        raise NotImplementedError(
            "Unsloth: expert parallel cannot be applied to a model with a live vLLM engine (fast_inference = "
            "True): each rank would hold only its own experts' LoRA, and the vLLM LoRA sync would send one "
            "rank's slice. Load with fast_inference = False."
        )


_PER_EXPERT_LISTS = "per-expert Linear lists"


def _per_expert_lists_refusal(problems):
    lists = sorted({p for p in problems if isinstance(p, str) and p.startswith(_PER_EXPERT_LISTS)})
    if not lists or any(p is None for p in problems):
        return None
    return (
        f"Unsloth: expert parallel cannot shard this model's experts yet: {lists[0]}. Load with "
        f"load_in_4bit = False, or unset {_EP_ENV} (or ep in UNSLOTH_PARALLEL) and run DDP or UNSLOTH_FSDP2=1."
    )


def ep_refuse_per_expert_lists(model):
    """Right after from_pretrained under UNSLOTH_EP_SIZE, before get_peft_model: no MoE block shards because its
    experts are per-expert Linear lists (zoo's GptOssExpertsBnb4bit for a load_in_4bit gpt-oss)."""
    if not isinstance(model, nn.Module) or is_expert_parallel(model):
        return
    tpn, lists = _tpn(), _lists()
    problems = []
    for block in tpn.moe_blocks_with_experts(model):
        why = lists.fused_list_problem(block, ep_env_group())
        problem = None if why is None else tpn.expert_shard_problem(block, ep_env_group())
        if isinstance(problem, str) and problem.startswith(_PER_EXPERT_LISTS) and why != problem:
            problem = f"{problem}; not shardable as per-expert lists either: {why}"
        problems.append(problem)
    message = _per_expert_lists_refusal(problems)
    if message is not None:
        raise NotImplementedError(message)


def ep_refuse_trainer_fsdp(trainer):
    """Trainer.__init__: accelerate's FSDP (an `accelerate launch` FSDP config / fsdp args) would wrap and shard
    the per-rank expert slices at train() as if they were one tensor; DeepSpeed ZeRO would partition them and
    average their gradients over every rank the same way."""
    model = getattr(trainer, "model", None)
    if not isinstance(model, nn.Module) or not is_expert_parallel(model):
        return
    if getattr(trainer, "is_fsdp_enabled", False):
        raise NotImplementedError(
            "Unsloth: expert parallel cannot be combined with accelerate's FSDP (an accelerate FSDP config or "
            "TrainingArguments fsdp): every rank holds different experts. Launch with torchrun and DDP, or drop ep."
        )
    if getattr(trainer, "is_deepspeed_enabled", False):
        raise NotImplementedError(
            "Unsloth: expert parallel cannot be combined with DeepSpeed (an accelerate DeepSpeed config or "
            "TrainingArguments deepspeed): every rank holds different experts, and DeepSpeed would partition "
            "and average them as one tensor. Launch with torchrun and DDP, or drop ep."
        )


_EP_VLLM_ENV = "UNSLOTH_EP_VLLM"
# Checked per rank against one engine holding every expert (greedy tokens, logprobs, LoRA, GRPO); vision ones also with images.
# qwen2_moe, mixtral, qwen3_next: unsloth_zoo refuses expert LoRA (vLLM 0.34 wraps experts in 2-D FusedMoEWithLoRA).
_EP_VLLM_FAMILIES = ("qwen3_moe", "qwen2_moe", "qwen3_vl_moe", "mixtral", "qwen3_next")
_EP_VLLM_VISION_FAMILIES = ("qwen3_vl_moe",)


def _zoo_rebuilds_mixtral_experts():
    from unsloth_zoo.empty_model import get_model_layer_config
    return (
        "model.layers.{kk}.block_sparse_moe.gate.weight"
        in get_model_layer_config()["standard_layers"]
    )


def _zoo_splits_qwen3_next_gdn():
    from unsloth_zoo import empty_model
    return hasattr(empty_model, "_gdn_is_qwen3_next_layout")


_EP_VLLM_ZOO_FIXES = {
    "mixtral": (
        _zoo_rebuilds_mixtral_experts,
        "does not rebuild Mixtral's experts from vLLM's block_sparse_moe (unsloth-zoo #3110)",
    ),
    "qwen3_next": (
        _zoo_splits_qwen3_next_gdn,
        "cannot split Qwen3-Next's fused GDN in_proj_qkvz (unsloth-zoo #3113)",
    ),
}


def _ep_vllm_zoo_problem(model_type):
    fix = _EP_VLLM_ZOO_FIXES.get(model_type)
    if fix is None:
        return None
    probe, lacks = fix
    try:
        ok = bool(probe())
    except Exception:
        ok = False
    if ok:
        return None
    try:
        from unsloth_zoo import __version__ as zoo_version
    except Exception:
        zoo_version = "?"
    return (
        f"this unsloth_zoo ({zoo_version}) {lacks}, so fast_inference fails for {model_type} without expert "
        "parallel as well; upgrade unsloth_zoo"
    )


def ep_vllm_enabled():
    return os.environ.get(_EP_VLLM_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def _ep_vllm_refusal(why):
    return (
        f"Unsloth: {_EP_ENV}={ep_env_size()} (expert parallel) does not support vLLM (fast_inference = True) "
        f"here: {why}. Unset {_EP_ENV} (or ep in UNSLOTH_PARALLEL) to run this script with DDP or "
        "UNSLOTH_FSDP2=1, or load with fast_inference = False."
    )


def ep_vllm_load_problem(values, four_bit = False):
    if not ep_vllm_enabled():
        return f"{_EP_VLLM_ENV}=0"
    if (
        four_bit
        or values.get("load_in_8bit")
        or values.get("load_in_fp8")
        or values.get("gguf_file")
    ):
        return "only 16-bit weights are proven (load_in_4bit = False, no 8-bit / fp8 / GGUF)"
    if values.get("full_finetuning"):
        return "only LoRA is proven (full_finetuning = False)"
    world = int(os.environ.get("WORLD_SIZE", "1") or 1)
    if ep_env_size() != world:
        return f"vLLM's expert parallel spans every rank, so ep ({ep_env_size()}) must equal the world size ({world})"
    return None


def _ep_vllm_family(model_type):
    model_type = str(model_type)
    return model_type[: -len("_text")] if model_type.endswith("_text") else model_type


def ep_vllm_vision_problem(model_type):
    if _ep_vllm_family(model_type) not in _EP_VLLM_VISION_FAMILIES:
        return (
            f"vision models other than {', '.join(_EP_VLLM_VISION_FAMILIES)} are not proven "
            "with an expert parallel vLLM engine"
        )
    return None


def ep_vllm_family_problem(model_type):
    model_type = _ep_vllm_family(model_type)
    if model_type not in _EP_VLLM_FAMILIES:
        return f"{model_type} is not proven with an expert parallel vLLM engine (proven: {', '.join(_EP_VLLM_FAMILIES)})"
    return _ep_vllm_zoo_problem(model_type)


def ep_refuse_fast_inference(values, four_bit = False):
    if values.get("fast_inference"):
        why = ep_vllm_load_problem(values, four_bit)
        if why is not None:
            raise NotImplementedError(_ep_vllm_refusal(why))


def ep_mark_vllm_local_experts(model, llm):
    import torch.distributed as dist

    tpn = _tpn()
    ep_mesh = _split_mesh(ep_env_mesh())[0]
    ep, ranks = ep_mesh.size(), tuple(ep_mesh.mesh.tolist())
    if getattr(llm, "_unsloth_expert_parallel", None) != ep or dist.get_world_size() != ep:
        raise NotImplementedError(
            _ep_vllm_refusal(f"the vLLM engine is not expert parallel over all {ep} ranks")
        )
    marked = 0
    for block in tpn.moe_blocks_with_experts(model):
        leaf = tpn._experts_chain(block)[-1]
        E = leaf.__dict__.get("num_experts")
        if not isinstance(E, int) or E % ep or E // ep < 2:
            raise NotImplementedError(
                _ep_vllm_refusal(
                    f"{type(leaf).__name__} has {E} experts, not at least 2 per rank over {ep}"
                )
            )
        for name, p in list(leaf._parameters.items()):
            if p is None or p.dim() < 2:
                continue
            if p.shape[0] != E // ep:
                raise NotImplementedError(
                    _ep_vllm_refusal(
                        f"{type(leaf).__name__}.{name} {tuple(p.shape)} is not this rank's {E // ep} experts"
                    )
                )
            setattr(p, tpn._EXPERT_PRELOAD, (E, ep, ranks))
            marked += 1
    if marked == 0:
        raise NotImplementedError(_ep_vllm_refusal("no routed expert stack was found to mark"))
    tpn._patch_param_wrapper_preloaded_shape()
    return marked


EP_VLLM_SYNCS = [0]
EP_VLLM_RANK_LOCAL_SYNCS = [0]


def _vllm_reads_rank_local(layout):
    """vLLM reads lora_A (experts, r, in) and lora_B (out, r, experts), so rank blocks must slice the 1-GPU one."""
    dim, groups, per, E, E_pad, ep = layout
    return E_pad == E and ((dim == 0 and groups == 1) or (dim == 1 and per == 1))


def ep_rank_local_full_lora(
    model,
    state_dict,
    rank_local = False,
):
    tagged = {n: p for n, p in model.named_parameters() if getattr(p, _EP, None) is not None}
    if not tagged:
        return state_dict
    group = _mesh(model).get_group()
    import torch.distributed as dist

    rank = dist.get_group_rank(group, dist.get_rank())
    tpn = _tpn()
    out = dict(state_dict)
    done = 0
    experts = [(key, getattr(tagged[key], _EP)) for key in state_dict if key in tagged]
    if rank_local and not all(
        layout[0] not in ("4bit", _lists().LIST) and _vllm_reads_rank_local(layout)
        for _, layout in experts
    ):
        rank_local = False
    for key, value in state_dict.items():
        p = tagged.get(key)
        if p is None:
            continue
        layout = getattr(p, _EP)
        if layout[0] in ("4bit", _lists().LIST):
            raise NotImplementedError(
                f"Unsloth: the expert parallel vLLM LoRA sync does not support {key} ({layout[0]} experts)."
            )
        if rank_local:
            # Clone: vLLM scales lora_B in place; never alias the live LoRA.
            out[key] = value.detach().clone()
            done += 1
            continue
        dim, groups, per, E, E_pad, ep = layout
        local = value.detach()
        parts = [torch.zeros_like(local) for _ in range(ep)]
        parts[rank] = local
        per_rank = E_pad // ep
        pieces = [t.unflatten(dim, (groups, per_rank, per)) for t in parts]
        full = torch.cat(pieces, dim = dim + 1).flatten(dim, dim + 2)
        out[key] = tpn._trim_expert_pad(full, dim, groups, E, E_pad, per)
        done += 1
    if done == 0 and any(".lora_" in n for n in tagged):
        raise RuntimeError(
            "Unsloth: the expert parallel vLLM LoRA sync found no expert LoRA tensor in the adapter state dict."
        )
    EP_VLLM_SYNCS[0] += 1
    EP_VLLM_RANK_LOCAL_SYNCS[0] += bool(rank_local and done)
    return out


def _tpn():
    from . import tp_native
    return tp_native


@contextlib.contextmanager
def expert_parallel_loading(ep_mesh = None):
    """16-bit, bitsandbytes 4-bit or block-FP8 loads (transformers 5) keep only this rank's routed expert stacks, and
    pre-quantized packed NVFP4 / MXFP8 per-expert checkpoints read only this rank's experts; others load whole."""
    tpn = _tpn()
    with tpn._sharded_from_pretrained(
        {
            "mesh": ep_mesh,
            "plan": None,
            "quantize_on_load": tpn._tp_load_quantizing,
            "experts_only": True,
            "label": "expert parallel",
        }
    ) as state:
        yield state


def _a2a(x, send, recv, group):
    import torch.distributed as dist

    out = x.new_empty((sum(recv),) + tuple(x.shape[1:]))
    dist.all_to_all_single(
        out, x.contiguous(), output_split_sizes = recv, input_split_sizes = send, group = group
    )
    return out


def _own_rows(split, group):
    """(start, stop) of this rank's own rows in an exchange buffer laid out by `split`."""
    import torch.distributed as dist

    rank = dist.get_rank(group)
    start = sum(split[:rank])
    return start, start + split[rank]


def _remote_rows(out, recv, group):
    """The rows the other ranks sent, copied out of an all-to-all result (this rank's own stay with it)."""
    start, stop = _own_rows(recv, group)
    return torch.cat([out[:start], out[stop:]])


def _from_kept(x, send, recv, group, remote):
    """The all-to-all result rebuilt from the kept remote rows and this rank's own rows of `x`."""
    start, stop = _own_rows(recv, group)
    own, end = _own_rows(send, group)
    return torch.cat([remote[:start], x[own:end], remote[start:]])


class _Exchange(torch.autograd.Function):
    """All-to-all of rows (send[i] rows to rank i); the backward sends the gradients back the same way. Several
    tensors in one node, so every rank runs their backward exchanges in the same order."""

    @staticmethod
    def forward(ctx, send, recv, group, *tensors):
        ctx.split = (send, recv, group)
        return tuple(_a2a(t, send, recv, group) for t in tensors)

    @staticmethod
    def backward(ctx, *grads):
        send, recv, group = ctx.split
        return (None, None, None) + tuple(_a2a(g, recv, send, group) for g in grads)


def _tp_part(rows, share):
    _, rank, tp = share
    per = -(-rows // tp)
    lo = min(rank * per, rows)
    return slice(lo, min(lo + per, rows))


def _join_parts(share, rows, t):
    import torch.distributed as dist

    group, _, tp = share
    per = -(-rows // tp)
    if t.shape[0] < per:  # NCCL gathers equal sizes
        t = torch.cat([t, t.new_zeros((per - t.shape[0], *t.shape[1:]))])
    full = t.new_empty((per * tp, *t.shape[1:]))
    gather_into = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor
    gather_into(full, t.contiguous(), group = group)
    return full[:rows]


class _TakePart(torch.autograd.Function):
    """This tp rank's rows of tensors every tp rank holds; backward: the whole gradient on each of them."""

    @staticmethod
    def forward(ctx, share, *tensors):
        ctx.share, ctx.rows = share, tensors[0].shape[0]
        part = _tp_part(ctx.rows, share)
        return tuple(t[part].clone() for t in tensors)

    @staticmethod
    def backward(ctx, *grads):
        return (
            None,
            *(
                _join_parts(ctx.share, ctx.rows, g) if need else None
                for g, need in zip(grads, ctx.needs_input_grad[1:])
            ),
        )


class _JoinParts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, share, rows, t):
        ctx.share, ctx.rows = share, rows
        return _join_parts(share, rows, t)

    @staticmethod
    def backward(ctx, grad):
        return None, None, grad[_tp_part(ctx.rows, ctx.share)].contiguous()


class _KeptExchange(torch.autograd.Function):
    """_Exchange in a checkpoint replay whose first pass kept the remote rows: the same result and the same backward
    without asking for the rows again (every rank does so, or none)."""

    @staticmethod
    def forward(ctx, send, recv, group, kept, *tensors):
        ctx.split = (send, recv, group)
        return tuple(_from_kept(t, send, recv, group, k) for t, k in zip(tensors, kept))

    @staticmethod
    def backward(ctx, *grads):
        return (None,) + _Exchange.backward(ctx, *grads)


def _exchange(send, recv, group, kept, *tensors):
    if kept is None:
        return _Exchange.apply(send, recv, group, *tensors)
    return _KeptExchange.apply(send, recv, group, kept, *tensors)


# A checkpointed block sends every routed row three times each way: first pass, recompute, backward. The recompute's
# rows equal the first pass's, so they are kept on the GPU while it has the room for them.
_KEEP_ROWS_ENV = "UNSLOTH_EP_KEEP_ROWS"
# Keyed by the checkpoint's own frame (one per block call): the recompute takes the rows out, and the rows of a pass
# that never runs backward go with its graph.
_KEPT_ROWS = weakref.WeakKeyDictionary()
EP_KEPT_STATS = {"kept": 0, "reused": 0}


def _new_keep_state():
    return {"steps": 0, "peak": 0, "asked": None, "keep": False, "need": 0, "held": 0}


def _expert_shards(model):
    shards = (m.__dict__.get("_unsloth_tp_expert_shard") for m in model.modules())
    return [s for s in shards if s is not None and hasattr(s, "keep_state")]


def _reset_keep_state(model):
    """Each trainer measures its own steps: nothing carries over from an earlier trainer or another model."""
    state = _new_keep_state()
    for shard in _expert_shards(model):
        shard.keep_state = state
    return state


def _room_for_rows(shard, x):
    """Whether this rank wants to keep the exchanged rows of all its blocks until their recompute: the GPU memory that
    was still free at the peak of the earlier steps (so never in the first one) holds them with a margin."""
    value = os.environ.get(_KEEP_ROWS_ENV, "auto").strip().lower()
    if value in ("0", "false", "no", "off"):
        return False
    if value in ("1", "true", "yes", "on"):
        return True
    blocks, state = getattr(shard, "blocks", 0), getattr(shard, "keep_state", None)
    if not blocks or state is None or not state["steps"] or x.device.type != "cuda":
        return False
    asked = (state["steps"], x.shape[0])
    if state["asked"] == asked:
        return state["keep"]
    # Up to every token's row from each other rank, on the way in and on the way back.
    need = 2 * blocks * (shard.ep - 1) * x.shape[0] * x.shape[1] * x.element_size()
    try:
        state["peak"] = max(state["peak"], torch.cuda.max_memory_allocated(x.device))
        free = torch.cuda.mem_get_info(x.device)[0] + torch.cuda.memory_reserved(x.device)
    except Exception:
        return False
    # The rows kept before are part of that peak.
    keep = free - state["peak"] + state["held"] > 1.25 * need + 2**30
    state.update(asked = asked, keep = keep, need = need)
    return keep


def _compiler_disable(fn):
    disable = getattr(getattr(torch, "compiler", None), "disable", None)
    if disable is None:  # torch < 2.1
        import torch._dynamo as dynamo
        disable = dynamo.disable
    return disable(fn)


def _route_width(route, tokens):
    """reshape(tokens, -1) cannot infer the width of an empty tensor."""
    if tokens:
        return -1
    return route.shape[-1] if route.dim() > 1 else 1


def _destinations(owner, ep):
    return owner.new_zeros((owner.shape[0], ep), dtype = torch.bool).scatter_(1, owner, True)


# Trailing pads are not dispatched: no real row reads a later position (causal attention, forward recurrence).
# Left and interior pads are kept: a left pad's logits predict the first real token.
_DROP_PAD_ENV = "UNSLOTH_EP_DROP_PADDING"
_PAD_HOOKED = "_unsloth_ep_pad_mask_hook"
EP_PADDING_STATS = {"masked_calls": 0, "pairs_sent": 0, "pad_rows": 0, "replayed": 0}
_LIVE_MASKS = threading.local()
_PAD_KEEP = weakref.WeakKeyDictionary()
# Replays reuse the first pass's (send, recv) counts; all ranks must record and replay the same calls in order.
_SPLIT_COUNTS = weakref.WeakKeyDictionary()
_REPLAY_COUNTS_ENV = "UNSLOTH_EP_REPLAY_COUNTS"
EP_REPLAY_STATS = {"counts_stored": 0, "counts_reused": 0}
# Plain reentrant checkpoint: its no_grad first pass stores kept rows under that call's autograd node, which runs the
# recompute; two outstanding forwards cannot read each other's rows. No checkpoint function is rebound.
_PAD_PENDING = "_unsloth_ep_pad_pending"
_MISSING_KEEP = object()


def _drop_padding_enabled():
    return os.environ.get(_DROP_PAD_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def _trailing_kept(mask):
    real = (mask != 0).to(torch.int32)
    return (real.flip(-1).cummax(-1).values.flip(-1) != 0).reshape(-1)


def _mask_position(module):
    import inspect
    try:
        names = list(inspect.signature(module.forward).parameters)
    except (TypeError, ValueError):
        return None
    return names.index("attention_mask") if "attention_mask" in names else None


def _checkpoint_call():
    """The autograd node of the innermost torch reentrant checkpoint running (first pass or recompute), else None."""
    import sys
    from torch.utils import checkpoint as ck

    path = ck.__file__
    f = sys._getframe(2)
    while f is not None:
        code = f.f_code
        if code.co_filename == path and code.co_name in ("forward", "backward"):
            ctx = f.f_locals.get("ctx")
            if ctx is not None and hasattr(ctx, "run_function"):
                return ctx
        f = f.f_back
    return None


def _install_padding_mask(model):
    tpn = _tpn()
    decoder = tpn._decoder_of(tpn._unwrap(model))
    if decoder is None or decoder.__dict__.get(_PAD_HOOKED) is not None:
        return False
    position = _mask_position(decoder)
    if position is None:
        decoder.__dict__[_PAD_HOOKED] = False
        return False

    @_compiler_disable
    def pre(module, args, kwargs):
        mask = kwargs.get("attention_mask")
        if mask is None and len(args) > position:
            mask = args[position]
        # Only a 2-D non-float [batch, seq] mask lines up with the flattened rows; 4-D, dict, BlockMask do not.
        if not (
            isinstance(mask, torch.Tensor) and mask.dim() == 2 and not mask.is_floating_point()
        ):
            mask = None
        stack = getattr(_LIVE_MASKS, "stack", None)
        if stack is None:
            stack = _LIVE_MASKS.stack = []
        stack.append([mask, None, torch.is_grad_enabled()])

    @_compiler_disable
    def post(module, args, kwargs, output):
        stack = getattr(_LIVE_MASKS, "stack", None)
        if stack:
            stack.pop()

    decoder.register_forward_pre_hook(pre, with_kwargs = True)
    decoder.register_forward_hook(post, with_kwargs = True, always_call = True)
    decoder.__dict__[_PAD_HOOKED] = True
    return True


def _saved_tensor_hooks_active():
    top = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
    if top is None:
        return True  # cannot tell: assume a checkpoint is recording
    try:
        return bool(top(True))
    except Exception:
        return True


def _routing_call():
    gc = _tpn()._loaded_zoo_module("gradient_checkpointing")
    current = getattr(gc, "_current_routing_frame", None)
    if not callable(current) or torch.compiler.is_compiling():
        return None
    frame = current()
    if frame is None or getattr(frame, "current", None) is None:
        return None
    return frame, frame.current


def _kept_rows(
    tokens,
    device,
    owner = None,
):
    """Bool [tokens] of rows to dispatch, or None for all. A checkpoint replay reuses the first pass's choice."""
    call = _routing_call()
    if call is not None and call[0].replaying:
        keep = _PAD_KEEP.get(call[0], {}).get(call[1])
        if keep is None or keep.shape[0] != tokens:
            return None
        EP_PADDING_STATS["replayed"] += 1
        return keep
    stack = getattr(_LIVE_MASKS, "stack", None)
    live = stack[-1] if stack else None
    pending = owner.__dict__.get(_PAD_PENDING) if owner is not None else None
    if live is None and pending and call is None and torch.is_grad_enabled():
        # Plain reentrant recompute: replay the first pass's rows; another row set draws other dropout masks.
        keep = pending.pop(_checkpoint_call(), _MISSING_KEEP)
        if keep is _MISSING_KEEP or keep is None or keep.shape[0] != tokens:
            return None
        EP_PADDING_STATS["replayed"] += 1
        return keep
    mask = live[0] if live else None
    keep = None
    if (
        mask is not None
        and mask.numel() == tokens
        and _drop_padding_enabled()
        # Grad-on checkpoint with no routing record: replay cannot tell pad rows apart, so send every row.
        and (call is not None or not torch.is_grad_enabled() or not _saved_tensor_hooks_active())
    ):
        keep = live[1]
        if keep is None or keep.device != device:
            keep = live[1] = _trailing_kept(mask.to(device = device, non_blocking = True))
    if call is not None:
        _PAD_KEEP.setdefault(call[0], {})[call[1]] = keep
    elif owner is not None and live is not None and live[2] and not torch.is_grad_enabled():
        ckpt = _checkpoint_call()
        if ckpt is None:
            return keep
        # Weak keys: a forward whose backward never runs frees its graph and the entry with it.
        pending = owner.__dict__.setdefault(_PAD_PENDING, weakref.WeakKeyDictionary())
        pending[ckpt] = keep
    return keep


_EP_ROWS_ENV = "UNSLOTH_EP_EXPERT_ROWS"


def _ep_expert_rows():
    """N rows per checkpointed experts call on this rank (no per-chunk collective); unset or 0 = one call."""
    value = os.environ.get(_EP_ROWS_ENV, "").strip()
    if not value:
        return None
    try:
        rows = int(value)
    except ValueError:
        rows = -1
    if rows < 0:
        raise ValueError(f"Unsloth: {_EP_ROWS_ENV}={value!r} must be a row count >= 0 (0 = off).")
    return rows or None


def _qat_stack_reads(shard):
    leaf = getattr(shard, "leaf", None)
    if not isinstance(leaf, nn.Module):
        return []
    try:
        from .qat_expert_stacks import _HOOKS
    except Exception:
        return []
    return [
        (m, name, q, t)
        for m in leaf.modules()
        for name, (q, t) in (m.__dict__.get(_HOOKS) or {}).items()
        if name in m.__dict__ and m._parameters.get(name) is not None
    ]


@contextlib.contextmanager
def _qat_stacks_for_recompute(reads, cache):
    """Put back the Q(W) that QAT's post-hook removed, or the recompute reads the 16-bit parameter."""
    put = []
    try:
        for m, name, q, t in reads:
            if name in m.__dict__:
                continue
            w = cache.get((id(m), name))
            if w is None:
                from .qat_expert_stacks import _quantize_stack

                p = m._parameters[name]
                with torch.no_grad():
                    w = _quantize_stack(p, q, t)
                w = cache[(id(m), name)] = w.requires_grad_(p.requires_grad)
            m.__dict__[name] = w
            put.append((m, name))
        yield
    finally:
        for m, name in put:
            m.__dict__.pop(name, None)


def _ep_expert_chunk(
    shard,
    prior,
    dense,
    got_x,
    row,
    ic,
    wc,
    qat_reads = (),
    qat_cache = None,
):
    xc = _tpn()._rows_gather(got_x, row)
    if dense:
        # 4.x gpt-oss experts take E from routing_weights' width: rebuild it dense over the local experts.
        wc = wc.new_zeros((wc.shape[0], shard.per_rank)).scatter(1, ic, wc)
    with _tpn()._expert_locals(shard), _qat_stacks_for_recompute(qat_reads, qat_cache):
        yc = prior(xc, ic, wc)
    return yc.reshape(-1, yc.shape[-1])


def _ep_experts_chunked(shard, prior, dense, got_x, row, ic, wc, rows):
    # torch's own: smart GC's replacement would offload each chunk and drop closed-over expert LoRA grads.
    checkpoint = _tpn()._torch_checkpoint()
    qat_reads, qat_cache = _qat_stack_reads(shard), {}
    # Rows arrive in source-rank order: sort by local expert so each chunk reads a few experts, not all of them.
    order = torch.argsort(ic.reshape(-1), stable = True)
    row, ic, wc = row[order], ic[order], wc[order]

    y_got = None
    for start in range(0, row.numel(), rows):
        part = slice(start, start + rows)
        args = (shard, prior, dense, got_x, row[part], ic[part], wc[part], qat_reads, qat_cache)
        if torch.is_grad_enabled():
            yc = checkpoint(_ep_expert_chunk, *args, use_reentrant = False)
        else:
            yc = _ep_expert_chunk(*args)
        if y_got is None:
            y_got = yc.new_zeros((got_x.shape[0], yc.shape[-1]))
        _tpn()._rows_add_(y_got, row[part], yc)
    shard.chunked_calls = getattr(shard, "chunked_calls", 0) + 1
    return y_got


def _keep_rows(shard, call, rows_in, y_back, send, group):
    if rows_in is None:
        return
    state = getattr(shard, "keep_state", None)
    if state is not None:  # only rows that every rank agreed to keep are part of the peak
        state["held"] = max(state["held"], state["need"])
    with torch.no_grad():
        _KEPT_ROWS.setdefault(call[0], {})[call[1]] = (
            *rows_in,
            [_remote_rows(y_back, send, group)],
        )
    EP_KEPT_STATS["kept"] += 1


# Data-dependent splits and all_to_all: kept out of Dynamo graphs.
@_compiler_disable
def _ep_experts(shard, prior, hidden, index, weights):
    import torch.distributed as dist

    tpn = _tpn()
    shape = hidden.shape
    x = hidden.reshape(-1, shape[-1])
    tokens = whole = x.shape[0]
    index = index.reshape(tokens, _route_width(index, tokens))
    dense = tpn._dense_routing(shard, index, weights)
    if dense:
        # Checkpoint replay holds [tokens, top_k] until backward, so narrow to slot order before routing.
        weights = tpn._slot_weights(shard, index, weights)
    weights = weights.reshape(tokens, _route_width(weights, tokens))
    routing = tpn._moe_checkpoint_routing()
    if routing is not None:
        index, weights = routing(shard.leaf, index, weights)
    group, ep = shard.group, shard.ep
    shard.calls += 1
    share = getattr(shard, "tp_share", None)
    if share is not None:
        # Every tp rank holds the same tokens: each sends its own part, and all get every output back.
        part = _tp_part(tokens, share)
        x, weights = _TakePart.apply(share, x, weights)
        index = index[part]
        tokens = x.shape[0]
        shard.shared_calls = getattr(shard, "shared_calls", 0) + 1
    # Each token goes once to every rank owning one of its experts.
    owner = torch.div(index, shard.per_rank, rounding_mode = "floor").clamp_(0, ep - 1)
    # Masked ids (num_experts, from transformers 4.x gpt-oss) go to spare column ep, sliced off below.
    owner.masked_fill_(index >= shard.experts, ep)
    need = _destinations(owner, ep + 1)[:, :ep]
    keep = _kept_rows(whole, need.device, shard)
    if keep is not None:
        keep = keep if share is None else keep[part]
        need &= keep.unsqueeze(1)
        EP_PADDING_STATS["masked_calls"] += 1
        EP_PADDING_STATS["pad_rows"] = EP_PADDING_STATS["pad_rows"] + (~keep).sum()
    dest, token = need.t().nonzero(as_tuple = True)  # grouped by destination rank
    call = _routing_call() if os.environ.get(_REPLAY_COUNTS_ENV, "1") != "0" else None
    split, keeping, kept = None, False, (None, None, None)
    if call is not None and call[0].replaying:
        split = _SPLIT_COUNTS.get(call[0], {}).get(call[1])
        kept = _KEPT_ROWS.get(call[0], {}).pop(call[1], kept)
        EP_KEPT_STATS["reused"] += kept[0] is not None
        if split is not None and sum(split[0]) != dest.numel():
            raise RuntimeError(
                "Unsloth: an expert parallel checkpoint replay routed a different number of rows than its first "
                f"pass ({dest.numel()} vs {sum(split[0])}); set {_REPLAY_COUNTS_ENV}=0 and report this."
            )
    if split is not None:
        send, recv = split
        EP_REPLAY_STATS["counts_reused"] += 1
    else:
        first = call is not None and not call[0].replaying
        # The lowest bit asks to keep the rows for the recompute: all ranks do, or none.
        send = torch.bincount(dest, minlength = ep) * 2 + int(first and _room_for_rows(shard, x))
        counts = torch.empty_like(send)
        dist.all_to_all_single(counts, send, group = group)
        send, recv = send.tolist(), counts.tolist()
        keeping = first and all(n & 1 for n in recv)
        send, recv = [n >> 1 for n in send], [n >> 1 for n in recv]
        if first:
            _SPLIT_COUNTS.setdefault(call[0], {})[call[1]] = (send, recv)
            EP_REPLAY_STATS["counts_stored"] += 1
    EP_PADDING_STATS["pairs_sent"] += sum(send)
    (got_index,) = _exchange(send, recv, group, kept[0], index.index_select(0, token))
    got_x, got_w = _exchange(
        send, recv, group, kept[1], tpn._rows_gather(x, token), tpn._rows_gather(weights, token)
    )
    rows_in = None
    if keeping:
        with torch.no_grad():
            rows_in = [
                [_remote_rows(t, recv, group) for t in ts] for ts in ((got_index,), (got_x, got_w))
            ]
    lo, hi = shard.lo, shard.hi
    row, slot = ((got_index >= lo) & (got_index < hi)).nonzero(as_tuple = True)
    chunk = _ep_expert_rows()
    if chunk is not None and row.numel() > chunk:
        y_got = _ep_experts_chunked(
            shard,
            prior,
            dense,
            got_x,
            row,
            (got_index[row, slot] - lo).unsqueeze(1),
            got_w[row, slot].unsqueeze(1),
            chunk,
        )
        (y_back,) = _exchange(recv, send, group, kept[2], y_got)
        _keep_rows(shard, call, rows_in, y_back, send, group)
        y = tpn._rows_sum(tokens, token, y_back)
        y = y if share is None else _JoinParts.apply(share, whole, y)
        return y.reshape(*shape[:-1], y.shape[-1])
    idle = row.numel() == 0
    recv_rows = got_x.shape[0]
    tie = None
    if idle:
        # Nothing routed: zero row keeps expert grads defined; ranks run the exchange backward.
        tie = got_x[:0].sum() + got_w[:0].sum()
        xc = got_x.new_zeros((1, x.shape[-1])) + got_x[:0].sum()
        ic = got_index.new_zeros((1, 1))
        wc = got_w.new_zeros((1, 1)) + got_w[:0].sum()
    else:
        xc = tpn._rows_gather(got_x, row)
        ic = (got_index[row, slot] - lo).unsqueeze(1)
        wc = got_w[row, slot].unsqueeze(1)
    # The gathers' backward keeps only shapes and indices: drop the receive buffers before the experts run, so
    # their peak does not also hold every received row.
    del got_x, got_w, got_index
    if dense:
        # 4.x gpt-oss experts take E from routing_weights' width: rebuild it dense over the local experts.
        wc = wc.new_zeros((wc.shape[0], shard.per_rank)).scatter(1, ic, wc)
    # Per-expert Parameters: AdamW would step a zero grad, so the idle zero row runs without grad; only its dtype is used.
    no_grad = idle and getattr(shard, "idle_skips_experts", False)
    if no_grad:
        shard.idle_skips = getattr(shard, "idle_skips", 0) + 1
    with tpn._expert_locals(shard), torch.no_grad() if no_grad else contextlib.nullcontext():
        yc = prior(xc, ic, wc)
    yc = yc.reshape(-1, yc.shape[-1])  # transformers 4.x gpt-oss returns [rows, 1, hidden]
    y_got = yc.new_zeros((recv_rows, yc.shape[-1]))
    if not idle:
        y_got = tpn._rows_add_(y_got, row, yc)
    elif no_grad:
        y_got = y_got + tie.to(y_got.dtype)
        # Frozen inputs (experts-only LoRA): busy ranks still run the exchange backward through their experts.
        if (
            torch.is_grad_enabled()
            and not y_got.requires_grad
            and any(p.requires_grad for p in shard.leaf.parameters())
        ):
            y_got.requires_grad_()
    else:
        y_got = y_got + yc[:0].sum()
    (y_back,) = _exchange(recv, send, group, kept[2], y_got)
    _keep_rows(shard, call, rows_in, y_back, send, group)
    y = tpn._rows_sum(tokens, token, y_back)
    y = y if share is None else _JoinParts.apply(share, whole, y)
    return y.reshape(*shape[:-1], y.shape[-1])


def _ep_experts_forward(shard, prior):
    tpn = _tpn()

    def forward(*args, **kwargs):
        call = tpn._expert_call_args(args, kwargs)
        if call is None:
            raise RuntimeError(
                f"Unsloth: expert parallel experts of {type(shard.block).__name__} were called with "
                f"{len(args)} positional / {sorted(kwargs)} keyword arguments, not {tpn._EXPERT_CALL}."
            )
        return _ep_experts(shard, prior, *call)

    forward._unsloth_ep_experts = True
    return forward


def _localize(shard, ep):
    """DDP-ignored local params from DTensor shards; each tagged (dim, groups, per, E, E_pad)."""
    tpn = _tpn()
    for owner, name in shard.swaps:
        dt = owner._parameters[name]
        layout = owner.__dict__.get("_unsloth_tp_layouts", {}).pop(name, None)
        dim, _parts, _tp, (groups, E, E_pad, per) = layout
        local = nn.Parameter(dt.to_local().detach().contiguous(), requires_grad = dt.requires_grad)
        setattr(local, _EP, (dim, groups, per, E, E_pad, ep))
        owner._parameters[name] = local
    shard.swaps = []  # nothing left to swap: the parameters are local
    for p in shard.leaf._parameters.values():
        # Frozen quantized stacks (bitsandbytes 4-bit, zoo's packed NVFP4 / MXFP8 / MXFP4): already this rank's
        # experts, never in an adapter, never gathered.
        if tpn._is_params4bit(p) or tpn._is_packed_expert(p):
            p.__dict__.pop("_unsloth_tp_layout", None)
            setattr(p, _EP, ("4bit", shard.experts, ep))


def is_expert_parallel(model):
    return any(m.__dict__.get(_EP) is not None for m in _levels(model))


def _levels(model):
    inner = model.__dict__.get("_modules", {}).get("module")  # a DDP wrapper
    return _tpn()._tp_chain(inner if isinstance(inner, nn.Module) else model)


def _ep_params(model):
    return [(n, p) for n, p in model.named_parameters() if getattr(p, _EP, None) is not None]


def _sync_replica_adapters(model, rep_mesh):
    """ep < world: sync each expert's trainable or LoRA params from its first replica (DDP skips expert params)."""
    import torch.distributed as dist

    group = rep_mesh.get_group()
    src = dist.get_global_rank(group, 0)
    with torch.no_grad():
        for name, p in _ep_params(model):
            if not p.is_floating_point() or not (p.requires_grad or "lora_" in name):
                continue
            work = p.data if p.data.is_contiguous() else p.data.contiguous()
            dist.broadcast(work, src = src, group = group)
            if work is not p.data:
                p.data.copy_(work)


def _split_mesh(mesh):
    """(ep mesh, replica mesh or None) of a 1-D ep mesh or a 2-D (ep_rep, ep) mesh."""
    if mesh.ndim == 1:
        return mesh, None
    names = mesh.mesh_dim_names
    if mesh.ndim != 2 or names is None or names[1] != "ep":
        raise ValueError(
            "Unsloth: apply_expert_parallel takes a 1-D ep mesh or a 2-D (replicas, 'ep') mesh, ep innermost."
        )
    return mesh["ep"], mesh[names[0]]


def _ep_setup_plan(model, mesh, world):
    """The checks apply_expert_parallel makes before changing a module; raises on refusal, changes nothing."""
    tpn = _tpn()
    ep_refuse_composition(model)
    ep_mesh, rep_mesh = _split_mesh(mesh)
    ep, rank = ep_mesh.size(), ep_mesh.get_local_rank()
    if ep * (rep_mesh.size() if rep_mesh is not None else 1) != world:
        raise NotImplementedError(
            f"Unsloth: expert parallel needs ep x replicas = the world size ({world}), got ep {ep}; "
            "with tensor parallel the ep mesh spans whole rows of tp ranks; ep with pipeline parallel is not supported."
        )
    if any(m.__dict__.get("_unsloth_fsdp2_native") for m in _levels(model)):
        raise NotImplementedError("Unsloth: expert parallel must be applied before FSDP2.")
    share = _tp_share(model)
    if share is not None and ep % share[2]:
        raise ValueError(
            f"Unsloth: with tensor parallel over {share[2]} ranks the expert parallel mesh must span whole rows of "
            f"them, got {ep} ranks."
        )
    _lists().check_remote_layout(model, ep, rank, ep_mesh.mesh.tolist())
    blocks = tpn.moe_blocks_with_experts(model)
    sharded, kept, listed, fused_lists = [], [], [], []
    for block in blocks:
        problem = tpn.expert_shard_problem(block, ep)
        if problem is None and ep > 1:
            sharded.append(block)
        elif ep > 1 and _lists().list_shard_problem(block, ep) is None:
            # transformers 4.x per-expert ModuleList: the block loops its experts itself
            listed.append(block)
        elif ep > 1 and _lists().fused_list_problem(block, ep) is None:
            # one experts call over per-expert Linear lists (zoo's load_in_4bit gpt-oss)
            fused_lists.append(block)
        else:
            why = _lists().fused_list_problem(block, ep) if ep > 1 else None
            if (
                isinstance(problem, str)
                and problem.startswith(_PER_EXPERT_LISTS)
                and why != problem
            ):
                problem = f"{problem}; not shardable as per-expert lists either: {why}"
            kept.append((block, problem))
    for block, problem in kept:
        chain = tpn._experts_chain(block)
        if (
            chain
            and any(
                getattr(p, tpn._EXPERT_PRELOAD, None) is not None
                for p in chain[-1]._parameters.values()
            )
        ) or any(_lists().is_remote(p) for p in block.parameters()):
            raise ValueError(
                f"Unsloth: expert_parallel_loading kept only this rank's experts of "
                f"{type(block).__name__}, but they cannot be sharded now ({problem}); load in full."
            )
    if not sharded and not listed and not fused_lists:
        message = _per_expert_lists_refusal([p for _, p in kept]) if ep > 1 else None
        if message is not None:
            raise NotImplementedError(message)
        reasons = sorted({str(p) for _, p in kept})[:3]
        raise ValueError(f"Unsloth: expert parallel found no shardable MoE block ({reasons}).")
    # Each tp rank sends its own copy of a token to per-expert modules: another mask per copy, so the ranks would diverge.
    if share is not None and any(
        isinstance(m, nn.Dropout) and m.p > 0
        for b in listed
        for m in b._modules["experts"].modules()
    ):
        raise NotImplementedError(
            "Unsloth: lora_dropout on the experts is not supported under expert parallel with tensor parallel on "
            "transformers 4.x. Use lora_dropout = 0, transformers 5, or ep without tp."
        )
    return ep_mesh, rep_mesh, ep, rank, sharded, kept, listed, fused_lists


def _ep_preload_problem(leaf, E, E_pad, ep_mesh, ep):
    """What _shard_moe_experts would refuse mid-mutation about a stack expert_parallel_loading already cut, or None."""
    tpn = _tpn()
    want = (E, ep, tuple(ep_mesh.mesh.tolist()))
    for name, p in leaf._parameters.items():
        preload = None if p is None else getattr(p, tpn._EXPERT_PRELOAD, None)
        if preload is None:
            continue
        plain = not (tpn._is_params4bit(p) or tpn._is_packed_expert(p))
        if preload != want or (plain and E_pad != E):
            return (
                f"Unsloth: the experts '{name}' were sharded by expert_parallel_loading as {preload} (experts, "
                f"ranks, rank ids), not over this mesh; pass the same ep mesh to both."
            )
    return None


def _ep_block_plan(model, ep, ep_mesh, sharded, kept, listed, fused_lists):
    """Everything that decides which rank owns which expert of which layer: block paths, expert counts and
    experts per rank (UNSLOTH_EP_ONE_EXPERT_SHARD, the loaded zoo), and the LoRA B layouts the shard cuts by.
    Raises what the shard would refuse half way (a stale load-time cut), so the vote sees it first."""
    tpn = _tpn()
    paths = {id(m): n for n, m in model.named_modules()}

    def where(block):
        return (paths.get(id(block), "?"), type(block).__name__)

    plan_sharded = []
    for block in sharded:
        chain = tpn._experts_chain(block)
        leaf = chain[-1]
        E = leaf.num_experts
        per_rank = tpn.moe_experts_per_rank(leaf, ep)
        problem = _ep_preload_problem(leaf, E, per_rank * ep, ep_mesh, ep)
        if problem is not None:
            raise ValueError(problem)
        layouts = tuple(
            (i, str(adapter), tpn._lora_b_layout(wrapper, adapter))
            for i, wrapper in enumerate(chain[:-1])
            for adapter in getattr(wrapper, "lora_A", {})
        )
        plan_sharded.append(where(block) + (E, per_rank, layouts))
    plan_listed = []
    for block in listed:
        E = len(block._modules["experts"])
        plan_listed.append(where(block) + (E, -(-E // ep)))
    plan_fused = []
    for block in fused_lists:
        E = block._modules["experts"].num_experts
        plan_fused.append(where(block) + (E, E // ep))
    return (
        ep,
        tuple(plan_sharded),
        tuple(plan_listed),
        tuple(plan_fused),
        tuple(where(b) for b, _ in kept),
    )


_PLAN_PARTS = (
    "ep",
    "sharded blocks",
    "per-expert list blocks",
    "fused list blocks",
    "blocks kept whole",
)


def _plan_difference(mine, other):
    for part, a, b in zip(_PLAN_PARTS, mine, other):
        if a == b:
            continue
        if isinstance(a, tuple) and isinstance(b, tuple):
            for i, (x, y) in enumerate(zip(a, b)):
                if x != y:
                    return f"{part} #{i}: {y} there, {x} here"
            return f"{part}: {len(b)} there, {len(a)} here"
        return f"{part}: {b} there, {a} here"
    return "unknown difference"


def _ep_world_vote(
    already,
    error,
    plan,
    group = None,
):
    """One all_gather_object over the world before any module changes. Each rank sends one of: already expert
    parallel, its refusal, or its shard plan. Every rank reaches the same outcome: True (all already expert
    parallel, nothing to do), False (one identical plan: shard), or the same refusal raised everywhere."""
    import torch.distributed as dist

    if error is not None:
        mine = ("error", f"{type(error).__name__}: {error}"[:1000])
    elif already:
        mine = ("ep", None)
    else:
        mine = ("plan", plan)
    votes = [None] * dist.get_world_size(group)
    try:
        dist.all_gather_object(votes, mine, group = group)
    except Exception as exc:
        raise RuntimeError(
            f"Unsloth: apply_expert_parallel's expert plan vote did not complete on every rank ({type(exc).__name__}: "
            f"{str(exc)[:300]}). apply_expert_parallel, and get_peft_model / Trainer under UNSLOTH_EP_SIZE, must "
            "run on every rank of the world, re-applying to an already expert parallel model included: a rank that "
            "skips the call, or raises before it, leaves its peers waiting here until the process group timeout."
        ) from exc
    me = dist.get_rank(group)
    if error is not None:
        raise error
    failed = next(((r, v[1]) for r, v in enumerate(votes) if v[0] == "error"), None)
    if failed is not None:
        raise RuntimeError(
            f"Unsloth: apply_expert_parallel was refused on another rank: rank {failed[0]} failed ({failed[1]})."
        )
    done = [r for r, v in enumerate(votes) if v[0] == "ep"]
    if len(done) == len(votes):
        return True
    if done:
        fresh = [r for r, v in enumerate(votes) if v[0] != "ep"]
        raise ValueError(
            f"Unsloth: apply_expert_parallel found an expert parallel model on rank(s) {done} but an unsharded "
            f"one on rank(s) {fresh}; every rank must hold the same model. Rebuild it on every rank (or on none) "
            "before applying expert parallel again."
        )
    for r, (_, other) in enumerate(votes):
        if other != plan:
            raise ValueError(
                f"Unsloth: apply_expert_parallel found a different expert layout on rank {r} than on rank {me} "
                f"({_plan_difference(plan, other)}); every rank must hold the same model with the same "
                "UNSLOTH_* environment and the same unsloth / unsloth_zoo versions."
            )
    return False


def apply_expert_parallel(model, mesh = None):
    """Shard MoE blocks' routed experts by index over ep ranks; blocks that cannot be cut exactly stay whole.

    Collective: with more than one process, call it on every rank of the world with the same model, also to
    re-apply it to an already expert parallel model (a no-op when every rank holds one). One vote over the world
    precedes any change, so ranks that disagree on the expert plan, or hold a sharded model on some ranks and an
    unsharded one on others, all raise instead of diverging. A call on some ranks only waits for the others until
    the process group timeout and then raises."""
    return _apply_expert_parallel(model, mesh, None)


def _apply_expert_parallel(model, mesh, preflight):
    import torch.distributed as dist

    tpn = _tpn()
    if mesh is None:
        mesh = tpn._world_mesh()
    stage = _stage_group(model) if dist.is_initialized() else None
    world = dist.get_world_size(stage) if dist.is_initialized() else 1
    already = is_expert_parallel(model)
    if stage is not None and not already and not tpn.moe_blocks_with_experts(model):
        return model  # a stage of dense layers only (DeepSeek's first ones)
    if already and world == 1:
        return model
    plan, error = None, None
    if preflight is not None:
        try:
            preflight()
        except Exception as exc:
            error = exc
    if not already and error is None:
        try:
            ep_mesh, rep_mesh, ep, rank, sharded, kept, listed, fused_lists = _ep_setup_plan(
                model, mesh, world
            )
            plan = _ep_block_plan(model, ep, ep_mesh, sharded, kept, listed, fused_lists)
        except Exception as exc:
            error = exc
    # One vote before any module changes, the already expert parallel ranks included: a rank whose plan raised,
    # differs, or skips the setup would strand its peers in collectives or route tokens to the wrong experts.
    if world > 1 and _ep_world_vote(already, error, plan, stage):
        return model
    if error is not None:
        raise error
    # get_peft_model's automatic bfloat16 expert LoRA tags its adapters; the split makes new ones.
    tagged = {
        n for n, p in model.named_parameters() if getattr(p, "_unsloth_auto_bf16_lora", False)
    }
    keep_state = _new_keep_state()
    for block in sharded:
        for wrapper in tpn._experts_chain(block)[
            :-1
        ]:  # the lora_B column slicing the shard is about to use
            for adapter in getattr(wrapper, "lora_A", {}):
                wrapper.lora_B[adapter].__dict__[_EP_LORA_B] = tpn._lora_b_layout(wrapper, adapter)
        shard = tpn._shard_moe_experts(block, ep_mesh, rank, ep, make_forward = _ep_experts_forward)
        shard.ep, shard.calls, shard.blocks = ep, 0, len(sharded)
        shard.keep_state = keep_state
        _localize(shard, ep)
        plain = _BLOCK_FORWARDS.get(type(block).__name__)
        if plain is not None:
            block.forward = plain(block)
        _guard_bypass(block, shard)
    for block in listed:
        _lists().shard_expert_list(block, ep_mesh, rank, ep)
    for block in fused_lists:
        shard = _lists().shard_fused_lists(block, ep_mesh, rank, ep)
        plain = _BLOCK_FORWARDS.get(type(block).__name__)
        if plain is not None:
            block.forward = plain(block)
        _guard_bypass(block, shard)
    if tagged:
        for n, p in model.named_parameters():
            if n in tagged:
                p._unsloth_auto_bf16_lora = True
    if rep_mesh is not None:
        _sync_replica_adapters(model, rep_mesh)
    share = _tp_share(model)
    if share is not None:
        for block in sharded + fused_lists:
            block.__dict__["_unsloth_tp_expert_shard"].tp_share = share
    # The tp ranks of a row share one batch; a per-expert list block still gets it from each of them.
    repeated = {id(p) for b in listed for p in b.parameters()} if share is not None else ()
    row = 1 if share is None else share[2]
    for _, p in _ep_params(model):
        if p.is_floating_point():
            scale = world if id(p) in repeated else world // row
            # / world = DDP's average. Frozen too (register_hook needs requires_grad), for a later set_adapter.
            frozen = not p.requires_grad
            if frozen:
                p.requires_grad_(True)
            p.register_hook(lambda g, scale = scale: g / scale)
            if frozen:
                p.requires_grad_(False)
    tpn._drop_remote_device_map(model, ep, rank)
    if sharded or fused_lists:  # both dispatch through _ep_experts, which reads the mask
        _install_padding_mask(model)
    from . import shard_axes
    from .adafactor_sharded import install_sharded_adafactor

    shard_axes.EXPERT_MESH = mesh

    install_sharded_adafactor()
    for level in _levels(model):
        level.__dict__[_EP] = ep_mesh
        level.__dict__[_EP_REP] = rep_mesh
        if stage is None:  # pp_env gathers a stage's saves, and refuses generate and the exports
            if callable(level.__dict__.get("generate")) or hasattr(type(level), "generate"):
                _sync_generate(level)
            _ep_save_entrypoints(level)
            _ep_refuse_exports(level)  # a custom training loop never reaches ep_trainer_setup
        names = [n for n, _ in _ep_params(level)]
        # Expert buffers are rank-local; DDP's broadcast from rank 0 would overwrite them.
        modules = {id(m): n for n, m in level.named_modules()}
        for _, _, container in _lists()._containers(level):
            prefix = modules.get(id(container))
            if prefix is not None:
                names += [f"{prefix}.{n}" if prefix else n for n, _ in container.named_buffers()]
        ignored = list(getattr(level, "_ddp_params_and_buffers_to_ignore", None) or [])
        level._ddp_params_and_buffers_to_ignore = ignored + [
            n for n in names if n not in set(ignored)
        ]
    if rank == 0:
        first = (
            sharded[0].__dict__["_unsloth_tp_expert_shard"]
            if sharded
            else (listed or fused_lists)[0].__dict__[_lists()._SHARD]
        )
        print(
            f"Unsloth: expert parallel ep={ep}"
            + (f" x {rep_mesh.size()} replicas" if rep_mesh is not None else "")
            + f": {len(sharded) + len(listed) + len(fused_lists)} mixture-of-experts blocks keep "
            f"{first.per_rank} of {first.experts} routed experts per rank"
            + (
                f" ({len(listed) + len(fused_lists)} as per-expert modules)"
                if listed or fused_lists
                else ""
            )
            + (f", {len(kept)} kept whole" if kept else "")
            + "."
        )
        hint = _list_exchange_hint(model, len(listed), ep)
        if hint is not None:
            print(hint)
        note = ep_layout_note_for_blocks(
            _ep_block_layouts(model, sharded + listed + fused_lists), ep, world
        )
        if note is not None and dist.get_rank() == 0:
            print(note)
    return model


def _ep_block_layouts(model, blocks):
    """(name, routed experts, experts per rank) of each sharded block in `blocks`, in module order."""
    wanted = {id(b) for b in blocks}
    out = []
    for name, module in model.named_modules():
        if id(module) not in wanted:
            continue
        shard = module.__dict__.get("_unsloth_tp_expert_shard") or module.__dict__.get(
            _lists()._SHARD
        )
        if shard is not None:
            out.append((name, shard.experts, shard.per_rank))
    return out


def ep_layout_note_for_blocks(
    layouts,
    ep,
    world = None,
):
    """ep_layout_note over every (name, experts, per_rank) block layout: blocks routing different counts can pad
    only some; names the padded blocks and picks the ep from every count."""
    layouts = [(n, e, p) for n, e, p in layouts if isinstance(e, int) and not isinstance(e, bool)]
    counts = sorted({e for _, e, _ in layouts})
    for _, experts, per_rank in layouts:
        note = ep_layout_note(experts, ep, world, per_rank, all_experts = counts)
        if note is None:
            continue
        names = [n for n, e, p in layouts if (e, p) == (experts, per_rank)]
        if len(counts) > 1:
            shown = ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
            note += (
                f" Blocks with {experts} experts ({len(names)} of {len(layouts)} MoE blocks: {shown}) are the padded "
                f"ones; the others route {', '.join(str(c) for c in counts if c != experts)}."
            )
        return note
    return None


def ep_size_for(experts, world):
    """The expert parallel size for `experts` routed experts on `world` ranks: the largest ep dividing the world
    and the expert count with at least 2 experts per rank (world / ep replica groups), so no rank holds a
    padding expert."""
    if isinstance(experts, (list, tuple, set, frozenset)):
        if not experts or any(not isinstance(e, int) or isinstance(e, bool) for e in experts):
            return None
        experts = sorted(set(experts))
    elif isinstance(experts, int) and not isinstance(experts, bool):
        experts = [experts]
    else:
        return None
    if not isinstance(world, int):
        return None
    sizes = [
        ep
        for ep in range(2, world + 1)
        if world % ep == 0 and all(e % ep == 0 and e // ep >= 2 for e in experts)
    ]
    return max(sizes) if sizes else None


def ep_layout_note(
    experts,
    ep,
    world = None,
    per_rank = None,
    all_experts = None,
):
    if not isinstance(experts, int) or experts < 1 or not isinstance(ep, int) or ep <= 1:
        return None
    if not isinstance(per_rank, int) or per_rank < 1:
        per_rank = max(_tpn().min_local_experts(), -(-experts // ep))
    idle = ep - -(-experts // per_rank)
    if idle <= 0:
        return None
    world = world if isinstance(world, int) and world >= ep else ep
    best = ep_size_for(all_experts if all_experts else experts, world)
    if best is None:
        count = (
            "every MoE block's expert count"
            if len(set(all_experts or ())) > 1
            else "the expert count"
        )
        better = f"No expert parallel size divides both the world size and {count}; data parallel avoids it."
    else:
        per = experts // best
        memory = (
            "the same expert bytes per rank"
            if per == per_rank
            else f"{per} instead of {per_rank} expert slots per rank"
        )
        better = (
            f'UNSLOTH_PARALLEL="ep={best}" ({world // best} replicas of {best} ranks, {per} experts each) spreads '
            f"the expert rows over every rank, with {memory}."
        )
    return (
        f"Unsloth: warning: expert parallel ep={ep} on {experts} routed experts keeps {per_rank} per rank, so "
        f"{idle} of {ep} ranks hold only zero padding experts and compute nothing in the mixture-of-experts "
        f"blocks while the others run every routed row. {better}"
    )


# The whole model's parameters within this share of one GPU: data parallel holds it per GPU with room for training.
_DDP_FIT_FRACTION = 0.6


def _device_total_bytes():
    if not torch.cuda.is_available():
        return None
    # Advisory hint only: a CPU-mesh rank whose current device cannot be read gives none.
    try:
        return torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    except Exception:
        return None


def _list_exchange_hint(model, listed, ep):
    """The rank-0 note when transformers 4.x per-expert ModuleList blocks were sharded and the whole model would fit
    one GPU: their exchange runs one small all-to-all and matmul per expert from the host (OLMoE on 2x T4: 3.4x
    slower per step than data parallel), so data parallel or transformers 5's fused experts is faster."""
    if not listed:
        return None
    device = _device_total_bytes()
    if not device:
        return None
    whole = 0
    for _, p in model.named_parameters():
        nbytes = p.numel() * p.element_size()
        whole += (
            nbytes * ep if getattr(p, _EP, None) is not None else nbytes
        )  # each rank holds 1 / ep of them
    if whole > _DDP_FIT_FRACTION * device:
        return None
    return (
        f"Unsloth: {listed} mixture-of-experts blocks are transformers 4.x per-expert modules, whose expert "
        "parallel exchange is bound by the host (one small exchange and matmul per expert). The whole model "
        f"({whole / 2**30:.1f} GiB of parameters) fits one GPU ({device / 2**30:.0f} GiB): data parallel (unset "
        "UNSLOTH_EP_SIZE) is usually faster, as is transformers 5, whose fused experts shard without it."
    )


def _lists():
    from . import ep_expert_lists
    return ep_expert_lists


def _mesh(model):
    return next((m.__dict__[_EP] for m in _levels(model) if m.__dict__.get(_EP) is not None), None)


def _replicas(model):
    return next(
        (m.__dict__[_EP_REP] for m in _levels(model) if m.__dict__.get(_EP_REP) is not None), None
    )


def _gpt_oss_block_forward(block):
    """GptOssMLP under expert parallel: always router -> experts call. unsloth_zoo's GptOssMLP takes
    moe_forward_inference for a 1-token decode in eval, which reads the stacks directly (all E experts, so this
    rank's E / ep would be wrong); transformers' own forward is the same as this."""

    def forward(hidden_states):
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        flat = hidden_states.reshape(-1, hidden_dim)
        router_out = block.router(flat)
        if isinstance(router_out, tuple) and len(router_out) == 3:
            _, router_scores, router_indices = router_out
        else:
            router_scores, router_indices = router_out
        out = block.experts(flat, router_indices = router_indices, routing_weights = router_scores)
        return out.reshape(batch_size, sequence_length, hidden_dim), router_scores

    return forward


# Blocks whose own forward has a path around the experts call: replaced by the plain router -> experts forward.
_BLOCK_FORWARDS = {"GptOssMLP": _gpt_oss_block_forward}


def _bypass_message(block, shard):
    return (
        f"Unsloth: {type(block).__name__}.forward computed its experts without calling "
        f"{type(shard.leaf).__name__} (a fused or decode-only path), which under expert parallel holds only "
        f"{shard.per_rank} of {shard.experts} experts. Disable that path (for example generate in "
        "training mode or the zoo inference MoE path) or train without expert parallel."
    )


def _guard_bypass(block, shard):
    """A block forward that never reached its experts call (a fused / decode path computing all E experts from
    this rank's E / ep) would silently be wrong under expert parallel: refuse it. Such a path reading the local
    stacks with a global expert id >= E / ep raises IndexError before the post hook can run: that is refused the
    same way (the IndexError chained), so the outcome does not depend on which experts the router picked."""

    def pre(module, args):
        module.__dict__["_unsloth_ep_calls"] = shard.calls

    def post(module, args, output):
        if shard.calls == module.__dict__.get("_unsloth_ep_calls"):
            raise RuntimeError(_bypass_message(module, shard))

    inner = block.forward

    @functools.wraps(inner)
    def forward(*args, **kwargs):
        before = shard.calls
        try:
            return inner(*args, **kwargs)
        except IndexError as exc:
            if shard.calls == before:
                raise RuntimeError(_bypass_message(block, shard)) from exc
            raise

    block.forward = forward
    block.register_forward_pre_hook(pre)
    block.register_forward_hook(post)


def _sync_generate(level):
    """generate under expert parallel: every experts call is collective, so a rank that finishes first keeps
    running forwards until every rank is done (transformers' synced_gpus)."""
    prior = level.generate

    @functools.wraps(prior)
    def generate(*args, **kwargs):
        kwargs.setdefault("synced_gpus", True)
        return prior(*args, **kwargs)

    generate._unsloth_ep_generate = True
    level.generate = generate


_SAVING = []  # inside an expert parallel save_pretrained: inner saves write what they are given


def _ep_save_entrypoints(level):
    """save_pretrained / push_to_hub under expert parallel: each rank holds only its experts' tensors. Every
    rank calls save_pretrained: the expert tensors are gathered (collective) and global rank 0 writes the 1-GPU
    files. push_to_hub is refused on every rank (save, then upload that directory from one process)."""
    import torch.distributed as dist

    prior_save = level.__dict__.get("save_pretrained") or getattr(level, "save_pretrained", None)
    if callable(prior_save) and not getattr(prior_save, "_unsloth_ep_save", False):

        @functools.wraps(prior_save)
        def save_pretrained(*args, **kwargs):
            if _SAVING or kwargs.get("state_dict") is not None:
                if not _SAVING:
                    _refuse_rank_local_state_dict(level, kwargs["state_dict"])
                # a gathered state dict keeps every expert
                with _lists().remote_experts_for_save(level), _whole_expert_counts(level):
                    return prior_save(*args, **kwargs)
            if kwargs.get("push_to_hub"):
                raise NotImplementedError(_EP_PUSH_REFUSAL)
            _refuse_whole_model_quantized_save(level)
            # Only global rank 0 receives the tensors, so no rank holds the whole expert set.
            state = ep_full_adapter_state_dict(level, dst = 0)

            def write():
                if dist.get_rank() != 0:
                    return None
                _SAVING.append(True)
                try:
                    with _lists().remote_experts_for_save(level), _whole_expert_counts(level):
                        return prior_save(*args, state_dict = state, **kwargs)
                finally:
                    _SAVING.pop()

            return _tpn()._agree_write(write)

        save_pretrained._unsloth_ep_save = True
        level.save_pretrained = save_pretrained
    if callable(getattr(level, "push_to_hub", None)):

        def push_to_hub(*args, **kwargs):
            raise NotImplementedError(_EP_PUSH_REFUSAL)

        level.push_to_hub = push_to_hub


def _rank_local_state_keys(model, state_dict):
    if not isinstance(state_dict, dict) or _mesh(model).size() < 2:
        return []
    adapters = list(getattr(model, "peft_config", None) or {})
    adapter = _is_peft(model)
    found = []
    for name, p in _ep_params(model):
        layout = getattr(p, _EP)
        if layout[0] == _lists().LIST:
            continue
        if adapter and not (p.requires_grad or "lora_" in name):
            continue  # frozen base stack: not in the adapter PEFT writes
        if len(layout) == 6 and layout[4] // layout[5] == layout[3]:
            continue  # padded rank-local shape == gathered shape: undecidable by shape
        for key in dict.fromkeys([name] + [name.replace(f".{a}.", ".") for a in adapters]):
            value = state_dict.get(key)
            if isinstance(value, torch.Tensor) and tuple(value.shape) == tuple(p.shape):
                found.append(key)
                break
    names = {id(m): n for n, m in model.named_modules()}
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    for _, shard, lst in _lists()._containers(model):
        prefix = names.get(id(lst))
        if prefix is None:
            continue
        held = {
            k[len(prefix) + 1 :].split(".", 1)[0]
            for k in state_dict
            if k.startswith(prefix + ".")
            # gather_list_state(adapter = True) leaves the frozen base experts rank-local
            and (not adapter or "lora_" in k or k in trainable)
        }
        if held and not held - {str(e) for e in range(shard.lo, shard.hi)}:
            found.append(f"{prefix}.{shard.lo}")
    return found


def _refuse_rank_local_state_dict(model, state_dict):
    """Refuses on each rank independently: no collective, so a rank-0-only call cannot hang."""
    keys = _rank_local_state_keys(model, state_dict)
    if keys:
        raise NotImplementedError(
            "Unsloth: save_pretrained(state_dict = ...) under expert parallel got this rank's experts only "
            f"({', '.join(keys[:3])}{', ...' if len(keys) > 3 else ''}), so the saved file would miss the other "
            "ranks' experts. Call save_pretrained(directory) without state_dict on every rank (it gathers the "
            "experts and writes the 1-GPU files), or pass the gathered ep_full_adapter_state_dict(model)."
        )


def _refuse_whole_model_quantized_save(model):
    """The whole (non-PEFT) model's state gathers no 4-bit / packed expert stack (each rank keeps its own): a save
    would write only this rank's experts. Every rank refuses alike (the layout is the same on every rank)."""
    if not _is_peft(model) and any(getattr(p, _EP)[0] == "4bit" for _, p in _ep_params(model)):
        raise NotImplementedError(
            "Unsloth: save_pretrained of the whole model under expert parallel would write only this "
            "rank's quantized (4-bit or packed) expert stacks. Save the adapter (the PEFT model's save_pretrained or "
            "trainer.save_model), or save from one process."
        )


@contextlib.contextmanager
def _whole_expert_counts(model):
    """While the writing rank saves the gathered state dict: the experts modules and their PEFT wrappers report
    the whole expert count (num_experts, LoRA factor sizes) again. unsloth_zoo's save rewrite of swapped expert
    LoRA factors (Llama 4, Qwen3-VL-MoE) and of the legacy grouped lora_B packing reshapes by num_experts, which
    the shard set to this rank's count."""
    restore = []
    try:
        for block in _tpn().moe_blocks_with_experts(model):
            shard = block.__dict__.get("_unsloth_tp_expert_shard")
            for module, key, value in getattr(shard, "full_attrs", None) or ():
                if key in module.__dict__:
                    restore.append((module, key, module.__dict__[key]))
                    module.__dict__[key] = value
        yield
    finally:
        for module, key, value in reversed(restore):
            module.__dict__[key] = value


_EP_PUSH_REFUSAL = (
    "Unsloth: push_to_hub is not supported under expert parallel (each rank holds only its experts). Call "
    "model.save_pretrained(directory) or trainer.save_model(directory) on every rank, which writes the 1-GPU "
    "adapter, then upload that directory from one process (huggingface_hub upload_folder)."
)


def ep_refuse_prebuilt_optimizer(
    model,
    optimizer,
    kwargs_params = False,
):
    """Trainer.__init__ before UNSLOTH_EP_SIZE shards a model handed in unsharded: sharding replaces the expert
    parameters, so an optimizer built before it would step the old ones (the experts never train)."""
    if ep_env_size() <= 1 or not isinstance(model, nn.Module) or is_expert_parallel(model):
        return
    tpn = _tpn()
    replaced = {
        id(p)
        for block in tpn.moe_blocks_with_experts(model)
        for chain in (tpn._experts_chain(block),)
        if chain
        for p in chain[0].parameters()
    }
    held = set()
    for group in getattr(optimizer, "param_groups", None) or []:
        held.update(id(p) for p in group.get("params", []))
    if kwargs_params or held & replaced:
        raise NotImplementedError(
            f"Unsloth: {_EP_ENV} shards this model's experts in Trainer.__init__, which replaces the expert "
            "parameters, but Trainer(optimizers = (optimizer, ...)) or optimizer_cls_and_kwargs = (cls, "
            "{'params': ...}) already holds them, so the experts would never update. Let the Trainer build the "
            "optimizer (TrainingArguments optim / learning_rate), override create_optimizer, or build the "
            "optimizer after get_peft_model (which shards first)."
        )


def ep_sync_expert_grads(model):
    """ep < world: sum the expert gradients over the replica groups (each holds the same experts). A no-op for
    ep = world. Call once per optimizer step, after the last backward (ep_trainer_setup does)."""
    import torch.distributed as dist
    from torch._utils import _flatten_dense_tensors

    rep = _replicas(model)
    if rep is None:
        return
    params = [p for _, p in _ep_params(model) if p.requires_grad]
    group = rep.get_group()
    # Experts no replica routed stay None (AdamW skips them, as in one process). Partly routed ones are zero-filled
    # on the others so every replica reduces the same buckets; this needs the same expert params on each replica.
    if not params:
        return
    used = torch.tensor(
        [p.grad is not None for p in params], dtype = torch.int32, device = params[0].device
    )
    dist.all_reduce(used, op = dist.ReduceOp.MAX, group = group)
    grads = []
    for p, u in zip(params, used.tolist()):
        if not u:
            continue
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        grads.append(p.grad)
    with torch.no_grad():
        for tensors in _replica_buckets(grads, _REPLICA_BUCKET_BYTES):
            if len(tensors) == 1 and tensors[0].is_contiguous():
                dist.all_reduce(tensors[0], group = group)
                continue
            flat = _flatten_dense_tensors(tensors)
            dist.all_reduce(flat, group = group)
            _copy_reduced_bucket(tensors, flat)
            del flat


def _copy_reduced_bucket(tensors, flat):
    """In place: the optimizer holds these grad objects, so never rebind p.grad here."""
    from torch._utils import _unflatten_dense_tensors

    views = _unflatten_dense_tensors(flat, tensors)
    copy_many = getattr(torch, "_foreach_copy_", None)
    if (
        copy_many is not None
        and len(tensors) > 1
        and not torch.compiler.is_compiling()
        and all(type(t) is torch.Tensor and t.dtype == flat.dtype for t in tensors)
    ):
        try:
            copy_many(tensors, views)
            return
        except (RuntimeError, NotImplementedError, TypeError):
            pass  # copying again from the unchanged flat buffer below is safe
    for t, v in zip(tensors, views):
        t.copy_(v)


# One flat copy of every expert gradient would double their memory.
_REPLICA_BUCKET_BYTES = 256 << 20


def _replica_buckets(grads, cap):
    """Shape-only split, so every replica reduces the same buckets."""
    open_buckets = {}
    for g in grads:
        nbytes = g.numel() * g.element_size()
        if nbytes >= cap:
            yield [g]
            continue
        key = (g.device, g.dtype)
        bucket = open_buckets.setdefault(key, [[], 0])
        if bucket[1] + nbytes > cap:
            yield bucket[0]
            bucket[0], bucket[1] = [], 0
        bucket[0].append(g)
        bucket[1] += nbytes
    for tensors, _ in open_buckets.values():
        if tensors:
            yield tensors


def _gather_expert(
    p,
    group,
    value = None,
    dst = None,
):
    """The 1-GPU tensor of expert parameter `p` (or of `value`, its gradient) gathered over the ep ranks. `dst` (a
    global rank): only that rank receives the parts (the others send theirs and get None)."""
    import torch.distributed as dist

    dim, groups, per, E, E_pad, ep = getattr(p, _EP)
    local = (p if value is None else value).detach().contiguous()
    byte_dtype = local.dtype if local.dtype in _BYTE_GATHER_DTYPES else None
    if byte_dtype is not None:
        local = local.view(torch.uint8)
    if dim == 0 and groups == 1:
        # Rank order is already the 1-GPU expert order: gather straight into the result.
        receives = dst is None or dist.get_rank() == dst
        full = local.new_empty((ep * local.shape[0], *local.shape[1:])) if receives else None
        if dst is None:
            # all_gather_into_tensor warns FutureWarning on torch >= 2.14 (renamed all_gather_single).
            gather_into = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor
            gather_into(full, local, group = group)
        else:
            parts = list(full.chunk(ep)) if receives else None
            dist.gather(local, parts, dst = dst, group = group)
            if not receives:
                return None
        if byte_dtype is not None:
            full = full.view(byte_dtype)
        return _tpn()._trim_expert_pad(full, dim, groups, E, E_pad, per)
    if dst is None:
        parts = [torch.empty_like(local) for _ in range(ep)]
        dist.all_gather(parts, local, group = group)
    else:
        parts = [torch.empty_like(local) for _ in range(ep)] if dist.get_rank() == dst else None
        dist.gather(local, parts, dst = dst, group = group)
        if parts is None:
            return None
    if byte_dtype is not None:
        parts = [t.view(byte_dtype) for t in parts]
    per_rank = E_pad // ep
    pieces = [t.unflatten(dim, (groups, per_rank, per)) for t in parts]
    full = torch.cat(pieces, dim = dim + 1).flatten(dim, dim + 2)
    return _tpn()._trim_expert_pad(full, dim, groups, E, E_pad, per)


def _is_peft(model):
    try:
        from peft import PeftModel
    except ImportError:
        return False
    return isinstance(model, PeftModel)


def ep_full_adapter_state_dict(
    model,
    adapter = None,
    dst = None,
):
    """Collective over ep ranks returning the state dict, experts gathered to the 1-GPU shape; with
    an adapter only expert tensors are gathered (frozen base stays local, else every rank holds
    all experts); dst alone gets them on CPU, others None; other replica groups skip it."""
    import torch.distributed as dist

    if adapter is None:
        adapter = _is_peft(model)
    tpn = _tpn()
    group = _mesh(model).get_group()
    receives = dst is None or dist.get_rank() == dst
    if not receives and dst not in dist.get_process_group_ranks(group):
        _fsdp2_full_values(
            model, adapter, dst
        )  # another replica group: only FSDP2's gathers span it
        _tp_full_values(model, adapter, dst)
        return None
    state = dict(model.state_dict()) if receives else None
    shared = _fsdp2_full_values(model, adapter, dst)
    shared.update(_tp_full_values(model, adapter, dst))
    if receives:
        state.update(shared)
        if adapter and tpn.is_tensor_parallel(model):
            # The frozen base's shards: not in an adapter, and PEFT may gather a DTensor on this rank alone.
            state = {k: v for k, v in state.items() if not tpn._is_dtensor(v)}
    lists = bool(_lists().list_blocks(model))  # every rank, also one holding none of the experts
    for n, p in model.named_parameters():
        layout = getattr(p, _EP, None)
        if layout is not None and layout[0] == _lists().LIST:
            continue  # whole per-expert modules: gathered by name below
        if layout is None or layout[0] == "4bit":  # the frozen 4-bit stacks are not in an adapter
            continue
        if adapter and not (p.requires_grad or "lora_" in n):
            continue  # a frozen base stack: not in the adapter
        full = _gather_expert(p, group, dst = dst)
        if receives:
            state[n] = full if dst is None else full.cpu()
    if lists:
        gathered = _lists().gather_list_state(model, group, dst = dst, adapter = adapter)
        if receives:
            if dst is None:  # every rank keeps it: back on the device the parameters live on
                device = next(p.device for p in model.parameters())
                gathered = {k: v.to(device) for k, v in gathered.items()}
            state.update(gathered)
    return state


def _is_fsdp2(model):
    from .fsdp2_native import is_native_fsdp2
    return is_native_fsdp2(model)


def _reshard_fsdp2(model):
    """Every FSDP2 unit back to its shards (an eval forward may leave a unit gathered)."""
    if _is_fsdp2(model):
        from .fsdp2_save import _reshard_units, fsdp2_units
        _reshard_units(fsdp2_units(model))


def _fsdp2_full_values(
    model,
    adapter,
    dst = None,
):
    import torch.distributed as dist

    if not _is_fsdp2(model):
        return {}
    _reshard_fsdp2(model)
    include = None
    if adapter:
        from ..save import _fsdp2_peft_saved_frozen
        include = _fsdp2_peft_saved_frozen(model, {})
    out, gathered = {}, {}
    # Tied weights: one gather, under every name the state dict holds.
    for name, p in model.named_parameters(remove_duplicate = False):
        if not _tpn()._is_dtensor(p):
            continue
        if include is not None and not (p.requires_grad or include(name, p)):
            continue
        if id(p) not in gathered:
            full = p.detach().full_tensor()
            if dst is not None:
                full = full.cpu() if dist.get_rank() == dst else None
            gathered[id(p)] = full
        if gathered[id(p)] is not None:
            out[name] = gathered[id(p)]
    return out


def _tp_full_values(
    model,
    adapter,
    dst = None,
):
    """Collective over each tp group: {name: whole tensor} of the tp-sharded params this save writes, on dst's CPU
    (every rank if dst is None)."""
    import torch.distributed as dist

    tpn = _tpn()
    if not tpn.is_tensor_parallel(model):
        return {}
    include = lambda name, p: True
    if adapter:
        from ..save import _fsdp2_peft_saved_frozen
        include = _fsdp2_peft_saved_frozen(model, {})
    wanted = [
        (name, p)
        for name, p in model.named_parameters()
        if tpn._is_dtensor(p) and (p.requires_grad or include(name, p))
    ]
    layouts = tpn._param_layouts(model)
    with torch.no_grad():
        fulls = tpn._full_many((p, p, layouts.get(id(p))) for _, p in wanted)
        if dst is not None and dist.get_rank() != dst:
            return {}
        return {
            name: full.detach() if dst is None else full.detach().cpu()
            for (name, _), full in zip(wanted, fulls)
        }


def _held(p):
    return p._local_tensor if _tpn()._is_dtensor(p) else p


def ep_clip_grad_norm_(
    parameters,
    max_norm,
    norm_type = 2.0,
    group = None,
):
    """clip_grad_norm_ over the whole model: the replicated gradients counted once, the expert shards summed
    over the expert parallel ranks. Returns the same total norm on every rank."""
    import torch.distributed as dist

    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = list(parameters)
    params = [p for p in parameters if p.grad is not None]
    norm_type = float(norm_type)
    # A rank without gradients still enters the all_reduce its peers enter, with the identity.
    if params:
        device = params[0].grad.device
    else:
        device = parameters[0].device if parameters else _group_device(group)
    local = [p.grad for p in params if getattr(p, _EP, None) is not None]
    shared, shards = [], {}
    for p in params:
        if getattr(p, _EP, None) is not None:
            continue
        if _tpn()._is_dtensor(p.grad):
            dims = tuple(i for i, pl in enumerate(p.grad.placements) if not pl.is_replicate())
            shards.setdefault((p.grad.device_mesh, dims), []).append(p.grad._local_tensor)
        else:
            shared.append(p.grad)

    def one(g):
        if not g.numel():  # an empty shard (fewer rows than ranks)
            return torch.zeros((), device = device, dtype = torch.float32)
        # 2-norm via _square_sum: g.float() would copy each whole grad to fp32.
        if norm_type == 2.0:
            return _tpn()._square_sum(g).sqrt()
        # Never narrow: vector_norm raises if fp64 grads are cast to fp32.
        dtype = torch.promote_types(g.dtype, torch.float32)
        return torch.linalg.vector_norm(g.detach(), norm_type, dtype = dtype).float()

    def norm(gs):
        if not gs:
            return torch.zeros((), device = device, dtype = torch.float32)
        return torch.linalg.vector_norm(
            torch.stack([one(g).to(device) for g in gs]),
            norm_type,
        )

    parts = [(norm(local), [group])]
    for (mesh, dims), grads in shards.items():
        parts.append((norm(grads), [mesh.get_group(d) for d in dims]))
    a = norm(shared)
    if norm_type == float("inf"):
        total = a
        for b, groups in parts:
            for g in groups:
                dist.all_reduce(b, op = dist.ReduceOp.MAX, group = g)
            total = torch.maximum(total, b)
    else:
        total = a**norm_type
        for b, groups in parts:
            b = b**norm_type
            for g in groups:
                dist.all_reduce(b, group = g)
            total = total + b
        total = total ** (1.0 / norm_type)
    _tpn()._scale_grads_(params, total, max_norm, 1e-6)
    return total


def _group_device(group):
    import torch.distributed as dist
    if dist.get_backend(group) == "nccl" and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


_PLACEHOLDER_GRADS = []
_PLACEHOLDER_HOOK = []


def _drop_placeholder_grads(
    optimizer = None,
    args = None,
    kwargs = None,
):
    """Pre-step hook: drop placeholders the scaler has read; zero grads would still move params (Adam, weight decay)."""
    for p, grad in _PLACEHOLDER_GRADS:
        if p.grad is grad:
            p.grad = None
    _forget_placeholder_grads()


def _forget_placeholder_grads():
    _PLACEHOLDER_GRADS.clear()
    while _PLACEHOLDER_HOOK:
        _PLACEHOLDER_HOOK.pop().remove()


def _sync_nonfinite(model, group):
    """One rank's non-finite expert gradient poisons every rank's (GradScaler then skips the step everywhere)."""
    import torch.distributed as dist

    # Forget, don't drop: with set_to_none = False the placeholder tensor is reused, so a real grad may be in it.
    _forget_placeholder_grads()
    params = [p for _, p in _ep_params(model)]
    grads = [p.grad for p in params if p.grad is not None]
    if grads:
        device = grads[0].device
    else:
        device = params[0].device if params else _group_device(group)
    bad = torch.zeros(1, dtype = torch.int32, device = device)
    if grads:
        bad = (
            torch.stack([~torch.isfinite(g).all() for g in grads]).any().to(torch.int32).reshape(1)
        )
    dist.all_reduce(bad, op = dist.ReduceOp.MAX, group = group)
    # A rank with no expert gradients (none of its experts was routed to) poisons another trainable gradient:
    # the scaler reads every gradient it unscales, so this rank skips the step with its peers.
    target = grads[0] if grads else None
    if target is None:
        target = next(
            (
                p.grad
                for p in model.parameters()
                if p.grad is not None and p.grad.is_floating_point() and p.grad.numel()
            ),
            None,
        )
    if target is None:
        # No gradient at all here: GradScaler.step asserts without an inf check, so one parameter gets a zero
        # gradient (as stacked experts keep for unrouted experts).
        p = next(
            (
                p
                for p in itertools.chain(params, model.parameters())
                if p.requires_grad and p.is_floating_point() and p.numel()
            ),
            None,
        )
        if p is not None:
            p.grad = torch.zeros_like(p)
            target = p.grad
            from torch.optim.optimizer import register_optimizer_step_pre_hook

            _PLACEHOLDER_GRADS.append((p, target))
            _PLACEHOLDER_HOOK.append(register_optimizer_step_pre_hook(_drop_placeholder_grads))
    if target is not None:
        held = _held(target)
        if held.numel():
            held.view(-1)[:1].masked_fill_(bad.to(held.device).bool(), float("inf"))


_CKPT_DIR = "unsloth_ep"


def _fsdp2_layout(model):
    return {
        n: next((pl.dim for pl in p.placements if hasattr(pl, "dim")), None)
        for n, p in model.named_parameters()
        if p.requires_grad and _tpn()._is_dtensor(p)
    }


def _layout(model):
    import torch.distributed as dist

    rep = _replicas(model)
    group = _mesh(model).get_group()
    return {
        "world": dist.get_world_size(),
        "ep": _mesh(model).size(),
        "ep_rank": dist.get_rank(group),
        "ep_members": list(dist.get_process_group_ranks(group)),
        "replicas": rep.size() if rep is not None else 1,
        # Only with native FSDP2, so older checkpoints keep their layout: every shared tensor is a shard then.
        **({"fsdp2": _fsdp2_layout(model)} if _is_fsdp2(model) else {}),
        # rank_major and grouped_by_expert cut lora_B into same-shaped but different column sets per rank.
        "lora_b": {
            n: m.__dict__[_EP_LORA_B] for n, m in model.named_modules() if _EP_LORA_B in m.__dict__
        },
    }


def _rank_path(directory):
    import torch.distributed as dist
    return os.path.join(directory, _CKPT_DIR, f"rank{dist.get_rank():05d}.pt")


def _save_rank_state(
    model,
    optimizer,
    directory,
    scheduler = None,
):
    """Every rank: its trainable tensors as held (expert LoRA shards local) and its optimizer state. `scheduler`
    (the writer rank's, or None): its state is saved beside, in the same agreed write."""
    path = _rank_path(directory)
    _reshard_fsdp2(model)
    weights = {n: _held(p).detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    optim = optimizer.state_dict() if optimizer is not None else None
    if optim is not None and _is_fsdp2(model):
        optim = _tpn()._optimizer_local_state(optimizer, optim)
    payload = {"layout": _layout(model), "weights": weights, "optimizer": optim}
    tpn = _tpn()

    def write():
        os.makedirs(os.path.dirname(path), exist_ok = True)
        tpn._atomic_torch_save(payload, path)
        if scheduler is not None:
            from transformers.trainer import SCHEDULER_NAME
            tpn._atomic_torch_save(scheduler.state_dict(), os.path.join(directory, SCHEDULER_NAME))
        tpn._write_rank_inventory(directory, _CKPT_DIR)

    tpn._agree_write(write)


class EPLayoutChanged(ValueError):
    """The checkpoint's rank state was written on another expert parallel layout (or this rank has none)."""


class _EPMissingRankState(FileNotFoundError, EPLayoutChanged):
    pass


def _read_rank_state(model, directory):
    path = _rank_path(directory)
    if not os.path.exists(path):
        raise _EPMissingRankState(
            f"Unsloth: {directory} has no expert parallel rank state ({path}); it was not written under expert "
            "parallel, so its expert optimizer state cannot be restored."
        )
    # Tensors, ints, strings and an optimizer state dict: weights_only reads it, as tp_native's resume does.
    payload = _tpn()._resume_torch_load(path, map_location = "cpu")
    saved, want = dict(payload["layout"]), _layout(model)
    saved_b, want_b = saved.pop("lora_b", None), want.pop("lora_b")
    # Older checkpoints lack these keys and still load.
    member = {k: want.pop(k) for k in ("ep_rank", "ep_members")}
    saved_member = {k: saved.pop(k) for k in ("ep_rank", "ep_members") if k in saved}
    if saved != want:
        raise EPLayoutChanged(
            f"Unsloth: the checkpoint {directory} was written with expert parallel layout {saved}, "
            f"not this run's {want}; resume with the same world size and ep."
        )
    if saved_member and saved_member != member:
        raise EPLayoutChanged(
            f"Unsloth: {path} was written by expert parallel rank {saved_member.get('ep_rank')} of the group "
            f"{saved_member.get('ep_members')}, but this rank is {member['ep_rank']} of {member['ep_members']}: "
            "the expert shards and their optimizer state belong to other experts. Resume on the same rank "
            "layout (the same ep mesh over the same global ranks)."
        )
    if (
        saved_b is None
    ):  # written before the layout was recorded: only the default rank_major existed then
        saved_b = {n: "rank_major" for n in want_b}
    if saved_b != want_b:
        diff = sorted(
            (n, saved_b.get(n), want_b.get(n))
            for n in set(saved_b) | set(want_b)
            if saved_b.get(n) != want_b.get(n)
        )
        was = sorted({b for _, b, _ in diff if b})
        raise ValueError(
            f"Unsloth: the checkpoint {directory} holds MoE expert lora_B shards cut with "
            f"UNSLOTH_MOE_LORA_B_LAYOUT={'/'.join(was) or 'none'}, but this run cuts them as "
            f"{'/'.join(sorted({w for _, _, w in diff if w})) or 'none'} (e.g. {diff[0][0]}). Both have the "
            "same shape, so loading would pair columns with the wrong experts; resume with the "
            "UNSLOTH_MOE_LORA_B_LAYOUT the checkpoint was trained with."
        )
    return payload


def _check_rank_weights(model, directory, payload):
    """Runs before any copy: a refusal must not leave the model half overwritten, and a missing trainable
    tensor would silently keep this run's fresh init."""
    _reshard_fsdp2(model)
    params = {n: _held(p) for n, p in model.named_parameters()}
    saved = payload["weights"]
    unknown = sorted(
        n for n, v in saved.items() if n not in params or tuple(params[n].shape) != tuple(v.shape)
    )
    missing = sorted(n for n, p in model.named_parameters() if p.requires_grad and n not in saved)
    if unknown or missing:
        raise ValueError(
            f"Unsloth: the expert parallel checkpoint {directory} does not match this model: "
            + "; ".join(
                f"{what} ({len(names)}, e.g. {names[0]})"
                for what, names in (
                    ("tensors this model does not hold with that shape", unknown),
                    ("trainable tensors missing from the checkpoint", missing),
                )
                if names
            )
            + ". Resume with the same model, adapter targets and trainable modules the checkpoint was written with."
        )


def _load_rank_weights(
    model,
    directory,
    payload = None,
):
    """`payload`: rank state already checked on every rank; None reads and checks it for this rank only."""
    collective = payload is not None
    if payload is None:
        payload = _read_rank_state(model, directory)
        _check_rank_weights(model, directory, payload)
    _float32_lora_for(model, payload["weights"], collective = collective)
    params = {n: _held(p) for n, p in model.named_parameters()}
    with torch.no_grad():
        for name, value in payload["weights"].items():
            params[name].copy_(value.to(params[name].device))


def _float32_lora_for(
    model,
    weights,
    collective = True,
):
    """CPU lora_dtype = bfloat16 runs train (and save) float32 adapters when the optimizer cannot round to bf16;
    loading those into the freshly built bf16 adapters would round the updates away. As the CPU Trainer resume
    does for a 1-GPU checkpoint (_cpu_init), upcast the adapters first (in place, same Parameter objects).
    `weights`: the saved tensors by parameter name (this rank's state, or the resharded 1-GPU adapter);
    `collective`: every rank calls this together (votes on the upcast)."""
    if any(p.device.type != "cpu" for p in model.parameters()):
        return  # the marker is only set by the CPU backend (and the vote below runs on CPU tensors)
    marked = any(
        vars(c).get("_unsloth_cpu_lora_dtype", None) is torch.bfloat16
        for c in (model, getattr(model, "base_model", None))
        if c is not None and hasattr(c, "__dict__")
    )
    # Only tensors loaded into trainable adapters decide: the cast leaves frozen (inactive) adapters as they are.
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    upcast = marked and any(
        ".lora_" in name
        and name in trainable
        and torch.is_tensor(value)
        and value.dtype == torch.float32
        for name, value in weights.items()
    )
    import torch.distributed as dist

    # Collective on every rank whatever its marker (the CPU trainer clears it on a rank with no bf16 adapter, such
    # as one holding no experts of an expert-only LoRA): a rank loading no float32 tensor still upcasts its
    # replicated adapters with the others, or data parallel sees mismatched dtypes.
    if collective and dist.is_available() and dist.is_initialized():
        flag = torch.tensor([int(upcast)])
        dist.all_reduce(flag, op = dist.ReduceOp.MAX)
        upcast = bool(flag.item())
    if not upcast:
        return
    from unsloth_zoo.cpu.loader import _cast_lora_adapters

    _cast_lora_adapters(model, torch.float32)


def _load_rank_optimizer(
    model,
    optimizer,
    directory,
    payload = None,
    trainer = None,
):
    if payload is None:
        payload = _read_rank_state(model, directory)
    if payload["optimizer"] is not None and optimizer is not None:
        saved = payload["optimizer"]
        if "dtensor" in saved:
            if trainer is None:
                return _tpn()._load_optimizer_local_state(optimizer, saved)
            return _tpn()._load_regrouped_optimizer_state(trainer, optimizer, saved)
        inner = optimizer
        while isinstance(getattr(inner, "optimizer", None), torch.optim.Optimizer):
            inner = inner.optimizer
        if trainer is not None and getattr(inner, "_embedding_numels", ()):
            from ..optimizers.adamw_4bit import AdamW4bitFromTrainer
            from .portable_resume import _remap_embedding_bits
            if isinstance(inner, AdamW4bitFromTrainer):
                saved = _remap_embedding_bits(trainer, inner, saved)
        # The CPU optimizer step's own loader keeps its host slots' codes compact: leave the state to it.
        cpu_step = getattr(inner.__dict__.get("_unsloth_cpu_optimizer_step"), "engine", None)
        if cpu_step is None:
            from .portable_resume import _adam_backend_switch, _prepare_packed_adam
            saved = _prepare_packed_adam(trainer, inner, saved)
            # This rank's params are plain tensors: the TP rank loader converts the moments.
            if _adam_backend_switch(inner, saved):
                return _tpn()._load_optimizer_local_state(optimizer, dict(saved, dtensor = []))
        # Detected inline: importing unsloth.optimizers probes the device, which a plain torch resume never needed.
        if (
            cpu_step is None
            and isinstance(inner, (torch.optim.Adam, torch.optim.AdamW))
            and any(
                isinstance(entry, dict)
                and (
                    torch.is_tensor(entry.get("m_codes"))
                    or (
                        torch.is_tensor(entry.get("state1"))
                        and entry["state1"].dtype == torch.uint8
                    )
                )
                for entry in (saved.get("state") or {}).values()
            )
        ):
            # Torch Adam/AdamW would fail at step 1 (no exp_avg): decode codes to float32 moments with the saved eps.
            from ..optimizers.cpu_offload_step import float_moments_of
            from .fsdp2_bnb_optim import _align_param_group_keys

            saved = dict(
                saved,
                state = float_moments_of(inner, saved, dense_8bit = True),
                param_groups = [dict(g) for g in saved["param_groups"]],
            )
            _align_param_group_keys(inner, saved)
        from .portable_resume import _adapt_torchao_adam

        optimizer.load_state_dict(_adapt_torchao_adam(inner, saved))


def _refuse(what):
    def refused(*args, **kwargs):
        raise NotImplementedError(f"Unsloth: {what} is not supported under expert parallel.")

    return refused


_EP_EXPORTS = (
    "save_pretrained_merged",
    "save_pretrained_gguf",
    "push_to_hub_merged",
    "push_to_hub_gguf",
    "save_pretrained_torchao",
)


def _ep_refuse_exports(level):
    """Merged, GGUF and torchao exports read all weights, which no EP rank holds; refused."""
    for attr in _EP_EXPORTS:
        prior = getattr(level, attr, None)
        if callable(prior) and not getattr(prior, "_unsloth_ep_refused", False):
            refused = _refuse(attr)
            refused._unsloth_ep_refused = True
            setattr(level, attr, refused)


_MODEL_INIT_REFUSAL = (
    "Unsloth: Trainer(model_init = ...) is not supported under expert parallel: train() rebuilds the model "
    "from model_init, while the expert parallel saves, gradient sync and checkpoint restore stay bound to the "
    "first one. Build the model first and pass Trainer(model = model)."
)


def _ddp_reduces_any(model):
    """A trainable parameter DDP would reduce (not in `_ddp_params_and_buffers_to_ignore`)."""
    ignored = set(getattr(model, "_ddp_params_and_buffers_to_ignore", None) or ())
    return any(p.requires_grad and n not in ignored for n, p in model.named_parameters())


def _undo_reentrant_pin(trainer, model):
    """CPU loads keep torch's checkpoint, which Unsloth's TRL configs pin reentrant: DDP's unused-parameter search then
    marks a parameter ready twice. GPU loads install a non-reentrant one. A user's own use_reentrant = True stays."""
    import torch.utils.checkpoint as torch_checkpoint

    args = getattr(trainer, "args", None)
    if (
        not getattr(args, "_unsloth_pinned_reentrant", False)
        or getattr(torch_checkpoint.checkpoint, "_unsloth_original", None) is not None
        or any(p.device.type != "cpu" for p in model.parameters())
    ):
        return
    for name in ("gradient_checkpointing_kwargs", "activation_checkpointing_kwargs"):
        kwargs = getattr(args, name, None)
        if isinstance(kwargs, dict) and kwargs.get("use_reentrant") is True:
            setattr(args, name, {**kwargs, "use_reentrant": False})


# The rounding is installed by Trainer.create_scheduler, on the optimizer the others build.
_OPTIMIZER_FACTORIES = (
    "create_optimizer",
    "get_optimizer_cls_and_kwargs",
    "create_scheduler",
    "create_optimizer_and_scheduler",
)


def _callers_method(trainer, name):
    """True when the caller overrides trainer.<name>: whether its optimizer rounds is unknown before DDP wraps."""
    method = getattr(trainer, name, None)
    if method is None:
        return False
    module = getattr(inspect.unwrap(method), "__module__", None) or ""
    return module.split(".")[0] not in ("transformers", "trl", "unsloth", "unsloth_zoo")


def _cast_auto_bf16_adapters(trainer):
    """The automatic bfloat16 expert LoRA (loader._auto_lora_dtype) under expert parallel: cast before accelerate
    wraps the model, as DDP's buckets keep the dtype they were built with (a later cast leaves each rank its own
    gradient of the other adapters). Only for the AdamW kinds that step bfloat16 weights with stochastic rounding;
    the tags always go, so nothing casts these adapters once DDP holds them."""
    tagged = [
        p for p in trainer.model.parameters() if p.__dict__.pop("_unsloth_auto_bf16_lora", False)
    ]
    if not tagged:
        return  # also keeps unsloth.optimizers (it needs the whole package) out of a plain torch process
    from ..optimizers.bf16_stochastic_rounding import (
        _innermost_optimizer,
        _kind,
        _turned_off_in_optim_args,
    )

    args = getattr(trainer, "args", None)
    optim = str(getattr(getattr(args, "optim", None), "value", getattr(args, "optim", "")))
    rounds = optim in _BF16_ROUNDING_OPTIMS
    prebuilt = getattr(trainer, "optimizer", None)  # wins over args.optim
    if prebuilt is not None:
        rounds = _kind(_innermost_optimizer(prebuilt)) is not None
    if (
        getattr(trainer, "optimizer_cls_and_kwargs", None) is not None
        or getattr(trainer, "lr_scheduler", None) is not None
        or _turned_off_in_optim_args(args)
        or any(_callers_method(trainer, name) for name in _OPTIMIZER_FACTORIES)
    ):
        rounds = False
    for p in tagged:
        if rounds and p.dtype == torch.float32:
            p.data = p.data.to(torch.bfloat16)


_BF16_ROUNDING_OPTIMS = (
    "adamw_torch",
    "adamw_torch_fused",
    "adamw_bnb_8bit",
    "adamw_8bit",
    "adamw_torch_8bit",
    "adamw_torch_4bit",
)


def ep_trainer_setup(trainer):
    """Trainer.__init__ (after accelerate exists): EP-aware clipping, non-finite sync, 1-GPU adapter saves."""
    model = getattr(trainer, "model", None)
    if not isinstance(model, nn.Module) or not is_expert_parallel(model):
        return False
    if _tpn().is_tensor_parallel(model):
        return False  # tp_native.tp_trainer_setup clips, saves and loads the experts too
    if _stage_group(model) is not None:
        return False  # pp_env.pp_trainer_setup clips, saves and loads a stage's experts too
    if getattr(trainer, "model_init", None) is not None:
        raise NotImplementedError(_MODEL_INIT_REFUSAL)
    _undo_reentrant_pin(trainer, model)
    _cast_auto_bf16_adapters(trainer)
    _reset_keep_state(model)
    shards = _expert_shards(model)
    mesh = _mesh(model)
    group = mesh.get_group()
    accelerator = trainer.accelerator
    backward = accelerator.backward
    prepare_model = accelerator.prepare_model

    def ep_prepare_model(
        target,
        device_placement = None,
        evaluation_mode = False,
        **kwargs,
    ):
        # Expert-only LoRA is not DDP-wrapped (DDP refuses a module with nothing to reduce); expert
        # grads never go through DDP, but placement, autocast and compile still apply.
        if not evaluation_mode and is_expert_parallel(target) and not _ddp_reduces_any(target):
            evaluation_mode = True
        return prepare_model(target, device_placement, evaluation_mode, **kwargs)

    accelerator.prepare_model = ep_prepare_model

    def ep_backward(*args, **kwargs):
        out = backward(*args, **kwargs)
        # UNSLOTH_TOKEN_BUDGET's earlier chunks of a step: the replicas are summed once, after the last one.
        if accelerator.sync_gradients and not trainer.__dict__.get("_unsloth_token_budget_partial"):
            ep_sync_expert_grads(model)
            if shards:  # the optimizer steps next: its memory is part of the peak from here on
                shards[0].keep_state["steps"] += 1
            scaler = getattr(accelerator, "scaler", None)
            if scaler is not None and scaler.is_enabled():
                _sync_nonfinite(model, None)
        return out

    accelerator.backward = ep_backward

    def clip_grad_norm_(
        parameters,
        max_norm,
        norm_type = 2,
    ):
        accelerator.unscale_gradients()
        return ep_clip_grad_norm_(parameters, max_norm, norm_type, group)

    accelerator.clip_grad_norm_ = clip_grad_norm_
    save_model = trainer.save_model

    def ep_save_model(output_dir = None, _internal_call = False):
        # Every rank takes part in gathering the expert LoRA onto rank 0 (each node's writer under
        # save_on_each_node), then the Trainer's own save there.
        import torch.distributed as dist

        _refuse_whole_model_quantized_save(model)
        if trainer.args.save_on_each_node:
            flags = torch.zeros(
                dist.get_world_size(), dtype = torch.int32, device = _tpn()._flag_device()
            )
            flags[dist.get_rank()] = int(bool(trainer.args.should_save))
            dist.all_reduce(flags)
            state = None
            for writer in flags.nonzero().flatten().tolist():
                part = ep_full_adapter_state_dict(model, dst = writer)
                if writer == dist.get_rank():
                    state = part
        else:
            state = ep_full_adapter_state_dict(model, dst = 0)
        directory = output_dir or trainer.args.output_dir

        def write():
            if trainer.args.should_save:
                model.save_pretrained(directory, state_dict = state)
                tok = getattr(trainer, "processing_class", None) or getattr(
                    trainer, "tokenizer", None
                )
                if tok is not None and hasattr(tok, "save_pretrained"):
                    tok.save_pretrained(directory)
                torch.save(trainer.args, os.path.join(directory, "training_args.bin"))

        # World, not group: other replica groups must not run ahead of the write.
        _tpn()._agree_write(write)

    trainer.save_model = ep_save_model

    # Checkpoints: the adapter is the 1-GPU one (save_model above); each rank also writes its own trainable
    # tensors (local expert shards) and its optimizer state, and a resume loads them back on the same layout;
    # on another layout the 1-GPU adapter and optimizer.pt are resharded (portable_resume.py).
    # The stock optimizer.pt (rank 0's optimizer state) is not written: rank 0 writes the 1-GPU one instead, in
    # an agreed write (a failed write leaves no peer waiting).
    from . import portable_resume

    def ep_save_optimizer_and_scheduler(output_dir):
        scheduler = getattr(trainer, "lr_scheduler", None) if trainer.args.should_save else None
        _save_rank_state(model, trainer.optimizer, output_dir, scheduler)
        if trainer.optimizer is None:
            return
        # Collective: the optimizer state in its 1-GPU form, which also resumes on another layout or one GPU
        # (a stale file is removed when this optimizer's state cannot be converted).
        portable, why = portable_resume.portable_optimizer_state(model, trainer.optimizer)
        _tpn()._agree_write(
            lambda: portable_resume.write_portable_optimizer(output_dir, portable, why)
        )

    resume_mode = {}
    # checkpoint -> rank state read once and agreed on, kept until weights and optimizer are restored.
    staged = {}

    def stage(checkpoint):
        """(payload, error) for this rank's state."""
        try:
            payload = _read_rank_state(model, checkpoint)
            _check_rank_weights(model, checkpoint, payload)
            return payload, None
        except Exception as exc:
            # Voted on, never raised: raising here would leave the peers waiting in the vote.
            if isinstance(exc, ValueError):
                return None, exc
            error = RuntimeError(
                f"Unsloth: expert parallel resume cannot read this rank's state {_rank_path(checkpoint)} "
                f"({type(exc).__name__}: {exc}); the file is damaged or was not written by Unsloth's expert "
                "parallel Trainer."
            )
            error.__cause__ = exc
            return None, error

    def mode_of(checkpoint):
        """ "rank" (the saved layout: per-rank state) or "portable" (another layout: the 1-GPU adapter and
        optimizer.pt resharded); collective, every rank decides alike."""
        if checkpoint not in resume_mode:
            from .adafactor_sharded import refuse_adafactor_on_another_layout

            refuse_adafactor_on_another_layout(trainer, checkpoint)
            payload, error = stage(checkpoint)
            if portable_resume._agree(error is None):
                resume_mode[checkpoint] = "rank"
                staged[checkpoint] = payload
            elif portable_resume._agree(
                error is None or isinstance(error, EPLayoutChanged)
            ) and portable_resume.portable_available(checkpoint, model):
                _tpn()._print_rank0(
                    f"Unsloth: {checkpoint} was written on another parallel layout; resuming from its 1-GPU "
                    "adapter and optimizer state, resharded."
                )
                resume_mode[checkpoint] = "portable"
            else:
                raise error or ValueError(
                    f"Unsloth: another rank cannot resume its expert parallel state from {checkpoint} (see that "
                    "rank's error)."
                )
        return resume_mode[checkpoint]

    def rank_payload(checkpoint, weights):
        """Staged state, else read and agreed again (a later load of the same checkpoint)."""
        payload = staged.pop(checkpoint, None)
        if payload is None or (weights and "weights" not in payload):
            payload, error = stage(checkpoint)
            if not portable_resume._agree(error is None):
                raise error or ValueError(
                    f"Unsloth: another rank cannot resume its expert parallel state from {checkpoint} (see that "
                    "rank's error)."
                )
        return payload

    def ep_load_from_checkpoint(resume_from_checkpoint, model_ = None):
        if mode_of(resume_from_checkpoint) == "portable":
            portable_resume.portable_load_weights(
                model, resume_from_checkpoint, lambda saved: _float32_lora_for(model, saved)
            )
        else:
            payload = rank_payload(resume_from_checkpoint, weights = True)
            _load_rank_weights(model, resume_from_checkpoint, payload)
            staged[resume_from_checkpoint] = {"optimizer": payload["optimizer"]}

    def ep_load_optimizer_and_scheduler(checkpoint):
        # The rank state is authoritative on the saved layout; an older checkpoint's optimizer.pt (rank 0's
        # state) is not read. On another layout the 1-GPU optimizer.pt is resharded.
        if checkpoint is None:
            return None
        if mode_of(checkpoint) == "portable":
            _tpn()._load_portable_optimizer(model, trainer.optimizer, checkpoint, trainer = trainer)
        else:
            _load_rank_optimizer(
                model,
                trainer.optimizer,
                checkpoint,
                rank_payload(checkpoint, weights = False),
                trainer = trainer,
            )
        from transformers.trainer import SCHEDULER_NAME

        path = os.path.join(checkpoint, SCHEDULER_NAME)
        scheduler = getattr(trainer, "lr_scheduler", None)
        if scheduler is not None and os.path.isfile(path):
            scheduler.load_state_dict(
                portable_resume.remap_scheduler_state(
                    trainer.optimizer, _tpn()._resume_torch_load(path)
                )
            )
        return None

    if getattr(trainer.args, "load_best_model_at_end", False) and getattr(
        trainer.args, "save_only_model", False
    ):
        # The best checkpoint's rank-local tensors are written beside the optimizer state, which
        # save_only_model skips (transformers refuses the same pair under DeepSpeed / FSDP).
        raise NotImplementedError(
            "Unsloth: load_best_model_at_end with save_only_model = True is not supported under expert "
            "parallel; unset save_only_model."
        )

    def ep_load_best_model():
        # The checkpoint's adapter is the gathered 1-GPU one; this rank restores its own (rank-local) tensors, or
        # its slices of the adapter when the best checkpoint was written on another layout (before a resume).
        best = trainer.state.best_model_checkpoint
        if mode_of(best) == "portable":
            portable_resume.portable_load_weights(
                model, best, lambda saved: _float32_lora_for(model, saved)
            )
        else:
            _load_rank_weights(model, best, rank_payload(best, weights = True))

    trainer._save_optimizer_and_scheduler = ep_save_optimizer_and_scheduler
    trainer._load_from_checkpoint = ep_load_from_checkpoint
    trainer._load_best_model = ep_load_best_model
    trainer._load_optimizer_and_scheduler = ep_load_optimizer_and_scheduler
    for level in _levels(model):
        _ep_refuse_exports(level)
    return True
