# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Refusal rules, feature declarations and supported parallel layouts, checked before the model is touched."""

from __future__ import annotations

import dataclasses
import sys
from typing import Callable, Optional

__all__ = [
    "Query",
    "Rule",
    "RULES",
    "Feature",
    "FEATURES",
    "Cell",
    "CELLS",
    "MOE_FAMILIES",
    "METADATA",
    "HOOKS",
    "active_features",
    "check_features",
    "cell_status",
    "check",
    "check_layout",
    "query_from",
    "refuse_shard_unaware_optimizer",
    "refuse_ep_shard_unaware_optimizer",
    "markdown_table",
]


@dataclasses.dataclass(frozen = True)
class Query:
    trainer: str = "trainer"  # trainer, sft, dpo, grpo, kto, orpo, other_rl, other
    family: str = ""  # config.model_type
    hybrid: bool = False  # linear attention / state space layers beside attention
    multimodal: bool = False
    windowed: bool = False  # sliding window, chunked attention or logit softcapping
    direct_params: bool = False  # an attention / MLP block owns a parameter (attention sinks)
    # tp_native's refusal at q.tp ranks; "" when it shards or the model is already split (_tp_blocker).
    tp_blocker: str = ""
    ep_blocker: str = ""
    mode: str = "lora"  # lora, qlora, full, fp8 (float8_training, LoRA or full)
    fp8_full: bool = False  # mode fp8 as full finetuning
    packing: bool = False
    cp_backend: Optional[str] = None  # ulysses, ring (resolved)
    torch: tuple = (0, 0)
    sm: Optional[int] = None  # CUDA compute capability major, None off CUDA
    dp: int = 1
    tp: int = 1
    pp: int = 1
    cp: int = 1
    ep: int = 1  # UNSLOTH_EP_SIZE
    fsdp2: bool = False
    vllm: bool = False
    vllm_ep: bool = False
    vllm_tp: bool = False
    pp_schedule: Optional[str] = None  # gpipe, 1f1b, interleaved1f1b
    attention: str = "sdpa"  # sdpa, eager, flash, flash_varlen, fa3, fa4, flex, flex_sparse
    compile: str = "eager"  # eager, block (Unsloth's per decoder layer torch.compile)
    # none, gc, unsloth_gc, unsloth_offload (Unsloth's checkpoint), unsloth_offload_legacy (old zoo shim), tiled_mlp
    memory: str = "none"
    kernels: bool = False  # Unsloth's fused RoPE / RMSNorm / SwiGLU / LoRA kernels
    loss: str = "standard"  # standard, fused_ce, chunked_ce, fused_rl
    moe: bool = False  # routed experts
    router_aux_loss: bool = (
        False  # the load balancing loss is on (output_router_logits, or TRL's default coef)
    )
    expert_lora: bool = False  # LoRA on the routed experts (PEFT target_parameters / ParamWrapper)
    dora: bool = False  # DoRA (use_dora = True) on a decoder layer
    ep_stacks: bool = (
        True  # ep slices fused expert stacks (False: per-expert lists, whole tensors per rank)
    )
    moe_backend: str = (
        ""  # UNSLOTH_MOE_BACKEND: grouped_mm, unsloth_triton, native_torch ("" = default)
    )
    optim: str = ""  # the optimizer (args.optim or the class of a prebuilt one), lower case
    tiled: bool = False
    # offload_layers = N or "auto" (block swap).
    block_swap: bool = False
    swapped_first: bool = (
        False  # layers already swapped by a call that did not know of the layout that cuts them
    )


@dataclasses.dataclass(frozen = True)
class Rule:
    axis: str
    when: str  # the cell, in words (the table's first column)
    applies: Callable[[Query], bool]
    reason: str
    alternative: str


RL_TRAINERS = ("dpo", "grpo", "kto", "orpo", "other_rl")


def _rl(q):
    return q.trainer in RL_TRAINERS


def _meets(query: Query, field: str, values) -> bool:
    value = getattr(query, field)
    return value in values or (
        field == "trainer" and value in ("kto", "orpo") and "other_rl" in values
    )


def _vllm_tp_shared(q):
    return q.tp > 1 and q.pp == 1 and q.cp == 1 and q.ep == 1 and q.vllm_tp and q.mode == "lora"


# PhiMoE is left out: its training-mode SparseMixer samples routes from the RNG, so cp shards route differently.
CP_ROUTER_AUX_FAMILIES = (
    "qwen3_moe",
    "mixtral",
    "qwen2_moe",
    "olmoe",
    "qwen3_5_moe",
    "qwen3_next",
    "gpt_oss",
    "qwen4_exp",
    "qwen4_moe",
)


def _cp_router_aux_formed(q) -> bool:
    import os
    return (
        os.environ.get("UNSLOTH_CP_ROUTER_AUX", "1") != "0"
        and q.trainer in ("sft", "dpo")
        and q.family in CP_ROUTER_AUX_FAMILIES
        and q.cp_backend == "ulysses"
        and q.tp == 1
        and (q.pp == 1 or q.pp_schedule != "interleaved1f1b")
    )


OWN_MUONS = ("muon", "unslothmuon", "muon_8bit", "unslothmuon_8bit")


RULES = (
    Rule(
        "cp x pp",
        "context parallel inside pipeline stages for custom trainers, with FSDP2, the ring backend or an "
        "interleaved schedule",
        lambda q: q.cp > 1
        and q.pp > 1
        and (
            q.trainer == "other"
            or q.fsdp2
            or q.cp_backend == "ring"
            or q.pp_schedule == "interleaved1f1b"
        ),
        "each cp rank's shard of the rows runs through its own pipeline with Ulysses in every stage; these paths are "
        "not composed with it yet",
        "SFT, DPO or GRPO with UNSLOTH_FSDP2=0, cp_backend=ulysses and a cp size that divides the attention heads (else "
        "auto picks ring), or drop cp or pp (cp composes with tp and with DDP / FSDP2)",
    ),
    Rule(
        "cp x tp",
        "context parallel x tensor parallel with the ring backend",
        lambda q: q.cp > 1 and q.tp > 1 and q.cp_backend == "ring",
        "ring attention on tensor parallel heads is not verified",
        "cp_backend=ulysses (or auto)",
    ),
    Rule(
        "cp x tp",
        "context parallel x tensor parallel on hybrid (linear attention) or multimodal models",
        lambda q: q.cp > 1 and q.tp > 1 and (q.hybrid or q.multimodal),
        "tensor parallel shards the linear attention layers by heads, and that path is not verified with "
        "Ulysses",
        "drop tp (Ulysses cp runs Qwen3-Next / Qwen3.5 hybrids alone or with DDP / FSDP2)",
    ),
    # Ring carries no packed_seq_lengths and drops window / softcap (context_parallel.py).
    Rule(
        "cp backend",
        "ring context parallel with packed rows",
        lambda q: q.cp > 1 and q.cp_backend == "ring" and q.packing,
        "ring attention cannot see document boundaries in a packed row",
        "cp_backend=ulysses (or auto), or packing = False",
    ),
    Rule(
        "cp backend",
        "ring context parallel on hybrid (linear attention) models",
        lambda q: q.cp > 1 and q.cp_backend == "ring" and q.hybrid,
        "ring attention cannot split the sequential scans of linear attention layers",
        "cp_backend=ulysses (or auto)",
    ),
    Rule(
        "cp backend",
        "ring context parallel for DPO / GRPO",
        lambda q: q.cp > 1 and q.cp_backend == "ring" and _rl(q),
        "the DPO / GRPO context parallel hooks shard decoder inputs for Ulysses only",
        "cp_backend=ulysses (or auto)",
    ),
    Rule(
        "cp backend",
        "ring context parallel on GPUs below compute capability 8.0",
        lambda q: q.cp > 1 and q.cp_backend == "ring" and q.sm is not None and q.sm < 8,
        "torch ring attention fails in backward without flash attention (T4, V100)",
        "cp_backend=ulysses (or auto)",
    ),
    Rule(
        "cp x attention",
        "ring context parallel on sliding window / chunked / softcapped attention",
        lambda q: q.cp > 1 and q.windowed and q.cp_backend == "ring",
        "ring attention drops the window / chunk / softcap (Ulysses runs the model's own attention function)",
        "cp_backend=ulysses (or auto), or drop cp for this model",
    ),
    Rule(
        "cp x torch",
        "context parallel on torch < 2.7",
        lambda q: q.cp > 1 and q.torch < (2, 7),
        "torch's context parallel API arrived in 2.7",
        "upgrade torch, or drop cp",
    ),
    Rule(
        "pp x trainer",
        "pipeline parallel for DPO / GRPO / other RL trainers with FSDP2 replicas or several stages per rank",
        lambda q: q.pp > 1
        and (_rl(q) or q.trainer == "other")
        and ((q.dp > 1 and q.fsdp2) or q.pp_schedule == "interleaved1f1b"),
        "the last stage runs the trainer's own step and the other stages serve it, one stage per rank",
        "pp alone, with tp or with DDP replicas (UNSLOTH_FSDP2=0), pp_schedule=1f1b or gpipe",
    ),
    Rule(
        "pp x mode",
        "pipeline parallel full finetuning with FSDP2 replicas",
        lambda q: q.pp > 1 and q.mode == "full" and q.dp > 1 and q.fsdp2,
        "the whole model is gathered from whole or tensor parallel stages when it is saved",
        "pp alone, with tp or with DDP replicas, LoRA, or UNSLOTH_FSDP2=1 (dp) without pp",
    ),
    Rule(
        "pp x schedule",
        "interleaved pipeline schedules other than interleaved1f1b",
        lambda q: q.pp > 1 and q.pp_schedule not in (None, "gpipe", "1f1b", "interleaved1f1b"),
        "the env / Trainer path runs gpipe, 1f1b and interleaved1f1b",
        "pp_schedule=1f1b or interleaved1f1b",
    ),
    Rule(
        "pp x schedule",
        "interleaved1f1b with sharded (FSDP2) data / tensor / context parallel",
        lambda q: q.pp > 1
        and q.pp_schedule == "interleaved1f1b"
        and ((q.dp > 1 and q.fsdp2) or q.tp > 1 or q.cp > 1),
        "interleaved1f1b is proven on a pp-only mesh and with replicated (DDP-style) data parallel; an FSDP2 root "
        "must be one stage's module",
        "pp_schedule=1f1b, UNSLOTH_FSDP2=0 for the dp replicas, or run pp alone",
    ),
    # Inkling 2 is exempt: its Ulysses path builds the mask over the whole sequence after the head exchange.
    Rule(
        "cp x attention",
        "context parallel with flex attention block masks",
        lambda q: q.cp > 1
        and q.attention in ("flex", "flex_sparse")
        and not (q.family in ("inkling2", "inkling2_loop") and q.cp_backend == "ulysses"),
        "the BlockMask is built for the whole sequence, not for the rank-local (permuted) shard",
        "attention sdpa / flash, or drop cp",
    ),
    Rule(
        "pp x precision",
        "pipeline parallel with float8_training (FP8 / INT8 layers made from a 16-bit model while it trains)",
        lambda q: q.pp > 1 and q.mode in ("fp8", "nvfp4", "mxfp8"),
        "the layers float8_training converts are not split over the stages",
        "LoRA on a model stored in FP8, NVFP4 or packed GGUF, or in 16-bit, with pp; or float8_training with tp or "
        "UNSLOTH_FSDP2=1 (dp)",
    ),
    Rule(
        "MoE x pp / cp",
        "the MoE router auxiliary loss (output_router_logits) under context parallel",
        lambda q: q.moe and q.router_aux_loss and q.cp > 1 and not _cp_router_aux_formed(q),
        "the load balancing loss is a product of whole-batch means; per shard pieces would be summed wrong "
        "(pipeline parallel carries the router statistics between stages, context parallel does not yet). "
        "TRL's SFTTrainer and DPOTrainer turn it on from the architecture's router_aux_loss_coef by default",
        "router_aux_loss_coef = 0.0 in the trainer config (and output_router_logits = False), or drop cp",
    ),
    Rule(
        "fsdp2 / tp x optimizer",
        "another library's Muon under native FSDP2 or tensor parallel",
        lambda q: "muon" in q.optim
        and q.optim != "torch.optim.muon"
        and (q.tp > 1 or q.fsdp2)
        and q.optim not in OWN_MUONS,
        "Muon orthogonalizes each weight matrix, and every rank holds only a shard of it, so a Muon that "
        "reads the local tensors would orthogonalize the shards. Unsloth's Muon gathers each matrix on one rank",
        "optim = 'muon' or 'muon_8bit', torch.optim.Muon (it steps DTensor shards as whole matrices), "
        "adamw_torch / adamw_8bit, or DDP (dp without fsdp) for another Muon",
    ),
    Rule(
        "fsdp2 / tp x optimizer",
        "torch.optim.Adafactor under native FSDP2 or tensor parallel",
        lambda q: q.optim == "torch.optim.adafactor" and (q.fsdp2 or q.tp > 1),
        "Adafactor factors each weight's second moment into whole-row and whole-column means, and "
        "every rank holds only a shard of the weight: torch's fails at the first step on DTensor shards",
        "optim = 'adafactor' (transformers' Adafactor, whose sums Unsloth adds up over the ranks), or DDP",
    ),
    Rule(
        "ep x optimizer",
        "another library's Muon or torch.optim.Adafactor under expert parallel with trainable experts",
        lambda q: q.ep > 1
        and q.ep_stacks
        and (q.expert_lora or q.mode == "full")
        and (
            ("muon" in q.optim and q.optim not in OWN_MUONS) or q.optim == "torch.optim.adafactor"
        ),
        "expert parallel leaves each rank only its experts' slice of every expert LoRA factor (and expert stack), "
        "as plain local tensors. Muon orthogonalizes and Adafactor factors and normalizes each parameter as a "
        "whole, so on the slice they compute another update than one process does",
        "optim = 'muon' / 'muon_8bit' / 'adafactor' (Unsloth's Muon and transformers' Adafactor read the whole "
        "weight over the ranks), AdamW, or DDP (dp without ep)",
    ),
    Rule(
        "fsdp2 / tp / pp / ep x memory",
        "offload_layers installed before the layout cuts the model",
        lambda q: q.swapped_first and (q.fsdp2 or q.tp > 1 or q.pp > 1 or q.ep > 1),
        "block swap keeps decoder layers in host RAM behind empty placeholders, which nothing can cut into "
        "shards, stages or experts",
        "set UNSLOTH_PARALLEL before from_pretrained: offload_layers then swaps what the layout leaves on each GPU",
    ),
    Rule(
        "tp x mode",
        "tensor parallel full finetuning with FSDP2 replicas",
        lambda q: q.tp > 1 and q.dp > 1 and q.fsdp2 and q.mode == "full",
        "the whole model cannot be gathered from FSDP2 pieces of tensor parallel shards when it is saved",
        "tp alone or with DDP replicas (UNSLOTH_FSDP2=0), LoRA, or UNSLOTH_FSDP2=1 (dp) without tp",
    ),
    Rule(
        "tp x adapter",
        "tensor parallel with DoRA adapters (use_dora = True) and FSDP2, pipeline or expert parallel",
        lambda q: q.tp > 1 and q.dora and (q.fsdp2 or q.pp > 1 or q.ep > 1),
        "DoRA scales by the norm of whole weight rows, which only tensor parallel alone or with DDP / context "
        "parallel puts together",
        "tp alone or with DDP, plain LoRA (use_dora = False), or DDP / UNSLOTH_FSDP2=1 without tp for DoRA",
    ),
    Rule(
        "tp x model",
        "tensor parallel on attention / MLP blocks that own a parameter directly (attention sinks aside)",
        # tp_native stopped at another module first (NemoChonk's latent attention): the next rule names that one.
        lambda q: (
            q.tp > 1
            and q.direct_params
            and (not q.tp_blocker or "owns the parameter" in q.tp_blocker)
        ),
        "tensor parallel shards the projections inside a block; a parameter the block owns itself (not inside a "
        "projection) has no sharding rule (models/tp_native.py refuses it)",
        "drop tp (DDP, or UNSLOTH_FSDP2=1, over the dp axis)",
    ),
    Rule(
        "tp x model",
        "tensor parallel on models tensor parallel has no sharding rule for (convolutions or gates inside the "
        "attention)",
        lambda q: q.tp > 1 and bool(q.tp_blocker),
        "models/tp_native.py refuses the model before any weight loads (its reason follows the layout below)",
        "drop tp (DDP, or UNSLOTH_FSDP2=1, over the dp axis)",
    ),
    Rule(
        "pp x model",
        "pipeline parallel composed with tensor / data parallel on Inkling 2 (inkling2, inkling2_loop)",
        lambda q: q.pp > 1
        and (q.tp > 1 or q.dp > 1 or q.fsdp2)
        and q.family in ("inkling2", "inkling2_loop"),
        "Inkling 2's pipeline stages (models/inkling2.py Inkling2PipelineAdapter) run on a pp-only mesh; pp x tp is "
        "refused at from_pretrained, pp x dp at the first pipeline step",
        'one axis at a time: UNSLOTH_PARALLEL="pp=N", "tp=N" (tp dividing the head counts), "dp=N" (DDP) or '
        '"fsdp=1" (native FSDP2), or device_map = "balanced" in one process',
    ),
    Rule(
        "pp / tp x vLLM",
        "pipeline / tensor parallel with vLLM (fast_inference)",
        lambda q: (q.pp > 1 or q.tp > 1) and q.vllm and not _vllm_tp_shared(q),
        "vLLM needs the whole model on each rank, except a tensor parallel vLLM engine over the tp ranks "
        "(UNSLOTH_TP_SIZE with from_pretrained(fast_inference = True)) whose 16-bit shards LoRA training aliases",
        "fast_inference = False, or drop tp / pp, or 16-bit LoRA with fast_inference loaded under UNSLOTH_TP_SIZE",
    ),
    Rule(
        "ep x vLLM",
        "expert parallel with vLLM (fast_inference)",
        lambda q: q.ep > 1 and q.vllm and not q.vllm_ep,
        "only an expert parallel vLLM engine (from_pretrained(fast_inference = True) under UNSLOTH_EP_SIZE on a "
        "proven 16-bit family) gets each rank's experts' LoRA; any other vLLM engine holds every expert and its "
        "LoRA sync would send one rank's slice",
        "fast_inference = False, or drop ep (DDP / UNSLOTH_FSDP2=1)",
    ),
    # Repeats parallel_env.parse_parallel_spec and ep_native.apply_expert_parallel, for the variables set alone.
    Rule(
        "ep x pp x tp / cp / fsdp2",
        "expert parallel and pipeline parallel with a third axis",
        lambda q: q.ep > 1 and q.pp > 1 and (q.tp > 1 or q.cp > 1 or q.fsdp2),
        "a stage's ranks share its experts and are otherwise whole replicas; no run splits the rest of a stage too",
        "ep with pp, ep with tp, ep with cp, or ep with fsdp=1",
    ),
    Rule(
        "ep x tp x cp / fsdp2",
        "expert parallel and tensor parallel with a third axis",
        lambda q: q.ep > 1 and q.tp > 1 and (q.cp > 1 or q.fsdp2),
        "the data parallel rows of tensor parallel ranks that share the experts are otherwise DDP-style replicas; no "
        "run splits the rest of the model over them too",
        "ep with tp, ep with cp, or ep with fsdp=1",
    ),
    Rule(
        "ep x fsdp2 x memory",
        "offload_layers under expert parallel with native FSDP2",
        lambda q: q.ep > 1 and q.fsdp2 and q.block_swap,
        "no run compares the three together with one card yet",
        "offload_layers = 0, or offload_layers with ep alone or fsdp=1 alone",
    ),
    Rule(
        "ep x cp x fsdp2",
        "expert parallel with context parallel and native FSDP2 together",
        lambda q: q.ep > 1 and q.cp > 1 and q.fsdp2,
        "no run compares the three together with one process yet",
        "ep with cp, or ep with fsdp=1",
    ),
    Rule(
        "ep x model",
        "expert parallel on models with no MoE block expert parallel can shard",
        lambda q: q.ep > 1 and bool(q.ep_blocker),
        "models/ep_native.py apply_expert_parallel shards fused expert stacks by expert index and refuses a model "
        "with none (its reason follows the layout below)",
        "drop ep (DDP, or UNSLOTH_FSDP2=1, over the dp axis)",
    ),
)


# Batch metadata a feature can consume or produce. "batch" means the collator's own keys.
METADATA = (
    "input_ids",
    "labels",
    "attention_mask",
    "position_ids",  # per token positions (global ones once the sequence is sharded)
    "packed_seq_lengths",  # document lengths of a packed row (Unsloth's packing)
    "cu_seqlens",  # cumulative lengths for varlen kernels, derived from packed_seq_lengths
    "block_mask",  # flex attention BlockMask
    "cp_permutation",  # ring CP load balancing: the order tokens were sharded in
    "seq_shard",  # this rank holds a slice of the sequence
    "shift_labels",  # next-token labels built before sharding (a shard cannot see its neighbour)
    "num_items_in_batch",  # the accumulation window's token count (loss normaliser)
    "stage_hidden",  # hidden states sent between pipeline stages
)
_BATCH = ("input_ids", "labels", "attention_mask", "position_ids", "num_items_in_batch")

# Where a feature hooks in. Exclusive hooks run the step themselves: two owners cannot compose.
HOOKS = (
    "from_pretrained",
    "get_peft_model",
    "Trainer.__init__",
    # Lower case: bound on one trainer instance, never on the class; pp_env and the CP managers both bind these.
    "trainer.training_step",
    "trainer.prediction_step",
    "Trainer.save_model",
    "Accelerator.prepare_model",
    "Accelerator.prepare_data_loader",
    "Accelerator.clip_grad_norm_",
    "optimizer.step",
    "collator",
    "decoder_layer.forward",
    "attention_function",
    "loss_function",
    "torch.utils.checkpoint",
)


@dataclasses.dataclass(frozen = True)
class Feature:
    name: str
    kind: str  # parallel, precision, compile, attention, packing, memory, kernels, loss
    module: str  # where it is implemented
    active: Callable[[Query], bool]
    mesh: tuple = ()  # root mesh axes it takes (parallel_env.ParallelLayout.dims names; "dp" = the dp axis)
    consumes: tuple = ()  # required: someone must produce it
    uses: tuple = ()  # read when present (e.g. packed lengths for Ulysses)
    produces: tuple = ()
    hooks: tuple = ()
    exclusive: tuple = ()  # hooks it must own alone
    scope: str = (
        "instance"  # instance: hooks per trainer / model; class: still patches a class (debt)
    )


def _gc(q):
    return q.memory in ("gc", "unsloth_gc", "unsloth_offload", "unsloth_offload_legacy")


FEATURES = (
    # Parallel axes.
    Feature(
        "ddp",
        "parallel",
        "transformers / accelerate DDP; tp_native._dp_average under tp / pp",
        lambda q: q.dp > 1 and not q.fsdp2,
        mesh = ("dp", "cp"),
        consumes = ("num_items_in_batch",),
        hooks = ("Accelerator.prepare_model", "Accelerator.clip_grad_norm_"),
    ),
    Feature(
        "fsdp2",
        "parallel",
        "models/fsdp2_native.py",
        lambda q: q.dp > 1 and q.fsdp2,
        mesh = ("dp", "cp"),
        consumes = ("num_items_in_batch",),
        hooks = (
            "Trainer.__init__",
            "Accelerator.prepare_model",
            "Accelerator.clip_grad_norm_",
            "optimizer.step",
        ),
    ),
    Feature(
        "tp",
        "parallel",
        "models/tp_native.py, models/tp_env.py",
        lambda q: q.tp > 1,
        mesh = ("tp",),
        hooks = (
            "from_pretrained",
            "get_peft_model",
            "Trainer.__init__",
            "Accelerator.prepare_model",
            "Accelerator.prepare_data_loader",
            "Accelerator.clip_grad_norm_",
            "Trainer.save_model",
        ),
    ),
    Feature(
        "pp",
        "parallel",
        "models/pp_native.py, models/pp_env.py",
        lambda q: q.pp > 1,
        mesh = ("pp",),
        consumes = ("input_ids", "labels", "position_ids", "num_items_in_batch"),
        produces = ("stage_hidden",),
        hooks = (
            "Trainer.__init__",
            "Accelerator.prepare_data_loader",
            "Accelerator.clip_grad_norm_",
            "Trainer.save_model",
        ),
        exclusive = ("trainer.training_step", "trainer.prediction_step"),
    ),
    Feature(
        "cp.ulysses",
        "parallel",
        "context_parallel.py, utils/ulysses.py, utils/ulysses_hybrid.py",
        lambda q: q.cp > 1 and q.cp_backend != "ring" and q.pp == 1,
        mesh = ("cp",),
        consumes = ("input_ids", "labels", "position_ids", "num_items_in_batch"),
        uses = ("packed_seq_lengths",),
        produces = ("seq_shard", "shift_labels", "position_ids"),
        # decoder_layer.forward: a pre-hook drops the per-layer mask (context_parallel.py).
        hooks = ("Trainer.__init__", "decoder_layer.forward", "attention_function"),
        exclusive = ("trainer.training_step", "trainer.prediction_step"),
    ),
    Feature(
        "cp.ulysses in pipeline stages",
        "parallel",
        "models/pp_env.py (_attach_context_parallel), context_parallel.py (stage_batch)",
        lambda q: q.cp > 1 and q.cp_backend != "ring" and q.pp > 1,
        mesh = ("cp",),
        consumes = ("input_ids", "labels", "num_items_in_batch"),
        produces = ("seq_shard", "shift_labels"),
        hooks = ("decoder_layer.forward", "attention_function"),
    ),
    Feature(
        "cp.ring",
        "parallel",
        "context_parallel.py (torch context_parallel)",
        lambda q: q.cp > 1 and q.cp_backend == "ring",
        mesh = ("cp",),
        consumes = ("input_ids", "labels", "position_ids", "num_items_in_batch"),
        produces = ("seq_shard", "shift_labels", "cp_permutation", "position_ids"),
        # decoder_layer.forward: a pre-hook drops the per-layer mask (context_parallel.py).
        hooks = ("Trainer.__init__", "decoder_layer.forward", "attention_function"),
        exclusive = ("trainer.training_step", "trainer.prediction_step"),
    ),
    # Precision.
    Feature(
        "lora",
        "precision",
        "peft + models/lora_init.py",
        lambda q: q.mode == "lora",
        hooks = ("get_peft_model",),
    ),
    Feature(
        "qlora",
        "precision",
        "bitsandbytes 4-bit + peft",
        lambda q: q.mode == "qlora",
        hooks = ("from_pretrained", "get_peft_model"),
    ),
    Feature(
        "full",
        "precision",
        "full finetuning",
        lambda q: q.mode == "full",
        hooks = ("from_pretrained",),
    ),
    Feature(
        "low_precision",
        "precision",
        "models/float8_training.py (FP8 / MXFP8 / NVFP4 via torchao)",
        lambda q: q.mode in ("fp8", "nvfp4", "mxfp8"),
        hooks = ("from_pretrained", "Trainer.__init__"),
    ),
    # Compile.
    Feature(
        "block_compile",
        "compile",
        "models/_block_compile.py (torch.compile per decoder layer)",
        lambda q: q.compile == "block",
        hooks = ("decoder_layer.forward",),
    ),
    # Attention backends.
    Feature(
        "sdpa",
        "attention",
        "torch SDPA",
        lambda q: q.attention in ("sdpa", "eager"),
        hooks = ("attention_function",),
    ),
    Feature(
        "flash",
        "attention",
        "utils/attention_dispatch.py (flash dense / xformers)",
        lambda q: q.attention == "flash",
        uses = ("attention_mask",),
        hooks = ("attention_function",),
    ),
    Feature(
        "flash_varlen",
        "attention",
        "utils/attention_dispatch.py (flash / FA3 / FA4 varlen)",
        lambda q: q.attention in ("flash_varlen", "fa3", "fa4"),
        consumes = ("cu_seqlens",),
        hooks = ("attention_function",),
    ),
    Feature(
        "flex",
        "attention",
        "utils/attention_dispatch.py (flex attention)",
        lambda q: q.attention in ("flex", "flex_sparse"),
        consumes = ("position_ids",),
        produces = ("block_mask",),
        hooks = ("attention_function",),
    ),
    # Packing.
    Feature(
        "packing",
        "packing",
        "utils/packing.py (sample packing / padding-free)",
        lambda q: q.packing,
        produces = ("packed_seq_lengths", "cu_seqlens", "position_ids"),
        hooks = ("collator",),
    ),
    # Memory.
    Feature(
        "gradient_checkpointing",
        "memory",
        "torch.utils.checkpoint / unsloth_zoo gradient_checkpointing",
        _gc,
        hooks = ("torch.utils.checkpoint",),
    ),
    Feature(
        "tiled_mlp",
        "memory",
        "tiling.py (tile_mlp, unsloth_tiled_mlp) + unsloth_zoo tiling_registry",
        lambda q: q.tiled or q.memory == "tiled_mlp",
        hooks = ("decoder_layer.forward",),
    ),
    Feature(
        "block_swap",
        "memory",
        "models/_utils.py (offload_layers) + unsloth_zoo block_swap",
        lambda q: q.block_swap,
        hooks = ("from_pretrained", "get_peft_model", "decoder_layer.forward"),
    ),
    # Kernels and losses.
    Feature(
        "unsloth_kernels",
        "kernels",
        "kernels/ (RoPE, RMSNorm, SwiGLU, fast LoRA)",
        lambda q: q.kernels,
        hooks = ("decoder_layer.forward", "attention_function"),
    ),
    Feature(
        "fused_loss",
        "loss",
        "unsloth_zoo fused / chunked CE, models/_fused_rl_logprobs.py",
        lambda q: q.loss in ("fused_ce", "chunked_ce", "fused_rl"),
        consumes = ("labels",),
        hooks = ("loss_function",),
    ),
)


def active_features(query: Query) -> list:
    return [f for f in FEATURES if f.active(query)]


def check_features(query: Query) -> list:
    active = active_features(query)
    sizes = {"dp": query.dp, "tp": query.tp, "pp": query.pp, "cp": query.cp}
    for feature in active:
        # A data parallel feature reduces over (dp, cp); it needs at least one of them.
        if (
            feature.mesh
            and feature.kind == "parallel"
            and not any(sizes.get(a, 1) > 1 for a in feature.mesh)
        ):
            raise NotImplementedError(
                f"Unsloth: {feature.name}: needs the {' / '.join(feature.mesh)} mesh axis. ({_describe(query)})"
            )
    produced = set(_BATCH)
    for feature in active:
        produced.update(feature.produces)
    for feature in active:
        missing = [m for m in feature.consumes if m not in produced]
        if missing:
            raise NotImplementedError(
                f"Unsloth: {feature.kind} x metadata: {feature.name} consumes {', '.join(missing)}, which no "
                f"active feature produces. ({_describe(query)})"
            )
    owners = {}
    for feature in active:
        for hook in feature.exclusive:
            if hook in owners:
                raise NotImplementedError(
                    f"Unsloth: {owners[hook]} x {feature.name}: both run {hook} themselves, so neither would "
                    f"see the other's step. ({_describe(query)})"
                )
            owners[hook] = feature.name
    return [f.name for f in active]


@dataclasses.dataclass(frozen = True)
class Cell:
    """`match` maps Query fields to allowed values; the evidence fields are test ids, None when missing."""

    name: str
    match: dict
    parity: Optional[str]
    engagement: Optional[str]
    compile: Optional[str]
    note: str = ""
    min_torch: Optional[tuple] = None
    long_runs: bool = False  # compiles only with compile_from_steps(trainer, layers) steps ahead

    def covers(self, query: Query) -> bool:
        if self.min_torch is not None and tuple(query.torch) < self.min_torch:
            return False
        return all(_meets(query, k, v) for k, v in self.match.items())

    def missing(self) -> list:
        return [k for k in ("parity", "engagement", "compile") if not getattr(self, k)]


_GLOO = "tests/test_parallel_cp_compose_gloo.py::"
# Torch 2.10 recompiles these cells more than one process does, so older versions run them eager.
BLOCK_COMPILE_TORCH = (2, 13)


def compile_from_steps(trainer: str, layers: int) -> int:
    """Optimizer steps that pay back compiling under a pipeline: each layer saves time, more layers compile no longer."""
    saved = {"sft": 5000, "dpo": 10000, "kto": 10000, "orpo": 10000}.get(trainer, 15000)
    return -(-saved // max(layers, 1))


_UNSLOTH_GC = "Unsloth's checkpoint (path A and path B): " + _GLOO
_WITH_UNSLOTH_GC = ("none", "gc", "unsloth_offload")
_CP_TP = {
    "trainer": ("sft",),
    "family": ("llama", "qwen3"),
    "hybrid": (False,),
    "multimodal": (False,),
    "windowed": (False,),
    "mode": ("lora",),
    "packing": (False,),
    "cp_backend": ("ulysses",),
    "pp": (1,),
    "attention": ("sdpa", "eager"),
    "memory": _WITH_UNSLOTH_GC,
    "kernels": (False, True),
    "loss": ("standard", "fused_ce"),
    "vllm": (False,),
    "moe": (False,),
    "block_swap": (False,),
}
_CP_TP_RL_MATCH = {
    **_CP_TP,
    "trainer": ("dpo", "grpo"),
    # The model's loss kernels stay on under any trainer.
    "loss": ("standard", "fused_rl", "fused_ce"),
    "fsdp2": (False,),
    "tp": (2,),
    "cp": (2,),
}
# (mode, data parallel sizes a test ran it with)
_CP_TP_RL_FORMATS = ((("lora",), (1, 2)), (("qlora", "full"), (1,)))
_CP_TP_MODES = "tests/test_cp_tp_rl_modes*_gloo.py::test_cp_x_tp_training_modes_match_one_process"
_PARITY = _GLOO + "test_cp_x_tp_from_unsloth_parallel_matches_one_process"
_CP_TP_CUDA = "tests/test_cp_tp_cuda.py::test_cp_x_tp_fast_model_matches_one_gpu"
_CP_TP_CUDA_RUNS = (
    "tests/test_cp_tp_cuda.py::test_cp_x_tp_trainers_with_default_settings_match_one_gpu"
)
_CP_FP8 = (
    "tests/test_cp_low_precision_gloo.py::test_fp8_lora_with_per_token_scales_matches_one_process"
)
_CP_RL_FAMILIES = (
    "tests/test_cp_tp_rl_hf_attention_gloo.py::"
    "test_rl_context_parallel_on_other_hf_attention_matches_one_process"
)
_CP_TP_RUNS = _GLOO + "test_cp_x_tp_packed_rows_and_full_finetuning_match_one_process"
_CP_TP_RL = "tests/test_cp_tp_rl_gloo.py::test_rl_layouts_match_one_process"
_CP_DP = {k: v for k, v in _CP_TP.items() if k != "block_swap"}
_CP_DP.update(family = ("llama",), kernels = (False,), loss = ("standard",), tp = (1,), moe = (False,))
_FSDP2_CP = _GLOO + "test_cp_with_native_fsdp2_matches_one_process"
_HYBRID_FSDP2_CP = _GLOO + "test_hybrid_qwen3_5_cp_with_native_fsdp2_matches_one_process"
# Packed rows under generic Ulysses (HF attention, DDP over cp).
_PACKED_CP = {
    "trainer": ("sft",),
    "family": ("qwen3", "mistral", "gemma2", "gemma3"),
    "hybrid": (False,),
    "multimodal": (False,),
    "windowed": (False, True),
    "mode": ("lora", "full"),
    "packing": (True,),
    "cp_backend": ("ulysses",),
    "dp": (1,),
    "cp": (2,),
    "tp": (1,),
    "pp": (1,),
    "fsdp2": (False,),
    "attention": ("sdpa", "eager"),
    "memory": ("none",),
    "kernels": (False,),
    "loss": ("standard",),
    "vllm": (False,),
    "moe": (False,),
    "block_swap": (False,),
}
_PACKED_ULYSSES = (
    "tests/test_cp_ulysses_generic_gloo.py::test_generic_ulysses_matches_one_process"
    "[gemma3-eager-True|qwen3-sdpa-True]"
)
_PACKED_COMPILED = _GLOO + "test_block_compile_packed_rows_under_cp_match_one_process"
_INKLING2_CP = "tests/test_ulysses_inkling2_gloo.py::test_inkling2_ulysses_matches_one_process"
_INKLING2_CP_MATCH = {
    "trainer": ("sft",),
    "family": ("inkling2", "inkling2_loop"),
    "hybrid": (True,),
    "multimodal": (False, True),
    "windowed": (True,),
    "mode": ("lora", "qlora", "full"),
    "packing": (False,),
    "cp_backend": ("ulysses",),
    "dp": (1,),
    "cp": (2,),
    "tp": (1,),
    "pp": (1,),
    # flex: Inkling 2's own FlexAttention (enable_inkling2_flex, the default on sm80+), read from the text config.
    "attention": ("sdpa", "eager", "flex"),
    "compile": ("eager",),
    "memory": ("none", "gc", "unsloth_offload"),
    "kernels": (False,),
    "loss": ("standard",),
    "vllm": (False,),
    "moe": (True,),
    "router_aux_loss": (False,),
    "block_swap": (False,),
}
_INKLING2_CP_FSDP2 = (
    "tests/test_ulysses_inkling2_fsdp2_gloo.py::test_inkling2_ulysses_fsdp2_matches_one_process"
)
CELLS = (
    Cell(
        "Inkling 2 (attention + short convolutions, MoE) x Ulysses cp (DDP), eager",
        {**_INKLING2_CP_MATCH, "fsdp2": (False,)},
        parity = _INKLING2_CP,
        engagement = _INKLING2_CP
        + " (one Ulysses attention per layer and pass over the whole sequence, four halo convolutions per layer; "
        "test_inkling2_ulysses_without_halo_misses_one_process)",
        compile = "eager: Inkling 2 trains eager (UNSLOTH_COMPILE_DISABLE=partial), the exchange runs outside compile",
        note = "QLoRA and Unsloth's offloaded checkpoint: SFTTrainer on a tiny Inkling-2-Mini fake, 2x T4 "
        "(outputs of the PR); Inkling 2 flex: the mini-flex case (flex's reference math on CPU); dp > 1 and "
        "packing are not measured for this family",
    ),
    Cell(
        "Inkling 2 x Ulysses cp x native FSDP2 (dp_shard x cp), eager",
        {**_INKLING2_CP_MATCH, "fsdp2": (True,)},
        parity = _INKLING2_CP_FSDP2,
        engagement = _INKLING2_CP_FSDP2
        + " (FSDP2 shards over the cp group, the Ulysses exchanges and halos run inside the sharded layers)",
        compile = "eager: Inkling 2 trains eager (UNSLOTH_COMPILE_DISABLE=partial), the exchange runs outside compile",
        note = "the FSDP2 sharded 4-bit quantize-on-load shards over the same ranks, so each cp rank holds half of "
        "the 4-bit weights; real Inkling-2-Mini QLoRA on 2x T4 in the PR; Inkling 2 flex: the mini-flex-lora case "
        "(flex's reference math on CPU)",
    ),
    Cell(
        "cp x native FSDP2 (dp_shard x cp), eager",
        {**_CP_DP, "fsdp2": (True,), "compile": ("eager",), "dp": (1, 2), "cp": (2,)},
        parity = _FSDP2_CP,
        engagement = _FSDP2_CP
        + " (FSDP2 mesh covers the cp group, seq / cp tokens, Ulysses exchanges)",
        compile = "eager: no compiled region",
        note = _UNSLOTH_GC
        + "test_cp_with_native_fsdp2_and_unsloth_checkpointing_matches_one_process",
    ),
    Cell(
        "hybrid (Gated DeltaNet + attention) cp x native FSDP2 (dp_shard x cp), eager",
        {
            **_CP_DP,
            "family": ("qwen3_5",),
            "hybrid": (True,),
            "attention": ("sdpa",),
            "memory": ("none",),
            "fsdp2": (True,),
            "compile": ("eager",),
            "dp": (2,),
            "cp": (2,),
        },
        parity = _HYBRID_FSDP2_CP,
        engagement = _HYBRID_FSDP2_CP
        + " (FSDP2 mesh covers the cp group, seq / cp tokens, Gated DeltaNet and attention Ulysses exchanges, "
        "UNSLOTH_PARALLEL_STRICT=1)",
        compile = "eager: no compiled region",
        note = "cp alone: " + _GLOO + "test_hybrid_qwen3_5_under_cp_matches_one_process",
    ),
    Cell(
        "cp x tp (DDP dp), eager",
        {**_CP_TP, "fsdp2": (False,), "compile": ("eager",), "dp": (1, 2), "tp": (2,), "cp": (2,)},
        parity = _PARITY + "[cp2_tp2|dp2_cp2_tp2]; " + _CP_TP_CUDA,
        note = _UNSLOTH_GC
        + "test_cp_x_tp_with_unsloth_checkpointing_matches_one_process[cp2_tp2|dp2_cp2_tp2]",
        engagement = _PARITY
        + " (seq / cp tokens per rank, one Ulysses exchange per layer, cp group != tp group)",
        compile = "eager: no compiled region",
    ),
    Cell(
        "cp x tp (FSDP2 dp), eager",
        {**_CP_TP, "fsdp2": (True,), "compile": ("eager",), "dp": (2,), "tp": (2,), "cp": (2,)},
        parity = _PARITY + "[fsdp2_cp2_tp2]; " + _CP_TP_CUDA,
        note = _UNSLOTH_GC
        + "test_cp_x_tp_with_unsloth_checkpointing_matches_one_process[fsdp2_cp2_tp2]",
        engagement = _PARITY
        + "[fsdp2_cp2_tp2] (as above, FSDP2 over the flattened (dp_shard, cp) mesh)",
        compile = "eager: no compiled region",
    ),
    *(
        Cell(
            f"cp x tp for DPO / GRPO, {'/'.join(mode)}, eager",
            {**_CP_TP_RL_MATCH, "mode": mode, "dp": dp, "compile": ("eager",)},
            parity = _CP_TP_RL + "; " + _CP_TP_MODES + "[*-eager*]",
            engagement = _CP_TP_RL
            + " (seq / cp tokens in every training forward, one exchange per layer, sharded weights, one "
            "generation per row)",
            compile = "eager: no compiled region",
        )
        for mode, dp in _CP_TP_RL_FORMATS
    ),
    *(
        Cell(
            f"cp x tp for DPO / GRPO, {'/'.join(mode)}, Unsloth block compile",
            {**_CP_TP_RL_MATCH, "mode": mode, "dp": dp, "compile": ("block",)},
            parity = _CP_TP_MODES
            + "[*-block*]; "
            + _CP_TP_CUDA_RUNS
            + "[dpo*|grpo*] (fused kernels)",
            engagement = _CP_TP_MODES + "[*-block*] (compiled classes, as above)",
            compile = _CP_TP_MODES + "[*-block*] (graph breaks / recompiles <= one process)",
            min_torch = BLOCK_COMPILE_TORCH,
        )
        for mode, dp in _CP_TP_RL_FORMATS
    ),
    Cell(
        "cp x tp, Unsloth block compile",
        {
            **_CP_TP,
            "fsdp2": (False, True),
            "compile": ("block",),
            "dp": (1, 2),
            "tp": (2,),
            "cp": (2,),
        },
        parity = _GLOO + "test_block_compile_composes_like_one_process; " + _CP_TP_CUDA,
        engagement = _GLOO
        + "test_block_compile_composes_like_one_process (compiled classes, seq / cp tokens)",
        compile = _GLOO
        + "test_block_compile_composes_like_one_process (graph breaks / recompiles <= one process)",
        note = _UNSLOTH_GC
        + "test_block_compile_with_unsloth_checkpointing_composes_like_one_process",
        min_torch = BLOCK_COMPILE_TORCH,
    ),
    Cell(
        "cp x tp, 4-bit, Unsloth block compile",
        {
            **_CP_TP,
            "mode": ("qlora",),
            "fsdp2": (False,),
            "compile": ("block",),
            "dp": (1,),
            "tp": (2,),
            "cp": (2,),
        },
        parity = _CP_TP_CUDA + "[cp2_tp2_4bit]",
        engagement = _CP_TP_CUDA + "[cp2_tp2_4bit] (Linear4bit layers, tokens per rank)",
        compile = _CP_TP_CUDA + "[cp2_tp2_4bit] (block compile on)",
        min_torch = BLOCK_COMPILE_TORCH,
    ),
    Cell(
        "cp Ulysses on an fp8 base (fp8 LoRA, float8 full finetuning; DDP), eager",
        {
            **_CP_DP,
            "mode": ("fp8",),
            "memory": ("none",),
            "fsdp2": (False,),
            "ep": (1,),
            "compile": ("eager",),
            "dp": (1, 2),
            "cp": (2,),
        },
        parity = _CP_FP8,
        engagement = _CP_FP8 + " (fp8 forward and input gradient GEMMs counted, seq / cp tokens)",
        compile = "eager: no compiled region",
        note = "packed MXFP4 / NVFP4 / FP8 checkpoints and packed GGUF: "
        "tests/test_cp_low_precision_gloo.py::test_packed_bases_match_one_process",
    ),
    Cell(
        "cp x tp, packed rows and full finetuning, eager",
        {
            **_CP_TP,
            "mode": ("lora", "full"),
            "packing": (False, True),
            "fsdp2": (False,),
            "compile": ("eager",),
            "dp": (1, 2),
            "tp": (2,),
            "cp": (2,),
        },
        parity = _CP_TP_RUNS + "[*-eager-*]",
        engagement = _CP_TP_RUNS
        + "[*-eager-*] (seq / cp tokens per rank, the document lengths of every packed row, an exchange per layer)",
        compile = "eager: no compiled region",
    ),
    Cell(
        "cp x tp, packed rows and full finetuning, Unsloth block compile",
        {
            **_CP_TP,
            "mode": ("lora", "full"),
            "packing": (False, True),
            "fsdp2": (False,),
            "compile": ("block",),
            "dp": (1, 2),
            "tp": (2,),
            "cp": (2,),
        },
        parity = _CP_TP_RUNS + "[*-block-*]; " + _CP_TP_CUDA_RUNS + "[sft_full] (fused kernels)",
        engagement = _CP_TP_RUNS + "[*-block-*] (compiled classes, as above)",
        compile = _CP_TP_RUNS + "[*-block-*] (graph breaks / recompiles <= one process)",
        min_torch = BLOCK_COMPILE_TORCH,
    ),
    *(
        Cell(
            f"cp x tp, 4-bit with packed rows, {name}",
            {
                **_CP_TP,
                "mode": ("qlora",),
                "packing": (False, True),
                "fsdp2": (False,),
                "compile": (compiled,),
                "dp": (1,),
                "tp": (2,),
                "cp": (2,),
            },
            parity = f"{_CP_TP_MODES}[sft-qlora-{compiled}*]"
            + (
                f"; {_CP_TP_CUDA_RUNS}[sft_4bit_packed] (fused kernels)"
                if compiled == "block"
                else ""
            ),
            engagement = f"{_CP_TP_MODES}[sft-qlora-{compiled}*] (4-bit layers, seq / cp tokens per rank)",
            compile = f"{_CP_TP_MODES}[sft-qlora-block*] (graph breaks / recompiles <= one process)"
            if compiled == "block"
            else "eager: no compiled region",
            min_torch = BLOCK_COMPILE_TORCH if compiled == "block" else None,
        )
        for compiled, name in (("eager", "eager"), ("block", "Unsloth block compile"))
    ),
    Cell(
        "packed rows x cp Ulysses (DDP), eager",
        {**_PACKED_CP, "compile": ("eager",)},
        parity = _PACKED_ULYSSES,
        engagement = _PACKED_ULYSSES
        + " (one exchange per layer over the whole row, document lengths reach the attention)",
        compile = "eager: no compiled region",
        note = "a 2-rank CPU matrix also matched one process for TRL packing and padding-free rows on Qwen3, "
        "Mistral (window), Gemma-2 (window, softcap) and Gemma-3 (window, replicated kv head), LoRA and full",
    ),
    Cell(
        "packed rows x cp Ulysses (DDP), Unsloth block compile",
        {
            **_PACKED_CP,
            "family": ("qwen3", "llama"),
            "windowed": (False,),
            "mode": ("lora",),
            "attention": ("sdpa",),
            "compile": ("block",),
        },
        parity = _PACKED_COMPILED
        + " (packing and padding-free rows, ga 1 and 2: the same numbers as one process)",
        engagement = _PACKED_COMPILED
        + " (compiled classes, seq / cp tokens, every micro-batch's document lengths at the shard, the compiled "
        "layers issue the all-to-alls)",
        compile = _PACKED_COMPILED
        + " (graph breaks incl. data-dependent ones / recompiles / graphs <= one process)",
        note = "per-document compiled attention also: "
        "tests/test_cp_ulysses_generic_gloo.py::test_compiled_layers_follow_each_packed_row",
        min_torch = BLOCK_COMPILE_TORCH,
    ),
    # First match wins: the rest of the packed compiled rows, and the measured one on older torch.
    Cell(
        "packed rows x cp Ulysses (DDP), Unsloth block compile, unmeasured",
        {
            **_PACKED_CP,
            "family": _PACKED_CP["family"] + ("llama",),
            "compile": ("block",),
        },
        parity = "tests/test_cp_ulysses_generic_gloo.py::test_compiled_layers_follow_each_packed_row",
        engagement = None,
        compile = None,
        note = "compile evidence ("
        + _PACKED_COMPILED
        + ") covers Qwen3 / Llama, LoRA, SDPA, no window, on "
        "torch >= 2.13 only; eager is proven",
    ),
)


# Family names drop "_text" (_model_traits).
MOE_FAMILIES = (
    "qwen3_moe",
    "qwen3_5_moe",
    "gpt_oss",
    "deepseek_v2",
    "deepseek_v3",
    "deepseek_v32",
    "deepseek_v4",
    "deepseek_v41",
    "kimi_linear",
    "minimax",
    "minimax_m2",
    "olmoe",
    "mixtral",
    "qwen2_moe",
    "qwen3_next",
    "qwen3_vl_moe",
    "llama4",
    "glm4_moe",
    "ernie4_5_moe",
    "nemotron_h",
    "jamba",
    "granitemoehybrid",
    "gemma4",
    "lfm2_moe",
    "qwen4_exp",
    "qwen4_moe",
    "nemochonk",
    "muse_spark",
)
_MOE_PRECISION = {
    "lora": {"mode": ("lora",), "expert_lora": (False,)},
    "lora+experts": {"mode": ("lora",), "expert_lora": (True,)},
    "qlora": {"mode": ("qlora",)},
    "full": {"mode": ("full",)},
}
_ONE = (1,)
_MOE_MODES = {
    "ddp": {"dp": (2, 4, 8), "fsdp2": (False,), "cp": _ONE, "tp": _ONE, "pp": _ONE, "ep": _ONE},
    "fsdp2": {"dp": (2, 4, 8), "fsdp2": (True,), "cp": _ONE, "tp": _ONE, "pp": _ONE, "ep": _ONE},
    "cp": {"dp": (1, 2, 4), "fsdp2": (False,), "cp": (2, 4, 8), "tp": _ONE, "pp": _ONE, "ep": _ONE},
    "fsdp2_cp": {
        "dp": (1, 2, 4),
        "fsdp2": (True,),
        "cp": (2, 4, 8),
        "tp": _ONE,
        "pp": _ONE,
        "ep": _ONE,
    },
    # models/pp_native.py refuses the router aux loss under reentrant checkpointing.
    "pp": {
        "dp": _ONE,
        "fsdp2": (False,),
        "cp": _ONE,
        "tp": _ONE,
        "pp": (2, 4, 8),
        "pp_schedule": ("gpipe", "1f1b"),
        "memory": ("none",),
        "ep": _ONE,
    },
    "tp": {"tp": (2, 4, 8), "ep": _ONE},
    "ep": {"ep": (2, 4, 8), "dp": (2, 4, 8), "fsdp2": (False,), "cp": _ONE, "tp": _ONE, "pp": _ONE},
    "ep_fsdp2": {
        "ep": (2, 4, 8),
        "dp": (2, 4, 8),
        "fsdp2": (True,),
        "cp": _ONE,
        "tp": _ONE,
        "pp": _ONE,
    },
    # Experts are token-local: a cp shard's tokens dispatch like a data parallel row's (ep over the dp x cp ranks).
    "ep_cp": {
        "ep": (2, 4, 8),
        "dp": (1, 2, 4),
        "fsdp2": (False,),
        "cp": (2, 4, 8),
        "cp_backend": ("ulysses",),
        "tp": _ONE,
        "pp": _ONE,
    },
}
_MOE_COMMON = {
    "trainer": ("sft",),
    "moe": (True,),
    "attention": ("sdpa", "eager"),
    "memory": ("none", "gc"),
    "kernels": (False,),
    "loss": ("standard",),
    "packing": (False,),
    "vllm": (False,),
}
# Covers Unsloth's checkpoint too, so such a run stays unverified instead of falling to a single-axis layout.
_MOE_UNVERIFIED_MEMORY = _WITH_UNSLOTH_GC
_MOE_TEST = _GLOO + "test_moe_under_data_and_context_parallel_matches_one_process"
_MOE_AUX_TEST = _GLOO + "test_moe_with_router_aux_loss_under_ddp_matches_per_micro_batch"
_MOE_COMPILE = _GLOO + "test_moe_block_compile_under_cp_is_compile_clean"
_MOE_CP_GC = "test_moe_under_cp_with_unsloth_checkpointing_matches_one_process"
_MOE_CP_GC_COMPILE = "test_moe_block_compile_under_cp_with_unsloth_checkpointing_is_compile_clean"
_MOE_PP = "tests/test_pp_moe_aux_gloo.py::test_pp2_moe_aux_matches_gradient_accumulation"
# transformers 4.x does not record router logits for OLMoE / Qwen2-MoE, so aux on is refused at the split.
_MOE_PP_FAMILY = (
    "tests/test_pp_moe_aux_gloo.py::test_pp2_moe_aux_families_match_gradient_accumulation"
)
_MOE_PP_FAMILIES = ("mixtral", "olmoe", "qwen2_moe", "ernie4_5_moe")
_MOE_CP_AUX = "tests/test_cp_router_aux_gloo.py::test_router_aux_loss_under_cp_matches_one_process"
_MOE_CP_AUX_FAMILY = (
    "tests/test_cp_router_aux_gloo.py::test_family_router_aux_loss_under_cp_matches_one_process"
)
_EP_CP = "tests/test_ep_x_cp_gloo.py::test_ep_x_cp_qwen3_moe_lora_matches_one_process"
_EP_CP_FAMILY = "tests/test_ep_x_cp_gloo.py::test_ep_x_cp_moe_family_lora_matches_one_process"
# Expert LoRA and 4-bit with the router loss and Unsloth's checkpoint; first match before the rows without either.
_EP_CP_TRAINER = (
    "tests/test_ep_x_cp_gloo.py::test_cp_trainer_with_checkpointing_matches_no_context_parallel"
)
_EP_CP_PACKED = "tests/test_ep_x_cp_gloo.py::test_ep_x_cp_with_packed_experts_matches_one_process"
_EP_CP_TRAINER_CASES = {"lora+experts": "16bit", "qlora": "4bit"}
_EP_CP_TRAINER_FAMILIES = {
    "qwen3_moe": "qwen3_moe_wide",
    "qwen4_exp": "qwen4_exp",
    "qwen4_moe": "qwen4_moe",
}
_MOE_CP_AUX_GC = (
    "lora+experts",
    "cp",
)  # the aux row that also ran Unsloth's (non-reentrant) checkpoint
_EP_FAMILY = "tests/test_ep_moe_families_gloo.py::test_ep_family_matches_one_process"
_INKLING2_EP = "tests/test_ep_inkling2_gloo.py::"
# Native DeepSeek-V4.1 (no router aux): cut where no group state crosses, engram tables on the owning stage.
_DSV41_PP = (
    "tests/test_parallel_deepseek_v41_gloo.py::test_deepseek_v41_parallel_matches_one_process"
)
# gpt-oss with router aux loss off: nothing crosses a stage, so pp2 matches one-process gradient accumulation.
_GPT_OSS_PP = (
    "tests/test_pp_moe_aux_off_gloo.py::"
    "test_pp2_uncarried_moe_with_aux_off_matches_gradient_accumulation"
)
_INKLING2_PP = "tests/test_pp_inkling2_gloo.py::test_pp2_inkling2_mini_matches_one_process"
_INKLING2_PP_ENGAGED = (
    "tests/test_pp_inkling2_gloo.py::test_pp2_inkling2_mini_cut_after_the_loop_matches_one_process"
)
_GPT_OSS_PP_CASES = {
    "lora": "gpt_oss_lora_logits_off_1f1b|gpt_oss_lora_logits_off_gpipe_gc",
    "lora+experts": "gpt_oss_lora_experts_logits_off_gpipe|gpt_oss_lora_experts_logits_off_1f1b_gc_reentrant",
}
_MOE_PP_MEMORY = {
    "deepseek_v41": ("none", "gc", "unsloth_offload"),
    "gpt_oss": ("none", "gc", "unsloth_offload"),
}
_MOE_PP_MM = (
    "tests/test_pp_mm_moe_aux_gloo.py::test_pp2_wrapper_moe_aux_matches_gradient_accumulation"
)
_MOE_PP_MM_CASES = {
    ("lora+experts", True): "lora_experts_coef0.01_1f1b",
    ("lora", True): "lora_coef1_gpipe",
    ("lora+experts", False): "lora_experts_aux_off_gpipe",
    ("lora", False): "lora_aux_off_1f1b",
}
# Block compile x pp evidence (GPU only): expert LoRA on, router aux loss off.
_MOE_PP_BLOCK_COMPILE = {
    ("qwen4_exp", "lora+experts", False): (
        "tests/test_pp_block_compile_qwen4exp_nccl.py::test_pp2_block_compiled_qwen4exp_matches_one_process"
        "[1f1b|gpipe]"
    ),
}
_PP4_MOE = "tests/test_pp_driver_moe_gloo.py::test_pp4_moe_with_checkpointing_matches_one_process"
_MOE_FOUR = "tests/test_moe_four_cards_*_gloo.py::test_three_or_four_cards_match_one_process"
_MOE_PP2 = "tests/test_pp_moe_checkpoint_gloo.py::test_pp2_moe_trainer_matches_one_process"
_MOE_CP2 = "tests/test_cp_moe_trainer_gloo.py::test_cp2_moe_trainer_matches_one_process"
_MOE_CP2_GC = (
    "tests/test_cp_moe_trainer_gloo.py::"
    "test_cp2_moe_with_unsloth_checkpointing_matches_one_process"
)
_MOE_PP2_COMPILED = (
    "tests/test_pp_moe_checkpoint_gloo.py::test_pp2_block_compiled_trainer_matches_one_process"
)
_MOE_PP2_CASES = {"lora": "lora_attention", "lora+experts": "lora_experts", "qlora": "qlora"}
_PP_FULL = (
    "tests/test_pp_full_finetuning_gloo.py::"
    "test_pp2_full_finetuning_matches_one_process_and_saves_one_model"
)
_MOE_PP2_MORE = "tests/test_pp_moe_families_gloo.py::test_pp2_moe_family_matches_one_process"
_MOE_PP2_MORE_FAMILIES = (
    "qwen3_5_moe",
    "qwen4_exp",
    "qwen4_moe",
    "gemma4",
    "nemochonk",
    "qwen3_next",
    "muse_spark",
)
_MOE_CP2_FAMILIES = ("qwen3_moe", *_MOE_PP_FAMILIES)
_MOE_PP2_FAMILIES = (*_MOE_CP2_FAMILIES, *_MOE_PP2_MORE_FAMILIES)
# Multimodal families are trained on text.
_EP_TP = "tests/test_ep_x_tp_gloo.py::test_matches_one_process"
_EP_TP_CASES = {
    "lora": "ep2_tp2-attention",
    "lora+experts": "ep2_tp2|ep2_tp2-checkpointing|ep2_dp4_tp2",
    "qlora": "ep2_tp2-4bit",
}
_EP_TP_WRAPPER = "tests/test_ep_x_tp_gloo.py::test_multimodal_families_match_one_process"
_EP_TP_WRAPPER_CASES = {"lora": "attention", "lora+experts": "experts", "qlora": "4bit"}
_EP_TP_FAMILIES = ("qwen3_moe", "gemma4", "qwen4_exp", "qwen4_moe")


def _ep_tp_proof(family, precision):
    if family == "qwen3_moe":
        return f"{_EP_TP}[{_EP_TP_CASES[precision]}]"
    return f"{_EP_TP_WRAPPER}[{family}-{_EP_TP_WRAPPER_CASES[precision]}]"


_EP_PP = "tests/test_ep_x_pp_gloo.py::test_matches_one_process"
_EP_PP_CASES = {
    "lora": ("ep2_pp2-attention", "dp2_pp2-attention"),
    "lora+experts": ("ep2_pp2|ep2_pp2-checkpointing|ep2_dp4_pp2", "dp2_pp2"),
    "qlora": ("ep2_pp2-4bit", "dp2_pp2-4bit"),
}
_EP_PP_WRAPPER = "tests/test_ep_x_pp_gloo.py::test_multimodal_families_match_one_process"
_EP_PP_WRAPPER_CASES = {"lora": "attention", "lora+experts": "experts", "qlora": "4bit"}
_EP_PP_FAMILIES = ("qwen3_moe", "gemma4", "qwen4_exp", "qwen4_moe")


_EP_PP_RL_TEST = "tests/test_ep_x_pp_rl_gloo.py::test_grpo_matches_one_process"
_EP_PP_DPO_TEST = "tests/test_ep_x_pp_rl_gloo.py::test_dpo_matches_one_process"
_EP_PP_RL = {
    "lora+experts": {f: f"{f}-float32" for f in ("qwen3_moe", "qwen4_moe", "gemma4")},
    "qlora": {f: f"{f}-4bit" for f in ("qwen3_moe", "qwen4_moe", "gemma4")},
}


def _ep_pp_proof(family, precision, split):
    if family == "qwen3_moe":
        return f"{_EP_PP}[{_EP_PP_CASES[precision][0 if split else 1]}]"
    layout = "ep2_pp2" if split else "dp2_pp2"
    return f"{_EP_PP_WRAPPER}[{family}-{_EP_PP_WRAPPER_CASES[precision]}-{layout}]"


_PP_DRIVER_MOE = (
    "tests/test_pp_driver_moe_gloo.py::"
    "test_pp2_moe_router_loss_of_preference_trainers_matches_one_process"
)
_KIMI_MOE = "tests/test_ulysses_kimi.py::test_kimi_moe_under_ulysses_matches_one_process"
_KIMI_EAGER = "eager: remote code, no compiled region"
_MINIMAX = "tests/test_ulysses_minimax_parity.py::test_minimax_model_matches_upstream"
_MINIMAX_EAGER = "eager: block compile not measured for this family"
_DEEPSEEK = "tests/test_ulysses_deepseek_reference.py::test_deepseek_cp_matches_fp64_reference"
_DEEPSEEK_EAGER = "eager: block compile not measured for this family"
_DEEPSEEK_CASES = {
    "deepseek_v2": {
        "full": "v2_cp2|v2_cp4|v2_dp2cp2|v2_cp2_eager_checkpoint",
        "lora": "v2_cp2_lora",
        "lora+experts": "v2_cp2_lora_experts",
    },
    "deepseek_v3": {
        "full": "v3_cp2|v3_cp4|v3_dp2cp2|v3_cp2_eager_checkpoint",
        "lora": "v3_cp2_lora",
        "lora+experts": "v3_cp2_lora_experts",
    },
    "deepseek_v32": {
        "full": "v32_cp2|v32_cp4_late_rank_empty|v32_dp2cp2|v32_cp2_sdpa_checkpoint",
        "lora": "v32_cp2_lora",
        "lora+experts": "v32_cp2_lora_experts",
    },
    "deepseek_v4": {
        "full": "v4_cp2|v4_cp4_late_rank_empty|v4_dp2cp2|v4_cp2_checkpoint",
        "lora": "v4_cp2_lora",
        "lora+experts": "v4_cp2_lora_experts",
    },
}
# Gemma 4: text-only Gemma4ForCausalLM, HF checkpointing only.
_GEMMA4 = "tests/test_ulysses_gemma4.py::test_gemma4_cp_matches_fp64_reference"
_GEMMA4_EAGER = "eager: block compile not measured for this family"
_GEMMA4_CASES = {
    "full": "moe_cp2|moe_cp2_window9_prompt_masked|moe_cp4|moe_dp2cp2|moe_cp2_eager_checkpoint",
    "lora": "moe_cp2_lora",
    "lora+experts": "moe_cp2_lora_experts|moe_cp2_lora_experts_eager_checkpoint",
}
# gpt-oss: eager only (no SDPA path honours the sinks); HF checkpointing only.
_GPT_OSS = "tests/test_ulysses_gpt_oss.py::test_gpt_oss_cp_matches_fp64_reference"
_GPT_OSS_EAGER = "eager: block compile not measured for this family"
_GPT_OSS_CASES = {
    "full": "cp2|cp2_window9_prompt_masked|cp4|dp2cp2|cp2_checkpoint|cp2_zoo_forward",
    "lora": "cp2_lora|cp4_lora",
    "lora+experts": "cp2_lora_experts|cp2_lora_experts_checkpoint|cp4_lora_experts|cp2_lora_experts_zoo_forward",
}
# Attention implementations a family's evidence ran (default: _MOE_COMMON's sdpa and eager).
_MOE_ATTENTION = {"deepseek_v4": ("eager",), "deepseek_v41": ("eager",), "gpt_oss": ("eager",)}
_MOE_TEXT_ONLY = {
    "gemma4": "multimodal Gemma 4 refuses under Ulysses (its vision attention is bidirectional); only the "
    "text-only Gemma4ForCausalLM ran",
}
# Families whose cp rows also ran Unsloth's checkpoint (path A and B); the others match HF checkpointing only.
_MOE_UNSLOTH_GC_FAMILIES = ("qwen3_moe",)
_TP_LAYOUTS = (
    "tests/test_tp_attention_layouts_gloo.py::test_attention_layouts_under_tp2_match_one_process"
)
# (family, precision, aux, mode) -> (parity, engagement, compile) for the rows a test proves.
_MOE_EVIDENCE = {
    ("qwen3_moe", "lora+experts", False, "ddp"): (_MOE_TEST + "[lora-ddp]",) * 2
    + ("eager: no compiled region",),
    ("qwen3_moe", "lora+experts", False, "fsdp2"): (_MOE_TEST + "[lora-fsdp2]",) * 2
    + ("eager: no compiled region",),
    # Block compile with LoRA experts under cp recompiles more than one process: eager only.
    ("qwen3_moe", "lora+experts", False, "cp"): (_MOE_TEST + "[lora-cp2]",) * 2
    + ("eager: block compile recompiles more than one process",),
    # Block compile under FSDP2 x cp recompiles more than one process: eager only.
    ("qwen3_moe", "lora+experts", False, "fsdp2_cp"): (_MOE_TEST + "[lora-fsdp2_cp2]",) * 2
    + ("eager: block compile recompiles more than one process",),
    ("qwen3_moe", "full", False, "fsdp2"): (_MOE_TEST + "[full-fsdp2]",) * 2
    + ("eager: no compiled region",),
    ("qwen3_moe", "full", False, "cp"): (_MOE_TEST + "[full-cp2]",) * 2
    + (_MOE_COMPILE + "[full]",),
    ("qwen3_moe", "lora+experts", True, "cp"): (
        _MOE_CP_AUX
        + "[lora-cp2|lora-cp2-right_pad|lora-cp2-empty_shard|lora-cp2-cp_pad|lora-dp2_cp2-right_pad]",
    )
    * 2
    + ("eager: no compiled region",),
    ("qwen3_moe", "lora+experts", True, "fsdp2_cp"): (_MOE_CP_AUX + "[lora-fsdp2_cp2]",) * 2
    + ("eager: no compiled region",),
    ("qwen3_moe", "full", True, "cp"): (_MOE_CP_AUX + "[full-cp2-right_pad]",) * 2
    + ("eager: no compiled region",),
    **{
        (family, precision, False, "tp"): (f"{_TP_LAYOUTS}[{group}-{precision}]",) * 2
        + ("eager: no compiled region",)
        for group, families in (
            ("sinks", ("gpt_oss",)),
            ("latent", ("deepseek_v2", "deepseek_v3", "deepseek_v32")),
            ("wide_norm", ("olmoe", "minimax_m2")),
        )
        for family in families
        for precision in ("lora", "full")
    },
    # PEFT's all-linear also adapts the fused experts, except in the families listed as "lora" here.
    **{
        (family, precision, True, "cp"): (f"{_MOE_CP_AUX_FAMILY}[{family}-{cases}]",) * 2
        + ("eager: no compiled region",)
        for family in CP_ROUTER_AUX_FAMILIES[1:]
        for precision, cases in (
            (
                "lora"
                if family in ("gpt_oss", "qwen3_5_moe", "qwen4_exp", "qwen4_moe")
                else "lora+experts",
                "lora-plain|lora-right_pad|lora-cp_pad",
            ),
            ("full", "full-plain"),
        )
    },
    ("qwen3_moe", "lora+experts", False, "ep_cp"): (
        _EP_CP + "[ep2_cp2|dp2_cp2-ep2_replicas|dp2_cp2-ep4]",
    )
    * 2
    + ("eager: no compiled region",),
    ("qwen3_moe", "lora+experts", True, "ep_cp"): (_EP_CP + "[ep2_cp2-router_aux]",) * 2
    + ("eager: no compiled region",),
    # PEFT's all-linear adapts gpt-oss's attention only (as in its cp cells).
    **{
        (family, precision, False, "ep_cp"): (_EP_CP_FAMILY + f"[{family}]",) * 2
        + ("eager: no compiled region",)
        for family, precision in (("olmoe", "lora+experts"), ("gpt_oss", "lora"))
    },
    ("qwen3_moe", "lora+experts", True, "ddp"): (_MOE_AUX_TEST,) * 2
    + ("eager: no compiled region",),
    ("qwen3_moe", "lora+experts", True, "fsdp2"): (_MOE_AUX_TEST,) * 2
    + ("eager: no compiled region",),
    # pp2 vs gradient accumulation over the same micro-batches in one process (losses, aux, every gradient).
    ("qwen3_moe", "lora+experts", True, "pp"): (
        _MOE_PP + "[lora_coef1_gpipe_mask|lora_coef0.01_1f1b_nomask]",
    )
    * 2
    + ("eager: no compiled region",),
    ("qwen3_moe", "lora+experts", False, "pp"): (_MOE_PP + "[lora_aux_off_1f1b_mask]",) * 2
    + ("eager: no compiled region",),
    **{
        (family, "lora+experts", aux, "pp"): (f"{_MOE_PP_FAMILY}[{case}-{family}]",) * 2
        + ("eager: no compiled region",)
        for family in _MOE_PP_FAMILIES
        for aux, case in ((True, "1f1b_lora_coef1"), (False, "gpipe_lora_aux_off"))
    },
    ("deepseek_v41", "lora", False, "pp"): (
        _DSV41_PP + "[pp2_gpipe|pp2_1f1b|pp4_gpipe_mb4|pp2_gpipe_mb4_gc|pp2_1f1b_gc]",
    )
    * 2
    + ("eager: no compiled region",),
    ("deepseek_v41", "lora+experts", False, "pp"): (
        _DSV41_PP + "[pp2_gpipe_experts|pp2_1f1b_experts_gc]",
    )
    * 2
    + ("eager: no compiled region",),
    **{
        (family, precision, aux, "pp"): (f"{_MOE_PP_MM}[{family}_{case}]",) * 2
        + ("eager: no compiled region",)
        for family in ("qwen3_5_moe", "qwen4_exp", "qwen4_moe")
        for (precision, aux), case in _MOE_PP_MM_CASES.items()
    },
    # Gemma 4 26B-style MoE has no router auxiliary loss: pp2 text-only vs one process (losses, every gradient).
    ("gemma4", "lora", False, "pp"): (
        "tests/test_pp_vlm_text_only_gloo.py::test_pp2_text_only_matches_one_process[gemma4_moe]",
    )
    * 2
    + ("eager: no compiled region",),
    ("kimi_linear", "full", False, "cp"): (_KIMI_MOE + "[full-sdpa-cp2|full-eager-gc-dp2xcp2]",) * 2
    + (_KIMI_EAGER,),
    ("kimi_linear", "lora", False, "cp"): (_KIMI_MOE + "[lora-eager-gc-cp2]",) * 2 + (_KIMI_EAGER,),
    ("kimi_linear", "lora+experts", False, "cp"): (
        _KIMI_MOE + "[lora_experts-sdpa-gc-cp2|lora_experts-eager-cp2]",
    )
    * 2
    + (_KIMI_EAGER,),
    ("minimax", "full", False, "cp"): (
        _MINIMAX + "[m1_cp2|m1_cp4|m1_dp2_cp2|m1_cp2_eager_checkpoint]",
    )
    * 2
    + (_MINIMAX_EAGER,),
    ("minimax", "lora", False, "cp"): (
        _MINIMAX + "[m1_cp2_lora|m1_cp2_lora_checkpoint|m1_cp2_lora_eager]",
    )
    * 2
    + (_MINIMAX_EAGER,),
    ("minimax", "lora+experts", False, "cp"): (
        _MINIMAX + "[m1_cp2_lora_experts|m1_dp2_cp2_lora_experts_eager_checkpoint]",
    )
    * 2
    + (_MINIMAX_EAGER,),
    ("minimax_m2", "full", False, "cp"): (
        _MINIMAX + "[m2_cp2|m2_cp4_gqa|m2_dp2_cp2|m2_cp2_eager_checkpoint]",
    )
    * 2
    + (_MINIMAX_EAGER,),
    ("minimax_m2", "lora", False, "cp"): (
        _MINIMAX + "[m2_cp2_lora|m2_cp2_lora_reentrant|m2_cp2_lora_eager]",
    )
    * 2
    + (_MINIMAX_EAGER,),
    ("minimax_m2", "lora+experts", False, "cp"): (
        _MINIMAX + "[m2_cp2_lora_experts|m2_dp2_cp2_lora_experts_eager_checkpoint]",
    )
    * 2
    + (_MINIMAX_EAGER,),
    **{
        (family, precision, False, "cp"): (f"{_DEEPSEEK}[{ids}]",) * 2 + (_DEEPSEEK_EAGER,)
        for family, cases in _DEEPSEEK_CASES.items()
        for precision, ids in cases.items()
    },
    **{
        ("gemma4", precision, False, "cp"): (f"{_GEMMA4}[{ids}]",) * 2 + (_GEMMA4_EAGER,)
        for precision, ids in _GEMMA4_CASES.items()
    },
    **{
        ("gpt_oss", precision, False, "cp"): (f"{_GPT_OSS}[{ids}]",) * 2 + (_GPT_OSS_EAGER,)
        for precision, ids in _GPT_OSS_CASES.items()
    },
    **{
        ("gpt_oss", precision, False, "pp"): (f"{_GPT_OSS_PP}[{ids}]",) * 2
        + ("eager: no compiled region",)
        for precision, ids in _GPT_OSS_PP_CASES.items()
    },
    # QLoRA: 4-bit experts stay inside the layers; measured on 2x T4, router_aux_loss_coef = 0.0.
    ("gpt_oss", "qlora", False, "pp"): (
        f"{_GPT_OSS_PP}[{_GPT_OSS_PP_CASES['lora']}] + 2x T4 gpt-oss-20b bnb-4bit pp2 vs one-process split",
    )
    * 2
    + ("eager: no compiled region",),
    **{
        (family, "lora+experts", False, "ep"): (_EP_FAMILY + f"[{family}]",) * 2
        + ("eager: no compiled region",)
        for family in (
            "qwen3_moe",
            "olmoe",
            "glm4_moe",
            "gpt_oss",
            "llama4",
            "qwen3_vl_moe",
            "gemma4",
            "qwen4_moe",
            "qwen4_exp",
            "qwen3_5_moe",
            "qwen3_next",
            "qwen2_moe",
            "mixtral",
            "deepseek_v3",
        )  # fmt: skip
    },
    ("nemochonk", "lora+experts", False, "ep"): (
        "tests/test_ep_nemochonk_gloo.py::test_ep_nemochonk_matches_one_process",
    )
    * 2
    + ("eager: no compiled region",),
    ("qwen3_moe", "lora+experts", False, "ep_fsdp2"): (
        "tests/test_ep_x_fsdp2_gloo.py::test_matches_one_process",
    )
    * 2
    + ("eager: no compiled region",),
    ("gpt_oss", "qlora", False, "ep"): (
        "tests/test_ep_expert_lists_gloo.py::test_ep_gpt_oss_linear_lists_match_one_process"
        " + 2x T4 gpt-oss-20b bnb-4bit ep2 vs one T4",
    )
    * 2
    + ("eager: no compiled region",),
}


# Cells table only; a real model is read by structure (_direct_params, _tp_blocker, _ep_blocker).
# From tp_native.expert_shard_problem on transformers 5.24.
_EP_BLOCKED_FAMILIES = {
    "jetmoe": "its experts forward takes (layer_input,), not (hidden_states, top_k_index, top_k_weights)",
    "longcat_flash": "zero / identity experts: the experts module has no integer num_experts",
}
# load_in_4bit per-expert lists shard only with equal experts per rank; released checkpoint expert counts.
_EP_EVEN_4BIT_FAMILIES = {"gpt_oss": (32, 128)}


def _family_ep_blocker(
    family,
    load_in_4bit = False,
    ep = None,
    experts = None,
) -> str:
    counts = _EP_EVEN_4BIT_FAMILIES.get(family) if load_in_4bit else None
    if counts and isinstance(experts, int) and experts > 0:
        counts = (experts,)  # the checkpoint's own count when the caller read its config
    if counts and isinstance(ep, int) and ep > 1:
        uneven = [E for E in counts if E % ep]
        if uneven:
            return (
                f"per-expert Linear lists (load_in_4bit {family}) need the experts to split evenly over the ranks: "
                f"{uneven[0]} experts over {ep}"
            )
    return _EP_BLOCKED_FAMILIES.get(family, "")


def _moe_note(family, precision, aux, mode):
    if mode == "ep_cp":
        if family in _EP_BLOCKED_FAMILIES:
            return f"refused by the ep x model rule (models/tp_native.py: {_EP_BLOCKED_FAMILIES[family]})"
        return "expert parallel x Ulysses context parallel runs; no gloo parity run covers this cell yet"
    if mode == "ep_fsdp2":
        blocker = _family_ep_blocker(family, precision == "qlora")
        if blocker:
            return f"refused by the ep x model rule (models/tp_native.py: {blocker})"
        return (
            "expert parallel with FSDP2 for the rest runs; no gloo parity run covers this cell yet"
        )
    if mode == "ep":
        blocker = _family_ep_blocker(family, precision == "qlora")
        if blocker:
            return f"refused by the ep x model rule (models/tp_native.py: {blocker})"
        return "expert parallel runs (models/ep_native.py); no gloo parity run covers this cell yet"
    if mode == "tp":
        return "tensor parallel MoE runs (models/tp_native.py, its own gloo tests); no registry parity row yet"
    if aux and mode in ("cp", "fsdp2_cp"):
        if family in CP_ROUTER_AUX_FAMILIES:
            return "no gloo parity run for this precision with the router aux loss on under cp yet"
        return (
            "refused by the MoE x pp / cp rule: cp forms the router aux loss from summed statistics only for "
            + ", ".join(CP_ROUTER_AUX_FAMILIES)
        )
    if mode == "pp":
        if family == "gpt_oss" and aux:
            return (
                "pipeline parallel trains gpt-oss with its router auxiliary loss off only (router_aux_loss_coef = "
                "0.0 in SFTConfig; TRL >= 1.x otherwise turns it on): the loss is not carried between stages"
            )
        if family not in (
            "qwen3_moe",
            "deepseek_v41",
            "gpt_oss",
            *_MOE_PP_FAMILIES,
            *_MOE_PP2_MORE_FAMILIES,
        ):
            if not aux:
                return (
                    "with the router auxiliary loss off the split has nothing to carry, but no gloo parity run "
                    "covers this family under pipeline parallel yet"
                )
            return (
                "pipeline parallel carries the router auxiliary loss for Qwen3-MoE, Qwen3.5-MoE, Qwen3-Next, Qwen4Exp, "
                "Qwen4-MoE, Mixtral, OLMoE, Qwen2-MoE and Ernie 4.5 MoE only (refused at the split)"
            )
        if precision == "full":
            return (
                "no full finetuning run over pipeline stages for this family yet (Qwen3-MoE only)"
            )
    if mode == "pp" and family in _MOE_PP2_FAMILIES:
        if family in _CP_MOE_FAMILIES:
            return f"proven over up to four stages only ({_MOE_FOUR}); more stages have not run"
        if family in _MOE_PP2_MORE_FAMILIES:
            return f"proven over two stages only ({_MOE_PP2_MORE}); more stages have not run"
        if precision == "qlora":
            return f"proven over two stages only ({_MOE_PP2}); more stages have not run"
        return f"proven over two and four stages only ({_MOE_PP2}, {_PP4_MOE})"
    if precision == "qlora":
        return "4-bit experts need bitsandbytes on a GPU (only DDP measured so far; L4 / G4 via notebook_cloud_run.py)"
    if family != "qwen3_moe":
        return "no tiny-checkpoint gloo run for this family yet"
    return "not run yet"


def _eager_and_compiled(name, match, proof):
    compiled = {**match, "compile": ("block",)}
    return [
        Cell(name, match, proof, proof, "eager: no compiled region"),
        Cell(
            name + ", block compile",
            compiled,
            *[proof] * 3,
            min_torch = BLOCK_COMPILE_TORCH,
            long_runs = True,
        ),
    ]


def _ep_pp_rl_cells(name, two, trainer, proof):
    match = {**two, "ep": (2,), "dp": (2,), "trainer": (trainer,)}
    return _eager_and_compiled(name, match, proof)


def _ep_pp_cells(name, match, family, precision, aux):
    if precision not in _EP_PP_CASES or family not in _EP_PP_FAMILIES:
        return []
    two = {
        **match,
        "pp": (2,),
        "dp": (2, 4),
        "memory": (*_WITH_UNSLOTH_GC, "unsloth_gc"),
        "block_swap": (False,),
    }
    out = []
    for ep in (_ONE, (2, 4)):
        proof = _ep_pp_proof(family, precision, ep != _ONE)
        where = ", two stages" + (", replicas" if ep == _ONE else ", ep")
        out += _eager_and_compiled(name + where, {**two, "ep": ep}, proof)
    if family in _EP_PP_RL.get(precision, {}) and not aux:
        proof = f"{_EP_PP_RL_TEST}[{_EP_PP_RL[precision][family]}]"
        out += _ep_pp_rl_cells(name + ", two stages, ep, GRPO", two, "grpo", proof)
    if family == "qwen3_moe" and precision == "lora+experts":
        proof = f"{_EP_PP_DPO_TEST}[{'router-loss' if aux else 'no-router-loss'}]"
        out += _ep_pp_rl_cells(name + ", two stages, ep, DPO", two, "dpo", proof)
    return out


def _ep_cp_cells(name, match, family, precision, aux, mode):
    if precision not in _EP_CP_TRAINER_CASES or family not in _EP_CP_TRAINER_FAMILIES:
        return []
    if mode == "cp" and (precision != "qlora" or family == "qwen3_moe"):
        return []  # _MOE_CP2 and _MOE_CP_AUX_FAMILY
    case = f"{_EP_CP_TRAINER_FAMILIES[family]}-{_EP_CP_TRAINER_CASES[precision]}"
    layouts = ("cp2",) if mode == "cp" else ("ep2_cp2", "dp2_cp2-ep2_replicas")
    proof = f"{_EP_CP_TRAINER}[{'|'.join(f'{case}-{layout}' for layout in layouts)}]"
    two = {
        **match,
        "ep": _ONE if mode == "cp" else (2,),
        "cp": (2,),
        "dp": _ONE if mode == "cp" else (1, 2),
        "cp_backend": ("ulysses",),
        "memory": (*_WITH_UNSLOTH_GC, "unsloth_gc"),
        "block_swap": (False,),
    }
    note = ""
    if precision == "qlora" and mode == "ep_cp" and family == "qwen3_moe":
        note = f"experts stored in FP8 or NVFP4: {_EP_CP_PACKED}"
    return [Cell(name + ", two ranks", two, proof, proof, "eager: no compiled region", note = note)]


def _moe_cells():
    cells = []
    for family in MOE_FAMILIES:
        for precision, pmatch in _MOE_PRECISION.items():
            for aux in (False, True):
                for mode, mmatch in _MOE_MODES.items():
                    evidence = _MOE_EVIDENCE.get((family, precision, aux, mode))
                    match = {
                        **_MOE_COMMON,
                        **pmatch,
                        **mmatch,
                        "family": (family,),
                        "router_aux_loss": (aux,),
                        "compile": ("eager",),
                    }
                    name = f"MoE {family} x {precision} x aux {'on' if aux else 'off'} x {mode}"
                    more = family in _MOE_PP2_MORE_FAMILIES
                    # Gemma 4, NemoChonk and Muse Spark have no router loss to turn on.
                    no_aux = more and aux and not family.startswith("qwen")
                    if (
                        mode == "pp"
                        and precision != "full"
                        and family in _MOE_PP2_FAMILIES
                        and not no_aux
                    ):
                        # First match wins: before the row of any stage count, which ran without checkpointing.
                        two = {
                            **match,
                            "pp": (2,),
                            "memory": (*_WITH_UNSLOTH_GC, "unsloth_gc"),
                            "block_swap": (False,),
                            # NemoChonk lays packed documents out as rows inside a stage: refused.
                            "packing": (False,) if family == "nemochonk" else (False, True),
                        }
                        case = f"[{family}-{_MOE_PP2_CASES[precision]}]"
                        default_run = (
                            ""
                            if more
                            else "default run on two GPUs: tests/test_pp_moe_defaults_nccl.py"
                        )
                        on_gpus = _MOE_PP_BLOCK_COMPILE.get((family, precision, aux))
                        # (name, match, run, run with block compile, note)
                        rows = [
                            (
                                "two stages, checkpointing",
                                two,
                                (_MOE_PP2_MORE if more else _MOE_PP2) + case,
                                (_MOE_PP2_MORE if more else _MOE_PP2_COMPILED) + case,
                                default_run,
                            )
                        ]
                        if precision != "qlora" and not more:
                            four = {**two, "pp": (4,), "packing": (False,)}  # only padded rows ran
                            rl = {"trainer": ("dpo", "grpo", "other_rl")}
                            one_moe = (
                                "KTO and GRPO: Qwen3-MoE only (tests/test_pp_driver_{,moe_}gloo.py)"
                            )
                            rows += [
                                (
                                    "two stages, preference and RL trainers",
                                    {**two, **rl},
                                    f"{_PP_DRIVER_MOE}[dpo-{family}]",
                                    f"{_PP_DRIVER_MOE}[dpo-{family}]",
                                    one_moe,
                                ),
                                (
                                    "four stages, checkpointing",
                                    four,
                                    f"{_PP4_MOE}[{family}-sft]",
                                    f"{_PP4_MOE}[{family}-sft]",
                                    "",
                                ),
                                (
                                    "four stages, preference and RL trainers",
                                    {**four, **rl},
                                    f"{_PP4_MOE}[{family}-dpo]",
                                    f"{_PP4_MOE}[{family}-dpo]",
                                    one_moe,
                                ),
                            ]
                        for label, here, run, compiled, note in rows:
                            cells.append(
                                Cell(
                                    f"{name}, {label}",
                                    here,
                                    run,
                                    run,
                                    "eager: no compiled region",
                                    note = note,
                                )
                            )
                            for packing in here["packing"]:
                                cells.append(
                                    Cell(
                                        f"{name}, {label}, block compile"
                                        + (", packed rows" if packing else ""),
                                        {**here, "compile": ("block",), "packing": (packing,)},
                                        compiled,
                                        compiled,
                                        "; ".join(filter(None, (on_gpus, compiled))),
                                        note = note,
                                        min_torch = BLOCK_COMPILE_TORCH,
                                        long_runs = packing
                                        or here is not two,  # padded SFT always compiled
                                    )
                                )
                    if mode == "pp":
                        cells += _ep_pp_cells(name, match, family, precision, aux)
                    if mode in ("cp", "ep_cp"):
                        cells += _ep_cp_cells(name, match, family, precision, aux, mode)
                    if mode == "pp" and precision == "full" and family == "qwen3_moe" and not aux:
                        cells.append(
                            Cell(
                                name + ", two stages",
                                {**match, "pp": (2,), "block_swap": (False,)},
                                f"{_PP_FULL}[qwen3_moe-sft]",
                                f"{_PP_FULL}[qwen3_moe-sft]",
                                "eager: no compiled region",
                            )
                        )
                    if (
                        mode == "cp"
                        and precision != "full"
                        and family in _MOE_CP2_FAMILIES
                        and not (aux and family not in CP_ROUTER_AUX_FAMILIES)
                    ):
                        two = {
                            **match,
                            "cp": (2,),
                            "dp": (1,),
                            "cp_backend": ("ulysses",),
                            "memory": (*_WITH_UNSLOTH_GC, "unsloth_gc"),
                            "block_swap": (False,),
                        }
                        for how in ("eager", "block"):
                            proof = f"{_MOE_CP2}[{family}-{_MOE_PP2_CASES[precision]}-{how}]"
                            cells.append(
                                Cell(
                                    f"{name}, two ranks, {how}",
                                    {**two, "compile": (how,)},
                                    proof,
                                    proof,
                                    proof if how == "block" else "eager: no compiled region",
                                    note = f"Unsloth's checkpoint: {_MOE_CP2_GC}[{family}]",
                                    min_torch = BLOCK_COMPILE_TORCH if how == "block" else None,
                                )
                            )
                    if mode == "tp" and precision in _EP_TP_CASES and family in _EP_TP_FAMILIES:
                        proof = _ep_tp_proof(family, precision)
                        cells.append(
                            Cell(
                                name + ", two ranks, ep",
                                {
                                    **match,
                                    "tp": (2,),
                                    "dp": (2, 4),
                                    "ep": (2, 4),
                                    "pp": _ONE,
                                    "cp": _ONE,
                                    "fsdp2": (False,),
                                    "memory": (*_WITH_UNSLOTH_GC, "unsloth_gc"),
                                    "block_swap": (False,),
                                },
                                proof,
                                proof,
                                "eager: no compiled region",
                            )
                        )
                    if evidence:
                        if family in _MOE_ATTENTION:
                            match = {**match, "attention": _MOE_ATTENTION[family]}
                        # Pipeline parallel trains a multimodal checkpoint on text (PPConfig.text_only): its evidence ran on one.
                        text_only = family in _MOE_TEXT_ONLY and mode != "pp"
                        if text_only:
                            match = {**match, "multimodal": (False,)}
                        note = compiled_note = ""
                        if mode in ("cp", "fsdp2_cp") and aux:
                            # With the aux loss under cp, only one qwen3_moe row ran with checkpointing (Unsloth's).
                            gc = family == "qwen3_moe" and (precision, mode) == _MOE_CP_AUX_GC
                            match = {
                                **match,
                                "memory": ("none", "unsloth_offload") if gc else ("none",),
                            }
                            if gc:
                                note = (
                                    _MOE_CP_AUX
                                    + "[lora-cp2-unsloth_nonre_gc] (Unsloth checkpoints MoE models "
                                    "with the aux loss on non-reentrantly; reentrant checkpointing is refused at "
                                    "the first forward)"
                                )
                        elif mode in ("cp", "fsdp2_cp") and family in _MOE_UNSLOTH_GC_FAMILIES:
                            match = {**match, "memory": _WITH_UNSLOTH_GC}
                            case = f"{precision.split('+')[0]}-{mode}2"  # lora-cp2, lora-fsdp2_cp2, full-cp2
                            note = (
                                _UNSLOTH_GC + _MOE_CP_GC + f"[{case}-unsloth|{case}-unsloth_nonre]"
                            )
                            compiled_note = _UNSLOTH_GC + _MOE_CP_GC_COMPILE
                        if mode in ("pp", "tp"):
                            # No evidence run swapped layers; block swap x tp / pp is its own cell.
                            match = {**match, "block_swap": (False,)}
                        if mode == "pp" and family in _MOE_PP_MEMORY:
                            match = {**match, "memory": _MOE_PP_MEMORY[family]}
                        cells.append(Cell(name, match, *evidence, note = note))
                        if text_only:
                            cells.append(
                                Cell(
                                    name + ", multimodal",
                                    {**match, "multimodal": (True,)},
                                    None,
                                    None,
                                    None,
                                    note = _MOE_TEXT_ONLY[family],
                                )
                            )
                        if mode in ("cp", "fsdp2_cp") and family not in _MOE_UNSLOTH_GC_FAMILIES:
                            cells.append(
                                Cell(
                                    name + ", Unsloth checkpoint",
                                    {**match, "memory": ("unsloth_offload",)},
                                    None,
                                    None,
                                    None,
                                    note = "only HF gradient checkpointing ran under cp for this family; "
                                    "use_gradient_checkpointing = True (not 'unsloth') runs the measured cell",
                                )
                            )
                        if not evidence[2].startswith("eager:"):
                            cells.append(
                                Cell(
                                    name + ", block compile",
                                    {**match, "compile": ("block",)},
                                    *evidence,
                                    note = compiled_note,
                                    min_torch = BLOCK_COMPILE_TORCH,
                                )
                            )
                    else:
                        if match["memory"] == _MOE_COMMON["memory"]:
                            match = {**match, "memory": _MOE_UNVERIFIED_MEMORY}
                        elif mode == "pp" and family in _MOE_PP_MEMORY:
                            match = {**match, "memory": _MOE_PP_MEMORY[family]}
                        cells.append(
                            Cell(
                                name,
                                match,
                                None,
                                None,
                                None,
                                note = _moe_note(family, precision, aux, mode),
                            )
                        )
    return tuple(cells)


class _AboveOne:
    """Any size above 1: parallel_env accepts any positive size, so (2, 4, 8) would miss 3 or 16."""

    def __contains__(self, size):
        return isinstance(size, int) and size > 1

    def __iter__(self):
        return iter(("2+",))


# These gloo runs set UNSLOTH_PP_SIZE / UNSLOTH_TP_SIZE / UNSLOTH_FSDP2 in the environment.
_LEGACY = {
    "trainer": ("trainer",),
    "family": ("llama",),
    "hybrid": (False,),
    "multimodal": (False,),
    "windowed": (False,),
    "mode": ("lora",),
    "packing": (False,),
    "cp": _ONE,
    "attention": ("eager",),
    "compile": ("eager",),
    "memory": ("none",),
    "kernels": (False,),
    "loss": ("standard",),
    "vllm": (False,),
    "moe": (False,),
    "tiled": (False,),
    "block_swap": (False,),
}
_PP_ENV = "tests/test_pp_env_gloo.py::"
_PP_PARITY = _PP_ENV + "test_pp_env_trainer_matches_one_process"
_PP_ENGAGED = "tests/test_pp_env_engagement_gloo.py::test_pp_env_composed_axis_engages"
_PP_API = "tests/test_pp_fsdp2_gloo.py::"
_TP_ENV = "tests/test_tp_env_gloo.py::"
_TP_PARITY = _TP_ENV + "test_env_tp2_x_dp2_trainer_matches_one_process"
_TP_RESUME = "tests/test_tp_env_resume_gloo.py::test_env_tp_checkpoint_resume_equals_uninterrupted"
_LEGACY_EAGER = "eager: no compiled region"
_LEGACY_NOTE = (
    "not measured here: SFTTrainer / TRL trainers, other families, QLoRA, sdpa / flash attention, gradient "
    "checkpointing, block compile, Unsloth's fast kernels, sizes above 2"
)
_PP_ONLY = {"pp": (2,), "pp_schedule": ("1f1b",)}
_CP_PP = _GLOO + "test_cp_x_pp_matches_one_process"
_CP_PP_ENGAGED = (
    " (each stage's attention exchanged heads for tokens, stage 0 embedded seq / cp tokens)"
)
_CP_PP_MATCH = {
    **_LEGACY,
    "trainer": ("sft", "trainer"),
    "family": ("llama", "qwen3", "gemma3", "qwen3_5", "gemma4", "gemma4_unified", "muse_glimmer"),
    "hybrid": (False, True),
    "multimodal": (False, True),
    "windowed": (False, True),
    "attention": ("sdpa", "eager"),
    "packing": (False, True),
    "memory": (*_WITH_UNSLOTH_GC, "unsloth_gc"),
    "mode": ("lora", "qlora", "full"),
    "pp": (2,),
    "pp_schedule": ("1f1b", "gpipe", None),
    "cp": (2,),
    "cp_backend": ("ulysses", None),
    "fsdp2": (False,),
    "kernels": (False, True),
    "loss": ("standard", "fused_ce"),
}
_CP_PP_BLOCK = _GLOO + "test_cp_x_pp_block_compile_matches_one_process"
_CP_PP_MOE = "tests/test_cp_pp_gloo.py::test_cp_x_pp_moe_matches_one_process"
_CP_PP_RL = "tests/test_cp_pp_gloo.py::test_cp_x_pp_"
_CP_PP_MODES = _CP_PP_RL + "training_modes_match_one_process"
_CP_PP_CUDA = "tests/test_cp_tp_cuda.py::test_cp_x_pp_trainers_with_default_settings_match_one_gpu"
_CP_PP_RL_MATCH = {
    **_CP_PP_MATCH,
    "trainer": ("dpo", "grpo", "other_rl"),
    "loss": ("standard", "fused_rl", "fused_ce"),
    "dp": (1, 2),
    "tp": (1, 2),
}
_CP_PP_MOE_MODES = _CP_PP_RL + "moe_training_modes_match_one_process"
_CP_PP_MOE_MATCH = {
    **_CP_PP_MATCH,
    "trainer": ("sft", "trainer", "dpo", "grpo"),
    "family": (
        "qwen3_moe",
        "mixtral",
        "olmoe",
        "qwen2_moe",
        "ernie4_5_moe",
        "qwen3_5_moe",
        "qwen4_exp",
        "qwen4_moe",
        "gemma4",
    ),
    "mode": ("lora", "lora+experts", "qlora", "full"),
    "loss": ("standard", "fused_rl"),
    "moe": (True,),
    "router_aux_loss": (False, True),
    "dp": _ONE,
    "tp": _ONE,
}
_LEGACY_CELLS = (
    *(
        Cell(
            f"pp x cp Ulysses on MoE models, {name}",
            {**_CP_PP_MOE_MATCH, "compile": (compile_,)},
            parity = _CP_PP_MOE + f"; {_CP_PP_MOE_MODES}[*-{compile_}]",
            engagement = _CP_PP_MOE + _CP_PP_ENGAGED,
            compile = compiled,
            min_torch = torch_,
        )
        for name, compile_, compiled, torch_ in (
            ("eager", "eager", _LEGACY_EAGER, None),
            (
                "Unsloth block compile",
                "block",
                _CP_PP_MOE_MODES + "[*-block] (every stage compiled its layers)",
                BLOCK_COMPILE_TORCH,
            ),
        )
    ),
    Cell(
        "pp x cp Ulysses, with dp (DDP), Unsloth block compile",
        {**_CP_PP_MATCH, "compile": ("block",), "dp": (1, 2), "tp": _ONE},
        parity = _CP_PP_BLOCK + "; " + _CP_PP_CUDA + "[sft*] (fused kernels, packed rows)",
        engagement = _CP_PP_BLOCK + " (compiled classes and graphs counted on every stage)",
        compile = _CP_PP_BLOCK + " (graph breaks / recompiles <= one process)",
        min_torch = BLOCK_COMPILE_TORCH,
    ),
    Cell(
        "pp x cp Ulysses for preference trainers and GRPO, eager",
        {**_CP_PP_RL_MATCH, "compile": ("eager",)},
        parity = _CP_PP_RL
        + "preference_trainers_match_one_process, "
        + _CP_PP_RL
        + "grpo_matches_one_process, "
        + _CP_PP_MODES
        + "[*-eager]",
        engagement = _CP_PP_RL + "preference_trainers_match_one_process" + _CP_PP_ENGAGED,
        compile = _LEGACY_EAGER,
    ),
    Cell(
        "pp x cp Ulysses for preference trainers and GRPO, Unsloth block compile",
        {**_CP_PP_RL_MATCH, "compile": ("block",), "tp": _ONE},
        parity = _CP_PP_MODES + "[*-block]; " + _CP_PP_CUDA + "[dpo*|grpo*] (fused kernels)",
        engagement = _CP_PP_MODES + "[*-block] (every stage compiled its layers)",
        compile = _CP_PP_BLOCK + " (graph breaks / recompiles <= one process)",
        min_torch = BLOCK_COMPILE_TORCH,
    ),
    Cell(
        "pp x cp Ulysses, with dp (DDP) or tp, eager",
        {**_CP_PP_MATCH, "dp": (1, 2), "tp": (1, 2)},
        parity = _CP_PP,
        engagement = _CP_PP + _CP_PP_ENGAGED,
        compile = _LEGACY_EAGER,
        note = "packed and padding-free rows: "
        + _GLOO
        + "test_cp_x_pp_runs_match_one_process; evaluation: test_cp_x_pp_evaluation_matches_one_process",
    ),
    Cell(
        "pp x tp (one stage per rank), eager",
        {**_LEGACY, **_PP_ONLY, "dp": _ONE, "tp": (2,), "fsdp2": (False,)},
        parity = _PP_PARITY + "[pp2_x_tp2]",
        engagement = _PP_ENGAGED
        + "[pp2_x_tp2] (stage 1 runs on stage 0's rows, tp DTensor shards on each stage); "
        + _PP_ENV
        + "test_pp_env_tensor_peers_train_on_one_batch",
        compile = _LEGACY_EAGER,
        note = _LEGACY_NOTE
        + "; direct API (gpipe, llama / qwen3 / gemma3): "
        + _PP_API
        + "test_pp2_x_tp2_matches_one_process",
    ),
    Cell(
        "pp x dp (DDP), eager",
        {**_LEGACY, **_PP_ONLY, "dp": (2,), "tp": _ONE, "fsdp2": (False,)},
        parity = _PP_PARITY + "[pp2_x_ddp2]",
        engagement = _PP_ENGAGED
        + "[pp2_x_ddp2] (stage 1 runs on stage 0's rows, dp replicas on different rows)",
        compile = _LEGACY_EAGER,
        note = _LEGACY_NOTE
        + "; resume: "
        + _PP_ENV
        + "test_pp_env_checkpoint_resume_equals_uninterrupted[pp2_x_ddp2]",
    ),
    Cell(
        "pp x dp (native FSDP2), eager",
        {**_LEGACY, **_PP_ONLY, "dp": (2,), "tp": _ONE, "fsdp2": (True,)},
        parity = _PP_PARITY + "[pp2_x_fsdp2_dp2]",
        engagement = _PP_ENGAGED
        + "[pp2_x_fsdp2_dp2] (stage 1 runs on stage 0's rows, FSDP2 shards over dp, replicas on different rows)",
        compile = _LEGACY_EAGER,
        note = _LEGACY_NOTE
        + "; direct API (gpipe / 1f1b, llama / qwen3 / gemma3): "
        + _PP_API
        + "test_pp2_x_fsdp2_dp2_matches_one_process",
    ),
    Cell(
        "dp x tp (DDP), eager",
        {**_LEGACY, "pp": _ONE, "dp": (2,), "tp": (2,), "fsdp2": (False,)},
        parity = _TP_PARITY + "[ddp_dp2]",
        engagement = _TP_PARITY
        + "[ddp_dp2] (tp sharded, the DDP mesh averages over dp, tp peers on the same rows, dp replicas "
        "on different ones)",
        compile = _LEGACY_EAGER,
        note = _LEGACY_NOTE + "; resume: " + _TP_RESUME + "[tp2_ddp_dp2]",
    ),
    Cell(
        "dp (native FSDP2) x tp, eager",
        {**_LEGACY, "pp": _ONE, "dp": (2,), "tp": (2,), "fsdp2": (True,)},
        parity = _TP_PARITY + "[fsdp2_dp2]",
        engagement = _TP_PARITY
        + "[fsdp2_dp2] (tp sharded, native FSDP2 over dp, tp peers on the same rows, dp replicas on "
        "different ones)",
        compile = _LEGACY_EAGER,
        note = _LEGACY_NOTE + "; resume: " + _TP_RESUME + "[tp2_fsdp2_dp2]",
    ),
)
# The swapper only moves weights, so a layout's own cell plus this one covers the two together.
_SWAP_TEST = "tests/test_layout_offload_nccl.py::test_offload_layers_matches_one_card"
SWAP_AXES = {
    "dp": _SWAP_TEST + "[dp]",
    "cp": _SWAP_TEST + "[cp]",
    "tp": _SWAP_TEST + "[tp]",
    "pp": _SWAP_TEST + "[pp]",
    "ep": _SWAP_TEST + "[ep]",
    "fsdp2": _SWAP_TEST + "[fsdp2]",
}
# First match wins, so these come before the per-family rows.
_CP_MOE_DEFAULTS = (
    "tests/test_cp_tp_rl_*_gloo.py::"
    "test_context_parallel_on_vision_language_and_moe_models_matches_one_process"
)
_CP_MOE_ROUTER_LOSS = ("qwen3_moe", "qwen3_5_moe", "qwen4_moe", "qwen4_exp")
_CP_MOE_FAMILIES = (*_CP_MOE_ROUTER_LOSS, "gemma4", "nemochonk", "deepseek_v41")
_CP_MOE_CELLS = tuple(
    Cell(
        f"cp on MoE models, {'4-bit, ' if mode == 'qlora' else ''}{'/'.join(trainers)}{', packed rows' if packed else ''}"
        f"{', router loss' if aux else ''}, {compiled}",
        {
            **_MOE_COMMON,
            "trainer": trainers,
            "family": families,
            "multimodal": (False, True),
            # A frozen int8 / fp8 base changes the Linear layers only: exchange and experts are those of 16 bit.
            "mode": ("lora", "fp8") if mode == "lora" else (mode,),
            "fp8_full": (False,),
            "expert_lora": (False, True),
            "router_aux_loss": (aux,),
            "memory": _WITH_UNSLOTH_GC,
            "loss": ("standard", "fused_rl"),
            "packing": (packed,),
            "compile": (compiled,),
            "cp_backend": ("ulysses",),
            **_MOE_MODES["cp"],
            "dp": (1,),
            "cp": (2,),
        },
        parity = f"{_CP_MOE_DEFAULTS}[{case}]",
        engagement = f"{_CP_MOE_DEFAULTS}[{case}] (seq / cp tokens, one exchange per layer, compiled layers)",
        compile = "eager: no compiled region"
        if compiled == "eager"
        else f"{_CP_MOE_DEFAULTS}[{case}] (graph breaks / recompiles <= one process)",
        note = f"unsloth_checkpointing: {_CP_MOE_DEFAULTS}[*-block-unsloth_gc|*-eager-packed]",
        min_torch = None if compiled == "eager" else BLOCK_COMPILE_TORCH,
    )
    for mode, trainers, families, packed, aux, runs in (
        (
            "lora",
            ("sft", "dpo", "grpo"),
            _CP_MOE_FAMILIES,
            False,
            False,
            {"eager": "*-eager", "block": "*-block-unsloth_gc"},
        ),
        (
            "lora",
            ("sft",),
            ("qwen3_moe", "gemma4"),
            True,
            False,
            {"eager": "*-sft-eager-packed", "block": "*-sft-block-packed"},
        ),
        (
            "lora",
            ("sft", "dpo"),
            _CP_MOE_ROUTER_LOSS,
            False,
            True,
            {"eager": "*-eager-router_loss", "block": "*-block-router_loss"},
        ),
        (
            "lora",
            ("sft",),
            ("qwen3_moe",),
            True,
            True,
            {"block": "*-sft-block-packed-router_loss"},
        ),
        (
            "qlora",
            ("sft", "dpo", "grpo"),
            _CP_MOE_FAMILIES,
            False,
            False,
            {"eager": "*-eager-qlora", "block": "*-block-qlora"},
        ),
        (
            "qlora",
            ("sft", "dpo"),
            _CP_MOE_ROUTER_LOSS,
            False,
            True,
            {"eager": "*-eager-qlora-router_loss", "block": "*-block-qlora-router_loss"},
        ),
        (
            "qlora",
            ("sft",),
            ("qwen3_moe", "gemma4"),
            True,
            False,
            {"eager": "*-sft-eager-packed-qlora", "block": "*-sft-block-packed-qlora"},
        ),
        (
            "qlora",
            ("sft",),
            ("qwen3_moe",),
            True,
            True,
            {
                "eager": "*-sft-eager-packed-qlora-router_loss",
                "block": "*-sft-block-packed-qlora-router_loss",
            },
        ),
    )
    for compiled, case in runs.items()
)
# cp x dp and cp x ep on two cp ranks: each trainer against one process.
_CP_MOE_LAYOUTS = (
    "tests/test_cp_moe_layouts_*_gloo.py::test_context_parallel_with_replicas_or_expert_parallel"
)
_CP_MOE_LAYOUT_CELLS = tuple(
    dataclasses.replace(
        cell,
        name = f"{cell.name}, with {axis}",
        match = {**cell.match, "dp": dp, "ep": ep},
        parity = f"{_CP_MOE_LAYOUTS}[*-{case}]",
        engagement = f"{_CP_MOE_LAYOUTS}[*-{case}] (seq / cp tokens, own cp group, sharded experts under ep)",
        compile = cell.compile
        if cell.min_torch is None
        else f"{_CP_MOE_LAYOUTS}[*-{case}] (graph breaks / recompiles <= one process)",
        note = f"unsloth_checkpointing: {_CP_MOE_LAYOUTS}[*-{case}]",
    )
    for cell in _CP_MOE_CELLS
    for axis, dp, ep, case in (
        ("dp", (2,), _ONE, "dp2_cp2-*"),
        ("ep", (1, 2), (2,), "dp2_ep2_cp2-*|*-ep2_cp2-*"),
    )
)
_PP_MOE_TRAINERS = "tests/test_moe_pp_trainers_gloo.py::test_pp2_moe_trainers_match_one_process"
_PP_MOE_RL_FAMILIES = tuple(f for f in _CP_MOE_FAMILIES if f != "deepseek_v41")
_PP2_MOE_RL_FAMILIES = (*_PP_MOE_RL_FAMILIES, "deepseek_v41")  # pp=2 alone, DPO and GRPO


def _pp_moe_compiled(how, families):
    left_out = () if how == "eager" else ("deepseek_v41", "nemochonk")
    return tuple(f for f in families if f not in left_out)


_PP_MOE_CELLS = tuple(
    Cell(
        f"MoE x pp, two stages, {mode}, {'/'.join(trainers)}{', router loss' if aux else ''}"
        + (", block compile" if how == "block" else ""),
        {
            **_MOE_COMMON,
            **_MOE_MODES["pp"],
            "trainer": trainers,
            "family": _pp_moe_compiled(how, families),
            "multimodal": (False, True),
            "mode": (mode,),
            "expert_lora": (False, True),
            "router_aux_loss": (aux,),
            "memory": (*_WITH_UNSLOTH_GC, "unsloth_gc"),
            "loss": ("standard", "fused_rl"),
            "block_swap": (False,),
            "compile": (how,),
            "pp": (2,),
        },
        parity = f"{_PP_MOE_TRAINERS}[{case}]",
        engagement = f"{_PP_MOE_TRAINERS}[{case}] (each stage trains its own layers)",
        compile = "eager: no compiled region" if how == "eager" else f"{_PP_MOE_TRAINERS}[{case}]",
        min_torch = None if how == "eager" else BLOCK_COMPILE_TORCH,
        long_runs = how == "block",
    )
    for how in ("eager", "block")
    for mode, trainers, families, aux, case in (
        ("lora", ("dpo", "grpo"), _PP2_MOE_RL_FAMILIES, False, "*-lora"),
        ("qlora", ("dpo", "grpo"), _PP2_MOE_RL_FAMILIES, False, "*-qlora"),
        ("qlora", ("sft",), ("deepseek_v41",), False, "deepseek_v41-sft-qlora"),
        ("lora", ("dpo",), _CP_MOE_ROUTER_LOSS, True, "*-dpo-lora-router_loss"),
        ("qlora", ("dpo",), _CP_MOE_ROUTER_LOSS, True, "*-dpo-qlora-router_loss"),
    )
    if _pp_moe_compiled(how, families)
)
_PP_MOE_LAYOUTS = (
    "tests/test_pp_moe_layouts_*_gloo.py::test_two_stages_with_replicas_or_expert_parallel"
)
# Apart from _PP2_MOE_RL_FAMILIES: a family measured on two stages alone is not measured here.
_PP_MOE_LAYOUT_FAMILIES = tuple(f for f in _CP_MOE_FAMILIES if f != "deepseek_v41")
_PP_MOE_LAYOUT_CELLS = tuple(
    Cell(
        f"MoE x pp, two stages{words}, {mode}, {'/'.join(trainers)}{', router loss' if aux else ''}"
        + (", block compile" if how == "block" else ""),
        {
            **_MOE_COMMON,
            **_MOE_MODES["pp"],
            "trainer": trainers,
            "family": _pp_moe_compiled(how, families),
            "multimodal": (False, True),
            "mode": (mode,),
            "expert_lora": (False, True),
            "router_aux_loss": (aux,),
            "memory": (*_WITH_UNSLOTH_GC, "unsloth_gc"),
            "loss": ("standard", "fused_rl"),
            "block_swap": (False,),
            "compile": (how,),
            "pp": (2,),
            "dp": dp,
            "ep": ep,
        },
        parity = f"{_PP_MOE_LAYOUTS}[*-{layout}-{mode}]",
        engagement = f"{_PP_MOE_LAYOUTS}[*-{layout}-{mode}] (each stage trains its own layers)",
        compile = "eager: no compiled region"
        if how == "eager"
        else f"{_PP_MOE_LAYOUTS}[*-{layout}-{mode}]",
        min_torch = None if how == "eager" else BLOCK_COMPILE_TORCH,
        long_runs = how == "block",
    )
    for how in ("eager", "block")
    for layout, words, dp, ep in (
        ("pp2", "", _ONE, _ONE),
        ("dp2_pp2", " with dp", (2,), _ONE),
        ("ep2_pp2", " with ep", (2,), (2,)),
    )
    for mode in ("lora", "qlora")
    for trainers, families, aux in (
        (("sft",), ("qwen3_5_moe", "nemochonk"), False),
        (("sft",), ("qwen3_5_moe",), True),
        (("sft",), ("deepseek_v41",), False),
        (("dpo", "grpo"), _PP_MOE_LAYOUT_FAMILIES, False),
        (("dpo",), _CP_MOE_ROUTER_LOSS, True),
        (("kto", "orpo"), _PP_MOE_LAYOUT_FAMILIES, False),
        (("kto",), _CP_MOE_ROUTER_LOSS, True),
    )
    if (layout != "pp2" or "kto" in trainers)
    and (families != ("deepseek_v41",) or mode == "qlora")
    and _pp_moe_compiled(how, families)
)
_MOE_FULL = "tests/test_moe_full_finetuning_*_gloo.py::test_two_cards_match_one_process"
_MOE_FULL_CELLS = tuple(
    Cell(
        f"{axis} on MoE models, full finetuning, two cards, {compiled}{', router loss' if aux else ''}",
        {
            **_MOE_COMMON,
            **_MOE_MODES[axis],
            "trainer": ("sft", "dpo") if aux else ("sft", "dpo", "grpo"),
            "family": tuple(
                f for f in (_CP_MOE_ROUTER_LOSS if aux else _CP_MOE_FAMILIES) if f != "nemochonk"
            ),
            "multimodal": (False, True),
            "mode": ("full",),
            "expert_lora": (False, True),
            "router_aux_loss": (aux,),
            "memory": _WITH_UNSLOTH_GC if axis == "cp" else (*_WITH_UNSLOTH_GC, "unsloth_gc"),
            "loss": ("standard", "fused_rl"),
            "block_swap": (False,),
            "compile": (compiled,),
            "dp": _ONE,
            axis: (2,),
            **({"cp_backend": ("ulysses",)} if axis == "cp" else {}),
        },
        parity = f"{_MOE_FULL}[*-{case}]",
        engagement = f"{_MOE_FULL}[*-{case}] ({'seq / cp tokens' if axis == 'cp' else 'each stage trains its own layers'})",
        compile = "eager: no compiled region"
        if compiled == "eager"
        else f"{_MOE_FULL}[*-{case}] (graph breaks / recompiles <= one process)",
        note = f"unsloth_checkpointing: {_MOE_FULL}[*-{case}]",
        min_torch = None if compiled == "eager" else BLOCK_COMPILE_TORCH,
    )
    for axis, compiled in (("pp", "eager"), ("cp", "eager"), ("cp", "block"))
    for aux in (False, True)
    for case in (("pp2" if axis == "pp" else f"cp2-{compiled}") + "-router_loss" * aux,)
)
_MOE_FOUR_CELLS = tuple(
    Cell(
        f"{axis} on MoE models, {'three or four' if axis == 'pp' else 'four'} cards, {mode}, "
        f"{'/'.join(trainers)}{', router loss' if aux else ''}, {compiled}",
        {
            **_MOE_COMMON,
            **_MOE_MODES[axis],
            "trainer": trainers,
            "family": _CP_MOE_ROUTER_LOSS if aux else _CP_MOE_FAMILIES,
            "multimodal": (False, True),
            "mode": (mode,),
            "expert_lora": (False, True),
            "router_aux_loss": (aux,),
            "memory": _WITH_UNSLOTH_GC if axis == "cp" else (*_WITH_UNSLOTH_GC, "unsloth_gc"),
            "loss": ("standard", "fused_rl"),
            "packing": (False,),
            "block_swap": (False,),
            "compile": (compiled,),
            "dp": _ONE,
            axis: (3, 4) if axis == "pp" else (4,),
            **({"cp_backend": ("ulysses",)} if axis == "cp" else {}),
        },
        parity = f"{_MOE_FOUR}[*-{axis}*-{mode}*]",
        engagement = f"{_MOE_FOUR}[*-{axis}*-{mode}*] ({'seq / cp tokens' if axis == 'cp' else 'each stage trains its own layers'})",
        compile = "eager: no compiled region"
        if compiled == "eager"
        else f"{_MOE_FOUR}[*-cp4-*-block*] (graph breaks / recompiles <= one process)",
        min_torch = None if compiled == "eager" else BLOCK_COMPILE_TORCH,
    )
    for axis, compiled in (("pp", "eager"), ("cp", "eager"), ("cp", "block"))
    for mode in ("lora", "qlora")
    for every, aux in ((("sft", "dpo", "grpo"), False), (("sft", "dpo"), True))
    # 16-bit SFT with cp=4 ran uncompiled before this table had four cards: it still does.
    for trainers in (every[1:] if (compiled, mode) == ("block", "lora") else every,)
)
_PP_MOE_SHARED = "tests/test_moe_pp_composed_trainers_gloo.py::test_pp2_shared_with_tp_or_fsdp2_matches_one_process"
_PP_MOE_SHARED_CELLS = tuple(
    Cell(
        f"MoE x pp x {axes}, two stages, {mode}, {'/'.join(trainers)}{', router loss' if aux else ''}"
        + (", block compile" if how == "block" else ""),
        {
            **_MOE_COMMON,
            **_MOE_MODES["pp"],
            **({"tp": (2,)} if axes == "tp" else {"dp": (2,), "fsdp2": (True,)}),
            "trainer": trainers,
            "family": _pp_moe_compiled(how, families),
            "multimodal": (False, True),
            "mode": (mode,),
            "expert_lora": (False, True),
            "router_aux_loss": (aux,),
            "memory": (*_WITH_UNSLOTH_GC, "unsloth_gc"),
            "loss": ("standard", "fused_rl"),
            "block_swap": (False,),
            "compile": (how,),
            "pp": (2,),
        },
        parity = f"{_PP_MOE_SHARED}[{case}]",
        engagement = f"{_PP_MOE_SHARED}[{case}] (each stage trains its own layers)",
        compile = "eager: no compiled region" if how == "eager" else f"{_PP_MOE_SHARED}[{case}]",
        min_torch = None if how == "eager" else BLOCK_COMPILE_TORCH,
        long_runs = how == "block",
    )
    for how in ("eager", "block")
    for axes, layout, kinds in (
        ("tp", "tp2_pp2", ("sft", "dpo", "grpo")),
        ("fsdp2", "fsdp2_pp2", ("sft",)),
    )
    for mode, trainers, families, aux, case in (
        ("lora", kinds, ("gemma4", "nemochonk"), False, f"{layout}-*-lora"),
        ("qlora", kinds, (*_CP_MOE_ROUTER_LOSS, "gemma4", "nemochonk"), False, f"{layout}-*-qlora"),
        (
            "lora",
            tuple(k for k in kinds if k != "grpo"),
            _CP_MOE_ROUTER_LOSS,
            True,
            f"{layout}-*-lora-router_loss",
        ),
        (
            "qlora",
            tuple(k for k in kinds if k != "grpo"),
            _CP_MOE_ROUTER_LOSS,
            True,
            f"{layout}-*-qlora-router_loss",
        ),
    )
)
CELLS = (
    CELLS
    + _CP_MOE_CELLS
    + _CP_MOE_LAYOUT_CELLS
    + _PP_MOE_LAYOUT_CELLS
    + _PP_MOE_CELLS
    + _PP_MOE_SHARED_CELLS
    + _MOE_FULL_CELLS
    + _MOE_FOUR_CELLS
    + _moe_cells()
    + (
        # Inkling-2-Mini's looped layers stay on one stage (Inkling2PipelineAdapter in models/inkling2.py).
        Cell(
            "Inkling 2 x pp",
            {
                "family": ("inkling2", "inkling2_loop"),
                "moe": (True,),
                "pp": (2, 4, 8),
                "pp_schedule": ("gpipe", "1f1b"),
                "dp": _ONE,
                "tp": _ONE,
                "cp": _ONE,
                "fsdp2": (False,),
                "mode": ("lora", "qlora"),
                "router_aux_loss": (False,),
                "packing": (False,),
                "vllm": (False,),
                "block_swap": (False,),
                "compile": ("eager",),
                "memory": ("none", "gc", "unsloth_gc", "unsloth_offload"),
            },
            _INKLING2_PP,
            _INKLING2_PP_ENGAGED,
            "eager: Inkling 2 trains with UNSLOTH_COMPILE_DISABLE=partial",
        ),
    )
    + _LEGACY_CELLS
    + (
        Cell(
            "Inkling 2 x ep",
            {
                "family": ("inkling2", "inkling2_loop"),
                "moe": (True,),
                "ep": (2, 4, 8),
                "dp": (2, 4, 8),
                "tp": _ONE,
                "pp": _ONE,
                "cp": _ONE,
                "fsdp2": (False,),
                "mode": ("lora", "qlora"),
                "router_aux_loss": (False,),
                "packing": (False,),
                "vllm": (False,),
                "block_swap": (False,),
                "compile": ("eager",),
            },
            _INKLING2_EP
            + "test_ep_lora_matches_one_process + "
            + _INKLING2_EP
            + "test_ep_four_bit_experts_quantized_on_load",
            _INKLING2_EP + "test_ep_env_trainer_matches_one_process",
            "eager: Inkling 2 trains with UNSLOTH_COMPILE_DISABLE=partial",
        ),
    )
)
# DeepseekV41DecoderLayer is in _block_compile._SKIP: these runs compare its eager layers.
CELLS = tuple(
    dataclasses.replace(cell, compile = f"{cell.compile}; deepseek_v41 layers run eager")
    if cell.compile and cell.min_torch and "deepseek_v41" in cell.match.get("family", ())
    else cell
    for cell in CELLS
)


def _settled_cp_backend(
    layout,
    model,
    args,
    size,
    cp_backend = None,
):
    from .context_parallel import packs_rows, resolve_cp_backend
    if cp_backend not in (None, "auto"):
        return cp_backend
    return resolve_cp_backend(
        "auto", size, model, tp = getattr(layout, "tp", 1), packed = packs_rows(args)
    )


def settle_pipeline_moe_defaults(
    layout,
    trainer_cls = None,
    model = None,
    args = None,
    trainer = None,
    cp_backend = None,
    peft_config = None,
) -> bool:
    """Context parallel too. Never turns gradient checkpointing off: a model that needs two cards would run out of memory."""
    import os

    pipeline, cp = getattr(layout, "pp", 1) > 1, getattr(layout, "cp", 1)
    if not (pipeline or cp > 1) or model is None:
        return False
    backend = None if pipeline else _settled_cp_backend(layout, model, args, cp, cp_backend)
    query = query_from(
        layout, trainer_cls, model, args, cp_backend = backend, peft_config = peft_config
    )
    if not query.moe:
        return False
    if pipeline and query.router_aux_loss and query.memory != "none":
        # Must run before the split, which refuses reentrant checkpointing with the aux loss (its gradient would be lost).
        from .models.vision import ensure_router_aux_non_reentrant
        ensure_router_aux_non_reentrant(model)
    if query.compile != "block":
        return False
    from .models._block_compile import disable_block_compile, pause_block_compile

    pause_block_compile(model, False)
    if os.environ.get("UNSLOTH_BLOCK_COMPILE"):
        return False
    status, cell = cell_status(query)
    if status == "supported":
        if pipeline and cell.long_runs and trainer is not None:
            # Until train() knows the steps ahead (pp_env._compile_long_runs).
            pause_block_compile(model, True)
            from .models.pp_native import _text_config

            layers = getattr(_text_config(model), "num_hidden_layers", None) or 1
            trainer.__dict__["_unsloth_compile_from_steps"] = compile_from_steps(
                query.trainer, layers
            )
        return False
    if cell_status(dataclasses.replace(query, compile = "eager"))[0] != "supported":
        return False  # something else is unsupported too: check() names it
    layers = disable_block_compile(model)
    if int(os.environ.get("RANK", "0") or 0) == 0:
        name, where, what = (
            ("pipeline", "over several stages", "family it was tested on")
            if pipeline
            else ("context", "under this layout", "setup it was tested with")
        )
        print(
            f"Unsloth: {name} parallel runs the {layers} decoder layers of this mixture-of-experts model without "
            f"torch.compile ({where} it needs torch {'.'.join(map(str, BLOCK_COMPILE_TORCH))} or newer and a "
            f"{what}). Gradient checkpointing stays as you set it."
        )
    return True


def pipeline_packs_rows(
    trainer_cls = None,
    model = None,
    args = None,
    peft_config = None,
    asked = False,
) -> bool:
    """Whether SFT may drop padding under pipeline parallel; `asked`: the user requested packing."""
    import os

    if model is None or isinstance(model, str) or not _moe(model)[0]:
        return True
    from .models.tp_env import env_layout

    query = query_from(env_layout(), trainer_cls, model, args, peft_config = peft_config)

    def supported(**kw):
        return cell_status(dataclasses.replace(query, **kw))[0] == "supported"

    # Measured without cp only: compiled layers take padded rows as fast or faster.
    pads = query.compile == "block" and not asked and supported(packing = False)
    if pads and query.cp == 1:
        return False
    if supported(packing = True):
        return True
    if pads or query.compile != "block" or os.environ.get("UNSLOTH_BLOCK_COMPILE"):
        return False
    return supported(packing = True, compile = "eager")  # settle_pipeline_moe_defaults


def _strict() -> bool:
    import os
    return os.environ.get("UNSLOTH_PARALLEL_STRICT", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _gated(query: Query) -> bool:
    """Layouts that need a cell with all evidence; MoE under tp alone keeps tp_native's own support."""
    return (query.cp > 1 and (query.tp > 1 or query.pp > 1)) or (
        query.moe and (query.cp > 1 or query.pp > 1)
    )


def cell_status(query: Query) -> tuple:
    """("supported", cell) | ("unverified", reason) | ("single", None) for one axis alone or none."""
    if query.block_swap:
        # offload_layers = 0 is the layout's own cell; the swap adds nothing to refuse where its axis was measured.
        axes = [k for k in ("dp", "cp", "tp", "pp", "ep") if getattr(query, k) > 1]
        unproven = [k for k in axes + ["fsdp2"] * query.fsdp2 if k not in SWAP_AXES]
        if unproven:
            return (
                "unverified",
                f"offload_layers under {', '.join(unproven)} has no run against one card; load with offload_layers = 0",
            )
        return cell_status(dataclasses.replace(query, block_swap = False))
    # ep counts beside dp (its ranks are data parallel too): ep with anything no cell covers is not "single".
    axes = sum(1 for n in (query.tp, query.pp, query.cp, query.ep) if n > 1) + (query.dp > 1)
    for cell in CELLS:
        if cell.covers(query):
            missing = cell.missing()
            if not missing:
                return ("supported", cell)
            note = f"; {cell.note}" if cell.note else ""
            return ("unverified", f"cell {cell.name!r} lacks {', '.join(missing)} evidence{note}")
    if axes <= 1 and not _gated(query):
        return ("single", None)
    uncompiled = dataclasses.replace(query, compile = "eager")
    for cell in CELLS:
        if cell.min_torch is not None and all(_meets(query, k, v) for k, v in cell.match.items()):
            have, need = ".".join(map(str, query.torch)), ".".join(map(str, cell.min_torch))
            eager = (
                "; UNSLOTH_BLOCK_COMPILE_LEGACY=0 at load runs it eager"
                if query.compile == "block"
                and any(c.covers(uncompiled) and not c.missing() for c in CELLS)
                else ""
            )
            return (
                "unverified",
                f"cell {cell.name!r} is proven on torch >= {need} only (torch {have} < {need}){eager}",
            )
    layout = ("dp", "tp", "pp", "cp", "ep", "fsdp2", "cp_backend")
    differ = []
    for cell in CELLS:
        if cell.missing():
            continue
        off = {k: v for k, v in cell.match.items() if not _meets(query, k, v)}
        if cell.min_torch is not None and tuple(query.torch) < cell.min_torch:
            off["torch"] = (".".join(map(str, cell.min_torch)) + "+",)
        rank = ("moe" in off, sum(k in layout for k in off), "family" in off, len(off))
        words = ", ".join(
            f"{k}={getattr(query, k)!r} (supported: {', '.join(map(str, v))})"
            for k, v in off.items()
        )
        differ.append((rank, f"{cell.name!r} differs in {words}"))
    differ = [text for _, text in sorted(differ, key = lambda row: row[0])[:3]]
    return (
        "unverified",
        "no supported cell covers it" + (f"; nearest: {'; '.join(differ)}" if differ else ""),
    )


# What a user can change on a refused run, in the order it is suggested: field, the value that may run, its words.
_CHANGES = (
    (
        "router_aux_loss",
        False,
        "router_aux_loss_coef = 0.0 in the trainer config (model.config.output_router_logits = False if it has "
        "no such field)",
    ),
    ("router_aux_loss", True, "router_aux_loss_coef left unset (the router loss on)"),
    ("cp_backend", "ulysses", "context_parallel_backend = 'ulysses'"),
    ("packing", False, "packing = False"),
    ("memory", "gc", "use_gradient_checkpointing = True"),
    ("trainer", "sft", "SFTTrainer"),
    ("mode", "lora", "load_in_4bit = False"),
    ("fp8_full", False, "LoRA instead of full finetuning"),
    ("compile", "eager", "UNSLOTH_COMPILE_DISABLE=1"),
)
_LAYOUT = ("pp", "dp", "cp", "tp", "ep")
_AXES = (("cp", "context parallel"), ("pp", "pipeline parallel"), ("tp", "tensor parallel"))


def _layout_words(query: Query) -> str:
    words = " x ".join(
        f"{name} {getattr(query, name)}" for name in _LAYOUT if getattr(query, name) > 1
    )
    return words + (", FSDP2" if query.fsdp2 else "")


def _smaller_layout(query: Query) -> Query | None:
    """The closest layout below the asked one that runs with the same settings and keeps its cp, pp or tp axis."""
    import itertools

    sizes = [
        [n for n in dict.fromkeys((getattr(query, name), 2, 1)) if n <= getattr(query, name)]
        for name in _LAYOUT
    ]
    found = [dataclasses.replace(query, **dict(zip(_LAYOUT, s))) for s in itertools.product(*sizes)]
    found += [dataclasses.replace(q, fsdp2 = False) for q in found if query.fsdp2]
    found = [q for q in found if q != query and (q.dp > 1 or not q.fsdp2)]
    changed = [sum(getattr(q, n) != getattr(query, n) for n in (*_LAYOUT, "fsdp2")) for q in found]
    size = [q.pp * q.dp * q.cp * q.tp * q.ep for q in found]
    for _, _, other in sorted(zip(changed, (-n for n in size), found), key = lambda row: row[:2]):
        if any(getattr(query, n) > 1 and getattr(other, n) > 1 for n, _ in _AXES):
            try:
                check(other, plain = False)
                return other
            except NotImplementedError:
                continue
    return None


def _in_plain_words(query: Query) -> str:
    """One sentence: which trainer and layout does not run on this model, and the smallest change that does."""
    import itertools

    axes = " and ".join(words for name, words in _AXES if getattr(query, name) > 1)
    asked, smaller = f"{axes} ({_layout_words(query)})", _smaller_layout(query)
    runs = f"the layout {_layout_words(smaller)}" if smaller else ""
    trainer = {"other_rl": "this trainer", "trainer": "this trainer"}.get(
        query.trainer, query.trainer.upper()
    )
    changes = [c for c in _CHANGES if getattr(query, c[0]) != c[1]]
    if query.mode != "qlora":
        changes = [c for c in changes if c[0] != "mode"]
    if query.mode == "full":
        changes.append(("mode", "lora", "LoRA instead of full finetuning"))
    if query.mode == "fp8":
        changes.append(("mode", "lora", "a 16-bit base (no load_in_8bit or float8_training)"))
    if query.cp_backend != "ring":
        changes = [c for c in changes if c[0] != "cp_backend"]
    if not query.memory.startswith("unsloth"):
        changes = [c for c in changes if c[0] != "memory"]
    for count in range(1, len(changes) + 1):
        for picked in itertools.combinations(changes, count):
            other = {name: value for name, value, _ in picked}
            if other.get("trainer") and query.loss == "fused_rl":
                other["loss"] = "standard"
            try:
                check(dataclasses.replace(query, **other), plain = False)
            except NotImplementedError:
                continue
            words = " and ".join(words for *_, words in picked)
            other_way = f", or with {runs}" if runs else ""
            return f"{trainer} with {asked} does not run on this model yet, but it runs with {words}{other_way}"
    if runs:
        return f"{trainer} with {asked} does not run on this model yet, but it runs with {runs}"
    return f"{asked} does not run on this model with these settings yet: run it without {axes}"


def check(
    query: Query,
    cells: bool = True,
    plain: bool = True,
) -> None:
    for rule in RULES:
        if rule.applies(query):
            instead = rule.alternative
            if plain and cells and rule.axis == "MoE x pp / cp" and query.family:
                instead = _in_plain_words(query)
            raise NotImplementedError(
                f"Unsloth: {rule.axis}: {rule.when} is not supported: {rule.reason}. Instead: "
                f"{instead}. ({_describe(query)})"
            )
    check_features(query)
    if not cells:
        return  # the layout alone (read at from_pretrained): the trainer checks the cell once it knows the rest
    status, detail = cell_status(query)
    if status == "unverified" and (_gated(query) or _strict()):
        words = _in_plain_words(query) + ". Details: " if plain and _gated(query) else ""
        raise NotImplementedError(
            f"Unsloth: {words}composition: this cell has no numeric parity / engagement / compile evidence yet: "
            f"{detail}. Instead: a supported cell (see unsloth.parallel_capabilities.CELLS), or drop an axis. "
            f"({_describe(query)})"
        )


def _describe(q: Query) -> str:
    parts = [
        f"{name} {getattr(q, name)}"
        for name in ("pp", "dp", "cp", "tp", "ep")
        if getattr(q, name) > 1
    ]
    if q.cp > 1 and q.cp_backend:
        parts.append(f"cp_backend {q.cp_backend}")
    if q.fsdp2:
        parts.append("FSDP2")
    return (
        "layout "
        + (" x ".join(parts) or "single rank")
        + f", trainer {q.trainer}"
        + (f", model {q.family}" if q.family else "")
        + (f"; models/tp_native.py: {q.tp_blocker}" if q.tp > 1 and q.tp_blocker else "")
        + (f"; models/ep_native.py: {q.ep_blocker}" if q.ep > 1 and q.ep_blocker else "")
    )


def _torch_version():
    import torch
    from packaging.version import Version

    v = Version(Version(torch.__version__).base_version)
    return (v.major, v.minor)


def _model_cuda_device(model):
    parameters = getattr(model, "parameters", None)
    if not callable(parameters):
        return None
    try:
        for p in parameters():
            if p.device.type == "cuda":
                return p.device
    except Exception:
        pass
    return None


def _sm(model = None):
    """Major compute capability of the model's CUDA card, else the current device's."""
    try:
        import torch
        if torch.cuda.is_available() and getattr(torch.version, "cuda", None):
            device = _model_cuda_device(model)
            return torch.cuda.get_device_capability(device)[0]
    except Exception:
        pass
    return None


def _trainer_kind(trainer_cls) -> str:
    if trainer_cls is None:
        return "trainer"
    names = [c.__name__ for c in getattr(trainer_cls, "__mro__", ())]
    for kind, markers in (
        ("grpo", ("GRPOTrainer",)),
        ("dpo", ("DPOTrainer",)),
        ("kto", ("KTOTrainer",)),
        ("orpo", ("ORPOTrainer",)),
        ("sft", ("SFTTrainer",)),
    ):
        if any(n in markers or n == "Unsloth" + markers[0] for n in names):
            return kind
    rl = (
        "PPOTrainer",
        "RLOOTrainer",
        "CPOTrainer",
        "OnlineDPOTrainer",
        "RewardTrainer",
    )
    if any(n in rl or n.removeprefix("Unsloth") in rl for n in names):
        return "other_rl"
    return "trainer" if "Trainer" in names else "other"


def _model_traits(model):
    config = getattr(model, "config", None)
    if config is None and isinstance(model, str):
        return "", False, False, False
    text = getattr(config, "text_config", None) or config
    family = str(getattr(text, "model_type", "") or getattr(config, "model_type", "") or "")
    # A multimodal text config: qwen3_5_moe_text is the qwen3_5_moe family.
    if family.endswith("_text"):
        family = family[: -len("_text")]
    layer_types = list(getattr(text, "layer_types", None) or [])
    hybrid = any(
        t not in ("full_attention", "sliding_attention", "chunked_attention") for t in layer_types
    )
    multimodal = getattr(config, "vision_config", None) is not None
    window = getattr(text, "sliding_window", None)
    windowed = (
        (isinstance(window, int) and window > 0)
        or getattr(text, "use_sliding_window", None) is True
        or any(t in ("sliding_attention", "chunked_attention") for t in layer_types)
        or bool(getattr(text, "attention_chunk_size", None))
        or bool(getattr(text, "attn_logit_softcapping", None))
    )
    return family, hybrid, multimodal, windowed


def _direct_params(model) -> bool:
    """Whether an attention / MLP block owns a parameter itself; must match what tp_native.derive_tp_plan refuses."""
    if not callable(getattr(model, "named_modules", None)):
        return False
    try:
        from .models import tp_native
        _, layers = tp_native._decoder_layers(model)
    except Exception:
        return False
    for layer in layers:
        for child_name, child in layer.named_children():
            attention = child_name in tp_native._ATTN_NAMES
            if not attention and child_name not in tp_native._MLP_NAMES:
                continue
            if not tp_native._has_params(child) or (
                not attention and tp_native._is_moe_block(child)
            ):
                continue
            if tp_native._is_nemochonk_attention(child):
                continue  # all its parameters are per head
            for name, param in child.named_parameters(recurse = False):
                if not (attention and name in tp_native._HEAD_PARAMS and param.ndim == 1):
                    return True
    return False


def _tp_blocker(model, tp) -> str:
    """derive_tp_plan's error, or "". A sharded model is skipped: its local shapes are not the model's."""
    if not isinstance(tp, int) or tp <= 1 or not callable(getattr(model, "named_modules", None)):
        return ""
    try:
        from .models import tp_native
        if tp_native.is_tensor_parallel(model) or any(
            type(p).__name__ == "DTensor" for p in model.parameters()
        ):
            return ""
        tp_native._decoder_layers(model)  # not a decoder model: no answer
    except Exception:
        return ""
    try:
        tp_native.derive_tp_plan(model, tp)
    except ValueError as e:
        return str(e)
    except Exception:
        return ""
    return ""


def _ep_blocker(
    model,
    ep,
    load_in_4bit = False,
    experts = None,
) -> str:
    """Why apply_expert_parallel would refuse `model`, or ""; strings fall back to the blocked-family lists."""
    if not isinstance(ep, int) or ep <= 1 or model is None:
        return ""
    family = model if isinstance(model, str) else _model_traits(model)[0]
    if not callable(getattr(model, "named_modules", None)):
        return _family_ep_blocker(family, load_in_4bit, ep, experts)
    try:
        from .models import ep_native, tp_native

        if ep_native.is_expert_parallel(model):
            return ""
        from .models import ep_expert_lists

        problems = [
            None
            if ep_expert_lists.list_shard_problem(block, ep) is None
            or ep_expert_lists.fused_list_problem(block, ep) is None
            else tp_native.expert_shard_problem(block, ep)
            for block in tp_native.moe_blocks_with_experts(model)
        ]
    except Exception:
        return _family_ep_blocker(family, load_in_4bit, ep, experts)
    if any(problem is None for problem in problems):
        return ""
    reasons = (
        "; ".join(sorted({str(p) for p in problems})[:3]) or "no module has an `experts` child"
    )
    return f"no shardable MoE block ({reasons})"


def _ep_stacks(model, ep) -> bool:
    """Whether ep slices a fused expert stack (True when unknown); per-expert lists keep whole tensors."""
    if not isinstance(ep, int) or ep <= 1 or not callable(getattr(model, "named_modules", None)):
        return True
    try:
        from .models import ep_native, tp_native
        from .models.ep_expert_lists import LIST

        if ep_native.is_expert_parallel(model):
            return any(getattr(p, ep_native._EP)[0] != LIST for _, p in ep_native._ep_params(model))
        return any(
            tp_native.expert_shard_problem(block, ep) is None
            for block in tp_native.moe_blocks_with_experts(model)
        )
    except Exception:
        return True


def _low_precision(model) -> Optional[str]:
    """Return "fp8" for fp8 / int8 LoRA (requested or attached), "fp8_full" for layers trained in them, else None."""
    stack, seen = [model], set()
    while stack and len(seen) < 8:
        m = stack.pop()
        if m is None or id(m) in seen:
            continue
        seen.add(id(m))
        # enable_fp8_lora leaves an empty bases tuple when it converted nothing: that run trains in 16 bit.
        requested = isinstance(getattr(m, "_unsloth_fp8_lora_recipe", None), str) and (
            getattr(m, "_unsloth_fp8_lora_bases", None) != ()
        )
        if requested:
            return "fp8"
        linears = getattr(m, "_unsloth_float8_linears", None)
        if isinstance(linears, (list, tuple)) and len(linears) > 0:
            return "fp8_full"
        stack.extend(getattr(m, attr, None) for attr in ("base_model", "model"))
    try:
        for m in model.modules():
            if "_unsloth_fp8_lora" in getattr(m, "__dict__", {}):
                return "fp8"
            if any(
                c.__name__ == "Float8Linear" and c.__module__.startswith("torchao.")
                for c in type(m).__mro__
            ):
                return "fp8_full"
    except Exception:
        pass
    return None


def _mode(model):
    if model is None or isinstance(model, str):
        return "lora"
    low_precision = _low_precision(model)
    if low_precision is not None:
        return low_precision
    if getattr(model, "is_loaded_in_4bit", False) or getattr(
        getattr(model, "config", None), "quantization_config", None
    ):
        return "qlora"
    if hasattr(model, "peft_config") and getattr(model, "peft_config", None):
        return "lora"
    try:
        trainable = any(p.requires_grad for n, p in model.named_parameters() if "lora_" not in n)
    except Exception:
        trainable = False
    return "full" if trainable else "lora"


def _compile_mode(model):
    if model is None or isinstance(model, str):
        return "eager"
    try:
        modules = list(model.modules())
    except Exception:
        return "eager"
    seen = set()
    for m in modules:
        cls = type(m)
        if cls in seen:
            continue
        if getattr(cls.forward, "_unsloth_block_compiled", False):
            # Not _unsloth_block_mode: context parallel, ROCm and SSM layers set it too and still count as "block".
            if m.__dict__.get("_unsloth_block_disabled"):
                continue
            return "block"
        seen.add(cls)
    return "eager"


def _attention(
    model,
    packing,
    inkling2_cp = False,
):
    config = getattr(model, "config", None)
    if inkling2_cp:
        # enable_inkling2_flex routes only the text attention through flex; the outer config stays eager.
        text = getattr(config, "text_config", None) or config
        if getattr(text, "_attn_implementation", None) == "unsloth_inkling2_flex":
            return "flex"
    impl = str(getattr(config, "_attn_implementation", None) or "sdpa")
    if impl.startswith("flex"):
        return "flex"
    if "flash" in impl or "kernels-community" in impl:
        return "flash_varlen" if packing else "flash"
    return "eager" if impl == "eager" else "sdpa"


def _memory(model, args):
    try:
        import torch.utils.checkpoint as checkpoint
        fn = checkpoint.checkpoint
    except Exception:
        fn = None
    name = getattr(fn, "__name__", "")
    from unsloth.models._gc_config_default import (
        is_activation_checkpointing as _is_activation_checkpointing,
    )

    gc = bool(getattr(args, "gradient_checkpointing", False)) or bool(
        _is_activation_checkpointing(model)
    )
    if not gc:
        return "none"
    if name == "unsloth_offloaded_gradient_checkpoint":
        # Legacy zoo shim: unmeasured, so it keeps its own name.
        return "unsloth_offload_legacy"
    try:
        from ._gc_kwargs import _checkpoint_offloads
        offloads = _checkpoint_offloads(fn)
    except Exception:
        offloads = name in ("unsloth_checkpoint", "unsloth_offloaded_gradient_checkpoint")
    if offloads:
        return "unsloth_offload"
    if name == "unsloth_gradient_checkpoint":
        return "unsloth_gc"
    return "gc"


def _tiled(model) -> bool:
    if (
        model is None
        or isinstance(model, str)
        or not callable(getattr(model, "named_modules", None))
    ):
        return False
    try:
        from unsloth_zoo.tiling_registry import tiled_modules
    except Exception:
        return False
    try:
        return bool(tiled_modules(model))
    except Exception:
        return False


def _swapped_first(model) -> bool:
    """A live swap that models/layout_offload.py did not install after the layout's cut."""
    if not _block_swap(model):
        return False
    from .models.layout_offload import asked, installed

    return not installed(model) and asked(model) is None


def _block_swap(model) -> bool:
    """Whether offload_layers is on, including an "auto" plan that swapped no layer here or a request still pending."""
    if model is None or isinstance(model, str) or not callable(getattr(model, "modules", None)):
        return False
    try:
        for module in model.modules():
            d = getattr(module, "__dict__", {})
            swapper = d.get("_unsloth_block_swap", None)
            if swapper is not None and len(getattr(swapper, "indices", None) or ()) > 0:
                return True
            if d.get("_unsloth_offload_layers_asked") or d.get("_unsloth_offload_layers_layout"):
                return True
            if d.get("_unsloth_offload_layers_auto_ddp", False) or (
                d.get("_unsloth_offload_layers_auto", None) is not None
            ):
                return True
    except Exception:
        pass
    return False


def _kernels(model):
    if model is None or isinstance(model, str):
        return False
    try:
        for m in model.modules():
            forward = getattr(type(m), "forward", None)
            module = getattr(forward, "__module__", "")
            # A native port (models/<name>/modeling.py) runs its own attention, not the fast kernels.
            if (
                module.startswith("unsloth.models.")
                and not module.endswith(".modeling")
                and type(m).__name__.endswith("Attention")
            ):
                return True
    except Exception:
        pass
    return False


def _moe(model):
    config = getattr(model, "config", None)
    text = getattr(config, "text_config", None) or config
    experts = 0
    for name in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"):
        value = getattr(text, name, None)
        if isinstance(value, int):
            experts = max(experts, value)
    dense = list(getattr(text, "mlp_only_layers", None) or [])
    layers = getattr(text, "num_hidden_layers", None)
    if experts > 1 and dense and isinstance(layers, int) and sorted(dense) == list(range(layers)):
        experts = 0  # every layer dense
    return experts > 1, bool(getattr(text, "output_router_logits", False)) and experts > 1


def _aux_loss_on(model, args, trainer_kind) -> bool:
    """TRL trainers turn the aux loss on from router_aux_loss_coef; a plain Trainer follows output_router_logits."""
    moe, configured = _moe(model)
    if not moe:
        return False
    config = getattr(model, "config", None)
    text = getattr(config, "text_config", None) or config
    trl_args = (
        trainer_kind in ("sft", *RL_TRAINERS)
        and args is not None
        and hasattr(args, "router_aux_loss_coef")
    )
    coef = args.router_aux_loss_coef if trl_args else None
    if coef is None:
        coef = getattr(text, "router_aux_loss_coef", None)
    if configured:
        return coef is None or bool(coef)
    if trl_args:
        return bool(coef or 0.0) and hasattr(text, "output_router_logits")
    return False


def _expert_lora(model) -> bool:
    if model is None or isinstance(model, str):
        return False
    for config in (getattr(model, "peft_config", None) or {}).values():
        if getattr(config, "target_parameters", None):
            return True
    try:
        return any("experts" in n and "lora_" in n for n, _ in model.named_parameters())
    except Exception:
        return False


def _dora(model, peft_config = None) -> bool:
    """DoRA on a decoder layer, attached or in a config not attached yet (GKDTrainer(peft_config = ...))."""
    if getattr(peft_config, "use_dora", False):
        return True
    names = getattr(model, "named_parameters", None)
    return names is not None and any(
        ".lora_magnitude_vector." in name and ".layers." in f".{name}" for name, _ in names()
    )


def _pending_expert_lora(model, peft_config) -> bool:
    """A LoraConfig not attached yet (GKDTrainer(peft_config = ...)) that will put adapters on the experts."""
    if peft_config is None or model is None or isinstance(model, str):
        return False
    if getattr(peft_config, "target_parameters", None):
        return True
    targets = getattr(peft_config, "target_modules", None)
    if not targets:
        return False
    try:
        experts = [(n, m) for n, m in model.named_modules() if "experts" in n.split(".")]
    except Exception:
        return False
    if isinstance(targets, str):
        import re
        if targets == "all-linear":
            import torch
            return any(isinstance(m, torch.nn.Linear) for _, m in experts)
        return any(re.fullmatch(targets, n) for n, _ in experts)
    targets = set(targets)
    return any(n.split(".")[-1] in targets or n in targets for n, _ in experts)


# Their configs have no use_vllm; weight sync sends rank 0's parameters (one rank's experts under ep).
_ALWAYS_VLLM = ("AsyncGRPOTrainer", "AsyncDistillationTrainer")
_ALWAYS_VLLM_ARGS = ("AsyncGRPOConfig", "AsyncDistillationConfig")


def _always_vllm(trainer_cls, args) -> bool:
    names = {c.__name__.removeprefix("Unsloth") for c in getattr(trainer_cls, "__mro__", ())}
    names.update(c.__name__.removeprefix("Unsloth") for c in type(args).__mro__)
    return any(n in names for n in _ALWAYS_VLLM + _ALWAYS_VLLM_ARGS)


def _optimizer_name(args, optimizer = None):
    if optimizer is not None:
        inner = (
            optimizer if isinstance(optimizer, type) else getattr(optimizer, "optimizer", optimizer)
        )
        torch_muon = getattr(sys.modules.get("torch.optim"), "Muon", None)
        if torch_muon is not None and (inner is torch_muon or isinstance(inner, torch_muon)):
            # DTensor math: its Newton-Schulz matmuls run on the whole matrix, so shards step exactly.
            return "torch.optim.muon"
        torch_adafactor = getattr(sys.modules.get("torch.optim"), "Adafactor", None)
        if torch_adafactor is not None and (
            inner is torch_adafactor or isinstance(inner, torch_adafactor)
        ):
            return "torch.optim.adafactor"
        if isinstance(inner, type):
            return inner.__name__.lower()
        name = type(inner).__name__.lower()
        if getattr(inner, "_unsloth_muon_sr", False) and name == "unslothmuon":
            return "unslothmuon_8bit" if inner.__dict__.get("momentum_8bit", False) else name
        if "muon" in name and name in OWN_MUONS:
            # Another library's class named like Unsloth's Muon: keep it apart.
            return f"{type(inner).__module__}.{name}".lower()
        return name
    optim = getattr(args, "optim", "") if args is not None else ""
    optim = str(getattr(optim, "value", optim) or "").lower()
    optim_args = str(getattr(args, "optim_args", None) or "").replace(" ", "")
    if optim == "adamw_torch" and ",unsloth_adamw_4bit=" in f",{optim_args}":
        return "adamw_4bit_unsloth"
    if optim in ("adamw_torch", "adamw_torch_fused") and ",unsloth_muon=" in f",{optim_args}":
        items = {item.partition("=")[0]: item.partition("=")[2] for item in optim_args.split(",")}
        if items.get("momentum_8bit", "").lower() in ("1", "true", "yes"):
            return "muon_8bit"
        return "muon"
    return optim


def query_from(
    layout = None,
    trainer_cls = None,
    model = None,
    args = None,
    cp = None,
    cp_backend = None,
    optimizer = None,
    peft_config = None,
):
    family, hybrid, multimodal, windowed = _model_traits(model)
    mode = _mode(model)
    fp8_full = mode == "fp8_full"
    if fp8_full:
        mode = "fp8"
    if peft_config is not None and mode == "full":
        mode = "lora"  # GKDTrainer and older DPOTrainers attach the adapters inside their __init__
    moe, _ = _moe(model)
    router_aux_loss = _aux_loss_on(model, args, _trainer_kind(trainer_cls))
    packing = bool(getattr(args, "packing", False) or getattr(args, "padding_free", False))
    backend = cp_backend if cp_backend is not None else getattr(layout, "cp_backend", None)
    if packing and backend == "ring" and _trainer_kind(trainer_cls) == "sft":
        # Unsloth's SFTTrainer turns packing off for ring later, in the __init__ this check runs before.
        packing = False
    kernels = _kernels(model)
    cp_size = cp if cp is not None else getattr(layout, "cp", 1)
    return Query(
        trainer = _trainer_kind(trainer_cls),
        family = family,
        hybrid = hybrid,
        multimodal = multimodal,
        windowed = windowed,
        direct_params = _direct_params(model),
        tp_blocker = _tp_blocker(model, getattr(layout, "tp", 1)),
        ep_blocker = _ep_blocker(model, getattr(layout, "ep", 1)),
        ep_stacks = _ep_stacks(model, getattr(layout, "ep", 1)),
        mode = mode,
        fp8_full = fp8_full,
        packing = packing,
        cp_backend = backend,
        torch = _torch_version(),
        sm = _sm(model),
        dp = getattr(layout, "dp", 1),
        tp = getattr(layout, "tp", 1),
        pp = getattr(layout, "pp", 1),
        cp = cp_size,
        ep = getattr(layout, "ep", 1),
        fsdp2 = bool(getattr(layout, "fsdp2", False)),
        vllm = bool(
            getattr(model, "vllm_engine", None) is not None
            or getattr(args, "use_vllm", False)
            or _always_vllm(trainer_cls, args)
        ),
        vllm_ep = getattr(getattr(model, "vllm_engine", None), "_unsloth_expert_parallel", None)
        == getattr(layout, "ep", 1),
        vllm_tp = getattr(layout, "tp", 1) > 1
        and getattr(getattr(model, "vllm_engine", None), "_unsloth_tensor_parallel", None)
        == getattr(layout, "tp", 1),
        pp_schedule = getattr(layout, "schedule", None) if getattr(layout, "pp", 1) > 1 else None,
        attention = _attention(
            model, packing, inkling2_cp = cp_size > 1 and family in ("inkling2", "inkling2_loop")
        ),
        compile = _compile_mode(model),
        memory = _memory(model, args),
        kernels = kernels,
        # Unsloth's fast models compute the loss fused / chunked unless logits are asked for.
        loss = "fused_ce"
        if kernels and __import__("os").environ.get("UNSLOTH_RETURN_LOGITS", "0") != "1"
        else "standard",
        moe = moe,
        router_aux_loss = router_aux_loss,
        expert_lora = _expert_lora(model) or _pending_expert_lora(model, peft_config),
        dora = _dora(model, peft_config),
        moe_backend = __import__("os").environ.get("UNSLOTH_MOE_BACKEND", "").strip().lower(),
        optim = _optimizer_name(args, optimizer),
        tiled = _tiled(model),
        block_swap = _block_swap(model),
        swapped_first = _swapped_first(model),
    )


def refuse_shard_unaware_optimizer(optimizer, what: str) -> None:
    """Called from the optimizer hooks: the optimizer exists only then."""
    name = optimizer.lower() if isinstance(optimizer, str) else _optimizer_name(None, optimizer)
    check(
        Query(
            trainer = "trainer",
            fsdp2 = what == "fsdp2",
            tp = 2 if what == "tp" else 1,
            optim = name,
            torch = _torch_version(),
        ),
        cells = False,
    )


def refuse_ep_shard_unaware_optimizer(
    layout,
    trainer_cls = None,
    model = None,
    args = None,
    optimizer = None,
):
    """Applies the "ep x optimizer" rule to a prebuilt optimizer instance."""
    if optimizer is None or getattr(layout, "ep", 1) <= 1:
        return
    query = query_from(layout, trainer_cls, model, args, optimizer = optimizer)
    for rule in RULES:
        if rule.axis == "ep x optimizer" and rule.applies(query):
            raise NotImplementedError(
                f"Unsloth: {rule.axis}: {rule.when} is not supported: {rule.reason}. Instead: "
                f"{rule.alternative}. ({_describe(query)})"
            )


def check_layout(
    layout,
    trainer_cls = None,
    model = None,
    args = None,
    cp = None,
    cp_backend = None,
    cells = True,
    optimizer = None,
    peft_config = None,
):
    """`cells = False`: rules and feature declarations only, for when the model and trainer are not known yet."""
    size = cp if cp is not None else getattr(layout, "cp", 1)
    if size > 1:
        cp_backend = _settled_cp_backend(layout, model, args, size, cp_backend)
        if cp_backend == "ulysses" and hasattr(model, "named_modules"):
            import os

            from .context_parallel import leave_flex_attention

            attention = leave_flex_attention(model)
            if attention and int(os.environ.get("RANK", "0") or 0) == 0:
                print(f"Unsloth: context parallel runs this model with {attention} attention.")
    check(
        query_from(layout, trainer_cls, model, args, cp, cp_backend, optimizer, peft_config),
        cells = cells,
    )


def markdown_table(kind = "rules") -> str:
    """kind: rules (refusals), features (declarations) or cells (supported compositions + evidence)."""
    if kind == "features":
        lines = [
            "| feature | kind | mesh | consumes | uses | produces | hooks | owns alone | scope | module |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for f in FEATURES:
            cols = [
                ", ".join(x) or "-"
                for x in (f.mesh, f.consumes, f.uses, f.produces, f.hooks, f.exclusive)
            ]
            lines.append(
                f"| {f.name} | {f.kind} | " + " | ".join(cols) + f" | {f.scope} | {f.module} |"
            )
        return "\n".join(lines)
    if kind == "cells":
        lines = [
            "| cell | covers | parity | engagement | compile | note |",
            "|---|---|---|---|---|---|",
        ]
        for c in CELLS:
            covers = "; ".join(f"{k} {'/'.join(map(str, v))}" for k, v in c.match.items())
            lines.append(
                f"| {c.name} | {covers} | {c.parity or 'missing'} | {c.engagement or 'missing'} | "
                f"{c.compile or 'missing'} | {c.note or '-'} |"
            )
        return "\n".join(lines)
    lines = ["| axis | refused cell | why | instead |", "|---|---|---|---|"]
    for rule in RULES:
        lines.append(f"| {rule.axis} | {rule.when} | {rule.reason} | {rule.alternative} |")
    return "\n".join(lines)
