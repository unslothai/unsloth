# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LoRA jobs trained together on one base via fused multi-LoRA kernels; each member keeps its own
dataset, rank, alpha, LR, epochs, seed, optimizer and output; events carry member_run_id."""

from __future__ import annotations

import copy
import math
import os
import queue
import shutil
import time
import traceback
import types
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

from loggers import get_logger

logger = get_logger(__name__)

_DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# Copied from unsloth.models._utils.EMBEDDING_MODULES, not imported, so the route never loads unsloth.
_EMBEDDING_TARGETS = frozenset(("embed_tokens", "lm_head"))


def embedding_targets(target_modules) -> list[str]:
    """Targets the single job trains fully (modules_to_save); batched LoRA cannot."""
    if isinstance(target_modules, str):
        target_modules = [target_modules]
    return [
        m
        for m in target_modules or ()
        if isinstance(m, str) and m.rsplit(".", 1)[-1] in _EMBEDDING_TARGETS
    ]


@dataclass
class _Member:
    slot: int
    run_id: str
    config: dict
    tokenizer: Any = None
    rows: list = field(default_factory = list)
    # Per packed row, its documents' lengths; empty when unpacked.
    seq_lengths: list = field(default_factory = list)
    output_dir: str = ""
    total_steps: int = 0
    steps_per_epoch: int = 1
    step: int = 0
    num_tokens: int = 0
    windows: Optional[Iterator] = None
    optimizer: Any = None
    scheduler: Any = None
    params: list = field(default_factory = list)
    done: bool = False
    row_bound: Optional[int] = None
    # Share of the dataset the bound kept: epoch counts passes over the whole dataset, as alone.
    kept_row_fraction: float = 1.0


def _adam_betas(config: dict) -> tuple[float, float]:
    beta1, beta2 = config.get("adam_beta1"), config.get("adam_beta2")
    return (0.9 if beta1 is None else float(beta1), 0.999 if beta2 is None else float(beta2))


def _send(
    event_queue,
    kind: str,
    member: Optional[_Member] = None,
    **payload,
) -> None:
    event = {"type": kind, **payload, "ts": time.time()}
    if member is not None:
        event["member_run_id"] = member.run_id
    event_queue.put(event)


def _new_trainer():
    from core.training.trainer import UnslothTrainer
    return UnslothTrainer()


def _detect_model(trainer, config: dict, hf_token) -> None:
    from core.training import worker

    model_load_name = worker._resolve_cached_model_load_name(config)
    local_only = worker._model_local_files_only(config)
    worker._pre_detect_training_model(
        trainer,
        config,
        config["model_name"],
        hf_token,
        model_load_name,
        local_only,
        None if local_only else config.get("model_revision"),
    )


def _member_row_bound(trainer, config: dict) -> Optional[int]:
    """The single job's max_steps row bound, from the probed branch as worker.py derives it."""
    from core.training.dataset_bounds import max_train_rows_for_config

    raw_text = (
        config.get("training_type") == "Continued Pretraining" or config.get("format_type") == "raw"
    )
    never_packs = bool(getattr(trainer, "_audio_type", None)) or (
        bool(getattr(trainer, "is_vlm", False) or getattr(trainer, "is_audio_vlm", False))
        and not raw_text
    )
    # The batched route admits one GPU and no data-parallel launch.
    return max_train_rows_for_config(config, branch_never_packs = never_packs, world_size = 1)


def _record_row_bound(member: _Member) -> bool:
    from core.training.dataset_bounds import record_row_bound
    try:
        os.makedirs(member.output_dir, exist_ok = True)
    except OSError:
        return False
    return record_row_bound(
        member.output_dir, member.row_bound, member.config.get("random_seed", 3407)
    )


def _format_dataset(
    trainer,
    config: dict,
    hf_token,
    max_train_rows: Optional[int] = None,
):
    from core.training import worker

    hf_dataset = config.get("hf_dataset", "")
    result = trainer.load_and_format_dataset(
        dataset_source = hf_dataset if hf_dataset and hf_dataset.strip() else None,
        format_type = config.get("format_type", ""),
        prefer_native_alpaca = config.get("prefer_native_alpaca", False),
        local_datasets = config.get("local_datasets") or None,
        custom_format_mapping = config.get("custom_format_mapping"),
        subset = config.get("subset"),
        train_split = config.get("train_split", "train"),
        dataset_slice_start = config.get("dataset_slice_start"),
        dataset_slice_end = config.get("dataset_slice_end"),
        s3_config = config.get("s3_config"),
        dataset_local_files_only = worker._dataset_local_files_only(config),
        dataset_local_path = config.get("dataset_snapshot_path"),
        dataset_revision = config.get("dataset_revision"),
        hf_token = hf_token,
        max_train_rows = max_train_rows,
        max_train_rows_seed = config.get("random_seed", 3407),
    )
    if result is None:
        raise RuntimeError(trainer.training_progress.error or "Failed to load dataset")
    return result[0] if isinstance(result, tuple) else result


def _load_base(trainer, config: dict, hf_token, event_queue) -> Optional[bool]:
    """The single job's LoRA load; returns the effective 4-bit flag, or None when stopped."""
    from core.training import worker
    from utils.hf_xet_fallback import start_watchdog

    model_name = config["model_name"]
    model_load_name = worker._resolve_cached_model_load_name(config)
    local_only = worker._model_local_files_only(config)
    base_error = worker._adapter_base_changed_error(config) or worker._escaping_weights_error(
        config
    )
    if base_error:
        raise RuntimeError(base_error)
    event_queue.put({"type": "model_load_started", "ts": time.time()})
    watchdog = start_watchdog(
        repo_ids = [model_name],
        on_stall = lambda msg: event_queue.put({"type": "stall", "message": msg, "ts": time.time()}),
        xet_disabled = os.environ.get("HF_HUB_DISABLE_XET") == "1",
    )

    def report_repo(repo_id):
        if not os.path.isdir(os.path.expanduser(repo_id)):
            event_queue.put({"type": "model_load_resolved", "repo_id": repo_id, "ts": time.time()})

    try:
        load_in_4bit = worker._effective_training_load_in_4bit(config, model_load_name, hf_token)
        success = trainer.load_model(
            on_model_resolved = report_repo,
            model_name = model_name,
            max_seq_length = config["max_seq_length"],
            load_in_4bit = load_in_4bit,
            full_finetuning = False,
            hf_token = hf_token,
            trust_remote_code = config.get("trust_remote_code", False),
            gpu_ids = config.get("resolved_gpu_ids"),
            model_load_name = model_load_name,
            local_files_only = local_only,
            actual_model_repo_id = config.get("actual_model_repo_id"),
            model_revision = None if local_only else config.get("model_revision"),
            use_gradient_checkpointing = config.get("gradient_checkpointing", "unsloth"),
            offload_layers = config.get("offload_layers") or 0,
            prefetch_depth = config.get("prefetch_depth", 2),
            offload_plan_shape = (
                _batched_offload_plan_shape(config)
                if config.get("_batched_offload_plan")
                else worker._offload_plan_shape(config)
            ),
        )
    finally:
        watchdog.set()
        event_queue.put({"type": "model_load_completed", "ts": time.time()})
    if trainer.should_stop:
        return None
    if not success:
        raise RuntimeError(
            worker._with_vram_budget_hint(
                config, trainer.training_progress.error or "Failed to load model"
            )
        )
    worker._emit_resource_provenance(
        event_queue,
        config,
        trainer.model,
        model_load_target = model_load_name,
        model_load_in_4bit = load_in_4bit,
        dataset_loaded_from_exact_snapshot = bool(
            getattr(trainer, "dataset_loaded_from_exact_snapshot", False)
        ),
    )
    return load_in_4bit


MOE_COUNT_KEYS = (
    "num_experts",
    "n_routed_experts",
    "num_local_experts",
    "moe_num_experts",
    "num_routed_experts",
)
_MOE_SUB_CONFIGS = ("text_config", "ffn_config")


def _config_field(config, key):
    return config.get(key) if isinstance(config, dict) else getattr(config, key, None)


def _has_experts(count) -> bool:
    if isinstance(count, (list, tuple)):
        return any(_has_experts(c) for c in count)
    return isinstance(count, int) and not isinstance(count, bool) and count > 0


def moe_config(config) -> bool:
    stack, seen = [config], set()
    while stack:
        cfg = stack.pop()
        if cfg is None or id(cfg) in seen:
            continue
        seen.add(id(cfg))
        if any(_has_experts(_config_field(cfg, k)) for k in MOE_COUNT_KEYS):
            return True
        stack.extend(_config_field(cfg, k) for k in _MOE_SUB_CONFIGS)
    return False


def _is_moe(model) -> bool:
    return moe_config(getattr(model, "config", None))


# Fused-expert families checked batched vs alone; other MoE layouts train alone.
BATCHED_MOE_MODEL_TYPES = frozenset({"qwen3_moe", "qwen3_5_moe", "qwen3_5_moe_text"})


def _moe_refusal(model) -> Optional[str]:
    if not _is_moe(model):
        return None
    config = getattr(model, "config", None)
    configs = [c for c in (config, getattr(config, "text_config", None)) if c is not None]
    if not any(getattr(c, "model_type", None) in BATCHED_MOE_MODEL_TYPES for c in configs):
        return "Batched training does not support this MoE model; train these jobs one at a time."
    if any(getattr(c, "output_router_logits", False) for c in configs):
        # The router's load-balancing loss would average every job's tokens together.
        return "Batched training does not support a router auxiliary loss; train these jobs one at a time."
    return None


def _expert_targets(model, target_modules) -> Optional[list[str]]:
    """The fused expert parameters the lone job's get_peft_model adds as PEFT target_parameters."""
    if not _is_moe(model):
        return None
    from unsloth.models._utils import get_moe_target_modules, get_moe_target_parameters

    if get_moe_target_modules(model, target_modules):
        raise RuntimeError(
            "Batched training does not support per-expert LoRA modules; train these jobs one at a time."
        )
    return get_moe_target_parameters(model, target_modules) or None


_SSM_CLASS_TAGS = ("mamba", "ssm", "shortconv", "short_conv", "hymba")


def _has_ssm_mixer(model) -> bool:
    """A Mamba / SSM / short-conv mixer; Gated DeltaNet (Qwen3.5 linear attention) is checked batched and passes."""
    return any(
        any(tag in type(module).__name__.lower() for tag in _SSM_CLASS_TAGS)
        for module in model.modules()
    )


def _has_conv1d(model) -> bool:
    """transformers' Conv1D (GPT-2, GPT-1, ImageGPT): weight is (in, out) and there is no in_features."""
    return any(
        type(module).__name__ == "Conv1D" and hasattr(module, "nf") and hasattr(module, "nx")
        for module in model.modules()
    )


def _lone_target_modules(target_modules):
    """What the lone job's prepare_model_for_training hands get_peft_model as target_modules."""
    if isinstance(target_modules, str):
        target_modules = [target_modules]
    target_modules = list(target_modules or [])
    if target_modules == ["all-linear"]:
        return "all-linear"
    return [m for m in target_modules if m != "all-linear"] or list(_DEFAULT_TARGETS)


def _resolve_targets(model, target_modules) -> list[str]:
    """PEFT leaf names: a list or the Studio default; all-linear skips only the output head."""
    if isinstance(target_modules, str):
        target_modules = [target_modules]
    target_modules = list(target_modules or [])
    # As the single job: explicit names beside "all-linear" win; "all-linear" alone means every linear layer.
    explicit = [m for m in target_modules if m != "all-linear"]
    if explicit or not target_modules:
        return explicit or list(_DEFAULT_TARGETS)
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    names = {
        name.rsplit(".", 1)[-1]
        for name, module in model.named_modules()
        if name
        and module is not head
        and hasattr(module, "in_features")
        and hasattr(module, "weight")
        and not list(module.children())
    }
    return sorted(names)


def _export_targets(model, injected: list) -> list[str]:
    """Leaf names (PEFT matches by suffix), unless a leaf also names an unwrapped layer; then full paths."""
    wrapped = set(injected)
    leaves = {name.rsplit(".", 1)[-1] for name in wrapped}
    for name, _ in model.named_modules():
        if name in wrapped or name.rsplit(".", 1)[-1] not in leaves:
            continue
        if not any(name.startswith(w + ".") for w in wrapped):
            return sorted(wrapped)
    return sorted(leaves)


def _multi_lora_layers(model):
    from unsloth.kernels.multi_lora import _layers
    return _layers(model)


def _routed_modules(model):
    """The modules a forward calls: dense LoRA layers and expert containers (their stacks are not modules)."""
    from unsloth.kernels import multi_lora

    # Unsloth releases before the expert kernel still batch dense jobs.
    kinds = tuple(
        k for k in (multi_lora.MultiLoraLinear, getattr(multi_lora, "MultiLoraExperts", None)) if k
    )
    return [(n, m) for n, m in model.named_modules() if isinstance(m, kinds)]


# As get_peft_regex's vision_tags: a text forward never reaches these, and alone they stay untrained too.
_VISION_TAGS = ("vision", "image", "visual", "patch")


def _seed_adapter(model, slot: int, seed: int) -> None:
    """Kaiming A from the member's own seed, B zero: the same init whatever the batch order."""
    import torch

    generator = torch.Generator().manual_seed(int(seed))
    with torch.no_grad():
        for _, layer in _multi_lora_layers(model):
            shape = layer.lora_A[slot].shape
            # An expert stack (E, r, in) inits each expert as PEFT does its (E*r, in) matrix: fan_in = in.
            A = torch.empty((math.prod(shape[:-1]), shape[-1]), dtype = torch.float32)
            torch.nn.init.kaiming_uniform_(A, a = math.sqrt(5), generator = generator)
            layer.lora_A[slot].copy_(A.view(shape))
            layer.lora_B[slot].zero_()


def _enable_training(model, gradient_checkpointing, max_seq_length: int) -> None:
    """What get_peft_model does for checkpointing on a LoRA model, minus the PEFT wrapper."""
    from unsloth.models._utils import (
        apply_unsloth_gradient_checkpointing,
        prepare_model_for_kbit_training,
    )

    dtype = model.get_input_embeddings().weight.dtype
    gradient_checkpointing = apply_unsloth_gradient_checkpointing(
        gradient_checkpointing, max_seq_length, dtype
    )
    model._unsloth_gradient_checkpointing = gradient_checkpointing
    prepare_model_for_kbit_training(
        model, use_gradient_checkpointing = gradient_checkpointing, use_reentrant = True
    )
    for_training = getattr(model, "for_training", None)
    if callable(for_training):
        for_training(use_gradient_checkpointing = gradient_checkpointing)
    else:
        model.train()


def _model_device(model):
    """Where the layers run. On a full card the input embedding stays in host RAM (offload_embedding = "auto")."""
    device = model.get_input_embeddings().weight.device
    if device.type != "cpu":
        return device
    return next(
        (p.device for p in model.parameters() if p.device.type not in ("cpu", "meta")), device
    )


def _check_routed(model, device) -> None:
    """One tiny forward must reach every injected layer, else the patched forwards bypass them."""
    import torch
    from unsloth.kernels.multi_lora import set_multi_lora_batch

    layers = _routed_modules(model)
    hits = set()
    handles = [
        layer.register_forward_hook(lambda m, i, o, name = name: hits.add(name))
        for name, layer in layers
    ]
    try:
        ids = torch.zeros(1, 2, dtype = torch.long, device = device)
        set_multi_lora_batch(model, torch.zeros(1, dtype = torch.long, device = device), seq_len = 2)
        # No grad here, so checkpointed layers warn that their inputs need none.
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            model(input_ids = ids, attention_mask = torch.ones_like(ids), use_cache = False)
    finally:
        for handle in handles:
            handle.remove()
        for _, layer in _multi_lora_layers(model):
            layer.batch = layer.seen = layer.trained = None
    missed = [
        name
        for name, _ in layers
        if name not in hits and not any(tag in name.lower() for tag in _VISION_TAGS)
    ]
    if missed:
        raise RuntimeError(
            f"Batched training cannot run on this model: its forward skips {len(missed)} adapter "
            f"layers (e.g. {missed[0]})."
        )


def _text_tokenizer(tokenizer):
    """A vision model's processor reads a text-only call's first argument as images; the single job unwraps it."""
    from transformers import ProcessorMixin

    if isinstance(tokenizer, ProcessorMixin) and hasattr(tokenizer, "tokenizer"):
        return tokenizer.tokenizer
    return tokenizer


def _member_tokenizer(tokenizer, model_name: str, final_format: str):
    from utils.datasets.chat_templates import get_training_chat_template
    if getattr(tokenizer, "chat_template", None) or final_format not in (
        "alpaca",
        "chatml_messages",
        "chatml_conversations",
    ):
        return tokenizer
    return get_training_chat_template(copy.deepcopy(tokenizer), model_name, final_format)


def _is_raw_text(final_format: str, config: dict) -> bool:
    return final_format == "raw_text" or config.get("format_type") == "raw"


def _token_rows(rows) -> list:
    """One int32 array per row, not a list of Python ints (9x the host RAM)."""
    import numpy as np
    return [np.asarray(x, dtype = np.int32) for x in rows]


def _column_rows(dataset, name: str) -> list:
    """A token column as int32 rows sliced from one buffer, never as Python ints."""
    import numpy as np
    import pyarrow as pa

    column = dataset.with_format("arrow")[name]
    if isinstance(column, pa.ChunkedArray):
        column = column.combine_chunks() if column.num_chunks else pa.array([], column.type)
    if not hasattr(column, "offsets"):
        return _token_rows(column.to_pylist())
    column = column.cast(pa.list_(pa.int32()))
    # A sliced ListArray keeps its offsets into the whole child array.
    offsets = column.offsets.to_numpy()
    values = column.values.to_numpy(zero_copy_only = False)
    return [values[a:b] for a, b in zip(offsets[:-1].tolist(), offsets[1:].tolist())]


def _tokenize_member(
    dataset_info,
    tokenizer,
    config: dict,
    model_name: str,
    max_length: int,
    vocab_size = None,
    wrapped: bool = False,
):
    """(tokenizer to save, [(input_ids, labels)]) with the single SFT path's tokenization and masking."""
    from datasets import Dataset

    from utils.datasets.completion_masking import (
        apply_completion_masking,
        count_truncated_drops,
        truncated_drop_cause,
    )
    from utils.datasets.online_tokenization import (
        build_tokenizing_transform,
        first_sample_text,
        resolve_add_special_tokens,
    )
    from utils.datasets.pretokenized import (
        PRETOKENIZED_FORMAT,
        _collator_masks_user_labels,
        prepare_pretokenized_dataset,
    )

    dataset = dataset_info["dataset"] if isinstance(dataset_info, dict) else dataset_info
    final_format = (
        str(dataset_info.get("final_format", "")).lower() if isinstance(dataset_info, dict) else ""
    )
    member_tok = _member_tokenizer(tokenizer, model_name, final_format)
    labels = None
    if final_format == PRETOKENIZED_FORMAT:
        # The lone job's checks (ids inside the vocabulary, mask and label lengths) and truncation: a bad
        # dataset then fails only its own member, never the shared forward.
        dataset = prepare_pretokenized_dataset(
            dataset, max_seq_length = max_length, vocab_size = vocab_size
        )
        masks = "assistant_masks" in dataset.column_names
        input_ids = [x[:max_length] for x in _column_rows(dataset, "input_ids")]
        if "labels" in dataset.column_names:
            labels = [x[:max_length] for x in _column_rows(dataset, "labels")]
            if not _collator_masks_user_labels():
                masks = False
        if masks:
            import numpy as np

            # TRL's collator trains only the assistant tokens, on top of user labels before TRL 1.7.
            labels = [
                np.where(mask[: len(row)] != 0, row[: len(mask)], -100).astype(np.int32)
                for row, mask in zip(
                    labels if labels is not None else input_ids,
                    _column_rows(dataset, "assistant_masks"),
                )
            ]
    else:
        add_special_tokens = resolve_add_special_tokens(
            member_tok, first_sample_text(dataset, "text")
        )
        texts = list(dataset["text"])
        if wrapped:
            # Wrapped packing carries a long document into the next row, so it is not cut here.
            encoded = member_tok(texts, add_special_tokens = add_special_tokens)
        else:
            encode = build_tokenizing_transform(member_tok, "text", max_length, add_special_tokens)
            encoded = encode({"text": texts})
        input_ids = _token_rows(encoded["input_ids"])
        del encoded, texts
    raw = _is_raw_text(final_format, config)
    if labels is None and config.get("train_on_completions") and not raw:

        def build_masker(holder, **kwargs):
            from unsloth.chat_templates import train_on_responses_only

            kwargs.pop("num_proc", None)
            masker = train_on_responses_only(
                None, tokenizer = holder.processing_class, return_function = True, **kwargs
            )
            holder.train_dataset = holder.train_dataset.map(masker, batched = True)
            return holder

        holder, applied = apply_completion_masking(
            types.SimpleNamespace(
                processing_class = member_tok,
                train_dataset = Dataset.from_dict({"input_ids": input_ids}),
                eval_dataset = None,
            ),
            model_name,
            build_masker,
            notify = lambda level, message: (logger.info if level == "info" else logger.warning)(
                message
            ),
            dataset_template = dataset_info.get("dataset_template")
            if isinstance(dataset_info, dict)
            else None,
        )
        if applied:
            labels = _column_rows(holder.train_dataset, "labels")
            kept = [i for i, row in enumerate(labels) if (row[1:] != -100).any()]
            dropped = len(labels) - len(kept)
            drop_pct = round(100 * dropped / len(labels), 1) if labels else 0
            if not kept or drop_pct > 30:
                cut = count_truncated_drops(input_ids, [input_ids[i] for i in kept], max_length)
                cause = truncated_drop_cause(cut, dropped, max_length) or (
                    "The usual cause is that this model's response template was not found in the "
                    "formatted samples, so 'Train on completions' should be turned off for this "
                    "dataset."
                )
                raise ValueError(
                    f"{dropped}/{len(labels)} samples ({drop_pct}%) were dropped after applying "
                    f"'Train on completions': after masking, those rows had no trainable response "
                    f"tokens left. {cause}"
                )
            input_ids = [input_ids[i] for i in kept]
            labels = [labels[i] for i in kept]
    if labels is None:
        # Nothing writes to a row, so labels equal to the ids share their array.
        labels = input_ids
    rows = [(ids, lab) for ids, lab in zip(input_ids, labels) if len(ids) > 1]
    if not rows:
        raise ValueError("The dataset has no rows to train on after tokenization.")
    return member_tok, rows


def _windows(n_rows: int, batch_size: int, grad_accum: int, seed: int):
    """Endless (epoch, [microbatch row indices] * <= grad_accum); windows never span an epoch."""
    import torch

    epoch = 0
    while True:
        order = torch.randperm(n_rows, generator = torch.Generator().manual_seed(seed + epoch))
        order = order.tolist()
        micro = [order[i : i + batch_size] for i in range(0, n_rows, batch_size)]
        for i in range(0, len(micro), grad_accum):
            yield epoch, micro[i : i + grad_accum]
        epoch += 1


def _member_scheduler(config: dict, lr: float, total_steps: int):
    """The single job's schedule for this member, on a stand-in optimizer: it only yields learning rates."""
    import torch
    from transformers import get_scheduler

    warmup_ratio, warmup_steps = config.get("warmup_ratio"), config.get("warmup_steps")
    if warmup_ratio is not None:
        warmup = math.ceil(total_steps * float(warmup_ratio))
    elif warmup_steps is not None:
        warmup = int(warmup_steps)
    else:
        warmup = 5
    stand_in = torch.optim.SGD([torch.zeros(1, requires_grad = True)], lr = lr)
    return get_scheduler(
        config.get("lr_scheduler_type", "linear") or "linear",
        stand_in,
        num_warmup_steps = warmup,
        num_training_steps = total_steps,
    )


class _PerMemberLR:
    """Steps every member's own schedule and writes its rate into that member's parameter group."""

    def __init__(self, optimizer, schedulers: list):
        self.optimizer = optimizer
        self.schedulers = schedulers
        # fp16 members that overflowed keep their rate, as the single job's skipped step does.
        self.skip = set()
        self._apply()

    def _apply(self) -> None:
        for group, scheduler in zip(self.optimizer.param_groups, self.schedulers):
            group["lr"] = scheduler.get_last_lr()[0]

    def step(self) -> None:
        for slot, scheduler in enumerate(self.schedulers):
            if slot not in self.skip:
                scheduler.step()
        self._apply()

    def get_last_lr(self) -> list:
        return [group["lr"] for group in self.optimizer.param_groups]

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
        pass


class _MemberLossScale:
    """Per-member fp16 loss scale with GradScaler's rules: a shared one lets one member's overflow skip every step."""

    def __init__(
        self,
        members: int,
        init_scale: float = 2.0**16,
        growth_interval: int = 2000,
    ):
        self.scale = [init_scale] * members
        self.good_steps = [0] * members
        self.growth_interval = growth_interval

    def grad_scale(self, adapter_ids, device):
        """GradScaler's loss scaling per row or token, in fp32: a logit's gradient comes only from its member's loss."""
        import torch

        scale = torch.tensor(self.scale, dtype = torch.float32, device = device)
        return scale[adapter_ids.to(device).clamp_min(0)]

    def unscale_(self, slot: int, params: list) -> bool:
        """Unscales the member's gradients; False (and its gradients dropped) when any is not finite."""
        import torch

        grads = [p.grad for p in params if p.grad is not None]
        finite = True
        if grads:
            torch._foreach_mul_(grads, 1.0 / self.scale[slot])
            # One host read per member, not one per tensor.
            flags = [torch.isfinite(g).all().to(grads[0].device) for g in grads]
            finite = bool(torch.stack(flags).all())
        if finite:
            self.good_steps[slot] += 1
            if self.good_steps[slot] == self.growth_interval:
                self.scale[slot] *= 2.0
                self.good_steps[slot] = 0
        else:
            self.scale[slot] *= 0.5
            self.good_steps[slot] = 0
            for p in params:
                p.grad = None
        return finite


def _hidden_state_head(model):
    try:
        from unsloth.models._fused_rl_logprobs import fused_head
        head, transforms, reason = fused_head(model)
    except Exception as exc:
        head, reason = None, exc
    if head is None:
        logger.info("Batched training: loss from full logits (%s)", reason)
        return None
    return head, transforms


def _returns_hidden_states(model, out, head) -> bool:
    """Whether ``out`` is hidden states; a forward that ignores UNSLOTH_RETURN_HIDDEN_STATES returns logits."""
    try:
        from unsloth.models.rl_replacements import _unsloth_pref_returns_hidden_states
        return bool(_unsloth_pref_returns_hidden_states(model, out, head.weight))
    except Exception:
        return False


def _fp16_loss_scale(fp16: bool, members: int) -> Optional[_MemberLossScale]:
    return _MemberLossScale(members) if fp16 else None


def _packs(model) -> bool:
    """Whether the single job packs here (unsloth.trainer blocklist, packed-kwargs and hybrid varlen gates)."""
    try:
        from unsloth import trainer as unsloth_trainer
        from unsloth.utils.packing import _enable_hf_packed_attention, mark_allow_overlength

        if getattr(model.config, "is_encoder_decoder", False) or any(
            t in unsloth_trainer.PADDING_FREE_BLOCKLIST
            for t in unsloth_trainer.get_transformers_model_type(model.config)
        ):
            return False
        if not unsloth_trainer._forward_accepts_packing_kwargs(model):
            return False
        # Gated DeltaNet / conv state would carry from one document into the next without the varlen kernels.
        if unsloth_trainer._is_hybrid_linear_attention_model(
            model
        ) and not unsloth_trainer.patch_hybrid_linear_attention_varlen(model):
            return False
        mark_allow_overlength(model)
        _enable_hf_packed_attention()
        try:
            # Probe the mask packed rows train with: OPT / XGLM / BioGPT build theirs without position_ids.
            from unsloth.utils.packing import _install_packed_mask_position_ids
        except ImportError:
            pass
        else:
            _install_packed_mask_position_ids(model)
        if not _packed_forward_isolated(model):
            # Members share a row, so a leak here would mix jobs, not just one job's documents.
            logger.warning(
                "Batched training: packed documents are not isolated on this model; not packing"
            )
            return False
    except Exception as exc:
        logger.info("Batched training: packing unavailable (%s)", exc)
        return False
    return True


def _packed_forward_isolated(model) -> bool:
    """Measured: Qwen3.5 on transformers 5.3 passes every static check yet its full attention crossed documents."""
    import torch

    embeddings = model.get_input_embeddings()
    device, vocab = _model_device(model), embeddings.num_embeddings
    generator = torch.Generator().manual_seed(0)
    first = torch.randint(0, vocab, (48,), generator = generator).to(device)
    second = torch.randint(0, vocab, (32,), generator = generator).to(device)

    def logits(ids, lengths):
        positions = torch.cat([torch.arange(n) for n in lengths]).to(device)
        out = model(
            input_ids = ids[None],
            position_ids = positions[None],
            packed_seq_lengths = torch.tensor(lengths, dtype = torch.int32, device = device),
            use_cache = False,
        ).logits
        return out[0, -len(second) :].float()

    training = model.training
    model.eval()
    try:
        with torch.no_grad():
            alone = logits(second, [len(second)])
            packed = logits(torch.cat([first, second]), [len(first), len(second)])
    finally:
        model.train(training)
    return bool((packed - alone).abs().mean() <= 0.05 * alone.abs().mean())


def _pack_num_proc(tokenizer, trainer = None) -> Optional[int]:
    """The single job's packing workers: TRL packs each worker's shard on its own, so the count moves the rows."""
    from core.training.trainer import _block_swap_engaged, _tokenizer_blocks_map_workers
    from utils.datasets.online_tokenization import host_memory_fork_veto
    from utils.hardware import dataset_map_num_proc
    from utils.hardware.hardware import _shared_policy

    # The pool forks the loaded base model, as the single job's tokenize pool does.
    fork_veto = host_memory_fork_veto(_block_swap_engaged(trainer)) if trainer is not None else None
    if fork_veto:
        logger.info("Packing in process: %s", fork_veto)

    count = dataset_map_num_proc(
        1 if (_tokenizer_blocks_map_workers(tokenizer) or fork_veto) else None,
        serial_as_none = False,
    )
    # The same loader as the tokenize pool: `import unsloth.dataset_num_proc` would run the package
    # __init__ (torch patches, the model stack) and fails outright on an install without unsloth_zoo.
    policy = _shared_policy()
    if policy is None:
        return None if count is None or count <= 1 else count
    return policy.get_dataset_num_proc(count)


def _pack_rows(
    rows: list,
    max_length: int,
    num_proc: Optional[int] = None,
    wrapped: bool = False,
) -> tuple[list, list]:
    """The single job's packing (wrapped, else TRL's default strategy) of one member's documents into rows of max_length."""
    import dataclasses
    import inspect

    from datasets import Dataset
    from trl import SFTConfig
    from trl.data_utils import pack_dataset

    dataset = Dataset.from_dict({"input_ids": [r[0] for r in rows], "labels": [r[1] for r in rows]})
    try:
        from unsloth_zoo.dataset_utils import same_rows_when_packed
    except ImportError:
        pass  # an older unsloth_zoo: the single job's rows depend on its workers too
    else:
        dataset = same_rows_when_packed(dataset)
    if "strategy" in inspect.signature(pack_dataset).parameters:
        strategy = next(
            (f.default for f in dataclasses.fields(SFTConfig) if f.name == "packing_strategy"),
            "bfd",
        )
        if wrapped:
            strategy = "wrapped"
        packed = pack_dataset(
            dataset, max_length, strategy = strategy, map_kwargs = {"num_proc": num_proc}
        )
    else:
        packed = pack_dataset(dataset, max_length, map_kwargs = {"num_proc": num_proc})
    ids = _column_rows(packed, "input_ids")
    # Wrapped packing (also TRL < 0.20's only strategy) keeps no boundaries: one sequence per row, as the single job trains it.
    lengths = (
        [list(n) for n in packed["seq_lengths"]]
        if "seq_lengths" in packed.column_names
        else [[len(x)] for x in ids]
    )
    return list(zip(ids, _column_rows(packed, "labels"))), lengths


def _collate_packed(rows: list, slots: list, lengths: list) -> dict:
    """One padding-free row as the single job packs it, each token routed to its member, no label across packed sequences."""
    import numpy as np
    import torch

    seq = [n for row in lengths for n in row]
    input_ids = torch.tensor(np.concatenate([ids for ids, _ in rows]), dtype = torch.long)
    labels = torch.tensor(np.concatenate([lab for _, lab in rows]), dtype = torch.long)
    sizes = torch.tensor(seq, dtype = torch.long)
    starts = torch.cumsum(sizes, 0) - sizes
    labels[starts[1:]] = -100
    position_ids = torch.arange(len(input_ids)) - torch.repeat_interleave(starts, sizes)
    adapter_ids = torch.repeat_interleave(
        torch.tensor(slots, dtype = torch.long), torch.tensor([len(ids) for ids, _ in rows])
    )
    return {
        "input_ids": input_ids[None],
        "labels": labels[None],
        "position_ids": position_ids[None],
        "packed_seq_lengths": sizes.to(torch.int32),
        "adapter_ids": adapter_ids[None],
    }


def _collate(rows: list, slots: list, pad_id: int) -> dict:
    import torch

    T = max(len(ids) for ids, _ in rows)
    input_ids = torch.full((len(rows), T), pad_id, dtype = torch.long)
    labels = torch.full((len(rows), T), -100, dtype = torch.long)
    attention = torch.zeros((len(rows), T), dtype = torch.long)
    for i, (ids, lab) in enumerate(rows):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        labels[i, : len(lab)] = torch.tensor(lab)
        attention[i, : len(ids)] = 1
    return {
        "input_ids": input_ids,
        "attention_mask": attention,
        "labels": labels,
        "adapter_ids": torch.tensor(slots, dtype = torch.long),
    }


def _prune_checkpoints(output_dir: str, limit) -> None:
    if not limit or limit <= 0:
        return
    steps = sorted(
        int(p.name.removeprefix("checkpoint-"))
        for p in Path(output_dir).glob("checkpoint-*")
        if p.is_dir() and not p.is_symlink() and p.name.removeprefix("checkpoint-").isdigit()
    )
    for step in steps[:-limit]:
        shutil.rmtree(os.path.join(output_dir, f"checkpoint-{step}"), ignore_errors = True)


def _unique_output_dir(config: dict, model_name: str, taken: set) -> str:
    from utils.paths import resolve_output_dir
    from utils.training_runs import build_default_output_dir_name

    explicit = config.get("output_dir")
    stamp = int(time.time())
    for attempt in range(1000):
        if explicit:
            name = explicit if attempt == 0 else f"{explicit}-{attempt}"
        else:
            # A later timestamp, not a suffix: the folder name is parsed back by its trailing timestamp.
            name = build_default_output_dir_name(
                model_name, config.get("project_name"), timestamp = stamp + attempt
            )
        path = str(resolve_output_dir(name))
        if path not in taken and not os.path.exists(path):
            taken.add(path)
            return path
    raise RuntimeError("Could not reserve an output folder for a batched job.")


def _export(
    model,
    member: _Member,
    trainer,
    targets: list,
    use_rslora: bool,
    path: str = "",
    target_parameters: Optional[list] = None,
) -> None:
    from peft import LoraConfig
    from safetensors.torch import save_file

    from core.training.trainer import UnslothTrainer
    from unsloth.kernels.multi_lora import adapter_state_dict
    from utils.paths import ensure_dir

    path = path or member.output_dir
    ensure_dir(Path(path))
    state = {
        k: v.detach().to("cpu").contiguous()
        for k, v in adapter_state_dict(model, member.slot).items()
    }
    save_file(
        state,
        os.path.join(path, "adapter_model.safetensors"),
        metadata = {"format": "pt"},
    )
    LoraConfig(
        r = int(member.config.get("lora_r", 16)),
        lora_alpha = member.config.get("lora_alpha", 16),
        lora_dropout = 0.0,
        bias = "none",
        target_modules = targets,
        **({"target_parameters": list(target_parameters)} if target_parameters else {}),
        use_rslora = use_rslora,
        task_type = "CAUSAL_LM",
        base_model_name_or_path = getattr(model.config, "_name_or_path", None),
    ).save_pretrained(path)
    member.tokenizer.save_pretrained(path)
    UnslothTrainer._patch_adapter_config(trainer, path)


def _status_forwarder(event_queue):
    from core.training.worker import _send_status

    sent: set = set()

    def forward(progress) -> None:
        if progress.status_message:
            _send_status(event_queue, progress.status_message)
        for message in progress.warnings:
            if message not in sent:
                sent.add(message)
                event_queue.put({"type": "warning", "message": message, "ts": time.time()})

    return forward


def _start_stop_reader(stop_queue, inbox: "queue.Queue", trainer) -> None:
    from utils.account_context import account_thread
    def read():
        while True:
            try:
                message = stop_queue.get(timeout = 1.0)
            except queue.Empty:
                continue
            except (EOFError, OSError, ValueError):
                return
            if not isinstance(message, dict):
                continue
            if message.get("type") == "stop":
                trainer.should_stop = True
                trainer.save_on_stop = bool(message.get("save", True))
            if message.get("type") in ("stop", "stop_member"):
                inbox.put(message)

    account_thread(target = read, daemon = True).start()


def _oom_message(exc: BaseException) -> Optional[str]:
    text = str(exc).lower()
    if "out of memory" in text or type(exc).__name__ == "OutOfMemoryError":
        return (
            "GPU ran out of VRAM while training the batched jobs.\n"
            "To fix: reduce max_seq_length or the batch size of the queued jobs."
        )
    return None


def run_multi_lora_training(event_queue: Any, stop_queue: Any, config: dict) -> None:
    """Worker entry for ``config["batch_members"]`` (same event and stop contract as one job)."""
    members = [
        _Member(slot = -1, run_id = m["run_id"], config = m["config"]) for m in config["batch_members"]
    ]
    session: dict = {}
    attempt_config = config
    for attempt in range(2):
        retry = False
        try:
            _run(event_queue, stop_queue, attempt_config, members, session)
            return
        except Exception as exc:
            retry = attempt == 0 and _retries_with_batched_offload_plan(
                exc, config, members, session
            )
            if not retry:
                message = _oom_message(exc) or str(exc)
                stack = traceback.format_exc(limit = 20)
                logger.error("Batched training failed: %s", exc)
                for member in members:
                    if not member.done:
                        member.done = True
                        _send(event_queue, "error", member, error = message, stack = stack)
                event_queue.put(
                    {"type": "error", "error": message, "stack": stack, "ts": time.time()}
                )
                return
        # Outside the except block, so the failed attempt's frames (model, optimizer, activations) are gone.
        members = _restart_after_first_step_oom(event_queue, config, members, session)
        attempt_config = {**config, "_batched_offload_plan": True}


def _retries_with_batched_offload_plan(exc, config: dict, members: list, session: dict) -> bool:
    """A first-step OOM under offload_layers = "auto" whose load-time plan sized for one adapter under
    adamw_8bit: the batch holds every member's adapter and optimizer state, so reload with room for them."""
    if not _oom_message(exc) or config.get("offload_layers") != "auto":
        return False
    trainer = session.get("trainer")
    if trainer is None or getattr(trainer, "should_stop", False):
        return False
    if any(m.step > 0 for m in members):
        return False
    from core.training import worker

    single = {k: v for k, v in worker._offload_plan_shape(config).items() if v}
    return _batched_offload_plan_shape(config) != {
        "batch_size": max(int(single.get("batch_size", 2) or 1), 1),
        "lora_rank": max(int(single.get("lora_rank", 16) or 16), 1),
    }


def _restart_after_first_step_oom(event_queue, config: dict, members: list, session: dict) -> list:
    import gc

    from core.training.worker import _send_status

    trainer = session["trainer"]
    trainer.model = None
    trainer.tokenizer = None
    gc.collect()
    try:
        from utils.hardware import clear_gpu_cache
        clear_gpu_cache()
    except Exception as exc:
        logger.debug("clear_gpu_cache failed: %s", exc)
    shape = _batched_offload_plan_shape(config)
    message = (
        f"The first batched step ran out of GPU memory with an offload plan sized for one adapter; "
        f"reloading with room for all {sum(not m.done for m in members)} adapters under "
        f"{config.get('optim', 'adamw_8bit') or 'adamw_8bit'} (plan rank {shape['lora_rank']}, "
        f"batch {shape['batch_size']})."
    )
    logger.warning(message)
    event_queue.put({"type": "warning", "message": message, "ts": time.time()})
    _send_status(event_queue, "Reloading the model with more layers in system RAM...")
    # Same output folders; a member whose dataset already failed stays failed.
    return [
        m if m.done else _Member(slot = -1, run_id = m.run_id, config = m.config, output_dir = m.output_dir)
        for m in members
    ]


# Optimizer state bytes per trainable param for the optimizers create_optimizer builds, as Core prices them
# (_optimizer_state_bytes_per_param): 8-bit moments 2, AdamW4bit 1, Muon 8, torch AdamW two fp32 moments 8 plus a
# foreach temporary of 4. The temporary lives for one param group at a time, and the batch has one group per member.
_BATCH_OPTIM_STATE_BYTES = {
    "adamw_8bit": (2, 0),
    "adamw_bnb_8bit": (2, 0),
    "adamw_4bit_unsloth": (1, 0),
    "muon": (8, 0),
    "adamw_torch": (8, 4),
    "adamw_torch_fused": (8, 4),
}
# Core's load-time Auto plan prices one rank-r adapter at an fp32 weight + fp32 grad + adamw_8bit state per param.
_PLAN_BYTES_PER_PARAM = 8 + 2 + 1 / 32


def _batched_offload_plan_shape(config: dict) -> dict:
    """The batch and rank an Auto offload plan sizes its training reserve for. Core's load-time plan prices one
    adapter of the given rank under adamw_8bit, but a batched step holds every member's adapter and optimizer
    state at once: give it the rank whose adamw_8bit cost matches all of them under the real optimizer (LoRA
    params grow linearly in rank). Rows stay the largest member's batch: measured on a T4, Core's per-row
    activation estimate already over-covers a batched step. Used only to reload after a first-step OOM, so a batch
    that fits keeps the single-job plan."""
    configs = [m.get("config") or {} for m in config.get("batch_members") or []] or [config]
    rows = max(max(int(c.get("batch_size", 2) or 1), 1) for c in configs)
    ranks = [max(int(c.get("lora_r", 16) or 16), 1) for c in configs]
    optim = str(config.get("optim", "adamw_8bit") or "adamw_8bit")
    state, per_group = _BATCH_OPTIM_STATE_BYTES.get(optim, (8, 4))
    cost = sum(ranks) * (8 + state) + max(ranks) * per_group
    # Never below the single-job shape this used to pass, so no batch reserves less than before.
    base_rows = max(int(config.get("batch_size", 2) or 1), 1)
    base_rank = max(int(config.get("lora_r", 16) or 16), 1)
    return {
        "batch_size": max(rows, base_rows),
        "lora_rank": max(math.ceil(cost / _PLAN_BYTES_PER_PARAM), base_rank),
    }


def _finish_stopped(event_queue, members, save: bool, export) -> None:
    for member in members:
        if member.done:
            continue
        member.done = True
        saved = bool(save and member.step > 0 and member.output_dir)
        if saved:
            export(member)
        _send(
            event_queue,
            "stopped",
            member,
            output_dir = member.output_dir if saved else None,
            status_message = (
                f"Training stopped. Model saved to {member.output_dir}"
                if saved
                else "Training cancelled."
            ),
            saved = saved,
        )


def _run(
    event_queue,
    stop_queue,
    config: dict,
    members: list,
    session: Optional[dict] = None,
) -> None:
    embedding = embedding_targets(config.get("target_modules"))
    if embedding:
        raise ValueError(
            f"Batched LoRA training cannot train {embedding}: they train fully on their own, so run "
            "these jobs one at a time."
        )
    from core.import_guards import ensure_real_packages

    ensure_real_packages("unsloth_zoo", "unsloth")
    import torch

    from core.training.trainer import normalize_gradient_checkpointing
    from core.training.worker import _send_status, _worker_hf_token
    from unsloth.kernels.multi_lora import inject_multi_lora

    session = {} if session is None else session
    if "trainer" in session:
        # A retry reuses the trainer and the stop reader, which keeps a reference to both.
        trainer, inbox = session["trainer"], session["inbox"]
    else:
        trainer = _new_trainer()
        if hasattr(trainer, "add_progress_callback"):
            trainer.add_progress_callback(_status_forwarder(event_queue))
        inbox: queue.Queue = queue.Queue()
        _start_stop_reader(stop_queue, inbox, trainer)
        session["trainer"], session["inbox"] = trainer, inbox

    def stopped_early() -> bool:
        if not trainer.should_stop:
            return False
        _finish_stopped(event_queue, members, False, None)
        event_queue.put({"type": "complete", "output_dir": None, "ts": time.time()})
        return True

    hf_token = _worker_hf_token(config)
    model_name = config["model_name"]
    _send_status(event_queue, "Detecting model type...")
    _detect_model(trainer, config, hf_token)
    if stopped_early():
        return

    datasets = {}
    for i, member in enumerate(members):
        if member.done:
            # A retry keeps a member whose dataset already failed as failed.
            continue
        _send_status(event_queue, f"Loading and formatting dataset {i + 1}/{len(members)}...")
        try:
            member.row_bound = _member_row_bound(trainer, member.config)
            datasets[member.run_id] = _format_dataset(
                trainer, member.config, hf_token, member.row_bound
            )
            member.kept_row_fraction = getattr(trainer, "_kept_row_fraction", 1.0)
        except Exception as exc:
            member.done = True
            _send(
                event_queue, "error", member, error = str(exc), stack = traceback.format_exc(limit = 20)
            )
        if stopped_early():
            return
    if not datasets:
        raise RuntimeError("None of the batched jobs could load its dataset.")

    _send_status(event_queue, "Loading model...")
    load_in_4bit = _load_base(trainer, config, hf_token, event_queue)
    if stopped_early():
        return
    if getattr(trainer, "diffusion_lm_profile", None):
        raise RuntimeError(
            "Batched training does not support text-diffusion models; train these jobs one at a time."
        )
    moe_refusal = _moe_refusal(trainer.model)
    if moe_refusal:
        raise RuntimeError(moe_refusal)
    if _has_ssm_mixer(trainer.model):
        raise RuntimeError(
            "Batched training does not support state-space (Mamba-style) models; train these jobs one at a time."
        )
    if _has_conv1d(trainer.model):
        raise RuntimeError(
            "Batched training does not support GPT-2 style Conv1D layers; train these jobs one at a time."
        )
    if getattr(trainer.model, "peft_config", None):
        # A saved LoRA loads as a PeftModel; the multi-LoRA layers would train fresh adapters and drop its weights.
        raise RuntimeError(
            "Batched training cannot continue an existing LoRA adapter; train these jobs one at a time."
        )
    trainer.load_in_4bit = load_in_4bit
    trainer.is_cpt = False
    model, processor = trainer.model, trainer.tokenizer
    tokenizer = _text_tokenizer(processor)
    max_length = int(config.get("max_seq_length") or 2048)
    model_cap = getattr(model, "max_seq_length", None)
    if isinstance(model_cap, int) and 0 < model_cap < max_length:
        max_length = model_cap

    _send_status(event_queue, "Tokenizing datasets...")
    from utils.datasets.pretokenized import PRETOKENIZED_FORMAT

    packs = pack_workers = None
    for member in members:
        if member.done:
            continue
        try:
            info = datasets.pop(member.run_id)
            final_format = (
                str(info.get("final_format", "")).lower() if isinstance(info, dict) else ""
            )
            # The single job turns packing off for pre-tokenized rows, whose labels packing would drop.
            packing = member.config.get("packing") and final_format != PRETOKENIZED_FORMAT
            if packing and packs is None:
                packs = _packs(model)
                pack_workers = _pack_num_proc(processor, trainer) if packs else None
            wrapped = bool(packing and packs) and _is_raw_text(final_format, member.config)
            member_tok, member.rows = _tokenize_member(
                info,
                tokenizer,
                member.config,
                model_name,
                max_length,
                vocab_size = int(model.get_input_embeddings().num_embeddings),
                wrapped = wrapped,
            )
            # Saved as the single job saves it: the full processor (preprocessor_config.json for export).
            member.tokenizer = processor if member_tok is tokenizer else member_tok
            if packing and packs:
                documents = len(member.rows)
                member.rows, member.seq_lengths = _pack_rows(
                    member.rows, max_length, pack_workers, wrapped = wrapped
                )
                logger.info(
                    "Batched training: %s packs %d documents into %d rows",
                    member.run_id,
                    documents,
                    len(member.rows),
                )
        except Exception as exc:
            member.done = True
            _send(
                event_queue, "error", member, error = str(exc), stack = traceback.format_exc(limit = 20)
            )
    live = [m for m in members if not m.done]
    if not live:
        raise RuntimeError("None of the batched jobs has rows to train on.")
    for slot, member in enumerate(live):
        member.slot = slot
    U = len(live)

    _send_status(event_queue, f"Configuring {U} LoRA adapters...")
    targets = _resolve_targets(model, config.get("target_modules"))
    use_rslora = bool(config.get("use_rslora", False))
    expert_targets = _expert_targets(model, _lone_target_modules(config.get("target_modules")))
    try:
        injected = inject_multi_lora(
            model,
            targets,
            U,
            r = [int(m.config.get("lora_r", 16)) for m in live],
            lora_alpha = [float(m.config.get("lora_alpha", 16)) for m in live],
            use_rslora = use_rslora,
        )
    except ValueError as exc:
        # Expert-only targets (just gate_up_proj): the single job trains no dense layer either.
        if not expert_targets or "No linear layers named" not in str(exc):
            raise
        injected = []
    targets = _export_targets(model, injected) if injected else targets
    if expert_targets:
        from unsloth.kernels.multi_lora import inject_multi_lora_experts
        inject_multi_lora_experts(
            model,
            expert_targets,
            U,
            r = [int(m.config.get("lora_r", 16)) for m in live],
            lora_alpha = [float(m.config.get("lora_alpha", 16)) for m in live],
            use_rslora = use_rslora,
        )
    for member in live:
        _seed_adapter(model, member.slot, member.config.get("random_seed", 3407))
    _enable_training(
        model,
        normalize_gradient_checkpointing(config.get("gradient_checkpointing", "unsloth")),
        max_length,
    )
    device = _model_device(model)
    _check_routed(model, device)

    layers = _multi_lora_layers(model)
    grad_accum = max(int(config.get("gradient_accumulation_steps", 4) or 1), 1)
    taken: set = set()
    for member in live:
        cfg = member.config
        batch_size = max(int(cfg.get("batch_size", 2) or 1), 1)
        n_micro = math.ceil(len(member.rows) / batch_size)
        member.steps_per_epoch = max(math.ceil(n_micro / grad_accum), 1)
        max_steps = int(cfg.get("max_steps") or 0)
        member.total_steps = (
            max_steps
            if max_steps > 0
            else member.steps_per_epoch * int(cfg.get("num_epochs", 3) or 1)
        )
        member.windows = _windows(
            len(member.rows), batch_size, grad_accum, int(cfg.get("random_seed", 3407))
        )
        member.params = [
            p for _, layer in layers for p in (layer.lora_A[member.slot], layer.lora_B[member.slot])
        ]
        if member.output_dir:
            taken.add(member.output_dir)
        else:
            member.output_dir = _unique_output_dir(cfg, model_name, taken)
        _send(event_queue, "output_dir", member, output_dir = member.output_dir)
        # As the single job: a later resume of this run reads the same rows back (no marker reads as unbounded).
        if member.row_bound and not _record_row_bound(member):
            logger.warning(
                "Could not record the max_steps row bound in %s: resuming this run later "
                "will read it as unbounded",
                member.output_dir,
            )

    def export(member: _Member, path: str = "") -> None:
        _export(model, member, trainer, targets, use_rslora, path, expert_targets)

    def take_messages() -> Optional[bool]:
        """Applies queued member stops; returns the save flag of a whole-batch stop, if one arrived."""
        save_all = None
        while not inbox.empty():
            message = inbox.get_nowait()
            if message.get("type") == "stop":
                save_all = bool(message.get("save", True))
                continue
            target = next(
                (m for m in live if m.run_id == message.get("run_id") and not m.done), None
            )
            if target is not None:
                _finish_stopped(event_queue, [target], bool(message.get("save", True)), export)
        return save_all

    def stop_all(save: bool) -> None:
        _finish_stopped(event_queue, live, save, export)
        event_queue.put(
            {
                "type": "complete",
                "output_dir": None,
                "status_message": "Training stopped",
                "ts": time.time(),
            }
        )

    save_all = take_messages()
    if save_all is not None:
        stop_all(save_all)
        return
    if all(m.done for m in live):
        event_queue.put({"type": "complete", "output_dir": None, "ts": time.time()})
        return

    sft = _build_sft_trainer(
        model,
        tokenizer,
        config,
        live,
        grad_accum,
        device,
        event_queue,
        export,
        take_messages,
        stop_all,
    )
    for member in live:
        if not member.done:
            sft.progress(member, None, None, 0.0, sft.step_lrs[member.slot])
    _send_status(event_queue, f'Training {U} jobs together on "{model_name}"')
    sft.train()
    if not sft.stopped:
        event_queue.put(
            {
                "type": "complete",
                "output_dir": None,
                "status_message": "Training completed",
                "ts": time.time(),
            }
        )


def _build_sft_trainer(
    model, tokenizer, config, live, grad_accum, device, event_queue, export, take_messages, stop_all
):
    """TRL SFTTrainer over the batch: each step gives members their own window, clipping, and LR
    schedule."""
    import torch
    from datasets import Dataset
    from torch.utils.data import DataLoader
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    from core.training.resume import SessionEta
    from unsloth.models._fused_rl_logprobs import hidden_states_forward
    from core.training.training import apply_save_strategy
    from unsloth.kernels.multi_lora import (
        adapter_token_counts,
        clip_grad_norm_per_adapter_,
        drop_absent_adapter_grads_,
        per_adapter_grad_norm,
        per_adapter_loss,
        set_multi_lora_batch,
    )

    U = len(live)
    total = max(m.total_steps for m in live if not m.done)
    pad_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )
    pad_id = 0 if pad_id is None else int(pad_id)
    packed = any(m.seq_lengths for m in live)
    bf16 = fp16 = False
    if device.type == "cuda":
        from unsloth import is_bfloat16_supported
        bf16 = is_bfloat16_supported()
        fp16 = not bf16
    args = {
        "output_dir": live[0].output_dir,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": grad_accum,
        "max_steps": total,
        "learning_rate": float(live[0].config.get("learning_rate", 2e-4)),
        "max_grad_norm": float(config.get("max_grad_norm", 1.0) or 1.0),
        "bf16": bf16,
        "fp16": fp16,
        "logging_strategy": "no",
        "report_to": "none",
        "disable_tqdm": True,
        "seed": int(live[0].config.get("random_seed", 3407)),
        "remove_unused_columns": False,
        "gradient_checkpointing": False,
        "dataset_kwargs": {"skip_prepare_dataset": True},
        "dataloader_num_workers": 0,
    }
    apply_save_strategy(args, config.get("save_steps", 0), config.get("save_total_limit", 2))
    micro_total = total * grad_accum

    class _Steps(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            sft.after_step(control)

    class MultiLoraSFTTrainer(SFTTrainer):
        def __init__(self, **kwargs):
            # Trainer refuses a quantized base without a PEFT wrapper; the adapters here are injected.
            loaded = getattr(model, "_hf_peft_config_loaded", None)
            model._hf_peft_config_loaded = True
            try:
                super().__init__(**kwargs)
            finally:
                if loaded is None:
                    del model._hf_peft_config_loaded
                else:
                    model._hf_peft_config_loaded = loaded
            # compute_loss already normalizes each adapter by its own window's tokens.
            self.model_accepts_loss_kwargs = True
            # Every Trainer clips through this one call (4.x inline, 5.x via _clip_grad_norm): clip per member.
            self.accelerator.clip_grad_norm_ = self._clip_members
            self.stopped = False
            self.round = []
            self.round_losses = torch.zeros(U)
            self.member_norms = torch.zeros(U)
            self.skipped = set()
            # Replaces accelerate's one GradScaler: members share no trainable weight.
            self.loss_scale = _fp16_loss_scale(fp16, U)
            if self.loss_scale is not None:
                self.accelerator.scaler = None
            self.step_lrs = [float(m.config.get("learning_rate", 2e-4)) for m in live]
            self.start = time.time()
            self.loss_head = _hidden_state_head(model)

        def get_train_dataloader(self):
            return DataLoader(range(micro_total), batch_size = 1)

        def create_optimizer(self, model = None):
            if self.optimizer is None:
                groups = [
                    {
                        "params": m.params,
                        "lr": float(m.config.get("learning_rate", 2e-4)),
                        "weight_decay": float(m.config.get("weight_decay", 0.001) or 0.0),
                    }
                    for m in live
                ]
                optim = config.get("optim", "adamw_8bit") or "adamw_8bit"
                # adamw_bnb_8bit is the same optimizer as adamw_8bit (Studio relabels it).
                if optim in ("adamw_8bit", "adamw_bnb_8bit"):
                    import bitsandbytes as bnb
                    self.optimizer = bnb.optim.AdamW8bit(groups, betas = _adam_betas(config))
                elif optim == "adamw_4bit_unsloth":
                    from unsloth.optimizers.adamw_4bit import AdamW4bit
                    self.optimizer = AdamW4bit(groups, betas = _adam_betas(config))
                elif optim in ("adamw_torch", "adamw_torch_fused"):
                    fused = optim == "adamw_torch_fused" and device.type == "cuda"
                    self.optimizer = torch.optim.AdamW(
                        groups, betas = _adam_betas(config), fused = fused
                    )
                elif optim == "muon":
                    from unsloth.optimizers.muon import UnslothMuon

                    # Adapters are 2-D (3-D for experts); one group per member keeps
                    # _PerMemberLR's group-to-member map.
                    for group in groups:
                        group["use_muon"] = True
                    self.optimizer = UnslothMuon(groups)
                else:
                    raise ValueError(f"Batched training does not support the optimizer {optim!r}.")
            return self.optimizer

        def create_scheduler(
            self,
            num_training_steps,
            optimizer = None,
        ):
            if self.lr_scheduler is None:
                self.lr_scheduler = _PerMemberLR(
                    optimizer or self.optimizer,
                    [
                        _member_scheduler(
                            m.config, float(m.config.get("learning_rate", 2e-4)), m.total_steps
                        )
                        for m in live
                    ],
                )
            return self.lr_scheduler

        def get_batch_samples(self, epoch_iterator, num_batches, device):
            """One optimizer step: micro-batch k holds every running member's k-th micro-batch."""
            self.round = [m for m in live if not m.done]
            if not self.round:
                return [], None
            windows = {m.slot: next(m.windows)[1] for m in self.round}
            samples = []
            counts = None
            for k in range(num_batches):
                rows, slots, lengths = [], [], []
                for member in self.round:
                    window = windows[member.slot]
                    if k < len(window):
                        picked = [member.rows[r] for r in window[k]]
                        member.num_tokens += sum(len(ids) for ids, _ in picked)
                        rows.extend(picked)
                        slots.extend([member.slot] * len(picked))
                        lengths.extend(
                            member.seq_lengths[r]
                            if member.seq_lengths
                            else [len(member.rows[r][0])]
                            for r in window[k]
                        )
                if not rows:
                    # Every member's window is shorter here (an epoch end); the step keeps its size.
                    samples.append({"multi_lora_empty": torch.zeros(1)})
                    continue
                batch = (
                    _collate_packed(rows, slots, lengths)
                    if packed
                    else _collate(rows, slots, pad_id)
                )
                found = adapter_token_counts(batch["labels"], batch["adapter_ids"], U).cpu()
                counts = found if counts is None else counts + found
                samples.append(batch)
            self.round_losses = torch.zeros(U)
            return samples, counts.to(device)

        def compute_loss(
            self,
            model,
            inputs,
            return_outputs = False,
            num_items_in_batch = None,
        ):
            if "multi_lora_empty" in inputs:
                return torch.zeros((), device = self.args.device, requires_grad = True)
            ids = inputs["adapter_ids"]
            loss_head = self.loss_head
            with hidden_states_forward(loss_head is not None):
                if "position_ids" in inputs:
                    set_multi_lora_batch(self.model, ids)
                    logits = model(
                        input_ids = inputs["input_ids"],
                        position_ids = inputs["position_ids"],
                        packed_seq_lengths = inputs["packed_seq_lengths"],
                        use_cache = False,
                    ).logits
                else:
                    set_multi_lora_batch(self.model, ids, seq_len = inputs["input_ids"].shape[1])
                    logits = model(
                        input_ids = inputs["input_ids"],
                        attention_mask = inputs["attention_mask"],
                        use_cache = False,
                    ).logits
            head = None
            if loss_head is not None:
                lm_head, transforms = loss_head
                if _returns_hidden_states(self.model, logits, lm_head):
                    head = (lm_head.weight, lm_head.bias, transforms)
                else:
                    logger.info(
                        "Batched training: the forward returned logits; loss from full logits"
                    )
                    self.loss_head = None
            loss, per = per_adapter_loss(
                logits,
                inputs["labels"],
                ids,
                U,
                model = self.model,
                num_items_in_batch = num_items_in_batch,
                grad_scale = None
                if self.loss_scale is None
                else self.loss_scale.grad_scale(ids, logits.device),
                head = head,
            )
            self.round_losses += per.detach().float().cpu()
            return loss

        def _clip_members(
            self,
            parameters,
            max_norm,
            norm_type = 2,
            **kwargs,
        ):
            # The rate this step uses, as a lone job reports it (read before the scheduler moves).
            self.step_lrs = [group["lr"] for group in self.optimizer.param_groups]
            drop_absent_adapter_grads_(self.model)
            self.skipped = set()
            if self.loss_scale is None:
                self.accelerator.unscale_gradients()
            else:
                for member in self.round:
                    if not self.loss_scale.unscale_(member.slot, member.params):
                        self.skipped.add(member.slot)
                self.lr_scheduler.skip = self.skipped
            # args keep 1.0 for a requested 0 so Trainer still calls this hook; 0 means no clipping.
            if config.get("max_grad_norm") == 0:
                norms = per_adapter_grad_norm(self.model)
            else:
                norms = clip_grad_norm_per_adapter_(self.model, max_norm)
            self.member_norms = norms.float().cpu()
            return self.member_norms.norm()

        def _save_checkpoint(self, model, trial):
            name = f"checkpoint-{self.state.global_step}"
            for member in self.round:
                export(member, os.path.join(member.output_dir, name))
                _prune_checkpoints(member.output_dir, self.args.save_total_limit)

        def _member_eta(self, member):
            etas = self.__dict__.setdefault("_unsloth_member_etas", {})
            return etas.setdefault(id(member), SessionEta())

        def progress(self, member, loss, grad_norm, elapsed, lr) -> None:
            _send(
                event_queue,
                "progress",
                member,
                step = member.step,
                epoch = round(member.step / member.steps_per_epoch * member.kept_row_fraction, 2),
                loss = loss,
                learning_rate = lr,
                total_steps = member.total_steps,
                elapsed_seconds = elapsed,
                eta_seconds = self._member_eta(member)(elapsed, member.step, 0, member.total_steps),
                session_start_step = 0,
                grad_norm = grad_norm,
                num_tokens = member.num_tokens,
                eval_loss = None,
                status_message = "",
            )

        def after_step(self, control) -> None:
            elapsed = time.time() - self.start
            for member in self.round:
                member.step += 1
                self.progress(
                    member,
                    float(self.round_losses[member.slot]),
                    None if member.slot in self.skipped else float(self.member_norms[member.slot]),
                    elapsed,
                    self.step_lrs[member.slot],
                )
                if member.step >= member.total_steps and not member.done:
                    export(member)
                    member.done = True
                    _send(
                        event_queue,
                        "complete",
                        member,
                        output_dir = member.output_dir,
                        status_message = f"Training completed! Model saved to {member.output_dir}",
                    )
            save_all = take_messages()
            if save_all is not None:
                stop_all(save_all)
                self.stopped = True
            if self.stopped or all(m.done for m in live):
                control.should_training_stop = True

    sft = MultiLoraSFTTrainer(
        model = model,
        args = SFTConfig(**args),
        train_dataset = Dataset.from_dict({"input_ids": [[pad_id]] * micro_total}),
        processing_class = tokenizer,
        data_collator = lambda rows: rows,
        callbacks = [_Steps()],
    )
    return sft
