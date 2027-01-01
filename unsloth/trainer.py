# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import copy
import copyreg
import json
import logging
import math
import os
import psutil
import warnings
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional, List, Union
from functools import partial, wraps

import importlib
import inspect

import trl
from trl import SFTTrainer

from ._optimizer_groups import (
    _KW_ONLY,
    _check_loraplus_ratio,
    _EMBEDDING_SPLIT_MARKER,
    _MODULE_IDENTITY_SPLIT,
    _TOKEN_ROWS_SPLIT,
    _EMBEDDING_LORA_SPLIT,
    _input_embedding_lora_ids,
    _embedding_module_weight_ids,
    _group_layout,
    _install_legacy_resume,
    _install_legacy_scheduler_resume,
    _token_rows,
    _trainable_token_row_ids,
)

from ._packed_rows import (
    _PROCESSOR_TEXT_PACKING_MROPE_MODELS,
    _checked_packed_rows,
    _dpo_padding_free_allowed,  # noqa: F401
    _is_hybrid_linear_attention_model,
    _packed_rows_kept_apart,
    _packed_rows_verdict,  # noqa: F401
    _split_before_check,
    _uses_multimodal_rope,
)

# Bypass the partially-initialised unsloth namespace during the _gpu_init load.
from .models._utils import is_bfloat16_supported
import unsloth.optimizers.muon  # noqa: F401  (side effect: HfArgumentParser accepts --optim muon)
from unsloth.optimizers.flash_adamw import (
    _FLASH_ADAMW_PLACEHOLDER,
    is_flash_adamw,
    is_flash_adamw_marked,
    mark_flash_adamw,
    unmark_flash_adamw,
)
from unsloth.optimizers.adamw_4bit import (  # also registers the HfArgumentParser name
    is_adamw_4bit,
    is_adamw_4bit_marked,
    mark_adamw_4bit,
    unmark_adamw_4bit,
)
from unsloth.utils import (
    configure_padding_free,
    configure_sample_packing,
    enable_padding_free_metadata,
    enable_sample_packing,
)
from unsloth.utils.packing import (
    _HYBRID_PACKING_ENV_VAR,
    _stateful_mixer_kind,
    hybrid_packing_opt_in_device,
    install_packed_neftune_alpha,
    one_row_per_example,
    packing_boundary_blocker,
    patch_hybrid_linear_attention_varlen,
    per_document_packing_blocker,
    set_relayout_min_rows,
    splits_rows_per_document,
)
from unsloth.utils.token_budget import install_token_budget, patch_length_grouped_samplers
from unsloth_zoo.training_utils import (
    unsloth_train as _unsloth_train,
)
from unsloth_zoo.vision_utils import (
    UnslothVisionDataCollator as _UnslothVisionDataCollatorBase,
)
from unsloth.models._config_reuse import config_for_trainer
from unsloth.models.vision import check_dataset_for_missing_videos
from unsloth_zoo.hf_utils import get_transformers_model_type
from unsloth_zoo.utils import Version
import dataclasses

__all__ = [
    "UnslothTrainingArguments",
    "UnslothTrainer",
    "unsloth_train",
    "_patch_trl_trainer",
    "UnslothVisionDataCollator",
    "QGaloreConfig",
    "check_dataset_for_missing_videos",
]

logger = logging.getLogger(__name__)

patch_length_grouped_samplers()


class UnslothVisionDataCollator(_UnslothVisionDataCollatorBase):
    """Checks local video paths on every batch: missing files would train on empty video tensors (issue #5085)."""

    __slots__ = (
        "_checked_video_paths",
        "_padding_free",
        "_deferring_check",
        "_mm_rope_index",
        "_own_max_seq_length",
        "_own_completion_only_loss",
        "_config_max_length",
        "_followed",
    )

    def __init__(
        self,
        *args,
        padding_free = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        given = args[2] if len(args) > 2 else kwargs.get("max_seq_length")
        self._own_max_seq_length = given is not None
        # Twelfth positional argument of the base.
        self._own_completion_only_loss = "completion_only_loss" in kwargs or len(args) >= 12
        self._config_max_length = None
        self._checked_video_paths = set()
        self._padding_free = bool(padding_free)
        self._mm_rope_index = None
        if self._padding_free:
            from unsloth.utils.mm_packing import prepare_packed_multimodal_model
            self._mm_rope_index = prepare_packed_multimodal_model(
                args[0] if args else kwargs.get("model")
            )

    @property
    def padding_free(self):
        return getattr(self, "_padding_free", False)

    def __call__(self, examples):
        if getattr(self, "_followed", None) is not None:
            self._follow()
        if getattr(self, "_padding_free", False):
            from unsloth.utils.mm_packing import pack_multimodal_documents

            # Collate one document at a time, but judge supervision over the whole batch as the base does.
            self._deferring_check = True
            try:
                docs = [self._collate_unpacked([example]) for example in examples]
            finally:
                self._deferring_check = False
            if self.train_on_responses_only and hasattr(
                _UnslothVisionDataCollatorBase, "_check_supervised"
            ):
                self._check_supervised(*_stack_rows(docs))
            return pack_multimodal_documents(
                docs,
                ignore_index = self.ignore_index,
                rope_index = getattr(self, "_mm_rope_index", None),
            )
        return self._collate_unpacked(examples)

    if not hasattr(_UnslothVisionDataCollatorBase, "_follow"):

        def _follow(self):
            collator, seen = self._followed
            settings = _collator_settings(collator)
            for name, value in settings.items():
                if name not in seen or not _same_setting(value, seen[name]):
                    setattr(self, name, value)
            self._followed = (collator, settings)

    def _collate(self, examples):
        view = self
        if (
            not getattr(self, "_own_completion_only_loss", True)
            and self.completion_only_loss is False
            and not ("prompt" in examples[0] and "completion" in examples[0])
        ):
            # The base may split a chat into prompt / completion itself: SFTConfig's setting is not about those.
            view = copy.copy(self)
            view.completion_only_loss = True
        batch = super(UnslothVisionDataCollator, view)._collate(examples)
        limit = getattr(self, "_config_max_length", None)
        return batch if limit is None else self._shorten_rows(batch, limit)

    def _shorten_rows(self, batch, limit):
        """Runs before the response mask, as the collator's own limit does."""
        import torch

        ids, mask = batch["input_ids"], batch.get("attention_mask")
        if ids.shape[1] <= limit or not torch.is_tensor(mask) or mask.shape != ids.shape:
            return batch
        lengths = mask.ne(0).sum(-1).tolist()
        starts = mask.ne(0).int().argmax(-1).tolist()
        if max(lengths) <= limit or _has_other_token_inputs(batch, ids.shape):
            return batch
        pad_id = self._pad_token_id_or_fail()
        for row, length in enumerate(lengths):
            if length <= limit:
                continue
            whole = ids[row, starts[row] : starts[row] + length]
            try:
                self._raise_if_truncation_cut_media(whole, whole[:limit], pad_id)
            except ValueError:
                continue
            lengths[row] = limit
        width, multiple = max(lengths), self.pad_to_multiple_of
        if multiple:
            width = min(-(-width // multiple) * multiple, ids.shape[1])
        left = self._tokenizer_padding_side() == "left"
        fill = {"input_ids": pad_id, "labels": self.ignore_index}
        for key in _TOKEN_KEYS:
            old = batch.get(key)
            if not torch.is_tensor(old) or old.shape[:2] != ids.shape:
                continue
            new = old.new_full((old.shape[0], width, *old.shape[2:]), fill.get(key, 0))
            for row, (start, length) in enumerate(zip(starts, lengths)):
                at = width - length if left else 0
                new[row, at : at + length] = old[row, start : start + length]
            batch[key] = new
        return batch

    def _check_supervised(
        self,
        labels,
        attention_mask = None,
    ):
        if getattr(self, "_deferring_check", False):
            return
        limit = getattr(self, "_config_max_length", None)
        if limit is None:
            return super()._check_supervised(labels, attention_mask)
        own = self.max_seq_length
        try:
            # The base check compares lengths to max_seq_length, so swap in the SFTConfig limit.
            self.max_seq_length = limit
            super()._check_supervised(labels, attention_mask)
        finally:
            self.max_seq_length = own

    def _collate_unpacked(self, examples):
        formatting_func = self.formatting_func
        if formatting_func is not None:
            examples = [formatting_func(example) for example in examples]

        check_dataset_for_missing_videos(
            examples,
            raise_error = True,
            checked = self._checked_video_paths,
        )

        if formatting_func is None:
            return super().__call__(examples)

        # The base __call__ would reapply formatting_func, which was applied above.
        view = copy.copy(self)
        view.formatting_func = None
        return super(UnslothVisionDataCollator, view).__call__(examples)


_TOKEN_KEYS = (
    "input_ids",
    "attention_mask",
    "labels",
    "token_type_ids",
    "mm_token_type_ids",
    "moe_mm_token_type_ids",
    "cross_attention_mask",
)


def _has_other_token_inputs(batch, shape):
    """Per-token inputs not in _TOKEN_KEYS (remote code) would no longer match the cut rows."""
    import torch
    return any(
        torch.is_tensor(value)
        and not value.is_floating_point()
        and shape in (value.shape[:2], value.shape[-2:])
        for key, value in batch.items()
        if key not in _TOKEN_KEYS
    )


try:
    from unsloth_zoo.vision_utils import _own_collator
except ImportError:
    # unsloth_zoo up to 2026.12.14
    def _collator_settings(collator):
        return {
            name: getattr(collator, name)
            for name in copyreg._slotnames(type(collator))
            if name != "train_on_responses_only" and name[0] != "_" and hasattr(collator, name)
        }

    def _same_setting(value, seen):
        # Pickle does not keep the identity of numbers, so spawn workers compare them by value.
        return value is seen or (
            type(value) is type(seen) and type(value) in (int, float) and value == seen
        )

    def _own_collator(collator):
        # Not copy.copy: a subclass may drop attributes in __copy__ or __getstate__.
        own = object.__new__(type(collator))
        for name in copyreg._slotnames(type(collator)):
            if hasattr(collator, name):
                setattr(own, name, getattr(collator, name))
        if hasattr(collator, "__dict__"):
            own.__dict__ = collator.__dict__
        if hasattr(type(own), "_followed") and getattr(own, "_followed", None) is None:
            own._followed = (collator, _collator_settings(collator))
        return own


def _collator_within(
    collator,
    limit,
    completion_only_loss = None,
):
    """Subclasses are left alone: they may cut or count rows themselves."""
    if type(collator) is not UnslothVisionDataCollator:
        return collator
    if completion_only_loss is False and not getattr(collator, "_own_completion_only_loss", True):
        collator = _own_collator(collator)
        collator.completion_only_loss = False
    if (
        type(limit) is not int
        or limit <= 0
        or getattr(collator, "_own_max_seq_length", True)
        or not collator.max_seq_length
        or collator.max_seq_length <= limit
        or not hasattr(_UnslothVisionDataCollatorBase, "_raise_if_truncation_cut_media")
    ):
        return collator
    print(
        f"Unsloth: Training rows are cut to the {limit} tokens of SFTConfig, not to the model's "
        f"{collator.max_seq_length}. A row whose image or video would be cut keeps its length. To use another "
        "length, pass UnslothVisionDataCollator(model, processor, max_seq_length = ...)."
    )
    collator = _own_collator(collator)
    collator._config_max_length = limit
    return collator


def _stack_rows(docs):
    import torch

    width = max(doc["labels"].shape[-1] for doc in docs)
    labels = torch.full((len(docs), width), -100, dtype = docs[0]["labels"].dtype)
    attention_mask = torch.zeros((len(docs), width), dtype = torch.long)
    for row, doc in enumerate(docs):
        n = doc["labels"].shape[-1]
        labels[row, :n] = doc["labels"][0].cpu()
        mask = doc.get("attention_mask")
        attention_mask[row, :n] = mask[0].cpu() if torch.is_tensor(mask) else 1
    return labels, attention_mask


def _collator_packing_conflict(
    trainer,
    wants_eval_logits,
    forward_rejects_packing = False,
):
    """Why a packing collator must fall back to padded rows, else None."""
    if forward_rejects_packing:
        return "the model's forward() does not accept packed_seq_lengths"
    if wants_eval_logits:
        return "evaluation needs one prediction row per example"
    parallelism_config = getattr(getattr(trainer, "accelerator", None), "parallelism_config", None)
    if getattr(parallelism_config, "cp_enabled", False):
        return "context parallelism drops the per-document attention mask"
    return None


def _unpacked_for_evaluation(trainer):
    """Evaluation counts examples by input_ids.shape[0], so eval / test loaders get an unpacked collator copy."""

    def unpack(original, predicts):
        @wraps(original)
        def get_dataloader(*args, **kwargs):
            packed = trainer.data_collator
            # Copied per loader: train_on_responses_only(trainer) swaps the collator after __init__.
            if isinstance(packed, UnslothVisionDataCollator):
                if not packed.padding_free:
                    return original(*args, **kwargs)
                unpacked = copy.copy(packed)
                unpacked._padding_free = False
            else:
                unpacked = one_row_per_example(packed)
                # A loss needs no row per text, so loss-only evaluation keeps its faster packed batches.
                if (
                    unpacked is None
                    or trainer.args.prediction_loss_only
                    or not (predicts or getattr(trainer, "compute_metrics", None) is not None)
                ):
                    return original(*args, **kwargs)
            trainer.data_collator = unpacked
            try:
                return original(*args, **kwargs)
            finally:
                trainer.data_collator = packed

        return get_dataloader

    trainer.get_eval_dataloader = unpack(trainer.get_eval_dataloader, predicts = False)
    trainer.get_test_dataloader = unpack(trainer.get_test_dataloader, predicts = True)


_AUTO_PADDING_FREE_ENV_DISABLED = os.environ.get(
    "UNSLOTH_DISABLE_AUTO_PADDING_FREE", ""
).strip().lower() in {"1", "true", "yes", "on"}

PADDING_FREE_BLOCKLIST = {
    "gemma2",  # Uses slow_attention_softcapping, which has torch.compile issues
    "gpt_oss",  # Kept no document borders before unsloth_zoo's packed_documents
}
# Hybrid linear-attention / SSM models, which leak state across documents, are detected structurally.


def _gpt_oss_keeps_documents_apart() -> bool:
    """True when the zoo's gpt-oss attention is in use and takes the document lengths of a packed row."""
    try:
        from unsloth_zoo.flex_attention.flash_sink import packed_documents  # noqa: F401
        from unsloth_zoo.temporary_patches import gpt_oss
    except Exception:
        return False
    return bool(getattr(gpt_oss, "_GPT_OSS_FLEX_SINK_ATTENTION_INSTALLED", False))


def _in_padding_free_blocklist(model_types) -> bool:
    return any(
        x in PADDING_FREE_BLOCKLIST and not (x == "gpt_oss" and _gpt_oss_keeps_documents_apart())
        for x in model_types
    )


def _should_pack(config) -> bool:
    if config is None or not getattr(config, "packing", False):
        return False
    return not getattr(config, "_unsloth_disable_auto_packing", False)


_DEFAULT_PACKING_NOTE = (
    "Unsloth: Packing is on by default - documents are packed into full rows with no cross-document "
    "attention. Set packing = False in SFTConfig (or UNSLOTH_DEFAULT_PACKING=0) to turn it off."
)


def _default_packing_env_on() -> bool:
    value = os.environ.get("UNSLOTH_DEFAULT_PACKING", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def _keep_end_rows(dataset, config) -> bool:
    """Pre-tokenized rows under keep_end: TRL's packer keeps their start, only the padding-free cap keeps the end."""
    columns = getattr(dataset, "column_names", None)
    return (
        isinstance(columns, (list, tuple))
        and "input_ids" in columns
        and getattr(config, "truncation_mode", None) == "keep_end"
    )


def _default_packing_dataset(dataset, config, formatting_func) -> bool:
    """A non-empty map-style text dataset in a layout TRL's packer tokenizes per document."""
    try:
        from datasets import Dataset
    except Exception:
        return False
    if not isinstance(dataset, Dataset) or len(dataset) == 0:
        return False
    columns = set(dataset.column_names or ())
    # Already packed: TRL's packer keeps input_ids only, so the stored documents would merge into one.
    if columns & {"seq_lengths", "position_ids"}:
        return False
    if _keep_end_rows(dataset, config):
        return False
    if formatting_func is not None:
        return True
    field = getattr(config, "dataset_text_field", None) or "text"
    return bool(columns & {"input_ids", field, "messages"}) or {"prompt", "completion"} <= columns


# Max factor by which default packing may cut optimizer steps per epoch; more leaves runs undertrained.
_DEFAULT_PACKING_MAX_FEWER_STEPS = 1.25


def _steps_per_epoch(
    items,
    batch_size,
    grad_accum,
    drop_last = False,
):
    """Optimizer steps per epoch as transformers counts them on one process (0: the loader is empty)."""
    batches = items // batch_size if drop_last else -(-items // batch_size)
    return -(-batches // grad_accum)


def _default_packing_batch(
    documents,
    rows,
    batch_size,
    grad_accum,
    drop_last = False,
    max_batch = None,
):
    """(batch size, gradient accumulation) for `rows` packed rows holding `documents` documents that keeps the
    documents per optimizer step near batch_size x grad_accum, or None when even 1 x 1 packs too many.

    Neither value nor (with a lower `max_batch`) their product grows, and the real (integer) optimizer steps per
    epoch drop by at most `_DEFAULT_PACKING_MAX_FEWER_STEPS`."""
    if documents <= 0 or rows <= 0 or batch_size < 1 or grad_accum < 1:
        return None
    unpacked = _steps_per_epoch(documents, batch_size, grad_accum, drop_last)
    wanted = (
        batch_size * grad_accum * rows / documents
    )  # packed rows per step at the unpacked docs per step
    best = None
    if max_batch is None:
        max_batch = batch_size
    max_accum = max(grad_accum, batch_size * grad_accum // max_batch)
    for new_batch in range(1, max_batch + 1):
        for new_accum in range(1, max_accum + 1):
            steps = _steps_per_epoch(rows, new_batch, new_accum, drop_last)
            if steps < 1 or unpacked > _DEFAULT_PACKING_MAX_FEWER_STEPS * steps:
                continue
            # closest documents per step, then the larger batch (fewer micro-batches)
            key = (abs(math.log(new_batch * new_accum / wanted)), -new_batch)
            if best is None or key < best[0]:
                best = (key, (new_batch, new_accum))
    return None if best is None else best[1]


def _packed_documents(packed, documents):
    """How many of `documents` the packed rows hold: those without a trained token were dropped."""
    if "seq_lengths" not in (getattr(packed, "column_names", None) or ()):
        return documents
    import pyarrow.compute as pc

    lengths = packed.select_columns("seq_lengths").with_format("arrow")[:]["seq_lengths"]
    return min(documents, pc.sum(pc.list_value_length(lengths)).as_py() or documents)


def _restore_default_packing_batch(config):
    """Undo the batch shape default packing chose, while the config still holds it."""
    saved = getattr(config, "_unsloth_default_packing_batch", None)
    if not saved:
        return
    setattr(config, "_unsloth_default_packing_batch", None)
    (batch_size, grad_accum), chosen = saved
    if (
        getattr(config, "per_device_train_batch_size", None),
        getattr(config, "gradient_accumulation_steps", None),
    ) == chosen:
        setattr(config, "per_device_train_batch_size", batch_size)
        setattr(config, "gradient_accumulation_steps", grad_accum)


def _detach_default_packing_batch(trainer, config):
    """Gives the caller's config its own batch shape back; the trainer keeps the chosen one on a private copy."""
    prepare = trainer.__dict__.get("_prepare_dataset")
    if getattr(prepare, "_unsloth_default_packing_guard", False):
        del trainer.__dict__["_prepare_dataset"]
    if config is None or not getattr(config, "_unsloth_default_packing_batch", None):
        return
    if getattr(trainer, "args", None) is config:
        private = copy.copy(config)
        setattr(private, "_unsloth_default_packing_batch", None)
        trainer.args = private
    _restore_default_packing_batch(config)


def _default_packing_batch_fixed_reason(config):
    """Why default packing may not change this run's batch size and gradient accumulation, or None."""

    def _env_true(name):
        return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")

    try:
        world = int(os.environ.get("WORLD_SIZE", "1").strip() or 1)
    except ValueError:
        world = 1
    try:
        world = max(world, int(getattr(config, "world_size", 1) or 1))
    except Exception:
        pass
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            world = max(world, int(dist.get_world_size()))
    except Exception:
        pass
    if world > 1:
        return f"distributed run (world size {world})"
    if (
        getattr(config, "deepspeed", None)
        or getattr(config, "deepspeed_plugin", None) is not None
        or getattr(config, "hf_deepspeed_config", None) is not None
        or _env_true("ACCELERATE_USE_DEEPSPEED")
    ):
        return "DeepSpeed"
    # transformers 4.x sizes the batch from this deprecated field when set, not per_device_train_batch_size.
    if getattr(config, "per_gpu_train_batch_size", None):
        return "per_gpu_train_batch_size"
    accelerator_config = getattr(config, "accelerator_config", None)
    grad_acc_kwargs = (
        accelerator_config.get("gradient_accumulation_kwargs")
        if isinstance(accelerator_config, dict)
        else getattr(accelerator_config, "gradient_accumulation_kwargs", None)
    )
    # Trainer.__init__ replaces gradient_accumulation_steps with it.
    if isinstance(grad_acc_kwargs, dict) and "num_steps" in grad_acc_kwargs:
        return "accelerator_config gradient_accumulation_kwargs num_steps"
    fsdp_config = getattr(config, "fsdp_config", None)
    # transformers 4.x fills fsdp_config with default values even without FSDP.
    fsdp_config_set = (isinstance(fsdp_config, str) and bool(fsdp_config.strip())) or (
        isinstance(fsdp_config, dict)
        and any(v not in (None, 0, False, "", [], {}) for v in fsdp_config.values())
    )
    if getattr(config, "fsdp", None) or fsdp_config_set or _env_true("ACCELERATE_USE_FSDP"):
        return "FSDP"
    if os.environ.get("UNSLOTH_GLOBAL_BATCH_SIZE", "").strip() not in ("", "0"):
        return "UNSLOTH_GLOBAL_BATCH_SIZE"
    return None


def _default_packing_batch_fixed(config):
    """True (after printing why) when default packing must leave the batch alone and so stays off."""
    reason = _default_packing_batch_fixed_reason(config)
    if reason is None:
        return False
    print(
        f"Unsloth: Default packing skipped: {reason}, where Unsloth cannot shrink the batch size and "
        f"gradient accumulation to match, so packing would cut optimizer steps per epoch. Training unpacked; "
        f"set packing = True in SFTConfig to pack anyway."
    )
    return True


class _DefaultPackingSkipped(Exception):
    """Raised from the train split's preparation to restart the trainer's __init__ without packing."""


def _guard_default_packing_steps(trainer):
    """TRL packs the train split before Trainer.__init__ reads the batch size, so it can still be shrunk here."""
    prepare = getattr(trainer, "_prepare_dataset", None)
    if prepare is None:
        return
    params = ("dataset", "processing_class", "args", "packing", "formatting_func", "dataset_name")
    done = []

    def guarded(*pargs, **pkwargs):
        bound = dict(zip(params, pargs))
        bound.update(pkwargs)
        config = bound.get("args")
        dataset = bound.get("dataset")
        if (
            done
            or not bound.get("packing")
            or bound.get("dataset_name") != "train"
            or config is None
        ):
            return prepare(*pargs, **pkwargs)
        done.append(True)
        packed = prepare(*pargs, **pkwargs)
        try:
            documents, rows = len(dataset), len(packed)
            batch_size = int(config.per_device_train_batch_size)
            grad_accum = int(config.gradient_accumulation_steps)
            drop_last = bool(getattr(config, "dataloader_drop_last", False))
            kept = _packed_documents(packed, documents)
        except Exception:
            return packed
        chosen = _default_packing_batch(documents, rows, batch_size, grad_accum, drop_last)
        if chosen is not None and kept < documents:
            chosen = _default_packing_batch(
                kept, rows, batch_size, grad_accum, drop_last, max_batch = chosen[0]
            )
        documents = kept
        unpacked_steps = _steps_per_epoch(documents, batch_size, grad_accum, drop_last)
        if chosen is None:
            packed_steps = _steps_per_epoch(rows, batch_size, grad_accum, drop_last)
            if unpacked_steps > _DEFAULT_PACKING_MAX_FEWER_STEPS * packed_steps:
                reason = (
                    f"{documents} documents fit {rows} packed rows, so batch size {batch_size} x gradient "
                    f"accumulation {grad_accum} would train {packed_steps} optimizer steps per epoch instead of "
                    f"{unpacked_steps}"
                )
            else:
                reason = f"only {documents} of {len(dataset)} documents have tokens to train on"
            # Restart __init__: the generated trainer caps pre-tokenized rows at max_length only when not packing.
            raise _DefaultPackingSkipped(
                f"Unsloth: Default packing skipped: {reason}. Training unpacked; set packing = True in SFTConfig "
                f"to pack anyway."
            )
        new_batch, new_accum = chosen
        if (new_batch, new_accum) != (batch_size, grad_accum):
            setattr(config, "per_device_train_batch_size", new_batch)
            setattr(config, "gradient_accumulation_steps", new_accum)
            setattr(config, "_unsloth_default_packing_batch", ((batch_size, grad_accum), chosen))
            shape = (
                f"Batch size x gradient accumulation {batch_size} x {grad_accum} -> {new_batch} x {new_accum} "
                f"keeps"
            )
        else:
            shape = f"Batch size x gradient accumulation {batch_size} x {grad_accum} keeps"
        packed_steps = _steps_per_epoch(rows, new_batch, new_accum, drop_last)
        trainer._unsloth_default_packing_note = (
            f"Unsloth: Packing is on by default: {documents} documents -> {rows} packed rows. {shape} about "
            f"{documents * new_batch * new_accum / rows:.1f} documents per optimizer step ({packed_steps} steps "
            f"per epoch, {unpacked_steps} unpacked). Set packing = False in SFTConfig (or "
            f"UNSLOTH_DEFAULT_PACKING=0) to turn it off."
        )
        return packed

    guarded._unsloth_default_packing_guard = True
    trainer._prepare_dataset = guarded


_RESPONSES_ONLY_PACKED_ROWS = []


def _responses_only_masks_packed_rows() -> bool:
    """A masker reading a packed row as one conversation mislabels its documents (unsloth-zoo #2543)."""
    if _RESPONSES_ONLY_PACKED_ROWS:
        return _RESPONSES_ONLY_PACKED_ROWS[0]
    ok = False
    try:
        from unsloth_zoo.dataset_utils import train_on_responses_only

        class _Tokenizer:
            def __call__(self, text, **kwargs):
                return SimpleNamespace(input_ids = {"<u>": [1], "<a>": [2]}.get(text, [7]))

        masker = train_on_responses_only(
            None,
            "<u>",
            "<a>",
            tokenizer = _Tokenizer(),
            return_function = True,
            last_response_only = True,
        )
        doc = [9, 1, 5, 2, 6]  # system, user, question, assistant, answer
        labels = masker({"input_ids": [doc + doc], "seq_lengths": [[5, 5]]})["labels"][0]
        ok = [int(t) for t in labels if int(t) != -100] == [6, 6]
    except Exception:
        ok = False
    _RESPONSES_ONLY_PACKED_ROWS.append(ok)
    return ok


def _env_size_above_one(name) -> bool:
    try:
        return int(os.environ.get(name, "1").strip() or 1) > 1
    except ValueError:
        return False


def _tp_cp_env_requested(cp_size = 1) -> bool:
    """cp x tp refuses packed rows; TP alone does not (test_tp_packed_rows_gloo.py)."""
    cp = (isinstance(cp_size, int) and cp_size > 1) or _env_size_above_one("UNSLOTH_CP_SIZE")
    return cp and _env_size_above_one("UNSLOTH_TP_SIZE")


def _should_auto_padding_free(config) -> bool:
    if config is None or _AUTO_PADDING_FREE_ENV_DISABLED or getattr(config, "packing", False):
        return False
    return getattr(config, "padding_free", None) is None


def _padding_choice_mode():
    try:
        from unsloth.utils.padding_choice import padding_choice_mode
        return padding_choice_mode()
    except Exception:
        return "auto"


def _auto_padding_choice(
    original_init, model, config, train_dataset, processing_class, args, kwargs
):
    try:
        from unsloth.utils.padding_choice import decide_auto_padding_free
        try:
            bound = inspect.signature(original_init).bind_partial(None, *args, **kwargs).arguments
        except Exception:
            bound = kwargs
        return decide_auto_padding_free(
            model, config, train_dataset, processing_class, bound.get("formatting_func")
        )
    except Exception as exc:
        return True, f"padding choice skipped ({type(exc).__name__})"


def _disable_sample_packing(config):
    if config is None:
        return
    for attr, value in (("packing", False), ("padding_free", False)):
        if hasattr(config, attr):
            setattr(config, attr, value)
    if hasattr(config, "remove_unused_columns"):
        setattr(config, "remove_unused_columns", True)
    setattr(config, "_unsloth_disable_auto_packing", True)


_AUTO_PACK_SKIP_MESSAGES = (
    "packing is not supported",
    "padding-free training",
    "passing a custom data collator",
)


def _should_skip_auto_packing_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(msg in message for msg in _AUTO_PACK_SKIP_MESSAGES)


def _should_skip_auto_padding_free_error(exc: Exception) -> bool:
    """Matches a reworded TRL padding_free + max_length error; both terms, so other errors propagate."""
    message = str(exc).lower()
    return "padding_free" in message and "max_length" in message


def _bound_splits(original_init, args, kwargs):
    """Bound by signature: TRL has moved these parameters between releases, so a fixed index is unsafe."""
    try:
        bound = inspect.signature(original_init).bind_partial(None, *args, **kwargs)
    except Exception:
        return kwargs.get("train_dataset"), kwargs.get("eval_dataset")
    return bound.arguments.get("train_dataset"), bound.arguments.get("eval_dataset")


def _wants_eval_logits(original_init, args, kwargs) -> bool:
    """The wrapped __init__ sets UNSLOTH_RETURN_LOGITS after the padding-free decision, so read the args here."""
    try:
        bound = inspect.signature(original_init).bind_partial(None, *args, **kwargs).arguments
    except Exception:
        bound = kwargs
    return any(
        bound.get(name) is not None for name in ("compute_metrics", "preprocess_logits_for_metrics")
    )


def _cap_is_enforceable_without_padding_free(config, train, evals) -> bool:
    """TRL's collator does not truncate, so pre-tokenized rows over max_length would train silently uncapped."""
    cap = getattr(config, "max_length", None)
    if not cap:
        return True
    try:
        from unsloth.models.rl import pretokenized_within_cap, splits_within_cap
    except Exception:
        return True  # nothing to check against; do not invent a failure
    packing = bool(getattr(config, "packing", False))
    # TRL's own default: eval_packing = None means "whatever packing is".
    eval_packing = getattr(config, "eval_packing", None)
    eval_packing = packing if eval_packing is None else bool(eval_packing)
    if not packing and not pretokenized_within_cap(train, cap):
        return False
    return eval_packing or splits_within_cap(evals, cap)


def _disable_padding_free(config):
    if config is None:
        return
    if hasattr(config, "padding_free"):
        setattr(config, "padding_free", False)


_VISION_DATASET_KEYS = frozenset(
    {
        "image",
        "images",
        "image_grid_thw",
        "image_position_ids",
        "image_sizes",
        "mm_token_type_ids",
        "pixel_attention_mask",
        "pixel_position_ids",
        "pixel_values",
        "pixel_values_videos",
        "video",
        "videos",
        "video_grid_thw",
    }
)


def _is_vlm_config(config, model_types = ()) -> bool:
    if any(
        hasattr(config, attr)
        for attr in ("vision_config", "img_processor", "image_token_index", "projector_config")
    ):
        return True

    architectures = getattr(config, "architectures", None) or ()
    try:
        from transformers.models.auto import modeling_auto

        mappings = (
            getattr(modeling_auto, "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES", {}) or {},
            getattr(modeling_auto, "MODEL_FOR_VISION_2_SEQ_MAPPING_NAMES", {}) or {},
        )
        registry_types = set().union(*(mapping.keys() for mapping in mappings))
        registry_classes = set().union(*(mapping.values() for mapping in mappings))
        config_types = set(model_types or ())
        model_type = getattr(config, "model_type", None)
        if model_type is not None:
            config_types.add(model_type)
        if not config_types.isdisjoint(registry_types) or any(
            architecture in registry_classes for architecture in architectures
        ):
            return True
    except Exception:
        pass
    return any(
        isinstance(architecture, str) and architecture.endswith("ForVisionText2Text")
        for architecture in architectures
    )


def _is_vision_dataset(dataset, *, unknown_is_vision = False) -> bool:
    if dataset is None:
        return False
    column_names = getattr(dataset, "column_names", None)
    if column_names is not None:
        return not _VISION_DATASET_KEYS.isdisjoint(column_names)
    # Unknown-schema streams cannot be safely probed without potentially dropping a sample.
    return unknown_is_vision


def _is_vision_eval_dataset(dataset, *, unknown_is_vision = False) -> bool:
    if isinstance(dataset, dict):
        return any(
            _is_vision_dataset(split, unknown_is_vision = unknown_is_vision)
            for split in dataset.values()
        )
    return _is_vision_dataset(dataset, unknown_is_vision = unknown_is_vision)


def _route_vision_assistant_only_loss(
    args,
    data_collator,
    model,
    processing_class,
    train_dataset,
    eval_dataset = None,
):
    """Call before TRL's __init__: if markers are found, Unsloth masks vision runs and unsets assistant_only_loss."""
    requested = getattr(args, "assistant_only_loss", False) or getattr(
        args, "_unsloth_assistant_only_loss", False
    )
    if not requested:
        return data_collator
    user_collator = data_collator
    if not isinstance(user_collator, _UnslothVisionDataCollatorBase):
        is_vision = (
            user_collator is None
            and hasattr(processing_class, "image_processor")
            and not isinstance(model, str)
            and (_is_vision_dataset(train_dataset) or _is_vision_eval_dataset(eval_dataset))
        )
        if not is_vision:
            # Keep the flag for unsloth_zoo / TRL, even when an earlier vision trainer on these args turned it off.
            args.assistant_only_loss = True
            return user_collator
    # A collator that already masks (user built, or routed by an earlier trainer) is not masked twice.
    if not getattr(user_collator, "train_on_responses_only", None):
        from unsloth_zoo.dataset_utils import get_chat_template_parts, train_on_responses_only

        processor = getattr(user_collator, "processor", None) or processing_class
        inner = getattr(processor, "tokenizer", processor)
        preset = hasattr(inner, "_unsloth_input_part") and hasattr(inner, "_unsloth_output_part")
        try:
            if preset:
                parts = (inner._unsloth_input_part, inner._unsloth_output_part)
            else:
                parts = get_chat_template_parts(processor)
            masker = train_on_responses_only(
                None,
                tokenizer = processor,
                return_function = True,
                **({} if preset else dict(instruction_part = parts[0], response_part = parts[1])),
            )
        except Exception as e:
            # TRL cannot mask without a template, a user / assistant exchange and stable markers either: leave it to TRL.
            args.assistant_only_loss = True
            print(
                "Unsloth: assistant_only_loss = True could not auto-detect the chat template's "
                f"user / assistant markers ({e}), so it is left to TRL. To mask with Unsloth, pass "
                "UnslothVisionDataCollator(model, tokenizer, train_on_responses_only = True, "
                "instruction_part = ..., response_part = ...) as data_collator."
            )
            return user_collator
        if user_collator is None:
            data_collator = UnslothVisionDataCollator(model, processing_class)
        else:
            data_collator = _own_collator(user_collator)
        data_collator.train_on_responses_only = masker
        print(
            "Unsloth: assistant_only_loss = True -> using Unsloth's train_on_responses_only "
            f"(instruction_part = {parts[0]!r}, response_part = {parts[1]!r})"
        )
    args._unsloth_assistant_only_loss = True
    args.assistant_only_loss = False
    return data_collator


_MULTIMODAL_DATASET_KEYS = _VISION_DATASET_KEYS | frozenset(
    {
        "audio",
        "audios",
        "audio_values",
        "input_features",
        "input_features_mask",
        "pixel_values_images",
    }
)
_MULTIMODAL_FEATURE_TYPES = ("Image", "Audio", "Video", "Pdf")
# Media-named keys (image_path, audio_url, ...) may be loaded by the processor even as strings.
_MEDIA_NAME_PARTS = ("image", "audio", "video", "pixel", "input_values", "input_features")


def _is_media_name(name) -> bool:
    if not isinstance(name, str):
        return False
    lowered = name.lower()
    return lowered in _MULTIMODAL_DATASET_KEYS or any(part in lowered for part in _MEDIA_NAME_PARTS)


def _features_have_media(features) -> bool:
    stack = [(features, False)]
    seen = 0
    while stack:
        node, nested = stack.pop()
        seen += 1
        if seen > 10_000:
            return True  # pathological schema: assume media rather than guess
        if type(node).__name__ in _MULTIMODAL_FEATURE_TYPES:
            return True
        if isinstance(node, dict):
            if any(_is_media_name(key) for key in node):
                return True
            # Only {"type", "text"} content parts are provably text.
            if nested and "type" in node and set(node) - {"type", "text"}:
                return True
            stack.extend((value, True) for value in node.values())
        elif isinstance(node, (list, tuple)):
            stack.extend((value, True) for value in node)
        else:
            inner = getattr(node, "feature", None)  # Sequence / List / LargeList
            if inner is not None:
                stack.append((inner, True))
    return False


def _is_text_only_dataset(dataset) -> bool:
    """Positively text-only: unknown schemas (lists, feature-less streams) count as media."""
    if dataset is None:
        return False
    column_names = getattr(dataset, "column_names", None)
    if column_names is None:
        return False
    if any(_is_media_name(name) for name in column_names):
        return False
    # with_transform / set_transform rows can carry images the stored columns do not show.
    if (getattr(dataset, "format", None) or {}).get("type") == "custom":
        return False
    features = getattr(dataset, "features", None)
    if features is None:
        # Streaming datasets lack types, so embedded images cannot be ruled out.
        return False
    return not _features_have_media(features)


def _is_text_only_eval_dataset(dataset) -> bool:
    if dataset is None:
        return True
    if isinstance(dataset, dict):
        return all(_is_text_only_dataset(split) for split in dataset.values())
    return _is_text_only_dataset(dataset)


def _install_text_prepended_position_ids(model):
    """Packed batches (they carry packed_seq_lengths) reach the model with [4, B, T] position_ids."""
    if getattr(model, "_unsloth_text_prepended_position_ids", False):
        return
    from .models.rl import _text_prepended_position_ids

    def pre_hook(module, args, kwargs):
        position_ids = kwargs.get("position_ids")
        if kwargs.get("packed_seq_lengths") is None or position_ids is None:
            return None
        if position_ids.dim() != 2:
            return None
        kwargs["position_ids"] = _text_prepended_position_ids(position_ids)
        return args, kwargs

    model.register_forward_pre_hook(pre_hook, with_kwargs = True)
    model._unsloth_text_prepended_position_ids = True


_PROCESSOR_TEXT_PACKING_MODELS = (
    frozenset(
        {"gemma3", "gemma3_text", "gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text"}
    )
    | _PROCESSOR_TEXT_PACKING_MROPE_MODELS
)


def _processor_text_only(
    processing_class,
    data_collator,
    train_dataset,
    eval_dataset,
    model_config,
    model = None,
) -> bool:
    """Text-only rows are safe to pack only where the model keeps packed documents apart."""
    if os.environ.get("UNSLOTH_PROCESSOR_TEXT_PACKING", "1").lower() in ("0", "false", "no", "off"):
        return False
    # TRL < 1.10 refuses packing / padding-free for any processor; skip a doomed __init__.
    if Version(trl.__version__) < Version("1.10.0"):
        return False
    if data_collator is not None:
        return False
    if getattr(processing_class, "tokenizer", None) is None:
        return False
    if not (_is_text_only_dataset(train_dataset) and _is_text_only_eval_dataset(eval_dataset)):
        return False
    model_type = getattr(model_config, "model_type", None)
    if model_type in _PROCESSOR_TEXT_PACKING_MODELS and (
        model_type in _PROCESSOR_TEXT_PACKING_MROPE_MODELS
        or not _uses_multimodal_rope(model_config)
    ):
        return True
    return _packed_rows_kept_apart(model, model_config)


# TRL < 1.10 raises the first two for any processor; 1.10+ the last two when a sample holds images.
_TRL_VLM_PACKING_REJECTIONS = (
    "packing is not supported for vision-language models",
    "padding-free training is yet not supported for vision-language models",
    "packing is not supported for vision datasets",
    "padding-free training is yet not supported for vision datasets",
)


def _is_trl_vlm_packing_rejection(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(msg in message for msg in _TRL_VLM_PACKING_REJECTIONS)


def _delegating_module_wrappers():
    """Wrappers with a variadic forward, and the attribute holding the checkpoint, not an inner decoder."""
    found = []
    for module_path, name, attribute in (
        ("torch.nn.parallel", "DataParallel", "module"),
        ("torch.nn.parallel", "DistributedDataParallel", "module"),
        ("torch.distributed.fsdp", "FullyShardedDataParallel", "module"),
        ("torch._dynamo.eval_frame", "OptimizedModule", "_orig_mod"),
    ):
        try:
            found.append((getattr(importlib.import_module(module_path), name), attribute))
        except Exception:
            continue
    return tuple(found)


_DELEGATING_MODULE_WRAPPERS = _delegating_module_wrappers()


def _mixed_adapter_wrappers():
    """PeftMixedModel has no get_base_model(); base_model.model is PEFT's own path to the checkpoint."""
    try:
        from peft import PeftMixedModel
        return ((PeftMixedModel, ("base_model", "model")),)
    except Exception:
        return ()


_MIXED_ADAPTER_WRAPPERS = _mixed_adapter_wrappers()


def _attribute_path(obj, path):
    for attribute in path:
        obj = getattr(obj, attribute, None)
        if obj is None:
            return None
    return obj


def _forward_accepts_packing_kwargs(model, name = "packed_seq_lengths") -> bool:
    """Unknown signatures answer True, so padding-free is not disabled for models that support it."""
    if model is None or isinstance(model, str):
        return True
    # Adapter wrappers forward **kwargs, so stop at the checkpoint underneath, not the inner decoder.
    target = model
    for _ in range(4):
        # Exact isinstance, so nothing else with the same attribute name is followed.
        inner = next(
            (
                held
                for wrapper, attribute in _DELEGATING_MODULE_WRAPPERS
                if isinstance(target, wrapper)
                for held in (getattr(target, attribute, None),)
                if held is not None and held is not target
            ),
            None,
        )
        if inner is not None:
            target = inner
            continue
        # PeftMixedModel lacks get_base_model, so the unwrap below would stop on a delegating forward
        mixed = next(
            (
                held
                for wrapper, path in _MIXED_ADAPTER_WRAPPERS
                if isinstance(target, wrapper)
                for held in (_attribute_path(target, path),)
                if held is not None and held is not target
            ),
            None,
        )
        if mixed is not None:
            target = mixed
            continue
        # PEFT own unwrap only: base_model is the inner decoder, which may take kwargs and misanswer
        unwrap = getattr(target, "get_base_model", None)
        if not callable(unwrap):
            break
        try:
            unwrapped = unwrap()
        except Exception:
            break
        if unwrapped is None or unwrapped is target:
            break
        target = unwrapped

    return _forward_signature_accepts_packing(getattr(target, "forward", None), name)


def _forward_signature_accepts_packing(forward, name = "packed_seq_lengths") -> bool:
    if forward is None:
        return True
    try:
        parameters = inspect.signature(forward).parameters
    except (TypeError, ValueError):
        return True
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return True
    return name in parameters


def _resolve_string_model_class(model_name, model_config, config_arg):
    """Resolved from the config; `from_pretrained` is never called. None leaves the post-init check as backstop."""
    if not isinstance(model_name, str) or model_config is None:
        return None

    # In-tree first, TRL's order: create_model_from_path never consults `auto_map`.
    for architecture in getattr(model_config, "architectures", None) or ():
        try:
            import transformers
            resolved = getattr(transformers, architecture, None)
        except Exception:
            resolved = None
        if isinstance(resolved, type):
            return resolved

    try:
        from transformers.models.auto import modeling_auto
    except Exception:
        modeling_auto = None
    for mapping_name in (
        "MODEL_FOR_CAUSAL_LM_MAPPING",
        "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING",
        "MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING",
        "MODEL_MAPPING",
    ):
        mapping = getattr(modeling_auto, mapping_name, None) if modeling_auto else None
        if mapping is None:
            continue
        try:
            resolved = mapping[type(model_config)]
        except Exception:
            continue
        if isinstance(resolved, type):
            return resolved

    # Remote code last: resolving `auto_map` executes a module from the repo, even beside a native architecture.
    trust_remote_code = _string_model_trust_remote_code(config_arg)
    init_kwargs = getattr(config_arg, "model_init_kwargs", None) or {}

    auto_map = getattr(model_config, "auto_map", None) or {}
    if not trust_remote_code or not isinstance(auto_map, dict):
        return None
    forward = {
        key: init_kwargs[key]
        for key in (
            "revision",
            "subfolder",
            "token",
            "use_auth_token",
            "cache_dir",
            "code_revision",
        )
        if key in init_kwargs
    }
    for auto_class in (
        "AutoModelForImageTextToText",
        "AutoModelForCausalLM",
        "AutoModelForVision2Seq",
        "AutoModelForSeq2SeqLM",
        "AutoModel",
    ):
        reference = auto_map.get(auto_class)
        if not isinstance(reference, str):
            continue
        try:
            from transformers.dynamic_module_utils import get_class_from_dynamic_module
            return get_class_from_dynamic_module(reference, model_name, **forward)
        except Exception:
            continue
    return None


def _string_model_trust_remote_code(config_arg):
    init_kwargs = getattr(config_arg, "model_init_kwargs", None) or {}
    if "trust_remote_code" in init_kwargs:
        return init_kwargs["trust_remote_code"]
    return getattr(config_arg, "trust_remote_code", None)


def _dispatches_batches(config) -> bool:
    accelerator_config = getattr(config, "accelerator_config", None)
    if isinstance(accelerator_config, dict):
        return accelerator_config.get("dispatch_batches") is True
    return getattr(accelerator_config, "dispatch_batches", None) is True


def _is_streaming_dataset(dataset) -> bool:
    if dataset is None:
        return False
    if isinstance(dataset, dict):
        return any(_is_streaming_dataset(split) for split in dataset.values())
    try:
        import torch
        if isinstance(dataset, torch.utils.data.IterableDataset):
            return True
    except Exception:
        pass
    return any(cls.__name__ == "IterableDataset" for cls in type(dataset).__mro__)


def _resolve_string_model_config(model_name, config_arg):
    """Config of a string `model=`, resolved early so packing guards run first; None if unloadable."""
    try:
        from transformers import AutoConfig

        init_kwargs = getattr(config_arg, "model_init_kwargs", None) or {}
        # Forward auth and cache args, or a private hybrid resolves as None and skips the shim.
        forward = {
            key: init_kwargs[key]
            for key in (
                "trust_remote_code",
                "revision",
                "subfolder",
                "token",
                "use_auth_token",
                "cache_dir",
                "code_revision",
            )
            if key in init_kwargs
        }
        # Honour top-level trust_remote_code as TRL does, or a remote hybrid skips the guard.
        top_level_trust_remote_code = getattr(config_arg, "trust_remote_code", None)
        if top_level_trust_remote_code is not None:
            forward.setdefault("trust_remote_code", top_level_trust_remote_code)
        return AutoConfig.from_pretrained(model_name, **forward)
    except Exception:
        return None


def _chunked_loss_bypasses_forward(config) -> bool:
    """TRL's default chunked_nll loss calls the backbone directly, so a forward wrapper never runs."""
    try:
        import trl.trainer.sft_trainer as _sft_trainer
    except Exception:
        return False
    if not hasattr(_sft_trainer, "_patch_chunked_ce_lm_head"):
        return False
    if getattr(config, "use_liger_kernel", False):
        return False  # liger forces loss_type="nll" -> normal forward
    return getattr(config, "loss_type", None) in (None, "chunked_nll")


from transformers import __version__ as transformers_version, ProcessorMixin, TrainerCallback

if Version(transformers_version) > Version("4.45.2"):

    def unsloth_train(trainer, *args, **kwargs):
        return trainer.train(*args, **kwargs)

else:

    def unsloth_train(trainer, *args, **kwargs):
        if len(args) != 0 or len(kwargs) != 0:
            raise RuntimeError(
                "Unsloth: Our custom gradient accumulation fixed trainer does not support other arguments.\n"
                "If you want to use our fix inside of HF, please update `transformers` to the latest version via:\n"
                "`pip uninstall transformers -y && pip install --upgrade --no-cache-dir transformers`"
            )
        print(
            "Unsloth: Using our custom gradient accumulation fixed trainer, which is not feature complete.\n"
            "If you want to use our fix inside of HF, please update `transformers` to the latest version via:\n"
            "`pip uninstall transformers -y && pip install --upgrade --no-cache-dir transformers`"
        )
        return _unsloth_train(trainer)


try:
    from trl import SFTConfig as TrainingArguments
except:
    from transformers import TrainingArguments


@dataclass
class QGaloreConfig:
    """Q-GaLore settings; pass as `q_galore_config` to UnslothTrainingArguments."""

    rank: int = 256
    update_proj_gap: int = 200
    scale: float = 0.25
    proj_quant: bool = True
    proj_quant_group_size: int = -1
    proj_quant_n_bit: int = 4
    weight_quant: bool = False
    stochastic_round: bool = True
    weight_group_size: int = 128
    cos_threshold: float = 0.4
    gamma_proj: float = 2.0
    queue_size: int = 5
    target_modules: Optional[List[str]] = None


_LORAPLUS_WITH_Q_GALORE = (
    "Unsloth: loraplus_lr_ratio cannot be combined with q_galore_config, "
    "the Q-GaLore optimizer would ignore it. Drop one of them."
)


@dataclass(init = False, repr = False, eq = False, **_KW_ONLY)
class UnslothTrainingArguments(TrainingArguments):
    # The SFTConfig captured at import can predate the patched TRL config.
    loraplus_lr_ratio: Optional[float] = None
    embedding_learning_rate: Optional[float] = None
    q_galore_config: Optional[Union[dict, str]] = None

    _unsloth_accepts_adamw_flash = True
    _unsloth_accepts_muon = True

    def __init__(
        self,
        embedding_learning_rate: float = None,
        q_galore_config: Optional[QGaloreConfig] = None,
        *args,
        loraplus_lr_ratio: Optional[float] = None,
        **kwargs,
    ):
        # LoRA+ (arXiv 2402.12354): lora_B trains at learning_rate * loraplus_lr_ratio; the paper picks 16.
        if loraplus_lr_ratio is not None and not loraplus_lr_ratio > 0:
            raise ValueError(
                f"Unsloth: loraplus_lr_ratio must be a positive number, got {loraplus_lr_ratio!r}."
            )
        if q_galore_config is not None and loraplus_lr_ratio is not None:
            raise ValueError(_LORAPLUS_WITH_Q_GALORE)
        if kwargs.get("max_steps", -1) is None:
            kwargs["max_steps"] = -1
        # From to_dict() or a HfArgumentParser flag.
        if isinstance(q_galore_config, str):
            q_galore_config = json.loads(q_galore_config)
        if isinstance(q_galore_config, dict):
            q_galore_config = QGaloreConfig(**q_galore_config)
        self.q_galore_config = q_galore_config
        self.embedding_learning_rate = embedding_learning_rate
        self.loraplus_lr_ratio = loraplus_lr_ratio
        # Imported here too: tests exec this class body in a namespace without the module imports.
        from unsloth.optimizers.flash_adamw import (
            _FLASH_ADAMW_PLACEHOLDER,
            is_flash_adamw,
            is_flash_adamw_marked,
            mark_flash_adamw,
            unmark_flash_adamw,
        )

        from unsloth.optimizers.muon import (
            _MUON_PLACEHOLDER,
            is_muon,
            is_muon_8bit,
            is_muon_marked,
            mark_muon,
            unmark_muon,
        )

        flash_adamw = is_flash_adamw(kwargs.get("optim", None))
        if flash_adamw:
            kwargs["optim"] = _FLASH_ADAMW_PLACEHOLDER
        from unsloth.optimizers.adamw_4bit import (
            is_adamw_4bit,
            is_adamw_4bit_marked,
            mark_adamw_4bit,
            unmark_adamw_4bit,
        )

        adamw_4bit = is_adamw_4bit(kwargs.get("optim", None))
        if adamw_4bit:
            kwargs["optim"] = "adamw_torch"
        muon = is_muon(kwargs.get("optim", None))
        muon_8bit = is_muon_8bit(kwargs.get("optim", None))
        if muon:
            kwargs["optim"] = _MUON_PLACEHOLDER
        # Not fields of the pristine SFTConfig captured at import.
        context_parallel = {
            "context_parallel_size": kwargs.pop("context_parallel_size", 1),
            "context_parallel_backend": kwargs.pop("context_parallel_backend", "auto"),
            "context_parallel_rotate_method": kwargs.pop(
                "context_parallel_rotate_method", "allgather"
            ),
        }
        fields = getattr(TrainingArguments, "__dataclass_fields__", {})
        kwargs.update({k: v for k, v in context_parallel.items() if k in fields})
        super().__init__(*args, **kwargs)
        for key, value in context_parallel.items():
            setattr(self, key, value)
        if flash_adamw or is_flash_adamw_marked(self):
            mark_flash_adamw(self)
        else:
            unmark_flash_adamw(self)
        if adamw_4bit or is_adamw_4bit_marked(self):
            mark_adamw_4bit(self)
        else:
            unmark_adamw_4bit(self)
        if muon or is_muon_marked(self):
            mark_muon(self, eight_bit = muon_8bit)
        else:
            unmark_muon(self)
        self.embedding_learning_rate = embedding_learning_rate
        self.loraplus_lr_ratio = loraplus_lr_ratio
        if self.eval_steps is not None and self.eval_strategy != "steps":
            warnings.warn(
                f"Unsloth: `eval_steps = {self.eval_steps}` is ignored because `eval_strategy` is "
                f"{getattr(self.eval_strategy, 'value', self.eval_strategy)!r}. "
                'Set `eval_strategy = "steps"` to evaluate every `eval_steps` steps.',
                stacklevel = 2,
            )

    def to_dict(self):
        # Loggers write this as JSON; left out when unset, as other trainers' configs report an unknown key.
        values = super().to_dict()
        config = values.pop("q_galore_config", None)
        if config is not None:
            values["q_galore_config"] = dataclasses.asdict(config)
        return values


def _embedding_weight_ids(model):
    embedding_ids = set()
    for owner in (model, getattr(model, "module", None)):
        for getter in ("get_input_embeddings", "get_output_embeddings"):
            try:
                module = getattr(owner, getter)()
                weight = getattr(module, "weight", None) if _token_rows(module) is None else None
            except Exception:
                continue
            if weight is not None:
                embedding_ids.add(id(weight))
        # Transformers 4.x can return None despite having an lm_head.
        head = getattr(owner, "lm_head", None)
        weight = getattr(head, "weight", None) if _token_rows(head) is None else None
        if weight is not None:
            embedding_ids.add(id(weight))
    return embedding_ids


def _create_unsloth_optimizer(
    model,
    optimizer_cls,
    optimizer_kwargs,
    embedding_lr = 5e-5,
    require_embedding_match = False,
    weight_decay = 0.0,
    decay_parameter_names = None,
    loraplus_lr_ratio = None,
    pipeline_stage = False,
):
    lr = optimizer_kwargs["lr"]
    split_embeddings = embedding_lr is not None
    if embedding_lr is None:
        embedding_lr = lr
    # transformers puts weight_decay in optimizer_kwargs only for schedule-free and stable_adamw.
    weight_decay = optimizer_kwargs.get("weight_decay", weight_decay)
    if decay_parameter_names is None:
        decay_parameter_names = [name for name, _ in model.named_parameters()]
    decay_parameter_names = set(decay_parameter_names)

    param_groups = {
        "non_embeddings": {},
        "embeddings": {},
    }

    lora_plus_names = set()
    getter_ids = _embedding_weight_ids(model)
    # For trainable_token_indices, the getters' merged .weight is never the parameter the optimizer steps.
    row_ids = _trainable_token_row_ids(model) if split_embeddings else set()
    factor_ids = _input_embedding_lora_ids(model) if split_embeddings else set()
    embedding_ids = (
        getter_ids | _embedding_module_weight_ids(model) | row_ids | factor_ids
        if split_embeddings
        else getter_ids
    )

    previous_groups = {"non_embeddings": {}, "embeddings": {}}
    base_groups = {"non_embeddings": {}, "embeddings": {}}
    # The layout before token rows took embedding_learning_rate (module_identity checkpoints).
    module_groups = {"non_embeddings": {}, "embeddings": {}}
    row_groups = {"non_embeddings": {}, "embeddings": {}}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        by_name = name.endswith("modules_to_save.default.weight")
        previous_groups["embeddings" if by_name else "non_embeddings"][name] = param
        was_embedding = by_name or id(param) in getter_ids
        base_groups["embeddings" if was_embedding else "non_embeddings"][name] = param
        is_embedding = id(param) in embedding_ids if split_embeddings else was_embedding
        by_rows = is_embedding and id(param) not in factor_ids
        by_module = by_rows and id(param) not in row_ids
        module_groups["embeddings" if by_module else "non_embeddings"][name] = param
        if factor_ids and row_ids:
            row_groups["embeddings" if by_rows else "non_embeddings"][name] = param
        if is_embedding:
            partial_name = name.split(".token_adapter.")[0] if id(param) in row_ids else name
            partial_name = partial_name.removesuffix(".modules_to_save.default.weight")
            partial_name = partial_name.removesuffix(".weight")
            partial_name = partial_name[partial_name.rfind(".") + 1 :]
            if id(param) in row_ids:
                partial_name += " trainable token rows"
            elif id(param) in factor_ids:
                partial_name = name
            if embedding_lr != lr:
                print(
                    f"Unsloth: Setting lr = {embedding_lr:.2e} instead of {lr:.2e} for {partial_name}."
                )
            param_groups["embeddings"][name] = param
        else:
            param_groups["non_embeddings"][name] = param
            if loraplus_lr_ratio is not None and ".lora_B." in name:
                lora_plus_names.add(name)

    if loraplus_lr_ratio is not None:
        # A pipeline stage holds only its layers: pp_env checked the whole model for LoRA B before the split.
        if not lora_plus_names and not pipeline_stage:
            raise ValueError(
                "Unsloth: loraplus_lr_ratio was set but no trainable LoRA B parameter was found, "
                "so LoRA+ would do nothing. Add LoRA adapters with get_peft_model, train "
                "without FSDP1, or drop loraplus_lr_ratio."
            )
        if lora_plus_names:
            print(
                f"Unsloth: LoRA+ enabled, lora_B lr = {lr * loraplus_lr_ratio:.2e} "
                f"({loraplus_lr_ratio:g} x {lr:.2e}) for {len(lora_plus_names)} tensors."
            )

    if require_embedding_match and not param_groups["embeddings"] and not base_groups["embeddings"]:
        raise ValueError(
            "Unsloth: embedding_learning_rate was requested but no embedding parameter "
            "matched after the model was wrapped, so the embeddings would train at the "
            "ordinary learning rate. FSDP flattens parameter names; use FSDP2, train "
            "without FSDP, or drop embedding_learning_rate."
        )

    # Empty groups are skipped: AdafactorSchedule reads each group's first parameter.
    def _layout(groups):
        grouped_parameters, roles = [], []
        for group, source, group_lr in (
            ("non_embeddings", "non_embeddings", lr),
            ("lora_plus", "non_embeddings", lr * (loraplus_lr_ratio or 1.0)),
            ("embeddings", "embeddings", embedding_lr),
        ):
            for decays in (True, False):
                params = [
                    param
                    for name, param in groups[source].items()
                    if (name in decay_parameter_names) is decays
                    and (group == "lora_plus") is (name in lora_plus_names)
                ]
                if not params:
                    continue
                grouped_parameters.append(
                    {
                        "params": params,
                        "weight_decay": weight_decay if decays else 0.0,
                        "lr": group_lr,
                    }
                )
                roles.append(group)
        return grouped_parameters, roles

    optimizer_grouped_parameters, group_roles = _layout(param_groups)
    previous_layouts = {}
    named = previous_groups["embeddings"].keys()
    before = base_groups["embeddings"].keys()
    current = param_groups["embeddings"].keys()
    if named != current:
        previous_layouts[None] = _group_layout(_layout(previous_groups)[0])
    if named != before and before != current:
        previous_layouts[True] = _group_layout(_layout(base_groups)[0])
    module_keys = module_groups["embeddings"].keys()
    if module_keys != current and module_keys != before:
        previous_layouts[_MODULE_IDENTITY_SPLIT] = _group_layout(_layout(module_groups)[0])
    if factor_ids and row_ids:
        previous_layouts[_TOKEN_ROWS_SPLIT] = _group_layout(_layout(row_groups)[0])
    if previous_layouts:
        if factor_ids:
            marker = _EMBEDDING_LORA_SPLIT
        elif module_keys != current:
            marker = _TOKEN_ROWS_SPLIT
        else:
            marker = _MODULE_IDENTITY_SPLIT if before != current else True
        for group in optimizer_grouped_parameters:
            group[_EMBEDDING_SPLIT_MARKER] = marker
    optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
    # As in Trainer.create_optimizer: keep embedding optimizer state in 32 bits under 8-bit bnb.
    if "bitsandbytes" in str(optimizer_cls) and optimizer_kwargs.get("optim_bits", None) == 8:
        import bitsandbytes
        from torch import nn

        manager = bitsandbytes.optim.GlobalOptimManager.get_instance()
        for module in model.modules():
            if isinstance(module, nn.Embedding):
                manager.register_module_override(module, "weight", {"optim_bits": 32})
    _install_legacy_resume(
        optimizer,
        legacy_params = list(previous_groups["non_embeddings"].values())
        + list(previous_groups["embeddings"].values()),
        legacy_sizes = (len(previous_groups["non_embeddings"]), len(previous_groups["embeddings"])),
        group_roles = group_roles,
        previous_layouts = previous_layouts,
    )
    return optimizer


_SUPER_CREATE_OPTIMIZER_TAKES_MODEL = None


def _super_create_optimizer_takes_model():
    """Asked of the signature, not a version: trl sits between us and transformers."""
    global _SUPER_CREATE_OPTIMIZER_TAKES_MODEL
    if _SUPER_CREATE_OPTIMIZER_TAKES_MODEL is None:
        try:
            parameters = inspect.signature(SFTTrainer.create_optimizer).parameters
            _SUPER_CREATE_OPTIMIZER_TAKES_MODEL = "model" in parameters
        except (TypeError, ValueError):
            _SUPER_CREATE_OPTIMIZER_TAKES_MODEL = False
    return _SUPER_CREATE_OPTIMIZER_TAKES_MODEL


# UNSLOTH_NVTX is read once, at import; changing it afterwards has no effect.
from .utils.nvtx_ranges import (
    NVTX_ENABLED as _NVTX_ENABLED,
    maybe_install_nvtx_ranges as _maybe_install_nvtx_ranges,
)


def _stock_create_optimizer(trainer, model = None):
    """Plain TRL trainers arrive through rl.py's routing wrapper, where super() would raise: run the wrapped one."""
    if isinstance(trainer, UnslothTrainer):
        parent = super(UnslothTrainer, trainer).create_optimizer
    else:
        method = type(trainer).create_optimizer
        while getattr(method, "_unsloth_lr_groups", False) and hasattr(method, "__wrapped__"):
            method = method.__wrapped__
        parent = method.__get__(trainer)
    if model is not None and _super_create_optimizer_takes_model():
        return parent(model)
    return parent()


class _WholeWeightsAfterTraining(TrainerCallback):
    def on_train_end(
        self,
        args,
        state,
        control,
        model = None,
        **kwargs,
    ):
        from unsloth.optimizers.q_galore_adamw import restore_whole_weights
        restore_whole_weights(model)


class UnslothTrainer(SFTTrainer):
    def create_optimizer(self, model = None):
        # The prepared model's parameters, not self.model's, are the ones to own under FSDP.
        target_model = model if model is not None else self.model

        q_galore_config = getattr(self.args, "q_galore_config", None)
        if q_galore_config is not None and self.optimizer is None:
            # Rechecked: args are mutable after __init__.
            if getattr(self.args, "loraplus_lr_ratio", None) is not None:
                raise ValueError(_LORAPLUS_WITH_Q_GALORE)
            embedding_lr = getattr(self.args, "embedding_learning_rate", None)
            # Class-qualified: plain TRL trainers reach this through rl.py's LoRA+ routing.
            return UnslothTrainer._create_q_galore_optimizer(
                self,
                q_galore_config,
                embedding_lr,
                model = target_model,
            )

        embedding_learning_rate = getattr(self.args, "embedding_learning_rate", None)
        loraplus_lr_ratio = getattr(self.args, "loraplus_lr_ratio", None)
        if embedding_learning_rate is None and loraplus_lr_ratio is None:
            if model is not None and _super_create_optimizer_takes_model():
                return super().create_optimizer(model)
            return super().create_optimizer()
        _check_loraplus_ratio(loraplus_lr_ratio)
        # Pipeline parallel: this stage's parameters only; models/pp_env.py checked the whole model at init.
        pipeline_stage = self.__dict__.get("_unsloth_pipeline_parallel") is not None
        if (
            pipeline_stage
            and self.optimizer is None
            and not any(p.requires_grad for p in target_model.parameters())
        ):
            # A frozen stage (adapters on later layers only) keeps the stock empty groups.
            return _stock_create_optimizer(self, model)

        if self.optimizer is None:
            # Trainer.create_optimizer prefers a user optimizer_cls_and_kwargs over args.optim.
            custom = getattr(self, "optimizer_cls_and_kwargs", None)
            if custom is not None:
                optimizer_cls, optimizer_kwargs = custom[0], dict(custom[1])
                optimizer_kwargs.setdefault("lr", self.args.learning_rate)
            else:
                from unsloth.optimizers.muon import is_muon_marked

                # Both pick embedding weights off the model.
                if is_muon_marked(self.args) or is_adamw_4bit_marked(self.args):
                    optimizer_cls, optimizer_kwargs = SFTTrainer.get_optimizer_cls_and_kwargs(
                        self.args, target_model
                    )
                else:
                    optimizer_cls, optimizer_kwargs = SFTTrainer.get_optimizer_cls_and_kwargs(
                        self.args
                    )
            self.optimizer = _create_unsloth_optimizer(
                target_model,
                optimizer_cls,
                optimizer_kwargs,
                embedding_learning_rate,
                require_embedding_match = (
                    model is not None and embedding_learning_rate is not None and not pipeline_stage
                ),
                weight_decay = self.args.weight_decay,
                decay_parameter_names = self.get_decay_parameter_names(target_model),
                loraplus_lr_ratio = loraplus_lr_ratio,
                pipeline_stage = pipeline_stage,
            )
        return self.optimizer

    def create_scheduler(
        self,
        num_training_steps: int,
        optimizer = None,
    ):
        scheduler = super().create_scheduler(num_training_steps, optimizer)
        return _install_legacy_scheduler_resume(scheduler, optimizer or self.optimizer)

    def _create_q_galore_optimizer(
        self,
        config: "QGaloreConfig",
        embedding_lr = None,
        model = None,
    ):
        if model is None:
            model = self.model
        from unsloth.optimizers.q_galore_adamw import (
            QGaLoreAdamW8bit,
            make_q_galore_param_groups,
            install_weight_quant_hooks,
            restore_whole_weights,
        )

        # A run interrupted between steps leaves 1-D placeholders, which the 2-D selection skips.
        restore_whole_weights(model)
        lr = self.args.learning_rate
        weight_decay = self.args.weight_decay

        param_groups = make_q_galore_param_groups(
            model,
            lr = lr,
            weight_decay = weight_decay,
            rank = config.rank,
            update_proj_gap = config.update_proj_gap,
            scale = config.scale,
            proj_quant = config.proj_quant,
            proj_quant_group_size = config.proj_quant_group_size,
            proj_quant_n_bit = config.proj_quant_n_bit,
            weight_quant = config.weight_quant,
            stochastic_round = config.stochastic_round,
            weight_group_size = config.weight_group_size,
            cos_threshold = config.cos_threshold,
            gamma_proj = config.gamma_proj,
            queue_size = config.queue_size,
            target_modules = config.target_modules,
        )

        if not any("rank" in group for group in param_groups):
            # FSDP1 1-D views never match Q-GaLore's 2-D selection; raise, not plain AdamW.
            raise ValueError(
                "Unsloth: Q-GaLore was requested but no parameter matched, so the run would "
                "silently be ordinary AdamW 8bit. Projection needs 2-D parameters; under FSDP "
                "they arrive 1-D (flattened or sharded), and native FSDP2 (UNSLOTH_FSDP2=1) "
                "refuses Q-GaLore too. Train without FSDP (one GPU or DDP), or set "
                "q_galore_config = None."
            )

        if embedding_lr is not None:
            param_to_name = {id(p): name for name, p in model.named_parameters()}
            embedding_ids = _embedding_weight_ids(model) | _embedding_module_weight_ids(model)

            new_groups = []
            for group in param_groups:
                if "rank" in group:
                    new_groups.append(group)
                    continue
                embed_params = []
                other_params = []
                for p in group["params"]:
                    name = param_to_name.get(id(p))
                    if name and id(p) in embedding_ids:
                        partial_name = name.removesuffix(".modules_to_save.default.weight")
                        partial_name = partial_name.removesuffix(".weight")
                        partial_name = partial_name[partial_name.rfind(".") + 1 :]
                        print(
                            f"Unsloth: Setting lr = {embedding_lr:.2e} instead of {lr:.2e} for {partial_name}."
                        )
                        embed_params.append(p)
                    else:
                        other_params.append(p)
                if other_params:
                    other_group = dict(group)
                    other_group["params"] = other_params
                    new_groups.append(other_group)
                if embed_params:
                    embed_group = dict(group)
                    embed_group["params"] = embed_params
                    embed_group["lr"] = embedding_lr
                    new_groups.append(embed_group)
            param_groups = new_groups

        self.optimizer = QGaLoreAdamW8bit(
            param_groups,
            lr = lr,
            weight_decay = weight_decay,
            betas = (self.args.adam_beta1, self.args.adam_beta2),
            eps = self.args.adam_epsilon,
            seed = getattr(self.args, "seed", 3407),
        )

        if config.weight_quant:
            QGaLoreAdamW8bit.init_weight_quantization(
                model,
                param_groups,
                group_size = config.weight_group_size,
                stochastic = config.stochastic_round,
            )
            # Pre-hooks dequantize INT8 before each forward, so the optimizer frees float memory between steps
            install_weight_quant_hooks(model)
            self.add_callback(_WholeWeightsAfterTraining())

        n_galore = sum(len(g["params"]) for g in param_groups if "rank" in g)
        n_other = sum(len(g["params"]) for g in param_groups if "rank" not in g)
        print(
            f"🦥 Unsloth: Q-GaLore enabled — "
            f"{n_galore} GaLore params (rank={config.rank}), "
            f"{n_other} standard params."
        )

        return self.optimizer


def _resolve_trainer_params(trainer_class, init_fn):
    """Some TRL trainers are thin `*args, **kwargs` wrappers: use the first MRO parent with named parameters."""
    params = inspect.signature(init_fn).parameters
    named = {
        k
        for k, v in params.items()
        if v.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        and k != "self"
    }
    if named:
        return set(params.keys())

    for cls in trainer_class.__mro__[1:]:
        if cls is object:
            continue
        parent_init = cls.__dict__.get("__init__")
        if parent_init is None:
            continue
        try:
            parent_params = inspect.signature(parent_init).parameters
            parent_named = {
                k
                for k, v in parent_params.items()
                if v.kind
                in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
                and k != "self"
            }
            if parent_named:
                return set(parent_params.keys())
        except (ValueError, TypeError):
            continue
    return set(params.keys())


def _ensure_warnings_issued(model):
    """Restore the `warnings_issued` dict that trl trainers write into.

    transformers set `self.warnings_issued = {}` in `PreTrainedModel.__init__` up
    to 5.0.0 and dropped it in 5.1.0. trl did not follow: grpo, dpo, online_dpo,
    kto, orpo, cpo, rloo and experimental bco still open `__init__` with
    `model.warnings_issued["estimate_tokens"] = True`, so the trainer cannot be
    built at all:

        AttributeError: 'Qwen2ForCausalLM' object has no attribute 'warnings_issued'

    models/rl.py already guards this, but only in the source it GENERATES, so the
    guard exists exactly when that generation succeeds. When it does not, unsloth
    falls back to trl's own class and the write is unguarded again. Measured, so
    the weaker claim is the right one: UNSLOTH_COMPILE_DISABLE=1 does NOT remove
    the generated module, which is still written with the guard in it, so that is
    not the gap this closes. The fallback is.

    Best-effort, and no stricter than the generated guard: a non-module (trl also
    accepts a repo id string) is left alone.
    """
    import torch

    if not isinstance(model, torch.nn.Module):
        return
    try:
        existing = getattr(model, "warnings_issued", None)
        if isinstance(existing, dict):
            return
        if existing is None:
            model.warnings_issued = {}
        else:
            # Preserve a non-dict value rather than discard it.
            try:
                model.warnings_issued = dict(existing)
            except Exception:
                model.warnings_issued = {}
    except Exception:
        # A model refusing the assignment is trl's to report.
        pass


def _route_unknown_trainer_kwargs(
    config_class,
    unknown,
    notify = None,
    already_supplied = None,
):
    """Split unknown names into `(to_config, to_trainer)`; unrecognised ones go to the trainer call to raise."""
    if not unknown:
        return {}, {}

    try:
        from .models.rl_config_compat import (
            classify_config_kwarg,
            removal_source,
            rename_source,
            rename_value_is_unset,
        )
    except Exception:
        # Tests AST-load this function into a bare namespace and supply the classifier through globals().
        classify_config_kwarg = globals().get("classify_config_kwarg")
        rename_source = globals().get("rename_source", lambda key: "TRL")
        removal_source = globals().get("removal_source", lambda key: "TRL")
        rename_value_is_unset = globals().get(
            "rename_value_is_unset", lambda cls, name, value: False
        )
        if classify_config_kwarg is None:
            return {}, dict(unknown)

    if notify is None:
        notify = print
    config_name = getattr(config_class, "__name__", str(config_class))

    to_config, to_trainer = {}, {}
    for key, value in unknown.items():
        try:
            verdict, detail = classify_config_kwarg(config_class, key)
        except Exception:
            verdict, detail = "unknown", None

        if verdict == "accepted":
            to_config[key] = value
        elif verdict == "rename":
            # A legacy Optional at its `None` default must not replace a real value.
            if rename_value_is_unset(config_class, detail, value):
                continue
            if already_supplied and detail in already_supplied:
                notify(
                    f"Unsloth: `{key}` was renamed to `{detail}` by {rename_source(key)} and "
                    f"this {config_name} accepts only the new name. You set both, so `{key}` "
                    f"is ignored and your `{detail}` is kept."
                )
                continue
            to_config[detail] = value
            notify(
                f"Unsloth: {rename_source(key)} renamed `{key}` to `{detail}`. "
                f"Forwarding your value to `{detail}` - update your code when convenient."
            )
        elif verdict == "retired":
            notify(
                f"Unsloth: `{key}` is not supported by the installed "
                f"{removal_source(key)}'s {config_name} and will be IGNORED - {detail}."
            )
        else:
            to_trainer[key] = value

    return to_config, to_trainer


def _config_family(config_class):
    # Plus the pristine TRL config it displaced: rebuilding one re-raises GRPOConfig's post-init checks.
    family = [config_class]
    cls = config_class
    while (
        "_unsloth_patched_rl_config" in cls.__dict__ or cls.__name__.startswith("Unsloth")
    ) and cls.__bases__:
        cls = cls.__bases__[0]
        family.append(cls)
    return tuple(family)


def _backwards_compatible_trainer(trainer_class, config_class):
    original_init = trainer_class.__init__

    @wraps(original_init)
    def new_init(self, *args, **kwargs):
        names = list(inspect.signature(original_init).parameters)[1:]
        index = names.index("args") if "args" in names else len(args)
        if len(args) > index:
            from transformers import TrainingArguments

            # Rebuilt below like a keyword one: trl does it after the length is set and cuts SFT rows to 1024 tokens.
            if isinstance(args[index], TrainingArguments) and not isinstance(
                args[index], _config_family(config_class)
            ):
                kwargs = dict(**dict(zip(names, args)), **kwargs)
                args = ()

        trainer_params = _resolve_trainer_params(trainer_class, original_init)

        if "processing_class" in trainer_params and "tokenizer" in kwargs:
            kwargs["processing_class"] = kwargs.pop("tokenizer")

        if ("args" in kwargs) and (Version(trl) >= Version("0.13.0.dev0")):
            training_args = kwargs.pop("args", None)

            # `discard`, not `remove`: a trainer may name its config something other than `args`.
            trainer_params.discard("self")
            trainer_params.discard("args")

            config_fields = {
                field.name: field for field in dataclasses.fields(config_class) if field.init
            }

            config_dict = {
                name: getattr(training_args, name)
                for name in config_fields
                if hasattr(training_args, name)
            }

            from transformers import TrainingArguments

            moved_params = set(inspect.signature(config_class).parameters.keys()) - set(
                inspect.signature(TrainingArguments).parameters.keys()
            )

            trainer_kwargs = {}
            additional_config_kwargs = {}
            unknown_kwargs = {}

            for key, value in kwargs.items():
                if key in trainer_params:
                    trainer_kwargs[key] = value
                elif key in moved_params or key in config_fields:
                    additional_config_kwargs[key] = value
                else:
                    unknown_kwargs[key] = value

            migrated, unroutable = _route_unknown_trainer_kwargs(
                config_class,
                unknown_kwargs,
                already_supplied = set(additional_config_kwargs),
            )
            additional_config_kwargs.update(migrated)
            trainer_kwargs.update(unroutable)

            # Moved fields may be set on an existing config without running its constructor.
            ratio = additional_config_kwargs.get("loraplus_lr_ratio")
            if ratio is not None and not ratio > 0:
                raise ValueError(
                    f"Unsloth: loraplus_lr_ratio must be a positive number, got {ratio!r}."
                )
            config_dict.update(additional_config_kwargs)

            # Reinitialising TrainingArguments would re-trigger the mutually-exclusive param checks.
            if not isinstance(training_args, TrainingArguments):
                config = config_class(**config_dict)
            elif not isinstance(training_args, _config_family(config_class)):
                # trl rebuilds plain TrainingArguments via to_dict(), dropping setattr'd kwargs, so rebuild here.
                dict_args = training_args.to_dict()
                dict_args["hub_token"] = training_args.hub_token
                dict_args.pop("push_to_hub_token", None)
                config = config_class(**{**dict_args, **additional_config_kwargs})
            else:
                # Every trl config subclasses TrainingArguments: set moved values on the caller's config.
                config = config_for_trainer(
                    training_args, trainer_kwargs.get("model", args[0] if args else None)
                )
                for key, value in additional_config_kwargs.items():
                    if key in config_fields or key in moved_params or key in migrated:
                        setattr(config, key, value)

            kwargs = trainer_kwargs
            kwargs["args"] = config
        _ensure_warnings_issued(args[0] if args else kwargs.get("model"))
        original_init(self, *args, **kwargs)
        if os.environ.get("UNSLOTH_LOG_MFU", "0") == "1":
            try:
                from .utils.mfu import add_mfu_callback
                add_mfu_callback(self)
            except Exception as exc:
                logger.warning(f"Unsloth: could not enable MFU logging ({exc}).")
        if os.environ.get("UNSLOTH_LOG_MOE_LOAD", "0") not in ("", "0"):
            try:
                from .utils.moe_load import add_moe_load_callback, moe_load_interval
                if moe_load_interval() > 0:
                    add_moe_load_callback(self)
            except Exception as exc:
                logger.warning(f"Unsloth: could not enable MoE routing load logging ({exc}).")
        if os.environ.get("UNSLOTH_MEMORY_REPORT", "0") != "0":
            try:
                from .utils.run_report import install_memory_report
                install_memory_report(self)
            except Exception as exc:
                logger.warning(f"Unsloth: could not enable the memory report ({exc}).")
        if os.environ.get("UNSLOTH_SYNC_REPORT", "0") != "0":
            try:
                from .utils.run_report import install_sync_report
                install_sync_report(self)
            except Exception as exc:
                logger.warning(f"Unsloth: could not enable the sync report ({exc}).")
        if os.environ.get("UNSLOTH_DEBUG_NONFINITE", "0") not in ("", "0"):
            try:
                from .utils.nonfinite_debug import install_nonfinite_debug
                install_nonfinite_debug(self)
            except Exception as exc:
                logger.warning(f"Unsloth: could not enable the non-finite module check ({exc}).")
        if _NVTX_ENABLED:
            _maybe_install_nvtx_ranges(self)

    return new_init


def _patch_sft_trainer_auto_packing(trl_module):
    sft_trainer = getattr(trl_module, "SFTTrainer", None)
    if sft_trainer is None:
        return
    if getattr(sft_trainer, "_unsloth_auto_packing_wrapped", False):
        return

    original_init = sft_trainer.__init__

    @wraps(original_init)
    def new_init(self, *args, **kwargs):
        # Set by a restart after default packing was skipped or refused: build this trainer unpacked.
        default_packing_off = self.__dict__.pop("_unsloth_default_packing_off", False)
        config_arg = args[1] if len(args) >= 2 else kwargs.get("args")
        if not default_packing_off:
            config_arg = config_for_trainer(config_arg, args[0] if args else kwargs.get("model"))
            if len(args) >= 2:
                args = (args[0], config_arg, *args[2:])
            elif config_arg is not None:
                kwargs["args"] = config_arg
        if config_arg is not None:
            _restore_default_packing_batch(config_arg)
        # A config reused for another trainer decides again, unless the user changed packing since.
        packing_unset = config_arg is not None and (
            getattr(config_arg, "packing", False) is None
            or (
                getattr(config_arg, "_unsloth_packing_unset", False)
                and getattr(config_arg, "packing", None)
                == getattr(config_arg, "_unsloth_packing_auto", None)
            )
        )
        if packing_unset:
            # Only while padding_free still holds the value Unsloth set; an explicit change is kept.
            if getattr(config_arg, "_unsloth_padding_free_auto", False) and (
                getattr(config_arg, "padding_free", None) is True
            ):
                setattr(config_arg, "padding_free", None)
            setattr(config_arg, "packing", False)
            setattr(config_arg, "_unsloth_packing_unset", True)
        elif config_arg is not None and getattr(config_arg, "_unsloth_packing_unset", False):
            setattr(config_arg, "_unsloth_packing_unset", False)
        if config_arg is not None and hasattr(config_arg, "_unsloth_padding_free_auto"):
            setattr(config_arg, "_unsloth_padding_free_auto", False)

        model = args[0] if len(args) >= 1 else kwargs.get("model")
        by_position = inspect.signature(original_init).bind_partial(self, *args).arguments
        _split_before_check(model, {**by_position, "kwargs": kwargs})
        model_config = None
        model_types = ()
        is_vlm = False
        is_unsupported_model = False
        is_hybrid = False
        is_encoder_decoder = False
        hybrid_varlen_active = False
        hybrid_opt_in_device = None
        if model is not None:
            model_config = getattr(model, "config", None)
            if model_config is None and isinstance(model, str):
                model_config = _resolve_string_model_config(model, config_arg)
            if model_config is not None:
                model_types = get_transformers_model_type(model_config)
                is_unsupported_model = _in_padding_free_blocklist(model_types)
                is_vlm = _is_vlm_config(model_config, model_types)
                is_encoder_decoder = bool(getattr(model_config, "is_encoder_decoder", False))
            hybrid_target = (
                SimpleNamespace(
                    config = model_config,
                    trust_remote_code = _string_model_trust_remote_code(config_arg),
                )
                if isinstance(model, str) and model_config is not None
                else model
            )
            is_hybrid = _is_hybrid_linear_attention_model(
                hybrid_target
            ) and not splits_rows_per_document(model, model_types)
            # Hybrid models pack only when the varlen shim's kernel checks and exactness probe pass.
            if (
                is_hybrid
                and not isinstance(model, str)
                and not _chunked_loss_bypasses_forward(config_arg)
            ):
                try:
                    hybrid_varlen_active = patch_hybrid_linear_attention_varlen(model)
                except Exception:
                    hybrid_varlen_active = False
                if hybrid_varlen_active:
                    hybrid_opt_in_device = hybrid_packing_opt_in_device(model)

        processing_class = (
            args[5] if len(args) >= 6 else kwargs.get("processing_class") or kwargs.get("tokenizer")
        )
        data_collator = args[2] if len(args) >= 3 else kwargs.get("data_collator")
        train_dataset = args[3] if len(args) >= 4 else kwargs.get("train_dataset")
        eval_dataset = args[4] if len(args) >= 5 else kwargs.get("eval_dataset")
        is_processor = isinstance(processing_class, ProcessorMixin)
        processor_text_only = is_processor and _processor_text_only(
            processing_class, data_collator, train_dataset, eval_dataset, model_config, model
        )
        # Remote code (trust_remote_code + auto_map) loads its own DeepSeek-V4.1 classes, not the native port.
        remote_code_v41 = (
            isinstance(model, str)
            and bool(_string_model_trust_remote_code(config_arg))
            and bool(getattr(model_config, "auto_map", None))
        )
        # The native DeepSeek-V4.1 port is text only although its composite config reads as a VLM.
        if (
            is_vlm
            and model is not None
            and not remote_code_v41
            and splits_rows_per_document(model, model_types)
        ):
            is_vlm = False
        is_auto_processor_vlm = is_vlm and processing_class is None
        is_vision_dataset = (
            data_collator is None
            and not is_processor
            and (
                _is_vision_dataset(train_dataset, unknown_is_vision = is_vlm)
                or _is_vision_eval_dataset(eval_dataset, unknown_is_vision = is_vlm)
            )
        )

        forward_rejects_packing = not _forward_accepts_packing_kwargs(model)
        _packing_gate_deferred = model is None or isinstance(model, str)
        _resolved_class = None
        if _packing_gate_deferred and isinstance(model, str):
            try:
                _resolved_class = _resolve_string_model_class(model, model_config, config_arg)
            except Exception:
                _resolved_class = None
            if _resolved_class is not None:
                forward_rejects_packing = not _forward_signature_accepts_packing(
                    getattr(_resolved_class, "forward", None)
                )
                # `_packing_gate_deferred` stays True: `auto_map` can name several classes, so a "yes" here is not proof.
        cp_size = getattr(config_arg, "context_parallel_size", 1) or 1
        is_ring_context_parallel = False
        ulysses_packing_blocker = None
        if isinstance(cp_size, int) and cp_size > 1:
            from .context_parallel import packs_rows, resolve_cp_backend

            # 'auto' (the default) is Ulysses unless the heads neither split nor pad.
            cp_backend = resolve_cp_backend(
                getattr(config_arg, "context_parallel_backend", None),
                cp_size,
                model if not isinstance(model, str) else None,
                packed = packs_rows(config_arg),
            )
            # Ring cannot keep packed rows apart.
            is_ring_context_parallel = cp_backend == "ring"
            # Kimi delta, Lightning and DeepSeek V3.2 / V4 Ulysses refuse packed batches.
            if cp_backend == "ulysses":
                from .context_parallel import ulysses_packing_blocker as _ulysses_packing_blocker
                ulysses_packing_blocker = _ulysses_packing_blocker(
                    None if _packing_gate_deferred else model,
                    model_types if _packing_gate_deferred else (),
                )
        boundary_blocker = packing_boundary_blocker(model, model_types)
        if (
            boundary_blocker is None
            and remote_code_v41
            and splits_rows_per_document(model, model_types)
        ):
            boundary_blocker = model_types[0] if model_types else model
        if (
            boundary_blocker is None
            and splits_rows_per_document(model, model_types)
            and (
                _dispatches_batches(config_arg)
                or any(_is_streaming_dataset(dataset) for dataset in (train_dataset, eval_dataset))
            )
        ):
            # Accelerate dispatch slices packed_seq_lengths on dim 0 too, so the per-document split loses its documents.
            boundary_blocker = "DeepSeek-V4.1 with a streaming dataset"
        # Read before __init__: the compiled trainer ends it with model.for_inference(), which sets the flag.
        eval_logits_wanted = os.environ.get(
            "UNSLOTH_RETURN_LOGITS", "0"
        ) == "1" or _wants_eval_logits(original_init, args, kwargs)
        # An explicit packing / padding_free = True is left for the capability check to refuse.
        auto_off_cp_tp = (
            _tp_cp_env_requested(cp_size)
            and not getattr(config_arg, "packing", False)
            and getattr(config_arg, "padding_free", None) is not True
        )
        pipeline_keeps_padding = False
        if _env_size_above_one("UNSLOTH_PP_SIZE"):
            from .parallel_capabilities import pipeline_packs_rows
            pipeline_keeps_padding = not pipeline_packs_rows(
                type(self),
                model,
                config_arg,
                kwargs.get("peft_config"),
                asked = bool(getattr(config_arg, "packing", False))
                or getattr(config_arg, "padding_free", None) is True,
            )
        blocked = (
            (data_collator is not None)
            or is_ring_context_parallel
            or ulysses_packing_blocker is not None
            or auto_off_cp_tp
            or pipeline_keeps_padding
            or (is_processor and not processor_text_only)
            or is_auto_processor_vlm
            or is_vision_dataset
            or is_unsupported_model
            or is_encoder_decoder
            or (is_hybrid and not hybrid_varlen_active)
            or eval_logits_wanted
            or forward_rejects_packing
        )
        requested_pack = bool(getattr(config_arg, "packing", False))
        requested_padding_free = getattr(config_arg, "padding_free", None) is True
        packed_rows = boundary_reason = None
        if (
            boundary_blocker is None
            and not blocked
            and (
                _should_pack(config_arg)
                or requested_padding_free
                or _should_auto_padding_free(config_arg)
                or getattr(config_arg, "eval_packing", None)
            )
        ):
            packed_rows, reason = _checked_packed_rows(
                model, model_config, asked = requested_pack or requested_padding_free
            )
            if packed_rows == "unchecked":
                boundary_reason = reason
            if packed_rows in ("mixes", "unchecked"):
                boundary_blocker = (
                    f"{model_types[0] if model_types else type(model).__name__} (packed rows)"
                )
        if boundary_blocker is not None:
            boundary_reason = (
                boundary_reason or f"{boundary_blocker} mixes tokens across packed documents"
            )
            if (
                not blocked
                and not requested_pack
                and (requested_padding_free or _should_auto_padding_free(config_arg))
            ):
                print(f"Unsloth: Padding-free batching off: {boundary_reason}.")
                requested_padding_free = False
            blocked = True
        per_document_blocker = None
        if boundary_blocker is None and splits_rows_per_document(model, model_types):
            per_document_blocker = None if blocked else per_document_packing_blocker(config_arg)
            if per_document_blocker is not None:
                if _should_pack(config_arg):
                    setattr(config_arg, "packing", False)
                    requested_pack = False
                    padding_free_left = getattr(config_arg, "padding_free", None) is not False and (
                        requested_padding_free or _should_auto_padding_free(config_arg)
                    )
                    logger.warning(
                        f"Unsloth: packing=True ignored ({per_document_blocker})"
                        + ("; padding-free batching stays on." if padding_free_left else ".")
                    )
                default_packing_off = True
            # Without packing the eval collator emits no position resets, which the model splits documents on.
            if (blocked or per_document_blocker is not None) and getattr(
                config_arg, "eval_packing", None
            ):
                setattr(config_arg, "eval_packing", False)
        if config_arg is not None and os.environ.get(
            "UNSLOTH_BLOCK_CUDAGRAPHS_PACK_PADDED", "0"
        ).strip().lower() in ("1", "true", "yes", "on"):
            # The block-graph collator packs padded rows only where packing itself is allowed.
            pack_padded_ok = (
                not blocked and boundary_blocker is None and per_document_blocker is None
            )
            if pack_padded_ok and packed_rows is None:
                packed_rows, reason = _checked_packed_rows(model, model_config)
                pack_padded_ok = reason is None
                if packed_rows == "unchecked":
                    logger.warning(f"Unsloth: padded rows are not packed ({reason}).")
            try:
                setattr(
                    config_arg,
                    "_unsloth_pack_padded_ok",
                    pack_padded_ok and packed_rows in (None, "as_is"),
                )
            except Exception:
                pass
        if blocked:
            if hasattr(config_arg, "packing"):
                setattr(config_arg, "packing", False)
            if hasattr(config_arg, "padding_free"):
                setattr(config_arg, "padding_free", False)
        # TRL resolves eval_packing on its own; packed eval batches would hit ring attention's varlen refusal.
        if (
            is_ring_context_parallel
            or ulysses_packing_blocker is not None
            or pipeline_keeps_padding
            or boundary_blocker is not None
        ) and getattr(config_arg, "eval_packing", None):
            setattr(config_arg, "eval_packing", False)

        if blocked and (requested_pack or requested_padding_free):
            reason = "custom data collator"
            if data_collator is None and is_processor and not processor_text_only:
                reason = "processor-based model"
            elif is_auto_processor_vlm:
                reason = "vision-language model with auto processor"
            elif is_vision_dataset:
                reason = "vision dataset"
            elif is_encoder_decoder:
                reason = "encoder-decoder model"
            elif is_hybrid and not hybrid_varlen_active:
                reason = "hybrid linear-attention model"
            elif is_unsupported_model:
                reason = f"unsupported model type(s): {', '.join(model_types)}"
            elif is_ring_context_parallel:
                reason = (
                    "ring context parallelism ('auto' chose ring: the attention heads cannot be split over "
                    f"{cp_size} ranks)"
                    if getattr(config_arg, "_unsloth_cp_backend_auto", False)
                    else "ring context parallelism; context_parallel_backend = 'ulysses' keeps it"
                )
            elif ulysses_packing_blocker is not None:
                reason = (
                    f"Ulysses context parallelism: {ulysses_packing_blocker} refuses packed batches"
                )
            elif pipeline_keeps_padding:
                reason = "pipeline parallel trains this model with padded rows only"
            elif boundary_blocker is not None:
                reason = boundary_reason
            elif forward_rejects_packing:
                blocker = (
                    _resolved_class.__name__
                    if _resolved_class is not None
                    else type(model).__name__
                )
                reason = f"{blocker}.forward() does not accept packed_seq_lengths"
            elif data_collator is None:
                reason = "UNSLOTH_RETURN_LOGITS=1"
            flag = "packing" if requested_pack else "padding_free"
            logger.warning(f"Unsloth: {flag}=True ignored ({reason}).")

        default_packing = False
        default_packing_saved = None
        if (
            packing_unset
            and not default_packing_off
            and not blocked
            and not is_processor
            and getattr(config_arg, "padding_free", None) is None
            and _default_packing_env_on()
            # Epoch runs only: packing would lengthen a fixed max_steps run.
            and (getattr(config_arg, "max_steps", -1) or -1) <= 0
        ):
            try:
                bound = inspect.signature(original_init).bind_partial(None, *args, **kwargs)
                formatting_func = bound.arguments.get("formatting_func")
            except Exception:
                formatting_func = kwargs.get("formatting_func")
            if (
                _default_packing_dataset(train_dataset, config_arg, formatting_func)
                and _responses_only_masks_packed_rows()
                and not _default_packing_batch_fixed(config_arg)
            ):
                # What an unpacked restart puts back.
                default_packing_saved = {
                    attr: getattr(config_arg, attr)
                    for attr in ("packing", "padding_free", "eval_packing", "remove_unused_columns")
                    if hasattr(config_arg, attr)
                }
                setattr(config_arg, "packing", True)
                if hasattr(config_arg, "eval_packing") and config_arg.eval_packing is None:
                    setattr(config_arg, "eval_packing", False)
                default_packing = True

        packing_active = False
        if _should_pack(config_arg) and not blocked:
            configure_sample_packing(config_arg)
            packing_active = True
            logger.info("Unsloth: Sample packing enabled for SFTTrainer instance.")
        per_document_rows = boundary_blocker is None and splits_rows_per_document(
            model, model_types
        )

        def _per_document_eval_unpacked():
            # Unpacked train batches leave the eval collator without position resets to split documents on.
            if per_document_rows and getattr(config_arg, "eval_packing", None):
                setattr(config_arg, "eval_packing", False)

        if not packing_active:
            _per_document_eval_unpacked()

        auto_padding_free_active = False
        padding_free_requested = getattr(config_arg, "padding_free", None) is True
        if not blocked:
            if padding_free_requested:
                configure_padding_free(config_arg)
            elif _should_auto_padding_free(config_arg):
                use_padding_free, choice_reason = _auto_padding_choice(
                    original_init, model, config_arg, train_dataset, processing_class, args, kwargs
                )
                # Padded batches leave pre-tokenized rows whole, so keep_end rows unpacked above go padding-free.
                if (
                    not use_padding_free
                    and packing_unset
                    and not default_packing
                    and _keep_end_rows(train_dataset, config_arg)
                    and _padding_choice_mode() == "auto"
                ):
                    use_padding_free = True
                if use_padding_free:
                    configure_padding_free(config_arg)
                    auto_padding_free_active = True
                    logger.info(
                        "Unsloth: Padding-free batching auto-enabled for SFTTrainer instance."
                    )
                else:
                    print(
                        f"Unsloth: Padded batches + per-block compile chosen over padding-free "
                        f"({choice_reason}). Set UNSLOTH_PADDING_CHOICE=padding_free to override."
                    )

        if packing_unset:
            setattr(config_arg, "_unsloth_packing_auto", getattr(config_arg, "packing", None))
            if default_packing or auto_padding_free_active:
                setattr(config_arg, "_unsloth_padding_free_auto", True)
        if default_packing:
            _guard_default_packing_steps(self)

        restart_unpacked = None
        try:
            original_init(self, *args, **kwargs)
        except _DefaultPackingSkipped as skipped:
            restart_unpacked = str(skipped)
        except ValueError as exc:
            if processor_text_only and not blocked and _is_trl_vlm_packing_rejection(exc):
                if requested_pack:
                    logger.warning(
                        "Unsloth: packing=True ignored (this TRL version refuses it for processors)."
                    )
                else:
                    logger.info("Unsloth: padding-free disabled for the processor (%s).", exc)
                for _attr in ("packing", "padding_free"):
                    if hasattr(config_arg, _attr):
                        setattr(config_arg, _attr, False)
                packing_active = False
                auto_padding_free_active = False
                blocked = True
                _per_document_eval_unpacked()
                # Release the failed attempt's frames (may hold a loaded model) before retrying.
                exc.__traceback__ = None
                original_init(self, *args, **kwargs)
            elif default_packing:
                # Default packing must never break a run that trained before.
                logger.info("Unsloth: default packing turned off (%s).", exc)
                exc.__traceback__ = None
                restart_unpacked = ""
            elif packing_active and _should_skip_auto_packing_error(exc):
                logger.info(
                    "Unsloth: Auto sample packing failed because trainer reported an incompatible setup (%s).",
                    exc,
                )
                _disable_sample_packing(config_arg)
                packing_active = False
                _per_document_eval_unpacked()
                original_init(self, *args, **kwargs)
            elif auto_padding_free_active and _should_skip_auto_padding_free_error(exc):
                train, evals = _bound_splits(original_init, args, kwargs)
                if not _cap_is_enforceable_without_padding_free(config_arg, train, evals):
                    raise
                logger.info(
                    "Unsloth: Auto padding-free disabled because the trainer rejected it (%s).",
                    exc,
                )
                _disable_padding_free(config_arg)
                auto_padding_free_active = False
                original_init(self, *args, **kwargs)
            else:
                raise
        except BaseException:
            _restore_default_packing_batch(config_arg)
            raise
        if restart_unpacked is not None:
            # Rebuild exactly as an unpacked run would be, with this config still Unsloth's to decide.
            _restore_default_packing_batch(config_arg)
            for attr, value in (default_packing_saved or {}).items():
                setattr(config_arg, attr, value)
            if packing_unset:
                setattr(config_arg, "_unsloth_packing_auto", getattr(config_arg, "packing", None))
            for attr in ("_prepare_dataset", "_unsloth_default_packing_note"):
                self.__dict__.pop(attr, None)
            if restart_unpacked:
                print(restart_unpacked)
            self.__dict__["_unsloth_default_packing_off"] = True
            return new_init(self, *args, **kwargs)
        if default_packing:
            _detach_default_packing_batch(self, config_arg)

        # Refuse, don't clear: TRL built its collator; clearing would cross example boundaries.
        if _packing_gate_deferred and not _forward_accepts_packing_kwargs(
            getattr(self, "model", None)
        ):
            if packing_active or getattr(config_arg, "padding_free", False):
                raise ValueError(
                    f"Unsloth: {type(getattr(self, 'model', None)).__name__}.forward cannot "
                    "take `packed_seq_lengths`, which packing and padding-free both pass, so "
                    "training would fail on the first step. This could not be detected before "
                    "the trainer was built because `model` was not given as a model and its "
                    "class could not be resolved from its config. Either load it first and pass "
                    "the model itself, and Unsloth will turn the two off for you, or set "
                    "`packing = False` and `padding_free = False` on the config."
                )

        loaded_types = model_types
        if _packing_gate_deferred and not loaded_types:
            loaded_config = getattr(getattr(self, "model", None), "config", None)
            try:
                loaded_types = get_transformers_model_type(loaded_config) if loaded_config else ()
            except Exception:
                loaded_types = ()
        loaded_model = getattr(self, "model", None)
        loaded_mixes = False
        if _packing_gate_deferred and (
            packing_active
            or getattr(config_arg, "padding_free", False)
            or getattr(config_arg, "eval_packing", False)
        ):
            loaded_mixes = packing_boundary_blocker(loaded_model, loaded_types) is not None
            if not loaded_mixes:
                packed_rows, reason = _checked_packed_rows(
                    loaded_model,
                    getattr(loaded_model, "config", None),
                    asked = requested_pack or requested_padding_free,
                )
                loaded_mixes = reason is not None
                if packed_rows == "unchecked":
                    boundary_reason = reason
        if loaded_mixes:
            boundary_reason = (
                boundary_reason
                or f"{type(loaded_model).__name__} mixes tokens across packed documents"
            )
            raise ValueError(
                f"Unsloth: {boundary_reason}. "
                "This could not be detected before the trainer was built because `model` was given by name. "
                "Load it first and pass the model itself, and Unsloth will turn packing off for you, or set "
                "`packing = False` and `padding_free = False` on the config."
            )
        if (
            _packing_gate_deferred
            and not per_document_rows
            and splits_rows_per_document(loaded_model, loaded_types)
        ):
            # Only known once the named model loaded; TRL already prepared its datasets, so refuse.
            late = per_document_packing_blocker(config_arg) if packing_active else None
            if late is None and not packing_active and getattr(config_arg, "eval_packing", False):
                late = "unpacked training leaves the eval batches without document boundaries"
            if (
                late is None
                and (packing_active or getattr(config_arg, "padding_free", False))
                and (
                    _dispatches_batches(config_arg)
                    or any(_is_streaming_dataset(d) for d in (train_dataset, eval_dataset))
                )
            ):
                late = "streaming dataset"
            if late is not None:
                raise ValueError(
                    f"Unsloth: DeepSeek-V4.1 cannot pack here ({late}), which could not be detected before the "
                    "trainer was built because `model` was given by name. Load it first and pass the model "
                    "itself, and Unsloth will turn packing off for you, or set `packing = False` and "
                    "`eval_packing = False` on the config."
                )

        trainer_args = getattr(self, "args", None)
        trainer_packing = bool(trainer_args and getattr(trainer_args, "packing", False))
        trainer_padding_free = bool(trainer_args and getattr(trainer_args, "padding_free", False))
        if getattr(trainer_args, "neftune_noise_alpha", None):
            install_packed_neftune_alpha(self.model)

        if blocked and trainer_args is not None:
            setattr(trainer_args, "packing", False)
            setattr(trainer_args, "padding_free", False)

        collator = getattr(self, "data_collator", None)
        # TRL's text collator also has `padding_free`; only the automatic packing below unpacks its evaluation.
        if isinstance(collator, UnslothVisionDataCollator) and collator.padding_free:
            reason = _collator_packing_conflict(self, eval_logits_wanted, forward_rejects_packing)
            if reason is None:
                verdict, reason = _checked_packed_rows(self.model, model_config, asked = True)
                if verdict == "mixes":
                    reason = f"the model's attention {reason}"
            if reason is not None:
                collator._padding_free = False
                logger.warning(
                    f"Unsloth: UnslothVisionDataCollator(padding_free=True) ignored ({reason})."
                )
            else:
                _unpacked_for_evaluation(self)

        if (
            packed_rows == "text_prepended"
            and not blocked
            and (trainer_packing or trainer_padding_free)
        ):
            _install_text_prepended_position_ids(self.model)
        if not blocked and trainer_packing and (packing_active or _should_pack(trainer_args)):
            enable_sample_packing(self.model, self)
            if is_hybrid and hybrid_opt_in_device is not None:
                print(
                    f"🦥 Unsloth: Packing enabled on {hybrid_opt_in_device} through "
                    f"{_HYBRID_PACKING_ENV_VAR}=1 (not on by default on this device). The speedup "
                    "depends on this device's attention kernels, so compare seconds per step "
                    "against packing = False."
                )
            elif default_packing:
                print(getattr(self, "_unsloth_default_packing_note", _DEFAULT_PACKING_NOTE))
            else:
                print("🦥 Unsloth: Packing enabled - training is >2x faster and uses less VRAM!")
        elif not blocked and trainer_padding_free:
            enable_padding_free_metadata(self.model, self)
            message = (
                "🦥 Unsloth: Padding-free auto-enabled, enabling faster training."
                if auto_padding_free_active
                else "🦥 Unsloth: Padding-free enabled, enabling faster training."
            )
            if default_packing:
                message = getattr(self, "_unsloth_default_packing_note", None) or message
            print(message)

        # packing = True / padding_free = True are the user's choice; the automatic ones must not change predict().
        if (
            not blocked
            and (default_packing or auto_padding_free_active)
            and one_row_per_example(collator) is not None
        ):
            _unpacked_for_evaluation(self)

        # Dataset-packed rows are full: cap each relayout forward at the input's tokens.
        set_relayout_min_rows(
            getattr(self, "model", None),
            bool(
                not blocked and trainer_packing and (packing_active or _should_pack(trainer_args))
            ),
        )
        install_token_budget(self)
        # Outermost wrapper, so it sees each micro-batch before UNSLOTH_TOKEN_BUDGET splits it.
        if os.environ.get("UNSLOTH_BATCH_REPORT", "0") != "0":
            try:
                from .utils.run_report import install_batch_report
                install_batch_report(self)
            except Exception as exc:
                logger.warning(f"Unsloth: could not enable the batch report ({exc}).")

        # A grad-enabled probe before train() leaves a poisoned Dynamo cache, and only RL trainers reset it.
        if not getattr(self, "_unsloth_train_reset_wrapped", False):
            try:
                from unsloth.models._utils import _unsloth_reset_stray_compile_cache

                _orig_train = self.train

                @wraps(_orig_train)
                def _train_with_reset(*train_args, **train_kwargs):
                    try:
                        _unsloth_reset_stray_compile_cache(self)
                    except Exception as e:
                        if type(e).__name__ == "UnsupportedBf16PlacementError":
                            raise
                    try:
                        return _orig_train(*train_args, **train_kwargs)
                    finally:
                        _release_dequant_cache()

                self.train = _train_with_reset
                self._unsloth_train_reset_wrapped = True
            except Exception:
                pass

    sft_trainer.__init__ = new_init
    sft_trainer._unsloth_auto_packing_wrapped = True


def _release_dequant_cache():
    import sys
    module = sys.modules.get("unsloth.kernels.dequant_cache")
    if module is not None:
        module.clear_dequant_cache()


def _patch_trl_trainer():
    import trl

    if hasattr(trl, "__UNSLOTH_BACKWARDS_COMPATIBLE__"):
        return
    if Version(trl) <= Version("0.11.0"):
        return

    import trl.trainer

    trl_classes = dir(trl.trainer)
    trl_trainers = set(x[: -len("Trainer")] for x in trl_classes if x.endswith("Trainer"))
    trl_configs = set(x[: -len("Config")] for x in trl_classes if x.endswith("Config"))
    trl_classes = list(trl_trainers & trl_configs)

    # Auto-packing wraps first, so a moved packing kwarg reaches config before it is decided.
    try:
        _patch_sft_trainer_auto_packing(trl)
    except Exception as exc:
        logger.warning(f"Unsloth: could not enable SFT auto-packing ({exc}).")

    def _accept_old_arguments(x):
        try:
            exec(
                f"trl.{x}Trainer.__init__ = _backwards_compatible_trainer(trl.{x}Trainer, trl.{x}Config)",
                globals(),
            )
        except:
            pass

    from .models._lazy_trainers import when_built

    for x in trl_classes:
        if not when_built(trl, f"{x}Trainer", partial(_accept_old_arguments, x)):
            _accept_old_arguments(x)

    trl.__UNSLOTH_BACKWARDS_COMPATIBLE__ = True
