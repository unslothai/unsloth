# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import logging
import math
import os
import psutil
import warnings
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional, List
from functools import wraps

import importlib
import inspect

import trl
from trl import SFTTrainer

from ._optimizer_groups import (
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
    packing_boundary_blocker,
    patch_hybrid_linear_attention_varlen,
    per_document_packing_blocker,
    set_relayout_min_rows,
    splits_rows_per_document,
)
from unsloth.utils.token_budget import install_token_budget
from unsloth_zoo.training_utils import (
    unsloth_train as _unsloth_train,
)
from unsloth_zoo.vision_utils import (
    UnslothVisionDataCollator as _UnslothVisionDataCollatorBase,
)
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


class UnslothVisionDataCollator(_UnslothVisionDataCollatorBase):
    """
    Drop-in zoo collator that validates local video paths on every batch
    (deduped across batches), applying formatting_func first so formatter-made
    paths are checked too. Raises FileNotFoundError on missing files instead
    of silently training on empty video tensors (issue #5085).
    """

    __slots__ = ("_checked_video_paths", "_padding_free", "_deferring_check", "_mm_rope_index")

    def __init__(
        self,
        *args,
        padding_free = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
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

    def _check_supervised(
        self,
        labels,
        attention_mask = None,
    ):
        if not getattr(self, "_deferring_check", False):
            return super()._check_supervised(labels, attention_mask)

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


def _stack_rows(docs):
    """Per-document labels / attention masks as one right-padded batch."""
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
    """Why a packing collator must fall back to padded rows, else None (the args-level gates miss it)."""
    if forward_rejects_packing:
        return "the model's forward() does not accept packed_seq_lengths"
    if wants_eval_logits:
        return "evaluation needs one prediction row per example"
    parallelism_config = getattr(getattr(trainer, "accelerator", None), "parallelism_config", None)
    if getattr(parallelism_config, "cp_enabled", False):
        return "context parallelism drops the per-document attention mask"
    return None


def _unpacked_for_evaluation(trainer, collator):
    """Pack training batches only: evaluation counts examples (and weights eval_loss) by input_ids.shape[0].
    A DataLoader captures its collate_fn when built, so build eval / test ones from an unpacked copy."""
    unpacked = copy.copy(collator)
    unpacked._padding_free = False

    def unpack(original):
        @wraps(original)
        def get_dataloader(*args, **kwargs):
            packed, trainer.data_collator = trainer.data_collator, unpacked
            try:
                return original(*args, **kwargs)
            finally:
                trainer.data_collator = packed

        return get_dataloader

    trainer.get_eval_dataloader = unpack(trainer.get_eval_dataloader)
    trainer.get_test_dataloader = unpack(trainer.get_test_dataloader)


_AUTO_PADDING_FREE_ENV_DISABLED = os.environ.get(
    "UNSLOTH_DISABLE_AUTO_PADDING_FREE", ""
).strip().lower() in {"1", "true", "yes", "on"}

PADDING_FREE_BLOCKLIST = {
    "gemma2",  # - gemma2:  Uses slow_attention_softcapping which has torch.compile issues
    "gpt_oss",  # - gpt_oss: Uses Flex Attention which doesn't handle padding_free correctly
}
# Hybrid linear-attention / SSM models leak recurrent and conv1d state across packed sequences;
# detected structurally by _is_hybrid_linear_attention_model.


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


# Default packing may cut optimizer steps per epoch by at most this factor. Packing k documents per row at an
# unchanged batch size and gradient accumulation cuts them by k: an epoch run then makes k times fewer updates at
# a learning rate tuned for the unpacked count and ends undertrained (6.7 documents per row: 75 -> 12 steps, eval
# loss 1.49 -> 1.67 on Qwen3-0.6B). Packing at matched documents per step reached the unpacked eval loss.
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
):
    """(batch size, gradient accumulation) for `rows` packed rows holding `documents` documents that keeps the
    documents per optimizer step near batch_size x grad_accum, or None when even 1 x 1 packs too many.

    Neither value grows, and the real (integer) optimizer steps per epoch drop by at most
    `_DEFAULT_PACKING_MAX_FEWER_STEPS`."""
    if documents <= 0 or rows <= 0 or batch_size < 1 or grad_accum < 1:
        return None
    unpacked = _steps_per_epoch(documents, batch_size, grad_accum, drop_last)
    wanted = (
        batch_size * grad_accum * rows / documents
    )  # packed rows per step at the unpacked docs per step
    best = None
    for new_batch in range(1, batch_size + 1):
        for new_accum in range(1, grad_accum + 1):
            steps = _steps_per_epoch(rows, new_batch, new_accum, drop_last)
            if steps < 1 or unpacked > _DEFAULT_PACKING_MAX_FEWER_STEPS * steps:
                continue
            # closest documents per step, then the larger batch (fewer micro-batches)
            key = (abs(math.log(new_batch * new_accum / wanted)), -new_batch)
            if best is None or key < best[0]:
                best = (key, (new_batch, new_accum))
    return None if best is None else best[1]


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
    """After __init__: the trainer keeps the batch shape default packing chose on a private copy of the
    caller's config, which gets its own values back, so building another trainer from it (or editing it)
    cannot change this one's schedule. Also drops the one-shot `_prepare_dataset` guard."""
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
    """Why default packing may not change this run's batch size and gradient accumulation, or None.

    Multi-GPU (documents per step include the world size), DeepSpeed (its config can hard-code
    train_batch_size), FSDP and UNSLOTH_GLOBAL_BATCH_SIZE (it resets gradient accumulation after the shrink)."""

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
    # transformers 4.x fills fsdp_config with defaults ({"min_num_params": 0, "xla": False, ...}) without FSDP.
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
    """Wrap this trainer's `_prepare_dataset` so default packing keeps optimizer steps per epoch.

    TRL packs the train split inside `__init__`, before `Trainer.__init__` reads the batch size and gradient
    accumulation, so the packed row count is known in time to shrink them by the documents per row. When even
    1 x 1 would cut steps per epoch by more than `_DEFAULT_PACKING_MAX_FEWER_STEPS`, `__init__` restarts
    unpacked instead (the behaviour before default packing)."""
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
        except Exception:
            return packed
        chosen = _default_packing_batch(documents, rows, batch_size, grad_accum, drop_last)
        unpacked_steps = _steps_per_epoch(documents, batch_size, grad_accum, drop_last)
        if chosen is None:
            packed_steps = _steps_per_epoch(rows, batch_size, grad_accum, drop_last)
            # Restart __init__ unpacked rather than re-preparing here: the generated trainer caps pre-tokenized
            # rows at max_length (and drops unsupervised ones) before _prepare_dataset, only when not packing.
            raise _DefaultPackingSkipped(
                f"Unsloth: Default packing skipped: {documents} documents fit {rows} packed rows, so batch size "
                f"{batch_size} x gradient accumulation {grad_accum} would train {packed_steps} optimizer steps "
                f"per epoch instead of {unpacked_steps}. Training unpacked; set packing = True in SFTConfig to "
                f"pack anyway."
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
    """train_on_responses_only runs after the trainer packed its dataset. A masker reading a packed row as one
    conversation trains the next document's system prompt and, with last_response_only, drops every earlier
    answer, so default packing waits for one that masks each document (unsloth-zoo #2543)."""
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


def _pipeline_parallel_env_requested() -> bool:
    try:
        return int(os.environ.get("UNSLOTH_PP_SIZE", "1").strip() or 1) > 1
    except ValueError:
        return False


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
    """(use_padding_free, reason) for an unset `padding_free` (unsloth/utils/padding_choice.py)."""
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
    """`(train_dataset, eval_dataset)` as the wrapped `__init__` will see them.

    Bound through the signature rather than indexed positionally: TRL has moved
    these parameters between releases, and a hardcoded index silently reads the
    data collator on the version that did.
    """
    try:
        bound = inspect.signature(original_init).bind_partial(None, *args, **kwargs)
    except Exception:
        return kwargs.get("train_dataset"), kwargs.get("eval_dataset")
    return bound.arguments.get("train_dataset"), bound.arguments.get("eval_dataset")


def _wants_eval_logits(original_init, args, kwargs) -> bool:
    """compute_metrics / preprocess_logits_for_metrics set UNSLOTH_RETURN_LOGITS, but only inside the
    wrapped __init__, after the padding-free decision: read them here so they block it as the flag does."""
    try:
        bound = inspect.signature(original_init).bind_partial(None, *args, **kwargs).arguments
    except Exception:
        bound = kwargs
    return any(
        bound.get(name) is not None for name in ("compute_metrics", "preprocess_logits_for_metrics")
    )


def _cap_is_enforceable_without_padding_free(config, train, evals) -> bool:
    """Whether dropping padding-free actually leaves something enforcing the cap.

    This fallback only runs when the exact source-text match in `rl.py` missed
    TRL's guard, which means the generated pre-tokenized truncation block was
    never inserted either. Turning `padding_free` off keeps `max_length` for
    TRL's collator, and that collator does not truncate: rows that already carry
    `input_ids` reach the model at full length. So the retry would convert a
    hard error into a silently uncapped run, which is strictly worse.

    Raw splits are fine -- prep tokenizes them under `max_length`. Only rows that
    are already tokenized are at risk, so scan for those and let the original
    error propagate when any is over.

    A packed split is fine too: the packer owns the overflow and chunks it, so
    an overlength row there is not an unenforced cap. `packing` and
    `eval_packing` are resolved separately because they can differ, and the
    generated exact-match path already excludes eval-packed splits from its own
    scan -- scanning them here refused a configuration that path accepts.
    """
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
    """SFT `assistant_only_loss = True` on a vision run masks with Unsloth's train_on_responses_only.

    TRL refuses vision assistant-only loss below transformers 5.18 and above it relies on processor
    assistant masks; UnslothVisionDataCollator never read the flag. Called before TRL's __init__:
    returns the collator to use and turns the flag off so TRL neither refuses nor masks again.
    When the chat template's markers cannot be detected, nothing changes and TRL behaves as before.
    Text runs are left to unsloth_zoo's dataset preparation."""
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
            # Text run (or a foreign collator): keep the flag for unsloth_zoo / TRL, even when an
            # earlier vision trainer built on these args turned it off.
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
            # Same cases TRL cannot mask either (no template, no user / assistant exchange,
            # unstable marker tokens): change nothing and let TRL behave as it always has.
            args.assistant_only_loss = True
            print(
                "Unsloth: assistant_only_loss = True could not auto-detect the chat template's "
                f"user / assistant markers ({e}), so it is left to TRL. To mask with Unsloth, pass "
                "UnslothVisionDataCollator(model, tokenizer, train_on_responses_only = True, "
                "instruction_part = ..., response_part = ...) as data_collator."
            )
            return user_collator
        data_collator = user_collator
        if data_collator is None:
            data_collator = UnslothVisionDataCollator(model, processing_class)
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


def _uses_multimodal_rope(model_config) -> bool:
    """mRoPE models build a packed mask only from 4-row position_ids; 2D ids leak across docs."""
    if model_config is None:
        return True  # unknown: assume the worst
    try:
        stack = [model_config.to_dict()]
    except Exception:
        return True
    seen = 0
    while stack:
        node = stack.pop()
        seen += 1
        if seen > 10_000:
            return True
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("mrope_section", "mrope_interleaved"):
                    return True
                if key in ("rope_type", "type") and value == "mrope":
                    return True
                if isinstance(value, (dict, list, tuple)):
                    stack.append(value)
        elif isinstance(node, (list, tuple)):
            stack.extend(x for x in node if isinstance(x, (dict, list, tuple)))
    return False


_KNOWN_MODEL_PACKAGES = ("transformers", "unsloth", "unsloth_zoo", "peft")


def _packed_rows_verdict(
    model,
    model_config,
    packed_lengths = True,
):
    """Whether packed rows keep documents apart: None (cannot be checked), "as_is", "text_prepended" or "mixes"."""
    import torch

    if model is None or isinstance(model, str) or not isinstance(model, torch.nn.Module):
        return None
    target = model.get_base_model() if callable(getattr(model, "get_base_model", None)) else model
    mrope = _uses_multimodal_rope(model_config)
    known = type(target).__module__.split(".")[0] in _KNOWN_MODEL_PACKAGES
    # The hybrid varlen shim wraps the outermost forward, so only a call through it is a packed training forward.
    hybrid = getattr(model, "_unsloth_varlen_forward_wrapped", False)
    if known and not hybrid and _is_hybrid_linear_attention_model(target):
        return None
    if splits_rows_per_document(target):
        return None
    config = getattr(target, "config", None)
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    vocab = getattr(text_config, "vocab_size", None)
    if next(target.parameters(), None) is None or not isinstance(vocab, int) or vocab < 20:
        return None
    if known and any(p.is_meta or hasattr(p, "ds_id") for p in target.parameters()):
        # Offloaded or ZeRO-3 weights: a forward outside the trainer's own wrappers cannot run.
        model_type = str(getattr(model_config, "model_type", "") or "").removesuffix("_text")
        if mrope and model_type not in _PROCESSOR_TEXT_PACKING_MROPE_MODELS:
            raise RuntimeError("the weights of this mRoPE model are offloaded or partitioned")
        return None
    cache = getattr(target, "_unsloth_packed_rows_verdicts", None)
    key = (getattr(text_config, "_attn_implementation", None), bool(hybrid), packed_lengths)
    if isinstance(cache, dict) and key in cache:
        return cache[key]
    from .models.rl import _packing_honored, _text_prepended_position_ids
    from .utils.packing import _install_packed_mask_position_ids

    # What packing itself installs for OPT-like models, whose mask builder never sees position_ids.
    _install_packed_mask_position_ids(target)

    # Known classes probe the backbone (its head cannot mix rows); others run whole (their head may drop position_ids).
    probes = [model if hybrid else target]
    if known and not hybrid:
        backbone = getattr(target, "model", None)
        if not isinstance(backbone, torch.nn.Module):
            backbone = getattr(target, "base_model", target)
        if backbone is not target:
            probes.insert(0, backbone)

    def honored(position_transform):
        for index, probe in enumerate(probes):
            try:
                return _packing_honored(
                    probe,
                    position_transform,
                    packed_lengths = packed_lengths,
                    compiled_blocks = not known,
                )
            except Exception:
                if index == len(probes) - 1:
                    raise

    verdict = "mixes"
    if honored(None):
        verdict = "as_is"
    elif mrope and honored(_text_prepended_position_ids):
        verdict = "text_prepended"
    try:
        target._unsloth_packed_rows_verdicts = {**(cache or {}), key: verdict}
        target._unsloth_packed_rows_verdict = verdict
    except Exception:
        pass
    return verdict


def _dpo_padding_free_allowed(model):
    """TRL's DPO `padding_free = True` flattens a batch into one row and passes position_ids alone."""
    if model is None or isinstance(model, str):
        return True
    base = model.get_base_model() if callable(getattr(model, "get_base_model", None)) else model
    try:
        # Nothing hands packed_seq_lengths to the hybrid shim or expands mRoPE position_ids on this route.
        mixes = _is_hybrid_linear_attention_model(base) or _packed_rows_verdict(
            model, getattr(base, "config", None), packed_lengths = False
        ) in ("mixes", "text_prepended")
    except Exception as error:
        logger.info(f"Unsloth: packed-row check failed ({type(error).__name__}: {error}).")
        mixes = True
    if mixes:
        logger.warning(
            f"Unsloth: padding_free=True ignored ({type(base).__name__} mixes tokens across packed documents)."
        )
    return not mixes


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


# mRoPE families whose text model expands 2D position_ids into the text row (transformers 5.2+),
# so packed text rows get the per-document mask, exactly as with processing_class=processor.tokenizer.
# qwen4_exp / qwen4_moe: their QSA indexer reads that mask, so block selection stays per document.
_PROCESSOR_TEXT_PACKING_MROPE_MODELS = frozenset(
    {"qwen3_5", "qwen3_5_moe", "qwen4_exp", "qwen4_moe"}
)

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
    """A processor on text-only rows tokenizes like its tokenizer, so packing is safe where the model keeps packed
    documents apart: families verified to equal each document alone, and any other whose probe run says so."""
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
    try:
        return _packed_rows_verdict(model, model_config) in ("as_is", "text_prepended")
    except Exception as error:
        logger.info(f"Unsloth: packed-row check failed ({type(error).__name__}: {error}).")
        return False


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


_HYBRID_CONFIG_MARKERS = (
    "linear_conv_kernel_dim",
    "linear_key_head_dim",
    "linear_value_head_dim",
    "full_attention_interval",
)


def _delegating_module_wrappers():
    """Wrappers whose forward is variadic over a real model, and the attribute holding it.

    Safe to follow where `PreTrainedModel.base_model` is not, because the attribute
    below IS the checkpoint rather than an inner decoder. Resolved tolerantly: FSDP
    and dynamo have both moved between torch versions.
    """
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
    """PEFT's mixed-adapter wrapper, and the path to the checkpoint under it.

    `PeftMixedModel` has no `get_base_model()`, so the unwrap below stops on its
    variadic forward. The path is PEFT's own accessor (peft_model.py:1083) for any
    config that is not prompt-learning, which mixed adapters cannot be.
    """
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
    """Can this model's forward be handed the packing metadata at all?

    Padding-free passes `packed_seq_lengths` down, and a forward naming neither it
    nor **kwargs raises TypeError on the first step (microsoft/Phi-4-reasoning-vision-15B).
    Unknown or uninspectable answers True: refusing on an unreadable signature would
    disable padding-free for models that support it.
    """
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
    """Signature check for a class or instance; shared so the two never disagree on padding-free."""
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
    """The class TRL is about to build, resolved from the config and no weights.

    A string `model=` has no forward to read, so without this the gate can only fail
    open and then refuse after `__init__`. `from_pretrained` is never called, so this
    costs at most the modeling module. Returns None when the class cannot be named,
    leaving the post-init check as the backstop rather than guessing.
    """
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

    # Then the auto mappings keyed by config class: lazy, and in-tree only.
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

    # Remote code LAST: resolving `auto_map` imports and executes a module from the
    # repo, and a checkpoint can carry a native `architectures` alongside it, so trying
    # it first would run code nothing else in the stack would have run.
    #
    # The grant is read by membership, as `_resolve_string_model_config` reads it, so an
    # explicit `model_init_kwargs["trust_remote_code"] = None` keeps its falsy meaning.
    # Disagreeing with that function would execute a module under a grant the config
    # load itself did not accept.
    trust_remote_code = _string_model_trust_remote_code(config_arg)
    init_kwargs = getattr(config_arg, "model_init_kwargs", None) or {}

    auto_map = getattr(model_config, "auto_map", None) or {}
    if not trust_remote_code or not isinstance(auto_map, dict):
        return None
    # Same auth keys as the config fetch, including the deprecated `use_auth_token` alias.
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


def _is_hybrid_linear_attention_model(model) -> bool:
    """Hybrid linear-attention/state-space models with causal conv1d leak state across packed
    sequences, so they must not be packed; detected by structural evidence, not model name."""
    if model is None:
        return False

    # Config-level: explicit hybrid layer schedule or linear-attn markers.
    for config in (
        getattr(model, "config", None),
        getattr(getattr(model, "config", None), "text_config", None),
    ):
        if config is None:
            continue
        layer_types = getattr(config, "layer_types", None)
        if isinstance(layer_types, (list, tuple)) and any(
            isinstance(t, str) and "linear_attention" in t for t in layer_types
        ):
            return True
        if any(hasattr(config, marker) for marker in _HYBRID_CONFIG_MARKERS):
            return True

    # Module-level: any recurrent / causal-conv mixer, whether or not the varlen shim can serve it.
    modules = getattr(model, "modules", None)
    if modules is None:
        return _config_has_stateful_mixer(
            getattr(model, "config", None),
            trust_remote_code = bool(getattr(model, "trust_remote_code", False)),
        )
    return any(_stateful_mixer_kind(module) is not None for module in modules())


def _config_has_stateful_mixer(config, trust_remote_code = False) -> bool:
    # A string model= only has its config here: build it on the meta device and classify its modules.
    if config is None or not hasattr(config, "model_type"):
        return False
    try:
        import torch
        from transformers import AutoModel, AutoModelForCausalLM
        with torch.device("meta"):
            try:
                model = AutoModelForCausalLM.from_config(
                    config, trust_remote_code = trust_remote_code
                )
            except Exception:
                model = AutoModel.from_config(config, trust_remote_code = trust_remote_code)
    except Exception:
        # Unclassifiable remote code may hide a recurrent mixer: fail closed.
        return bool(trust_remote_code and getattr(config, "auto_map", None))
    return any(_stateful_mixer_kind(module) is not None for module in model.modules())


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
        # Honour top-level trust_remote_code as TRL setdefault does, or a remote hybrid skips the guard
        top_level_trust_remote_code = getattr(config_arg, "trust_remote_code", None)
        if top_level_trust_remote_code is not None:
            forward.setdefault("trust_remote_code", top_level_trust_remote_code)
        return AutoConfig.from_pretrained(model_name, **forward)
    except Exception:
        return None


def _chunked_loss_bypasses_forward(config) -> bool:
    """TRL's default ``loss_type="chunked_nll"`` patches the model forward and calls
    the backbone directly, so a forward wrapper never runs. Detect it so hybrid
    packing stays on the padded path instead of silently skipping the varlen shim."""
    try:
        import trl.trainer.sft_trainer as _sft_trainer
    except Exception:
        return False
    if not hasattr(_sft_trainer, "_patch_chunked_ce_lm_head"):
        return False  # TRL has no chunked-CE path -> forward is not bypassed
    if getattr(config, "use_liger_kernel", False):
        return False  # liger forces loss_type="nll" -> normal forward
    return getattr(config, "loss_type", None) in (None, "chunked_nll")


# Unsloth gradient accumulation fix.
from transformers import __version__ as transformers_version, ProcessorMixin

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
    """Configuration for Q-GaLore optimizer integration.

    Pass an instance of this class to ``UnslothTrainingArguments`` (via
    ``q_galore_config``) to enable Q-GaLore training.
    """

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


class UnslothTrainingArguments(TrainingArguments):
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
        # LoRA+ (arXiv 2402.12354): lora_B trains at learning_rate * loraplus_lr_ratio; 16 is the paper's pick.
        if loraplus_lr_ratio is not None and not loraplus_lr_ratio > 0:
            raise ValueError(
                f"Unsloth: loraplus_lr_ratio must be a positive number, got {loraplus_lr_ratio!r}."
            )
        if q_galore_config is not None and loraplus_lr_ratio is not None:
            raise ValueError(_LORAPLUS_WITH_Q_GALORE)
        if kwargs.get("max_steps", -1) is None:
            kwargs["max_steps"] = -1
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
    # transformers puts weight_decay in optimizer_kwargs only for schedule-free and stable_adamw,
    # so reading it from there alone meant the 0.0 default always won (Trainer.create_optimizer).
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
    # trainable_token_indices rows: the getters' merged .weight is never the parameter the optimizer steps.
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
    # Same as Trainer.create_optimizer: keep embedding optimizer state in 32 bits under 8-bit bnb.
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
    """The optimizer the trainer builds without LoRA+ / embedding rates. A plain TRL trainer reaches
    UnslothTrainer.create_optimizer through rl.py's routing wrapper, where super() would raise: run the wrapped one."""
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
        # Pipeline parallel: this stage's parameters only (models/pp_env.py checked the whole model at init).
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
        """Build the Q-GaLore optimizer from a QGaloreConfig. ``model`` defaults to self.model."""
        if model is None:
            model = self.model
        from unsloth.optimizers.q_galore_adamw import (
            QGaLoreAdamW8bit,
            make_q_galore_param_groups,
            install_weight_quant_hooks,
        )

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
            # Fast param -> name lookup, O(N) instead of O(N*M).
            param_to_name = {id(p): name for name, p in model.named_parameters()}
            embedding_ids = _embedding_weight_ids(model) | _embedding_module_weight_ids(model)

            new_groups = []
            for group in param_groups:
                if "rank" in group:
                    # GaLore group: keep as-is, since no embeddings are here.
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

        n_galore = sum(len(g["params"]) for g in param_groups if "rank" in g)
        n_other = sum(len(g["params"]) for g in param_groups if "rank" not in g)
        print(
            f"🦥 Unsloth: Q-GaLore enabled — "
            f"{n_galore} GaLore params (rank={config.rank}), "
            f"{n_other} standard params."
        )

        return self.optimizer


# From trl >= 0.13.0 several params are passed to the trainer differently; patch to make the transition smooth.
def _resolve_trainer_params(trainer_class, init_fn):
    """Resolve the real named parameters for a trainer __init__.

    Some TRL trainers are thin ``*args, **kwargs`` wrappers; for those, walk the
    MRO and return the first parent with real named parameters.
    """
    params = inspect.signature(init_fn).parameters
    named = {
        k
        for k, v in params.items()
        if v.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        and k != "self"
    }
    if named:
        return set(params.keys())

    # Thin wrapper detected: walk the MRO for the real signature.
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
            # Preserve a non-dict value rather than discard it; trl only ever writes one boolean key.
            try:
                model.warnings_issued = dict(existing)
            except Exception:
                model.warnings_issued = {}
    except Exception:
        # A model refusing the assignment is trl's to report, not ours to turn into a different traceback.
        pass


def _route_unknown_trainer_kwargs(
    config_class,
    unknown,
    notify = None,
    already_supplied = None,
):
    """Split names neither side declares into `(to_config, to_trainer)` using
    `rl_config_compat`'s rename/retire policy, which otherwise only runs when a
    config is built; unrecognised names go back to the trainer call to raise there.

    `already_supplied` uses presence, not a default comparison, because `kwargs`
    holds only what the caller typed, so an explicit new name is never overwritten.
    """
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
        # tests/ AST-load this function into a bare namespace and supply the classifier through globals().
        classify_config_kwarg = globals().get("classify_config_kwarg")
        rename_source = globals().get("rename_source", lambda key: "TRL")
        removal_source = globals().get("removal_source", lambda key: "TRL")
        rename_value_is_unset = globals().get(
            "rename_value_is_unset", lambda cls, name, value: False
        )
        if classify_config_kwarg is None:
            # Unreachable in a real install; keep the value on the trainer.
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
            # A legacy Optional at its `None` default says nothing, so it must not replace a real value.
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

        # tokenizer is now processing_class.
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

            # Params in Config but not in TrainingArguments.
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
                    # Filing this with the config kwargs dropped it in silence.
                    unknown_kwargs[key] = value

            migrated, unroutable = _route_unknown_trainer_kwargs(
                config_class,
                unknown_kwargs,
                already_supplied = set(additional_config_kwargs),
            )
            additional_config_kwargs.update(migrated)
            trainer_kwargs.update(unroutable)

            config_dict.update(additional_config_kwargs)

            # Reinitialising TrainingArguments would re-trigger the mutually-exclusive param checks.
            if not isinstance(training_args, TrainingArguments):
                config = config_class(**config_dict)
            elif not isinstance(training_args, _config_family(config_class)):
                # Plain TrainingArguments: trl rebuilds via to_dict(), dropping setattr'd kwargs, so rebuild here as trl does.
                dict_args = training_args.to_dict()
                dict_args["hub_token"] = training_args.hub_token
                dict_args.pop("push_to_hub_token", None)
                config = config_class(**{**dict_args, **additional_config_kwargs})
            else:
                # Every trl config subclasses TrainingArguments: set moved values on the caller's config.
                config = training_args
                for key, value in additional_config_kwargs.items():
                    # `migrated` keys are already known to be accepted here.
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
        config_arg = None
        if len(args) >= 2:
            config_arg = args[1]
        else:
            config_arg = kwargs.get("args")
        # Set by a restart after default packing was skipped or refused: build this trainer unpacked.
        default_packing_off = self.__dict__.pop("_unsloth_default_packing_off", False)
        if config_arg is not None:
            _restore_default_packing_batch(config_arg)
        # The mark lets a config reused for another trainer decide again, unless the user changed packing since.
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
                # TRL builds a string model inside __init__; resolve its config now.
                model_config = _resolve_string_model_config(model, config_arg)
            if model_config is not None:
                model_types = get_transformers_model_type(model_config)
                is_unsupported_model = any(x in PADDING_FREE_BLOCKLIST for x in model_types)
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

        # Disable padding-free for VLMs / custom collators / blocklisted models
        forward_rejects_packing = not _forward_accepts_packing_kwargs(model)
        _packing_gate_deferred = model is None or isinstance(model, str)
        # Resolve the class a string names so it is a silent block like the rest; after __init__ only refuse.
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
                # `_packing_gate_deferred` deliberately stays True: `auto_map` can name
                # several classes, so a "yes" from the resolved one is not proof about the
                # instance. A correct "no" has already turned both flags off, which is the
                # condition the post-init check skips on, so leaving it armed is free.
        cp_size = getattr(config_arg, "context_parallel_size", 1) or 1
        is_ring_context_parallel = False
        ulysses_packing_blocker = None
        if isinstance(cp_size, int) and cp_size > 1:
            from .context_parallel import packs_rows, resolve_cp_backend

            # 'auto' (the default) is Ulysses unless the heads neither split nor pad, so packing stays on.
            cp_backend = resolve_cp_backend(
                getattr(config_arg, "context_parallel_backend", None),
                cp_size,
                model if not isinstance(model, str) else None,
                packed = packs_rows(config_arg),
            )
            # Ring cannot keep packed rows apart: packing goes off below, as before 'auto' existed.
            is_ring_context_parallel = cp_backend == "ring"
            # Kimi delta, Lightning and DeepSeek V3.2 / V4 Ulysses refuse packed batches (auto
            # padding-free would fail); string models are classified by their config's model types.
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
            # Accelerate dispatch (streaming, or dispatch_batches) slices every tensor on dim 0, packed_seq_lengths included,
            # so the per-document split loses its documents; streaming batches stay padded.
            boundary_blocker = "DeepSeek-V4.1 with a streaming dataset"
        # Read before __init__: the compiled trainer ends it with model.for_inference(), which sets the flag.
        eval_logits_wanted = os.environ.get(
            "UNSLOTH_RETURN_LOGITS", "0"
        ) == "1" or _wants_eval_logits(original_init, args, kwargs)
        # UNSLOTH_PP_SIZE: packed rows are not carried between pipeline stages yet (models/pp_env.py).
        is_pipeline_parallel_env = _pipeline_parallel_env_requested()
        # Auto-off only: an explicit packing / padding_free = True is left for the capability check to refuse.
        auto_off_cp_tp = (
            _tp_cp_env_requested(cp_size)
            and not getattr(config_arg, "packing", False)
            and getattr(config_arg, "padding_free", None) is not True
        )
        blocked = (
            (data_collator is not None)
            or is_ring_context_parallel
            or ulysses_packing_blocker is not None
            or is_pipeline_parallel_env
            or auto_off_cp_tp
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
        packed_rows = None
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
            try:
                packed_rows = _packed_rows_verdict(model, model_config)
            except Exception as error:
                packed_rows = "mixes"
                logger.info(f"Unsloth: packed-row check failed ({type(error).__name__}: {error}).")
            if packed_rows == "mixes":
                boundary_blocker = (
                    f"{model_types[0] if model_types else type(model).__name__} (packed rows)"
                )
        if boundary_blocker is not None:
            if (
                not blocked
                and not requested_pack
                and (requested_padding_free or _should_auto_padding_free(config_arg))
            ):
                print(
                    f"Unsloth: Padding-free batching off: {boundary_blocker} mixes tokens across "
                    "packed documents."
                )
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
            # The block-graph collator packs padded rows only where packing itself is allowed
            # (hybrid models need their varlen shim; mixing or text-prepended mRoPE rows never).
            pack_padded_ok = (
                not blocked and boundary_blocker is None and per_document_blocker is None
            )
            if pack_padded_ok and packed_rows is None:
                try:
                    packed_rows = _packed_rows_verdict(model, model_config)
                except Exception:
                    packed_rows = "mixes"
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
            or is_pipeline_parallel_env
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
            elif is_pipeline_parallel_env:
                reason = "pipeline parallel (UNSLOTH_PP_SIZE)"
            elif boundary_blocker is not None:
                reason = f"{boundary_blocker} mixes tokens across packed documents"
            elif forward_rejects_packing:
                # Name the real blocker (for a string `model=`, the resolved class).
                blocker = (
                    _resolved_class.__name__
                    if _resolved_class is not None
                    else type(model).__name__
                )
                reason = f"{blocker}.forward() does not accept packed_seq_lengths"
            elif data_collator is None:
                # Several places can set it, so name the flag, not a setter.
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
                # What an unpacked restart puts back (the caller's eval_packing = False among them).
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

        # Resolve padding_free: None (default) means auto-enable unless env-disabled or packing.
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
                    # Left unset (None), exactly as UNSLOTH_DISABLE_AUTO_PADDING_FREE=1 leaves it.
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
            # Default packing would cut optimizer steps per epoch.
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
            # Build the trainer exactly as an unpacked run would be: the generated trainer's max_length cap,
            # the padding choice and the caller's settings, with this config still Unsloth's to decide.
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
                try:
                    packed_rows = _packed_rows_verdict(
                        loaded_model, getattr(loaded_model, "config", None)
                    )
                except Exception as error:
                    logger.info(
                        f"Unsloth: packed-row check failed ({type(error).__name__}: {error})."
                    )
                loaded_mixes = packed_rows == "mixes"
        if loaded_mixes:
            raise ValueError(
                f"Unsloth: {type(getattr(self, 'model', None)).__name__} mixes tokens across packed documents, "
                "which could not be detected before the trainer was built because `model` was given by name. "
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
            # Mirror the block on the trainer args to avoid re-enabling later
            setattr(trainer_args, "packing", False)
            setattr(trainer_args, "padding_free", False)

        collator = getattr(self, "data_collator", None)
        # TRL's text collator also has `padding_free`; it must keep its wrapped, per-document eval batches.
        if isinstance(collator, UnslothVisionDataCollator) and collator.padding_free:
            reason = _collator_packing_conflict(self, eval_logits_wanted, forward_rejects_packing)
            if reason is None:
                try:
                    if _packed_rows_verdict(self.model, model_config) == "mixes":
                        reason = "the model's attention mixes tokens across packed documents"
                except Exception as error:
                    logger.info(
                        f"Unsloth: packed-row check failed ({type(error).__name__}: {error})."
                    )
            if reason is not None:
                collator._padding_free = False
                logger.warning(
                    f"Unsloth: UnslothVisionDataCollator(padding_free=True) ignored ({reason})."
                )
            else:
                _unpacked_for_evaluation(self, collator)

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
            if default_packing:  # default packing skipped to keep optimizer steps: say why
                message = getattr(self, "_unsloth_default_packing_note", None) or message
            print(message)

        # Dataset-packed rows are full: cap each relayout forward at the input's tokens (loaded model, final flags).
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

        # get_peft_model installs a pre-train forward detector for plain LoRA/vision models, but only RL
        # trainers run the reset via prepare_for_training_mode, so wire it into the SFT train() path too,
        # else a grad-enabled probe before train() leaves the poisoned Dynamo cache in place.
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
                        # Inference / saving after training get the memory the NF4 dequant cache held.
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

    for x in trl_classes:
        try:
            exec(
                f"trl.{x}Trainer.__init__ = _backwards_compatible_trainer(trl.{x}Trainer, trl.{x}Config)",
                globals(),
            )
        except:
            continue

    trl.__UNSLOTH_BACKWARDS_COMPATIBLE__ = True
