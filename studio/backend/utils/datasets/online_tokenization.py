# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Any, Optional

from loggers import get_logger

logger = get_logger(__name__)


MIN_ROWS_FOR_ONLINE = 10_000

MAX_ONLINE_WORKERS = 4

MIN_ONLINE_WORKERS = 2

DEFAULT_PREFETCH_FACTOR = 4

ENV_FLAG = "UNSLOTH_STUDIO_ONLINE_TOKENIZATION"

# Already tokenized columns, or prompt/completion splits, which the zoo tokenizes with a different function.
_PRETOKENIZED_COLUMNS = ("input_ids", "labels", "prompt", "completion")

# Unsloth's max_length scan reads this as proof every row is already truncated to that width.
TRUNCATION_ATTESTATION_ATTR = "_unsloth_truncated_to"


@dataclass(frozen = True)
class OnlineTokenizationDecision:
    enabled: bool
    reason: str
    workers: int = 0
    prefetch_factor: int = 0
    prewarm_batches: int = 0
    checks: tuple = field(default = ())

    def as_log_line(self) -> str:
        if not self.enabled:
            return f"Online tokenization: off ({self.reason})"
        return (
            f"Online tokenization: on ({self.reason}); "
            f"workers={self.workers}, prefetch={self.prefetch_factor}, "
            f"prewarm={self.prewarm_batches} microbatches"
        )


def env_override() -> Optional[bool]:
    """Forcing on drops only the heuristic gates; correctness gates always stand."""
    raw = os.environ.get(ENV_FLAG)
    if raw is None:
        return None
    raw = raw.strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    return None


def dataloader_worker_start_method() -> Optional[str]:
    """get_start_method() without allow_none pins the default, so later set_start_method() raises."""
    try:
        import multiprocessing

        explicit = multiprocessing.get_start_method(allow_none = True)
        if explicit:
            return explicit
        methods = multiprocessing.get_all_start_methods()
        return methods[0] if methods else None
    except Exception:  # noqa: BLE001 - unreadable reads as "not fork"
        return None


def platform_supports_dataloader_workers() -> bool:
    """Spawn and forkserver workers re-import without Unsloth's in-process sys.path changes."""
    if sys.platform in ("win32", "darwin"):
        return False
    return dataloader_worker_start_method() == "fork"


def trl_supports_skip_prepare_dataset() -> bool:
    try:
        import dataclasses

        from trl import SFTConfig, SFTTrainer
    except Exception:  # noqa: BLE001 - no TRL means no SFT run at all
        return False

    try:
        names = {f.name for f in dataclasses.fields(SFTConfig)}
    except Exception:  # noqa: BLE001
        names = set(getattr(SFTConfig, "__annotations__", {}) or {})
    if "dataset_kwargs" not in names:
        return False

    try:
        import inspect
        source = inspect.getsource(SFTTrainer.__init__)
    except Exception:  # noqa: BLE001
        return True
    return "skip_prepare_dataset" in source


def dataset_supports_with_transform(dataset: Any) -> bool:
    """IterableDataset also has with_transform, and a stream must not be touched."""
    try:
        from datasets import Dataset as HfDataset
        from datasets import IterableDataset as HfIterableDataset
    except Exception:  # noqa: BLE001
        return False
    if isinstance(dataset, HfIterableDataset):
        return False
    if not isinstance(dataset, HfDataset):
        return False
    return callable(getattr(dataset, "with_transform", None))


def is_processor(processing_class: Any) -> bool:
    try:
        from transformers import ProcessorMixin
        if isinstance(processing_class, ProcessorMixin):
            return True
    except Exception:  # noqa: BLE001
        pass
    return hasattr(processing_class, "tokenizer")


def model_needs_token_type_ids(model: Any, processing_class: Any) -> bool:
    """The zoo adds token_type_ids for Gemma-family causal masks, so decline those models."""
    marker = "create_" + "causal_mask_mapping"
    try:
        candidates = [model, getattr(model, "model", None)]
        for candidate in candidates:
            if candidate is None:
                continue
            module = sys.modules.get(type(candidate).__module__)
            if module is not None and hasattr(module, marker):
                return True
    except Exception:  # noqa: BLE001
        return True

    try:
        for base in type(processing_class).__mro__:
            base_module = getattr(base, "__module__", "") or ""
            if "transformers.models." not in base_module:
                continue
            modelling = base_module.replace(".processing_", ".modeling_")
            module = sys.modules.get(modelling)
            if module is not None and hasattr(module, marker):
                return True
    except Exception:  # noqa: BLE001
        return True
    return False


def dataset_column_names(dataset: Any) -> tuple:
    names = getattr(dataset, "column_names", None)
    if isinstance(names, dict):
        return tuple({c for value in names.values() for c in (value or [])})
    if names is None:
        return ()
    return tuple(names)


def text_column_defect(dataset: Any, text_field: str) -> Optional[str]:
    """The lazy view hits a null or non-string row only when sampled, maybe hours in, so check up front."""
    try:
        from datasets import Value
        features = getattr(dataset, "features", None) or {}
        feature = features.get(text_field)
    except Exception:  # noqa: BLE001 - unreadable schema stays eager
        return f"the type of '{text_field}' could not be read"

    if not isinstance(feature, Value) or feature.dtype not in ("string", "large_string"):
        described = getattr(feature, "dtype", None) or type(feature).__name__
        return f"'{text_field}' holds {described}, not strings"

    try:
        nulls = int(dataset.data.column(text_field).null_count)
    except Exception:  # noqa: BLE001
        return f"'{text_field}' could not be checked for null rows"
    if nulls > 0:
        return f"'{text_field}' has {nulls:,} null row{'' if nulls == 1 else 's'}"
    return None


def resolve_worker_count(desired: Optional[int] = None) -> int:
    if not platform_supports_dataloader_workers():
        return 0
    try:
        from utils.hardware import dataset_map_num_proc
        available = dataset_map_num_proc(desired, serial_as_none = True)
    except Exception:  # noqa: BLE001
        available = None
    if not available or available < MIN_ONLINE_WORKERS:
        return 0
    return int(min(available, MAX_ONLINE_WORKERS))


def host_memory_snapshot() -> Optional[tuple]:
    """In a container psutil sees the whole machine, so cap by cgroup headroom."""
    try:
        import psutil
        from utils import host_memory

        rss = int(psutil.Process().memory_info().rss)
        available = host_memory.usable_mib(
            int(psutil.virtual_memory().available) // (1 << 20), host_memory.cgroup_headroom_mib()
        )
        return None if available is None else (rss, int(available) << 20)
    except Exception:  # noqa: BLE001 - unreadable reads as "no pressure"
        return None


def host_memory_fork_veto(
    offload_layers: Any = 0, host_memory: Optional[tuple] = None
) -> Optional[str]:
    """Forked workers share pages copy-on-write; rewritten ones are held twice and can OOM."""
    if offload_layers:
        return "Block Swap keeps offloaded layers in host RAM, which a fork would duplicate"
    snapshot = host_memory_snapshot() if host_memory is None else host_memory
    if snapshot is None:
        return None
    rss, available = snapshot
    if rss <= available:
        return None
    gib = 1024**3
    return (
        f"trainer holds {rss / gib:.1f} GiB of host RAM with {available / gib:.1f} GiB "
        f"available, more than a fork can safely duplicate"
    )


def prewarm_batch_count(grad_accum: int, workers: int, prefetch_factor: int) -> int:
    """Nonzero marks the run as online; the preflight pulls one batch, not this many."""
    return max(1, int(grad_accum or 1), int(workers or 0) * int(prefetch_factor or 0))


def _epoch_count(num_train_epochs: Optional[float], max_steps: Optional[int]) -> float:
    if max_steps and int(max_steps) > 0:
        return float("inf")
    try:
        return float(num_train_epochs if num_train_epochs is not None else 1.0)
    except (TypeError, ValueError):
        return float("inf")


def decide_online_tokenization(
    *,
    dataset: Any,
    eval_dataset: Any = None,
    processing_class: Any = None,
    model: Any = None,
    text_field: str = "text",
    packing: bool = False,
    is_vlm: bool = False,
    is_audio: bool = False,
    is_audio_vlm: bool = False,
    is_deepseek_ocr: bool = False,
    is_cpt: bool = False,
    raw_text_mode: bool = False,
    has_custom_collator: bool = False,
    train_on_completions: bool = False,
    dataset_streaming: bool = False,
    num_train_epochs: Optional[float] = 1.0,
    max_steps: Optional[int] = 0,
    grad_accum: int = 1,
    row_count: Optional[int] = None,
    workers: Optional[int] = None,
    prefetch_factor: int = DEFAULT_PREFETCH_FACTOR,
    resolved_max_steps_epochs: Optional[float] = None,
    offload_layers: Any = 0,
    host_memory: Optional[tuple] = None,
) -> OnlineTokenizationDecision:
    checks: list = []

    def veto(reason: str) -> OnlineTokenizationDecision:
        checks.append((reason, False))
        return OnlineTokenizationDecision(enabled = False, reason = reason, checks = tuple(checks))

    override = env_override()
    if override is False:
        return veto(f"{ENV_FLAG}=0")

    if not platform_supports_dataloader_workers():
        if sys.platform in ("win32", "darwin"):
            return veto(f"{sys.platform} spawns DataLoader workers")
        return veto(
            f"DataLoader workers would start by "
            f"{dataloader_worker_start_method() or 'an unknown method'}, not fork"
        )
    if not trl_supports_skip_prepare_dataset():
        return veto("this TRL has no skip_prepare_dataset hook")
    if is_vlm or is_audio_vlm or is_deepseek_ocr:
        return veto("multimodal model")
    if is_audio:
        return veto("audio model")
    if is_cpt:
        return veto("continued pretraining")
    if raw_text_mode:
        return veto("raw-text mode")
    if has_custom_collator:
        return veto("custom data collator")
    if packing:
        return veto("packing enabled")
    if train_on_completions:
        return veto("train on completions")
    if dataset_streaming:
        return veto("streaming dataset")
    if not dataset_supports_with_transform(dataset):
        return veto("dataset is not a map-style datasets.Dataset")
    if processing_class is None or is_processor(processing_class):
        return veto("processor rather than a plain tokenizer")
    if not callable(processing_class):
        return veto("tokenizer is not callable")
    if model_needs_token_type_ids(model, processing_class):
        return veto("model needs token_type_ids")

    columns = dataset_column_names(dataset)
    if text_field not in columns:
        return veto(f"no '{text_field}' column to tokenize")
    already = [c for c in _PRETOKENIZED_COLUMNS if c in columns]
    if already:
        return veto(f"dataset already carries {already[0]}")
    defect = text_column_defect(dataset, text_field)
    if defect is not None:
        return veto(defect)

    if eval_dataset is not None:
        if not dataset_supports_with_transform(eval_dataset):
            return veto("eval split is not a map-style datasets.Dataset")
        eval_columns = dataset_column_names(eval_dataset)
        if text_field not in eval_columns:
            return veto(f"eval split has no '{text_field}' column")
        if any(c in eval_columns for c in _PRETOKENIZED_COLUMNS):
            return veto("eval split is already tokenized")
        eval_defect = text_column_defect(eval_dataset, text_field)
        if eval_defect is not None:
            return veto(f"eval split: {eval_defect}")

    resolved_workers = resolve_worker_count() if workers is None else int(workers)
    if resolved_workers < MIN_ONLINE_WORKERS:
        return veto("not enough CPU workers to stay ahead of the GPU")
    checks.append(("correctness gates", True))

    forced = override is True

    memory_veto = None if forced else host_memory_fork_veto(offload_layers, host_memory)
    if memory_veto is not None:
        return veto(memory_veto)

    if row_count is None:
        try:
            row_count = len(dataset)
        except Exception:  # noqa: BLE001
            row_count = None
    if not forced and (row_count is None or row_count < MIN_ROWS_FOR_ONLINE):
        return veto(f"dataset smaller than {MIN_ROWS_FOR_ONLINE:,} rows")

    epochs = (
        float(resolved_max_steps_epochs)
        if resolved_max_steps_epochs is not None
        else _epoch_count(num_train_epochs, max_steps)
    )
    # The lazy view re-tokenizes every pass, so multi-pass runs keep the Arrow cache.
    if not forced and epochs > 1.0:
        detail = (
            "step-capped run of unknown length"
            if epochs == float("inf")
            else (f"{epochs:g} epochs")
        )
        return veto(f"more than one pass over the data ({detail})")

    checks.append(("cost gates", True))
    prewarm = prewarm_batch_count(grad_accum, resolved_workers, prefetch_factor)
    reason = "forced by " + ENV_FLAG if forced else "plain-text single-pass SFT run"
    return OnlineTokenizationDecision(
        enabled = True,
        reason = reason,
        workers = resolved_workers,
        prefetch_factor = int(prefetch_factor),
        prewarm_batches = prewarm,
        checks = tuple(checks),
    )


def resolve_add_special_tokens(processing_class: Any, sample_text: Optional[str]) -> bool:
    """Copies the zoo's double-BOS rule; getting it wrong shifts every row by a token."""
    tokenizer = getattr(processing_class, "tokenizer", None)
    chat_template = getattr(processing_class, "chat_template", "") or ""
    if not chat_template and tokenizer is not None:
        chat_template = getattr(tokenizer, "chat_template", "") or ""

    bos_token = getattr(processing_class, "bos_token", None) or getattr(
        tokenizer, "bos_token", None
    )
    if bos_token is None:
        return True
    if isinstance(sample_text, (list, tuple)):
        sample_text = sample_text[0] if sample_text else None
    if sample_text is not None and str(sample_text).startswith(bos_token):
        return False
    if bos_token in chat_template:
        return False
    return True


def build_tokenizing_transform(
    tokenizer: Any, text_field: str, max_length: int, add_special_tokens: bool
):
    def transform(batch: dict) -> dict:
        texts = batch[text_field]
        encoded = tokenizer(
            texts,
            truncation = True,
            max_length = max_length,
            add_special_tokens = add_special_tokens,
        )
        return dict(encoded)

    return transform


def attach_online_tokenization(
    dataset: Any, *, tokenizer: Any, text_field: str, max_length: int, add_special_tokens: bool
):
    """with_transform, not set_transform: the caller's shared dataset must not be mutated."""
    transform = build_tokenizing_transform(tokenizer, text_field, max_length, add_special_tokens)
    try:
        view = dataset.with_transform(transform, columns = [text_field])
    except TypeError:
        view = dataset.with_transform(transform)
    try:
        setattr(view, TRUNCATION_ATTESTATION_ATTR, int(max_length))
    except Exception:  # noqa: BLE001 - a split that refuses attributes just gets scanned
        pass
    return view


def first_sample_text(dataset: Any, text_field: str) -> Optional[str]:
    try:
        row = dataset[0]
    except Exception:  # noqa: BLE001
        try:
            row = next(iter(dataset))
        except Exception:  # noqa: BLE001
            return None
    if not isinstance(row, dict):
        return None
    value = row.get(text_field)
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    return value if isinstance(value, str) else None


def online_config_args(decision: OnlineTokenizationDecision) -> dict:
    """remove_unused_columns must be False, or the column the transform reads is stripped."""
    return {
        "dataset_kwargs": {"skip_prepare_dataset": True},
        "remove_unused_columns": False,
        "dataloader_num_workers": decision.workers,
        "dataloader_prefetch_factor": decision.prefetch_factor,
        "dataloader_persistent_workers": True,
    }


def memoize_train_dataloader(trainer: Any) -> bool:
    """transformers rebuilds the train loader each call, discarding prewarmed workers."""
    getter = getattr(trainer, "get_train_dataloader", None)
    if getter is None or getattr(trainer, "_unsloth_online_memoized", False):
        return False

    cache: dict = {}

    def _memoized():
        if "loader" not in cache:
            cache["loader"] = getter()
        return cache["loader"]

    try:
        trainer.get_train_dataloader = _memoized
        trainer._unsloth_online_loader_cache = cache
        trainer._unsloth_online_memoized = True
    except Exception:  # noqa: BLE001 - a trainer that refuses attributes keeps today's behaviour
        return False
    return True


def _nested_loaders(loader: Any):
    seen: list = []
    current = loader
    for _ in range(4):
        if current is None or any(current is item for item in seen):
            break
        seen.append(current)
        current = getattr(current, "base_dataloader", None) or getattr(current, "dataloader", None)
    return seen


def _shutdown_loader_workers(loader: Any, shut: list) -> int:
    released = 0
    for candidate in _nested_loaders(loader):
        iterator = getattr(candidate, "_iterator", None)
        shutdown = getattr(iterator, "_shutdown_workers", None)
        if not callable(shutdown):
            continue
        try:
            if not any(iterator is seen for seen in shut):
                shut.append(iterator)
                released += len(getattr(iterator, "_workers", ()) or ())
                shutdown()
            candidate._iterator = None
        except Exception as exc:  # noqa: BLE001 - a wedged worker must not fail the run
            logger.warning(f"Online tokenization worker shutdown failed: {exc}")
    return released


def release_train_dataloader(trainer: Any) -> int:
    """Persistent workers outlive train(), so call this to shut them down."""
    released = 0
    cache = getattr(trainer, "_unsloth_online_loader_cache", None)
    loader = cache.pop("loader", None) if isinstance(cache, dict) else None

    try:
        trainer.__dict__.pop("get_train_dataloader", None)
        trainer._unsloth_online_memoized = False
        trainer._unsloth_online_loader_cache = None
    except Exception:  # noqa: BLE001
        pass

    shut: list = []
    released += _shutdown_loader_workers(loader, shut)

    memo = getattr(trainer, "_eval_dataloaders", None)
    if isinstance(memo, dict):
        for key in list(memo.keys()):
            released += _shutdown_loader_workers(memo.pop(key, None), shut)
    return released


def quiet_tokenizer_fork_warning() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


__all__ = [
    "ENV_FLAG",
    "MAX_ONLINE_WORKERS",
    "MIN_ONLINE_WORKERS",
    "MIN_ROWS_FOR_ONLINE",
    "DEFAULT_PREFETCH_FACTOR",
    "TRUNCATION_ATTESTATION_ATTR",
    "OnlineTokenizationDecision",
    "attach_online_tokenization",
    "build_tokenizing_transform",
    "dataloader_worker_start_method",
    "dataset_column_names",
    "dataset_supports_with_transform",
    "decide_online_tokenization",
    "env_override",
    "first_sample_text",
    "is_processor",
    "memoize_train_dataloader",
    "model_needs_token_type_ids",
    "online_config_args",
    "platform_supports_dataloader_workers",
    "prewarm_batch_count",
    "quiet_tokenizer_fork_warning",
    "release_train_dataloader",
    "resolve_add_special_tokens",
    "resolve_worker_count",
    "text_column_defect",
    "trl_supports_skip_prepare_dataset",
]
