# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import contextlib
import copy
import inspect
import types
import logging
import math
import os
import sys
import threading
import weakref
from collections import OrderedDict
from collections.abc import Mapping
from functools import lru_cache, partial, wraps
from typing import Any, Iterable, NamedTuple, Optional, Sequence, Tuple

import torch
from torch.overrides import TorchFunctionMode

try:
    from ..out_of_memory import out_of_memory_errors
except ImportError:  # loaded by its path, without the package

    def out_of_memory_errors():
        return torch.cuda.OutOfMemoryError


try:
    from xformers.ops.fmha.attn_bias import (
        BlockDiagonalCausalMask as _XFormersBlockMask,
    )
except Exception:
    try:
        from xformers.attn_bias import BlockDiagonalCausalMask as _XFormersBlockMask
    except Exception:
        _XFormersBlockMask = None

try:
    from xformers.ops.fmha.attn_bias import BlockDiagonalMask as _XFormersBidirectionalMask
except Exception:
    try:
        from xformers.attn_bias import BlockDiagonalMask as _XFormersBidirectionalMask
    except Exception:
        _XFormersBidirectionalMask = None

_XFORMERS_MASK_CACHE_MAXSIZE = 32
_XFORMERS_MASK_CACHE: OrderedDict[Tuple[torch.device, Tuple[int, ...], int, bool, bool], Any] = (
    OrderedDict()
)

_PACKED_INFO_CACHE: dict = {}

# Set by prepare_packed_block instead of packed_seq_lengths: (cu_seqlens, max_seqlen-length tensor).
PACKED_BLOCK_KWARG = "_unsloth_packed_varlen"


class PackedVarlen(NamedTuple):
    lengths: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seqlen: Any


# Per device: (lengths, cu_seqlens, host tuple) from the one D2H read in get_packed_info_from_kwargs
_PACKED_HOST_LENGTHS_CACHE: dict = {}

_SDPA_MASK_CACHE: dict = {}

_SEGMENT_LENGTHS_CACHE: dict = {}

_XFORMERS_BLOCK_MASK_CACHE: dict = {}

_PADDED_CU_SEQLENS_CACHE: dict = {}


def _window_cache_key(sliding_window: Optional[int]) -> int:
    if sliding_window is None or sliding_window <= 0:
        return 0
    return int(sliding_window)


def move_xformers_attention_bias(attn_bias: Any, device: torch.device):
    if attn_bias is None:
        return None

    device = torch.device(device)
    seqinfos = [
        (name, seqinfo)
        for name in ("q_seqinfo", "k_seqinfo")
        if (seqinfo := getattr(attn_bias, name, None)) is not None
    ]
    if seqinfos:
        if all(
            getattr(getattr(seqinfo, "seqstart", None), "device", None) == device
            for _, seqinfo in seqinfos
        ):
            return attn_bias

        # Older xFormers demote causal masks in `to`, and later shards must not rewrite masks retained for backward.
        moved_bias = copy.copy(attn_bias)
        moved_seqinfos = {}
        for name, seqinfo in seqinfos:
            source_id = id(seqinfo)
            if source_id not in moved_seqinfos:
                moved_seqinfo = copy.copy(seqinfo)
                move = getattr(moved_seqinfo, "to", None)
                if callable(move):
                    moved = move(device)
                    if moved is not None:
                        moved_seqinfo = moved
                moved_seqinfos[source_id] = moved_seqinfo
            setattr(moved_bias, name, moved_seqinfos[source_id])
        return moved_bias

    moved_bias = copy.copy(attn_bias)
    move = getattr(moved_bias, "to", None)
    if callable(move):
        moved = move(device)
        if moved is not None:
            moved_bias = moved
    return moved_bias


def _get_cached_block_mask(
    lengths: Tuple[int, ...],
    sliding_window: Optional[int],
    device: torch.device,
    is_causal: bool = True,
):
    mask_class = _XFormersBlockMask if is_causal else _XFormersBidirectionalMask
    if mask_class is None:
        return None

    device = torch.device(device)
    window_key = _window_cache_key(sliding_window)
    # Outlives the batch: inference_mode-built masks must never reach a training step.
    inference = _inference_mode()
    for cache_key in ((device, lengths, window_key, is_causal, False),) + (
        ((device, lengths, window_key, is_causal, True),) if inference else ()
    ):
        cached = _XFORMERS_MASK_CACHE.get(cache_key)
        if cached is not None:
            _XFORMERS_MASK_CACHE.move_to_end(cache_key)
            return cached

    mask = mask_class.from_seqlens(list(lengths))
    if window_key and mask is not None and hasattr(mask, "make_local_attention"):
        mask = mask.make_local_attention(window_size = window_key)
    mask = move_xformers_attention_bias(mask, device)

    _XFORMERS_MASK_CACHE[cache_key] = mask
    if len(_XFORMERS_MASK_CACHE) > _XFORMERS_MASK_CACHE_MAXSIZE:
        _XFORMERS_MASK_CACHE.popitem(last = False)
    return mask


class _TrlPackingWarningFilter(logging.Filter):
    to_filter = (
        "attention implementation is not",
        "kernels-community",
    )

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not any(substring in message for substring in self.to_filter)


_TRL_FILTER_INSTALLED = False


def _ensure_trl_warning_filter():
    global _TRL_FILTER_INSTALLED
    if _TRL_FILTER_INSTALLED:
        return
    logging.getLogger("trl.trainer.sft_trainer").addFilter(_TrlPackingWarningFilter())
    _TRL_FILTER_INSTALLED = True


def mark_allow_overlength(module):
    """Mark a module hierarchy so padding-free batches can exceed max_seq_length."""
    if module is None:
        return
    if hasattr(module, "max_seq_length"):
        setattr(module, "_unsloth_allow_packed_overlength", True)
    children = getattr(module, "children", None)
    if children is None:
        return
    for child in children():
        mark_allow_overlength(child)


_OVERLENGTH_LOCK = threading.Lock()


def _fast_backbones(models):
    """Collect backbones by walking down, not modules(): a MoE model has tens of thousands."""
    found, stack = {}, list(models)
    while stack:
        module = stack.pop()
        if not isinstance(module, torch.nn.Module) or isinstance(module, torch.nn.ModuleList):
            continue
        if "embed_tokens" in module._modules and hasattr(module, "max_seq_length"):
            found[id(module)] = module
        else:
            stack.extend(module._modules.values())
    return list(found.values())


@contextlib.contextmanager
def allow_overlength(*models):
    with _OVERLENGTH_LOCK:
        states = [
            state
            for state in map(vars, _fast_backbones(models))
            if "_unsloth_overlength_scopes" in state
            or not state.get("_unsloth_allow_packed_overlength", False)
        ]
        for state in states:
            state["_unsloth_overlength_scopes"] = state.get("_unsloth_overlength_scopes", 0) + 1
            state["_unsloth_allow_packed_overlength"] = True
    try:
        yield
    finally:
        with _OVERLENGTH_LOCK:
            for state in states:
                state["_unsloth_overlength_scopes"] -= 1
                if not state["_unsloth_overlength_scopes"]:
                    del state["_unsloth_overlength_scopes"]
                    del state["_unsloth_allow_packed_overlength"]


def rows_cut_message(shape, seq_length, limit):
    return (
        f"Unsloth: Input IDs of shape {shape} with length {seq_length} > the model's max sequence length of {limit}.\n"
        "We shall truncate it ourselves. It's imperative if you correct this issue first."
    )


def cut_batch_to_rows(batch, trainer):
    """Cut a padded batch like LlamaModel_fast_forward, before Trainer counts an accumulated step's labels."""
    model = getattr(trainer, "model", None)
    limit = getattr(model, "max_seq_length", None)
    if not isinstance(batch, Mapping) or not isinstance(limit, int) or limit <= 0:
        return batch
    ids, mask = batch.get("input_ids"), batch.get("attention_mask")
    if not isinstance(ids, torch.Tensor) or ids.dim() != 2 or ids.shape[1] <= limit:
        return batch
    if (
        not isinstance(mask, torch.Tensor)
        or mask.shape != ids.shape
        or "packed_seq_lengths" in batch
        or batch.get("prefix_seg_info") is not None
        or any(
            getattr(getattr(type(trainer), name, None), "_unsloth_rl_scoring_overlength", False)
            for name in ("training_step", "compute_loss", "get_batch_loss_metrics")
        )
    ):
        return batch
    from ..models.llama import LlamaModel_fast_forward, logger, runs_fast_forward

    backbones = _fast_backbones([model])
    if (
        len(backbones) != 1
        or not runs_fast_forward(backbones[0], LlamaModel_fast_forward)
        or backbones[0].max_seq_length != limit
        or getattr(backbones[0], "_unsloth_allow_packed_overlength", False)
        or ids.shape[1] <= getattr(backbones[0], "_unsloth_rows_rounded_to", 0)
    ):
        return batch
    logger.warning_once(rows_cut_message(ids.shape, ids.shape[1], limit))
    for key, value in list(batch.items()):
        if not isinstance(value, torch.Tensor):
            continue
        if key == "position_ids":  # may be one row shared by the batch
            batch[key] = value[..., :limit]
        elif value.shape[:2] == ids.shape:
            batch[key] = value[:, :limit]
    if isinstance(batch.get("shift_labels"), torch.Tensor):
        batch["shift_labels"] = batch["shift_labels"].clone()
        batch["shift_labels"][:, -1] = -100
    return batch


def longest_known_row(kwargs, seq_length):
    """Longest row of a forward, 0 when only a GPU sync could tell."""
    if kwargs.get("prefix_seg_info") is not None:
        return 0
    lengths = kwargs.get("packed_seq_lengths")
    if lengths is None:
        return seq_length
    host = _attached_host_lengths(lengths)
    if host is None and lengths.device.type == "cpu":
        host = lengths.tolist()
    return max(host) if host else 0


def configure_sample_packing(config):
    _ensure_trl_warning_filter()
    setattr(config, "packing", True)
    setattr(config, "padding_free", True)
    setattr(config, "remove_unused_columns", False)


def configure_padding_free(config):
    _ensure_trl_warning_filter()
    setattr(config, "padding_free", True)
    setattr(config, "remove_unused_columns", False)


def _longest_document(model, trainer) -> Optional[int]:
    args = getattr(trainer, "args", None)
    for value in (
        getattr(args, "max_length", None),
        getattr(args, "max_seq_length", None),
        getattr(model, "max_seq_length", None),
    ):
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def _packed_row_tokens(model, trainer) -> Optional[int]:
    """Tokens in one flattened row: the padding-free collator joins a whole device batch."""
    longest = _longest_document(model, trainer)
    if longest is None:
        return None
    args = getattr(trainer, "args", None)
    names = ["per_device_train_batch_size"]
    if getattr(trainer, "eval_dataset", None) is not None:
        names.append("per_device_eval_batch_size")
    batches = [getattr(args, name, None) for name in names]
    batches = [b for b in batches if isinstance(b, int) and not isinstance(b, bool) and b > 0]
    return longest * max(batches, default = 1)


def _enable_hf_packed_attention(model = None, trainer = None) -> None:
    # packed rows on the transformers modeling path run varlen instead of SDPA over a dense mask.
    if model is not None:
        _install_packed_mask_position_ids(model)
    try:
        from .hf_packed_attention import enable_hf_packed_attention

        # Whole-model torch.compile inlines the blocks, where the varlen wrapper falls back to dense-mask SDPA.
        outer_compile = bool(getattr(getattr(trainer, "args", None), "torch_compile", False)) or (
            hasattr(model, "_orig_mod")
        )
        # A collator padding the flattened row to a multiple leaves a tail the varlen wrapper declines.
        pad_multiple = getattr(getattr(trainer, "data_collator", None), "pad_to_multiple_of", None)
        aligned_tail = isinstance(pad_multiple, int) and pad_multiple > 1
        if (
            enable_hf_packed_attention()
            and model is not None
            and not outer_compile
            and not aligned_tail
        ):
            from ..models._utils import use_sdpa_for_packed_head_dim_flex
            use_sdpa_for_packed_head_dim_flex(
                model, _longest_document(model, trainer), _packed_row_tokens(model, trainer)
            )
    except Exception as exc:
        logging.getLogger(__name__).info(f"Unsloth: packed varlen attention not enabled ({exc})")


def _scope_flash_attention_impl(
    model,
    trainer,
    sequence_lengths_key = "seq_lengths",
) -> None:
    try:
        from .flash_impl import scope_flash_attention_impl_to_train
        scope_flash_attention_impl_to_train(trainer, model, sequence_lengths_key)
    except Exception as exc:
        logging.getLogger(__name__).info(f"Unsloth: flash attention impl not scoped ({exc})")


class _IgnoredLabel:
    """Label read per batch since the loss can be set late; a pickled copy keeps only the value."""

    def __init__(self, trainer):
        self.trainer = weakref.ref(trainer)

    def __call__(self):
        trainer = self.trainer()
        if trainer is None:
            return -100
        from ..models.fused_label_smoothing import ignore_index_in_force

        label = ignore_index_in_force(trainer, None)
        return -100 if label is None else label

    def __reduce__(self):
        return partial, (int, self())

    def __deepcopy__(self, memo):
        return self


def _serve_labels_of(collator, trainer) -> None:
    try:
        collator._unsloth_ignored_label = _IgnoredLabel(trainer)
    except TypeError:
        collator._unsloth_ignored_label = None


def _mask_padding_free_boundary_labels(batch, collator = None) -> None:
    """TRL < 0.23.1 targets document starts; the zoo count excludes them; single row only."""
    labels = batch.get("labels") if isinstance(batch, Mapping) else None
    if not isinstance(labels, torch.Tensor) or labels.dim() != 2 or labels.shape[0] != 1:
        return
    ignored = getattr(collator, "_unsloth_ignored_label", None)
    batch["labels"] = mask_packed_boundary_labels(
        labels,
        batch["packed_seq_lengths"],
        ignore_index = -100 if ignored is None else ignored(),
    )


def _host_lengths(batch):
    """Read `packed_seq_lengths` before the batch is moved: BatchEncoding.to() moves in place."""
    if not isinstance(batch, Mapping):
        return None
    src = batch.get("packed_seq_lengths")
    if not isinstance(src, torch.Tensor) or src.device.type != "cpu":
        return None
    try:
        return tuple(int(x) for x in src.reshape(-1).tolist())
    except Exception:
        return None


def _carry_host_lengths(host, after) -> None:
    """Attach host `packed_seq_lengths` to the moved device tensor, avoiding a blocking `.tolist()`."""
    if host is None or not isinstance(after, Mapping):
        return
    dst = after.get("packed_seq_lengths")
    if not isinstance(dst, torch.Tensor) or dst.device.type == "cpu" or dst.numel() != len(host):
        return
    try:
        dst._unsloth_lengths_tuple = host
    except Exception:
        pass


def _install_host_lengths_carry() -> None:
    try:
        import accelerate.data_loader as accelerate_data_loader
    except Exception:
        return
    original = getattr(accelerate_data_loader, "send_to_device", None)
    if original is None or getattr(original, "_unsloth_host_lengths_carry", False):
        return

    @wraps(original)
    def send_to_device(tensor, *args, **kwargs):
        host = _host_lengths(tensor)
        moved = original(tensor, *args, **kwargs)
        _carry_host_lengths(host, moved)
        return moved

    send_to_device._unsloth_host_lengths_carry = True
    accelerate_data_loader.send_to_device = send_to_device


def _install_packed_router_aux_mask(model) -> None:
    try:
        from ..models.moe_router_aux import install_packed_router_aux_mask
        install_packed_router_aux_mask(model)
    except Exception as exc:
        logging.getLogger(__name__).info(f"Unsloth: packed router aux mask not installed ({exc})")


class _RepeatOnOneThread(TorchFunctionMode):
    """torch.repeat_interleave wakes every OpenMP thread for two rows. Intel's OpenMP (PyTorch for Windows) lets them
    spin for 200 ms afterwards, so one call per batch keeps all cores busy and slows the launches of a GPU training."""

    def __torch_function__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        if (
            func in (torch.repeat_interleave, torch.Tensor.repeat_interleave)
            and not kwargs
            and len(args) == 2
            and all(
                type(x) is torch.Tensor and x.device.type == "cpu" and x.dim() == 1 for x in args
            )
        ):
            return torch.from_numpy(args[0].numpy().repeat(args[1].numpy()))
        return func(*args, **(kwargs or {}))


# The mode costs every torch call of a batch a few microseconds, and PyTorch for Linux gains nothing from it.
_OPENMP_THREADS_SPIN = sys.platform != "linux"


def _quiet_cpu_threads():
    return _RepeatOnOneThread() if _OPENMP_THREADS_SPIN else contextlib.nullcontext()


# Functions of the module, since a spawned dataloader worker gets the collator pickled.
def _collate_with_lengths(collator, torch_call, sequence_lengths_key, examples: Sequence[dict]):
    with _quiet_cpu_threads():
        batch = torch_call(examples)
    if examples and isinstance(examples[0], dict):
        seq_lengths: list[int] = []
        for example in examples:
            lengths = example.get(sequence_lengths_key)
            if isinstance(lengths, Iterable):
                seq_lengths.extend(int(length) for length in lengths)
        if not seq_lengths:
            for example in examples:
                ids = example.get("input_ids")
                if isinstance(ids, Iterable):
                    seq_lengths.append(len(ids))
        if seq_lengths:
            batch["packed_seq_lengths"] = torch.tensor(seq_lengths, dtype = torch.int32)
            _mask_padding_free_boundary_labels(batch, collator)
            if "attention_mask" in batch:
                batch.pop("attention_mask")
    return batch


def _collate_padding_free(collator, torch_call, examples: Sequence[dict]):
    seq_lengths: list[int] = []
    collated = examples
    if examples and isinstance(examples[0], dict):
        for index, example in enumerate(examples):
            lengths = example.get("seq_lengths")
            if lengths is None:
                ids = example.get("input_ids")
                if ids is None:
                    continue
                lengths = [len(ids)]
                # TRL reads all seq_lengths if examples[0] has them.
                if collated is examples:
                    collated = list(examples)
                collated[index] = {**example, "seq_lengths": lengths}
            seq_lengths.extend(lengths)

    with _quiet_cpu_threads():
        batch = torch_call(collated)
    if seq_lengths:
        batch["packed_seq_lengths"] = torch.tensor(
            seq_lengths,
            dtype = torch.int32,
        )
        _mask_padding_free_boundary_labels(batch, collator)
    return batch


def _collate_one_row_per_example(padded, packed, examples: Sequence[dict]):
    # Rows that are already packed need their document boundaries, which only the packed batch has.
    if any(isinstance(e, Mapping) and e.get("seq_lengths") is not None for e in examples):
        return packed(examples)
    return type(padded).torch_call(padded, examples)


def one_row_per_example(collator):
    attributes = getattr(collator, "__dict__", {})
    wrapped = ("_unsloth_padding_free_lengths_wrapped", "_unsloth_packing_wrapped")
    if not getattr(collator, "padding_free", False) or not any(map(attributes.get, wrapped)):
        return None
    padded = copy.copy(collator)
    for name in wrapped:
        padded.__dict__.pop(name, None)
    padded.padding_free = False
    if hasattr(padded, "return_position_ids"):
        padded.return_position_ids = False
    padded.torch_call = partial(_collate_one_row_per_example, padded, collator)
    return padded


def enable_sample_packing(
    model,
    trainer,
    *,
    sequence_lengths_key: str = "seq_lengths",
) -> None:
    if model is None or trainer is None:
        raise ValueError("model and trainer must not be None")

    mark_allow_overlength(model)

    if hasattr(trainer, "args") and hasattr(trainer.args, "remove_unused_columns"):
        trainer.args.remove_unused_columns = False

    collator = getattr(trainer, "data_collator", None)
    if collator is None or not hasattr(collator, "torch_call"):
        return
    _enable_hf_packed_attention(model, trainer)
    _scope_flash_attention_impl(model, trainer, sequence_lengths_key)
    _install_packed_router_aux_mask(model)
    _install_packed_mask_position_ids(model)
    _install_packed_forward_no_cache(model)
    _serve_labels_of(collator, trainer)
    if getattr(collator, "_unsloth_packing_wrapped", False):
        return

    if hasattr(collator, "padding_free"):
        collator.padding_free = True
    if hasattr(collator, "return_position_ids"):
        collator.return_position_ids = True

    original_torch_call = collator.torch_call
    _install_host_lengths_carry()
    collator.torch_call = partial(
        _collate_with_lengths, collator, original_torch_call, sequence_lengths_key
    )
    collator._unsloth_packing_wrapped = True


def enable_padding_free_metadata(model, trainer):
    collator = getattr(trainer, "data_collator", None)
    if collator is None or not getattr(collator, "padding_free", False):
        return
    # Before the already-wrapped return: a reused collator's new trainer still needs scoping.
    _scope_flash_attention_impl(model, trainer)
    _install_packed_router_aux_mask(model)
    _install_packed_mask_position_ids(model)
    _install_packed_forward_no_cache(model)
    _serve_labels_of(collator, trainer)
    if getattr(collator, "_unsloth_padding_free_lengths_wrapped", False):
        return

    mark_allow_overlength(model)
    _enable_hf_packed_attention(model, trainer)
    if hasattr(collator, "return_position_ids"):
        collator.return_position_ids = True
    if hasattr(trainer, "args") and hasattr(trainer.args, "remove_unused_columns"):
        trainer.args.remove_unused_columns = False

    original_torch_call = collator.torch_call
    _install_host_lengths_carry()
    collator.torch_call = partial(_collate_padding_free, collator, original_torch_call)
    collator._unsloth_padding_free_lengths_wrapped = True


# Hybrid linear-attention packing leaks conv/recurrent state across documents unless seq_idx / cu_seqlens
# reach the accelerated kernels, so it fails closed on torch fallbacks. =0 disables, =1 opts in all mixers.
_MAMBA2_FUSED_NAMES = (
    "mamba2_split_conv1d_scan_combined",
    "mamba_split_conv1d_scan_combined",
)
_HYBRID_PACKING_ENV_VAR = "UNSLOTH_EXPERIMENTAL_HYBRID_PACKING"
_HYBRID_LOGGER = logging.getLogger("unsloth.hybrid_packing")
_HYBRID_WARNED: set = set()


def _hybrid_packing_mode() -> str:
    """Read at call time so setting the flag after import still works."""
    value = os.environ.get(_HYBRID_PACKING_ENV_VAR, "").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return "on"
    if value in {"0", "false", "no", "off"}:
        return "off"
    return "auto"


def _hybrid_packing_enabled() -> bool:
    return _hybrid_packing_mode() == "on"


# Mixers auto-packed on CUDA, and ROCm with working flash varlen; MoE aux loss spans the whole packed row.
_HYBRID_AUTO_KINDS = ("gated_delta", "ple")

HYBRID_PACKING_STATS = {
    "probe_runs": 0,
    "probe_passed": 0,
    "probe_failed": 0,
    "patched": 0,
    "rejected": 0,
    "last_probe_rel_err": None,
}


def _hybrid_reject(reason: str) -> bool:
    HYBRID_PACKING_STATS["rejected"] += 1
    if reason not in _HYBRID_WARNED:
        _HYBRID_WARNED.add(reason)
        _HYBRID_LOGGER.warning(
            "Unsloth: hybrid linear-attention packing disabled (padded path): %s.",
            reason,
        )
    return False


def _names_param(
    module,
    param,
    methods = ("forward",),
) -> bool:
    # Decorated forwards can hide their signature; their kernel methods still name the parameter.
    for method in methods:
        fn = getattr(type(module), method, None)
        try:
            if fn is not None and param in inspect.signature(fn).parameters:
                return True
        except (TypeError, ValueError):
            continue
    return False


_QKV_CONVS = ("q_conv1d", "k_conv1d", "v_conv1d")
# transformers >= 5.22 hides seq_idx in these convs' **kwargs; match by name, lookalikes have no boundary path.
_KWARGS_SHORT_CONVS = ("Lfm2ShortConv", "Lfm2MoeShortConv", "Lfm3ShortConv")
# Unsloth's compiled module has its own causal_conv1d_fn but not the class, so namespaces go by name.
_KWARGS_SHORT_CONV_NAMESPACES = tuple(
    f"{prefix}_{package}"
    for prefix in ("modeling", "unsloth_compiled_module")
    for package in ("lfm2", "lfm2_moe", "lfm3")
)


def _stateful_mixer_kind(module) -> Optional[str]:
    """ "unsupported" mixers leak state across documents with no kernel fix; None is stateless."""
    name = type(module).__name__
    if name in ("Qwen4ExpTextPLELayer", "Qwen4MoeTextPLELayer"):
        return "ple"
    if name.endswith("GatedDeltaNet"):
        if hasattr(module, "conv1d"):
            return "gated_delta"
        convs = [getattr(module, c, None) for c in _QKV_CONVS]
        if all(c is not None and _names_param(c, "cu_seqlens") for c in convs):
            return "gated_delta_qkv"
        return "unsupported"
    if hasattr(module, "A_log"):
        # Mamba2 / SSD mixers learn dt_bias; Mamba1 projects dt through dt_proj.
        if hasattr(module, "conv1d") and hasattr(module, "dt_bias"):
            return "ssd"
        return "unsupported"
    if "ShortConv" in name:
        methods = ("forward", "cuda_kernels_forward", "slow_forward")
        if _names_param(module, "seq_idx", methods) or (
            name in _KWARGS_SHORT_CONVS and _uses_hub_conv(module)
        ):
            return "short_conv"
        return "unsupported"
    if "LightningAttention" in name or (name.startswith("Rwkv") and hasattr(module, "time_decay")):
        return "unsupported"
    return None


# These pool or recur over the whole row, ignoring position_ids.
_PACKING_BOUNDARY_BLIND_MODULES = (
    "DeepseekV4CSACompressor",
    "DeepseekV4HCACompressor",
    "ZayaCCAProjection",
    "RecurrentGemmaRglru",
)
_PACKING_BOUNDARY_BLIND_MODEL_TYPES = (
    "deepseek_v4",
    "zaya",
    "recurrent_gemma",
)
# Packing is exact only where the model sets _unsloth_packed_rows_per_document, as Unsloth's native port does.
_PER_DOCUMENT_ROW_MODULES = ("DeepseekV41NgramHashState", "DeepseekV41Compressor")
_PER_DOCUMENT_ROW_MODEL_TYPES = ("deepseek_v41", "deepseek_v41_text", "nemochonk")


def packs_rows_per_document(model) -> bool:
    """Off under GRPO routing replay: its per-token route table follows the input layout, not the relaid-out rows."""
    modules = getattr(model, "modules", None)
    if not callable(modules) or isinstance(model, str) or _routing_replay_requested():
        return False
    try:
        return any(
            getattr(m, "_unsloth_packed_rows_per_document", False) is True for m in modules()
        )
    except Exception:
        return False


def _routing_replay_requested() -> bool:
    return any(
        os.environ.get(name, "0") == "1"
        for name in ("UNSLOTH_GRPO_ROUTING_REPLAY", "UNSLOTH_GRPO_ROUTING_REPLAY_R2")
    )


def _native_deepseek_v41_loads() -> bool:
    # A model given by name loads through the native port unless transformers ships its own deepseek_v41.
    if _routing_replay_requested():
        return False
    try:
        from ..models.deepseek_v41 import transformers_has_deepseek_v41
    except Exception:
        return False
    try:
        return not transformers_has_deepseek_v41()
    except Exception:
        return False


# Keeps usual padding-free batches in one forward: every forward reads the touched expert weights again.
RELAYOUT_MIN_ROWS = 8


def _ranks_run_collectives() -> bool:
    try:
        import torch.distributed as dist
        return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    except Exception:
        return True


def splits_rows_per_document(model, model_types = ()) -> bool:
    """For a model given by name, tells whether the native port loads."""
    if callable(getattr(model, "modules", None)) and not isinstance(model, str):
        return packs_rows_per_document(model)
    if "nemochonk" in (model_types or ()):
        return not _routing_replay_requested()
    return any(t in _PER_DOCUMENT_ROW_MODEL_TYPES for t in model_types or ()) and (
        _native_deepseek_v41_loads()
    )


@lru_cache(maxsize = None)
def _packer_keeps_document_lengths(strategy) -> bool:
    # Behaviour, not version: legacy TRL packers and the "wrapped" strategy drop document lengths.
    try:
        from datasets import Dataset
        from trl.data_utils import pack_dataset

        rows = Dataset.from_dict({"input_ids": [[1, 2, 3], [4, 5, 6]]})
        if strategy is None:
            packed = pack_dataset(rows, 8)
        else:
            packed = pack_dataset(rows, 8, strategy = strategy)
        return any(name in packed.column_names for name in ("seq_lengths", "position_ids"))
    except Exception:
        return False


def set_relayout_min_rows(model, dataset_packed) -> None:
    """Dataset-packed rows are full: min_rows 1 stops a long document widening short ones to full-width rows."""
    modules = getattr(model, "modules", None)
    if not callable(modules) or isinstance(model, str):
        return
    for module in modules():
        if getattr(module, "_unsloth_packed_rows_per_document", False) is True:
            if dataset_packed:
                module._unsloth_relayout_min_rows = 1
            else:
                module.__dict__.pop("_unsloth_relayout_min_rows", None)


def per_document_packing_blocker(config) -> Optional[str]:
    """Why dataset packing stays off for a model that splits packed rows per document, else None."""
    try:
        world = int(os.environ.get("WORLD_SIZE", "1").strip() or 1)
    except ValueError:
        world = 1
    if world > 1 or _ranks_run_collectives():
        return "multi-GPU training relayouts every packed document in one forward"
    if not _packer_keeps_document_lengths(getattr(config, "packing_strategy", None)):
        return "the dataset packer keeps no document lengths"
    return None


def relayout_shares_graphs() -> bool:
    """Lay rows out so that batches of other lengths reuse the compiled graphs."""
    return os.environ.get("UNSLOTH_RELAYOUT_SHARE_GRAPHS", "1") != "0"


def relayout_groups(
    lengths,
    budget,
    min_rows = RELAYOUT_MIN_ROWS,
):
    """One group under torch.distributed: differing forward counts would desync expert all-to-all / FSDP all-gathers."""
    if _ranks_run_collectives():
        return [list(range(len(lengths)))] if lengths else []
    order = sorted(range(len(lengths)), key = lambda k: -lengths[k])
    groups, group, width = [], [], 0
    for k in order:
        if group and width * (len(group) + 1) > max(budget, min_rows * width):
            groups.append(group)
            group = []
        if not group:
            width = lengths[k]
        group.append(k)
    if group:
        groups.append(group)
    # torch.compile builds a second set of graphs for one-row batches, so a leftover document takes a row (3+1 -> 2+2).
    if len(groups) > 1 and len(groups[-1]) == 1 and len(groups[0]) > 1 and relayout_shares_graphs():
        donor = next((k for k in range(len(groups) - 2, -1, -1) if len(groups[k]) > 2), None)
        if donor is not None:
            for k in range(donor, len(groups) - 1):
                groups[k + 1].insert(0, groups[k].pop())
    return [sorted(g) for g in groups]


def report_relayout(model, lengths, groups):
    """Tell the gradient checkpointing planner how many padded tokens this forward's document groups hold."""
    hook = getattr(model, "_unsloth_on_relayout", None)
    if hook is not None:
        hook(sum(len(group) * max(lengths[k] for k in group) for group in groups))


def packing_boundary_blocker(model, model_types = ()) -> Optional[str]:
    modules = getattr(model, "modules", None)
    instance = callable(modules) and not isinstance(model, str)
    per_document = None
    if instance:
        for module in modules():
            name = type(module).__name__
            if name in _PACKING_BOUNDARY_BLIND_MODULES:
                return name
            if name in _PER_DOCUMENT_ROW_MODULES:
                if per_document is None:
                    per_document = packs_rows_per_document(model)
                if not per_document:
                    return name
    if instance:
        legacy = legacy_causal_mask_blocker(model)
        if legacy is not None:
            return legacy
    for model_type in model_types or ():
        if model_type in _PACKING_BOUNDARY_BLIND_MODEL_TYPES:
            return model_type
        if model_type in _PER_DOCUMENT_ROW_MODEL_TYPES:
            if per_document is None:
                per_document = (
                    packs_rows_per_document(model) if instance else _native_deepseek_v41_loads()
                )
            if not per_document:
                return model_type
    return None


def uncompiled():
    """For a forward that runs once: compiling it takes longer than running it."""
    block_compile = sys.modules.get("unsloth.models._block_compile")
    if block_compile is None or not hasattr(torch.compiler, "set_stance"):
        return contextlib.nullcontext()
    return block_compile.graphs_quiet(stock = True)


# Own attention under the name "eager"; training takes a different path than evaluation.
_OWN_ATTENTION_MODEL_TYPES = ("gpt_oss",)
# Uncompiled flex attention holds rows x rows scores per head, so longer rows are not scored uncompiled.
_UNCOMPILED_ROW_MAX_TOKENS = 2048


def _uncompiled_scores_are_dense(model) -> bool:
    config = getattr(model, "config", None)
    return (
        getattr(config, "model_type", None) in _OWN_ATTENTION_MODEL_TYPES
        or getattr(config, "_attn_implementation", None) == "flex_attention"
    )


def packing_reference_forward(model, input_ids, **kwargs):
    """One row alone, the reference a packed GRPO batch is checked against."""
    if input_ids.shape[-1] <= _UNCOMPILED_ROW_MAX_TOKENS:
        try:
            with uncompiled():
                return model(input_ids = input_ids, **kwargs)
        except out_of_memory_errors():
            raise  # the caller turns packing off
        except Exception as exc:
            logging.getLogger(__name__).info(f"Unsloth: uncompiled packing check failed ({exc})")
    return model(input_ids = input_ids, **kwargs)


def first_packed_batch_diff(model, rows, targets, row_logps):
    """Largest log-prob difference, packed against alone; 0.0 for rounding noise only, None where it cannot run."""
    from ..models._load_env import load_disables_compile

    block_compile = sys.modules.get("unsloth.models._block_compile")
    if block_compile is None or load_disables_compile(model):
        return None
    keep = [i for i, row in enumerate(rows) if len(row) > 1]
    if _uncompiled_scores_are_dense(model):
        # Short rows keep dense scores small; the noise rules below need 64 scored tokens.
        scored_first = sorted(keep, key = lambda i: (targets[i] < 1, len(rows[i])))
        taken = 2
        while taken < len(keep) and sum(targets[i] for i in scored_first[:taken]) < 64:
            taken += 1
        keep = sorted(scored_first[:taken])
        if sum(len(rows[i]) for i in keep) > _UNCOMPILED_ROW_MAX_TOKENS:
            return None
    rows, targets = [rows[i] for i in keep], [min(targets[i], len(rows[i]) - 1) for i in keep]
    lengths = [len(row) for row in rows]
    if len(rows) < 2 or not any(targets) or max(lengths) > _UNCOMPILED_ROW_MAX_TOKENS:
        return None
    device = rows[0].device

    def scores(ids, sizes, **packed):
        positions = torch.cat([torch.arange(n, device = device) for n in sizes])[None]
        return model(input_ids = ids, position_ids = positions, use_cache = False, **packed).logits

    shape = len(rows), max(max(targets), 1)
    together, alone = (torch.zeros(shape, device = device) for _ in range(2))
    try:
        with torch.no_grad(), uncompiled():
            psl = torch.tensor(lengths, dtype = torch.int32, device = device)
            states = scores(torch.cat(rows)[None], lengths, packed_seq_lengths = psl)
            for i, (row, states_i, n) in enumerate(zip(rows, states.split(lengths, 1), targets)):
                if n:
                    ids = row[None, -n:]
                    together[i, :n] = row_logps(states_i[:, -n - 1 : -1], ids).float()
                    alone[i, :n] = row_logps(
                        scores(row[None], [len(row)])[:, -n - 1 : -1], ids
                    ).float()
    except Exception as exc:
        logging.getLogger(__name__).info(
            f"Unsloth: packed batch not checked before compiling ({exc})"
        )
        return None
    finally:
        # Torch <= 2.10 reuses no-grad autocast casts in the training pass.
        torch.clear_autocast_cache()
    scored = (
        torch.arange(shape[1], device = device)[None] < torch.tensor(targets, device = device)[:, None]
    )
    from ..models.rl_replacements import (
        _unsloth_seq_packing_moe_noise,
        _unsloth_seq_packing_rows_agree,
        _unsloth_seq_packing_shape_noise,
    )

    diff = float((together - alone).abs().max())
    if diff >= 0.7 and (
        any(
            noise(model, together, alone, scored)
            for noise in (_unsloth_seq_packing_moe_noise, _unsloth_seq_packing_shape_noise)
        )
        # Agreeing rows do not prove no leak; the compiled check that follows does.
        or _unsloth_seq_packing_rows_agree(together, alone, scored)
    ):
        return 0.0
    return diff


@contextlib.contextmanager
def hooks_that_step_wait(params):
    """Step hooks only free gradients; armed in-backward optimizers do not count the forward."""

    def free(p):
        p.grad = None

    params = list(params)
    active = getattr(sys.modules.get("unsloth.optimizers.auto_fit"), "_ACTIVE", {})
    armed = {id(opt): opt for opt in (active.get(id(p)) for p in params) if opt and opt._armed}
    waiting, handles = [], []
    try:
        for opt in armed.values():
            opt._armed = False
        for p in params:
            for name, stand_in in (
                ("_post_accumulate_grad_hooks", free),
                ("_backward_hooks", lambda grad: None),
            ):
                hooks = getattr(p, name, None) or {}
                for key, hook in list(hooks.items()):
                    if not getattr(hook, "_unsloth_only_looks", False):
                        waiting.append((hooks, key, hook))
                        hooks[key] = stand_in
                        if stand_in is not free:
                            handles.append(p.register_post_accumulate_grad_hook(free))
        yield
    finally:
        for opt in armed.values():
            opt._armed = True
        for handle in handles:
            handle.remove()
        for hooks, key, hook in waiting:
            if key in hooks:
                hooks[key] = hook


def packed_texts_stay_apart(
    model,
    input_ids,
    lengths,
    autocast = None,
) -> bool:
    """Whether texts see only their own tokens, from exact-zero gradients (MoE rounding moves scores)."""
    if len(lengths) < 2 or (
        torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1
    ):
        return False  # other processes would wait for this backward pass
    device = input_ids.device
    sizes = torch.tensor(lengths, device = device)
    text = torch.arange(len(lengths), device = device).repeat_interleave(sizes)
    positions = torch.cat([torch.arange(n, device = device) for n in lengths])[None]
    scored = torch.arange(len(lengths), device = device) % 2 == (len(lengths) - 1) % 2
    embedded = []

    def start_here(module, args, output):
        embedded.append(output.detach().requires_grad_())
        return embedded[-1]

    # backward() and not autograd.grad(): reentrant checkpointing refuses the latter.
    trained = [(p, p.grad) for p in model.parameters() if p.requires_grad]
    for p, _ in trained:
        p.grad = None
    devices = [device] if device.type == "cuda" else []
    handle = model.get_input_embeddings().register_forward_hook(start_here)
    try:
        with (
            torch.random.fork_rng(devices = devices),
            torch.enable_grad(),
            hooks_that_step_wait(p for p, _ in trained),
        ):
            with autocast if autocast is not None else contextlib.nullcontext():
                states = model(
                    input_ids = input_ids,
                    position_ids = positions,
                    packed_seq_lengths = sizes.to(torch.int32),
                    use_cache = False,
                ).logits[0]
            generator = torch.Generator(device = states.device).manual_seed(3407)
            direction = torch.randn(states.shape[-1], device = states.device, generator = generator)
            (states.float() @ direction)[scored[text]].sum().backward()
            grad = embedded[0].grad
        if grad is None or not bool(grad.isfinite().all()):
            return False
        reached = (grad[0] != 0).any(dim = -1).to(sizes.dtype)
        return torch.equal(torch.zeros_like(sizes).index_add_(0, text, reached) > 0, scored)
    finally:
        handle.remove()
        for p, grad in trained:
            p.grad = grad


_WINDOW_CHECK_MAX_TOKENS = 4096
# Their own attention code, never checked on packed rows longer than the window.
_WINDOW_UNCHECKED_MODEL_TYPES = ("gemma2",)


class _LayersDone(Exception):
    pass


def _last_token_of_every_layer(model, layers, **inputs):
    """Every layer gets the first layer's input, else a full attention layer before it leaks tokens past the window."""
    first, last = [], []

    def same_input(module, args, kwargs):
        if args:
            first or first.append(args[0])
            return (first[0], *args[1:]), kwargs
        first or first.append(kwargs["hidden_states"])
        return args, {**kwargs, "hidden_states": first[0]}

    def keep_last(module, args, output):
        output = output[0] if isinstance(output, (tuple, list)) else output
        last.append(output[0, -1].float())
        if len(last) == len(layers):
            raise _LayersDone

    hooks = [layer.register_forward_pre_hook(same_input, with_kwargs = True) for layer in layers]
    hooks += [layer.register_forward_hook(keep_last) for layer in layers]
    try:
        model(**inputs, use_cache = False)
    except _LayersDone:
        pass
    finally:
        for hook in hooks:
            hook.remove()
    return torch.stack(last)


def _input_device(model):
    device = model.get_input_embeddings().weight.device
    if device.type != "cpu":
        return device
    return next(
        (p.device for p in model.parameters() if p.device.type not in ("cpu", "meta")), device
    )


def packed_rows_keep_window(model) -> bool:
    """True when a document in a packed row sees exactly the model's sliding window, in every layer."""
    driver = sys.modules.get("unsloth.models.pp_driver")
    if driver is not None and driver.driver_of(model) is not None:
        return False  # the check breaks a forward off halfway, and the other pipeline stages wait in it
    config = getattr(model, "config", None)
    window = getattr(config, "sliding_window", None)
    own_attention = getattr(config, "model_type", None) in _OWN_ATTENTION_MODEL_TYPES
    if (
        isinstance(window, bool)
        or not isinstance(window, int)
        or not 0 < window <= _WINDOW_CHECK_MAX_TOKENS
        or getattr(config, "model_type", None) in _WINDOW_UNCHECKED_MODEL_TYPES
        or not own_attention
        and getattr(config, "_attn_implementation", None) not in ("sdpa", "flex_attention")
    ):
        return False
    layers = [m for m in model.modules() if hasattr(m, "self_attn")]
    kinds = getattr(config, "layer_types", None) or ["sliding_attention"] * len(layers)
    if not layers or len(kinds) != len(layers):
        return False
    embedding = model.get_input_embeddings().weight
    vocab, device = int(embedding.shape[0]), _input_device(model)
    if vocab < 16 or device.type == "meta":
        return False
    first, outside, edge = 8, 64, 8
    second = window + outside
    generator = torch.Generator().manual_seed(3407)
    ids = torch.randint(vocab // 8, vocab, (1, first + second), generator = generator)
    positions = torch.cat([torch.arange(first), torch.arange(second)])[None].to(device)
    lengths = torch.tensor([first, second], dtype = torch.int32, device = device)

    def last_token(start, end):
        row = ids.clone()
        row[0, start:end] = (row[0, start:end] + 1) % vocab
        return _last_token_of_every_layer(
            model,
            layers,
            input_ids = row.to(device),
            position_ids = positions,
            packed_seq_lengths = lengths,
        )

    def keeps_window():
        with torch.no_grad(), uncompiled():
            alone = last_token(0, 0)
            before = last_token(first, first + outside)
            inside = last_token(first + outside, first + outside + edge)
            # Own attention may mix documents, so the first document must not move the last token.
            other = last_token(0, first) if own_attention else alone
        before, inside, other = (
            (x - alone).abs().amax(-1).tolist() for x in (before, inside, other)
        )
        if any(o > 0.01 * i for o, i in zip(other, inside)):
            return False
        # Without the window both changes are of one size. Exactly 0 before it, but for int8's shared scales.
        limited = [i > 0 and b <= 0.01 * i for b, i in zip(before, inside)]
        return limited == [kind == "sliding_attention" for kind in kinds] and any(limited)

    training = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        if not keeps_window():
            return False
        if own_attention:
            model.train()
            return keeps_window()
        return True
    finally:
        # Through train() first: some modules sync state there. Then every flag as it was.
        for module, mode in training:
            module.train(mode)
        for module, mode in training:
            module.training = mode


def _flash_takes_window(config, device, dtype) -> bool:
    """Without flash attention each long document needs its own mask, not measured faster than a padded batch."""
    if not torch.backends.cuda.flash_sdp_enabled():
        return False
    if getattr(config, "model_type", None) in _OWN_ATTENTION_MODEL_TYPES:
        # Measured faster only in bfloat16 on NVIDIA with flash attention; ROCm recompiles per length.
        return (
            device.type == "cuda"
            and torch.version.hip is None
            and dtype == torch.bfloat16
            and torch.cuda.get_device_capability(device)[0] >= 8
        )
    from .attention_dispatch import _torch_varlen_takes

    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    query = torch.empty(1, 2, 1, head_dim, device = device, dtype = dtype)
    key = query[:, :1]
    return _torch_varlen_takes(query, key, key, {}, True, config.sliding_window)


def pack_rows_past_window(model, trainer) -> None:
    """Only for the attention implementation checked here: switching it later goes back to padded batches."""
    if os.environ.get("UNSLOTH_GRPO_PACK_PAST_WINDOW", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return
    keeps = False
    try:
        weight = model.get_input_embeddings().weight
        dtype = getattr(trainer, "_autocast_dtype", torch.bfloat16)
        enabled = bool(getattr(trainer, "_autocast_enabled", False))
        device = _input_device(model)
        with torch.autocast(device.type, dtype = dtype, enabled = enabled):
            if _flash_takes_window(
                model.config, device, dtype if enabled else weight.dtype
            ) and packed_rows_keep_window(model):
                keeps = model.config._attn_implementation
    except Exception as exc:
        logging.getLogger(__name__).info(f"Unsloth: sliding window check could not run ({exc})")
    model._unsloth_packed_rows_keep_window = keeps


def _iter_stateful_mixers(model):
    """Outermost first; a gated-delta mixer's own short convs are owned by that mixer's shim."""
    found, owned = [], set()
    for module in model.modules():
        if id(module) in owned:
            continue
        kind = _stateful_mixer_kind(module)
        if kind is None:
            continue
        found.append((module, kind))
        owned.update(id(m) for m in module.modules())
    return found


def _position_blind_mask_builder(model) -> Optional[str]:
    """Name of the class whose forward calls a position_ids-blind `_update_causal_mask`, else None."""
    modules = list(model.modules())
    if not any(type(m).__name__.endswith("Attention") for m in modules):
        return None
    for module in modules:
        cls = type(module)
        builder = getattr(cls, "_update_causal_mask", None)
        if not callable(builder):
            continue
        try:
            if "position_ids" in inspect.signature(builder).parameters:
                continue
        except (TypeError, ValueError):
            pass
        try:
            source = inspect.getsource(cls.forward)
        except (OSError, TypeError):
            source = None  # unreadable forward: assume it calls the builder
        if source is None or "_update_causal_mask(" in source:
            return cls.__name__
    return None


def _callable_accepts_named_seq_idx(fn) -> Optional[str]:
    # A **kwargs-only hub stub does not count: it may drop seq_idx.
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return "kernel signature not introspectable"
    if "seq_idx" in params:
        return None
    return "mamba2 fused kernel does not accept seq_idx"


_MAMBA2_NAMESPACE_SUBSTR = ("unsloth_compiled", "mamba_ssm")


_MAMBA2_KERNEL_GLOBALS = (
    "is_fast_path_available",
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "selective_state_update",
    "mamba_chunk_scan_combined",
)


def _force_install_mamba2_fused(
    namespace,
    wrapped,
    source = None,
) -> None:
    # Sync kernel globals from source: forcing is_fast_path_available on would call a missing decode kernel.
    if wrapped is None or not isinstance(namespace, dict):
        return
    for name in _MAMBA2_FUSED_NAMES:
        namespace[name] = wrapped
    if (
        isinstance(source, dict)
        and namespace is not source
        and "unsloth_compiled" in str(namespace.get("__name__", ""))
    ):
        for name in _MAMBA2_KERNEL_GLOBALS:
            if name in namespace and name in source:
                namespace[name] = source[name]
    for value in list(namespace.values()):
        inner = getattr(value, "__dict__", None)
        if not isinstance(inner, dict):
            continue
        for name in _MAMBA2_FUSED_NAMES:
            if name in inner:
                inner[name] = wrapped


def _iter_mamba2_install_namespaces(mamba2_modules):
    seen: set[int] = set()

    def take(ns):
        if isinstance(ns, dict) and id(ns) not in seen:
            seen.add(id(ns))
            return True
        return False

    for module in mamba2_modules:
        modeling = inspect.getmodule(type(module))
        ns = getattr(modeling, "__dict__", None)
        if take(ns):
            yield ns
        home = _conv_home(ns) if isinstance(ns, dict) else None
        if take(home):
            yield home
    for name, mod in list(sys.modules.items()):
        lname = (name or "").lower()
        if not any(s in lname for s in _MAMBA2_NAMESPACE_SUBSTR):
            continue
        ns = getattr(mod, "__dict__", None)
        if take(ns):
            yield ns


def _mamba2_handshake_debug(modules) -> str:
    if not modules:
        return ""
    module = modules[0]
    cls = type(module)
    modeling = inspect.getmodule(cls)
    globs = getattr(modeling, "__dict__", {}) if modeling is not None else {}
    return (
        f"Mixer {cls.__name__} from {getattr(cls, '__module__', None)}: "
        f"is_fast_path_available={globs.get('is_fast_path_available', '<missing>')} "
        f"fused_hit={getattr(module, '_unsloth_varlen_fused_hit', None)} "
        f"conv_hit={getattr(module, '_unsloth_varlen_conv_hit', None)} "
        f"scan_hit={getattr(module, '_unsloth_varlen_scan_hit', None)}"
    )


def _call_as_packed_mamba2_prefill(fn, args, kwargs):
    # Only binding sits in the try: a TypeError from inside fn must not re-run fn.
    try:
        sig = inspect.signature(fn)
        bound = sig.bind_partial(*args, **kwargs)
    except (TypeError, ValueError):
        return fn(*args, **{**kwargs, "attention_mask": None, "cache_params": None})
    for name in ("attention_mask", "cache_params"):
        if name in sig.parameters:
            bound.arguments[name] = None
    call_kwargs = bound.kwargs
    for name in ("attention_mask", "cache_params"):
        if name in call_kwargs:
            call_kwargs[name] = None
    return fn(*bound.args, **call_kwargs)


_MAMBA2_MASK_CLEAR_NAMES = ("cuda_kernels_forward",)


def _is_mamba2_mask_clear_name(name: str, classes = ()) -> bool:
    # Unsloth's compiler names hoisted methods "<Class>_<method>".
    if name in _MAMBA2_MASK_CLEAR_NAMES:
        return True
    return any(name in (f"{c}_cuda_kernels_forward", f"{c}_forward") for c in classes)


# Shared kernel wrappers outlive any one model, so they read the running packed batch and mixer from here.
_PACKED: list = [None]
_ACTIVE_MIXER: list = [None]


def _active_mixer_varlen():
    mixer = _ACTIVE_MIXER[0]
    return None if mixer is None else getattr(mixer, "_unsloth_varlen", None)


def _wrap_clear_attention_mask(fn, varlen_getter):
    if fn is None or not callable(fn) or getattr(fn, "_unsloth_varlen_mask_cleared", False):
        return fn

    @wraps(fn)
    def wrapped(*args, **kwargs):
        if varlen_getter() is not None:
            return _call_as_packed_mamba2_prefill(fn, args, kwargs)
        return fn(*args, **kwargs)

    wrapped._unsloth_varlen_mask_cleared = True
    return wrapped


def _install_mamba2_mask_clear(
    namespace,
    varlen_getter,
    classes = (),
) -> None:
    if not isinstance(namespace, dict):
        return
    for name, value in list(namespace.items()):
        if not _is_mamba2_mask_clear_name(name, classes) or not callable(value):
            continue
        namespace[name] = _wrap_clear_attention_mask(value, varlen_getter)


_MAMBA2_FALLBACK_SEQ_IDX = {
    "mamba_chunk_scan_combined": "_unsloth_varlen_scan_hit",
    "causal_conv1d_fn": "_unsloth_varlen_conv_hit",
}


def _install_mamba2_seq_idx_fallbacks(namespace) -> None:
    if not isinstance(namespace, dict):
        return
    for name, hit_attr in _MAMBA2_FALLBACK_SEQ_IDX.items():
        fn = namespace.get(name)
        if not callable(fn) or getattr(fn, "_unsloth_varlen_seq_idx_wrapped", False):
            continue
        namespace[name] = _wrap_mamba2_seq_idx_call(fn, hit_attr = hit_attr)


def _resolve_mamba2_fused(module):
    orig = getattr(module, "_unsloth_varlen_orig_fused", None)
    if callable(orig):
        return orig, ("instance", None, None)
    for name in _MAMBA2_FUSED_NAMES:
        fn = getattr(module, name, None)
        if callable(fn):
            return fn, ("instance", None, name)
    modeling = inspect.getmodule(type(module))
    if modeling is not None:
        modeling_dict = getattr(modeling, "__dict__", None)
        if isinstance(modeling_dict, dict):
            for name in _MAMBA2_FUSED_NAMES:
                fn = modeling_dict.get(name)
                if callable(fn):
                    return fn, ("modeling", modeling, name)
    try:
        from mamba_ssm.ops.triton.ssd_combined import (  # type: ignore
            mamba_split_conv1d_scan_combined as fn,
        )
    except Exception:
        return None, None
    return fn, ("ssm", None, "mamba_split_conv1d_scan_combined")


def _hybrid_varlen_kernels_available(gated_delta_modules) -> Optional[str]:
    """None if every module can use the varlen path, else a reason; dispatch is verified at runtime."""
    if not gated_delta_modules:
        return "no gated-delta modules found"
    for module in gated_delta_modules:
        # Split q/k/v short convs were checked for cu_seqlens by _stateful_mixer_kind.
        split_convs = _stateful_mixer_kind(module) == "gated_delta_qkv"
        conv = getattr(module, "_unsloth_varlen_orig_conv", None) or getattr(
            module,
            "causal_conv1d_fn",
            None,
        )
        if split_convs:
            conv = getattr(module, "q_conv1d").forward
        scan = getattr(module, "_unsloth_varlen_orig_scan", None) or getattr(
            module,
            "chunk_gated_delta_rule",
            None,
        )
        if conv is None or scan is None:
            return "accelerated kernels missing (install causal_conv1d and fla)"
        if getattr(scan, "__name__", "").startswith("torch_") or getattr(
            conv,
            "__name__",
            "",
        ).startswith("torch_"):
            return "pure-torch kernel fallback in use"
        try:
            if not split_convs and "seq_idx" not in inspect.signature(conv).parameters:
                return "conv kernel does not accept seq_idx"
            if "cu_seqlens" not in inspect.signature(scan).parameters:
                return "scan kernel does not accept cu_seqlens"
        except (TypeError, ValueError):
            return "kernel signature not introspectable"
    return None


def _mamba2_varlen_kernels_available(mamba2_modules) -> Optional[str]:
    if not mamba2_modules:
        return "no mamba2 modules found"
    for module in mamba2_modules:
        fn, _loc = _resolve_mamba2_fused(module)
        if fn is None:
            return "mamba2 fused kernel missing (install mamba_ssm)"
        if getattr(fn, "__name__", "").startswith("torch_"):
            return "pure-torch kernel fallback in use"
        reason = _callable_accepts_named_seq_idx(fn)
        if reason is not None:
            return reason
        if _mamba2_kernel_globals(module).get("is_fast_path_available", True) is False:
            return "mamba2 fast path unavailable (install mamba_ssm and causal_conv1d)"
    return None


def _mamba2_kernel_globals(module) -> dict:
    # The mixer's __init__ assigns the lazily loaded kernels into its own module globals.
    globs = getattr(type(module).__init__, "__globals__", None)
    return globs if isinstance(globs, dict) else {}


def _hybrid_varlen_dispatched(module) -> bool:
    if getattr(module, "_unsloth_varlen_kwargs_mode", False):
        return bool(getattr(module, "_unsloth_varlen_kwargs_hit", False))
    kind = _stateful_mixer_kind(module)
    if kind == "short_conv":
        return bool(getattr(module, "_unsloth_varlen_conv_hit", False))
    if kind == "ple":
        return bool(
            getattr(module, "_unsloth_varlen_conv_hit", False)
            and getattr(module, "_unsloth_varlen_embedding_hit", False)
        )
    if kind == "ssd":
        if getattr(module, "_unsloth_varlen_fused_hit", False):
            return True
        return bool(
            getattr(module, "_unsloth_varlen_conv_hit", False)
            and getattr(module, "_unsloth_varlen_scan_hit", False)
        )
    return bool(
        getattr(module, "_unsloth_varlen_conv_hit", False)
        and getattr(module, "_unsloth_varlen_scan_hit", False)
    )


def _varlen_input(args, kwargs):
    for name in ("x", "hidden_states", "zxbcdt", "query", "q"):
        candidate = kwargs.get(name)
        if isinstance(candidate, torch.Tensor):
            return candidate
    for arg in args:
        if isinstance(arg, torch.Tensor):
            return arg
    return None


def _varlen_on(varlen, args, kwargs):
    """Move varlen to this call's input device: multi-GPU splits run mixers away from input ids."""
    tensor = _varlen_input(args, kwargs)
    if tensor is None or varlen[1].device == tensor.device:
        return varlen
    return tuple(t.to(tensor.device, non_blocking = True) for t in varlen)


def _varlen_seq_idx_applies(seq_idx, args, kwargs) -> bool:
    # generate() bypasses model.forward, so a stale training seq_idx must not reach a prompt.
    if seq_idx is None:
        return False
    total = seq_idx.shape[-1]
    tensor = _varlen_input(args, kwargs)
    if tensor is None or tensor.dim() < 2 or seq_idx.shape[0] != tensor.shape[0]:
        return False
    # causal_conv1d_fn takes (batch, dim, seqlen). Not `total in (...)`: Dynamo may evaluate it False on a match.
    return total == tensor.shape[1] or total == tensor.shape[-1]


def _wrap_mamba2_seq_idx_call(orig, *, hit_attr = "_unsloth_varlen_fused_hit"):
    # Wrap once: Nemotron-H mixers share one kernel name, nesting per layer hits RecursionError.
    if getattr(orig, "_unsloth_varlen_seq_idx_wrapped", False):
        return orig

    @wraps(orig)
    def wrapped(*args, **kwargs):
        # The calling mixer's own stash, so recompute and a second patched model both resolve correctly.
        mixer, varlen = _ACTIVE_MIXER[0], _active_mixer_varlen()
        if varlen is not None:
            if kwargs.get("seq_idx") is None and _varlen_seq_idx_applies(varlen[1], args, kwargs):
                kwargs["seq_idx"] = varlen[1]
            if kwargs.get("seq_idx") is not None:
                setattr(mixer, hit_attr, True)
        return orig(*args, **kwargs)

    wrapped._unsloth_varlen_seq_idx_wrapped = True
    return wrapped


def _rebind_mamba2_fused_aliases(orig, wrapped) -> None:
    # LOAD_GLOBAL resolves through the module dict at call time; misses are caught by the handshake.
    if orig is None or wrapped is orig:
        return
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        namespace = getattr(mod, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        for key, value in list(namespace.items()):
            if value is orig:
                namespace[key] = wrapped


def _wrap_mamba2_mixer_forward(module):
    if getattr(module, "_unsloth_mamba2_forward_wrapped", False):
        return
    forward_orig = module.forward
    cuda_orig = getattr(module, "cuda_kernels_forward", None)
    # A **kwargs-only forward may splat into a kernel that also gets seq_idx (duplicate keyword).
    forward_names_seq_idx = False
    try:
        forward_names_seq_idx = "seq_idx" in inspect.signature(forward_orig).parameters
    except (TypeError, ValueError):
        pass

    def _packed():
        return getattr(module, "_unsloth_varlen", None)

    @wraps(forward_orig)
    def mixer_forward(*args, **kwargs):
        varlen = _packed()
        outer, _ACTIVE_MIXER[0] = _ACTIVE_MIXER[0], module
        try:
            if varlen is None:
                return forward_orig(*args, **kwargs)
            if (
                forward_names_seq_idx
                and kwargs.get("seq_idx") is None
                and _varlen_seq_idx_applies(varlen[1], args, kwargs)
            ):
                kwargs["seq_idx"] = varlen[1]
            return _call_as_packed_mamba2_prefill(forward_orig, args, kwargs)
        finally:
            _ACTIVE_MIXER[0] = outer

    module.forward = mixer_forward
    if callable(cuda_orig) and not getattr(cuda_orig, "_unsloth_varlen_mask_cleared", False):

        @wraps(cuda_orig)
        def cuda_kernels_forward(*args, **kwargs):
            if _packed() is not None:
                return _call_as_packed_mamba2_prefill(cuda_orig, args, kwargs)
            return cuda_orig(*args, **kwargs)

        cuda_kernels_forward._unsloth_varlen_mask_cleared = True
        module.cuda_kernels_forward = cuda_kernels_forward
    module._unsloth_mamba2_forward_wrapped = True


# Boundary argument each kernel that transformers >= 5.16 mixers splat **kwargs into must accept.
_KWARGS_KERNELS = {
    "causal_conv1d_fn": "seq_idx",
    "mamba2_split_conv1d_scan_combined": "seq_idx",
    "mamba2_chunk_scan": "seq_idx",
    "torch_chunk_gated_delta_rule": "cu_seqlens",
}
_KWARGS_TRACE: list = [None]


def _kernels_func_target(fn):
    """With `kernels` installed, hub functions are `Func` modules whose class forward holds the closure."""
    if not isinstance(fn, torch.nn.Module):
        return None
    for cls in type(fn).__mro__:
        forward = vars(cls).get("forward")
        try:
            target = inspect.getclosurevars(forward).nonlocals.get("func") if forward else None
        except (TypeError, ValueError):
            target = None
        if callable(target):
            return target
    return None


def _hub_closure(fn) -> dict:
    """Kernel-hub wrapper closure nonlocals, looking through Unsloth's probes and wrappers; {} if none."""
    for _ in range(8):
        if fn is None:
            break
        try:
            nonlocals = inspect.getclosurevars(fn).nonlocals
        except (TypeError, ValueError):
            nonlocals = {}
        if "implementation" in nonlocals:
            return nonlocals
        fn = (
            getattr(fn, "_unsloth_varlen_probe_of", None)
            or getattr(fn, "_unsloth_undisabled", None)
            or getattr(fn, "__wrapped__", None)
            or _kernels_func_target(fn)
        )
    return {}


def _conv_home(namespace):
    """transformers >= 5.26 `causal_conv1d_forward` reads `causal_conv1d_fn` from its defining module."""
    forward = namespace.get("causal_conv1d_forward")
    if forward is None or callable(namespace.get("causal_conv1d_fn")):
        return None
    if not inspect.isfunction(forward):
        # `kernels` turns the function into a module that holds it in a closure cell.
        from ..models._block_compile import _hub_func_cell
        cell = _hub_func_cell(getattr(type(forward), "forward", None))
        try:
            forward = cell.cell_contents if cell is not None else None
        except ValueError:
            forward = None
    home = getattr(inspect.unwrap(forward), "__globals__", None) if callable(forward) else None
    return home if home is not namespace else None


def _mixer_globals(module) -> dict:
    globs = getattr(inspect.getmodule(type(module)), "__dict__", {})
    home = _conv_home(globs)
    return globs if home is None else {**home, **globs}


def _is_kwargs_mixer(module) -> bool:
    if hasattr(module, "cuda_kernels_forward") or "causal_conv1d_fn" in vars(module):
        return False
    try:
        params = inspect.signature(module.forward).parameters.values()
    except (TypeError, ValueError):
        return False
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return False
    return "implementation" in _hub_closure(_mixer_globals(module).get("causal_conv1d_fn"))


# unsloth-zoo's Triton GDN conv looks like the hub "torch function" but honours seq_idx on all paths.
_ZOO_TRITON_CONV_MARK = "_unsloth_triton_causal_conv1d"


def _is_unsloth_seq_idx_conv(fn) -> bool:
    try:
        fn = inspect.unwrap(fn, stop = lambda f: getattr(f, _ZOO_TRITON_CONV_MARK, False))
        return bool(getattr(fn, _ZOO_TRITON_CONV_MARK, False)) and (
            "seq_idx" in inspect.signature(fn).parameters
        )
    except (TypeError, ValueError):
        return False


def _zoo_seq_idx_conv():
    try:
        from unsloth_zoo.temporary_patches.gdn_causal_conv1d import _causal_conv1d_any
        return _causal_conv1d_any
    except Exception:
        return None


def _seq_idx_short_conv(fn):
    """Packed calls go to unsloth-zoo's conv, as the hub's torch path raises on or drops seq_idx."""
    zoo_conv = _zoo_seq_idx_conv()
    if zoo_conv is None:
        return fn
    # Traced calls under folded is_exporting() cannot keep the causal_conv1d kernel: torch drops seq_idx.
    closure = _hub_closure(fn)
    package = closure.get("implementation") is not closure.get(
        "torch_function"
    ) and "seq_idx" in closure.get("applicable_params", ())
    folds = package and _dynamo_folds_is_exporting()

    @wraps(fn)
    def causal_conv1d_fn(
        hidden_states,
        weight,
        bias = None,
        activation = None,
        **kwargs,
    ):
        seq_idx = kwargs.get("seq_idx")
        if seq_idx is None or (
            package and hidden_states.is_cuda and not (folds and torch.compiler.is_compiling())
        ):
            return fn(hidden_states, weight, bias, activation = activation, **kwargs)
        dilation = kwargs.get("dilation", 1)
        return zoo_conv(hidden_states, weight, bias, activation, seq_idx, dilation = dilation)

    return causal_conv1d_fn


def _kwargs_kernels_available(modules, recurrent_ids = ()) -> Optional[str]:
    for module in modules:
        if type(module).__name__ in _KWARGS_SHORT_CONVS and _zoo_seq_idx_conv() is not None:
            continue
        globs = _mixer_globals(module)
        kernels = {n: globs[n] for n in _KWARGS_KERNELS if callable(globs.get(n))}
        if "causal_conv1d_fn" not in kernels:
            return f"{type(module).__name__}: no module-level conv kernel"
        if id(module) in recurrent_ids and len(kernels) < 2:
            return f"{type(module).__name__}: no module-level recurrent kernel"
        for name, fn in kernels.items():
            closure = _hub_closure(fn)
            # The hub wrapper drops kwargs its bound implementation does not name, silently.
            impl = closure.get("implementation")
            if impl is None or (
                impl is closure.get("torch_function")
                and not (name == "causal_conv1d_fn" and _is_unsloth_seq_idx_conv(impl))
            ):
                return f"{name} has no accelerated kernel"
            if _KWARGS_KERNELS[name] not in closure.get("applicable_params", ()):
                return f"{name} kernel does not accept {_KWARGS_KERNELS[name]}"
    return None


def _kwargs_alias_namespace(namespace):
    """The namespace Dynamo resolves globals through (sys.modules[__name__]), when it differs."""
    name = namespace.get("__name__") if isinstance(namespace, dict) else None
    alias = getattr(sys.modules.get(name), "__dict__", None) if isinstance(name, str) else None
    return alias if isinstance(alias, dict) and alias is not namespace else None


def _install_kwargs_probes(namespace) -> None:
    if not isinstance(namespace, dict):
        return
    leaf = str(namespace.get("__name__")).rpartition(".")[2]
    short_conv = leaf in _KWARGS_SHORT_CONV_NAMESPACES
    for name, param in _KWARGS_KERNELS.items():
        fn = namespace.get(name)
        if not callable(fn) or getattr(fn, "_unsloth_varlen_probe_of", None) is not None:
            continue

        @wraps(fn)
        def probe(
            *args,
            _fn = _seq_idx_short_conv(fn) if short_conv and name == "causal_conv1d_fn" else fn,
            _name = name,
            _param = param,
            **kwargs,
        ):
            if _KWARGS_TRACE[0] is not None:
                _KWARGS_TRACE[0].append((_name, kwargs.get(_param) is not None))
            return _fn(*args, **kwargs)

        probe._unsloth_varlen_probe_of = fn
        namespace[name] = probe
        # Both namespaces must hold the same probe, or the block compile guards one object and traces the other.
        alias = _kwargs_alias_namespace(namespace)
        if alias is not None and callable(alias.get(name)):
            alias[name] = probe


_FOLDS_IS_EXPORTING = []


def _dynamo_folds_is_exporting() -> bool:
    # torch 2.10 / 2.11 Dynamo folds torch.compiler.is_exporting() to True inside any compiled region.
    if not _FOLDS_IS_EXPORTING:

        def probe(x):
            return x + 1 if torch.compiler.is_exporting() else x

        try:
            folds = bool(
                torch.compile(probe, backend = "eager", fullgraph = True)(torch.zeros(1)).item()
            )
        except Exception:
            folds = True  # unknown: keep the packed mixer eager, which is always correct
        _FOLDS_IS_EXPORTING.append(folds)
    return _FOLDS_IS_EXPORTING[0]


def _wrap_kwargs_mixer_forward(module) -> None:
    forward_orig = module.forward

    @wraps(forward_orig)
    def forward(*args, **kwargs):
        varlen = getattr(module, "_unsloth_varlen", None)
        if varlen is None or not _varlen_seq_idx_applies(varlen[1], args, kwargs):
            return forward_orig(*args, **kwargs)
        return _packed_forward(varlen, args, kwargs)

    def _packed_forward(varlen, args, kwargs):
        varlen = _varlen_on(varlen, args, kwargs)
        if kwargs.get("seq_idx") is None:
            kwargs["seq_idx"] = varlen[1]
        if kwargs.get("cu_seq_lens_q") is None:
            kwargs["cu_seq_lens_q"] = varlen[0]
        outer, _KWARGS_TRACE[0] = _KWARGS_TRACE[0], []
        try:
            out = forward_orig(*args, **kwargs)
        finally:
            trace, _KWARGS_TRACE[0] = _KWARGS_TRACE[0], outer
        # Every boundary-capable kernel this mixer ran, a recurrent one included, must have received it.
        if all(ok for _, ok in trace) and any(n != "causal_conv1d_fn" for n, _ in trace):
            module._unsloth_varlen_kwargs_hit = True
        return out

    if _dynamo_folds_is_exporting():
        # Stays eager: with is_exporting() folded to True, the traced torch reference drops seq_idx.
        _packed_forward = torch.compiler.disable(_packed_forward)

    module.forward = forward
    module._unsloth_varlen_kwargs_mode = True


_MASK_BUILDERS = ("create_causal_mask", "create_sliding_window_causal_mask")


def _packed_position_ids(varlen):
    cu_seqlens, seq_idx = varlen
    if seq_idx.shape[0] != 1:
        return None
    seg = seq_idx[0].long()
    pos = torch.arange(seg.numel(), device = seg.device) - cu_seqlens.to(seg.device).long()[seg]
    return pos[None]


def _install_packed_mask_positions(namespace, varlen_getter) -> None:
    """Some hybrids (GraniteMoeHybrid) build the mask without position_ids, so attention would span documents."""
    if not isinstance(namespace, dict):
        return
    for name in _MASK_BUILDERS:
        fn = namespace.get(name)
        if not callable(fn) or getattr(fn, "_unsloth_packed_positions", False):
            continue

        @wraps(fn)
        def build(
            *args,
            _fn = fn,
            **kwargs,
        ):
            varlen = varlen_getter()
            if varlen is not None and kwargs.get("position_ids") is None:
                kwargs["position_ids"] = _packed_position_ids(varlen)
            return _fn(*args, **kwargs)

        build._unsloth_packed_positions = True
        namespace[name] = build


_LEGACY_CAUSAL_MASK_BUILDERS = (
    "_prepare_4d_causal_attention_mask(",
    "_prepare_4d_causal_attention_mask_for_sdpa(",
)
# Per thread: nn.DataParallel replicas run their forwards concurrently.
_MASK_POSITION_IDS = threading.local()


def _mask_position_stack() -> list:
    # Via sys.modules: a builder wrapped by a re-executed copy of this file must still see the live hooks.
    local = getattr(sys.modules.get(__name__), "_MASK_POSITION_IDS", _MASK_POSITION_IDS)
    stack = getattr(local, "stack", None)
    if stack is None:
        stack = local.stack = []
    return stack


_BLIND_MASK_CALLS: dict = {}
_LEGACY_MASK_FORWARDS: dict = {}


def _forward_function(cls):
    forward = getattr(cls, "forward", None)
    try:
        return inspect.unwrap(forward) if callable(forward) else None
    except ValueError:
        return forward


def _forward_tree(fn):
    import ast
    import textwrap
    try:
        return ast.parse(textwrap.dedent(inspect.getsource(fn)))
    except (OSError, TypeError, SyntaxError, IndentationError):
        return None


def _calls_without_position_ids(tree) -> set:
    import ast

    def names_position_ids(node) -> bool:
        if isinstance(node, ast.Dict):
            return any(isinstance(k, ast.Constant) and k.value == "position_ids" for k in node.keys)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "dict"
        ):
            return any(k.arg == "position_ids" for k in node.keywords)
        return False

    def carries(node) -> bool:
        if names_position_ids(node):
            return True
        if isinstance(node, ast.Name):
            return node.id in with_positions
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "copy":
                return carries(node.func.value)
            if isinstance(node.func, ast.Name) and node.func.id == "dict":
                return any(carries(a) for a in node.args)
        if isinstance(node, ast.Dict):
            return any(k is None and carries(v) for k, v in zip(node.keys, node.values))
        return False

    with_positions = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Name)
                    and isinstance(target.slice, ast.Constant)
                    and target.slice.value == "position_ids"
                ):
                    with_positions.add(target.value.id)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "update"
            and isinstance(node.func.value, ast.Name)
            and (
                any(k.arg == "position_ids" for k in node.keywords)
                or any(names_position_ids(a) for a in node.args)
            )
        ):
            with_positions.add(node.func.value.id)
    assigns = [n for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AnnAssign))]
    for _ in range(3):
        for node in assigns:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and node.value is not None and carries(node.value):
                    with_positions.add(target.id)
    blind = set()
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _MASK_BUILDERS
        ):
            continue
        if any(k.arg == "position_ids" for k in node.keywords):
            continue
        # Every builder takes config, embeddings, mask and cache first: more positionals may hold position_ids.
        if len(node.args) > 4 or any(isinstance(a, ast.Starred) for a in node.args):
            continue
        spread = [k.value for k in node.keywords if k.arg is None]
        if any(
            not isinstance(s, ast.Name)
            and not isinstance(s, ast.Dict)
            and not isinstance(s, ast.Call)
            for s in spread
        ):
            continue
        if any(carries(s) for s in spread):
            continue
        blind.add(node.func.id)
    return blind


def _blind_mask_builder_calls(cls) -> tuple:
    fn = _forward_function(cls)
    if fn is None:
        return ()
    cached = _BLIND_MASK_CALLS.get(fn)
    if cached is not None:
        return cached
    found = ()
    namespace = getattr(fn, "__globals__", None)
    if isinstance(namespace, dict) and any(callable(namespace.get(n)) for n in _MASK_BUILDERS):
        tree = _forward_tree(fn)
        if tree is not None:
            found = tuple(
                sorted(n for n in _calls_without_position_ids(tree) if callable(namespace.get(n)))
            )
    _BLIND_MASK_CALLS[fn] = found
    return found


def legacy_causal_mask_blocker(model) -> Optional[str]:
    """Name of a class whose causal mask ignores position_ids (packed rows leak under SDPA/eager), else None."""
    modules = getattr(model, "modules", None)
    if not callable(modules) or isinstance(model, str):
        return None
    config = getattr(model, "config", None)
    impl = str(getattr(config, "_attn_implementation", None) or "")
    if "flash" in impl:
        return None
    seen = set()
    for module in modules():
        cls = type(module)
        if cls in seen:
            continue
        seen.add(cls)
        if _legacy_causal_mask_forward(cls):
            return cls.__name__
    return None


def _legacy_causal_mask_forward(cls) -> bool:
    fn = _forward_function(cls)
    # Unsloth's own fast forwards build per-document masks themselves.
    if fn is None or str(getattr(fn, "__module__", "")).startswith("unsloth."):
        return False
    key = (cls, fn)
    cached = _LEGACY_MASK_FORWARDS.get(key)
    if cached is not None:
        return cached
    try:
        source = inspect.getsource(fn)
    except (OSError, TypeError):
        source = ""
    legacy = any(name in source for name in _LEGACY_CAUSAL_MASK_BUILDERS)
    builder = getattr(cls, "_update_causal_mask", None)
    if not legacy and callable(builder) and "_update_causal_mask(" in source:
        try:
            legacy = "position_ids" not in inspect.signature(builder).parameters
        except (TypeError, ValueError):
            legacy = True
    _LEGACY_MASK_FORWARDS[key] = legacy
    return legacy


def _push_mask_position_ids(module, args, kwargs):
    position_ids = kwargs.get("position_ids")
    if position_ids is None:
        index = getattr(module, "_unsloth_position_ids_index", None)
        if index is not None and len(args) > index:
            position_ids = args[index]
    mask_index = getattr(module, "_unsloth_attention_mask_index", None)
    unmasked = kwargs.get("attention_mask") is None and (
        mask_index is None or len(args) <= mask_index
    )
    _mask_position_stack().append((position_ids, unmasked))


def _pop_mask_position_ids(module, args, kwargs, output):
    stack = _mask_position_stack()
    if stack:
        stack.pop()


def _wrap_mask_builder_with_forward_positions(namespace, name) -> None:
    fn = namespace.get(name)
    if not callable(fn) or getattr(fn, "_unsloth_forward_position_ids", False):
        return
    try:
        params = list(inspect.signature(fn).parameters)
        position_index = params.index("position_ids")
    except (TypeError, ValueError):
        return

    @wraps(fn)
    def build(
        *args,
        _fn = fn,
        **kwargs,
    ):
        stack = _mask_position_stack()
        position_ids, unmasked = stack[-1] if stack else (None, False)
        if (
            position_ids is not None
            and kwargs.get("position_ids") is None
            and len(args) <= position_index
        ):
            kwargs["position_ids"] = position_ids
            # BioGPT makes a missing mask all-ones, hiding packed documents: keep it None.
            mask = kwargs.get("attention_mask")
            if (
                unmasked
                and isinstance(mask, torch.Tensor)
                and mask.dim() == 2
                and kwargs.get("past_key_values") is None
                and bool(mask.all())
            ):
                kwargs["attention_mask"] = None
        return _fn(*args, **kwargs)

    build._unsloth_forward_position_ids = True
    namespace[name] = build


def install_packed_mask_position_ids(model) -> int:
    """Pass a forward's position_ids to the mask builders it calls without them; returns the hooked count."""
    modules = getattr(model, "modules", None)
    if not callable(modules) or isinstance(model, str):
        return 0
    hooked = 0
    for module in modules():
        if getattr(module, "_unsloth_mask_position_ids_hooked", False):
            hooked += 1
            continue
        names = _blind_mask_builder_calls(type(module))
        if not names:
            continue
        fn = _forward_function(type(module))
        try:
            params = list(inspect.signature(fn).parameters)
            index = params.index("position_ids") - 1 if params and params[0] == "self" else None
        except (TypeError, ValueError):
            index = None
        if index is None or index < 0:
            continue
        for name in names:
            _wrap_mask_builder_with_forward_positions(fn.__globals__, name)
        module._unsloth_position_ids_index = index
        offset = 1 if params and params[0] == "self" else 0
        module._unsloth_attention_mask_index = (
            params.index("attention_mask") - offset if "attention_mask" in params else None
        )
        module.register_forward_pre_hook(_push_mask_position_ids, with_kwargs = True)
        module.register_forward_hook(_pop_mask_position_ids, with_kwargs = True, always_call = True)
        module._unsloth_mask_position_ids_hooked = True
        hooked += 1
    return hooked


def _install_packed_mask_position_ids(model) -> None:
    try:
        install_packed_mask_position_ids(model)
    except Exception as exc:
        logging.getLogger(__name__).info(f"Unsloth: packed mask position_ids not installed ({exc})")


def _packed_forward_no_cache(module, args, kwargs):
    # If a packed forward builds a DynamicCache, transformers drops the per-document mask and documents leak.
    if kwargs.get("packed_seq_lengths") is None:
        return None
    use_cache = kwargs.get("use_cache")
    if use_cache is False or (use_cache is True and not module.training):
        return None
    kwargs["use_cache"] = False
    return args, kwargs


def _forward_takes_use_cache(module) -> bool:
    try:
        params = inspect.signature(module.forward).parameters
    except (TypeError, ValueError):
        return False
    return "use_cache" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def install_packed_forward_no_cache(model) -> int:
    """Packed forwards run without a cache unless use_cache=True is asked for in eval; returns the hooked count."""
    if not isinstance(model, torch.nn.Module):
        return 0
    modules = [model]
    get_base_model = getattr(model, "get_base_model", None)
    if callable(get_base_model):
        try:
            base = get_base_model()
        except Exception:
            base = None
        if isinstance(base, torch.nn.Module) and base is not model:
            modules.append(base)
    hooked = 0
    for module in modules:
        if not getattr(module, "_unsloth_packed_no_cache_hooked", False):
            if not _forward_takes_use_cache(module):
                continue
            module.register_forward_pre_hook(_packed_forward_no_cache, with_kwargs = True)
            module._unsloth_packed_no_cache_hooked = True
        hooked += 1
    return hooked


def _packed_forward_boundaries(module, args, kwargs):
    """Direct packed calls get the boundary hooks or an error: without them each document reads the one before it."""
    lengths = kwargs.get("packed_seq_lengths")
    if lengths is None or _PACKED[0] is not None or _is_compiling():
        return None  # not packed, or the installed hooks serve this call
    if (lengths.numel() if isinstance(lengths, torch.Tensor) else len(lengths)) < 2:
        return None
    if getattr(module, "_unsloth_varlen_forward_wrapped", False):
        return None  # the trainer installed the hooks around this model's forward, which runs next
    from ..context_parallel import get_cp_manager

    # Context parallelism builds the borders of its shards itself.
    if get_cp_manager() is not None or packs_rows_per_document(module):
        return None
    # This module's forward is already running, so the hooks go around the backbone it calls next.
    get_base_model = getattr(module, "get_base_model", None)
    causal = get_base_model() if callable(get_base_model) else module
    backbone = getattr(causal, getattr(causal, "base_model_prefix", "") or "model", None)
    if not isinstance(backbone, torch.nn.Module) or not patch_hybrid_linear_attention_varlen(
        backbone
    ):
        raise RuntimeError(
            f"Unsloth: {type(module).__name__} got packed_seq_lengths, but its linear attention, SSM or convolution "
            "layers cannot keep the packed documents apart here (the warning above says why). Pass one document "
            "per row with an attention_mask instead."
        )
    if _forward_takes_use_cache(module):
        kwargs["use_cache"] = False  # the hooks leave cached calls alone
    return args, kwargs


def install_packed_forward_boundaries(model) -> bool:
    """A PEFT wrapper is hooked too: PEFT before 0.22 calls the base forward directly, past that model's hooks."""
    if not _iter_stateful_mixers(model):
        return False
    # Not getattr: a PEFT wrapper answers with its base model's mark.
    if "_unsloth_packed_boundaries_hooked" not in model.__dict__:
        model.register_forward_pre_hook(_packed_forward_boundaries, with_kwargs = True)
        model._unsloth_packed_boundaries_hooked = True
    return True


def _install_packed_forward_no_cache(model) -> None:
    try:
        install_packed_forward_no_cache(model)
    except Exception as exc:
        logging.getLogger(__name__).info(
            f"Unsloth: packed forward cache guard not installed ({exc})"
        )


def _raise_packed_neftune_alpha(module, args, kwargs):
    lengths, input_ids = kwargs.get("packed_seq_lengths"), kwargs.get("input_ids")
    if input_ids is None or not module.training or _is_compiling():
        return
    if lengths is None:
        from ..context_parallel import get_cp_manager

        manager = get_cp_manager()
        if (
            getattr(manager, "shard_at_decoder", False)
            and vars(module).get("_unsloth_cp_rl_manager") is not manager
        ):
            return
        longest = getattr(manager, "caller_seq_len", None)
        if longest is None or longest == input_ids.shape[1]:
            return
    embeddings = (
        module.get_input_embeddings()
        if hasattr(module, "get_input_embeddings")
        else module.embed_tokens
    )
    alpha = getattr(embeddings, "neftune_noise_alpha", None)
    # A PEFT wrapper around this module already raised alpha for this forward.
    if alpha is None or hasattr(embeddings, "_unsloth_neftune_raised"):
        return
    if lengths is not None:
        lengths = _host_segment_lengths(lengths)
        longest = max(lengths)
        blocks = sys.modules.get("unsloth.models._block_compile")
        if blocks is not None and lengths in blocks.ROWS_LONGEST_IS_PADDING:
            longest = max(lengths[:-1])

    def restore(*_):
        for handle in handles:
            handle.remove()
        embeddings.neftune_noise_alpha = alpha
        del embeddings._unsloth_neftune_raised

    embeddings._unsloth_neftune_raised = True
    embeddings.neftune_noise_alpha = alpha * math.sqrt(input_ids.shape[1] / longest)
    # Registered last: runs after the noise; the module hook covers a forward that fails before the embeddings.
    handles = [m.register_forward_hook(restore, always_call = True) for m in (embeddings, module)]


def install_packed_neftune_alpha(model) -> None:
    """Install on the model the trainer calls: PEFT can run its base model's forward directly, skipping its hooks."""
    # vars, not getattr: on a PEFT wrapper, getattr finds the base model's mark.
    if "_unsloth_packed_neftune" not in vars(model):
        model._unsloth_packed_neftune = True
        model.register_forward_pre_hook(_raise_packed_neftune_alpha, with_kwargs = True)


def _wrap_qkv_conv_forward(conv, owner) -> None:
    # fla ShortConvolution resets at cu_seqlens; the owning mixer holds the packed boundaries.
    forward_orig = conv.forward

    @wraps(forward_orig)
    def forward(*args, **kwargs):
        varlen = getattr(owner, "_unsloth_varlen", None)
        if varlen is not None and kwargs.get("cu_seqlens") is None:
            if _varlen_seq_idx_applies(varlen[1], args, kwargs):
                kwargs["cu_seqlens"] = varlen[0]
        if kwargs.get("cu_seqlens") is not None:
            owner._unsloth_varlen_conv_hit = True
        return forward_orig(*args, **kwargs)

    conv.forward = forward


def _wrap_short_conv_forward(module) -> None:
    forward_orig = module.forward
    hub_conv = _uses_hub_conv(module)

    @wraps(forward_orig)
    def forward(*args, **kwargs):
        varlen = getattr(module, "_unsloth_varlen", None)
        if (
            varlen is not None
            and kwargs.get("seq_idx") is None
            and _varlen_seq_idx_applies(varlen[1], args, kwargs)
        ):
            kwargs["seq_idx"] = _varlen_on(varlen, args, kwargs)[1]
        outer, _KWARGS_TRACE[0] = _KWARGS_TRACE[0], []
        try:
            out = forward_orig(*args, **kwargs)
        finally:
            trace, _KWARGS_TRACE[0] = _KWARGS_TRACE[0], outer
        # A hub conv must itself run and receive seq_idx; its torch fallback drops it.
        if (
            kwargs.get("seq_idx") is not None
            and (trace or not hub_conv)
            and all(ok for _, ok in trace)
        ):
            module._unsloth_varlen_conv_hit = True
        return out

    module.forward = forward


def _ple_input_with_gaps(tensor, varlen, gap, fill_value):
    positions = torch.arange(tensor.shape[1], device = tensor.device)
    positions = positions + varlen[1][0].to(device = tensor.device, dtype = torch.long) * gap
    length = tensor.shape[1] + (varlen[0].numel() - 2) * gap
    expanded = tensor.new_full((tensor.shape[0], length, *tensor.shape[2:]), fill_value)
    return expanded.index_copy(1, positions, tensor), positions


# Eager: the dynamic gapped length fails inductor's backward tiling (CantSplit) in the block compile.
@torch.compiler.disable
def _ple_gapped_call(fn, tensor, varlen, gap, fill_value, past_key_values):
    expanded, positions = _ple_input_with_gaps(tensor, varlen, gap, fill_value)
    output = fn(expanded, past_key_values).index_select(1, positions)
    # Eager output: the caller's graph-break resume would otherwise compile its token length static.
    torch._dynamo.maybe_mark_dynamic(output, 1)
    return output


def _wrap_ple_boundaries(module) -> None:
    # PLE's dilated conv has no seq_idx kernel: pad zero history before each document, gather real outputs.
    conv_orig = module._short_conv
    embedding = module.ple_embedding
    embedding_orig = embedding.forward

    def packed_input(tensor, past_key_values):
        varlen = getattr(module, "_unsloth_varlen", None)
        if past_key_values is not None or varlen is None or tensor.shape[:2] != varlen[1].shape:
            return None
        return varlen

    # The gapped call drops transformers >= 5.25 decoder kwargs: their rows no longer match the layout.
    @wraps(conv_orig)
    def short_conv(hidden_states, past_key_values, **kwargs):
        varlen = packed_input(hidden_states, past_key_values)
        if varlen is None:
            return conv_orig(hidden_states, past_key_values, **kwargs)
        output = _ple_gapped_call(
            conv_orig, hidden_states, varlen, module.short_conv_state_len, 0, past_key_values
        )
        module._unsloth_varlen_conv_hit = True
        return output

    @wraps(embedding_orig)
    def ngram_embedding(input_ids, past_key_values, **kwargs):
        varlen = packed_input(input_ids, past_key_values)
        if varlen is None:
            return embedding_orig(input_ids, past_key_values, **kwargs)
        # Boundaries need not hold EOS: synthetic EOS history resets the n-gram hash like a separate forward.
        output = _ple_gapped_call(
            embedding_orig,
            input_ids,
            varlen,
            embedding.context_len,
            embedding.eos_token_id,
            past_key_values,
        )
        module._unsloth_varlen_embedding_hit = True
        return output

    module._short_conv = short_conv
    embedding.forward = ngram_embedding


def _uses_hub_conv(module) -> bool:
    return "implementation" in _hub_closure(_mixer_globals(module).get("causal_conv1d_fn"))


def _varlen_from_position_ids(position_ids):
    """(cu_seqlens int32[n+1], seq_idx int32[1,T]) or None; would mis-segment a left-padded row."""
    if position_ids is None:
        return None
    pos = position_ids
    if pos.dim() == 3:  # MRoPE [n_planes, 1, T] -> text plane is index 0
        pos = pos[0]
    if pos.dim() != 2 or pos.shape[0] != 1:
        return None
    row = pos[0]
    total = row.shape[0]
    starts = (row == 0).nonzero(as_tuple = False).flatten()
    if starts.numel() <= 1 or int(starts[0].item()) != 0:
        return None
    cu_seqlens = torch.cat(
        [
            starts.to(torch.int32),
            torch.tensor([total], dtype = torch.int32, device = row.device),
        ]
    )
    return _seq_idx_from_cu_seqlens(cu_seqlens, total)


def _seq_idx_from_cu_seqlens(cu_seqlens, total):
    """(cu_seqlens int32[n+1], seq_idx int32[1,total]) covering [0, total), pad tail included, else None."""
    if cu_seqlens is None or cu_seqlens.numel() < 2 or int(cu_seqlens[0].item()) != 0:
        return None
    boundaries = cu_seqlens.to(torch.int32)
    last = int(boundaries[-1].item())
    if last > total:
        return None
    if last < total:
        boundaries = torch.cat(
            [
                boundaries,
                torch.tensor([total], dtype = torch.int32, device = boundaries.device),
            ]
        )
    lengths = boundaries[1:] - boundaries[:-1]
    if not bool((lengths > 0).all()):
        return None
    seq_idx = torch.repeat_interleave(
        torch.arange(lengths.numel(), dtype = torch.int32, device = boundaries.device),
        lengths.to(torch.int64),
    ).unsqueeze(0)
    return boundaries, seq_idx


def _mark_varlen_dynamic(varlen):
    # Compiled readers get this stash off the mixer, not as an argument, so it must be marked here.
    cu_seqlens, seq_idx = varlen
    torch._dynamo.maybe_mark_dynamic(cu_seqlens, 0)
    torch._dynamo.maybe_mark_dynamic(seq_idx, seq_idx.dim() - 1)


def _hybrid_varlen_metadata(kwargs):
    """Returns None for cached forwards; packed_seq_lengths is preferred over reset-style position_ids."""
    if kwargs.get("use_cache"):
        return None
    if kwargs.get("past_key_values") is not None or kwargs.get("cache_params") is not None:
        return None
    from ..context_parallel import get_cp_manager

    # Under context parallelism the model sees one shard; the Ulysses mixer forward builds global boundaries.
    if get_cp_manager() is not None:
        return None
    total, device = None, None
    for key in ("input_ids", "inputs_embeds", "position_ids"):
        tensor = kwargs.get(key)
        if tensor is not None and hasattr(tensor, "shape"):
            total = tensor.shape[1] if key == "inputs_embeds" else tensor.shape[-1]
            device = tensor.device
            break
    if total is None:
        return None
    psl = kwargs.get("packed_seq_lengths")
    if psl is not None and getattr(psl, "numel", lambda: 1)() > 0:
        info = get_packed_info_from_kwargs(kwargs, device)
        if info is not None:
            _, cu_seqlens, _ = info
            built = _seq_idx_from_cu_seqlens(cu_seqlens, total)
            if built is not None:
                return built
    return _varlen_from_position_ids(kwargs.get("position_ids"))


# A 1-token document, one shorter than the conv width, and one crossing fla's 64-token chunk boundary.
_HYBRID_PROBE_LENGTHS = (5, 1, 70, 7)
_HYBRID_PROBE_RTOL = {torch.float32: 1e-4, torch.bfloat16: 2e-2, torch.float16: 1e-2}
_HYBRID_SNAPSHOT_ATTRS = (
    "forward",
    "_short_conv",
    "causal_conv1d_fn",
    "chunk_gated_delta_rule",
    "_unsloth_varlen",
    "_unsloth_varlen_wrapped",
    "_unsloth_varlen_orig_scan",
    "_unsloth_varlen_orig_conv",
    "_unsloth_varlen_kwargs_mode",
    "_unsloth_varlen_conv_hit",
    "_unsloth_varlen_scan_hit",
    "_unsloth_varlen_kwargs_hit",
    "_unsloth_varlen_embedding_hit",
)
_MISSING = object()


def _snapshot_mixers(modules):
    saved = []
    for module in modules:
        owners = [module] + [getattr(module, c, None) for c in _QKV_CONVS]
        if _stateful_mixer_kind(module) == "ple":
            owners.append(module.ple_embedding)
        for owner in owners:
            if isinstance(owner, torch.nn.Module):
                state = {k: owner.__dict__.get(k, _MISSING) for k in _HYBRID_SNAPSHOT_ATTRS}
                saved.append((owner, state))
    return saved


def _restore_mixers(saved) -> None:
    for owner, state in saved:
        for key, value in state.items():
            if value is _MISSING:
                owner.__dict__.pop(key, None)
            else:
                owner.__dict__[key] = value


def _auto_hybrid_device_ok(module) -> bool:
    # Native torch ops; the n-gram table may stay on CPU.
    if _stateful_mixer_kind(module) == "ple":
        return True
    weight = next(module.parameters(), None)
    if weight is None or weight.device.type != "cuda":
        return False
    if torch.version.hip is None:
        return True
    # On ROCm without flash varlen, attention runs a dense T x T mask and packing is a wash (#17738).
    from .hf_packed_attention import _torch_varlen

    return _torch_varlen(weight.device) is not None


def _hybrid_opt_in_device(modules) -> Optional[str]:
    for module in modules:
        if _auto_hybrid_device_ok(module):
            continue
        if torch.version.hip is not None:
            return "ROCm"
        weight = next(module.parameters(), None)
        return weight.device.type if weight is not None else "this device"
    return None


def hybrid_packing_opt_in_device(model) -> Optional[str]:
    """Device a hybrid model packs on through UNSLOTH_EXPERIMENTAL_HYBRID_PACKING=1 alone, else None."""
    return getattr(model, "_unsloth_hybrid_opt_in_device", None)


def _probe_conv_weight(module):
    # LFM2 names its depthwise conv `conv`; its channels are the hidden size.
    return getattr(getattr(module, "conv1d", None) or getattr(module, "conv", None), "weight", None)


def _probe_target(modules):
    for module in modules:
        weight = _probe_conv_weight(module)
        if type(module).__name__ in _KWARGS_SHORT_CONVS:
            hidden = getattr(weight, "shape", (None,))[0]
        elif _stateful_mixer_kind(module) == "gated_delta":
            hidden = getattr(module, "hidden_size", None)
        else:
            continue
        if isinstance(hidden, int) and hidden > 0 and isinstance(weight, torch.Tensor):
            if weight.device.type != "meta" and weight.dtype in _HYBRID_PROBE_RTOL:
                return module
    return None


def _fsdp2_shard_tag(module):
    tags = [getattr(p, "_unsloth_fsdp2_preload", None) for p in module._parameters.values()]
    tags.append(module.__dict__.get("_unsloth_fsdp2_ct_chunk"))
    return next((tag for tag in tags if tag is not None and tag["world"] > 1), None)


def _swap_sharded_linears(module, swapped):
    """Whole random Linears for this rank's parts: whether kernels mix documents does not depend on the weights."""
    conv = _probe_conv_weight(module)
    # Seeded, so every rank probes with the same weights.
    generator = torch.Generator(conv.device).manual_seed(0)
    for parent in list(module.modules()):
        for name, child in list(parent._modules.items()):
            # Not by class: transformers' GgufLinear is no nn.Linear.
            if not hasattr(child, "out_features") or _fsdp2_shard_tag(child) is None:
                continue
            whole = torch.nn.utils.skip_init(
                torch.nn.Linear,
                child.in_features,
                child.out_features,
                bias = getattr(child, "bias", None) is not None,
                device = conv.device,
                dtype = conv.dtype,
            )
            bound = child.in_features**-0.5
            for p in whole.parameters():
                p.uniform_(-bound, bound, generator = generator)
            swapped.append((parent, name, child))  # before the swap, so an error here can be undone
            parent._modules[name] = whole


def _hybrid_exactness_probe(module) -> Optional[str]:
    """Packed vs per-document mixer output: None if exact, else the reason. Eval mode, forked RNG."""
    weight = _probe_conv_weight(module)
    dtype, device = weight.dtype, weight.device
    hidden_size = getattr(module, "hidden_size", None) or weight.shape[0]
    lengths = torch.tensor(_HYBRID_PROBE_LENGTHS, dtype = torch.int32)
    cu_seqlens = torch.cat(
        [torch.zeros(1, dtype = torch.int32), lengths.cumsum(0, dtype = torch.int32)]
    )
    total = int(cu_seqlens[-1])
    seq_idx = torch.repeat_interleave(
        torch.arange(len(_HYBRID_PROBE_LENGTHS), dtype = torch.int32), lengths
    )
    generator = torch.Generator().manual_seed(0)
    hidden = torch.randn(1, total, hidden_size, generator = generator)
    hidden = hidden.to(device = device, dtype = dtype)
    varlen = (cu_seqlens.to(device), seq_idx[None].to(device))

    def run(x):
        out = module(x)
        return out[0] if isinstance(out, (tuple, list)) else out

    saved = _snapshot_mixers([module])
    modes = [(m, m.training) for m in module.modules()]
    HYBRID_PACKING_STATS["probe_runs"] += 1
    rng_devices = [device] if device.type == "cuda" else []
    swapped = []
    try:
        with torch.no_grad(), torch.random.fork_rng(devices = rng_devices):
            _swap_sharded_linears(module, swapped)
            module.eval()
            for flag in (
                "_unsloth_varlen_conv_hit",
                "_unsloth_varlen_scan_hit",
                "_unsloth_varlen_kwargs_hit",
            ):
                module.__dict__[flag] = False
            module.__dict__["_unsloth_varlen"] = varlen
            packed = run(hidden)
            dispatched = _hybrid_varlen_dispatched(module)
            module.__dict__["_unsloth_varlen"] = None
            starts = cu_seqlens.tolist()
            alone = torch.cat([run(hidden[:, s:e]) for s, e in zip(starts[:-1], starts[1:])], dim = 1)
    except Exception as exc:
        return f"exactness probe failed to run ({type(exc).__name__}: {str(exc)[:200]})"
    finally:
        for parent, name, child in swapped:
            parent._modules[name] = child
        _restore_mixers(saved)
        # train() syncs module state (Int4PackedLinear); flags are then reset for children shared by two parents.
        for m, training in modes:
            m.train(training)
        for m, training in modes:
            m.training = training
    if not dispatched:
        return "exactness probe: boundary kernels were not dispatched"
    if not isinstance(packed, torch.Tensor) or packed.shape != alone.shape:
        return "exactness probe: unexpected mixer output"
    packed, alone = packed.float(), alone.float()
    if not bool(torch.isfinite(packed).all()) or not bool(torch.isfinite(alone).all()):
        return "exactness probe: non-finite mixer output"
    scale = alone.abs().max().clamp_min(1e-6)
    err = ((packed - alone).abs().max() / scale).item()
    HYBRID_PACKING_STATS["last_probe_rel_err"] = err
    if err > _HYBRID_PROBE_RTOL[dtype]:
        return f"exactness probe: packed output differs from per-document output (rel {err:.2e})"
    return None


def patch_hybrid_linear_attention_varlen(model) -> bool:
    """Feed seq_idx / cu_seqlens to hybrid mixers; True when packing is active. Fail-closed, idempotent.

    After FSDP2 sharded loading every rank must call this."""
    # Direct packed calls ask again before every forward: once installed, no scan and no vote.
    installed = getattr(model, "_unsloth_varlen_forward_wrapped", False)
    tags = () if installed else filter(None, map(_fsdp2_shard_tag, model.modules()))
    tag = next(iter(tags), None)
    if tag is None:
        return _patch_hybrid_varlen(model, lambda reason: reason)
    from ..models._jit_checkpoint import _any_rank, _world

    dist, group, voted = _world(), None, []
    if dist is not None and len(tag["ranks"]) < dist.get_world_size():
        # Only the ranks that loaded this model are here to vote.
        group = dist.new_group(tag["ranks"], backend = "gloo", use_local_synchronization = True)

    def agree(reason):
        voted.append(True)
        if dist is not None and _any_rank(dist, reason is not None, group) and reason is None:
            return "another rank cannot pack"
        return reason

    try:
        active = _patch_hybrid_varlen(model, agree)
    except Exception:
        if not voted:
            agree("failed")
        raise
    # One vote per call on every path, else the other ranks wait forever.
    if not voted:
        active = agree(None if active else "rejected") is None
    return active


def _patch_hybrid_varlen(model, agree) -> bool:
    mixers = _iter_stateful_mixers(model)
    # LFM2 short convs and PLE have boundary-safe torch paths, so they also pack without CUDA.
    torch_varlen_only = bool(mixers) and all(kind in ("short_conv", "ple") for _, kind in mixers)
    mode = _hybrid_packing_mode()
    auto_eligible = bool(mixers) and all(kind in _HYBRID_AUTO_KINDS for _, kind in mixers)
    if not torch_varlen_only:
        if mode == "off" or (mode == "auto" and not auto_eligible):
            return False
    unsupported = sorted({type(m).__name__ for m, kind in mixers if kind == "unsupported"})
    if unsupported:
        return _hybrid_reject(f"no varlen kernel path for {unsupported}")
    blind = _position_blind_mask_builder(model)
    if blind is not None:
        import transformers
        return _hybrid_reject(
            f"{blind} builds its attention mask without position_ids on transformers "
            f"{transformers.__version__}, so packed documents would attend to each other "
            "(transformers >= 5.2.0 builds a per-document mask)"
        )
    gated_delta_modules = [m for m, kind in mixers if kind in ("gated_delta", "gated_delta_qkv")]
    mamba2_modules = [m for m, kind in mixers if kind == "ssd"]
    short_conv_modules = [m for m, kind in mixers if kind == "short_conv"]
    ple_modules = [m for m, kind in mixers if kind == "ple"]
    hybrid_modules = gated_delta_modules + mamba2_modules + short_conv_modules + ple_modules
    if not hybrid_modules:
        return _hybrid_reject("no stateful mixers found")
    kwargs_modules = [
        m
        for m in gated_delta_modules + mamba2_modules
        if getattr(m, "_unsloth_varlen_kwargs_mode", False) or _is_kwargs_mixer(m)
    ]
    kwargs_ids = {id(m) for m in kwargs_modules}
    gated_delta_modules = [m for m in gated_delta_modules if id(m) not in kwargs_ids]
    mamba2_modules = [m for m in mamba2_modules if id(m) not in kwargs_ids]

    if getattr(model, "_unsloth_varlen_forward_wrapped", False) and all(
        getattr(m, "_unsloth_varlen_wrapped", False) for m in hybrid_modules
    ):
        return True

    hub_short_convs = [m for m in short_conv_modules if _uses_hub_conv(m)]
    probe_target = _probe_target(gated_delta_modules + kwargs_modules + hub_short_convs)
    if probe_target is None and any(
        type(m).__name__ in _KWARGS_SHORT_CONVS for m in hub_short_convs
    ):
        return _hybrid_reject("no short conv the exactness probe can run")
    if mode == "auto" and not torch_varlen_only:
        if probe_target is None:
            return _hybrid_reject("no gated-delta mixer the exactness probe can run")
        # Includes kwargs-mode mixers: transformers 5.16+ Qwen mixers move there.
        if not all(_auto_hybrid_device_ok(m) for m in hybrid_modules):
            return _hybrid_reject(
                f"default-on only on CUDA, or ROCm whose flash varlen passes its self-check "
                f"(set {_HYBRID_PACKING_ENV_VAR}=1 to opt in on this device)"
            )
    rollback = _snapshot_mixers(hybrid_modules)
    if kwargs_modules or hub_short_convs:
        reason = _kwargs_kernels_available(
            kwargs_modules + hub_short_convs, recurrent_ids = {id(m) for m in kwargs_modules}
        )
        if reason is not None:
            return _hybrid_reject(reason)
    if gated_delta_modules:
        reason = _hybrid_varlen_kernels_available(gated_delta_modules)
        if reason is not None:
            return _hybrid_reject(reason)
    if mamba2_modules:
        reason = _mamba2_varlen_kernels_available(mamba2_modules)
        if reason is not None:
            return _hybrid_reject(reason)

    for module in gated_delta_modules:
        if getattr(module, "_unsloth_varlen_wrapped", False):
            continue
        scan_orig = module.chunk_gated_delta_rule
        module._unsloth_varlen_orig_scan = scan_orig
        if _stateful_mixer_kind(module) == "gated_delta_qkv":
            for conv_name in _QKV_CONVS:
                _wrap_qkv_conv_forward(getattr(module, conv_name), module)
            conv_orig = None
        else:
            conv_orig = module.causal_conv1d_fn
            module._unsloth_varlen_orig_conv = conv_orig

        @wraps(conv_orig)
        def conv_fn(
            *args,
            _orig = conv_orig,
            _module = module,
            **kwargs,
        ):
            varlen = getattr(_module, "_unsloth_varlen", None)
            if varlen is not None and _varlen_seq_idx_applies(varlen[1], args, kwargs):
                _module._unsloth_varlen_conv_hit = True
                if kwargs.get("seq_idx") is None:
                    kwargs["seq_idx"] = _varlen_on(varlen, args, kwargs)[1]
            return _orig(*args, **kwargs)

        @wraps(scan_orig)
        def scan_fn(
            *args,
            _orig = scan_orig,
            _module = module,
            **kwargs,
        ):
            varlen = getattr(_module, "_unsloth_varlen", None)
            if varlen is not None and _varlen_seq_idx_applies(varlen[1], args, kwargs):
                _module._unsloth_varlen_scan_hit = True
                if kwargs.get("cu_seqlens") is None:
                    kwargs["cu_seqlens"] = _varlen_on(varlen, args, kwargs)[0]
            return _orig(*args, **kwargs)

        if conv_orig is not None:
            module.causal_conv1d_fn = conv_fn
        module.chunk_gated_delta_rule = scan_fn
        module._unsloth_varlen = None
        module._unsloth_varlen_wrapped = True

    mask_namespaces = list(_iter_mamba2_install_namespaces(hybrid_modules))
    kwargs_namespaces = list(_iter_mamba2_install_namespaces(kwargs_modules + hub_short_convs))
    namespace_rollback = {}
    for ns in mask_namespaces + kwargs_namespaces:
        # The alias namespace too: _install_kwargs_probes mirrors into it, and a failed probe must undo that.
        for space in (ns, _kwargs_alias_namespace(ns)):
            if isinstance(space, dict) and id(space) not in namespace_rollback:
                names = tuple(_MASK_BUILDERS) + tuple(_KWARGS_KERNELS)
                namespace_rollback[id(space)] = (
                    space,
                    {name: space[name] for name in names if name in space},
                )
    for ns in mask_namespaces:
        _install_packed_mask_positions(ns, lambda: _PACKED[0])
    for ns in kwargs_namespaces:
        _install_kwargs_probes(ns)
    for module in kwargs_modules:
        if not getattr(module, "_unsloth_varlen_wrapped", False):
            _wrap_kwargs_mixer_forward(module)
            module._unsloth_varlen = None
            module._unsloth_varlen_wrapped = True
    for module in short_conv_modules:
        if not getattr(module, "_unsloth_varlen_wrapped", False):
            _wrap_short_conv_forward(module)
            module._unsloth_varlen = None
            module._unsloth_varlen_wrapped = True
    for module in ple_modules:
        if not getattr(module, "_unsloth_varlen_wrapped", False):
            _wrap_ple_boundaries(module)
            module._unsloth_varlen = None
            module._unsloth_varlen_wrapped = True

    reason = agree(None if probe_target is None else _hybrid_exactness_probe(probe_target))
    if reason is not None:
        HYBRID_PACKING_STATS["probe_failed"] += 1
        _restore_mixers(rollback)
        for ns, before in namespace_rollback.values():
            ns.update(before)
        return _hybrid_reject(reason)
    if probe_target is not None:
        HYBRID_PACKING_STATS["probe_passed"] += 1

    wrapped_fused: dict[int, Any] = {}

    def _ensure_mamba2_fused_wrapped(fn):
        if fn is None:
            return None
        if getattr(fn, "_unsloth_varlen_seq_idx_wrapped", False):
            return fn
        wrapped = wrapped_fused.get(id(fn))
        if wrapped is None:
            wrapped = _wrap_mamba2_seq_idx_call(fn)
            wrapped_fused[id(fn)] = wrapped
            _rebind_mamba2_fused_aliases(fn, wrapped)
        return wrapped

    wrapped_real = None
    for module in mamba2_modules:
        if getattr(module, "_unsloth_varlen_wrapped", False):
            continue
        fn, loc = _resolve_mamba2_fused(module)
        wrapped = _ensure_mamba2_fused_wrapped(fn)
        wrapped_real = wrapped_real or wrapped
        kind = loc[0] if loc is not None else None
        if kind == "instance" and wrapped is not None:
            module._unsloth_varlen_orig_fused = fn
            setattr(module, loc[2] or _MAMBA2_FUSED_NAMES[0], wrapped)
        elif kind == "modeling" and wrapped is not None:
            setattr(loc[1], loc[2], wrapped)
        elif kind == "ssm":
            module._unsloth_varlen_orig_fused = fn
        _wrap_mamba2_mixer_forward(module)
        module._unsloth_varlen = None
        module._unsloth_varlen_wrapped = True
    if mamba2_modules:
        if wrapped_real is None:
            try:
                from mamba_ssm.ops.triton.ssd_combined import (  # type: ignore
                    mamba_split_conv1d_scan_combined as _ssm_fused,
                )
            except Exception:
                _ssm_fused = None
            wrapped_real = _ensure_mamba2_fused_wrapped(_ssm_fused)
        source = _mamba2_kernel_globals(mamba2_modules[0])

        classes = {type(m).__name__ for m in mamba2_modules}

        for ns in _iter_mamba2_install_namespaces(mamba2_modules):
            _force_install_mamba2_fused(ns, wrapped_real, source)
            _install_mamba2_mask_clear(ns, _active_mixer_varlen, classes)
            _install_mamba2_seq_idx_fallbacks(ns)

    def _restore_varlen_on_backward(out, modules, varlen):
        if isinstance(out, torch.Tensor):
            values = (out,)
        elif isinstance(out, dict):
            values = tuple(out.values())
        elif isinstance(out, (tuple, list)):
            values = tuple(out)
        else:
            return

        def _hook(grad):
            for module in modules:
                module.__dict__["_unsloth_varlen"] = varlen
            return None

        for value in values:
            if isinstance(value, torch.Tensor) and value.requires_grad:
                value.register_hook(_hook)

    # Stash boundaries on the outermost forward, so gradient-checkpoint recompute of inner forwards sees them.
    if not getattr(model, "_unsloth_varlen_forward_wrapped", False):
        forward_orig = model.forward
        try:
            forward_sig = inspect.signature(forward_orig)
        except (TypeError, ValueError):
            forward_sig = None
        takes_use_cache = forward_sig is not None and (
            "use_cache" in forward_sig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in forward_sig.parameters.values())
        )

        # Bound, no __wrapped__: accelerate's unwrap_model rebinds it; a plain function gets the model as input_ids.
        def forward_with_varlen(self, *args, **kwargs):
            if args and args[0] is self:
                args = args[1:]
            try:
                bound = dict(kwargs)
                if forward_sig is not None and args:
                    bound.update(forward_sig.bind_partial(*args).arguments)
                varlen = _hybrid_varlen_metadata(bound)
                if varlen is not None and not _is_compiling():
                    _mark_varlen_dynamic(varlen)
            except Exception:
                varlen = None
            first_pack = varlen is not None and not getattr(
                model,
                "_unsloth_varlen_handshake_done",
                False,
            )
            # A no-grad call restores the stash: a pending gradient-checkpoint recompute still needs those boundaries.
            saved = None
            if not torch.is_grad_enabled() and (
                varlen is not None or hybrid_modules[0].__dict__.get("_unsloth_varlen") is not None
            ):
                saved = [m.__dict__.get("_unsloth_varlen") for m in hybrid_modules]
            for module in hybrid_modules:
                module._unsloth_varlen = varlen
                if first_pack:
                    module._unsloth_varlen_conv_hit = False
                    module._unsloth_varlen_scan_hit = False
                    module._unsloth_varlen_fused_hit = False
                    module._unsloth_varlen_kwargs_hit = False
                    module._unsloth_varlen_embedding_hit = False
            if varlen is not None and takes_use_cache and bound.get("use_cache") is None:
                if "use_cache" in kwargs or "use_cache" not in bound:
                    # A packed-forward cache makes transformers drop the per-document mask (QSA spans docs).
                    kwargs["use_cache"] = False
            outer, _PACKED[0] = _PACKED[0], varlen
            try:
                out = forward_orig(*args, **kwargs)
            finally:
                _PACKED[0] = outer
                for module, stash in zip(hybrid_modules, saved or ()):
                    module.__dict__["_unsloth_varlen"] = stash
            if torch.is_grad_enabled():
                # Later grad forwards overwrite the stash; restore this forward's before checkpoint recompute reads it.
                _restore_varlen_on_backward(out, hybrid_modules, varlen)
            # Set the flag only after the check passes; otherwise a retry after a caught failure trains silently.
            if first_pack:
                missing = [
                    type(m).__name__ for m in hybrid_modules if not _hybrid_varlen_dispatched(m)
                ]
                if not missing:
                    model._unsloth_varlen_handshake_done = True
                else:
                    for m in hybrid_modules:
                        m._unsloth_varlen = None
                    _hybrid_reject("varlen kernels not dispatched (dispatch changed?)")
                    raise RuntimeError(
                        "Unsloth: hybrid packing cannot continue because the "
                        "varlen boundary kernels were not invoked for "
                        f"{sorted(set(missing))}. Set UNSLOTH_EXPERIMENTAL_HYBRID_PACKING=0 "
                        "to train these models on the padded path.\n"
                        + _mamba2_handshake_debug(
                            [m for m in hybrid_modules if _stateful_mixer_kind(m) == "ssd"]
                            or hybrid_modules
                        )
                    )
            return out

        for attribute in ("__name__", "__qualname__", "__doc__", "__module__"):
            try:
                setattr(forward_with_varlen, attribute, getattr(forward_orig, attribute))
            except Exception:
                pass
        forward_with_varlen._unsloth_wrapped_forward = forward_orig
        if forward_sig is not None:
            # Bound below, so callers see forward_orig's parameters once `self` is dropped.
            self_param = inspect.Parameter("self", inspect.Parameter.POSITIONAL_ONLY)
            forward_with_varlen.__signature__ = forward_sig.replace(
                parameters = [self_param, *forward_sig.parameters.values()]
            )
        model.forward = types.MethodType(forward_with_varlen, model)
        model._unsloth_varlen_forward_wrapped = True

    _install_compression_mask_varlen(model)
    _wrap_generate_clears_varlen(model, hybrid_modules)
    model._unsloth_hybrid_opt_in_device = (
        None if torch_varlen_only else _hybrid_opt_in_device(hybrid_modules)
    )
    HYBRID_PACKING_STATS["patched"] += 1
    return True


@lru_cache(maxsize = None)
def _builds_compression_mask(cls) -> bool:
    try:
        source = inspect.getsource(cls.forward)
    except (OSError, TypeError):
        return False
    return "create_compression_mask(" in source


def _install_compression_mask_varlen(model) -> None:
    """On transformers >= 5.26, create_compression_mask separates packed documents only through cu_seq_lens_q."""
    for module in model.modules():
        if getattr(module, "_unsloth_compression_varlen_hook", False):
            continue
        if not _builds_compression_mask(type(module)):
            continue

        def pre_hook(mod, args, kwargs):
            varlen = _PACKED[0]
            if varlen is None or kwargs.get("cu_seq_lens_q") is not None:
                return None
            embeds = kwargs.get("inputs_embeds")
            ids = kwargs.get("input_ids")
            if ids is None and args:
                ids = args[0]
            row = embeds if embeds is not None else ids
            if not isinstance(row, torch.Tensor) or row.shape[0] != 1:
                return None
            cu_seqlens = varlen[0].to(row.device)
            total = row.shape[1]
            if int(cu_seqlens[-1]) > total:
                return None
            if int(cu_seqlens[-1]) < total:
                # A pad_to_multiple_of tail is its own segment.
                cu_seqlens = torch.cat([cu_seqlens, cu_seqlens.new_full((1,), total)])
            kwargs["cu_seq_lens_q"] = cu_seqlens
            return args, kwargs

        module.register_forward_pre_hook(pre_hook, with_kwargs = True)
        module._unsloth_compression_varlen_hook = True


def _wrap_generate_clears_varlen(model, hybrid_modules) -> None:
    generate_orig = getattr(model, "generate", None)
    if not callable(generate_orig) or getattr(model, "_unsloth_varlen_generate_wrapped", False):
        return

    @wraps(generate_orig)
    def generate_without_varlen(*args, **kwargs):
        # Restore after: gradient-checkpoint recompute in a pending backward still needs the stash.
        saved = [module._unsloth_varlen for module in hybrid_modules]
        for module in hybrid_modules:
            module._unsloth_varlen = None
        try:
            return generate_orig(*args, **kwargs)
        finally:
            for module, varlen in zip(hybrid_modules, saved):
                module._unsloth_varlen = varlen

    model.generate = generate_without_varlen
    model._unsloth_varlen_generate_wrapped = True


def _stage_packed_metadata(seq_lengths: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, ...]]:
    """Host int32 [2n+1] = lengths ++ cu_seqlens, plus the lengths as ints."""
    host_lengths = seq_lengths.reshape(-1).to(torch.int32)
    n = host_lengths.numel()
    staged = torch.zeros(2 * n + 1, dtype = torch.int32, device = "cpu")
    staged[:n] = host_lengths
    torch.cumsum(host_lengths, dim = 0, dtype = torch.int32, out = staged[n + 1 :])
    return staged, tuple(host_lengths.tolist())


def _is_compiling() -> bool:
    is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    try:
        return bool(is_compiling()) if is_compiling is not None else False
    except Exception:
        return False


def _inference_mode() -> bool:
    """Traced builds count as normal: torch.is_inference_mode_enabled graph-breaks dynamo."""
    return not _is_compiling() and torch.is_inference_mode_enabled()


def _built_in_inference_mode():
    """None marks a traced grad-off build whose tensor provenance is not yet known."""
    if _is_compiling():
        return None if not torch.is_grad_enabled() else False
    return torch.is_inference_mode_enabled()


@torch.compiler.assume_constant_result
def _cached_tensor_is_unsafe(tensor) -> bool:
    # Constant evaluation loses inference context for intermediates created in this trace.
    if torch.is_inference(tensor):
        return True
    for cache in (_PACKED_INFO_CACHE, _PADDED_CU_SEQLENS_CACHE, _SDPA_MASK_CACHE):
        for entry in cache.values():
            value = entry.get("result", entry.get("mask"))
            values = value if isinstance(value, (tuple, list)) else (value,)
            if any(tensor is item for item in values):
                return False
    return True


def _holds_inference_tensor(value) -> bool:
    if isinstance(value, torch.Tensor):
        return _cached_tensor_is_unsafe(value) if _is_compiling() else torch.is_inference(value)
    if isinstance(value, (tuple, list)):
        return any(_holds_inference_tensor(item) for item in value)
    return not isinstance(value, (int, float, bool, type(None)))


def _cache_hit(entry) -> bool:
    inference = entry["inference"]
    if inference is None:
        if _is_compiling():
            return not torch.is_grad_enabled() or not _holds_inference_tensor(
                entry.get("result", entry.get("mask"))
            )
        if torch.is_inference_mode_enabled():
            return True
        if _holds_inference_tensor(entry.get("result", entry.get("mask"))):
            return False
        entry["inference"] = False
        return True
    return not inference or _inference_mode()


def _pinned_to_device(tensor: torch.Tensor, device) -> torch.Tensor:
    try:
        pinned = tensor.pin_memory()
    except RuntimeError:
        # No pinnable host memory (pinned limit, WSL, a CUDA-less build): pageable copy, same values.
        return tensor.to(device = device)
    return pinned.to(device = device, non_blocking = True)


def _refresh_derived_packed_caches(previous, seq_lengths, result, device):
    if previous is None or previous["seq_lengths"] is not seq_lengths:
        return
    segments = _SEGMENT_LENGTHS_CACHE.get(result[0].device)
    if segments is not None and segments[0] is previous["result"][0]:
        _SEGMENT_LENGTHS_CACHE[result[0].device] = (result[0], segments[1], segments[2])
    padded_device = result[1].device
    padded = _PADDED_CU_SEQLENS_CACHE.get(padded_device)
    if padded is not None and padded["cu_seqlens"] is previous["result"][1]:
        value = padded["result"]
        if _holds_inference_tensor(value):
            value = (value[0].clone(), value[1])
        _PADDED_CU_SEQLENS_CACHE[padded_device] = {
            "cu_seqlens": result[1],
            "total": padded["total"],
            "result": value,
            "inference": _built_in_inference_mode(),
        }
    cached = _SDPA_MASK_CACHE.get(device)
    if cached is None or cached["seq_lengths"] is not previous["result"][0]:
        return
    mask = cached["mask"]
    if _holds_inference_tensor(mask):
        mask = mask.clone()
    _SDPA_MASK_CACHE[device] = {
        "seq_lengths": result[0],
        "params": cached["params"],
        "mask": mask,
        "inference": _built_in_inference_mode(),
    }


def get_packed_info_from_kwargs(
    kwargs: dict,
    device: torch.device,
    position_ids: Optional[torch.Tensor] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, int]]:
    prepared = kwargs.get(PACKED_BLOCK_KWARG)
    if prepared is not None:
        cu_seqlens, carrier = prepared
        return PackedVarlen(cu_seqlens[1:] - cu_seqlens[:-1], cu_seqlens, carrier.shape[0])
    seq_lengths = kwargs.get("packed_seq_lengths")
    if seq_lengths is None:
        # Callers must exclude padding masks and cached decoding before opting in.
        if position_ids is None or position_ids.dim() != 2:
            return None
        varlen = _varlen_from_position_ids(position_ids)
        if varlen is None:
            return None
        cu_seqlens, _ = varlen
        seq_lengths = cu_seqlens[1:] - cu_seqlens[:-1]

    entry = _PACKED_INFO_CACHE.get(device)
    if entry is not None and entry["seq_lengths"] is seq_lengths and _cache_hit(entry):
        return entry["result"]

    if _is_compiling():
        # Under torch.compile, a host tuple would specialize on segment count, and pin_memory cannot be traced.
        lengths = seq_lengths.to(device = device, dtype = torch.int32, non_blocking = True)
        cu_seqlens = torch.zeros(lengths.numel() + 1, dtype = torch.int32, device = device)
        torch.cumsum(lengths, dim = 0, dtype = torch.int32, out = cu_seqlens[1:])
        max_seqlen = int(lengths.max().item())
        result = (lengths, cu_seqlens, max_seqlen)
        _refresh_derived_packed_caches(entry, seq_lengths, result, device)
        _PACKED_INFO_CACHE[device] = {
            "seq_lengths": seq_lengths,
            "result": result,
            "inference": _built_in_inference_mode(),
        }
        return result

    if (
        isinstance(seq_lengths, torch.Tensor)
        and seq_lengths.device.type == "cpu"
        and torch.device(device).type == "cuda"
    ):
        # One pinned non_blocking H2D copy; pageable copies and .item() both drain the stream.
        staged, host = _stage_packed_metadata(seq_lengths)
        n = len(host)
        moved = _pinned_to_device(staged, device)
        lengths, cu_seqlens = moved[:n], moved[n:]
    else:
        lengths = seq_lengths.to(device = device, dtype = torch.int32, non_blocking = True)
        cu_seqlens = torch.zeros(lengths.numel() + 1, dtype = torch.int32, device = device)
        torch.cumsum(lengths, dim = 0, dtype = torch.int32, out = cu_seqlens[1:])
        host = _attached_host_lengths(seq_lengths)
        if host is None:
            host = tuple(lengths.tolist())

    max_seqlen = max(host)
    # Compiled callers read this cache entry; without the mark each new document count recompiles them.
    torch._dynamo.maybe_mark_dynamic(lengths, 0)
    torch._dynamo.maybe_mark_dynamic(cu_seqlens, 0)
    result = (lengths, cu_seqlens, max_seqlen)
    # Meta shapes carry symbolic host scalars without allocating device memory.
    row_shape = torch.empty((sum(host), max_seqlen), device = "meta")
    _refresh_derived_packed_caches(entry, seq_lengths, result, device)
    _PACKED_INFO_CACHE[device] = {
        "seq_lengths": seq_lengths,
        "result": result,
        "inference": _built_in_inference_mode(),
        "row_shape": row_shape,
    }
    _PACKED_HOST_LENGTHS_CACHE[lengths.device] = (lengths, cu_seqlens, host)
    return result


def _attached_host_lengths(seq_lengths) -> Optional[Tuple[int, ...]]:
    """Host `_unsloth_lengths_tuple` attached by the producer (unsloth_zoo GRPO), used if the count matches."""
    host = getattr(seq_lengths, "_unsloth_lengths_tuple", None)
    if not isinstance(host, tuple) or len(host) != seq_lengths.numel():
        return None
    return host


def _cached_host_lengths(seq_lengths, cu_seqlens = None) -> Optional[Tuple[int, ...]]:
    """Host lengths from get_packed_info_from_kwargs, without a device read; None if the tensors differ."""
    entry = _PACKED_HOST_LENGTHS_CACHE.get(getattr(seq_lengths, "device", None))
    if entry is None or entry[0] is not seq_lengths:
        return None
    if cu_seqlens is not None and entry[1] is not cu_seqlens:
        return None
    return entry[2]


def _host_segment_lengths(seq_lengths) -> Tuple[int, ...]:
    host = _cached_host_lengths(seq_lengths)
    if host is None:
        host = _attached_host_lengths(seq_lengths)
    if host is not None:
        return host
    return tuple(int(length) for length in seq_lengths.tolist())


def _with_padding_segment(lengths: Tuple[int, ...], total_tokens: Optional[int]) -> Tuple[int, ...]:
    # TRL pads the row after lengths are taken; without its own segment the tail makes a softmax row NaN.
    if total_tokens is None:
        return lengths
    padding = total_tokens - sum(lengths)
    if padding <= 0:
        return lengths
    return lengths + (padding,)


def cover_padded_cu_seqlens(
    seq_info: Tuple[torch.Tensor, torch.Tensor, int], total_tokens: int
) -> Tuple[torch.Tensor, int]:
    """Flash varlen leaves rows past cu_seqlens[-1] unwritten, so the pad tail gets a segment."""
    if isinstance(seq_info, PackedVarlen):
        return seq_info.cu_seqlens, seq_info.max_seqlen
    _, cu_seqlens, max_seqlen = seq_info
    device = cu_seqlens.device
    entry = _PADDED_CU_SEQLENS_CACHE.get(device)
    if (
        entry is not None
        and entry["cu_seqlens"] is cu_seqlens
        and entry["total"] == total_tokens
        and _cache_hit(entry)
    ):
        return entry["result"]

    host = _cached_host_lengths(seq_info[0], cu_seqlens)
    if host is not None:
        padding = total_tokens - sum(host)
    else:
        padding = total_tokens - int(cu_seqlens[-1].item())
    result = (cu_seqlens, max_seqlen)
    if padding > 0:
        # new_full is a fill kernel; torch.tensor(..., device = cuda) is a blocking H2D copy.
        tail = cu_seqlens.new_full((1,), total_tokens)
        result = (torch.cat([cu_seqlens, tail]), max(max_seqlen, padding))
    _PADDED_CU_SEQLENS_CACHE[device] = {
        "cu_seqlens": cu_seqlens,
        "total": total_tokens,
        "result": result,
        "inference": _built_in_inference_mode(),
    }
    return result


def cover_padded_cu_seqlens_qk(
    seq_info: Tuple[torch.Tensor, torch.Tensor, int], total_tokens: int
) -> Tuple[torch.Tensor, int]:
    """[2, N] query / key offsets as separate tensors: Flash rejects one tensor passed as both under compile."""
    cu_seqlens, max_seqlen = cover_padded_cu_seqlens(seq_info, total_tokens)
    entry = (
        None
        if isinstance(seq_info, PackedVarlen)
        else _PADDED_CU_SEQLENS_CACHE.get(seq_info[1].device)
    )
    if entry is None or entry["result"][0] is not cu_seqlens:
        return torch.stack((cu_seqlens, cu_seqlens)), max_seqlen
    pair = entry.get("qk")
    if pair is None:
        pair = torch.stack((cu_seqlens, cu_seqlens))
        mode = _built_in_inference_mode()
        # An inference-mode copy must not reach a later training step through a training entry.
        if mode is False or (mode is True and entry["inference"] is True):
            entry["qk"] = pair
    return pair, max_seqlen


def build_xformers_block_causal_mask(
    seq_info: Optional[Tuple[torch.Tensor, torch.Tensor, int]],
    *,
    sliding_window: Optional[int] = None,
    base_mask: Optional[Any] = None,
    total_tokens: Optional[int] = None,
    is_causal: bool = True,
):
    mask_class = _XFormersBlockMask if is_causal else _XFormersBidirectionalMask
    if mask_class is None:
        return None
    if seq_info is not None:
        seq_lengths, _, _ = seq_info
        device = seq_lengths.device
        params = (sliding_window, total_tokens, is_causal)
        entry = _XFORMERS_BLOCK_MASK_CACHE.get(device)
        if (
            entry is not None
            and entry["seq_lengths"] is seq_lengths
            and entry["params"] == params
            and _cache_hit(entry)
        ):
            return entry["mask"]

        lengths = _cached_host_lengths(seq_lengths)
        if lengths is None:
            lengths_tensor = seq_lengths.to("cpu", torch.int32)
            lengths = tuple(int(x) for x in lengths_tensor.tolist())
        if len(lengths) == 0:
            return None
        lengths = _with_padding_segment(lengths, total_tokens)
        mask = _get_cached_block_mask(lengths, sliding_window, device, is_causal = is_causal)

        _XFORMERS_BLOCK_MASK_CACHE[device] = {
            "seq_lengths": seq_lengths,
            "params": params,
            "mask": mask,
            "inference": _built_in_inference_mode(),
        }
    else:
        mask = base_mask

        if (
            sliding_window is not None
            and sliding_window > 0
            and mask is not None
            and hasattr(mask, "make_local_attention")
        ):
            mask = mask.make_local_attention(window_size = sliding_window)
    return mask


def packed_block_mask(
    length: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    sliding_window: Optional[int] = None,
    is_causal: bool = True,
) -> torch.Tensor:
    """Additive mask: q attends k when k <= q (causal) and q - k < sliding_window (only if length exceeds it)."""
    windowed = sliding_window is not None and sliding_window > 0 and length > sliding_window
    if not is_causal and not windowed:
        return torch.zeros((length, length), dtype = dtype, device = device)
    allowed = torch.ones((length, length), dtype = torch.bool, device = device)
    if is_causal:
        allowed.tril_(0)
    if windowed:
        allowed.triu_(1 - sliding_window)
    block = torch.full((length, length), float("-inf"), dtype = dtype, device = device)
    return block.masked_fill_(allowed, 0.0)


def packed_segment_lengths(
    seq_info: Tuple[torch.Tensor, torch.Tensor, int], total_tokens: Optional[int] = None
) -> Tuple[int, ...]:
    """Segment lengths of a packed row, the pad tail as its own segment; one D2H sync per batch."""
    seq_lengths = seq_info[0]
    entry = _SEGMENT_LENGTHS_CACHE.get(seq_lengths.device)
    if entry is not None and entry[0] is seq_lengths and entry[1] == total_tokens:
        return entry[2]
    lengths = _with_padding_segment(_host_segment_lengths(seq_lengths), total_tokens)
    _SEGMENT_LENGTHS_CACHE[seq_lengths.device] = (seq_lengths, total_tokens, lengths)
    return lengths


def build_sdpa_packed_attention_mask(
    seq_info: Tuple[torch.Tensor, torch.Tensor, int],
    *,
    dtype: torch.dtype,
    device: torch.device,
    sliding_window: Optional[int] = None,
    total_tokens: Optional[int] = None,
    is_causal: bool = True,
) -> torch.Tensor:
    seq_lengths, _, _ = seq_info

    params = (dtype, sliding_window, total_tokens, is_causal)
    entry = _SDPA_MASK_CACHE.get(device)
    if (
        entry is not None
        and entry["seq_lengths"] is seq_lengths
        and entry["params"] == params
        and _cache_hit(entry)
    ):
        return entry["mask"]

    lengths = _with_padding_segment(_host_segment_lengths(seq_lengths), total_tokens)
    total_tokens = sum(lengths)
    mask = torch.full(
        (total_tokens, total_tokens),
        float("-inf"),
        dtype = dtype,
        device = device,
    )
    offset = 0
    for length in lengths:
        if length <= 0:
            continue
        mask[offset : offset + length, offset : offset + length] = packed_block_mask(
            length,
            dtype = dtype,
            device = device,
            sliding_window = sliding_window,
            is_causal = is_causal,
        )
        offset += length

    result = mask.unsqueeze(0).unsqueeze(0)
    _SDPA_MASK_CACHE[device] = {
        "seq_lengths": seq_lengths,
        "params": params,
        "mask": result,
        "inference": _built_in_inference_mode(),
    }
    return result


def _normalize_packed_lengths(seq_lengths: Any, *, device: torch.device) -> Optional[torch.Tensor]:
    if seq_lengths is None:
        return None
    if isinstance(seq_lengths, torch.Tensor):
        lengths = seq_lengths.to(device = device, dtype = torch.int64)
    else:
        lengths = torch.tensor(seq_lengths, device = device, dtype = torch.int64)
    if lengths.ndim != 1:
        lengths = lengths.reshape(-1)
    if lengths.numel() == 0:
        return None
    return lengths


def mask_packed_sequence_boundaries(
    shift_labels: torch.Tensor,
    seq_lengths: Any,
    *,
    ignore_index: int = -100,
) -> bool:
    """Mark final token of every packed sample so CE ignores boundary predictions."""
    lengths = _normalize_packed_lengths(seq_lengths, device = shift_labels.device)
    if lengths is None:
        return False

    flat = shift_labels.reshape(-1)
    total_tokens = flat.shape[0]
    boundary_positions = torch.cumsum(lengths, dim = 0) - 1
    valid = boundary_positions < total_tokens
    if not torch.all(valid):
        boundary_positions = boundary_positions[valid]
    if boundary_positions.numel() == 0:
        return False
    flat[boundary_positions] = ignore_index
    return True


def mask_packed_boundary_labels(
    labels: Optional[torch.Tensor],
    seq_lengths: Any,
    *,
    ignore_index: int = -100,
) -> Optional[torch.Tensor]:
    """Masks packed boundaries in unshifted labels, out-of-place; needs sum(seq_lengths) <= labels.numel()."""
    if labels is None or not isinstance(labels, torch.Tensor):
        return labels
    lengths = _normalize_packed_lengths(seq_lengths, device = labels.device)
    if lengths is None:
        return labels

    total_tokens = labels.numel()
    if total_tokens == 0:
        return labels

    positions = torch.cumsum(lengths, dim = 0)
    positions = torch.where(
        positions < total_tokens,
        positions,
        torch.zeros_like(positions),
    )
    flat = labels.reshape(-1).index_fill(0, positions, ignore_index)
    return flat.view(labels.shape)


def clear_packed_caches():
    _XFORMERS_MASK_CACHE.clear()
    _PACKED_INFO_CACHE.clear()
    _PACKED_HOST_LENGTHS_CACHE.clear()
    _SDPA_MASK_CACHE.clear()
    _SEGMENT_LENGTHS_CACHE.clear()
    _XFORMERS_BLOCK_MASK_CACHE.clear()
    _PADDED_CU_SEQLENS_CACHE.clear()


__all__ = [
    "configure_sample_packing",
    "configure_padding_free",
    "enable_sample_packing",
    "enable_padding_free_metadata",
    "move_xformers_attention_bias",
    "mark_allow_overlength",
    "get_packed_info_from_kwargs",
    "build_xformers_block_causal_mask",
    "build_sdpa_packed_attention_mask",
    "cover_padded_cu_seqlens",
    "mask_packed_sequence_boundaries",
    "mask_packed_boundary_labels",
    "clear_packed_caches",
    "packing_boundary_blocker",
    "packs_rows_per_document",
    "relayout_groups",
    "per_document_packing_blocker",
    "splits_rows_per_document",
    "set_relayout_min_rows",
]
