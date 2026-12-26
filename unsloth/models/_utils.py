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

from .._version import __version__

__all__ = [
    "SUPPORTS_BFLOAT16",
    "config_return_dict",
    "is_bfloat16_supported",
    "_requested_float32",
    "_mark_requested_float32",
    "_mark_forced_float32",
    "_mark_bfloat16_mixed_precision",
    "_drop_float16_overflowing_attention_dropout",
    "_mark_full_finetuning",
    "_is_full_finetuning",
    "_mark_new_model_path",
    "_is_new_model_path",
    "is_vLLM_available",
    "prepare_model_for_kbit_training",
    "xformers",
    "xformers_attention",
    "xformers_version",
    "__version__",
    "importlib_version",
    "HAS_FLASH_ATTENTION",
    "HAS_FLASH_ATTENTION_SOFTCAPPING",
    "USE_MODELSCOPE",
    "platform_system",
    "patch_tokenizer",
    "patch_harmony_tool_call_eos",
    "patch_harmony_tool_call_eos_vllm",
    "get_statistics",
    "Unsloth_Offloaded_Gradient_Checkpointer",
    "map_through_disk",
    "offload_to_disk",
    "offload_input_embeddings",
    "offload_output_embeddings",
    "unsloth_offloaded_gradient_checkpoint",
    "torch_compile_options",
    "patch_linear_scaling",
    "patch_llama_rope_scaling",
    "create_boolean_mask",
    "torch_amp_custom_fwd",
    "torch_amp_custom_bwd",
    "patch_gradient_accumulation_fix",
    "apply_accepts_loss_kwargs_fix",
    "patch_compiling_bitsandbytes",
    "patch_regional_compilation",
    "patch_layernorm",
    "patch_torch_compile",
    "patch_model_and_tokenizer",
    "patch_unsloth_gradient_checkpointing",
    "unpatch_unsloth_gradient_checkpointing",
    "patch_gradient_checkpointing",
    "unpatch_gradient_checkpointing",
    "HAS_CUT_CROSS_ENTROPY",
    "EMPTY_LOGITS",
    "fused_linear_cross_entropy",
    "unsloth_fused_ce_loss",
    "patch_unsloth_smart_gradient_checkpointing",
    "unpatch_unsloth_smart_gradient_checkpointing",
    "apply_unsloth_gradient_checkpointing",
    "_unsloth_install_pretrain_detector",
    "_unsloth_reset_stray_compile_cache",
    "UnsupportedBf16PlacementError",
    "patch_compiled_autograd",
    "process_vision_info",
    "unsloth_compile_transformers",
    "resolve_model_class",
    "resolve_attention_implementation",
    "fall_back_from_flash_attention_on_pre_ampere",
    "check_mixed_gpu_placement",
    "resolve_encoder_attention_implementation",
    "_set_attn_impl",
    "set_task_config_attr",
    "patch_fast_lora",
    "validate_loftq_config",
    "validate_init_lora_weights",
    "validate_init_target_parameters",
    "reject_alora",
    "RESIDUAL_INIT_LORA_WEIGHTS",
    "snapshot_residual_lora_init",
    "lora_relative_to_original_base",
    "lora_saved_relative_to_original_base",
    "freeze_peft_variant_weights",
    "RaiseUninitialized",
    "fast_inference_setup",
    "patch_peft_fast_inference",
    "save_lora_adapter",
    "error_out_no_vllm",
    "dequantize_module_weight",
    "patch_hf_quantizer",
    "verify_fp8_support_if_applicable",
    "_get_inference_mode_context_manager",
    "hf_login",
    "maybe_prefetch_hf_snapshot",
    "gguf_dequantize_kwargs",
    "gguf_drop_bitsandbytes",
    "resolve_vllm_model_path",
    "is_moe_model",
    "install_block_swap",
    "offload_embedding_if_tight",
    "embedding_tight_at_load",
    "usable_cuda_bytes",
    "skip_checkpointing",
    "refuse_block_swap_load",
    "legacy_offload_layers",
    "prefetch_depth_arg",
    "auto_plan_depth",
    "block_swap_load_device",
    "begin_block_swap_load",
    "finish_block_swap_load",
    "planned_prefetch_depth",
    "trim_config_for_block_swap",
    "attach_offload_layers",
    "mark_auto_offload_for_ddp",
    "remember_offload_max_memory",
    "skip_swapped_checkpoint_keys",
    "get_moe_target_parameters",
    "get_moe_target_modules",
    "add_moe_target_modules",
    "get_moe_expert_submodule_leaves",
    "moe_expert_submodule_regex",
    "widen_target_regex_to_expert_submodules",
    "native_expert_only_regex",
    "warn_if_zoo_cannot_merge_moe_experts",
    "_select_moe_detection_targets",
    "EMBEDDING_MODULES",
    "_embedding_leaf",
    "_embedding_leaves",
    "_model_ties_embeddings",
    "_effective_weight_tying",
    "_embedding_name_is_unambiguous",
    "_redirect_embedding_targets",
    "_raise_if_no_lora_targets_left",
    "_resolve_ensure_weight_tying",
    "_vllm_unmovable_embedding_modules",
    "_drop_tied_output_module",
    "_cover_untied_new_token_rows",
    "_raise_if_fast_inference_modules_to_save",
    "make_fast_generate_wrapper",
    "_mark_unsloth_disable_data_parallel",
    "_patch_transformers_trainer_data_parallel",
    "patch_flex_attention_kernel_options",
]


import torch
from typing import Union, Optional, List, Any, Callable, Dict, Tuple, Iterator
from platform import system as platform_system

platform_system = platform_system()
import numpy as np
import ast
import contextlib
import copy
import re
from dataclasses import dataclass, field
import functools
import weakref
import threading
import textwrap
import time
import uuid
import logging
import warnings, subprocess, inspect, psutil, os, math
import contextvars
import types
import collections.abc
from unsloth_zoo.utils import Version, get_quant_type
from importlib.metadata import version as importlib_version
from ..device_type import (
    is_hip,
    get_device_type,
    DEVICE_TYPE,
    DEVICE_TYPE_TORCH,
    DEVICE_COUNT,
    ALLOW_PREQUANTIZED_MODELS,
    apply_gfx101x_triton_workaround,
    apply_pre_volta_compile_workaround,
    arch_breaks_compile,
    arch_lacks_bf16,
    cuda_bf16_capability,
    distributed_launch,
    gfx101x_triton_workaround_applied,
    xpu_supports_native_bf16,
    zoo_shares_xpu_bf16,
)
from ..import_fixes import (
    UNSLOTH_ENABLE_LOGGING,
    require_torchao,
    stale_kernel_hint,
    torchao_install_hint,
)
from unsloth_zoo.log import logger
from unsloth_zoo.tokenizer_utils import (
    patch_tokenizer as _patch_tokenizer,
)
from unsloth_zoo.rl_environments import (
    check_python_modules,
    create_locked_down_function,
    execute_with_time_limit,
    Benchmarker,
)
from unsloth_zoo.patching_utils import (
    patch_compiling_bitsandbytes,
    patch_layernorm,
    patch_torch_compile,
    patch_model_and_tokenizer,
    patch_compiled_autograd,
)
from ._uma_safetensors import is_integrated_unified_memory_gpu
from ..rocm_build import is_rocm_torch

try:
    from unsloth_zoo.block_swap import BlockSwap, find_decoder_layers
except ImportError:  # unsloth_zoo predates block_swap
    BlockSwap = find_decoder_layers = None
try:
    from unsloth_zoo.block_swap import build_host_layers
except ImportError:  # unsloth_zoo predates loading straight to host
    build_host_layers = None
try:
    from unsloth_zoo.block_swap import load_layers_to_host
except ImportError:  # unsloth_zoo predates loading any architecture straight to host
    load_layers_to_host = None
try:
    from unsloth_zoo.block_swap import auto_swap_indices, estimate_training_reserve_bytes
except ImportError:  # unsloth_zoo predates offload_layers = "auto"
    auto_swap_indices = estimate_training_reserve_bytes = None
try:
    from unsloth_zoo.block_swap import lora_param_count
except ImportError:
    lora_param_count = None
try:
    from unsloth_zoo.block_swap import training_step_bytes
except ImportError:  # unsloth_zoo predates growing an "auto" plan for the trainer's batch
    training_step_bytes = None
try:
    from unsloth_zoo.block_swap import host_offload_budget_bytes
except ImportError:
    host_offload_budget_bytes = None
try:
    from unsloth_zoo.block_swap import _swappable as _block_swap_swappable
except ImportError:
    _block_swap_swappable = None
try:
    from unsloth_zoo.block_swap_disk import disk_tier_reason
except ImportError:
    disk_tier_reason = None
from unsloth_zoo.gradient_checkpointing import (
    Unsloth_Offloaded_Gradient_Checkpointer,
    unsloth_offloaded_gradient_checkpoint,
    patch_unsloth_gradient_checkpointing,
    unpatch_unsloth_gradient_checkpointing,
    Unsloth_Gradient_Checkpointer,
    unsloth_gradient_checkpoint,
    patch_gradient_checkpointing,
    unpatch_gradient_checkpointing,
    patch_unsloth_smart_gradient_checkpointing,
    unpatch_unsloth_smart_gradient_checkpointing,
)
from unsloth_zoo.loss_utils import (
    HAS_CUT_CROSS_ENTROPY,
    fused_linear_cross_entropy,
    _unsloth_get_batch_samples,
    unsloth_fused_ce_loss,
)
from unsloth_zoo.vision_utils import (
    process_vision_info,
)
from unsloth_zoo.compiler import (
    get_transformers_model_type,
    unsloth_compile_transformers as _unsloth_compile_transformers,
)
from unsloth_zoo.training_utils import (
    prepare_model_for_training,
)


def _set_generate_param(
    kwargs,
    name,
    value,
    overwrite = True,
    force = False,
):
    # transformers 5 warns on a GenerationConfig field passed beside generation_config (TRL rollouts): set ours on
    # a copy (TRL reuses the config). A caller's own kwarg stays a kwarg unless force: the model-default merge would
    # refill a default-valued one (None, False) on the config. overwrite = False keeps the config's value.
    config = kwargs.get("generation_config")
    if config is None:
        kwargs[name] = value
        return
    if name in kwargs:
        if not force:
            return
        kwargs.pop(name)
    config = kwargs["generation_config"] = copy.copy(config)
    if overwrite or getattr(config, name, None) is None:
        setattr(config, name, value)


def _iter_wrapped_models(model):
    seen = set()
    current = model
    while current is not None and id(current) not in seen:
        yield current
        seen.add(id(current))
        next_model = getattr(current, "model", None)
        if next_model is None:
            next_model = getattr(current, "base_model", None)
        if next_model is None:
            next_model = getattr(current, "module", None)
        current = next_model


def _patch_transformers_trainer_data_parallel():
    try:
        from transformers.trainer import Trainer
    except (ImportError, ModuleNotFoundError):
        return False

    _patch_trainer_init_data_parallel(Trainer)
    original_wrap_model = getattr(Trainer, "_wrap_model", None)
    if original_wrap_model is None:
        return False
    if getattr(original_wrap_model, "_unsloth_data_parallel_patched", False):
        return True
    try:
        supports_dataloader = "dataloader" in inspect.signature(original_wrap_model).parameters
    except (TypeError, ValueError):
        supports_dataloader = True

    def _call_original_wrap_model(self, model, wrap_args, wrap_kwargs):
        if supports_dataloader:
            return original_wrap_model(self, model, *wrap_args, **wrap_kwargs)

        if "dataloader" in wrap_kwargs:
            wrap_kwargs = {k: v for k, v in wrap_kwargs.items() if k != "dataloader"}
        return original_wrap_model(self, model, *wrap_args, **wrap_kwargs)

    @functools.wraps(original_wrap_model)
    def _unsloth_wrap_model(self, model, *wrap_args, **wrap_kwargs):
        args = getattr(self, "args", None)
        disable_data_parallel = getattr(model, "_unsloth_disable_data_parallel", False)
        is_real_8bit = getattr(model, "is_loaded_in_8bit", False)
        if (
            args is None
            or not disable_data_parallel
            or is_real_8bit
            or getattr(args, "n_gpu", 0) <= 1
        ):
            return _call_original_wrap_model(self, model, wrap_args, wrap_kwargs)

        had_n_gpu = hasattr(args, "_n_gpu")
        old_n_gpu = getattr(args, "_n_gpu", None)
        args._n_gpu = 1
        try:
            return _call_original_wrap_model(self, model, wrap_args, wrap_kwargs)
        finally:
            if had_n_gpu:
                args._n_gpu = old_n_gpu
            else:
                try:
                    delattr(args, "_n_gpu")
                except AttributeError:
                    pass

    _unsloth_wrap_model._unsloth_data_parallel_patched = True
    _unsloth_wrap_model._unsloth_original_wrap_model = original_wrap_model
    Trainer._wrap_model = _unsloth_wrap_model
    return True


def _keep_unsloth_models_off_data_parallel(model, args):
    """`args._n_gpu = 1` for a marked Unsloth model, as the TRL trainers do; True if changed.
    Before Trainer.__init__: it sizes the batch from n_gpu, too early for `_wrap_model`."""
    try:
        if args is None or model is None or not hasattr(model, "modules"):
            return False
        if getattr(args, "n_gpu", 1) <= 1 or getattr(model, "is_loaded_in_8bit", False):
            return False
        from transformers.training_args import ParallelMode

        if getattr(args, "parallel_mode", None) != ParallelMode.NOT_DISTRIBUTED:
            return False
        if not any(
            getattr(module, "_unsloth_disable_data_parallel", False) for module in model.modules()
        ):
            return False
        args._n_gpu = 1
        return True
    except Exception:
        return False


def _patch_trainer_init_data_parallel(Trainer):
    # Every marked path, not only the ones that call patch_gradient_accumulation_fix (fast encoders).
    if getattr(Trainer, "_unsloth_data_parallel_init_patched", False):
        return
    original_init = Trainer.__init__

    @functools.wraps(original_init)
    def _unsloth_data_parallel_init(self, *args, **kwargs):
        model = kwargs.get("model", args[0] if len(args) > 0 else None)
        training_args = kwargs.get("args", args[1] if len(args) > 1 else None)
        _keep_unsloth_models_off_data_parallel(model, training_args)
        original_init(self, *args, **kwargs)
        # Args the Trainer built itself; refresh the batch size it cached.
        if _keep_unsloth_models_off_data_parallel(
            getattr(self, "model", None), getattr(self, "args", None)
        ):
            self._train_batch_size = self.args.train_batch_size

    Trainer.__init__ = _unsloth_data_parallel_init
    Trainer._unsloth_data_parallel_init_patched = True


def _mark_unsloth_disable_data_parallel(model, disable = True):
    if disable:
        _patch_transformers_trainer_data_parallel()
    for module in _iter_wrapped_models(model):
        setattr(module, "_unsloth_disable_data_parallel", bool(disable))
    return model


from unsloth_zoo.temporary_patches import (
    TEMPORARY_PATCHES,
)


def _unsloth_install_pretrain_detector(model):
    """Attach a one-shot forward pre-hook recording whether a forward ran before trainer.train(), so prepare_for_training_mode can drop a torch.compile graph cache poisoned by a stray manual forward/backward. Idempotent; no-op if the model cannot take hooks."""
    if model is None or not hasattr(model, "register_forward_pre_hook"):
        return model
    marker = getattr(model, "_unsloth_pretrain_marker", None)
    if isinstance(marker, dict):
        # A live hook is already recording: keep it and do NOT clear seen, since a grad-enabled probe may already have flagged the poisoned cache and a re-entrant get_peft_model / patch_peft_model call must not erase that before train() resets it.
        if "hook" in marker:
            return model
        marker["seen"] = False
    else:
        marker = {"seen": False}
        try:
            model._unsloth_pretrain_marker = marker
        except Exception:
            return model

    def _mark(_module, _inp):
        # Only a grad-enabled forward poisons the AOTAutograd backward-graph cache; a no-grad probe builds no backward graph, so treat it as clean.
        if torch.is_grad_enabled():
            marker["seen"] = True

    try:
        marker["hook"] = model.register_forward_pre_hook(_mark)
    except Exception:
        pass
    return model


def _unsloth_dataset_column_names(dataset):
    columns = getattr(dataset, "column_names", None)
    if columns is not None:
        return columns
    try:
        row = dataset[0] if isinstance(dataset, (list, tuple)) else next(iter(dataset))
    except (IndexError, StopIteration):
        return []
    return list(row.keys()) if hasattr(row, "keys") else []


def _unsloth_non_blocking_batches(self):
    """Copy pinned batches with non_blocking=True; accelerate's blocking .to() syncs once per batch
    tensor. Stream-ordered, so numerics are unchanged. UNSLOTH_NON_BLOCKING_BATCHES=0 opts out."""
    import os

    if os.environ.get("UNSLOTH_NON_BLOCKING_BATCHES", "1") == "0":
        return False
    args = getattr(self, "args", None)
    accelerator = getattr(self, "accelerator", None)
    config = getattr(accelerator, "dataloader_config", None)
    if args is None or config is None or not hasattr(config, "non_blocking"):
        return False
    if not getattr(args, "dataloader_pin_memory", False) or config.non_blocking:
        return False
    try:
        if accelerator.device.type != "cuda":
            return False
    except Exception:
        return False
    config.non_blocking = True
    return True


_DATA_PROGRESS_NAME = "UnslothDataProgress"
_DATA_PROGRESS_CLASS = None
# id(trainer.args) -> weakref(trainer): a rebuilt callback gets no ctor args; a ref on args breaks pickling.
_DATA_PROGRESS_TRAINERS = {}


def _updates_per_epoch(
    args,
    trainer = None,
    dataloader = None,
):
    try:
        n = len(dataloader)
    except Exception:
        return None
    if not n:
        return None
    get_sp = getattr(trainer, "get_sp_size", None)
    if callable(get_sp):
        try:
            n *= max(1, int(get_sp()))
        except Exception:
            pass
    accumulation = int(args.gradient_accumulation_steps)
    return max(n // accumulation + int(n % accumulation > 0), 1)


def _batch_layout(
    args,
    trainer = None,
    dataloader = None,
):
    """Samples per optimizer step from the Trainer's total: effective batch, data-parallel ranks only."""
    try:
        per_device = int(getattr(trainer, "_train_batch_size", None) or args.train_batch_size)
        accumulation = int(args.gradient_accumulation_steps)
        total = None
        get_total = getattr(trainer, "get_total_train_batch_size", None)
        if callable(get_total):
            try:
                total = int(get_total(args))
            except Exception:
                total = None
        if not total:
            total = per_device * accumulation * max(1, int(args.world_size))
        # split_batches: ranks share one batch, so the step size does not grow with world size.
        split = getattr(getattr(trainer, "accelerator", None), "split_batches", None)
        if split is None:
            split = getattr(getattr(args, "accelerator_config", None), "split_batches", False)
        if split is True:
            total = per_device * accumulation
        return {
            "rows_per_step": total,
            "per_device_train_batch_size": per_device,
            "gradient_accumulation_steps": accumulation,
            "data_parallel_size": max(1, total // max(1, per_device * accumulation)),
            "updates_per_epoch": _updates_per_epoch(args, trainer, dataloader),
        }
    except Exception:
        return None


def _data_progress_callback():
    global _DATA_PROGRESS_CLASS
    if _DATA_PROGRESS_CLASS is not None:
        return _DATA_PROGRESS_CLASS
    from transformers import TrainerCallback
    from transformers.trainer_callback import ExportableState

    class UnslothDataProgress(TrainerCallback, ExportableState):
        def __init__(self):
            self.layout = None
            self.last_warning = None

        def on_train_begin(self, args, state, control, **kwargs):
            # Runs after the checkpoint's TrainerState is restored and the effective batch is set.
            callbacks = getattr(state, "stateful_callbacks", None)
            saved = callbacks.get(_DATA_PROGRESS_NAME) if isinstance(callbacks, dict) else None
            if isinstance(saved, list):
                saved = saved[0] if saved else None
            saved = (saved or {}).get("attributes") if isinstance(saved, dict) else None
            ref = _DATA_PROGRESS_TRAINERS.get(id(args))
            trainer = ref() if ref is not None else None
            if trainer is not None and getattr(trainer, "args", None) is not args:
                trainer = None
            self.layout = _batch_layout(args, trainer, kwargs.get("train_dataloader"))
            self.last_warning = None
            if state.global_step and not getattr(args, "ignore_data_skip", False):
                self.last_warning = _resume_data_skip_mismatch(
                    (saved or {}).get("layout"), self.layout, state.global_step
                )
                if self.last_warning is not None:
                    logger.warning(self.last_warning)
            # A checkpoint from before this callback has no entry, and the Trainer's save indexes it.
            if isinstance(callbacks, dict):
                callbacks.setdefault(_DATA_PROGRESS_NAME, self.state())

        def state(self):
            return {"args": {}, "attributes": {"layout": self.layout}}

    UnslothDataProgress.__qualname__ = _DATA_PROGRESS_NAME
    _DATA_PROGRESS_CLASS = UnslothDataProgress
    return UnslothDataProgress


def _data_position(layout, global_step):
    rows, per_epoch = layout.get("rows_per_step"), layout.get("updates_per_epoch")
    if per_epoch:
        return global_step // per_epoch, (global_step % per_epoch) * rows
    return 0, global_step * rows


def _resume_data_skip_mismatch(saved, current, global_step):
    if not isinstance(saved, dict) or not isinstance(current, dict) or not global_step:
        return None
    old, new = saved.get("rows_per_step"), current.get("rows_per_step")
    if not old or not new:
        return None
    (old_epoch, old_at), (new_epoch, new_at) = (
        _data_position(saved, global_step),
        _data_position(current, global_step),
    )
    if (old_epoch, old_at) == (new_epoch, new_at):
        return None

    def split(layout):
        return (
            f"per-device {layout.get('per_device_train_batch_size')} x accumulation "
            f"{layout.get('gradient_accumulation_steps')} x {layout.get('data_parallel_size')} "
            "data-parallel processes"
        )

    if old_epoch == new_epoch:
        what = "skips" if new_at > old_at else "replays"
        effect = (
            f"this resume {what} {abs(new_at - old_at)} samples (it starts at sample {new_at} of "
            f"epoch {new_epoch + 1}, the checkpoint stopped at sample {old_at})"
        )
    else:
        effect = (
            f"this resume starts at sample {new_at} of epoch {new_epoch + 1}, but the checkpoint "
            f"stopped at sample {old_at} of epoch {old_epoch + 1}"
        )
    if old == new:
        return (
            f"Unsloth: resuming at step {global_step} with {saved.get('updates_per_epoch')} "
            f"optimizer steps per epoch in the checkpoint but {current.get('updates_per_epoch')} now "
            f"({split(current)}; the dataset size or dataloader_drop_last changed), so {effect}."
        )
    return (
        f"Unsloth: resuming at step {global_step} with {new} samples per optimizer step "
        f"({split(current)}), but the checkpoint was trained with {old} ({split(saved)}). "
        f"The data skip counts optimizer steps, so {effect}. Keep per-device batch size x "
        f"gradient accumulation x data-parallel processes at {old} to resume on the exact next "
        "sample."
    )


def _unsloth_resume_data_guard(self, resume_from_checkpoint = None):
    import weakref

    callbacks = getattr(getattr(self, "callback_handler", None), "callbacks", None)
    if callbacks is None:
        return None
    args = getattr(self, "args", None)
    if args is not None:
        for key in [k for k, ref in _DATA_PROGRESS_TRAINERS.items() if ref() is None]:
            _DATA_PROGRESS_TRAINERS.pop(key, None)
        _DATA_PROGRESS_TRAINERS[id(args)] = weakref.ref(self)
    for cb in callbacks:
        if type(cb).__name__ == _DATA_PROGRESS_NAME:
            return cb
    cb = _data_progress_callback()()
    self.add_callback(cb)
    return cb


def _unsloth_reset_stray_compile_cache(self):
    # A manual forward/backward under torch.compile BEFORE trainer.train() caches a forward plus AOTAutograd backward graph in a one-off context, and reusing it poisons training with NaN/zero gradients, so drop the cache. Module-level, so the SFT auto-packing wrapper and the plain-Trainer loop can run it too.
    import os

    model = getattr(self, "model", None)
    if model is None:
        return
    # The model may have moved (.to(), Trainer placement) since the load-time check.
    _unsloth_check_live_placement(self)
    # The detector hook can sit on any wrapper in the chain, and the probe may have run on a different one than self.model, so walk the chain.
    markers = []
    seen = False
    _curr = model
    _visited = set()
    while _curr is not None and id(_curr) not in _visited:
        _visited.add(id(_curr))
        _m = getattr(_curr, "_unsloth_pretrain_marker", None)
        if isinstance(_m, dict):
            markers.append(_m)
            if _m.get("seen"):
                seen = True
        # Follow the wrapper chain: Unsloth/HF (.model), PEFT (.base_model), DDP/FSDP (.module).
        _nxt = getattr(_curr, "model", None)
        if _nxt is None:
            _nxt = getattr(_curr, "base_model", None)
        if _nxt is None:
            _nxt = getattr(_curr, "module", None)
        _curr = _nxt
    if seen and os.environ.get("UNSLOTH_COMPILE_DISABLE", "0") != "1":
        try:
            import torch._dynamo as _dynamo
            _dynamo.reset()
        except Exception:
            pass
        try:
            from unsloth_zoo.gradient_checkpointing import (
                reset_unsloth_gradient_checkpointing_buffers,
            )
            reset_unsloth_gradient_checkpointing_buffers()
        except Exception:
            pass
        try:
            model.zero_grad(set_to_none = True)
        except Exception:
            pass
        import warnings

        warnings.warn(
            "Unsloth: detected a manual forward/backward run before trainer.train(); "
            "reset the torch.compile graph cache it poisoned so training starts clean. "
            "To avoid this, run any pre-train probe under `with torch.no_grad():`."
        )
    for _m in markers:
        hook = _m.pop("hook", None)
        if hook is not None:
            try:
                hook.remove()
            except Exception:
                pass
        _m["seen"] = False


def _smart_gradient_checkpointing_patched():
    return (
        getattr(torch.utils.checkpoint.CheckpointFunction, "__name__", "")
        == "UnslothCheckpointFunction"
    )


def apply_unsloth_gradient_checkpointing(use_gradient_checkpointing, max_seq_length, dtype):
    """Apply gradient checkpointing with smart heuristics, returning the effective ``use_gradient_checkpointing`` (which may change from "unsloth" to True). Below seq 512 the "unsloth" offloading overhead is not worth it and standard gc is faster. Smart offloading is a process-wide patch, so unpatching affects every loaded model."""
    if use_gradient_checkpointing == "unsloth":
        # Offloading is not worth it below ~512; standard gc is faster (crossover ~384-512).
        if max_seq_length < 512:
            # Keep an earlier model's offloading; returning True would make later steps unpatch it.
            if _smart_gradient_checkpointing_patched():
                return "unsloth"
            unpatch_unsloth_smart_gradient_checkpointing()
            return True
        else:
            patch_unsloth_smart_gradient_checkpointing(dtype = dtype)
            return "unsloth"
    elif use_gradient_checkpointing in (True, False):
        if _smart_gradient_checkpointing_patched():
            print(
                f"Unsloth: use_gradient_checkpointing = {use_gradient_checkpointing} turns off smart "
                'offloading for every model in this process, including ones loaded with "unsloth" earlier.'
            )
        unpatch_unsloth_smart_gradient_checkpointing()
        return use_gradient_checkpointing
    return use_gradient_checkpointing


# Models that break with flex_attention as the global attention implementation: GPT-OSS inference (wrong decode outputs), Mllama (BlockMask Q_LEN != KV_LEN on decode), NemotronH (hybrid Mamba-2), Gemma3N (timm vision wrappers), ModernBERT (CUDA illegal access on B200).
_FLEX_EXCLUDED_MODELS = ("gpt_oss", "mllama", "nemotron_h", "modernbert")
_FLEX_PREFERRED_MODELS = ("gemma3", "gemma3_text", "shieldgemma2")
# Interface-based but leave _supports_flex_attn unset; verified to train under flex.
_FLEX_EXPLICIT_OPT_IN_MODELS = ("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text")
_SDPA_EXCLUDED_MODELS = ("gpt_oss", "deepseek_v4")
# The loader forces supports_sdpa=False for these, whose bundled SDPA modules are wrong; kept here so _is_sdpa_excluded can honor them without a loader -> _utils cycle. Matched as substrings of a comma-joined string, so "gemma3," matches gemma3 but not gemma3n.
DISABLE_SDPA_MODEL_NAMES = [
    "gemma3,",
    "gemma3_text",  # Gemma3TextModel (EmbeddingGemma) - substring match, keep underscore
    "gpt_oss",
]
_FLASH_EXCLUDED_MODELS = ("gpt_oss", "deepseek_v4", "mllama")
# deepseek_v4 crashes under sdpa/flash, so it is forced to eager and excluded above; mllama cross attention lacks is_causal
_EAGER_ONLY_PREFIXES = ("gemma3n", "deepseek_v4")
_FLASH_ATTENTION_MAX_HEAD_DIM = 256
_FLASH_ATTENTION_DISABLED_WARNED = set()


def _is_flex_excluded(model_type):
    return model_type in _FLEX_EXCLUDED_MODELS


def _is_sdpa_disabled_by_name(model_type):
    # Mirror the loader's DISABLE_SDPA_MODEL_NAMES check, which joins model_types with a trailing comma, so a single model_type matches identically.
    model_types_all = model_type.lower() + ","
    return any(name.lower() in model_types_all for name in DISABLE_SDPA_MODEL_NAMES)


def _is_sdpa_excluded(model_type):
    # SDPA is known-broken for these, so an explicit sdpa request must not re-enable it. Two sources: _SDPA_EXCLUDED_MODELS (resolver) and DISABLE_SDPA_MODEL_NAMES (loader).
    lowered = model_type.lower()
    return lowered in _SDPA_EXCLUDED_MODELS or _is_sdpa_disabled_by_name(lowered)


def _is_flash_excluded(model_type):
    return model_type in _FLASH_EXCLUDED_MODELS


def _config_prefers_flex_attention(config):
    return any(
        _config_get(attention_config, "model_type", "").lower() in _FLEX_PREFERRED_MODELS
        for attention_config in _iter_attention_configs(config)
    )


def _is_eager_only(model_type):
    return any(model_type.startswith(p) for p in _EAGER_ONLY_PREFIXES)


def attention_used_in_training(model_type, attn_implementation):
    """Attention a model resolved to "eager" really runs in training (memory estimates); other names pass through."""
    if attn_implementation != "eager":
        return attn_implementation
    if (
        model_type == "gpt_oss"
        and os.environ.get("UNSLOTH_ENABLE_FLEX_ATTENTION", "1") != "0"
        and os.environ.get("UNSLOTH_COMPILE_DISABLE", "0") not in ("1", "partial")
    ):
        return "flex_attention"
    if model_type in _FLEX_PREFERRED_MODELS:
        return "sdpa"
    return attn_implementation


# Ampere. Below it the flex HOP runs its eager sdpa_dense fallback, whose backward casts softmax_scores but not grad_out; such a card also forces fp16, so a Half query meets a Float grad and the matmul is refused.
_FLEX_ATTENTION_MIN_CAPABILITY = (8, 0)


_TRITON_RUNS_ON_DEVICE = {}


def _is_hip_build():
    return bool(
        getattr(torch.version, "hip", None)
        or "rocm" in str(getattr(torch, "__version__", "")).lower()
    )


def _triton_probe(index):
    # Module-level kernel: Triton < 3.4 cannot see a function-local `tl` (NameError, FlexAttention off).
    from ._triton_probe_kernel import _add_one

    x = torch.zeros(16, device = f"cuda:{index}", dtype = torch.float32)
    with torch.cuda.device(index):
        _add_one[(1,)](x, 16, BLOCK = 16)
    torch.cuda.synchronize(index)
    return bool((x == 1).all().item())


def triton_runs_on_device(index = 0):
    """False when this Triton build cannot build or run a kernel on ROCm card ``index``.

    Triton 3.9 rejects every gfx10xx target (``unsupported target`` -> ``PassManager::run failed``),
    while ROCm Triton 3.5 builds them, so the answer is the toolchain's, not an arch list.
    NVIDIA, CPU and a missing Triton keep True: nothing to take away there.
    """
    if not _is_hip_build():
        return True
    if index not in _TRITON_RUNS_ON_DEVICE:
        try:
            import triton  # noqa: F401
        except Exception:
            return True
        try:
            ok = _triton_probe(index)
        except Exception as error:
            oom = getattr(torch, "OutOfMemoryError", None)
            if (isinstance(oom, type) and isinstance(error, oom)) or "out of memory" in str(
                error
            ).lower():
                # A full card says nothing about the toolchain: no Triton for this call, probe again next time.
                return False
            ok = False
            logger.info(
                f"Unsloth: Triton cannot run on ROCm device {index} ({type(error).__name__}: "
                f"{(str(error).strip().splitlines() or [''])[-1]}); its Triton kernels are skipped."
            )
        _TRITON_RUNS_ON_DEVICE[index] = ok
    return _TRITON_RUNS_ON_DEVICE[index]


def _flex_attention_gpu_is_supported():
    """False for NVIDIA cards below Ampere and ROCm cards this Triton cannot build for. XPU, MPS, CPU and an unreadable device are left alone, so this can only ever remove a path that was already broken."""
    try:
        if _is_hip_build():
            # Current card only: probing the others would open a HIP context on every visible GPU.
            return not torch.cuda.device_count() or triton_runs_on_device(
                torch.cuda.current_device()
            )
        if not torch.cuda.is_available():
            return True
        return all(
            torch.cuda.get_device_capability(index) >= _FLEX_ATTENTION_MIN_CAPABILITY
            for index in range(torch.cuda.device_count())
        )
    except Exception:
        return True


# head_dim above 128 with a mask drops torch 2.13 and older SDPA to a slow sm80 kernel (~8.8x); FA2, FA3, FA4 ruled out
_SDPA_FLASH_MAX_HEAD_DIM = 128
_FLEX_LARGE_HEAD_DIM_ENV_VAR = "UNSLOTH_FLEX_ATTENTION_FOR_LARGE_HEAD_DIM"
# gemma2 measured slower under flex. gemma4 shares one _attn_implementation across all layers, so
# flex would also pull its 25 sliding layers off unsloth_zoo's faster gemma4_flash_sliding router,
# which is registered under "sdpa".
_FLEX_LARGE_HEAD_DIM_EXCLUDED_MODELS = (
    "gemma2",
    "gemma4",
    "gemma4_text",
    "gemma4_unified",
    "gemma4_unified_text",
)
# Interface dispatch, and a BlockMask from create_causal_mask rather than a hand-built 4D mask.
_FLEX_INTERFACE_MARKERS = ("ALL_ATTENTION_FUNCTIONS", "create_causal_mask")
_FLEX_SUPPORT_FORCED = set()
_ATTN_IMPL_MAPPING_SUPPORTED = []


def _text_attention_configs(config):
    """The decoder's attention sub-configs. A VLM vision tower is excluded: small head dim, and
    per-image lengths would recompile flex per shape."""
    text_config = None
    getter = getattr(config, "get_text_config", None)
    if callable(getter):
        try:
            text_config = getter()
        except Exception:
            text_config = None
    if text_config is None:
        text_config = _config_get(config, "text_config", None)
    if text_config is None:
        text_config = config
    return list(_iter_attention_configs(text_config))


def _text_attention_head_dim(config):
    head_dims = []
    for attention_config in _text_attention_configs(config):
        head_dims.extend(_collect_attention_head_dims(attention_config))
    return max(head_dims) if len(head_dims) != 0 else None


# torch 2.14 cuDNN handles masked head_dim 256 on sm100 as fast as flex (Blackwell only).
_CUDNN_LARGE_HEAD_DIM_TORCH_VERSION = "2.14"
_CUDNN_LARGE_HEAD_DIM_MIN_CAPABILITY = (10, 0)


def _sdpa_reaches_cudnn_at_head_dim_256():
    """True when plain SDPA already dispatches cuDNN for a MASKED head_dim 256 on this box.

    False under fix_cudnn_sdpa_d256_masked_backward: it moves that training onto the efficient
    kernel, where flex is faster again.
    """
    try:
        if Version(torch.__version__.split("+")[0]) < Version(_CUDNN_LARGE_HEAD_DIM_TORCH_VERSION):
            return False
        if getattr(torch.version, "hip", None):
            return False
        if not torch.cuda.is_available():
            return False
        if getattr(
            torch.nn.functional.scaled_dot_product_attention,
            "_unsloth_avoids_cudnn_d256_masked_backward",
            False,
        ):
            return False
        return all(
            torch.cuda.get_device_capability(index) >= _CUDNN_LARGE_HEAD_DIM_MIN_CAPABILITY
            for index in range(torch.cuda.device_count())
        )
    except Exception:
        return False


# Inductor's flex template needs ~148 KiB smem at head_dim 256; smaller cards fall back to slow eager.
_FLEX_LARGE_HEAD_DIM_MIN_SHARED_MEMORY = 232448


def _flex_kernels_fit_large_head_dim():
    """True when every CUDA device has the shared memory Inductor's default flex template needs."""
    try:
        if getattr(torch.version, "hip", None):
            return False
        if not torch.cuda.is_available():
            return False
        return all(
            torch.cuda.get_device_properties(index).shared_memory_per_block_optin
            >= _FLEX_LARGE_HEAD_DIM_MIN_SHARED_MEMORY
            for index in range(torch.cuda.device_count())
        )
    except Exception:
        return False


def _flex_large_head_dim_override():
    """True / False when UNSLOTH_FLEX_ATTENTION_FOR_LARGE_HEAD_DIM forces flex on / off, else None."""
    override = os.environ.get(_FLEX_LARGE_HEAD_DIM_ENV_VAR)
    if override is None or override.strip() == "":
        return None
    return override.strip() != "0"


def _prefers_flex_for_head_dim(config):
    """True when the decoder's head dim leaves masked SDPA without a flash kernel.

    Unsloth's compiled create_causal_mask always passes a mask (see
    test_our_compiled_wrapper_is_what_defeats_the_skip), so the masked case is the training case.
    Flex costs a 4-12 s compile per (shape, length) that a 60-step run does not repay;
    UNSLOTH_FLEX_ATTENTION_FOR_LARGE_HEAD_DIM="0" keeps SDPA and "1" forces flex. head_dim 256
    routes only until SDPA reaches cuDNN; above 256 always, with patch_flex_attention_kernel_options.
    """
    _override = _flex_large_head_dim_override()
    if _override is not None:
        return _override
    for attention_config in _text_attention_configs(config):
        if (
            _config_get(attention_config, "model_type", "").lower()
            in _FLEX_LARGE_HEAD_DIM_EXCLUDED_MODELS
        ):
            return False
    if _config_get(config, "model_type", "").lower() in _FLEX_LARGE_HEAD_DIM_EXCLUDED_MODELS:
        return False
    head_dim = _text_attention_head_dim(config)
    if head_dim is None or head_dim <= _SDPA_FLASH_MAX_HEAD_DIM:
        return False
    if not _flex_kernels_fit_large_head_dim():
        return False
    # No cuDNN build takes head_dim > 256, so the version gate does not apply.
    if head_dim > _FLEX_KERNEL_OPTIONS_SAFE_HEAD_DIM:
        return True
    return not _sdpa_reaches_cudnn_at_head_dim_256()


_PACKED_VARLEN_OVER_FLEX_ENV_VAR = "UNSLOTH_PACKED_VARLEN_OVER_FLEX"
# Set on a loaded model whose loader call asked for flex_attention: packing keeps it on flex.
_EXPLICIT_FLEX_ATTR = "_unsloth_explicit_flex_attention"


def _decoder_requests_flex(requested_attn_implementation, config):
    """True when an explicit request puts the decoder (not only a vision tower) on flex_attention."""
    requested = requested_attn_implementation
    if requested == "flex_attention":
        return True
    if not isinstance(requested, dict):
        return False
    text_config = _text_sub_config(config)
    if text_config is not None:
        for field_name, child_config in _config_items(config):
            if (
                isinstance(field_name, str)
                and field_name.endswith("_config")
                and _is_same_config(child_config, text_config)
                and field_name in requested
            ):
                return requests_flex_attention(requested[field_name])
    return requests_flex_attention(requested.get(""))


def requests_flex_attention(requested_attn_implementation):
    requested = requested_attn_implementation
    return requested == "flex_attention" or (
        isinstance(requested, dict)
        and any(requests_flex_attention(value) for value in requested.values())
    )


def _packed_attention_dtype(model, config):
    """The dtype attention runs in without autocast: the input embeddings, else the config's."""
    try:
        dtype = model.get_input_embeddings().weight.dtype
    except Exception:
        dtype = None
    if isinstance(dtype, torch.dtype):
        return dtype
    for attention_config in [config] + _text_attention_configs(config):
        for name in ("dtype", "torch_dtype"):
            dtype = _config_get(attention_config, name, None)
            if isinstance(dtype, str):
                dtype = getattr(torch, dtype.removeprefix("torch."), None)
            if isinstance(dtype, torch.dtype):
                return dtype
    return None


def _packed_varlen_takes_model(model, config, target, head_dim, device_count):
    """The packed varlen wrapper's call-independent checks, at setup: fp16 / bf16, no softcap or
    sinks, an SDPA-capable class, and no policy asking for SDPA itself (deterministic algorithms, a
    disabled flash backend, a math-first priority). Positional-arg calls are only known per call."""
    from ..utils.hf_packed_attention import _sdpa_policy_requested, _softcapped

    dtype = _packed_attention_dtype(model, config)
    if dtype not in (torch.float16, torch.bfloat16):
        return False
    if not _maskless_causal_sdpa_accepts(config):
        return False
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if _declares_no_sdpa(type(base)) or _native_class_refuses_sdpa(type(base)):
        return False
    modules = getattr(model, "modules", None)
    if callable(modules) and any(_softcapped(module, {}) for module in modules()):
        return False
    n_heads = _config_get(target, "num_attention_heads", None)
    n_kv_heads = _config_get(target, "num_key_value_heads", None) or n_heads
    if not isinstance(n_heads, int) or not isinstance(n_kv_heads, int):
        return False
    return not any(
        _sdpa_policy_requested(torch.device("cuda", index), dtype, head_dim, n_heads, n_kv_heads)
        for index in range(device_count)
    )


# Longest flattened packed row moved to SDPA: its dense bool mask is T^2 bytes (16384 tokens: 256 MiB).
_PACKED_SDPA_MAX_ROW_TOKENS = 16384


def use_sdpa_for_packed_head_dim_flex(
    model,
    max_length = None,
    row_tokens = None,
):
    """Packed / padding-free rows: a decoder on flex only for its head dim (<= 256) moves to "sdpa",
    whose packed varlen wrapper runs them through torch's varlen flash kernel exactly (B200 head_dim
    256: 6-10% faster at a fixed packed length, 15-24% with varying lengths, and no flex compile).
    True when switched. Not the gemma3 family, not head_dim 512, not a forced
    UNSLOTH_FLEX_ATTENTION_FOR_LARGE_HEAD_DIM, not an explicit flex_attention request, only where
    torch's varlen kernel runs and only when the wrapper would take the rows (else dense-mask SDPA).
    max_length: the longest document; one past flash's int32 varlen backward limit stays on flex.
    row_tokens: tokens in one flattened packed row; SDPA builds a dense [T, T] mask before the varlen
    wrapper runs (flex keeps a block mask), so rows past _PACKED_SDPA_MAX_ROW_TOKENS stay on flex."""
    if os.environ.get(_PACKED_VARLEN_OVER_FLEX_ENV_VAR, "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    if _flex_large_head_dim_override() is not None:
        return False
    config = getattr(model, "config", None)
    if config is None or _config_prefers_flex_attention(config):
        return False
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if getattr(base, _EXPLICIT_FLEX_ATTR, False) or getattr(model, _EXPLICIT_FLEX_ATTR, False):
        return False
    head_dim = _text_attention_head_dim(config)
    if head_dim is None or head_dim > _FLEX_KERNEL_OPTIONS_SAFE_HEAD_DIM:
        return False
    if not _prefers_flex_for_head_dim(config):
        return False
    text_config = _text_sub_config(config)
    target = config if text_config is None else text_config
    if _config_get(target, "_attn_implementation", None) != "flex_attention":
        return False
    try:
        from ..utils.hf_packed_attention import _ORIG_SDPA, _torch_varlen

        if _ORIG_SDPA[0] is None or not torch.cuda.is_available():
            return False
        device_count = torch.cuda.device_count()
        if any(_torch_varlen(torch.device("cuda", index)) is None for index in range(device_count)):
            return False
        if not _packed_varlen_takes_model(model, config, target, head_dim, device_count):
            return False
        from ..utils.attention_dispatch import (
            _VARLEN_INT32_GUARD_DISABLED,
            _varlen_backward_overflows_int32,
        )

        if isinstance(row_tokens, int) and row_tokens > _PACKED_SDPA_MAX_ROW_TOKENS:
            return False
        # The wrapper splits many documents under the limit, but not one document alone.
        n_heads = _config_get(target, "num_attention_heads", None)
        if (
            not _VARLEN_INT32_GUARD_DISABLED
            and isinstance(max_length, int)
            and _varlen_backward_overflows_int32(1, max_length, n_heads, head_dim)
        ):
            return False
    except Exception:
        return False
    _write_attn_impl(target, "sdpa")
    logging.getLogger(__name__).info(
        f"Unsloth: packed rows at head_dim {head_dim} use varlen flash attention via sdpa "
        f"instead of flex_attention ({_PACKED_VARLEN_OVER_FLEX_ENV_VAR}=0 keeps flex)."
    )
    return True


# Above head_dim 256 the default flex template faults with misaligned address on torch 2.13 and 2.14; 32x32 blocks pass
_FLEX_KERNEL_OPTIONS_SAFE_HEAD_DIM = 256
# BLOCK_M/N drive the forward template, BLOCK_M1/N1/M2/N2 the two backward passes.
_FLEX_LARGE_HEAD_DIM_KERNEL_OPTIONS = {
    "BLOCK_M": 32,
    "BLOCK_N": 32,
    "BLOCK_M1": 16,
    "BLOCK_N1": 32,
    "BLOCK_M2": 32,
    "BLOCK_N2": 16,
}


def _flex_kernel_options_for_head_dim(head_dim):
    """The kernel_options flex needs at this head dim, or None when the default config is fine."""
    if not isinstance(head_dim, int) or head_dim <= _FLEX_KERNEL_OPTIONS_SAFE_HEAD_DIM:
        return None
    return dict(_FLEX_LARGE_HEAD_DIM_KERNEL_OPTIONS)


# Inductor's sm8x default flex BACKWARD config at 128 < head_dim <= 256 is (64, 64, 64, 64,
# 2 stages, 4 warps). On an A100 (sm80) that config runs about 10x slower than a 32 x 32 tile with
# one stage: Gemma 3 4B shapes (8 query / 4 kv heads, head_dim 256, bf16) fwd+bwd, causal
# B8 x 1024: 32.4 ms default vs 3.2 ms; sliding 1024 window B2 x 4096: 53.3 vs 4.8 ms; causal
# B2 x 4096: 115.3 vs 9.5 ms. In Gemma 3 4B LoRA training the flex backward was half of an A100
# step. B200 (sm100, its own default) is faster on the default, so only the measured capability
# gets the override. Backward only ("bwd_" keys): the forward template is unchanged, and so is the
# math (tile sizes only reorder the float32 accumulation).
_FLEX_TUNED_BWD_HEAD_DIM_RANGE = (128, 256)  # (exclusive low, inclusive high)
_FLEX_TUNED_BWD_CAPABILITIES = ((8, 0),)
_FLEX_TUNED_BWD_KERNEL_OPTIONS = {
    "bwd_BLOCK_M1": 32,
    "bwd_BLOCK_N1": 32,
    "bwd_BLOCK_M2": 32,
    "bwd_BLOCK_N2": 32,
    "bwd_num_stages": 1,
    "bwd_num_warps": 4,
}
# ROCm: Inductor's 64 x 64 backward tile spills registers at head_dim 256. On gfx1151 (torch 2.11, ROCm 7.13)
# Gemma 3 4B then got NaN gradients and an illegal memory access. 16 x 16 gives the SDPA gradients.
_FLEX_ROCM_BWD_KERNEL_OPTIONS = {
    "bwd_BLOCK_M1": 16,
    "bwd_BLOCK_N1": 16,
    "bwd_BLOCK_M2": 16,
    "bwd_BLOCK_N2": 16,
    "bwd_num_stages": 1,
    "bwd_num_warps": 4,
}
_FLEX_TUNED_BWD_ENV_VAR = "UNSLOTH_FLEX_TUNED_BACKWARD"
# The flex templates read "bwd_"-prefixed kernel_options from torch 2.10 on; older releases have no
# per-direction keys, so the override is never passed there.
_FLEX_TUNED_BWD_MIN_TORCH = "2.10"


def _flex_tuned_bwd_device_ok():
    """True on ROCm, or when every visible CUDA device has a capability the tuned backward was measured on.

    Read once when the flex forward is wrapped, at `import unsloth` (set the env var before it), never
    inside a compiled region.
    UNSLOTH_FLEX_TUNED_BACKWARD=0 turns it off, =1 forces it on any CUDA device with torch >= 2.10."""
    override = os.environ.get(_FLEX_TUNED_BWD_ENV_VAR, "").strip()
    if override == "0":
        return False
    try:
        if not torch.cuda.is_available():
            return False
        if Version(torch.__version__.split("+")[0]) < Version(_FLEX_TUNED_BWD_MIN_TORCH):
            return False
        if override == "1" or getattr(torch.version, "hip", None):
            return True
        return all(
            tuple(torch.cuda.get_device_capability(index)) in _FLEX_TUNED_BWD_CAPABILITIES
            for index in range(torch.cuda.device_count())
        )
    except Exception:
        return False


def _flex_tuned_bwd_tiles():
    if getattr(torch.version, "hip", None):
        return _FLEX_ROCM_BWD_KERNEL_OPTIONS
    return _FLEX_TUNED_BWD_KERNEL_OPTIONS


def _flex_tuned_bwd_kernel_options(head_dim, device_ok):
    """bwd_* kernel_options for this head dim on a measured device, else None."""
    low, high = _FLEX_TUNED_BWD_HEAD_DIM_RANGE
    if not device_ok or not isinstance(head_dim, int) or not (low < head_dim <= high):
        return None
    return dict(_flex_tuned_bwd_tiles())


def _flex_tuned_bwd_fits(
    args,
    kwargs,
    options = None,
    caller_prefixes = ("bwd_", "BLOCK_", "num_"),
):
    """Whether our tiles (default: the tuned backward ones) can join this call. Not when the caller set
    its own tiles (a partial set merged with ours can break bwd_BLOCK_N1 % bwd_BLOCK_M1 == 0), nor when
    the block mask's sparse blocks are not multiples of our tiles (Inductor's defaults shrink to fit)."""
    if options is None:
        options = _flex_tuned_bwd_tiles()
    requested = kwargs.get("kernel_options") or {}
    if any(k.startswith(caller_prefixes) for k in requested):
        return False
    mask = args[0] if len(args) > 0 else kwargs.get("attention_mask", None)
    block_size = getattr(mask, "BLOCK_SIZE", None)
    if block_size is None:
        return True
    try:
        tiles = [v for k, v in options.items() if "_BLOCK_" in k]
        return all(int(size) % tile == 0 for size in block_size for tile in tiles)
    except Exception:
        return False


# sm86 / sm89 (A10, RTX 3090 / 4090, A6000, L4, L40S; 101376 B shared memory): Inductor's default
# flex tiles at 128 < head_dim <= 256 need 114688-151552 B and fail to compile, so Gemma 3 went to
# eager. These fit and were the fastest that compiled on an L4. "fwd_" / "bwd_" keys need torch 2.10+.
_FLEX_SMALL_SMEM_KERNEL_OPTIONS = {
    "fwd_BLOCK_M": 64,
    "fwd_BLOCK_N": 64,
    "fwd_num_stages": 1,
    "fwd_num_warps": 4,
    "bwd_BLOCK_M1": 32,
    "bwd_BLOCK_N1": 32,
    "bwd_BLOCK_M2": 32,
    "bwd_BLOCK_N2": 32,
    "bwd_num_stages": 1,
    "bwd_num_warps": 4,
}
# Smallest shared memory per block the tiles above were measured to fit (sm86 / sm89).
_FLEX_SMALL_SMEM_MIN_SHARED_MEMORY = 101376
_FLEX_SMALL_SMEM_CAPABILITY_MAJOR = 8
# RTX 50 / RTX PRO Blackwell, also 101376 B. DGX Spark (sm121) is not measured.
_FLEX_SMALL_SMEM_CAPABILITIES = ((12, 0),)
_FLEX_SMALL_SMEM_ENV_VAR = "UNSLOTH_FLEX_SMALL_SMEM_TILES"
# flex_decoding (no-grad query below 128) holds next_pow2(q_len * query heads per kv head) query rows
# in one tile. At head_dim 256 on these cards up to 64 rows fit (one-token decode: 16), 128 need
# 114688 B. A short prompt's prefill (Gemma 3 1B: 28 tokens x 4 heads) then fails to compile,
# unsloth_zoo's suppress_errors hides it, and Dynamo marks flex_attention as skipped for the rest
# of the process, so every later call, long prompts and decode included, runs the eager fallback.
_FLEX_SMALL_SMEM_DECODE_MAX_ROWS = 64
# Before torch 2.14 a short no-grad query whose batch size changed since the first compile (batch 1,
# then 2) has a dynamic batch dim, which rules flex_decoding out even for one-token decode. The main
# kernel then takes its default head_dim 256 tile (151552 B), the compile fails, and the process
# goes eager as above. Short no-grad calls get the tiles there (flex_decoding takes them too while
# the batch is static); 2.14 compiles it unchanged. Measured at head_dim 256 in bf16 / fp16 only: in
# fp32 the tiles need 147456 B on flex_decoding, and at head_dim 192 they fail to build on 2.10.
_FLEX_SMALL_SMEM_DYNAMIC_DECODE_FIXED_TORCH = "2.14"
_FLEX_SMALL_SMEM_SHORT_QUERY_HEAD_DIM = 256


def _flex_decode_rows(query, key):
    """Query rows flex_decoding would put in one tile for this call (transformers repeats K / V
    for a head count that is not a power of two, so each kv head then serves one query head)."""
    q_heads, kv_heads = query.shape[1], key.shape[1]
    group = 1
    if kv_heads > 0 and q_heads % kv_heads == 0 and (q_heads & (q_heads - 1)) == 0:
        group = q_heads // kv_heads
    return query.shape[2] * group


def _flex_small_smem_device_ok():
    """Every visible device is sm8x or sm120 with too little shared memory for the default head_dim 256
    tiles but enough for ours, torch >= 2.10. Read at wrap time. UNSLOTH_FLEX_SMALL_SMEM_TILES=0 disables."""
    if os.environ.get(_FLEX_SMALL_SMEM_ENV_VAR, "").strip() == "0":
        return False
    try:
        if getattr(torch.version, "hip", None) or not torch.cuda.is_available():
            return False
        if Version(torch.__version__.split("+")[0]) < Version(_FLEX_TUNED_BWD_MIN_TORCH):
            return False
        count = torch.cuda.device_count()
        if count < 1:
            return False
        for index in range(count):
            capability = tuple(torch.cuda.get_device_capability(index))
            if (
                capability[0] != _FLEX_SMALL_SMEM_CAPABILITY_MAJOR
                and capability not in _FLEX_SMALL_SMEM_CAPABILITIES
            ):
                return False
            shared_memory = torch.cuda.get_device_properties(index).shared_memory_per_block_optin
            if not (
                _FLEX_SMALL_SMEM_MIN_SHARED_MEMORY
                <= shared_memory
                < _FLEX_TEMPLATE_HEAD_DIM_256_SHARED_MEMORY
            ):
                return False
        return True
    except Exception:
        return False


def _flex_small_smem_short_query_tiles():
    """Torch before 2.14: short no-grad queries on a small shared memory card always get the tiles,
    since a batch size change can move them from flex_decoding to the main kernel. Read at wrap time."""
    try:
        return Version(torch.__version__.split("+")[0]) < Version(
            _FLEX_SMALL_SMEM_DYNAMIC_DECODE_FIXED_TORCH
        )
    except Exception:
        return True


def _flex_small_smem_short_query_fits(query):
    """A 16-bit head_dim 256 query, the case the short-query tiles were measured on."""
    return query.shape[-1] == _FLEX_SMALL_SMEM_SHORT_QUERY_HEAD_DIM and query.dtype in (
        torch.float16,
        torch.bfloat16,
    )


def _flex_small_smem_kernel_options(head_dim, device_ok):
    """fwd_* / bwd_* kernel_options that fit a small shared memory card at this head dim, else None."""
    low, high = _FLEX_TUNED_BWD_HEAD_DIM_RANGE
    if not device_ok or not isinstance(head_dim, int) or not (low < head_dim <= high):
        return None
    return dict(_FLEX_SMALL_SMEM_KERNEL_OPTIONS)


def _flex_call_needs_backward(query, key, value):
    """True when this flex call is recorded for autograd on an accelerator."""
    try:
        if not torch.is_grad_enabled() or query.device.type == "cpu":
            return False
        return any(getattr(t, "requires_grad", False) for t in (query, key, value))
    except Exception:
        return False


def _flex_decoding_unavailable():
    """True when unsloth_zoo found flex_decoding cannot compile against the installed Triton."""
    try:
        from unsloth_zoo.flex_attention.utils import FLEX_DECODING_UNAVAILABLE
    except Exception:
        return False
    return FLEX_DECODING_UNAVAILABLE is True


def _flex_autocasts_cuda_inputs():
    try:
        from torch._higher_order_ops.flex_attention import flex_attention
        return callable(flex_attention.py_kernels.get(torch._C.DispatchKey.AutocastCUDA))
    except (ImportError, AttributeError):
        return False


def _flex_main_kernel_forced(kwargs):
    """True when the caller's kernel_options force the main flex kernel over flex_decoding."""
    requested = kwargs.get("kernel_options") or {}
    if not isinstance(requested, dict):
        return False
    return requested.get("FORCE_USE_FLEX_ATTENTION") is True or requested.get("BACKEND") == "TRITON"


# unsloth_zoo drops the causal mask of unpadded, cache-free batches; route that None to SDPA is_causal.
# Kill switch: UNSLOTH_FLEX_MASKLESS_SDPA=0.
_FLEX_MASKLESS_SDPA_ENABLED = os.environ.get("UNSLOTH_FLEX_MASKLESS_SDPA", "1") != "0"
FLEX_MASKLESS_SDPA_STATS = {"sdpa": 0, "flex": 0}


def _is_4d(tensor):
    # Dynamo < 2.10 reads hasattr / getattr on a traced tensor as missing (pytorch/pytorch#167651).
    if isinstance(tensor, torch.Tensor):
        return tensor.dim() == 4
    return callable(getattr(tensor, "dim", None)) and tensor.dim() == 4


def _dropped_causal_mask(module, query, key, args, kwargs):
    """A flex call whose causal mask unsloth_zoo dropped (stock flex reads None as bidirectional)."""
    attention_mask = args[0] if len(args) > 0 else kwargs.get("attention_mask", None)
    if attention_mask is not None:
        return False
    # Vision callers pass None meaning bidirectional, and is_causal=False is a per-call override.
    if getattr(module, "is_causal", None) is not True or kwargs.get("is_causal", None) is False:
        return False
    if not (_is_4d(query) and key.dim() == 4):
        return False
    return query.shape[2] >= 2 and query.shape[2] == key.shape[2]


# Model types the resolver loaded without SDPA support (class opt-out or exclusion list). Keyed by
# model_type, not config identity: from_pretrained deep-copies the config it was given.
_NO_SDPA_MODEL_TYPES = set()


def _remember_no_sdpa_config(config):
    for attention_config in _iter_attention_configs(config):
        model_type = _config_get(attention_config, "model_type", None)
        if isinstance(model_type, str) and model_type:
            _NO_SDPA_MODEL_TYPES.add(model_type.lower())


def _maskless_causal_sdpa_accepts(config):
    """False when some decoder layer could not take the SDPA reroute, so unsloth_zoo keeps the mask."""
    for attention_config in _text_attention_configs(config) + [config]:
        model_type = (_config_get(attention_config, "model_type", None) or "").lower()
        if model_type in _NO_SDPA_MODEL_TYPES:
            return False
        if _is_sdpa_excluded(_config_get(attention_config, "model_type", None) or ""):
            return False
        if _config_get(attention_config, "attn_logit_softcapping", None) is not None:
            return False
    head_dim = _text_attention_head_dim(config)
    return head_dim is None or head_dim <= 256


def _maskless_causal_sdpa_forward(module, query, key, value, args, kwargs):
    """SDPA is_causal output for a dropped causal mask, else None (the call stays on flex)."""
    if not _dropped_causal_mask(module, query, key, args, kwargs):
        return None
    if _is_sdpa_excluded(_config_get(getattr(module, "config", None), "model_type", None) or ""):
        return None
    # flex positional order: attention_mask, scaling, softcap, s_aux.
    if any(arg is not None for arg in args[2:]):
        return None
    if kwargs.get("softcap", None) is not None or kwargs.get("s_aux", None) is not None:
        return None
    if kwargs.get("position_bias", None) is not None:
        return None
    # SDPA has flash / cuDNN kernels only up to head_dim 256; above that flex is faster.
    if query.shape[-1] > 256:
        return None
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        sdpa_forward = ALL_ATTENTION_FUNCTIONS["sdpa"]
    except Exception:
        return None
    scaling = args[1] if len(args) > 1 else kwargs.get("scaling", None)
    return sdpa_forward(
        module,
        query,
        key,
        value,
        None,
        dropout = kwargs.get("dropout", 0.0),
        scaling = scaling,
        is_causal = True,
    )


# ROCm: Triton builds a new flex kernel for every row length, which takes seconds. Up to this many tokens SDPA
# trains head_dim 256 about as fast as a flex kernel that is already built (gfx1151, Linux and Windows).
_ROCM_SHORT_ROW_TOKENS = 512
# Whole flex blocks stay on flex: it has a faster kernel for them, and only four such lengths to build.
_ROCM_FLEX_BLOCK_TOKENS = 128
_ROCM_SHORT_ROW_ENV_VAR = "UNSLOTH_ROCM_SHORT_ROW_SDPA"
# Longer rows are padded to whole flex blocks, so one kernel serves 128 row lengths. The padded mask costs a
# byte per token pair: above this size (one row of 8192 tokens, two of 5760) rows keep their exact length.
_ROCM_WHOLE_BLOCK_MAX_MASK_BYTES = 64 * 1024 * 1024
# A returning length earns its own kernel, which is a few percent faster per step than a padded one: after this many
# masks (Gemma 3 builds two per step), or after the lower number if it is a large part of the run.
_ROCM_OWN_KERNEL_MASKS = 64
_ROCM_FREQUENT_MASKS = 8
_ROCM_FREQUENT_SHARE = 1 / 8
_ROCM_WHOLE_BLOCK_ENV_VAR = "UNSLOTH_ROCM_FLEX_WHOLE_BLOCKS"


def _rocm_short_rows_to_sdpa():
    """Read at wrap time. UNSLOTH_ROCM_SHORT_ROW_SDPA=0, or flex forced for large head dims, turns it off."""
    if not _is_hip_build() or os.environ.get(_ROCM_SHORT_ROW_ENV_VAR, "").strip() == "0":
        return False
    if _flex_large_head_dim_override() is True:
        return False
    try:
        from ..utils.rocm_sdpa_check import _REFUSED_ARCHS
        arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
        return str(arch).split(":", 1)[0] not in _REFUSED_ARCHS
    except Exception:
        return False


def _dense_block_mask(block_mask, batch_size, q_len, kv_len, device):
    """The boolean [B or 1, 1, Q, KV] mask a BlockMask stands for."""
    batch = torch.arange(batch_size, device = device)[:, None, None, None]
    head = torch.zeros((1, 1, 1, 1), dtype = batch.dtype, device = device)
    q_idx = torch.arange(q_len, device = device)[None, None, :, None]
    kv_idx = torch.arange(kv_len, device = device)[None, None, None, :]
    return block_mask.mask_mod(batch, head, q_idx, kv_idx)


def _rocm_training_block_mask(query, key, value, args, kwargs):
    """The BlockMask of a plain large-head training call whose length is not a whole number of flex blocks, else None."""
    from torch.nn.attention.flex_attention import BlockMask

    block_mask = args[0] if len(args) > 0 else kwargs.get("attention_mask", None)
    if not isinstance(block_mask, BlockMask) or not (_is_4d(query) and _is_4d(key)):
        return None
    low, high = _FLEX_TUNED_BWD_HEAD_DIM_RANGE
    if not low < query.shape[-1] <= high or not _flex_call_needs_backward(query, key, value):
        return None
    # flex positional order: attention_mask, scaling, softcap, s_aux.
    if any(arg is not None for arg in args[2:]) or kwargs.get("kernel_options"):
        return None
    if any(kwargs.get(name) is not None for name in ("softcap", "s_aux", "position_bias")):
        return None
    if query.shape[2] != key.shape[2] or query.shape[2] % _ROCM_FLEX_BLOCK_TOKENS == 0:
        return None
    if block_mask.kv_num_blocks.shape[1] != 1:  # one mask per head
        return None
    return block_mask


def _short_row_sdpa_forward(module, query, key, value, args, kwargs):
    """SDPA output for a training call with a BlockMask over a short row, else None (the call stays on flex)."""
    tokens = query.shape[2]
    if tokens > _ROCM_SHORT_ROW_TOKENS:
        return None
    block_mask = _rocm_training_block_mask(query, key, value, args, kwargs)
    if block_mask is None:
        return None
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    mask = _dense_block_mask(block_mask, query.shape[0], tokens, tokens, query.device)
    return ALL_ATTENTION_FUNCTIONS["sdpa"](
        module,
        query,
        key,
        value,
        mask,
        dropout = kwargs.get("dropout", 0.0),
        scaling = args[1] if len(args) > 1 else kwargs.get("scaling", None),
    )


def _rocm_flex_whole_blocks():
    """Read at wrap time. UNSLOTH_ROCM_FLEX_WHOLE_BLOCKS=0 turns it off."""
    return _is_hip_build() and os.environ.get(_ROCM_WHOLE_BLOCK_ENV_VAR, "").strip() != "0"


def _earns_own_kernel(lengths_seen, key):
    """True for the first length, so a run with one row length never changes, and for one that keeps coming back."""
    count = lengths_seen[key] = lengths_seen.get(key, 0) + 1
    if key == next(iter(lengths_seen)) or count > _ROCM_OWN_KERNEL_MASKS:
        return True
    if count <= _ROCM_FREQUENT_MASKS:
        return False
    return count >= _ROCM_FREQUENT_SHARE * sum(lengths_seen.values())


def _whole_block_mask(block_mask, batch_size, tokens, padded, device, lengths_seen):
    """The same BlockMask over `padded` tokens with the added rows and columns masked, or None for a length with its
    own kernel. Decided once per mask: every layer and every checkpoint recompute of a step must agree."""
    # With the model split over several GPUs each layer gets a new copy of the BlockMask; the copies share mask_mod.
    owner = block_mask.mask_mod
    if getattr(owner, "__closure__", None) is None:
        owner = block_mask
    decided = getattr(owner, "_unsloth_whole_blocks", None)
    if decided is None:
        decided = owner._unsloth_whole_blocks = {}
    key = (batch_size, tokens)
    if key not in decided:
        decided[key] = None if _earns_own_kernel(lengths_seen, key) else {}
    per_device = decided[key]
    if per_device is None:
        return None
    if device in per_device:
        return per_device[device]
    # Inference tensors break a later backward.
    with torch.inference_mode(False), torch.no_grad():
        dense = _dense_block_mask(block_mask, batch_size, tokens, tokens, device)[:, 0]
        dense = dense.expand(batch_size, tokens, tokens)
        visible = torch.zeros((batch_size, padded, padded), dtype = torch.bool, device = device)
        visible[:, :tokens, :tokens] = dense

    def mask_mod(b, h, q_idx, kv_idx):
        return visible[b, q_idx, kv_idx]

    # The block lists stay valid: they count started blocks, and a started block is never listed as fully visible.
    whole = copy.copy(block_mask)
    whole.__dict__.pop("_unsloth_whole_blocks", None)  # no reference cycle through the copy
    whole.seq_lengths = (padded, padded)
    whole.mask_mod = mask_mod
    per_device[device] = whole
    return whole


def _whole_block_inputs(query, key, value, args, kwargs, lengths_seen):
    """The call padded to whole flex blocks as (query, key, value, args, kwargs), or None to leave it as it is."""
    # Inside a graph the enclosing compile owns the lengths.
    if torch.compiler.is_compiling():
        return None
    tokens = query.shape[2] if _is_4d(query) else 0
    padded = -(-tokens // _ROCM_FLEX_BLOCK_TOKENS) * _ROCM_FLEX_BLOCK_TOKENS
    if tokens <= _ROCM_FLEX_BLOCK_TOKENS or (
        query.shape[0] * padded * padded > _ROCM_WHOLE_BLOCK_MAX_MASK_BYTES
    ):
        return None
    block_mask = _rocm_training_block_mask(query, key, value, args, kwargs)
    if block_mask is None or tuple(block_mask.seq_lengths) != (tokens, tokens):
        return None
    if tuple(block_mask.BLOCK_SIZE) != (_ROCM_FLEX_BLOCK_TOKENS, _ROCM_FLEX_BLOCK_TOKENS):
        return None
    whole = _whole_block_mask(
        block_mask, query.shape[0], tokens, padded, query.device, lengths_seen
    )
    if whole is None:
        return None
    query, key, value = (
        torch.nn.functional.pad(tensor, (0, 0, 0, padded - tokens))
        for tensor in (query, key, value)
    )
    if len(args) > 0:
        args = (whole,) + tuple(args[1:])
    else:
        kwargs = dict(kwargs, attention_mask = whole)
    return query, key, value, args, kwargs


_CAUSAL_BLOCK_MASKS = {}
_CAUSAL_BLOCK_SIZE = 128  # create_block_mask's default tile


def _causal_mask_mod(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx


@functools.lru_cache(maxsize = None)
def _from_kv_blocks_skips_q_blocks():
    import inspect
    from torch.nn.attention.flex_attention import BlockMask
    try:
        return "compute_q_blocks" in inspect.signature(BlockMask.from_kv_blocks).parameters
    except (TypeError, ValueError):
        return False


def _ordered_tiles(tiles):
    tiles = tiles.to(torch.int32)
    before = tiles.cumsum(dim = -1, dtype = torch.int32)
    count = before[..., -1:]
    cols = torch.arange(tiles.shape[-1], device = tiles.device, dtype = torch.int32).expand(tiles.shape)
    slot = torch.where(tiles.bool(), before - 1, count + cols - before)
    # Contiguous int32 like create_block_mask: flex compiles per index stride.
    order = torch.empty(tiles.shape, device = tiles.device, dtype = torch.int32)
    order.scatter_(-1, slot.to(torch.int64), cols)
    return count[..., 0].contiguous(), order


def _causal_block_mask_from_tiles(q_len, kv_len, device):
    from torch.nn.attention.flex_attention import BlockMask

    tile = _CAUSAL_BLOCK_SIZE
    q_tile = torch.arange(-(-q_len // tile), device = device, dtype = torch.int64)[:, None]
    kv_tile = torch.arange(-(-kv_len // tile), device = device, dtype = torch.int64)[None, :]
    q_start, kv_start = q_tile * tile, kv_tile * tile
    visible = torch.clamp(q_start + tile, max = q_len) > kv_start
    full = (
        (q_start + tile <= q_len) & (kv_start + tile <= kv_len) & (q_start >= kv_start + tile - 1)
    )
    grids = torch.stack((visible & ~full, full))[:, None, None]
    kv_num, kv_ids = _ordered_tiles(grids)
    # from_kv_blocks would rebuild the q lists through a dense scatter per list; the grid is already here.
    q_num, q_ids = _ordered_tiles(grids.transpose(-2, -1))
    mask = BlockMask.from_kv_blocks(
        kv_num[0],
        kv_ids[0],
        kv_num[1],
        kv_ids[1],
        BLOCK_SIZE = tile,
        mask_mod = _causal_mask_mod,
        seq_lengths = (q_len, kv_len),
        compute_q_blocks = False,
    )
    mask.q_num_blocks, mask.q_indices = q_num[0], q_ids[0]
    mask.full_q_num_blocks, mask.full_q_indices = q_num[1], q_ids[1]
    return mask


def _build_causal_block_mask(q_len, kv_len, device):
    if _from_kv_blocks_skips_q_blocks():
        return _causal_block_mask_from_tiles(q_len, kv_len, device)
    from torch.nn.attention.flex_attention import create_block_mask

    # Uncompiled builds materialize Q x KV.
    return create_block_mask(
        _causal_mask_mod, None, None, q_len, kv_len, device = device, _compile = True
    )


def _causal_block_mask(query, key):
    """The causal BlockMask unsloth_zoo dropped, for calls that cannot go to SDPA."""
    cache_key = (query.shape[2], key.shape[2], query.device)
    block_mask = _CAUSAL_BLOCK_MASKS.get(cache_key)
    if block_mask is None:
        # Inference tensors break a later backward.
        with torch.inference_mode(False):
            block_mask = _build_causal_block_mask(query.shape[2], key.shape[2], query.device)
        if len(_CAUSAL_BLOCK_MASKS) >= 8:
            _CAUSAL_BLOCK_MASKS.pop(next(iter(_CAUSAL_BLOCK_MASKS)))
        _CAUSAL_BLOCK_MASKS[cache_key] = block_mask
    return block_mask


def _count_flex_reroute(path):
    # A Python counter mutated inside a compiled region makes Dynamo recompile every call.
    if not torch.compiler.is_compiling():
        FLEX_MASKLESS_SDPA_STATS[path] += 1


def _wrap_flex_attention_forward(flex_attention_forward):
    """Add kernel_options to a registered `flex_attention` function: block sizes above head_dim
    256, and the main flex kernel for calls that need a backward."""
    if getattr(flex_attention_forward, "_unsloth_flex_kernel_options", False):
        return flex_attention_forward

    short_rows_to_sdpa = _rocm_short_rows_to_sdpa()
    whole_blocks = _rocm_flex_whole_blocks()
    lengths_seen = {}
    tuned_bwd_device_ok = _flex_tuned_bwd_device_ok()
    small_smem_device_ok = _flex_small_smem_device_ok()
    small_smem_autocasts = small_smem_device_ok and _flex_autocasts_cuda_inputs()
    small_smem_short_query_tiles = small_smem_device_ok and _flex_small_smem_short_query_tiles()
    # A failed flex_decoding compile makes Dynamo run flex eagerly for the rest of the process (full score matrix).
    decoding_unavailable = _flex_decoding_unavailable()

    @functools.wraps(flex_attention_forward)
    def unsloth_flex_attention_forward(module, query, key, value, *args, **kwargs):
        if _FLEX_MASKLESS_SDPA_ENABLED and _dropped_causal_mask(module, query, key, args, kwargs):
            output = _maskless_causal_sdpa_forward(module, query, key, value, args, kwargs)
            if output is not None:
                _count_flex_reroute("sdpa")
                return output
            # Softcap, sinks or head_dim > 256: stay on flex, but never with a None mask.
            _count_flex_reroute("flex")
            if len(args) > 0:
                args = (_causal_block_mask(query, key),) + tuple(args[1:])
            else:
                kwargs["attention_mask"] = _causal_block_mask(query, key)
        elif _FLEX_MASKLESS_SDPA_ENABLED:
            _count_flex_reroute("flex")
        if short_rows_to_sdpa:
            output = _short_row_sdpa_forward(module, query, key, value, args, kwargs)
            if output is not None:
                return output
        tokens = None
        if whole_blocks:
            padded_call = _whole_block_inputs(query, key, value, args, kwargs, lengths_seen)
            if padded_call is not None:
                tokens = query.shape[2]
                query, key, value, args, kwargs = padded_call
        requested = kwargs.get("kernel_options") or {}
        if not isinstance(requested, dict):
            requested = dict(requested)
            kwargs["kernel_options"] = requested
        requested_backend = requested.get("BACKEND")
        # Where flex_decoding cannot compile, the main kernel replaces it unless the caller pinned a kernel itself
        # (a BACKEND other than AUTO, or FORCE_USE_FLEX_ATTENTION=False).
        decode_replaced = (
            decoding_unavailable
            and requested_backend in (None, "AUTO")
            and requested.get("FORCE_USE_FLEX_ATTENTION") is not False
        )
        try:
            # Some vision callers reuse the interface with a non-4D query.
            kernel_options = (
                _flex_kernel_options_for_head_dim(query.shape[-1]) if _is_4d(query) else None
            )
        except Exception:
            kernel_options = None
        short_forced = False
        # First: on these cards the default forward tile does not fit, so this full set beats a forced
        # UNSLOTH_FLEX_TUNED_BACKWARD=1 (backward keys only).
        if (
            kernel_options is None
            and small_smem_device_ok
            and _is_4d(query)
            and (
                getattr(query, "dtype", None) in (torch.float16, torch.bfloat16)
                or (
                    small_smem_autocasts
                    and getattr(query, "dtype", None) == torch.float32
                    and query.device.type == "cuda"
                    and torch.is_autocast_enabled("cuda")
                    and torch.get_autocast_dtype("cuda") in (torch.float16, torch.bfloat16)
                )
            )
            # Keep shape checks last so training adds no sequence-length guard.
            and (
                _flex_call_needs_backward(query, key, value)
                or _flex_main_kernel_forced(kwargs)
                or (small_smem_short_query_tiles and _flex_small_smem_short_query_fits(query))
                or decode_replaced
                or query.shape[2] >= 128
                or _flex_decode_rows(query, key) > _FLEX_SMALL_SMEM_DECODE_MAX_ROWS
            )
            and _flex_tuned_bwd_fits(
                args, kwargs, _FLEX_SMALL_SMEM_KERNEL_OPTIONS, ("fwd_", "bwd_", "BLOCK_", "num_")
            )
        ):
            kernel_options = _flex_small_smem_kernel_options(query.shape[-1], small_smem_device_ok)
            # Over 64 rows the main kernel: flex_decoding with fwd_BLOCK_M 64 below its row count is wrong
            # on 2.10 and fails to compile on 2.11. Shape last, as above (no training sequence guard).
            if (
                kernel_options is not None
                and not _flex_call_needs_backward(query, key, value)
                and not _flex_main_kernel_forced(kwargs)
                and query.shape[2] < 128
            ):
                if _flex_decode_rows(query, key) > _FLEX_SMALL_SMEM_DECODE_MAX_ROWS:
                    kernel_options["FORCE_USE_FLEX_ATTENTION"] = True
                    short_forced = True
                else:
                    # Before 2.14 flex_decoding takes SAFE_M_BOUNDARY from plain BLOCK_M, so without it
                    # the 64-row tile skips its row masks and overwrites other heads' rowmax / sumexp.
                    kernel_options["BLOCK_M"] = kernel_options["fwd_BLOCK_M"]
        if (
            kernel_options is None
            and tuned_bwd_device_ok
            and _is_4d(query)
            and _flex_call_needs_backward(query, key, value)
            and _flex_tuned_bwd_fits(args, kwargs)
        ):
            kernel_options = _flex_tuned_bwd_kernel_options(query.shape[-1], tuned_bwd_device_ok)
        # Inductor picks flex_decoding for a static query length below 128. Its logsumexp gets a
        # padded batch stride (comprehensive_padding) that the backward template ignores, so every
        # batch row after the first reads a shifted LSE and the gradients blow up. Where flex_decoding cannot compile,
        # no-grad queries take the main kernel too. BACKEND="AUTO" is dropped: torch 2.10+ rejects it with the legacy knob.
        if requested_backend in (None, "AUTO") and (
            decoding_unavailable or _flex_call_needs_backward(query, key, value)
        ):
            kernel_options = kernel_options or {}
            kernel_options["FORCE_USE_FLEX_ATTENTION"] = True
            if (
                requested_backend == "AUTO"
                and requested.get("FORCE_USE_FLEX_ATTENTION") is not False
            ):
                requested = {k: v for k, v in requested.items() if k != "BACKEND"}
        if kernel_options is not None:
            # A caller that already asked for something keeps it: only fill the gaps.
            ours_forced = (
                kernel_options.get("FORCE_USE_FLEX_ATTENTION") is True
                and "FORCE_USE_FLEX_ATTENTION" not in requested
            )
            if ours_forced and requested.get("BACKEND") == "AUTO":
                requested = {k: v for k, v in requested.items() if k != "BACKEND"}
            kernel_options.update(requested)
            if short_forced and requested.get("FORCE_USE_FLEX_ATTENTION") is False:
                # The caller turned the main kernel off: our main-kernel tiles do not cover flex_decoding.
                kernel_options = dict(requested)
            # torch 2.10+ rejects BACKEND with FORCE_USE_FLEX_ATTENTION: TRITON is the main kernel, so it
            # keeps our tiles; any other backend keeps the caller's options, which our tiles do not fit.
            elif ours_forced and "BACKEND" in kernel_options:
                if kernel_options["BACKEND"] == "TRITON":
                    kernel_options.pop("FORCE_USE_FLEX_ATTENTION")
                else:
                    kernel_options = dict(requested)
            kwargs["kernel_options"] = kernel_options
        output = flex_attention_forward(module, query, key, value, *args, **kwargs)
        if tokens is None:
            return output
        # (batch, tokens, heads, head_dim) and the logsumexp as (batch, heads, tokens)
        attention, logsumexp = output
        if logsumexp is not None:
            logsumexp = logsumexp[..., :tokens]
        return attention[:, :tokens], logsumexp

    unsloth_flex_attention_forward._unsloth_flex_kernel_options = True
    unsloth_flex_attention_forward._unsloth_maskless_causal_sdpa = _FLEX_MASKLESS_SDPA_ENABLED
    unsloth_flex_attention_forward._unsloth_maskless_causal_sdpa_accepts = (
        _maskless_causal_sdpa_accepts
    )
    unsloth_flex_attention_forward._unsloth_original_forward = flex_attention_forward
    return unsloth_flex_attention_forward


def patch_flex_attention_kernel_options():
    """Wrap the registered flex_attention to pass the kernel_options of _wrap_flex_attention_forward.

    Unconditional, since explicit requests and _FLEX_PREFERRED_MODELS reach flex too. Returns True
    when the registered function is wrapped.
    """
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except Exception:
        return False

    # The interface holds the function captured at import, so wrap what is registered.
    try:
        registered = ALL_ATTENTION_FUNCTIONS["flex_attention"]
    except Exception:
        return False
    if registered is None:
        return False

    wrapped = _wrap_flex_attention_forward(registered)
    if wrapped is registered:
        return True  # Already ours.

    # Set both: __setitem__ covers the shared instance, register covers models building their own AttentionInterface
    try:
        ALL_ATTENTION_FUNCTIONS["flex_attention"] = wrapped
    except Exception:
        return False
    try:
        register = getattr(type(ALL_ATTENTION_FUNCTIONS), "register", None)
        if register is not None:
            register("flex_attention", wrapped)
    except Exception:
        pass

    try:
        import transformers.integrations.flex_attention as _flex_module
        if getattr(_flex_module, "flex_attention_forward", None) is registered:
            _flex_module.flex_attention_forward = wrapped
    except Exception:
        pass

    return True


def _transformers_supports_attn_impl_mapping():
    """True when Transformers accepts a per-sub-config `attn_implementation` mapping."""
    if _ATTN_IMPL_MAPPING_SUPPORTED:
        return _ATTN_IMPL_MAPPING_SUPPORTED[0]
    supported = False
    try:
        from transformers.modeling_utils import PreTrainedModel
        source = inspect.getsource(PreTrainedModel.set_attn_implementation)
        supported = "isinstance(attn_implementation, dict)" in source
    except Exception:
        supported = False
    _ATTN_IMPL_MAPPING_SUPPORTED.append(supported)
    return supported


def _text_sub_config(config):
    """The separate text sub-config, or None when the config is text-only."""
    getter = getattr(config, "get_text_config", None)
    if callable(getter):
        try:
            text_config = getter()
        except Exception:
            text_config = None
    else:
        text_config = None
    if text_config is None:
        text_config = _config_get(config, "text_config", None)
    if text_config is config:
        return None
    return text_config


def _is_same_config(config, other_config):
    """Identity, also through a forwarding proxy (unsloth_zoo wraps Gemma 4's text config), whose
    vars() is the wrapped config's."""
    if config is other_config:
        return True
    if config is None or other_config is None:
        return False
    try:
        return vars(config) is vars(other_config)
    except TypeError:
        return False


def _flex_attn_impl_for(config, other_attn_implementation):
    """`flex_attention` for the decoder, `other_attn_implementation` for every other sub-config.

    None when that cannot be scoped: without the Transformers 4.57+ mapping form, a plain string
    would also move a VLM's vision tower.
    """
    text_config = _text_sub_config(config)
    if not _transformers_supports_attn_impl_mapping():
        return "flex_attention" if text_config is None else None
    if text_config is None:
        return "flex_attention"
    for field_name, child_config in _config_items(config):
        if (
            isinstance(field_name, str)
            and field_name.endswith("_config")
            and _is_same_config(child_config, text_config)
        ):
            return {"": other_attn_implementation, field_name: "flex_attention"}
    # An unnamed text sub-config: a plain string would move every sibling, so decline.
    return None


def _flex_preferred_attn_impl(
    config,
    model_class,
    decoder_impl = "flex_attention",
):
    """decoder_impl for the decoder, SDPA for SDPA-capable towers (UNSLOTH_VISION_TOWER_SDPA=0 turns that off)."""
    if os.environ.get("UNSLOTH_VISION_TOWER_SDPA", "1").strip() == "0":
        return decoder_impl
    if not _transformers_supports_attn_impl_mapping():
        return decoder_impl
    text_config = _text_sub_config(config)
    if text_config is None:
        return decoder_impl
    impl = {"": decoder_impl}
    for field_name, child_class in _sub_config_model_classes(config, model_class):
        child_config = _config_get(config, field_name, None)
        if child_config is None:
            continue
        # Named explicitly: Transformers leaves a sub-config the mapping omits at its current value.
        if _is_same_config(child_config, text_config):
            impl[field_name] = decoder_impl
        elif getattr(child_class, "_supports_sdpa", False) and not _is_sdpa_excluded(
            _config_get(child_config, "model_type", "")
        ):
            impl[field_name] = "sdpa"
    return impl if "sdpa" in impl.values() else decoder_impl


def _pre_ampere_frozen_tower_keeps_eager(model, finetune_vision_layers):
    """Frozen tower without flex goes back to eager for lower peak memory (Gemma 3 4B T4: 8.60 GiB eager vs 9.72 GiB SDPA). Returns whether it changed."""
    if finetune_vision_layers or os.environ.get("UNSLOTH_VISION_TOWER_SDPA", "").strip() == "1":
        return False
    config = getattr(model, "config", None)
    if (
        config is None
        or not _config_prefers_flex_attention(config)
        or _flex_attention_gpu_is_supported()
    ):
        return False
    text_config = _text_sub_config(config)
    if text_config is None or _config_get(text_config, "_attn_implementation", None) != "eager":
        return False
    changed = False
    for field_name in getattr(config, "sub_configs", None) or ("vision_config",):
        child_config = _config_get(config, field_name, None)
        if child_config is None or _is_same_config(child_config, text_config):
            continue
        if _config_get(child_config, "_attn_implementation", None) == "sdpa":
            # Attention reads config._attn_implementation per call, so this applies to the built model.
            child_config._attn_implementation = "eager"
            changed = True
    return changed


def _sibling_model_class_for_config(model_class, child_config):
    """Sibling PreTrainedModel for a tower the Auto classes do not register (Apertus 1.5 vision tokenizer)."""
    import sys

    module = sys.modules.get(getattr(model_class, "__module__", None) or "")
    if module is None:
        return None
    try:
        from transformers.modeling_utils import PreTrainedModel
    except Exception:
        return None
    config_type = type(child_config)
    candidates = []
    for value in vars(module).values():
        if (
            isinstance(value, type)
            and issubclass(value, PreTrainedModel)
            and getattr(value, "config_class", None) is config_type
        ):
            candidates.append(value)
    if not candidates:
        return None
    # Concrete model over its *PreTrainedModel base: the class Transformers validates.
    candidates.sort(key = lambda klass: (klass.__name__.endswith("PreTrainedModel"), klass.__name__))
    return candidates[0]


def _sub_config_model_classes(config, model_class = None):
    """(sub-config name, model class) for every tower Transformers builds from a sub-config."""
    try:
        from transformers import AutoModel, AutoModelForCausalLM
        mappings = (AutoModel._model_mapping, AutoModelForCausalLM._model_mapping)
    except Exception:
        return
    # Encoder-decoder composites (Donut, MusicGen) name their towers "encoder" / "decoder".
    declared = getattr(config, "sub_configs", None) or ()
    for field_name, child_config in _config_items(config):
        if not isinstance(field_name, str):
            continue
        if not (field_name.endswith("_config") or field_name in declared):
            continue
        if not hasattr(child_config, "model_type"):
            continue
        child_class = None
        for mapping in mappings:
            try:
                child_class = mapping[type(child_config)]
                break
            except Exception:
                continue
        if isinstance(child_class, (list, tuple)):
            child_class = child_class[0] if child_class else None
        if child_class is None and model_class is not None:
            child_class = _sibling_model_class_for_config(model_class, child_config)
        if child_class is not None:
            yield field_name, child_class


def _flash_unsupported_sub_configs(config, model_class = None):
    """{sub-config: fallback} for towers lacking flash, which Transformers rejects (LFM2-VL SigLIP2)."""
    out = {}
    for field_name, child_class in _sub_config_model_classes(config, model_class):
        if getattr(child_class, "_supports_flash_attn", False) or getattr(
            child_class, "_supports_flash_attn_2", False
        ):
            continue
        out[field_name] = "sdpa" if getattr(child_class, "_supports_sdpa", False) else "eager"
    return out


def _scoped_sdpa(config, model_class = None):
    """ "sdpa", or a mapping sending towers without SDPA to eager: a plain "sdpa" reaches every
    sub-config and Transformers rejects it there (MusicGen's EnCodec, VibeVoice-ASR's tokenizers)."""
    unsupported = {
        field_name: "eager"
        for field_name, child_class in _sub_config_model_classes(config, model_class)
        if not getattr(child_class, "_supports_sdpa", False)
    }
    if not unsupported:
        return "sdpa"
    if not _transformers_supports_attn_impl_mapping():
        return "eager"
    return {"": "sdpa", **unsupported}


def _scoped_flash_attention(
    config,
    supports_sdpa,
    model_class = None,
):
    if model_class is None:
        unsupported = _flash_unsupported_sub_configs(config)
    else:
        unsupported = _flash_unsupported_sub_configs(config, model_class)
    if not unsupported:
        return "flash_attention_2"
    if not _transformers_supports_attn_impl_mapping():
        # One plain value reaches every tower, so it must suit the weakest (Pixtral on 4.51).
        if not supports_sdpa or "eager" in unsupported.values():
            return "eager"
        return "sdpa"
    return {"": "flash_attention_2", **unsupported}


def _flex_support_anchor_class(model_class):
    """The architecture's own PreTrainedModel base, so `_supports_flex_attn` also covers the inner
    text model Transformers validates separately under a mapping."""
    try:
        from transformers.modeling_utils import PreTrainedModel
    except Exception:
        return model_class
    module_name = getattr(model_class, "__module__", "")
    anchor = model_class
    for klass in getattr(model_class, "__mro__", ()):
        if klass is PreTrainedModel:
            break
        if not isinstance(klass, type) or not issubclass(klass, PreTrainedModel):
            continue
        if getattr(klass, "__module__", "") == module_name:
            anchor = klass
    return anchor


def _modeling_module_is_interface_based(model_class):
    import sys

    module = sys.modules.get(getattr(model_class, "__module__", "") or "", None)
    if module is None:
        return False
    try:
        source = inspect.getsource(module)
    except Exception:
        return False
    return all(marker in source for marker in _FLEX_INTERFACE_MARKERS)


def _declares_flex_support(model_class):
    """The architecture's own `_supports_flex_attn`, or None when inherited. Not getattr:
    PreTrainedModel sets False for every model, which hides a deliberate opt-out."""
    try:
        from transformers.modeling_utils import PreTrainedModel
    except Exception:
        return None
    for klass in getattr(model_class, "__mro__", ()):
        if klass is PreTrainedModel:
            break
        if not isinstance(klass, type):
            continue
        if "_supports_flex_attn" in vars(klass):
            return vars(klass)["_supports_flex_attn"]
    return None


def _declares_no_sdpa(model_class):
    # An explicit `_supports_sdpa = False` below PreTrainedModel (MiMo-V2-Flash sinks) beats the zoo's source-level guess.
    try:
        from transformers.modeling_utils import PreTrainedModel
    except Exception:
        return False
    for klass in getattr(model_class, "__mro__", ()):
        if klass is PreTrainedModel:
            break
        if not isinstance(klass, type):
            continue
        if "_supports_sdpa" in vars(klass):
            return vars(klass)["_supports_sdpa"] is False
    return False


def _native_class_refuses_sdpa(model_class):
    # A transformers-shipped class whose _supports_sdpa resolves False (Mamba, FalconMamba inherit PreTrainedModel's
    # default): transformers raises on sdpa for it, so the zoo's registry-based "sdpa" guess must not win. Remote code keeps the guess.
    module = getattr(model_class, "__module__", None) or ""
    if not (module == "transformers" or module.startswith("transformers.")):
        return False
    return getattr(model_class, "_supports_sdpa", None) is False


def _model_class_supports_flash_attention(model_class):
    """Whether installed transformers lets this class dispatch flash attention."""
    if model_class is None:
        return False
    try:
        from transformers.modeling_utils import PreTrainedModel
    except Exception:
        PreTrainedModel = None
    new_flag_dispatched = PreTrainedModel is not None and hasattr(
        PreTrainedModel, "_supports_flash_attn"
    )
    if not _flash_attention_2_is_compatible(model_class):
        return False
    if new_flag_dispatched and not _flash_dispatch_reads_legacy_flag(PreTrainedModel):
        return bool(getattr(model_class, "_supports_flash_attn", False))
    return bool(
        getattr(model_class, "_supports_flash_attn_2", False)
        or getattr(model_class, "_supports_flash_attn", False)
    )


def _flash_attention_2_is_compatible(model_class):
    # transformers 5 silently rewrites flash_attention_2 to compatible[0] (_check_and_adjust_attn_implementation).
    compatible = getattr(model_class, "_compatible_flash_implementations", None)
    if not isinstance(compatible, (list, tuple)) or not compatible:
        return True
    if any(str(name).split("|")[-1] == "flash_attention_2" for name in compatible):
        return True
    return _flash_implementation_available(str(compatible[0]).split("|")[-1])


def _flash_implementation_available(name):
    try:
        from transformers.utils import import_utils
    except Exception:
        return False
    checks = {
        "flash_attention_3": "is_flash_attn_3_available",
        "flash_attention_4": "is_flash_attn_4_available",
    }
    if name in checks:
        check = getattr(import_utils, checks[name], None)
        try:
            return bool(check()) if check is not None else False
        except Exception:
            return False
    if "/" in name:
        check = getattr(import_utils, "is_kernels_available", None)
        try:
            return bool(check()) if check is not None else False
        except Exception:
            return False
    return False


def _flash_dispatch_reads_legacy_flag(PreTrainedModel) -> bool:
    # Read from source: later versions keep the legacy name only in the error message.
    import inspect
    for name in ("_flash_attn_can_dispatch", "_flash_attn_2_can_dispatch"):
        check = getattr(PreTrainedModel, name, None)
        if check is None:
            continue
        try:
            source = inspect.getsource(check)
        except (OSError, TypeError):
            return False
        return any(
            "_supports_flash_attn_2" in line and line.lstrip().startswith("if not")
            for line in source.splitlines()
        )
    return False


def _enable_flex_attention_support(model_class, model_type = ""):
    """Set `_supports_flex_attn` on an interface-based architecture that leaves it unset (qwen3_5,
    qwen3_5_moe). Returns True when flex is now permitted."""
    if model_class is None:
        return False
    if os.environ.get("UNSLOTH_ENABLE_FLEX_ATTENTION", "1") == "0":
        return False
    if _is_flex_excluded(str(model_type).lower()):
        return False
    if not _modeling_module_is_interface_based(model_class):
        return False
    if _declares_flex_support(model_class) is False:
        # A deliberate opt-out, e.g. T5Gemma2, whose custom masks cannot merge under flex.
        return False
    anchor = _flex_support_anchor_class(model_class)
    key = f"{getattr(anchor, '__module__', '')}.{getattr(anchor, '__name__', '')}"
    if key not in _FLEX_SUPPORT_FORCED:
        try:
            anchor._supports_flex_attn = True
        except Exception:
            return False
        _FLEX_SUPPORT_FORCED.add(key)
    return True


# Inductor's head_dim 256 flex template; with less, Gemma 3's flex backward is wrong (#14439).
_FLEX_TEMPLATE_HEAD_DIM_256_SHARED_MEMORY = 151552


def _flex_attention_runs_float32(dtype):
    """Attention runs in float32: a float32 load, or Gemma 3 / 4 under UNSLOTH_FORCE_FLOAT32."""
    return dtype is torch.float32 or os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1"


def _flex_preferred_fits(config, dtype = None):
    """False when a visible CUDA card lacks that shared memory; fails open on ROCm / no CUDA."""
    head_dim = _text_attention_head_dim(config)
    if head_dim is None or not (
        _SDPA_FLASH_MAX_HEAD_DIM < head_dim <= _FLEX_KERNEL_OPTIONS_SAFE_HEAD_DIM
    ):
        return True
    try:
        if getattr(torch.version, "hip", None) or not torch.cuda.is_available():
            return True
        # sm86 / sm89 / sm120, torch >= 2.10: small tiles fit 2-byte dtypes only; fp32 (or forced fp32) overflows smem.
        if _flex_small_smem_device_ok():
            return not _flex_attention_runs_float32(dtype)
        return all(
            torch.cuda.get_device_properties(index).shared_memory_per_block_optin
            >= _FLEX_TEMPLATE_HEAD_DIM_256_SHARED_MEMORY
            for index in range(torch.cuda.device_count())
        )
    except Exception:
        return True


def _flex_float32_compile_too_slow(config, dtype = None):
    """True when attention runs in float32 above head_dim 128: Inductor then takes minutes per flex
    kernel (B200, torch 2.15, head_dim 256: 174 s forward, 211 s with backward, against 7 s / 16 s
    in bf16), and a model compiles several, so the load looks hung. SDPA / eager are used instead;
    UNSLOTH_FLEX_ATTENTION_FOR_LARGE_HEAD_DIM=1 or an explicit flex_attention request keeps flex."""
    if not _flex_attention_runs_float32(dtype):
        return False
    if _flex_large_head_dim_override() is True:
        return False
    head_dim = _text_attention_head_dim(config)
    return head_dim is not None and head_dim > _SDPA_FLASH_MAX_HEAD_DIM


def _supports_flex_attention(
    model_class,
    config,
    model_type,
    dtype = None,
    automatic = True,
    assume_flag = False,
):
    if os.environ.get("UNSLOTH_ENABLE_FLEX_ATTENTION", "1") == "0":
        return False
    if not assume_flag and not getattr(model_class, "_supports_flex_attn", False):
        return False
    if _is_flex_excluded(model_type):
        return False
    if not _flex_attention_gpu_is_supported():
        return False
    if _config_prefers_flex_attention(config) and not _flex_preferred_fits(config, dtype):
        return False
    # A compile-time preference for automatic selection only: an explicit flex request keeps flex.
    if automatic and _flex_float32_compile_too_slow(config, dtype):
        return False
    for attention_config in _iter_attention_configs(config):
        attention_dropout = _config_get(attention_config, "attention_dropout", 0) or 0
        if attention_dropout != 0:
            return False
    try:
        from transformers.utils.import_utils import is_torch_flex_attn_available
        return is_torch_flex_attn_available()
    except Exception:
        return False


def _config_items(config):
    if isinstance(config, dict):
        return config.items()
    if hasattr(config, "__dict__"):
        return vars(config).items()
    return ()


def _config_get(
    config,
    field_name,
    default = None,
):
    try:
        if isinstance(config, dict):
            return config.get(field_name, default)
        return getattr(config, field_name, default)
    except Exception:
        # transformers 5.x heterogeneous configs (Gemma 3n / Gemma 4, anything with per_layer_config) raise AmbiguousGlobalPerLayerAttributeError, not AttributeError, on a global read of a per-layer field, so a getattr default does not cover it; this killed model load on 5.15.0. Not caught by name: the class does not exist on 4.x.
        return default


def _get_per_layer_values(config, field_name):
    """Per-layer values for `field_name`; empty for homogeneous or 4.x configs."""
    per_layer = _config_get(config, "per_layer_config", None)
    if per_layer is None or isinstance(per_layer, (str, bytes)):
        return []
    # Three shapes: a live _PerLayerConfigView (a Sequence), the to_dict/config.json mapping of zero-padded layer index to overrides, and Unsloth's SimpleNamespace wrap. Iterating a mapping walks the indices, so the probe would answer 256 where the object form answers 512.
    if isinstance(per_layer, dict):
        per_layer = list(per_layer.values())
    else:
        try:
            iter(per_layer)
        except TypeError:
            # `iter`, not `__iter__`: the view may be an old-style sequence with only __getitem__.
            per_layer = list(vars(per_layer).values()) if hasattr(per_layer, "__dict__") else []
    values = []
    try:
        for layer_config in per_layer:
            value = _config_get(layer_config, field_name, None)
            if value is not None:
                values.append(value)
    except Exception:
        return values
    return values


def _config_set(config, field_name, value):
    if isinstance(config, dict):
        config[field_name] = value
    elif config is not None:
        setattr(config, field_name, value)


def set_task_config_attr(config, field_name, value):
    _config_set(config, field_name, value)
    text_config = None
    if isinstance(config, dict):
        text_config = config.get("text_config", None)
    elif config is not None:
        get_text_config = getattr(config, "get_text_config", None)
        if callable(get_text_config):
            try:
                text_config = get_text_config()
            except Exception:
                text_config = None
        if text_config is None:
            text_config = getattr(config, "text_config", None)
    if (
        text_config is not None
        and text_config is not config
        and (isinstance(text_config, dict) or hasattr(text_config, "__dict__"))
    ):
        _config_set(text_config, field_name, value)


def _iter_attention_configs(config, seen = None):
    if config is None or (not isinstance(config, dict) and not hasattr(config, "__dict__")):
        return
    if seen is None:
        seen = set()
    config_id = id(config)
    if config_id in seen:
        return
    seen.add(config_id)
    yield config

    for field_name, child_config in _config_items(config):
        if not isinstance(field_name, str) or not field_name.endswith("_config"):
            continue
        if isinstance(child_config, dict) or hasattr(child_config, "__dict__"):
            yield from _iter_attention_configs(child_config, seen)


def _collect_attention_head_dims(config):
    explicit_head_dims = []

    for field_name in (
        "head_dim",
        "global_head_dim",
        "local_head_dim",
        "kv_head_dim",
    ):
        # Per-layer first: on a heterogeneous config the global read refuses, and no head dim reads as "no reason to disable Flash Attention" on exactly the models that may exceed its ceiling.
        candidates = _get_per_layer_values(config, field_name)
        candidates.append(_config_get(config, field_name, None))
        for value in candidates:
            if isinstance(value, int) and value > 0:
                explicit_head_dims.append(value)

    if len(explicit_head_dims) != 0:
        return explicit_head_dims

    head_dims = []

    hidden_size_names = ("hidden_size", "d_model", "embed_dim", "dim")
    num_heads_names = ("num_attention_heads", "num_heads", "n_heads")
    for hidden_size_name in hidden_size_names:
        hidden_size = _config_get(config, hidden_size_name, None)
        if not isinstance(hidden_size, int) or hidden_size <= 0:
            continue
        for num_heads_name in num_heads_names:
            num_heads = _config_get(config, num_heads_name, None)
            if isinstance(num_heads, int) and num_heads > 0 and (hidden_size % num_heads) == 0:
                head_dims.append(hidden_size // num_heads)

    return head_dims


def _get_max_attention_head_dim(config):
    head_dims = []
    for attention_config in _iter_attention_configs(config):
        head_dims.extend(_collect_attention_head_dims(attention_config))
    return max(head_dims) if len(head_dims) != 0 else None


def _get_flash_attention_disable_reason(config):
    model_type = _config_get(config, "model_type", "").lower()
    if _is_flash_excluded(model_type):
        if model_type == "mllama":
            return "mllama vision and cross attention do not run under Flash Attention 2"
        return f"{model_type} uses custom sink attention kernels"
    max_head_dim = _get_max_attention_head_dim(config)
    if max_head_dim is not None and max_head_dim > _FLASH_ATTENTION_MAX_HEAD_DIM:
        return (
            f"max attention head dim {max_head_dim} exceeds the Flash Attention 2 "
            f"limit of {_FLASH_ATTENTION_MAX_HEAD_DIM}"
        )
    return None


def _is_flash_attention_requested(attn_implementation):
    return isinstance(attn_implementation, str) and attn_implementation.startswith(
        "flash_attention"
    )


def _disable_flash_attention_if_needed(
    config,
    attn_implementation = None,
    supports_sdpa = False,
    supports_flex_attention = False,
    would_use_flash_attention = False,
    disable_reason = None,
    honor_config_attn_implementation = True,
):
    if disable_reason is None:
        disable_reason = _get_flash_attention_disable_reason(config)
    if disable_reason is None:
        return attn_implementation

    # Only an implementation passed by the caller is an explicit request: config values are synthesized by the loaders or come from Transformers defaults.
    explicit_request = attn_implementation

    # A per-sub-config mapping keeps the entries a scalar request would keep; flash and excluded backends take the fallback.
    if isinstance(explicit_request, dict):
        excluded_model_type = _config_get(config, "model_type", "").lower()

        def _needs_fallback(impl):
            if _is_flash_attention_requested(impl):
                return True
            if impl == "sdpa":
                return _is_sdpa_excluded(excluded_model_type)
            if impl == "flex_attention":
                return not supports_flex_attention
            return False

        fallback = _disable_flash_attention_if_needed(
            config,
            supports_sdpa = supports_sdpa,
            supports_flex_attention = supports_flex_attention,
            would_use_flash_attention = any(
                _is_flash_attention_requested(v) for v in explicit_request.values()
            ),
            disable_reason = disable_reason,
            honor_config_attn_implementation = False,
        )

        def _fallback_for(key):
            if isinstance(fallback, dict):
                return fallback.get(key, fallback.get("", "eager"))
            return fallback

        return _set_attn_impl(
            config,
            {
                k: (_fallback_for(k) if _needs_fallback(v) else v)
                for k, v in explicit_request.items()
            },
        )

    # Off for a float32 load: with no flash-specific reason the config never steered the choice, so a config-seeded "eager" must not drag an fp32 load from sdpa down to eager.
    requested_attn_implementation = attn_implementation
    if honor_config_attn_implementation:
        if requested_attn_implementation is None:
            requested_attn_implementation = _config_get(config, "_attn_implementation", None)
        if requested_attn_implementation is None:
            requested_attn_implementation = _config_get(config, "attn_implementation", None)

    if requested_attn_implementation == "eager":
        return _set_attn_impl(config, "eager")

    model_type = _config_get(config, "model_type", "")

    # The disable reason is flash-specific, so honor an explicit non-flash request. SDPA is honored unless known-broken, flex only when supports_flex_attention accepts it, so an explicit request cannot select a backend the repo marks as wrong.
    if explicit_request == "sdpa" and not _is_sdpa_excluded(model_type.lower()):
        return _set_attn_impl(config, "sdpa")
    if explicit_request == "flex_attention" and supports_flex_attention:
        return _set_attn_impl(config, "flex_attention")

    if supports_sdpa:
        fallback_attn_implementation = "sdpa"
    elif supports_flex_attention:
        fallback_attn_implementation = "flex_attention"
    else:
        fallback_attn_implementation = "eager"
    # Only replaces an sdpa fallback; flex and eager fallbacks are left alone.
    if (
        fallback_attn_implementation == "sdpa"
        and supports_flex_attention
        and _prefers_flex_for_head_dim(config)
    ):
        _flex_fallback = _flex_attn_impl_for(config, "sdpa")
        if _flex_fallback is not None:
            fallback_attn_implementation = _flex_fallback
    if _is_flash_attention_requested(requested_attn_implementation) or would_use_flash_attention:
        logged_attn_implementation = (
            requested_attn_implementation
            if _is_flash_attention_requested(requested_attn_implementation)
            else "flash_attention_2"
        )
        fallback_label = _attn_impl_label(fallback_attn_implementation)
        warning_key = (
            model_type,
            logged_attn_implementation,
            fallback_label,
            disable_reason,
        )
        if warning_key not in _FLASH_ATTENTION_DISABLED_WARNED:
            _FLASH_ATTENTION_DISABLED_WARNED.add(warning_key)
            print(
                f"Unsloth: `{logged_attn_implementation}` is not supported "
                f"for `{model_type}` because {disable_reason} - "
                f"defaulting to `{fallback_label}`."
            )

    return _set_attn_impl(config, fallback_attn_implementation)


def _attn_impl_label(impl):
    """A printable, hashable name for an attention implementation, which may be a mapping."""
    if isinstance(impl, dict):
        named = [v for k, v in impl.items() if k != ""]
        if len(set(named)) == 1:
            return named[0]
        return ", ".join(f"{k or 'default'}={v}" for k, v in impl.items())
    return impl


def _undeclared_nested_configs(config):
    """Nested configs outside `sub_configs`, which transformers' attn setter never reaches (Nemotron-Omni `llm_config`)."""
    try:
        from transformers import PretrainedConfig
    except Exception:
        return []
    if not isinstance(config, PretrainedConfig):
        return []
    # Read from the instance: DPT / DETR / VitMatte on 4.57 define `sub_configs` as a property.
    declared = getattr(config, "sub_configs", None)
    declared = set(declared) if isinstance(declared, dict) else set()
    return [
        value
        for name, value in vars(config).items()
        if name not in declared and value is not config and isinstance(value, PretrainedConfig)
    ]


def _sync_baked_attn_impl(config, previous, impl):
    # Remote __init__ bakes its flash default into nested configs; follow the top value over stale or flash copies.
    if not isinstance(impl, str):
        return
    for nested in _undeclared_nested_configs(config):
        current = getattr(nested, "_attn_implementation", None)
        if (
            current is not None
            and current != impl
            and (
                current == previous
                or (
                    _is_flash_attention_requested(current)
                    and not _is_flash_attention_requested(impl)
                )
            )
        ):
            _write_attn_impl(nested, impl)
        if isinstance(getattr(nested, "use_flash_attn", None), bool):
            nested.use_flash_attn = _is_flash_attention_requested(impl)


def _write_attn_impl(config, impl):
    previous = _config_get(config, "_attn_implementation", None)
    _config_set(config, "_attn_implementation", impl)
    if isinstance(config, dict) or hasattr(config, "attn_implementation"):
        _config_set(config, "attn_implementation", impl)
    _sync_baked_attn_impl(config, previous, impl)


def _set_attn_impl(config, impl):
    if config is None:
        return impl
    if isinstance(impl, dict):
        # `""` is Transformers' key for the top level and every unnamed sub-config.
        default_impl = impl.get("")
        if default_impl is not None:
            _write_attn_impl(config, default_impl)
        for field_name, sub_impl in impl.items():
            if field_name == "":
                continue
            sub_config = _config_get(config, field_name, None)
            if sub_config is not None:
                _write_attn_impl(sub_config, sub_impl)
        return impl
    _write_attn_impl(config, impl)
    return impl


def _cuda_index(placement):
    """CUDA index of a device-map placement, or None for cpu / disk offload."""
    if isinstance(placement, int):
        return placement
    try:
        device = torch.device(placement)
    except (RuntimeError, TypeError):
        return None
    if device.type != "cuda":
        return None
    # A bare "cuda" means the current device, which a framework may have moved off device 0.
    return torch.cuda.current_device() if device.index is None else device.index


def _attention_placements(model, device_map):
    """Device-map keys that run attention: each attention module's longest-prefix entry, plus entries inside
    one (a fine-grained map can place q_proj alone). An unresolvable key counts."""
    keys = sorted((k for k in device_map if isinstance(k, str)), key = len, reverse = True)
    out = set()
    for key in keys:
        try:
            model.get_submodule(key)
        except Exception:
            out.add(key)
    for name, module in model.named_modules():
        if not name or "attention" not in type(module).__name__.lower():
            continue
        owner = next((k for k in keys if k == "" or name == k or name.startswith(k + ".")), None)
        if owner is not None:
            out.add(owner)
        out.update(k for k in keys if k.startswith(name + "."))
    return out


def _pre_ampere_cuda_devices(model):
    """CUDA indices that Flash Attention 2 cannot run on (sm < 80) and that the loaded `hf_device_map`
    puts attention layers on. An `lm_head` or embedding alone there never calls flash."""
    device_map = getattr(model, "hf_device_map", None)
    if DEVICE_TYPE != "cuda" or not isinstance(device_map, dict):
        return []
    try:
        indices = {k: _cuda_index(v) for k, v in device_map.items()}
        pre_ampere = {
            i
            for i in set(indices.values())
            if i is not None and torch.cuda.get_device_capability(i)[0] < 8
        }
    except Exception:
        return []
    if not pre_ampere:
        return []  # same-generation hosts never walk the modules
    attention = _attention_placements(model, device_map)
    return sorted({indices[k] for k in attention if indices.get(k) in pre_ampere})


def _placed_gpu_indices(model, live = False):
    """GPU indices a loaded model's weights sit on: its hf_device_map, else every parameter's device
    (an extracted text core carries no hf_device_map but may still span cards). live: the map plus
    the parameters, since a later .to() / Trainer placement moves weights without updating the map."""
    indices = set()
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict):
        indices = {i for i in (_cuda_index(v) for v in device_map.values()) if i is not None}
        if not live:
            return indices
    return indices | _param_gpu_indices(model)


def _param_gpu_indices(model):
    """GPU indices the parameters sit on now (a stale hf_device_map entry is not one)."""
    indices = set()
    try:
        devices = {p.device for p in model.parameters()}
    except Exception:
        return indices
    current = None
    for device in devices:
        if device.type != "cuda":
            continue
        if device.index is None:
            if current is None:
                current = torch.cuda.current_device()
            indices.add(current)
        else:
            indices.add(device.index)
    return indices


def _bf16_weights_on(model, indices):
    try:
        current = None
        for p in model.parameters():
            if p.dtype != torch.bfloat16 or p.device.type != "cuda":
                continue
            index = p.device.index
            if index is None:
                if current is None:
                    current = torch.cuda.current_device()
                index = current
            if indices is None or index in indices:
                return torch.bfloat16
    except Exception:
        pass
    return None


def _trainer_amp_bf16(trainer):
    """True when the Trainer autocasts to bf16, even over fp32 weights."""
    try:
        if getattr(getattr(trainer, "args", None), "bf16", False) is True:
            return True
        return str(getattr(getattr(trainer, "accelerator", None), "mixed_precision", "")) == "bf16"
    except Exception:
        return False


def _trainer_replicas(trainer):
    """Cards DataParallel replicates onto (n_gpu > 1: every visible one); none for 8-bit models."""
    try:
        if getattr(getattr(trainer, "model", None), "is_loaded_in_8bit", False):
            return ()
        n_gpu = getattr(getattr(trainer, "args", None), "n_gpu", 1)
        return tuple(range(n_gpu)) if type(n_gpu) is int and n_gpu > 1 else ()
    except Exception:
        return ()


def _unsloth_check_live_placement(trainer):
    model = getattr(trainer, "model", None)
    if model is None:
        return
    try:
        check_mixed_gpu_placement(
            model,
            live = True,
            amp_bf16 = _trainer_amp_bf16(trainer),
            replicas = _trainer_replicas(trainer),
        )
    except UnsupportedBf16PlacementError:
        raise
    except Exception:
        pass


class UnsupportedBf16PlacementError(RuntimeError):
    """bf16 weights on a gfx10 card: train-start hooks re-raise it instead of swallowing it."""


def check_mixed_gpu_placement(
    model,
    dtype = None,
    live = False,
    amp_bf16 = False,
    replicas = (),
):
    """bf16 and the compile switches answer for the current device; check where the load really
    put the weights. A card that cannot compile turns Dynamo off before the first forward, and
    bf16 weights on a card without bf16 get a warning. A sole current-device placement is checked
    too: the current device may have changed since import; live=True also reads the parameters."""
    single = DEVICE_COUNT <= 1
    if DEVICE_TYPE not in ("cuda", "hip") or (single and DEVICE_TYPE != "hip"):
        return
    replicas = set(replicas) if DEVICE_TYPE == "hip" else set()
    indices = sorted(_placed_gpu_indices(model, live = live) | replicas)
    if not indices:
        return

    def _name(i):
        try:
            return f"GPU {i} ({torch.cuda.get_device_name(i)})"
        except Exception:
            return f"GPU {i}"

    try:
        if DEVICE_TYPE == "hip":
            # Per card: one unreadable card must not hide a gfx10 beside it (#7922).
            archs = {}
            for i in indices:
                try:
                    archs[i] = getattr(torch.cuda.get_device_properties(i), "gcnArchName", "")
                except Exception:
                    archs[i] = ""
            no_compile = [i for i in indices if arch_breaks_compile(archs[i])]
            no_bf16 = [i for i in indices if arch_lacks_bf16(archs[i])]
        else:
            caps = {i: tuple(torch.cuda.get_device_capability(i)) for i in indices}
            no_compile = [i for i in indices if caps[i][0] < 7]
            no_bf16 = [i for i in indices if caps[i][0] < 8]
    except Exception:
        return
    import torch._dynamo as torch_dynamo

    if (
        no_compile
        and not single
        and not torch_dynamo.config.disable
        and apply_pre_volta_compile_workaround(0)
    ):
        print(
            f"Unsloth: the model has layers on {', '.join(map(_name, no_compile))}, which cannot run "
            "torch.compile, so training runs without it."
        )
    if no_bf16 and dtype is None and live:
        # A replica holds every parameter, so any bf16 one counts.
        dtype = _bf16_weights_on(model, None if replicas & set(no_bf16) else set(no_bf16))
    if no_bf16 and live and amp_bf16 and DEVICE_TYPE == "hip":
        running = replicas | _param_gpu_indices(model)
        running = [i for i in no_bf16 if i in running]
        if running:
            no_bf16, dtype = running, torch.bfloat16
    if no_bf16 and dtype == torch.bfloat16 and DEVICE_TYPE == "hip":
        # gfx10 has no bf16 dot: Triton ends the process with no Python error (#7922), so stop here.
        raise UnsupportedBf16PlacementError(
            f"Unsloth: the model has bfloat16 layers on {', '.join(map(_name, no_bf16))}, which has "
            "no bfloat16 and crashes in Triton. Load with dtype = torch.float16 and train with "
            "fp16 = True, or hide that GPU with HIP_VISIBLE_DEVICES."
        )
    if no_bf16 and dtype == torch.bfloat16:
        print(
            f"Unsloth: the model has bfloat16 layers on {', '.join(map(_name, no_bf16))}, which has "
            "no native bfloat16, so they run slowly. Load with dtype = torch.float16, or keep the "
            "model on bfloat16 GPUs with CUDA_VISIBLE_DEVICES."
        )


def fall_back_from_flash_attention_on_pre_ampere(model):
    """Device 0 chose Flash Attention 2; switch to SDPA (or eager) when the device map also put attention
    layers on a pre-Ampere card, where every flash call would raise. Same-generation hosts never change."""
    if not HAS_FLASH_ATTENTION:
        return False
    pre_ampere = _pre_ampere_cuda_devices(model)
    if not pre_ampere:
        return False
    model_class = type(model)
    # Same SDPA eligibility as resolve_attention_implementation: a known-wrong SDPA stays on eager.
    class_sdpa = getattr(model_class, "_supports_sdpa", False) and not _declares_no_sdpa(
        model_class
    )
    configs, seen = [], set()

    def _collect(config):
        if config is None or id(config) in seen:
            return
        seen.add(id(config))
        configs.append(config)
        for key in getattr(config, "sub_configs", None) or ():
            _collect(getattr(config, key, None))

    for module in model.modules():
        _collect(getattr(module, "config", None))
    flash = [
        config
        for config in configs
        if str(_config_get(config, "_attn_implementation", None) or "").startswith(
            "flash_attention"
        )
    ]
    if not flash:
        return False

    def _sdpa_ok(config):
        model_type = (_config_get(config, "model_type", "") or "").lower()
        # SDPA cannot apply an attention-logit softcap (Gemma 2), so those stay exact on eager.
        softcap = _config_get(config, "attn_logit_softcapping", None)
        # A tower already on eager (no SDPA, e.g. DonutSwin) must keep it.
        eager = _config_get(config, "_attn_implementation", None) == "eager"
        return not _is_sdpa_excluded(model_type) and not softcap and not eager

    try:
        from transformers.modeling_utils import PreTrainedModel
    except Exception:
        PreTrainedModel = ()
    towers_sdpa = all(
        getattr(type(m), "_supports_sdpa", False) and not _declares_no_sdpa(type(m))
        for m in model.modules()
        if isinstance(m, PreTrainedModel)
    )
    # One answer for the whole tree, decided before any write: a composite's setter recurses into
    # its children, so a parent rewritten to sdpa would carry a softcapped child with it.
    ok = class_sdpa and towers_sdpa and all(_sdpa_ok(c) for c in configs)
    changed = "sdpa" if ok else "eager"
    for config in flash:
        _write_attn_impl(config, changed)
    if changed:
        print(
            f"Unsloth: Layers were placed on cuda:{pre_ampere[0]}, which cannot run Flash Attention 2 "
            f"(compute capability below 8.0), so the model uses {changed} attention instead."
        )
    return bool(changed)


_REMOTE_CODE_HUB_KWARGS = (
    "revision",
    "code_revision",
    "token",
    "cache_dir",
    "local_files_only",
    "force_download",
    "proxies",
)


def _resolve_remote_model_class(auto_model, config, **hub_kwargs):
    """Remote-code class `auto_model` would build for `config`, or None when native.
    Auto mapping keys on config class name, so a remote `NemotronHConfig` would resolve native."""
    if hub_kwargs.get("trust_remote_code", None) is False:
        return None
    auto_name = getattr(auto_model, "__name__", None)
    auto_map = getattr(config, "auto_map", None)
    if not auto_name or not isinstance(auto_map, dict) or auto_name not in auto_map:
        return None
    if not str(getattr(type(config), "__module__", "")).startswith("transformers_modules"):
        return None
    class_ref = auto_map[auto_name]
    if not isinstance(class_ref, str) or "." not in class_ref:
        return None
    repo_id = getattr(config, "_name_or_path", None) or getattr(config, "name_or_path", None)
    full_ref = class_ref
    cross_repo = "--" in class_ref
    if cross_repo:
        _, class_ref = class_ref.split("--", 1)
    module_name, class_name = class_ref.rsplit(".", 1)
    # These may replace an already imported sibling module (revision = code revision same-repo).
    if (
        not cross_repo
        and not hub_kwargs.get("force_download", False)
        and not hub_kwargs.get("code_revision", None)
        and not hub_kwargs.get("revision", None)
    ):
        config_module = str(type(config).__module__)
        try:
            import importlib

            sibling = importlib.import_module(f"{config_module.rsplit('.', 1)[0]}.{module_name}")
            klass = getattr(sibling, class_name, None)
            if isinstance(klass, type):
                return klass
        except Exception:
            pass
    if not repo_id or not hub_kwargs.get("trust_remote_code", None):
        return None
    try:
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        passed = {
            k: v for k, v in hub_kwargs.items() if k in _REMOTE_CODE_HUB_KWARGS and v is not None
        }
        # Same call as from_pretrained, so `revision` applies only to same-repo code.
        klass = get_class_from_dynamic_module(full_ref, repo_id, **passed)
        return klass if isinstance(klass, type) else None
    except Exception:
        return None


def resolve_model_class(auto_model, config, **hub_kwargs):
    remote_class = _resolve_remote_model_class(auto_model, config, **hub_kwargs)
    if remote_class is not None:
        return remote_class
    mapping = getattr(auto_model, "_model_mapping", {})
    try:
        result = mapping[config.__class__]
    except Exception:
        result = None
        for key in list(getattr(mapping, "_model_mapping", {})):
            try:
                config_class = mapping._load_attr_from_module(key, mapping._config_mapping[key])
                if isinstance(config, config_class):
                    result = mapping._load_attr_from_module(key, mapping._model_mapping[key])
                    break
            except Exception:
                continue
        if result is None:
            for extra_cls, extra_model in getattr(mapping, "_extra_content", {}).items():
                try:
                    if isinstance(config, extra_cls):
                        result = extra_model
                        break
                except Exception:
                    continue
        if result is None:
            return None
    return result[0] if isinstance(result, (list, tuple)) else result


@functools.lru_cache(maxsize = None)
def _auto_loader_prefers_explicit_local_code():
    """5 lets a class registered for the exact config class beat auto_map; 4.x never does."""
    try:
        import inspect
        from transformers.models.auto.auto_factory import _BaseAutoModelClass
        return "explicit_local_code" in inspect.getsource(_BaseAutoModelClass.from_pretrained)
    except Exception:
        return True


_REMOTE_CLASS_HUB_OPTIONS = ("code_revision", "cache_dir", "proxies", "force_download")


def resolve_remote_code_model_class(
    auto_model,
    config,
    model_name,
    trust_remote_code = False,
    **hub_kwargs,
):
    """(True, cls) if the load builds the remote class, (True, None) if unfetchable, else (False, None); `resolve_model_class` matches by NAME and misses remote shadows (Trinity-Large)."""
    if not trust_remote_code or config is None or model_name is None:
        return False, None
    auto_map = getattr(config, "auto_map", None)
    auto_name = getattr(auto_model, "__name__", None)
    if not isinstance(auto_map, dict) or auto_name not in auto_map:
        return False, None
    # Exact match only, as transformers checks `type(config) in cls._model_mapping`.
    try:
        mapping = auto_model._model_mapping
        if type(config) in mapping and _auto_loader_prefers_explicit_local_code():
            from transformers.models.auto.auto_factory import _get_model_class
            local_class = _get_model_class(config, mapping)
            if not (getattr(local_class, "__module__", "") or "").startswith("transformers."):
                return False, None
    except Exception:
        pass
    class_ref = auto_map[auto_name]
    if isinstance(class_ref, (list, tuple)):
        class_ref = class_ref[0]
    if not isinstance(class_ref, str):
        return True, None
    try:
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        hub_kwargs = {k: v for k, v in hub_kwargs.items() if v is not None}
        return True, get_class_from_dynamic_module(class_ref, model_name, **hub_kwargs)
    except Exception:
        return True, None


def attention_class_for_load(model_class, builds_remote_class, remote_class, supports_sdpa):
    """A remote class replaces only a native class it shadows; otherwise it may only rule sdpa out, so remote code that already loaded keeps its attention route."""
    if not builds_remote_class:
        return model_class, supports_sdpa
    if model_class is None and remote_class is None:
        return None, supports_sdpa
    return (
        remote_class if model_class is not None else None,
        bool(supports_sdpa) and bool(getattr(remote_class, "_supports_sdpa", False)),
    )


def _is_family_text_decoder(parent_model_type, text_model_type):
    # True only for the family's own text variant (gemma3 -> gemma3_text); a generic reused decoder (llava -> llama) would load random weights, so keep the full model.
    return bool(parent_model_type) and str(text_model_type).startswith(parent_model_type)


def _get_text_only_config(model_config, model_name):
    # Text sub-config of a vision-language config so FastLanguageModel skips the vision tower (#5816).
    text_config = None
    if hasattr(model_config, "get_text_config"):
        text_config = model_config.get_text_config()
    if text_config is None:
        text_config = getattr(model_config, "text_config", None)
    if text_config is None:
        raise ValueError(f"Cannot load {model_name} as text-only; use FastVisionModel")
    # unsloth_zoo's Gemma-4 proxy (__slots__) refuses new attrs and resolve_model_class cannot map it; unwrap.
    try:
        text_config = object.__getattribute__(text_config, "_real")
    except AttributeError:
        pass
    # Carry over quantization_config; copy first, since get_text_config() shares the parent's object.
    qc = getattr(model_config, "quantization_config", None)
    copied = False
    if qc is not None and getattr(text_config, "quantization_config", None) is None:
        text_config = copy.copy(text_config)
        copied = True
        text_config.quantization_config = _remap_text_only_skip_modules(qc)
    # FP8 tables recorded by a saved ModelOpt MIXED_PRECISION load (modelopt_nvfp4); names are remapped there.
    tables = getattr(model_config, "unsloth_fp8_embedding_tables", None)
    if (
        isinstance(tables, (list, tuple))
        and tables
        and getattr(text_config, "unsloth_fp8_embedding_tables", None) is None
    ):
        if not copied:
            text_config = copy.copy(text_config)
        text_config.unsloth_fp8_embedding_tables = list(tables)
    return text_config


def _remap_text_only_skip_modules(qc):
    # Remap llm_int8_skip_modules off the VLM wrapper prefix (language_model.model.* -> model.*) after text-only stripping, and drop vision/audio entries (#5816).
    is_dict = isinstance(qc, dict)
    skip = (
        qc.get("llm_int8_skip_modules") if is_dict else getattr(qc, "llm_int8_skip_modules", None)
    )
    if not skip:
        return qc
    remapped = []
    for name in skip:
        for pref in (
            "language_model.model.",
            "model.language_model.",
            "language_model.",
        ):
            if name.startswith(pref):
                name = (
                    ("model." + name[len(pref) :])
                    if pref != "language_model."
                    else name[len(pref) :]
                )
                break
        if name.startswith(
            (
                "vision_tower",
                "multi_modal_projector",
                "audio_tower",
                "modality_projection",
            )
        ):
            continue
        remapped.append(name)
    remapped = list(dict.fromkeys(remapped))
    qc = dict(qc) if is_dict else copy.copy(qc)
    if is_dict:
        qc["llm_int8_skip_modules"] = remapped
    else:
        qc.llm_int8_skip_modules = remapped
    return qc


def _get_text_only_key_mapping(parent_config, text_config):
    # transformers >= 5 stopped stripping the VLM wrapper prefix (base_model_prefix went language_model -> model), so remap text weights onto the decoder keys. None on tf <5, which still strips and would break the load with a mapping (#5816).
    if Version(transformers_version) < Version("5.0.0"):
        return None
    if not _is_family_text_decoder(
        getattr(parent_config, "model_type", ""),
        getattr(text_config, "model_type", ""),
    ):
        return None
    return {
        r"^language_model\.model\.": "model.",
        r"^model\.language_model\.": "model.",
        r"^language_model\.lm_head\.": "lm_head.",
    }


_TEXT_ONLY_PARENT_MODEL_TYPES = {}
# Per-thread, set only during one text-only `get_model_conversion_mapping` call.
_TEXT_ONLY_LOOKUP_OVERRIDES = threading.local()
_TEXT_ONLY_PREFIX_RENAME = r"^language_model\.model\."


def _parent_conversions_for_text_only(parent_model_type):
    """VLM conversions a decoder-only load needs, minus start-anchored prefix renames the text-only key_mapping replaces."""
    try:
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
        from transformers.core_model_loading import WeightRenaming
    except Exception:
        return []
    kept = []
    for transform in get_checkpoint_conversion_mapping(parent_model_type) or []:
        sources = transform.source_patterns
        if not isinstance(sources, (list, tuple)):
            sources = [sources]
        if isinstance(transform, WeightRenaming) and all(str(s).startswith("^") for s in sources):
            continue
        kept.append(transform)
    return kept


def _install_text_only_conversion_carry():
    """Give text-only VLM loads (Unsloth key_mapping, no own conversions) the VLM's conversions."""
    try:
        import transformers.conversion_mapping as conversion_mapping
        import transformers.modeling_utils as modeling_utils
        lookup = conversion_mapping.get_checkpoint_conversion_mapping
    except Exception:
        return
    original = getattr(modeling_utils, "get_model_conversion_mapping", None)
    if original is None or getattr(original, "_unsloth_text_only_carry", False):
        return

    # Installed once, never swapped per call: concurrent loads would race on the module global.
    if not getattr(lookup, "_unsloth_text_only_carry", False):

        @functools.wraps(lookup)
        def get_checkpoint_conversion_mapping(model_type, *args, **kwargs):
            overrides = getattr(_TEXT_ONLY_LOOKUP_OVERRIDES, "value", None)
            if overrides and model_type in overrides:
                return copy.deepcopy(overrides[model_type])
            return lookup(model_type, *args, **kwargs)

        get_checkpoint_conversion_mapping._unsloth_text_only_carry = True
        conversion_mapping.get_checkpoint_conversion_mapping = get_checkpoint_conversion_mapping

    @functools.wraps(original)
    def get_model_conversion_mapping(
        model,
        key_mapping = None,
        *args,
        **kwargs,
    ):
        text_model_type = getattr(getattr(model, "config", None), "model_type", None)
        parent_model_type = _TEXT_ONLY_PARENT_MODEL_TYPES.get(text_model_type)
        if (
            parent_model_type is None
            or not key_mapping
            or _TEXT_ONLY_PREFIX_RENAME not in key_mapping
            or lookup(type(model).__name__) is not None
            or lookup(text_model_type) is not None
        ):
            return original(model, key_mapping, *args, **kwargs)
        extra = _parent_conversions_for_text_only(parent_model_type)

        # Same list position as a native registration so the quantizer rewrites them too (FP8).
        previous = getattr(_TEXT_ONLY_LOOKUP_OVERRIDES, "value", None)
        _TEXT_ONLY_LOOKUP_OVERRIDES.value = {**(previous or {}), text_model_type: extra}
        try:
            return original(model, key_mapping, *args, **kwargs)
        finally:
            _TEXT_ONLY_LOOKUP_OVERRIDES.value = previous

    get_model_conversion_mapping._unsloth_text_only_carry = True
    modeling_utils.get_model_conversion_mapping = get_model_conversion_mapping


# Qwen/Qwen3-ASR-0.6B and -1.7B ship the qwen-asr package layout: sub-configs under thinker_config and
# weights under thinker.*. transformers' Qwen3ASRConfig reads no thinker_config, so it builds a
# default-sized model that matches none of the checkpoint's weights (the -hf repos are native).
_QWEN3_ASR_PACKAGE_KEY_MAPPING = {
    r"^thinker\.audio_tower\.proj1\.": "model.multi_modal_projector.linear_1.",
    r"^thinker\.audio_tower\.proj2\.": "model.multi_modal_projector.linear_2.",
    r"^thinker\.audio_tower\.": "model.audio_tower.",
    r"^thinker\.model\.": "model.language_model.",
    r"^thinker\.lm_head\.": "lm_head.",
}


def _convert_qwen3_asr_package_config(config):
    """(native config, key_mapping) for a qwen-asr package layout Qwen3-ASR config, else (config, None)."""
    if getattr(config, "model_type", None) != "qwen3_asr":
        return config, None
    thinker = getattr(config, "thinker_config", None)
    if not isinstance(thinker, dict) or not {"audio_config", "text_config"} <= set(thinker):
        return config, None
    # Qwen3-ForcedAligner shares the layout but is a classifier (thinker model_type qwen3_forced_aligner).
    if thinker.get("model_type", "qwen3_asr") != "qwen3_asr":
        return config, None
    native = type(config)

    def sub(d):
        return {k: v for k, v in dict(d).items() if k != "model_type"}

    extra = {
        k: thinker[k]
        for k in (
            "audio_token_id",
            "pad_token_id",
            "eos_token_id",
            "initializer_range",
            "tie_word_embeddings",
        )
        if k in thinker
    }
    new = native(
        audio_config = sub(thinker["audio_config"]), text_config = sub(thinker["text_config"]), **extra
    )
    new.architectures = ["Qwen3ASRForConditionalGeneration"]
    for k in ("_name_or_path", "_commit_hash"):
        if hasattr(config, k):
            setattr(new, k, getattr(config, k))
    return new, dict(_QWEN3_ASR_PACKAGE_KEY_MAPPING)


def _apply_text_only_key_mapping(kwargs, parent_config, text_config):
    # Add the text-only key_mapping to from_pretrained kwargs, under any user mapping.
    mapping = _get_text_only_key_mapping(parent_config, text_config)
    if not mapping:
        return
    user_mapping = kwargs.get("key_mapping", None)
    kwargs["key_mapping"] = {**mapping, **user_mapping} if user_mapping else mapping
    parent_model_type = getattr(parent_config, "model_type", None)
    text_model_type = getattr(text_config, "model_type", None)
    if (
        parent_model_type
        and text_model_type
        and _parent_conversions_for_text_only(parent_model_type)
    ):
        _TEXT_ONLY_PARENT_MODEL_TYPES[text_model_type] = parent_model_type
        _install_text_only_conversion_carry()
    return mapping


def _cast_text_only_prequantized_params(model, dtype):
    # transformers>=5 keeps the checkpoint dtype for key_mapping-renamed keys on pre-quantized loads.
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return 0
    quantizer = getattr(model, "hf_quantizer", None)
    if quantizer is None or not getattr(quantizer, "pre_quantized", False):
        return 0
    # Quantizer may override the request (AWQ, FBGEMM FP8); config.dtype holds the result.
    resolved = getattr(getattr(model, "config", None), "dtype", None)
    if resolved in (torch.float16, torch.bfloat16, torch.float32):
        dtype = resolved
    keep_fp32 = []
    get_dtype_plan = getattr(model, "_get_dtype_plan", None)
    if callable(get_dtype_plan):
        try:
            keep_fp32 = [k for k, v in get_dtype_plan(dtype).items() if v == torch.float32]
        except Exception:
            keep_fp32 = []

    def _is_quantized_storage(t):
        if type(t) is not torch.nn.Parameter or type(t.data) is not torch.Tensor:
            return True
        return not t.dtype.is_floating_point or t.dtype.itemsize == 1

    n_cast = 0
    for module_name, module in model.named_modules():
        own = list(module.named_parameters(recurse = False))
        # Quantized modules' fp16 scales / bias are the kernel's contract (EETQ), not leftovers.
        if any(_is_quantized_storage(t) for _, t in own):
            continue
        for param_name, param in own:
            name = f"{module_name}.{param_name}" if module_name else param_name
            # accelerate casts offloaded weights to the meta placeholder's dtype, so recasting it suffices.
            if param.dtype not in (torch.float16, torch.bfloat16):
                continue
            target = torch.float32 if any(re.search(k, name) for k in keep_fp32) else dtype
            if param.dtype == target:
                continue
            param.data = param.data.to(target)
            n_cast += 1
    return n_cast


def _is_remote_code_config(config):
    # A config class defined by repo code (trust_remote_code), not one transformers ships.
    return type(config).__module__.startswith("transformers_modules")


def _checkpoint_weight_names(
    model_name,
    token = None,
    revision = None,
    local_files_only = False,
    subfolder = None,
    variant = None,
    cache_dir = None,
):
    # Checkpoint tensor names (safetensors index/header or sharded .bin index); None when unknown. Never unpickles a .bin.
    import json, os

    def _add_variant(name):
        if not variant:
            return name
        stem, ext = name.rsplit(".", 1)
        return f"{stem}.{variant}.{ext}"

    index_name = _add_variant("model.safetensors.index.json")
    single_name = _add_variant("model.safetensors")
    bin_index_name = _add_variant("pytorch_model.bin.index.json")
    if os.path.isdir(str(model_name)):
        model_name = os.path.join(model_name, subfolder) if subfolder else model_name
        index_path = os.path.join(model_name, index_name)
        if os.path.isfile(index_path):
            with open(index_path, "r", encoding = "utf-8") as f:
                return set(json.load(f).get("weight_map", {}))
        single_path = os.path.join(model_name, single_name)
        if os.path.isfile(single_path):
            from safetensors import safe_open
            with safe_open(single_path, framework = "pt") as f:
                return set(f.keys())
        bin_index_path = os.path.join(model_name, bin_index_name)
        if os.path.isfile(bin_index_path):
            with open(bin_index_path, "r", encoding = "utf-8") as f:
                return set(json.load(f).get("weight_map", {})) or None
        return None
    try:
        from huggingface_hub import hf_hub_download
        index_path = hf_hub_download(
            model_name,
            index_name,
            token = token,
            revision = revision,
            subfolder = subfolder or None,
            local_files_only = local_files_only,
            cache_dir = cache_dir,
        )
        with open(index_path, "r", encoding = "utf-8") as f:
            return set(json.load(f).get("weight_map", {}))
    except Exception:
        pass
    try:
        # An unsharded checkpoint already in the cache: read its header, never download it.
        from safetensors import safe_open
        single_path = hf_hub_download(
            model_name,
            single_name,
            token = token,
            revision = revision,
            subfolder = subfolder or None,
            local_files_only = True,
            cache_dir = cache_dir,
        )
        with safe_open(single_path, framework = "pt") as f:
            return set(f.keys())
    except Exception:
        pass
    if not local_files_only and not subfolder and not variant:
        # get_safetensors_metadata reads the repo root's unvarianted files only.
        try:
            from huggingface_hub import get_safetensors_metadata

            meta = get_safetensors_metadata(model_name, token = token, revision = revision)
            names = set(getattr(meta, "weight_map", {}) or {})
            if names:
                return names
        except Exception:
            pass
    try:
        bin_index_path = hf_hub_download(
            model_name,
            bin_index_name,
            token = token,
            revision = revision,
            subfolder = subfolder or None,
            local_files_only = local_files_only,
            cache_dir = cache_dir,
        )
        with open(bin_index_path, "r", encoding = "utf-8") as f:
            return set(json.load(f).get("weight_map", {})) or None
    except Exception:
        return None


def _infer_text_submodel_prefix(expected_names, checkpoint_names):
    # The one checkpoint prefix under which EVERY parameter of the standalone text model is stored (language_model.), or None.
    expected = set(expected_names)
    if not expected or not checkpoint_names:
        return None
    counts = {}
    for name in checkpoint_names:
        start = 0
        while True:
            dot = name.find(".", start)
            if dot == -1:
                break
            prefix, suffix = name[: dot + 1], name[dot + 1 :]
            if suffix in expected:
                counts[prefix] = counts.get(prefix, 0) + 1
            start = dot + 1
    full = [p for p, n in counts.items() if n == len(expected)]
    if len(full) != 1:
        # None covers everything (weights would be random), or two prefixes do and the choice is ambiguous.
        return None
    return full[0]


def _resolve_text_causal_lm_class(
    text_config,
    model_name,
    trust_remote_code,
    token = None,
    revision = None,
    local_files_only = False,
    cache_dir = None,
    code_revision = None,
):
    # The class AutoModelForCausalLM.from_pretrained(model_name, config = text_config) will build: repo code first when trusted.
    auto_map = getattr(text_config, "auto_map", None) or {}
    class_ref = auto_map.get("AutoModelForCausalLM") if isinstance(auto_map, dict) else None
    if class_ref is not None:
        if not trust_remote_code:
            return None
        if "--" in str(class_ref):
            # Other-repo code named only in a nested config evades remote-code scanners, so do not import it.
            return None
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        return get_class_from_dynamic_module(
            class_ref,
            model_name,
            token = token,
            revision = revision,
            # from_pretrained reads repo code at code_revision when given, else at revision.
            code_revision = code_revision,
            local_files_only = local_files_only,
            cache_dir = cache_dir,
        )
    from transformers import AutoModelForCausalLM

    return resolve_model_class(AutoModelForCausalLM, text_config)


def _meta_parameter_names(model_class, config):
    # Meta-device param names: (tied counted once, all names incl. tied aliases).
    import torch

    config = copy.deepcopy(config)
    try:
        # The build only needs names; a hardcoded flash_attention_2 would refuse to init without a GPU.
        config._attn_implementation = "eager"
    except Exception:
        pass
    with torch.device("meta"):
        model = model_class(config)
    return (
        [name for name, _ in model.named_parameters()],
        [name for name, _ in model.named_parameters(remove_duplicate = False)],
    )


def _get_remote_composite_text_only(
    model_config,
    model_name,
    trust_remote_code = False,
    token = None,
    revision = None,
    local_files_only = False,
    fast_inference = False,
    subfolder = None,
    device_map = None,
    variant = None,
    cache_dir = None,
    code_revision = None,
):
    # Returns (text_config, key_mapping, text_parameter_names), or None for the full-model load.
    if not trust_remote_code or not _is_remote_code_config(model_config):
        return None
    if isinstance(device_map, dict) and any(key != "" for key in device_map):
        # Keys name the composite's modules (language_model, vision_model), which the standalone decoder does not have.
        return None
    if fast_inference:
        # vLLM loads the repo's own composite config and weights by name, with no prefix rewrite for a standalone text config.
        return None
    if Version(transformers_version) < Version("5.0.0"):
        # transformers 4.x key_mapping cannot strip a wrapper prefix (corrupted state dict or random weights).
        return None
    try:
        text_config = model_config.get_text_config()
    except Exception:
        text_config = None
    if text_config is None:
        text_config = getattr(model_config, "text_config", None)
    if text_config is None or text_config is model_config:
        # InternVL / Nemotron-Nano-VL keep the decoder config as llm_config without the text_config alias get_text_config() looks for.
        text_config = None
        for attr in ("llm_config", "language_config"):
            sub = getattr(model_config, attr, None)
            if sub is not None and sub is not model_config and hasattr(sub, "to_dict"):
                text_config = sub
                break
        if text_config is None:
            return None
    text_config = copy.copy(text_config)
    qc = getattr(model_config, "quantization_config", None)
    if qc is not None and getattr(text_config, "quantization_config", None) is None:
        text_config.quantization_config = qc
    if getattr(text_config, "_commit_hash", None) is None:
        # A nested config carries no commit; the load runs the parent repo's code and weights, so pin to the parent's.
        text_config._commit_hash = getattr(model_config, "_commit_hash", None)
    # Probe the commit the load is pinned to (the one the config was read at), not a branch that may have moved.
    revision = getattr(text_config, "_commit_hash", None) or revision
    try:
        text_class = _resolve_text_causal_lm_class(
            text_config,
            model_name,
            trust_remote_code,
            token = token,
            revision = revision,
            local_files_only = local_files_only,
            cache_dir = cache_dir,
            code_revision = code_revision,
        )
        if text_class is None:
            return None
        parent_class_names = set()
        for ref in (getattr(model_config, "auto_map", None) or {}).values():
            parent_class_names.update(ref if isinstance(ref, (list, tuple)) else (ref,))
        if (
            f"{text_class.__module__.rsplit('.', 1)[-1]}.{text_class.__name__}"
            in parent_class_names
        ):
            return None  # the text entry points back at the wrapper itself
        expected, text_names = _meta_parameter_names(text_class, text_config)
    except Exception:
        return None
    names = _checkpoint_weight_names(
        model_name,
        token = token,
        revision = revision,
        local_files_only = local_files_only,
        subfolder = subfolder,
        variant = variant,
        cache_dir = cache_dir,
    )
    prefix = _infer_text_submodel_prefix(expected, names)
    if prefix is None:
        return None
    qc = getattr(text_config, "quantization_config", None)
    if qc is not None:
        qc = _strip_skip_module_prefix(qc, prefix)
        if qc is None:
            return None
        text_config.quantization_config = qc
    return text_config, {"^" + re.escape(prefix): ""}, text_names


_QC_MODULE_NAME_FIELDS = (
    "llm_int8_skip_modules",
    "modules_to_not_convert",
    "ignore",  # compressed-tensors, modelopt
    "exclude_modules",
)


def _strip_skip_module_prefix(qc, prefix):
    # Wrapper-root module names -> text-model names; None for a regex naming the prefix (caller keeps the full model).
    is_dict = isinstance(qc, dict)
    dot = r"\\?\."  # a regex entry may escape any of the prefix's dots
    stem = re.compile(
        r"(?:^|[^A-Za-z0-9_])" + dot.join(map(re.escape, prefix.rstrip(".").split("."))) + dot
    )
    updates = {}
    for field in _QC_MODULE_NAME_FIELDS:
        names = qc.get(field) if is_dict else getattr(qc, field, None)
        if not names or not isinstance(names, (list, tuple)):
            continue
        remapped = []
        for name in names:
            if isinstance(name, str) and name.startswith(prefix):
                name = name[len(prefix) :]
            elif isinstance(name, str) and stem.search(name):
                return None
            remapped.append(name)
        updates[field] = list(dict.fromkeys(remapped))
    if not updates:
        return qc
    qc = dict(qc) if is_dict else copy.copy(qc)
    for field, names in updates.items():
        if is_dict:
            qc[field] = names
        else:
            setattr(qc, field, names)
    return qc


def _rebase_user_quantization_config(kwargs, key_mapping):
    # Caller's quantization_config overrides the config's, so rebase its skip names too, on a copy.
    qc = kwargs.get("quantization_config", None)
    if qc is None:
        return
    for pattern, replacement in key_mapping.items():
        if pattern.startswith("^") and not replacement:
            qc = _strip_skip_module_prefix(qc, re.sub(r"\\(.)", r"\1", pattern[1:])) or qc
    kwargs["quantization_config"] = qc


def _trusted_remote_code_commit(
    model_name,
    commit,
    code_revision = None,
    token = None,
    cache_dir = None,
    local_files_only = False,
):
    # from_pretrained runs Hub repo code at code_revision when given, not the weights' commit.
    import os

    if code_revision is None or os.path.isdir(str(model_name)):
        return commit
    if re.fullmatch(r"[0-9a-f]{40}", str(code_revision)):
        return code_revision
    resolved = None
    try:
        from transformers.utils.hub import cached_file, extract_commit_hash
        path = cached_file(
            model_name,
            "config.json",
            revision = code_revision,
            token = token,
            cache_dir = cache_dir,
            local_files_only = local_files_only,
        )
        resolved = extract_commit_hash(path, None)
    except Exception:
        pass
    if resolved is None and not local_files_only:
        try:
            from huggingface_hub import HfApi
            resolved = HfApi().model_info(model_name, revision = code_revision, token = token).sha
        except Exception:
            pass
    # Unresolved: "", not None, which unsloth-zoo would replace with the weights' commit.
    return resolved or ""


def _merge_key_mapping(kwargs, mapping):
    user_mapping = kwargs.get("key_mapping", None)
    kwargs["key_mapping"] = {**mapping, **user_mapping} if user_mapping else mapping


def _drop_text_only_key_mapping(model, mapping):
    # transformers 5 reverses key_mapping in save_pretrained; drop only the plan's own entries.
    conversions = getattr(model, "_weight_conversions", None)
    if not mapping or not isinstance(conversions, list):
        return
    own = {(pattern, replacement) for pattern, replacement in mapping.items()}

    def _is_own(conversion):
        sources = getattr(conversion, "source_patterns", None)
        targets = getattr(conversion, "target_patterns", None)
        if type(conversion).__name__ != "WeightRenaming" or not sources or not targets:
            return False
        if len(sources) != 1 or len(targets) != 1:
            return False
        return (sources[0], targets[0]) in own

    model._weight_conversions = [c for c in conversions if not _is_own(c)]


def _adapter_fits_text_model(
    adapter_name,
    key_mapping,
    token = None,
    revision = None,
    local_files_only = False,
    cache_dir = None,
    text_names = None,
):
    # False when the adapter targets the composite (wrapper prefix or wrapper-only module) or is unreadable.
    import os

    names = None
    # PEFT's own order: safetensors first, then a safe_serialization = False adapter_model.bin.
    for file_name in ("adapter_model.safetensors", "adapter_model.bin"):
        try:
            if os.path.isdir(str(adapter_name)):
                path = os.path.join(adapter_name, file_name)
                if not os.path.isfile(path):
                    continue
            else:
                from huggingface_hub import hf_hub_download
                path = hf_hub_download(
                    adapter_name,
                    file_name,
                    token = token,
                    revision = revision,
                    local_files_only = local_files_only,
                    cache_dir = cache_dir,
                )
            if file_name.endswith(".safetensors"):
                from safetensors import safe_open
                with safe_open(path, framework = "pt") as f:
                    names = list(f.keys())
            else:
                import torch

                from ..import_fixes import refuse_pickle_checkpoint_on_old_torch

                refuse_pickle_checkpoint_on_old_torch(path)
                names = list(torch.load(path, map_location = "cpu", weights_only = True))
            break
        except Exception:
            continue
    if not names:
        return False
    patterns = [re.compile(p) for p in key_mapping]
    # Standalone decoder modules that own a weight; LoRA tensors hang off them (q_proj.lora_A.weight).
    owners = {n.rsplit(".", 1)[0] for n in text_names or () if "." in n}
    for name in names:
        name = name.removeprefix("base_model.model.")
        if any(p.match(name) for p in patterns):
            return False
        if text_names is None or name in text_names:
            continue
        parts = name.split(".")
        if not any(".".join(parts[:i]) in owners for i in range(1, len(parts))):
            return False
    return True


def resolve_attention_implementation(
    model_class,
    config,
    requested_attn_implementation = None,
    supports_sdpa = None,
    dtype = None,
):
    model_type_name = _config_get(config, "model_type", "")
    model_type = model_type_name.lower()
    if supports_sdpa is None:
        supports_sdpa = model_class is not None and getattr(model_class, "_supports_sdpa", False)
    if (
        _is_sdpa_excluded(model_type)
        or _declares_no_sdpa(model_class)
        or _native_class_refuses_sdpa(model_class)
    ):
        supports_sdpa = False
    if not supports_sdpa:
        _remember_no_sdpa_config(config)
    supports_flash_attention = _model_class_supports_flash_attention(
        model_class
    ) and not _is_flash_excluded(model_type)
    automatic_flex = not requests_flex_attention(requested_attn_implementation)
    supports_flex_attention = _supports_flex_attention(
        model_class, config, model_type, dtype, automatic = automatic_flex
    )
    # Before the ladder, since every branch below reads supports_flex_attention.
    prefers_flex_for_head_dim = _prefers_flex_for_head_dim(config)
    # qwen3_5 leaves the flag unset, so transformers refused an explicit request on cards where the
    # head dim alone does not pick flex. Allowlisted: the flag outlives a failed load (GIT decoders
    # carry the interface markers yet only take eager).
    explicit_flex_opt_in = False
    explicit_flex_refused = False
    if not automatic_flex and model_type in _FLEX_EXPLICIT_OPT_IN_MODELS:
        flex_enabled = (
            os.environ.get("UNSLOTH_ENABLE_FLEX_ATTENTION", "1") != "0"
            and _flex_attention_gpu_is_supported()
        )
        reason = None
        if not flex_enabled:
            reason = "a GPU older than Ampere, or UNSLOTH_ENABLE_FLEX_ATTENTION=0"
        elif _decoder_requests_flex(requested_attn_implementation, config):
            # Vision-only flex skips these: the decoder's dropout and head_dim 256 kernel do not apply.
            if not _supports_flex_attention(
                model_class, config, model_type, dtype, automatic = False, assume_flag = True
            ):
                reason = "attention dropout, or a PyTorch build without flex_attention"
            elif not _flex_preferred_fits(config, dtype):
                # Below that shared memory the head_dim 256 flex backward is wrong (#14439).
                reason = (
                    "this GPU lacks the shared memory for its head_dim flex kernel in this dtype"
                )
        explicit_flex_opt_in = reason is None
        explicit_flex_refused = reason is not None
        if explicit_flex_refused:
            message = (
                f"Unsloth: {model_type_name} cannot use flex_attention here ({reason}). "
                'Use attn_implementation = "sdpa".'
            )
            # An earlier load's class flag would let transformers accept this one; refuse at load as it would.
            if getattr(model_class, "_supports_flex_attn", False):
                raise ValueError(message)
            print(message)
    if (
        (prefers_flex_for_head_dim or explicit_flex_opt_in)
        and not explicit_flex_refused
        and not supports_flex_attention
    ):
        if _enable_flex_attention_support(model_class, model_type):
            supports_flex_attention = _supports_flex_attention(
                model_class, config, model_type, dtype, automatic = automatic_flex
            )
    # An explicit 1 forces flex over flash_attention_2 too, but only when flex can be scoped to the decoder
    flex_forced_for_head_dim = (
        _flex_large_head_dim_override() is True
        and supports_flex_attention
        and _flex_attn_impl_for(config, "sdpa") is not None
    )
    disable_reason = _get_flash_attention_disable_reason(config)
    float32_is_only_disable_reason = disable_reason is None and dtype is torch.float32
    if float32_is_only_disable_reason:
        # FA2 kernels only accept fp16/bf16, and fp32 generate runs without autocast, so it raises.
        disable_reason = "the model loads in float32 which Flash Attention does not support"
    flash_attention_disabled = disable_reason is not None

    if model_class is None:
        attn_impl = _set_attn_impl(config, "sdpa" if supports_sdpa else "eager")
    else:
        prefers_flex_attention = _config_prefers_flex_attention(config)
        if _is_eager_only(model_type):
            attn_impl = _set_attn_impl(config, "eager")
        elif prefers_flex_attention and supports_flex_attention:
            # _FLEX_PREFERRED_MODELS (the gemma3 family) prefer flex_attention over flash; a caller can still override with requested_attn_implementation="sdpa".
            attn_impl = _set_attn_impl(config, _flex_preferred_attn_impl(config, model_class))
        elif (
            not flash_attention_disabled
            and HAS_FLASH_ATTENTION
            and supports_flash_attention
            and not flex_forced_for_head_dim
        ):
            attn_impl = _set_attn_impl(
                config, _scoped_flash_attention(config, supports_sdpa, model_class)
            )
        elif flash_attention_disabled:
            attn_impl = _disable_flash_attention_if_needed(
                config,
                supports_sdpa = supports_sdpa,
                supports_flex_attention = supports_flex_attention,
                would_use_flash_attention = (
                    HAS_FLASH_ATTENTION
                    and supports_flash_attention
                    and not (
                        float32_is_only_disable_reason and requested_attn_implementation is not None
                    )
                ),
                disable_reason = disable_reason,
                honor_config_attn_implementation = not float32_is_only_disable_reason,
            )
        elif prefers_flex_for_head_dim and supports_flex_attention:
            _flex_impl = _flex_attn_impl_for(config, "sdpa" if supports_sdpa else "eager")
            if _flex_impl is None:
                attn_impl = _set_attn_impl(config, "sdpa" if supports_sdpa else "eager")
            else:
                attn_impl = _set_attn_impl(config, _flex_impl)
        elif supports_sdpa:
            attn_impl = _set_attn_impl(config, "sdpa")
        elif supports_flex_attention:
            # Flex is only a fallback for models that do not support SDPA; without it such models would land on eager.
            attn_impl = _set_attn_impl(config, "flex_attention")
        elif prefers_flex_attention:
            attn_impl = _set_attn_impl(
                config, _flex_preferred_attn_impl(config, model_class, "eager")
            )
        else:
            attn_impl = _set_attn_impl(config, "eager")

    # float32 only rules out flash, unlike config-driven reasons, which say something about the model itself, so an explicit non-flash request skips the flash fallback ladder: gemma3 + "sdpa" resolves to eager, but the ladder says flex_attention.
    reroute_request_through_flash_fallback = flash_attention_disabled and not (
        float32_is_only_disable_reason
        and not _is_flash_attention_requested(requested_attn_implementation)
    )

    if requested_attn_implementation is None:
        final_attn_impl = attn_impl
    elif reroute_request_through_flash_fallback:
        final_attn_impl = _disable_flash_attention_if_needed(
            config,
            requested_attn_implementation,
            supports_sdpa = supports_sdpa,
            supports_flex_attention = supports_flex_attention,
            disable_reason = disable_reason,
        )
    else:
        final_attn_impl = requested_attn_implementation
        if final_attn_impl == "flash_attention_2":
            final_attn_impl = _scoped_flash_attention(config, supports_sdpa, model_class)
        _set_attn_impl(config, final_attn_impl)

    # An explicit "sdpa" is kept even on a conservatively unsupported model, except where SDPA is known-broken, which still downgrades to eager just as flex falls back for _FLEX_EXCLUDED_MODELS. A synthesized default sdpa (requested is None) also downgrades.
    honor_explicit_sdpa = requested_attn_implementation == "sdpa" and not _is_sdpa_excluded(
        model_type
    )
    if not supports_sdpa and final_attn_impl == "sdpa" and not honor_explicit_sdpa:
        print(
            f"Unsloth: {(model_type_name or 'model').title()} does not support SDPA - switching to fast eager."
        )
        final_attn_impl = _set_attn_impl(config, "eager")

    if final_attn_impl == "sdpa":
        final_attn_impl = _set_attn_impl(config, _scoped_sdpa(config, model_class))
    return final_attn_impl


def resolve_encoder_attention_implementation(
    auto_model,
    config,
    model_type = "",
    disable_sdpa_model_names = (),
    **hub_kwargs,
):
    model_class = resolve_model_class(auto_model, config, **hub_kwargs)
    supports_sdpa = model_class is not None and getattr(model_class, "_supports_sdpa", False)
    if any(name in model_type.lower() for name in disable_sdpa_model_names):
        return "eager"
    if supports_sdpa:
        return "sdpa"
    return None


# Read by tests/test_temporary_patch_coverage.py; only a non-empty raised bucket is a defect, never completed
TEMPORARY_PATCH_OUTCOMES = {}


def _run_temporary_patches(phase):
    import inspect

    # Nothing here may raise (this loop runs inside import unsloth); replace the per-phase entry, never extend it
    completed = []
    raised = []
    TEMPORARY_PATCH_OUTCOMES[phase] = {"completed": completed, "raised": raised}
    for temporary_patch in TEMPORARY_PATCHES:
        # Only the signature probe is guarded; a raising patch is logged, never re-run or fatal.
        try:
            accepts_phase = "phase" in inspect.signature(temporary_patch).parameters
        except (ValueError, TypeError):
            accepts_phase = False
        try:
            if accepts_phase:
                temporary_patch(phase = phase)
            else:
                temporary_patch()
        except Exception as exception:
            # Drop traceback/context so the per-process record does not pin failed frames.
            # Guarded: a subclass property may refuse these writes.
            try:
                exception.__traceback__ = None
                exception.__context__ = None
                exception.__cause__ = None
            except Exception:
                pass
            raised.append((temporary_patch, exception))
            logger.warning(
                f"Unsloth: temporary patch "
                f"{getattr(temporary_patch, '__name__', temporary_patch)} failed in "
                f"phase {phase} and was skipped. "
                f"({type(exception).__name__}: {exception})"
            )
        else:
            completed.append(temporary_patch)


_run_temporary_patches("init")

warnings.filterwarnings(action = "ignore", category = UserWarning, module = "torch")
warnings.filterwarnings(action = "ignore", category = FutureWarning, module = "torch")
warnings.filterwarnings(action = "ignore", category = UserWarning, module = "huggingface_hub")
warnings.filterwarnings(action = "ignore", category = FutureWarning, module = "huggingface_hub")
warnings.filterwarnings(action = "ignore", category = UserWarning, module = "trl")
warnings.filterwarnings(action = "ignore", category = FutureWarning, module = "trl")
warnings.filterwarnings(action = "ignore", category = FutureWarning, module = "xformers")
warnings.filterwarnings(action = "ignore", category = RuntimeWarning, module = "subprocess")
warnings.filterwarnings(action = "ignore", category = UserWarning, module = "transformers")
warnings.filterwarnings(action = "ignore", category = FutureWarning, module = "accelerate")
warnings.filterwarnings(action = "ignore", category = RuntimeWarning, module = "multiprocessing")
warnings.filterwarnings(action = "ignore", category = RuntimeWarning, module = "multiprocess")
warnings.filterwarnings(action = "ignore", category = UserWarning, module = "triton")
warnings.filterwarnings(action = "ignore", category = UserWarning, module = "bitsandbytes")

logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.CRITICAL + 1)

# After require_torchao: torchao is there, but this release does not have what is asked for.
TORCHAO_MSG = (
    "Unsloth: the installed torchao does not have what this `qat_scheme` needs. Update it with "
    + torchao_install_hint(upgrade = True)
)


# Artifacts a Transformers/PEFT load never reads (ONNX/TF/Flax/CoreML/GGUF/training state), skipped when prewarming so a mixed-format repo is not pulled in full.
_PREFETCH_IGNORE_PATTERNS = (
    "*.onnx",
    "onnx/*",
    "*.h5",
    "*.msgpack",
    "*.tflite",
    "coreml/*",
    "*.mlpackage/*",
    "*.mlmodel",
    "*.gguf",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "optimizer.*",
    "scheduler.*",
    "rng_state*",
    "trainer_state.json",
    "events.out.tfevents*",
    "checkpoint-*/*",
)


# Repo-root tokenizer / config / processor files from_pretrained reads from root even when weights load from a subfolder. Exact names, so they match only root-level files.
_ROOT_AUX_PREFETCH_PATTERNS = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "spiece.model",
    # More VOCAB_FILES_NAMES the slow tokenizer may fetch (DeBERTa-v2, Whisper, Mistral, XLM-R/mBART, Marian, FSMT/XLM, GPT-2).
    "spm.model",
    "normalizer.json",
    "tokenizer.model.v3",
    "sentencepiece.bpe.model",
    "source.spm",
    "target.spm",
    "bpe.codes",
    "vocab.bpe",
    "sentencepiece.model",
    "vocab-src.json",
    "vocab-tgt.json",
    "chat_template.jinja",
    "chat_template.json",
    # chat_template="<name>" fetches additional_chat_templates/<name>.jinja.
    "additional_chat_templates/*.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",  # Qwen2.5-VL-style video processors
    # trust_remote_code auto_map can name any module, so warm every *.py.
    "*.py",
    "*.tiktoken",  # tiktoken vocab (e.g. Qwen's qwen.tiktoken)
)


# Files a PEFT adapter load reads: config plus weights, the glob covering sharded adapters. Any merged full-model weights the repo ships match none of these.
_ADAPTER_PREFETCH_PATTERNS = (
    "adapter_config.json",
    "adapter_model*",
    "unsloth_lora_init.json",  # lora_init.SIDECAR: which PiSSA algorithm rebuilds the residual base
)


# Weight files in a SUBDIRECTORY: a bare root load reads only root weights, so ignoring these drops alternate-precision dirs. "*/*" spans "/" in HF fnmatch, so nested weights match while root model.safetensors is kept. Only under weights_at_root: diffusion uses subfolders.
_SUBDIR_WEIGHT_IGNORE_PATTERNS = (
    "*/*.safetensors",
    "*/*.bin",
    "*/*.h5",
    "*/*.msgpack",
    "*/*.pt",
    "*/*.pth",
)


def _in_requested_load_scope(filename, subfolder):
    """True if *filename* is in the location being loaded (*subfolder*, else root). Scopes the ".bin is redundant when safetensors exist" test so a .bin-only subfolder keeps its .bin."""
    filename = filename.replace("\\", "/")
    if isinstance(subfolder, str) and subfolder.strip("/"):
        return filename.startswith(subfolder.strip("/") + "/")
    return "/" not in filename  # root load: no directory component


# .safetensors training-state files that are NOT model weights (optimizer.safetensors beside a real pytorch_model.bin); counting them as model safetensors would drop the needed .bin.
_NON_MODEL_WEIGHT_STEMS = frozenset(
    {
        "optimizer",
        "scheduler",
        "scaler",
        "rng_state",
        "training_args",
    }
)


def _is_model_weight_safetensors(filename):
    """True if *filename* is a model-weights safetensors, not a PEFT adapter/sidecar or trainer-state. Only a real one proves the .bin redundant; counting a sidecar would wrongly drop the needed .bin, fetched then without Xet fallback."""
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    if not name.endswith((".safetensors", ".safetensors.index.json")):
        return False
    if name.startswith("adapter_"):
        return False
    # Stem before the first dot: "optimizer.safetensors" -> "optimizer" (real shards kept); rng_state via prefix.
    stem = name.split(".", 1)[0].lower()
    if stem in _NON_MODEL_WEIGHT_STEMS or stem.startswith("rng_state"):
        return False
    return True


def _is_canonical_variant_model_weight_safetensors(filename, variant):
    """True for a canonical model-weights safetensors carrying the requested *variant*, in the forms transformers reads (single, either numbered-shard layout, or the index). Strict (base must be "model"): a sidecar like consolidated.<variant>.safetensors does not prove the variant .bin redundant."""
    base = filename.replace("\\", "/").rsplit("/", 1)[-1]
    v = re.escape(variant)
    return bool(
        re.match(
            rf"^(?:model\.{v}\.safetensors"
            rf"|model\.{v}-\d{{5}}-of-\d{{5}}\.safetensors"
            rf"|model-\d{{5}}-of-\d{{5}}\.{v}\.safetensors"
            rf"|model\.safetensors\.index\.{v}\.json)$",
            base,
        )
    )


_CANONICAL_MODEL_WEIGHT_SAFETENSORS_RE = re.compile(
    r"^(?:model\.safetensors|model-\d{5}-of-\d{5}\.safetensors|model\.safetensors\.index\.json)$"
)


def _is_canonical_model_weight_safetensors(filename):
    """True for a canonical (non-variant) model-weights safetensors a default load reads. Strict: an unrecognized name keeps both formats, so a variant-only safetensors + pytorch_model.bin repo never has its .bin dropped for a no-variant load."""
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    return bool(_CANONICAL_MODEL_WEIGHT_SAFETENSORS_RE.match(name))


def _adapter_repo_has_safetensors(
    model_name,
    *,
    token = None,
    revision = None,
):
    """Best-effort: does the adapter repo ship a root safetensors adapter weight (making the .bin redundant)? Scoped to root adapter_model* files; any failure returns False."""
    siblings = _fetch_repo_siblings(model_name, token = token, revision = revision) or []
    return any(
        "/" not in sibling.rfilename.replace("\\", "/")
        and sibling.rfilename.startswith("adapter_model")
        and sibling.rfilename.endswith(".safetensors")
        for sibling in siblings
    )


_SIBLINGS_NOT_FETCHED = object()


def _fetch_repo_siblings(
    model_name,
    *,
    token = None,
    revision = None,
):
    """Repo file listing from the load's one model_info call, or None on any failure."""
    try:
        from huggingface_hub import HfApi

        from .._gguf_load import _gpu_loader_utils

        utils = _gpu_loader_utils()
        ask = HfApi().model_info if utils is None else utils._load_model_info
        return ask(model_name, revision = revision, token = token).siblings
    except Exception:
        return None


def _listing_lacks(siblings, filename):
    """True only when a fetched, non-empty listing lacks *filename*; no listing means unknown."""
    if siblings is _SIBLINGS_NOT_FETCHED or not siblings:
        return False
    try:
        return all(sibling.rfilename.replace("\\", "/") != filename for sibling in siblings)
    except Exception:
        return False


def _st_weighted_subfolder_paths(
    model_name,
    *,
    token = None,
    revision = None,
    cache_dir = None,
):
    """Best-effort: which subfolder modules of this sentence-transformers repo hold weights the load reads? Returns their declared paths, or () for anything else and on any failure.

    weights_at_root is a two-way split, root weights or per-subfolder weights, and an ST model can be both: unsloth/embeddinggemma-300m ships a root model.safetensors plus 2_Dense/ and 3_Dense/model.safetensors, which the ST load reads as part of the model. Pruning those made the download unsatisfiable, and unsloth_zoo's post-download gate then reported it as a network fault.

    modules.json is a few hundred bytes, and the module taxonomy is shared with unsloth_zoo rather than restated, so the two cannot drift apart.
    """
    try:
        import json as _json

        from huggingface_hub import hf_hub_download

        from unsloth_zoo.hf_cache_state import _ST_WEIGHTED_MODULE_TYPES
        from .._gguf_load import _gpu_loader_utils

        utils = _gpu_loader_utils()
        if utils and utils._cached_as_missing(model_name, "modules.json", revision, cache_dir):
            return ()
        path = hf_hub_download(
            model_name,
            "modules.json",
            token = token,
            revision = revision,
            cache_dir = cache_dir,
        )
        with open(path, "r", encoding = "utf-8") as f:
            modules = _json.load(f)
        if not isinstance(modules, list):
            return ()
        paths = []
        for module in modules:
            if not isinstance(module, dict):
                continue
            module_path = module.get("path")
            # strip() before strip("/"): "  ".strip("/") is still truthy, and blank is not a subfolder.
            if not isinstance(module_path, str) or not module_path.strip().strip("/"):
                continue  # the root module, already covered by the root weight check
            module_type = module.get("type")
            leaf = module_type.rsplit(".", 1)[-1].lower() if isinstance(module_type, str) else ""
            if leaf in _ST_WEIGHTED_MODULE_TYPES:
                paths.append(module_path.strip().strip("/").replace("\\", "/"))
        return tuple(paths)
    except Exception:
        return ()


def _root_index_weight_subfolders(
    model_name,
    *,
    token = None,
    revision = None,
    cache_dir = None,
    siblings = _SIBLINGS_NOT_FETCHED,
):
    """Subfolders the root safetensors index maps weights into (Cosmos3 keeps every shard under transformer/), else ()."""
    try:
        import json as _json

        from huggingface_hub import hf_hub_download

        if _listing_lacks(siblings, "model.safetensors.index.json"):
            return ()
        path = hf_hub_download(
            model_name,
            "model.safetensors.index.json",
            token = token,
            revision = revision,
            cache_dir = cache_dir,
        )
        with open(path, "r", encoding = "utf-8") as f:
            index = _json.load(f)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict):
            return ()
        folders = set()
        for filename in weight_map.values():
            if not isinstance(filename, str):
                continue
            filename = filename.strip().replace("\\", "/").strip("/")
            if "/" in filename:
                folders.add(filename.rsplit("/", 1)[0])
        return tuple(sorted(folders))
    except Exception:
        return ()


def _repo_has_weighted_st_subfolders(
    model_name,
    *,
    token = None,
    revision = None,
    cache_dir = None,
):
    """Does this repo declare at least one weight-bearing module subfolder?"""
    return bool(
        _st_weighted_subfolder_paths(
            model_name,
            token = token,
            revision = revision,
            cache_dir = cache_dir,
        )
    )


def _weight_format_ignore_patterns(extensions, st_module_paths, siblings):
    """ignore_patterns dropping *extensions*, scoped away from declared ST module subfolders. A bare "*.bin" spans "/" under the Hub's fnmatch matcher, so on a repo with a root model.safetensors AND a 2_Dense/pytorch_model.bin it strips that module's only weight. With module paths known, the glob is replaced by the concrete repo files outside them."""
    if not st_module_paths:
        return tuple(f"*{extension}" for extension in extensions)
    from glob import escape as _glob_escape

    prefixes = tuple(f"{path}/" for path in st_module_paths)
    return tuple(
        _glob_escape(name)
        for name in (sibling.rfilename.replace("\\", "/") for sibling in (siblings or []))
        if name.endswith(extensions) and not name.startswith(prefixes)
    )


def _prefetch_ignore_patterns(
    model_name,
    *,
    token = None,
    revision = None,
    subfolder = None,
    use_safetensors = None,
    from_tf = False,
    from_flax = False,
    variant = None,
    weights_at_root = False,
    st_module_paths = (),
    siblings = _SIBLINGS_NOT_FETCHED,
):
    """ignore_patterns for the prewarm snapshot: the static skip list, minus the checkpoint guard when loading from a checkpoint-* subfolder, minus the weight format the load will not read. use_safetensors is a format allowlist (True -> skip *.bin, False -> skip *.safetensors); auto (None) skips *.bin only when in-scope safetensors are shipped, and from_tf/from_flax keep *.h5/*.msgpack. Suppressed for a whole multi-component snapshot (ST/diffusers repos with per-subfolder weights), since "*" spans "/" so dropping "*.bin" would strip a module's only weight."""
    ignore_patterns = [
        pattern
        for pattern in _PREFETCH_IGNORE_PATTERNS
        if not (
            (
                pattern == "checkpoint-*/*"
                and isinstance(subfolder, str)
                and subfolder.startswith("checkpoint-")
            )
            or (from_tf and pattern == "*.h5")
            or (from_flax and pattern == "*.msgpack")
        )
    ]
    # Drop the format the load will not read, since the other doubles the download; skipped for a whole multi-component snapshot.
    whole_multi_component = not weights_at_root and not (
        isinstance(subfolder, str) and subfolder.strip("/")
    )
    if whole_multi_component:
        pass
    elif st_module_paths and (from_tf or from_flax or use_safetensors is not None):
        # An explicit format request cannot be scoped: no repo listing is fetched here and the globs span "/", so they would prune a declared ST module's only weight. Keep both formats.
        pass
    elif from_tf or from_flax:
        ignore_patterns.extend(
            (
                "*.safetensors",
                "*.safetensors.index.json",
                "*.bin",
                "*.bin.index.json",
            )
        )
    elif use_safetensors is True:
        # Explicit safetensors: the load never reads .bin, so no model_info call is needed.
        ignore_patterns.extend(("*.bin", "*.bin.index.json"))
    elif use_safetensors is False:
        ignore_patterns.extend(("*.safetensors", "*.safetensors.index.json"))
    else:
        # Auto: skip .bin only once in-scope safetensors are confirmed (best-effort; any failure keeps both).
        try:
            if siblings is _SIBLINGS_NOT_FETCHED:
                siblings = _fetch_repo_siblings(model_name, token = token, revision = revision)
            if siblings is None:
                raise RuntimeError("repo listing unavailable")
            siblings = siblings or []
            # Count only in-scope model-weight safetensors, not adapters or sidecars, variant-matching when a variant is requested, else canonical, to prove the .bin redundant.
            has_safetensors = any(
                _is_model_weight_safetensors(sibling.rfilename)
                and _in_requested_load_scope(sibling.rfilename, subfolder)
                and (
                    _is_canonical_variant_model_weight_safetensors(sibling.rfilename, variant)
                    if variant
                    else _is_canonical_model_weight_safetensors(sibling.rfilename)
                )
                for sibling in siblings
            )
            if has_safetensors:
                ignore_patterns.extend(
                    _weight_format_ignore_patterns(
                        (".bin", ".bin.index.json"),
                        st_module_paths,
                        siblings,
                    )
                )
        except Exception:
            pass
    return ignore_patterns


def gguf_dequantize_kwargs(kwargs):
    """Load a `gguf_file` as an ordinary dense, trainable model.

    From transformers 5.17 a GGUF load goes through `GgufHfQuantizer`. Left at its default it either keeps
    Qwen3.5 / LFM2 weights packed (forward only, wherever the ggml kernel resolves, today Apple MPS), or, for
    every other architecture, dequantizes them but leaves the quantizer attached with `is_trainable = False`,
    so Trainer refuses LoRA and full finetuning alike. `GgufConfig(dequantize = True)` unpacks every weight and
    drops the quantizer, which is what a GGUF load did before 5.17. A `quantization_config` the caller passed
    is left alone."""
    if kwargs.pop("gguf_packed", None) and kwargs.get("gguf_file"):
        # Keep the GGUF blocks packed (unsloth/models/gguf_packed.py); checked in the loader's entry point.
        from .gguf_packed import gguf_packed_quantization_config
        kwargs["quantization_config"] = gguf_packed_quantization_config()
        return kwargs
    if not kwargs.get("gguf_file") or kwargs.get("quantization_config") is not None:
        return kwargs
    try:
        from transformers import GgufConfig
    except ImportError:  # transformers < 5.17 has no GGUF quantizer and always dequantizes
        return kwargs
    if "dequantize" not in inspect.signature(GgufConfig.__init__).parameters:
        return kwargs
    kwargs["quantization_config"] = GgufConfig(dequantize = True)
    return kwargs


_GGUF_DENSE_NOTES = contextvars.ContextVar("_unsloth_gguf_dense_notes", default = None)


def flush_gguf_dense_notes():
    """Print the held dense-load notes (once)."""
    pending = _GGUF_DENSE_NOTES.get()
    while pending:
        print(pending.pop(0))


def gguf_drop_bitsandbytes(
    gguf_file,
    load_in_4bit,
    load_in_8bit,
    gguf_packed = False,
):
    """A `gguf_file` is unpacked to dense weights at load, and transformers refuses a bitsandbytes config
    beside it. So `load_in_4bit` (the default) and `load_in_8bit` are dropped for GGUF loads, with a notice.
    Returns the new `(load_in_4bit, load_in_8bit)`."""
    if not gguf_file or not (load_in_4bit or load_in_8bit):
        return load_in_4bit, load_in_8bit
    if gguf_packed:
        # The GGUF's own blocks are the quantization: nothing for bitsandbytes to add.
        return False, False
    note = (
        "Unsloth: `gguf_file` weights are dequantized at load, so load_in_4bit / load_in_8bit is ignored "
        "and the model loads in 16bit."
    )
    pending = _GGUF_DENSE_NOTES.get()
    if pending is None:
        print(note)
    else:
        # gguf_packed_config_scope prints it once the GGUF's config loads; a load retried packed never does.
        pending.append(note)
    return False, False


def maybe_prefetch_hf_snapshot(
    model_name,
    token = None,
    *,
    revision = None,
    cache_dir = None,
    local_files_only = False,
    fast_inference = False,
    subfolder = None,
    force_download = False,
    use_safetensors = None,
    from_tf = False,
    from_flax = False,
    tokenizer_only = False,
    adapter_only = False,
    weights_at_root = False,
    variant = None,
    gguf_file = None,
    return_path = False,
):
    """Warm the HF cache for a remote repo before the in-process load. Xet can hang on a blob with no progress or exception and a blocked native Xet thread cannot be killed in-process, so pull the snapshot first in a killable subprocess that falls back Xet -> HTTP on a stall (unsloth_zoo.hf_xet_fallback), making from_pretrained a cache hit. Returns the snapshot directory when return_path is set, otherwise whether the cache was warmed. Only a both-transports-stalled DownloadStallError is raised; return_path also surfaces other download errors because its caller cannot fall back to a tokenless remote load."""
    snapshot_download_with_xet_fallback = None
    DownloadStallError = ()
    try:
        from unsloth_zoo.hf_xet_fallback import (
            snapshot_download_with_xet_fallback,
            DownloadStallError,
        )
    except Exception:
        if not return_path:
            return False  # older unsloth_zoo without the helper: load normally

    if not isinstance(model_name, str) or not model_name:
        return model_name if return_path else False
    # Local path: nothing to download. Expand ~ first, which os.path.exists does not.
    model_path = os.path.expanduser(model_name)
    if os.path.isdir(model_path) or os.path.exists(model_path):
        return model_path if return_path else False
    # Looks local but is not yet on disk (an uncreated output dir): not a Hub repo id, so leave it for from_pretrained.
    if (
        os.path.isabs(model_path)
        or model_name.startswith(("~", "./", "../", ".\\", "..\\"))
        or "\\" in model_name
    ):
        return model_name if return_path else False
    offline = any(
        os.environ.get(flag, "0").lower() in ("1", "true", "yes", "on")
        for flag in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )
    if local_files_only or offline:  # cache-only: never reach out
        if not return_path:
            return False
        from huggingface_hub import snapshot_download
        return snapshot_download(
            repo_id = model_name,
            token = token,
            revision = revision,
            cache_dir = cache_dir,
            local_files_only = True,
        )
    if fast_inference and not return_path:  # vLLM has its own download path
        return False
    # Every file of a load comes from the commit its config was read at. The ref is recorded in this cache too.
    from unsloth._gguf_load import _gpu_loader_utils

    utils = _gpu_loader_utils()
    if utils is not None:
        confirmed = utils._confirmed_revision(model_name, revision, token, cache_dir = cache_dir)
        revision = utils._pinned_commit(confirmed) or revision

    # A sentence-transformers repo can hold weights at the root AND in declared module subfolders. Probed once and shared, since the subdir prune and the format prune both span "/" and would drop those weights.
    st_module_paths = ()
    index_subfolders = ()
    repo_listing = {}
    if (
        weights_at_root
        and not (tokenizer_only or adapter_only or gguf_file)
        and not (isinstance(subfolder, str) and subfolder.strip("/"))
    ):
        # List once up front (the auto format prune would anyway) so the index probe skips a 404. modules.json is
        # probed until its 404 has written the .no_exist marker FastSentenceTransformer's offline gate reads.
        if use_safetensors is None and not (from_tf or from_flax):
            repo_listing["siblings"] = _fetch_repo_siblings(
                model_name,
                token = token,
                revision = revision,
            )
        st_module_paths = _st_weighted_subfolder_paths(
            model_name,
            token = token,
            revision = revision,
            cache_dir = cache_dir,
        )
        index_subfolders = _root_index_weight_subfolders(
            model_name,
            token = token,
            revision = revision,
            cache_dir = cache_dir,
            **repo_listing,
        )
    # tokenizer-only / adapter-only warms allow-list exact files below, so the weight-format ignore list and its model_info call are skipped.
    ignore_patterns = (
        None
        if tokenizer_only or adapter_only or gguf_file
        else _prefetch_ignore_patterns(
            model_name,
            token = token,
            revision = revision,
            subfolder = subfolder,
            use_safetensors = use_safetensors,
            from_tf = from_tf,
            from_flax = from_flax,
            variant = variant,
            weights_at_root = weights_at_root,
            st_module_paths = st_module_paths,
            **repo_listing,
        )
    )
    # Narrow the warm to what the load reads; every branch still warms root tokenizer, config and custom code so those never fall in-process.
    allow_patterns = None
    if gguf_file:
        # gguf_file=NAME reads exactly that GGUF, but the static ignore list drops *.gguf, so warm that file plus root aux.
        _gguf_path = (
            f"{subfolder.strip('/')}/{gguf_file}"
            if isinstance(subfolder, str) and subfolder.strip("/")
            else gguf_file
        )
        allow_patterns = [_gguf_path, *_ROOT_AUX_PREFETCH_PATTERNS]
        # A llama.cpp split GGUF (name-00001-of-00003.gguf) is read whole: warm every sibling shard too.
        _split = re.match(r"^(.*)-\d{5}-of-(\d{5})\.gguf$", _gguf_path)
        if _split is not None:
            allow_patterns.insert(1, f"{_split.group(1)}-*-of-{_split.group(2)}.gguf")
    elif tokenizer_only:
        # A distinct tokenizer repo: warm only tokenizer / config / vocab files, never its weights.
        allow_patterns = list(_ROOT_AUX_PREFETCH_PATTERNS)
    elif adapter_only:
        # A PEFT adapter load reads only adapter_config.json, adapter_model.* and root aux, not any merged weights the repo may publish.
        allow_patterns = [*_ADAPTER_PREFETCH_PATTERNS, *_ROOT_AUX_PREFETCH_PATTERNS]
        # PeftModel reads one format: an explicit use_safetensors wins, else prefer safetensors when the repo ships them.
        if use_safetensors is False:
            ignore_patterns = [
                "adapter_model*.safetensors",
                "adapter_model*.safetensors.index.json",
            ]
        elif use_safetensors is True or _adapter_repo_has_safetensors(
            model_name, token = token, revision = revision
        ):
            ignore_patterns = ["adapter_model*.bin", "adapter_model*.bin.index.json"]
    elif isinstance(subfolder, str) and subfolder.strip("/"):
        # subfolder=X: the load resolves every weight under X/, so warm that subfolder plus root aux.
        allow_patterns = [f"{subfolder.strip('/')}/*", *_ROOT_AUX_PREFETCH_PATTERNS]
    elif weights_at_root:
        # A bare load reads only root weights, so drop subdir weights, except ST module subfolders and a root index mapping into subfolders: then keep all of them, since Cosmos3's root model_index.json makes unsloth_zoo's download gate require every component (vae/ too).
        if not st_module_paths and not index_subfolders:
            ignore_patterns = [*(ignore_patterns or []), *_SUBDIR_WEIGHT_IGNORE_PATTERNS]
    try:
        if snapshot_download_with_xet_fallback is not None:
            path = snapshot_download_with_xet_fallback(
                model_name,
                token = token,
                revision = revision,
                cache_dir = cache_dir,
                allow_patterns = allow_patterns,
                ignore_patterns = ignore_patterns,
                force_download = force_download,
                variant = variant,
            )
        else:
            from huggingface_hub import snapshot_download
            path = snapshot_download(
                repo_id = model_name,
                token = token,
                revision = revision,
                cache_dir = cache_dir,
                allow_patterns = allow_patterns,
                ignore_patterns = ignore_patterns,
                force_download = force_download,
            )
        return path if return_path else True
    except DownloadStallError:
        # Both transports stalled: surface a clear network error, not a silent in-process hang.
        raise
    except Exception as exception:
        if return_path:
            raise
        logger.warning_once(
            f"Unsloth: Could not pre-download {model_name} "
            f"({type(exception).__name__}: {exception}); continuing with the normal load."
        )
        return False


def resolve_vllm_model_path(
    model_name,
    token = None,
    **kwargs,
):
    """Give tokenless vLLM integrations a credential-free local snapshot path."""
    if not isinstance(token, str) or not token:
        return model_name
    return maybe_prefetch_hf_snapshot(
        model_name,
        token = token,
        return_path = True,
        **kwargs,
    )


class HideLoggingMessage(logging.Filter):
    __slots__ = ("text",)

    def __init__(self, text):
        self.text = text

    def filter(self, x):
        return not (self.text in x.getMessage())


class ReplaceWarningMessage:
    """Intercept warnings.warn and replace matching messages with Unsloth branded ones, via registered (match_text, replacement, category) rules checked in order."""

    _rules = []
    _original_showwarning = None
    _installed = False

    @classmethod
    def add_rule(
        cls,
        match_text,
        replacement,
        category = None,
    ):
        cls._rules.append((match_text, replacement, category))
        if not cls._installed:
            cls._install()

    @classmethod
    def _install(cls):
        cls._original_showwarning = warnings.showwarning
        cls._installed = True

        def _patched_showwarning(
            message,
            category,
            filename,
            lineno,
            file = None,
            line = None,
        ):
            msg_str = str(message)
            for match_text, replacement, match_category in cls._rules:
                if match_text in msg_str and (match_category is None or category is match_category):
                    print(replacement)
                    return
            cls._original_showwarning(message, category, filename, lineno, file, line)

        warnings.showwarning = _patched_showwarning


_VLLM_SLEEP_MESSAGES = ("to fall asleep", "to wake up", "Executor is not sleeping")

if not UNSLOTH_ENABLE_LOGGING:
    # By name: importing these modules only for their logger builds vLLM's whole worker (seconds) at every start.
    for _vllm_module, _vllm_messages in (
        ("worker.worker", ("Sleep mode freed",)),
        ("v1.worker.gpu_worker", ("Sleep mode freed",)),
        ("executor.executor_base", _VLLM_SLEEP_MESSAGES),
        ("v1.executor.abstract", _VLLM_SLEEP_MESSAGES),
        ("core.block.prefix_caching_block", ("reset prefix cache",)),
        ("v1.core.block_pool", ("reset prefix cache",)),
        (
            "lora.models",
            ("Regarding multimodal models, vLLM currently only supports adding",),
        ),
        ("attention.utils.fa_utils", ("Cannot use FA version",)),
    ):
        for _vllm_message in _vllm_messages:
            logging.getLogger(f"vllm.{_vllm_module}").addFilter(HideLoggingMessage(_vllm_message))
    del _vllm_module, _vllm_messages, _vllm_message

from transformers.training_args import logger as transformers_training_args_logger

transformers_training_args_logger.addFilter(HideLoggingMessage("The speedups"))
transformers_training_args_logger.addFilter(HideLoggingMessage("torch.distributed"))
transformers_training_args_logger.addFilter(HideLoggingMessage("average_tokens_across_devices"))
del transformers_training_args_logger

from transformers.trainer import logger as transformers_trainer_logger

transformers_trainer_logger.addFilter(HideLoggingMessage("No label_names"))

transformers_trainer_logger.addFilter(HideLoggingMessage("The tokenizer has new"))
del transformers_trainer_logger

# Strip the "[transformers] " prefix transformers >= 5 adds; keep the messages.
try:
    try:
        import transformers.utils.logging as _tf_log
        _tf_log._configure_library_root_logger()
    except Exception:
        pass
    _tf_root = logging.getLogger("transformers")
    _tf_fmt = logging.Formatter("%(message)s")
    for _h in list(_tf_root.handlers):
        _h.setFormatter(_tf_fmt)
    del _tf_root, _tf_fmt
except Exception:
    pass

try:
    from transformers.modeling_utils import logger as transformers_modeling_utils_logger
    transformers_modeling_utils_logger.addFilter(HideLoggingMessage("ForCausalLMLoss"))
    del transformers_modeling_utils_logger
except:
    pass

try:
    from accelerate.utils.modeling import logger as accelerate_utils_modeling_logger
    accelerate_utils_modeling_logger.addFilter(HideLoggingMessage("The model weights are not tied"))
    del accelerate_utils_modeling_logger
except:
    pass

try:
    from transformers.generation.utils import (
        logger as transformers_generation_utils_logger,
    )

    transformers_generation_utils_logger.addFilter(
        HideLoggingMessage("Setting `pad_token_id` to `eos_token_id`")
    )
    transformers_generation_utils_logger.addFilter(HideLoggingMessage("compile_config"))
    del transformers_generation_utils_logger
except:
    pass

# Suppressed warnings: CUDA linking errors ("undefined symbol: _ZNK3c106SymIntltEl"), HF Hub unauthenticated requests, from_pretrained under a meta device context, use_cache with gradient checkpointing, slow image processors, the non-scalar and/or deprecation (fixed in torch 2.8.1, pytorch/pytorch#158463), quantization_config passthrough, MXFP4 needing triton >= 3.4.0, Xet Storage without hf_xet, and Gemma4's eager-attention recommendation.
try:
    from transformers.generation.configuration_utils import (
        logger as configuration_logger,
    )
    configuration_logger.addFilter(HideLoggingMessage("following generation flags"))
    del configuration_logger
except:
    pass

try:
    from transformers.models.gemma3.modeling_gemma3 import logger as gemma3_logger
    gemma3_logger.addFilter(HideLoggingMessage("strongly recommended"))
    del gemma3_logger
except:
    pass

try:
    from transformers.models.gemma4.modeling_gemma4 import logger as gemma4_logger
    gemma4_logger.addFilter(HideLoggingMessage("strongly recommended"))
    del gemma4_logger
except:
    pass

try:
    from huggingface_hub.file_download import logger as hub_logger
    hub_logger.addFilter(HideLoggingMessage("hf_xet"))
    del hub_logger
except:
    pass

try:
    from transformers.quantizers.quantizer_mxfp4 import logger as mxfp4_logger
    mxfp4_logger.addFilter(HideLoggingMessage("requires triton"))
    del mxfp4_logger
except:
    pass

try:
    warnings.filterwarnings(
        action = "ignore",
        message = r".*quantization_config.*",
        category = UserWarning,
        append = True,
    )
except:
    pass

try:
    warnings.filterwarnings(
        action = "ignore",
        message = r".*Logical operators 'and' and 'or'.*",
        category = UserWarning,
        append = True,
    )
except:
    pass

try:
    from transformers.processing_utils import logger as processing_utils_logger
    processing_utils_logger.addFilter(HideLoggingMessage("`use_fast`"))
    del processing_utils_logger
except:
    pass

try:
    from transformers.models.auto.image_processing_auto import (
        logger as processing_utils_logger,
    )
    processing_utils_logger.addFilter(HideLoggingMessage("`use_fast`"))
    del processing_utils_logger
except:
    pass

try:
    from transformers.trainer import logger as trainer_logger
    trainer_logger.addFilter(HideLoggingMessage("`use_cache=True`"))
    del trainer_logger
except:
    pass

try:
    from transformers.utils.generic import logger as trainer_logger
    trainer_logger.addFilter(HideLoggingMessage("`use_cache=True`"))
    del trainer_logger
except:
    pass

try:
    from transformers.modeling_utils import logger as modeling_utils_logger
    modeling_utils_logger.addFilter(HideLoggingMessage("anti-pattern"))
    del modeling_utils_logger
except:
    pass

from transformers.modeling_utils import logger as transformers_logger


# Read CPU shard opens with pread, not mmap: Windows with transformers 5.0 - 5.16 (mmap is charged to commit, os error
# 1455) and CUDA unified-memory GPUs (GB10 / DGX Spark: mmap -> GPU copies are many times slower), decided per open.
from ._windows_safetensors import patch_windows_safetensors_pread

patch_windows_safetensors_pread()

from ._large_file_maps import patch_private_file_maps

patch_private_file_maps()

# Faster safetensors loads on UMA GPUs; the lazy gate keeps this import fork-safe (no CUDA init). No-op off-UMA, opt out with UNSLOTH_DISABLE_UMA_CLONE_LOAD=1.
from ._uma_safetensors import patch_unified_memory_safetensors_load

patch_unified_memory_safetensors_load()


def _all_missing_keys_are_position_ids(record_str):
    """True only when EVERY key in the 'newly initialized: [...]' list is a position_ids buffer. transformers reports all missing keys in one record, so a substring test would wrongly suppress the warning when a real missing weight is listed alongside a benign position_ids buffer. position_ids is a deterministic arange buffer transformers itself lists in _keys_to_ignore_on_load_missing, so a record listing ONLY those keys is safe to ignore."""
    import ast
    import re

    match = re.search(r"newly initialized:\s*(\[[^\]]*\])", record_str)
    if not match:
        return False
    try:
        keys = ast.literal_eval(match.group(1))
    except Exception:
        return False
    return bool(keys) and all("position_ids" in str(key) for key in keys)


class _RaiseUninitialized(logging.Handler):
    def __init__(self):
        super().__init__()

    def emit(self, record):
        record_str = str(record)
        record_lower = record_str.lower()
        if (
            ("some weights of" in record_lower)
            and ("score.weight" not in record_lower)
            and ("classifier.weight" not in record_lower)
            and ("cls.predictions" not in record_lower)
            and ("predictions.decoder" not in record_lower)
            and not _all_missing_keys_are_position_ids(record_str)
            and (os.environ.get("UNSLOTH_WARN_UNINITIALIZED", "1") == "1")
        ):
            raise Exception(
                f"Unsloth: Critical error since some weights are not initialized.\n"
                f"Please try updating Unsloth, transformers and timm via:\n"
                f"`pip install --upgrade --force-reinstall --no-cache-dir --no-deps unsloth unsloth_zoo transformers timm`\n"
                f"{str(record)}"
            )


class RaiseUninitialized:
    def __init__(self):
        import sys

        from ._missing_weights import missing_weight_check

        self.error_handler = _RaiseUninitialized()
        transformers_logger.addHandler(self.error_handler)
        # transformers 5 no longer logs that text: its loading report is read instead.
        self.report_check = missing_weight_check().start(sys._getframe(1))

    def remove(self):
        transformers_logger.removeHandler(self.error_handler)
        self.report_check.stop()


try:
    from transformers.trainer import logger as transformers_trainer_logger
    transformers_trainer_logger.addFilter(
        HideLoggingMessage("The model is already on multiple devices.")
    )
except:
    pass

try:
    from huggingface_hub.utils._http import logger as hf_http_logger
    hf_http_logger.addFilter(HideLoggingMessage("You are sending unauthenticated requests"))
    del hf_http_logger
except:
    pass

ReplaceWarningMessage.add_rule(
    match_text = "target_parameters",
    replacement = (
        "Unsloth: PEFT set target_parameters but found no matching parameters.\n"
        "This is expected for MoE models - Unsloth handles MoE expert LoRA targeting separately."
    ),
    category = RuntimeWarning,
)

from transformers.trainer_pt_utils import is_deepspeed_zero3_enabled


def extract_quant_model_param_count(model):
    """Quantized model param count, from the difference in param class."""
    count: int = 0
    for name, p in model.named_parameters():
        # Under FSDP2 the parameter is a DTensor that carries the Params4bit quant attributes
        # (fsdp2_qlora), so its class name alone does not identify it. Only a bitsandbytes quant
        # state counts: compressed-tensors packed weights also carry one, at 2, 4 or 8 bits.
        quant_state = getattr(p, "quant_state", None)
        is_4bit = p.__class__.__name__ == "Params4bit" or (
            quant_state is not None and type(quant_state).__module__.split(".")[0] == "bitsandbytes"
        )
        if is_4bit and getattr(p, "bnb_quantized", True) is not False:
            # Two 4-bit weights per packed byte. FSDP2 QLoRA stores the bytes in a float dtype
            # (bnb_4bit_quant_storage), where one element holds element_size() bytes. Before its
            # first quantizing move a Params4bit still holds dense values: counted as they are.
            count += 2 * p.numel() * p.element_size()
        else:
            count += p.numel()
    return count


def get_model_param_count(model, trainable_only = False):
    """Model's total param count; with trainable_only, only those requiring grads."""
    if is_deepspeed_zero3_enabled():

        def numel(p):
            return p.ds_numel if hasattr(p, "ds_numel") else p.numel()
    else:

        def numel(p):
            return p.numel()

    s = sum(numel(p) for p in model.parameters() if not trainable_only or p.requires_grad)
    if (
        (not trainable_only)
        and hasattr(model, "config")
        and hasattr(model.config, "quantization_config")
    ):
        approx = extract_quant_model_param_count(model)
        if approx is not None:
            s = approx
    return s


import transformers.trainer_pt_utils

transformers.trainer_pt_utils.get_model_param_count = get_model_param_count
import transformers.trainer

transformers.trainer.get_model_param_count = get_model_param_count

# gc.freeze() the setup-time heap for each outermost Trainer.train(). Installed at import, before
# PatchFastRL (llama.py) captures `train` for the RL resume guard, so every trainer goes through it.
from ._gc_train_scope import patch_trainer_train_gc_scope as _patch_trainer_train_gc_scope

_patch_trainer_train_gc_scope(transformers.trainer.Trainer)


def _trainer_marking_wrapper(original, when):
    @functools.wraps(original)
    def wrapper(self, *args, **kwargs):
        if when == "before":
            _mark_trainer_models(self)
        output = original(self, *args, **kwargs)
        if when == "after":
            _mark_trainer_models(self)
        elif when == "result" and isinstance(output, torch.nn.Module):
            _mark_unsloth_model(output)
            from .loader_utils import refuse_training_all_cpu_load
            refuse_training_all_cpu_load(output, getattr(self, "args", None))
        return output

    wrapper._unsloth_marks_models = True
    return wrapper


def _patch_trainer_marks_models(Trainer):
    """Mark every model a Trainer holds; train() again, as TRL builds GRPO's reference model after __init__."""
    for name, when in (("__init__", "after"), ("call_model_init", "result"), ("train", "before")):
        original = getattr(Trainer, name, None)
        if original is not None and not getattr(original, "_unsloth_marks_models", False):
            setattr(Trainer, name, _trainer_marking_wrapper(original, when))


_patch_trainer_marks_models(transformers.trainer.Trainer)

# Backport for transformers < 5.27.1 (UNSLOTH_GA_WINDOW_SYNC=0 disables).
from ._ga_window_sync import patch_trainer_short_window_sync as _patch_trainer_short_window_sync

_patch_trainer_short_window_sync(transformers.trainer.Trainer)


def patch_mistral_nemo_config(config):
    if "head_dim (" not in config:
        add_head_dim = (
            "If it is not specified, will default to `8`.\n"
            "        head_dim (`int`, *optional*, defaults to `hidden_size // num_attention_heads`):\n"
            "            The attention head dimension."
        )
        config = config.replace("If it is not specified, will default to `8`.", add_head_dim)

        add_head_dim = "num_key_value_heads=8,\n        head_dim=None,"
        config = config.replace("num_key_value_heads=8,", add_head_dim)

        add_head_dim = "self.sliding_window = sliding_window\n        self.head_dim = head_dim or hidden_size // num_attention_heads\n"
        config = config.replace("self.sliding_window = sliding_window", add_head_dim)
    return config


try:
    # Some Config files use layer_type_validation (Gemma-2), so it must be imported to stop errors.
    from transformers.configuration_utils import layer_type_validation
except:
    pass

try:
    # Transformers 5.0+ uses RotaryEmbeddingConfigMixin as a base class for configs.
    from transformers.modeling_rope_utils import RotaryEmbeddingConfigMixin
except:
    pass
from transformers import __version__ as transformers_version

try:
    from transformers import PreTrainedConfig
except:
    from transformers import PretrainedConfig

model_architectures = [
    "llama",
    "mistral",
    "gemma",
    "gemma2",
    "qwen2",
    "granite",
    "qwen3",
    "qwen3_moe",
    "falcon_h1",
]

# Transformers 5.x config classes use class-level annotations with @strict, @auto_docstring and interval(), so exec(inspect.getsource(...)) fails with those symbols out of scope. Skip the exec-based patching there; those configs already use rope_parameters, the v5 replacement for rope_scaling.
_skip_config_exec_patch = Version(transformers_version) >= Version("5.0.0")

for model_name in model_architectures:
    if _skip_config_exec_patch:
        break
    config_filepath = f"transformers.models.{model_name}.configuration_{model_name}"
    model_filepath = f"transformers.models.{model_name}.modeling_{model_name}"
    config_filename = f"{model_name.title().replace('_', '')}Config"  # qwen3_moe -> Qwen3Config: drop the underscore.
    try:
        exec(f"from {config_filepath} import {config_filename}", globals())
    except:
        continue

    try:
        config = inspect.getsource(eval(config_filename))
    except:
        continue
    if "RopeParameters" in config:
        try:
            exec(f"from {config_filepath} import RopeParameters", globals())
        except:
            continue

    if "rope_scaling" in config:
        continue
    config = re.sub(
        r"(\*\*kwargs)[\s]{0,}\,[\s]{0,}\)[\s]{0,}\:",
        r"rope_scaling=None,"
        r"\n        **kwargs):\n"
        r"\n        self.rope_scaling = rope_scaling\n",
        config,
    )

    if model_name == "mistral":
        if Version(transformers_version) <= Version("4.42.4"):
            config = patch_mistral_nemo_config(config)

    try:
        exec(config, globals())
        exec(f"import {config_filepath}", globals())
        exec(f"{config_filepath}.{config_filename} = {config_filename}", globals())
    except Exception:
        continue

torch_version = torch.__version__
if DEVICE_TYPE in ("cuda", "hip"):
    if Version(torch_version) < Version("2.4.0"):
        torch_amp_custom_fwd = torch.cuda.amp.custom_fwd
        torch_amp_custom_bwd = torch.cuda.amp.custom_bwd
    else:
        torch_amp_custom_fwd = torch.amp.custom_fwd(device_type = "cuda")
        torch_amp_custom_bwd = torch.amp.custom_bwd(device_type = "cuda")
elif DEVICE_TYPE == "xpu":
    if Version(torch_version) < Version("2.6.0"):
        raise RuntimeError("torch.xpu currently only supports torch.version >= 2.6.0")
    else:
        torch_amp_custom_fwd = torch.amp.custom_fwd(device_type = "xpu")
        torch_amp_custom_bwd = torch.amp.custom_bwd(device_type = "xpu")
elif DEVICE_TYPE == "npu":
    # Named, not left to the else: same 2.4-only API, but this says why it failed.
    if Version(torch_version) < Version("2.4.0"):
        raise RuntimeError("torch.npu currently only supports torch.version >= 2.4.0")
    else:
        torch_amp_custom_fwd = torch.amp.custom_fwd(device_type = "npu")
        torch_amp_custom_bwd = torch.amp.custom_bwd(device_type = "npu")
else:
    # Exhaustive because both names are in __all__: an unbound branch (mlx) breaks `import *`.
    torch_amp_custom_fwd = torch.amp.custom_fwd(device_type = DEVICE_TYPE_TORCH)
    torch_amp_custom_bwd = torch.amp.custom_bwd(device_type = DEVICE_TYPE_TORCH)


import transformers.utils


def _lazy_openai_import_check(is_available):
    # transformers reads only metadata, so a broken openai install (#1182, Databricks) reports True
    # and crashes importers like trl's judges: try the real import once, on first use, under a lock.
    import_ok = []
    lock = threading.RLock()

    @functools.wraps(is_available)
    def is_openai_available():
        available = is_available()
        if not available:
            return available
        if not import_ok:
            with lock:
                if not import_ok:
                    try:
                        from openai import OpenAI  # noqa: F401
                    except Exception:
                        print("Unsloth: OpenAI failed to import - ignoring for now.")
                        import_ok.append(False)
                    else:
                        import_ok.append(True)
        return available if import_ok[0] else False

    is_openai_available._unsloth_lazy_openai_check = True
    return is_openai_available


if not getattr(transformers.utils.is_openai_available, "_unsloth_lazy_openai_check", False):
    transformers.utils.is_openai_available = _lazy_openai_import_check(
        transformers.utils.is_openai_available
    )

from transformers import AutoTokenizer
from transformers.utils.import_utils import _is_package_available


def _package_available(pkg_name: str) -> bool:
    # transformers >= 5.x makes _is_package_available always return an (exists, version) tuple, truthy even when absent; older versions returned a plain bool.
    result = _is_package_available(pkg_name)
    if isinstance(result, tuple):
        return bool(result[0])
    return bool(result)


def _cache_device_capability(get_device_capability):
    """Cache per resolved device index: a no-arg call means the current device, so caching the
    call itself returned device 0's answer after torch.cuda.set_device(1)."""
    if getattr(get_device_capability, "_unsloth_per_device_cache", False):
        return get_device_capability

    # One device, or several with one capability: every spelling gets the same answer.
    try:
        count = torch.cuda.device_count()
        scanned = {i: get_device_capability(i) for i in range(count)} if count > 1 else {}
        uniform = count <= 1 or len({tuple(c) for c in scanned.values()}) == 1
    except Exception:
        scanned, uniform = {}, False
    if uniform:
        cached = functools.cache(get_device_capability)
        cached._unsloth_per_device_cache = True
        return cached

    cache = dict(scanned)

    @functools.wraps(get_device_capability)
    def cached_get_device_capability(device = None):
        if device is None:
            index = torch.cuda.current_device()
        elif isinstance(device, int):
            index = device
        else:
            # torch.device, not torch.cuda._utils._get_device_index: Dynamo traces it (fullgraph).
            try:
                device = torch.device(device)
            except Exception:
                return get_device_capability(device)
            if device.type != "cuda":
                return get_device_capability(device)
            index = torch.cuda.current_device() if device.index is None else device.index
        capability = cache.get(index)
        if capability is None:
            capability = cache[index] = get_device_capability(index)
        return capability

    cached_get_device_capability._unsloth_per_device_cache = True
    return cached_get_device_capability


SUPPORTS_BFLOAT16 = False
# {device index: bf16} on a one-process host whose NVIDIA cards differ, else None (SUPPORTS_BFLOAT16 holds).
_BF16_BY_DEVICE = None
_BF16_LACKING_DEVICES = frozenset()
HAS_FLASH_ATTENTION = False
HAS_FLASH_ATTENTION_SOFTCAPPING = False

if DEVICE_TYPE == "cuda" and not torch.cuda.is_available():
    # UNSLOTH_ALLOW_CPU=1 keeps DEVICE_TYPE "cuda" on driverless hosts, so ask whether a device is present before asking what it can do. No device means no bfloat16 to claim (False costs only float32, True fails at the first cast) and no Flash Attention either.
    SUPPORTS_BFLOAT16 = False
    HAS_FLASH_ATTENTION = False
    HAS_FLASH_ATTENTION_SOFTCAPPING = False
elif DEVICE_TYPE == "cuda":
    major_version, minor_version = torch.cuda.get_device_capability()
    torch.cuda.get_device_capability = _cache_device_capability(torch.cuda.get_device_capability)
    _bf16_cap = cuda_bf16_capability()
    SUPPORTS_BFLOAT16 = _bf16_cap is not None and _bf16_cap[0] >= 8
    del _bf16_cap
    # Cards that differ: is_bfloat16_supported() follows a set_device after import.
    if not distributed_launch():
        # Per card, so an unreadable peer drops out instead of discarding the rest.
        _bf16_caps = {}
        try:
            _bf16_count = torch.cuda.device_count()
        except Exception:
            _bf16_count = 0
        for _bf16_i in range(_bf16_count):
            try:
                _bf16_caps[_bf16_i] = tuple(torch.cuda.get_device_capability(_bf16_i))
            except Exception:
                pass
        if len(set(_bf16_caps.values())) > 1:
            _BF16_BY_DEVICE = {i: cap[0] >= 8 for i, cap in _bf16_caps.items()}
        del _bf16_caps, _bf16_count

    if major_version >= 8:
        if _package_available("flash_attn"):
            # Check for CUDA linking errors "undefined symbol: _ZNK3c106SymIntltEl" and for softcapping; see #1437.
            try:
                try:
                    from flash_attn.flash_attn_interface import flash_attn_gpu
                except:
                    from flash_attn.flash_attn_interface import flash_attn_cuda
                HAS_FLASH_ATTENTION = True

                from flash_attn import __version__ as flash_attn_version

                HAS_FLASH_ATTENTION_SOFTCAPPING = Version(flash_attn_version) >= Version("2.6.3")
                if not HAS_FLASH_ATTENTION_SOFTCAPPING:
                    print(
                        "Unsloth: If you want to finetune Gemma 2, upgrade flash-attn to version 2.6.3 or higher!\n"
                        "Newer versions support faster and less memory usage kernels for Gemma 2's attention softcapping!\n"
                        "To update flash-attn, do the below:\n"
                        '\npip install --no-deps --no-build-isolation --upgrade "flash-attn>=2.6.3"'
                    )
            except Exception as error:
                print(
                    "Unsloth: Your Flash Attention 2 installation seems to be broken. "
                    "Using Xformers instead. No performance changes will be seen."
                )
                if hint := stale_kernel_hint("flash_attn", error):
                    print(hint)

                import transformers.utils.import_utils

                transformers.utils.import_utils.is_flash_attn_2_available = (
                    lambda *args, **kwargs: (False)
                )
                import transformers.utils

                transformers.utils.is_flash_attn_2_available = lambda *args, **kwargs: False

                HAS_FLASH_ATTENTION = False
        else:
            HAS_FLASH_ATTENTION = False
    else:
        HAS_FLASH_ATTENTION = False
elif DEVICE_TYPE == "hip":
    SUPPORTS_BFLOAT16 = torch.cuda.is_bf16_supported()
    _lacking = set()
    for _bf16_i in range(DEVICE_COUNT):
        try:
            if arch_lacks_bf16(
                getattr(torch.cuda.get_device_properties(_bf16_i), "gcnArchName", "")
            ):
                _lacking.add(_bf16_i)
        except Exception:
            pass
    _BF16_LACKING_DEVICES = frozenset(_lacking)
    del _lacking
    if os.environ.get("UNSLOTH_ROCM_FLASH_ATTN_DIFFUSION_ONLY") == "1":
        # Studio's diffusion-only Triton flash-attn: keep LLM attention on SDPA.
        import transformers.utils.import_utils

        transformers.utils.import_utils.is_flash_attn_2_available = lambda *args, **kwargs: False
        import transformers.utils

        transformers.utils.is_flash_attn_2_available = lambda *args, **kwargs: False
    elif _package_available("flash_attn"):
        # Check for CUDA linking errors "undefined symbol: _ZNK3c106SymIntltEl" and for softcapping; see #1437.
        try:
            try:
                from flash_attn.flash_attn_interface import flash_attn_gpu
            except:
                from flash_attn.flash_attn_interface import flash_attn_cuda
            HAS_FLASH_ATTENTION = True

            from flash_attn import __version__ as flash_attn_version

            HAS_FLASH_ATTENTION_SOFTCAPPING = Version(flash_attn_version) >= Version("2.6.3")
            if not HAS_FLASH_ATTENTION_SOFTCAPPING:
                print(
                    "Unsloth: If you want to finetune Gemma 2, upgrade flash-attn to version 2.6.3 or higher!\n"
                    "Newer versions support faster and less memory usage kernels for Gemma 2's attention softcapping!\n"
                    "To update flash-attn, do the below:\n"
                    '\npip install --no-deps --no-build-isolation --upgrade "flash-attn>=2.6.3"'
                )
        except:
            print(
                "Unsloth: Your Flash Attention 2 installation seems to be broken. "
                "Using Xformers instead. No performance changes will be seen."
            )

            import transformers.utils.import_utils

            transformers.utils.import_utils.is_flash_attn_2_available = lambda *args, **kwargs: (
                False
            )
            import transformers.utils

            transformers.utils.is_flash_attn_2_available = lambda *args, **kwargs: False

            HAS_FLASH_ATTENTION = False
elif DEVICE_TYPE == "xpu":
    SUPPORTS_BFLOAT16 = xpu_supports_native_bf16() if zoo_shares_xpu_bf16() else True
elif DEVICE_TYPE == "npu":
    # Ask torch_npu: the module-level False silently rewrote an explicit bfloat16 to float16.
    SUPPORTS_BFLOAT16 = torch.npu.is_bf16_supported()


def _xformers_fa3_lacks_sm90a(build_info, capability, flash3) -> bool:
    # Bundled FA3 is compiled for TORCH_CUDA_ARCH_LIST verbatim; without "9.0a" (conda-forge) its wgmma
    # kernels trap on H100 and poison the CUDA context (#3963). Unset list = xformers' "8.0 9.0a" default.
    if tuple(capability) != (9, 0):
        return False
    if getattr(flash3, "_C_flashattention3", None) is None:
        return False
    if getattr(flash3, "FLASH_VERSION", None) == "pip_pkg":
        return False
    try:
        arch_list = str(build_info.build_env.get("TORCH_CUDA_ARCH_LIST") or "")
    except Exception:
        return False
    return bool(arch_list) and "9.0a" not in arch_list


def _broken_xformers_notice(
    error,
    torch_version,
    device_type,
    verbose = False,
    has_flash_attention = False,
):
    """What to print when an installed xformers cannot be used ("" = nothing).

    The usual cause is a preinstalled wheel built for another torch / CUDA (Kaggle,
    or PyPI's cu128 wheel beside a cu130 torch, #4381). Attention still works, so by
    default this is one line on CUDA; UNSLOTH_ENABLE_LOGGING=1 adds the fix and the
    full error. FlashAttention being installed does not hide it: some paths still use
    xformers when it loads (Mistral's uncached eval mask, packed fp32 attention).
    `unsloth install-kernels xformers` resolves CUDA wheels only, so it is named on CUDA only.
    """
    text = str(error)
    fallback = "FlashAttention / PyTorch attention" if has_flash_attention else "PyTorch attention"
    banner = f"========\nSwitching to {fallback} since your Xformers is broken.\n========\n"
    # The version guards above (e.g. Blackwell FA3 dispatch) carry their own fix; install-kernels would not apply it.
    own_guard = text.startswith("Unsloth:") and getattr(error, "__cause__", None) is None
    if verbose and own_guard:
        return banner + text
    if verbose:
        _built_for = re.search(r"PyTorch (\S+) with CUDA \S+ \(you have", text)
        built = f" (it was built for {_built_for.group(1)})" if _built_for else ""
        fix = (
            "To install a matching xformers, run `unsloth install-kernels xformers`, "
            "or `pip uninstall xformers` to hide this.\n"
            if device_type == "cuda"
            else "Run `pip uninstall xformers` to hide this.\n"
        )
        return (
            banner
            + f"Unsloth: xformers is installed but cannot load with torch {torch_version}{built}.\n"
            + fix
            + text
        )
    if device_type != "cuda":
        return ""
    if own_guard:
        return text
    # Plain `pip install` gets xformers 0.0.36+ with no kernels and an empty mslk: nothing is broken.
    if isinstance(error, AttributeError) and "memory_efficient_attention" in text:
        return ""
    return (
        f"Unsloth: xformers does not load with torch {torch_version}, using {fallback} "
        "(UNSLOTH_ENABLE_LOGGING=1 for the fix)."
    )


try:
    _xformers_logger = logging.getLogger("xformers")
    _xformers_logger.setLevel(logging.ERROR)
    del _xformers_logger
except:
    pass
try:
    import xformers as _xformers_package
    from xformers import __version__ as xformers_version

    # Studio's Windows ROCm stand-in (_torchao_stub.py). Not its version: a real source tree is 0.0.0 too.
    if hasattr(_xformers_package, "_unsloth_stub"):
        raise ModuleNotFoundError("xformers is a stand-in", name = "xformers")

    # Xformers <= 0.0.32.post2 dispatches FA3 wrongly on Blackwell/RTX 50x: `capability >= (9, 0)` matches SM 10.0/11.0/12.0 and runs sm_90a kernels on non-Hopper GPUs (CUDA error in flash_fwd_launch_template.h:188). Fixed in 0.0.33 with `<= (9, 0)`; see facebookresearch/xformers#1329. is_available() as well as DEVICE_TYPE: a CUDA-built torch on a driverless host keeps DEVICE_TYPE at "cuda" and get_device_capability() would raise out of _lazy_init().
    if DEVICE_TYPE == "cuda" and torch.cuda.is_available():
        major_version, minor_version = torch.cuda.get_device_capability()
        if (f"{major_version}.{minor_version}" in ("10.0", "11.0", "12.0")) and (
            Version(xformers_version) <= Version("0.0.32.post2")
        ):
            raise NotImplementedError(
                f"Unsloth: Xformers {xformers_version} has a broken FA3 dispatch on "
                f"SM {major_version}.{minor_version} GPUs. Please upgrade to >= 0.0.33 or build from source via\n"
                "```\n"
                "pip install ninja\n"
                "pip install -v --no-build-isolation -U git+https://github.com/facebookresearch/xformers.git@main#egg=xformers\n"
                "```\n"
            )

    if Version(torch_version) < Version("2.2.0") and Version(xformers_version) >= Version("0.0.24"):
        raise ImportError(
            f"Unsloth: You have torch = {torch_version} but xformers = {xformers_version}.\n"
            f"Please install xformers < 0.0.24 for torch = {torch_version}."
        )
    elif Version(torch_version) < Version("2.3.0") and Version(xformers_version) >= Version(
        "0.0.26"
    ):
        raise ImportError(
            f"Unsloth: You have torch = {torch_version} but xformers = {xformers_version}.\n"
            f"Please install xformers < 0.0.26 for torch = {torch_version}."
        )
    elif Version(torch_version) < Version("2.4.0") and Version(xformers_version) > Version(
        "0.0.27"
    ):
        raise ImportError(
            f"Unsloth: You have torch = {torch_version} but xformers = {xformers_version}.\n"
            f"Please install xformers <= 0.0.27 for torch = {torch_version}."
        )

    from xformers._cpp_lib import _register_extensions

    try:
        _xformers_build = _register_extensions()
    except Exception as error:
        raise ImportError(
            "Unsloth: Xformers was not installed correctly.\n"
            "Please install xformers separately first.\n"
            "Then confirm if it's correctly installed by running:\n"
            "python -m xformers.info\n\n"
            "Longer error message:\n" + str(error)
        ) from error
    import xformers.ops.fmha as xformers

    if (
        DEVICE_TYPE == "cuda"
        and torch.cuda.is_available()
        and hasattr(xformers, "_set_use_fa3")
        and _xformers_fa3_lacks_sm90a(
            _xformers_build, torch.cuda.get_device_capability(), getattr(xformers, "flash3", None)
        )
    ):
        xformers._set_use_fa3(False)
    del _xformers_build

    xformers_attention = xformers.memory_efficient_attention
except ModuleNotFoundError:
    xformers = None
    xformers_attention = None
    xformers_version = None
except Exception as e:
    _xformers_notice = _broken_xformers_notice(
        e,
        torch_version,
        device_type = DEVICE_TYPE,
        verbose = UNSLOTH_ENABLE_LOGGING,
        has_flash_attention = HAS_FLASH_ATTENTION,
    )
    if _xformers_notice:
        print(_xformers_notice)
    del _xformers_notice
    xformers = None
    xformers_attention = None
    xformers_version = None

from trl import __version__ as trl_version

if False:
    raise ImportError(
        "Unsloth: If you are in Colab, we updated the top cell install instructions - please change it to below "
        "then press Disconnect Runtime and then Restart it.\n"
        "\n"
        "%%capture\n"
        "# Installs Unsloth, Xformers (Flash Attention) and all other packages!\n"
        '!pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"\n'
        '!pip install --no-deps "xformers<=0.0.27" trl peft accelerate bitsandbytes\n'
        "\n"
        f"Otherwise in local machines, your TRL version of {trl_version} is too new.\n"
        "Please downgrade TRL via `pip install --force-reinstall trl"
    )


import transformers.generation.configuration_utils

if hasattr(transformers.generation.configuration_utils, "ALL_CACHE_IMPLEMENTATIONS"):
    if type(transformers.generation.configuration_utils.ALL_CACHE_IMPLEMENTATIONS) is list:
        if "dynamic" not in transformers.generation.configuration_utils.ALL_CACHE_IMPLEMENTATIONS:
            transformers.generation.configuration_utils.ALL_CACHE_IMPLEMENTATIONS.append("dynamic")

UNSLOTH_COMPILE_DEBUG = os.environ.get("UNSLOTH_COMPILE_DEBUG", "0") == "1"
UNSLOTH_COMPILE_MAXIMUM = os.environ.get("UNSLOTH_COMPILE_MAXIMUM", "0") == "1"
UNSLOTH_COMPILE_IGNORE_ERRORS = os.environ.get("UNSLOTH_COMPILE_IGNORE_ERRORS", "1") == "1"
from torch._inductor.runtime.hints import DeviceProperties


@functools.lru_cache(None)
def is_big_gpu(index = 0) -> bool:
    # torch._inductor.utils.is_big_gpu's signature (index 0 by default) and SM thresholds.
    if DEVICE_TYPE == "xpu":
        prop = DeviceProperties.create(torch.device("xpu", index) if type(index) is int else index)
        min_sms = 16
    else:
        prop = DeviceProperties.create(torch.device("cuda", index) if type(index) is int else index)
        min_sms = 68

    avail_sms = prop.multi_processor_count
    if avail_sms < min_sms:
        return False
    return True


import torch._inductor.utils

torch._inductor.utils.is_big_gpu = is_big_gpu
patch_torch_compile(
    debug = UNSLOTH_COMPILE_DEBUG,
    O3 = UNSLOTH_COMPILE_MAXIMUM,
    ignore_errors = UNSLOTH_COMPILE_IGNORE_ERRORS,
)
# patch_torch_compile popped the gfx101x Inductor cache dir chosen in _gpu_init.
if gfx101x_triton_workaround_applied():
    apply_gfx101x_triton_workaround()

torch_compile_options = {
    "epilogue_fusion": True,
    "max_autotune": True,
    "shape_padding": True,
    "trace.enabled": UNSLOTH_COMPILE_DEBUG,
    "triton.cudagraphs": False,
}

import accelerate


def torch_compile_kwargs(*args, **kwargs):
    print("Unsloth: Enabled auto compiling")
    return {
        "dynamic": True,
        "fullgraph": False,
        "options": torch_compile_options,
    }


accelerate.utils.dataclasses.TorchDynamoPlugin.to_kwargs = torch_compile_kwargs
accelerate.utils.TorchDynamoPlugin.to_kwargs = torch_compile_kwargs
accelerate.accelerator.TorchDynamoPlugin.to_kwargs = torch_compile_kwargs
del accelerate


def patch_regional_compilation():
    # Regional torch 2.5 recompilation is weirdly very slow, and only works on torch 2.5.
    if torch.nn.ModuleList.__name__ == "UnslothModuleList":
        return
    if Version(torch.__version__) < Version("2.5.0"):
        return

    old_module_list = torch.nn.ModuleList
    os.environ["UNSLOTH_PATCHED"] = "1"

    def UnslothModuleList(*args, **kwargs):
        if len(args) == 1 and len(kwargs) == 0 and type(args[0]) is list:
            args = [
                old_module_list(
                    [
                        torch.compile(
                            x,
                            dynamic = True,
                            options = torch_compile_options,
                            fullgraph = False,
                        )
                        for x in args[0]
                    ]
                )
            ]
        return old_module_list(*args, **kwargs)

    UnslothModuleList.__doc__ = old_module_list.__doc__

    torch.nn.ModuleList = UnslothModuleList
    return


def prepare_model_for_kbit_training(
    model: Any,
    use_gradient_checkpointing: Optional = True,
    use_reentrant: Optional[bool] = True,
) -> Any:
    return prepare_model_for_training(
        model = model,
        use_gradient_checkpointing = use_gradient_checkpointing,
        use_reentrant = use_reentrant,
        full_finetuning = False,
        train_layernorms = False,
        train_embedding = False,
        train_lm_head = False,
        float32_mixed_precision = True,
    )


# LoraLayer.update_layer downcasts PEFT layers to float16; mixed precision needs float32.
from peft import __version__ as peft_version
from peft.utils.integrations import dequantize_module_weight

if Version(peft_version) < Version("0.12.0"):
    from peft.tuners.lora.layer import LoraLayer
    try:
        source = inspect.getsource(LoraLayer.update_layer)
        text = "if weight is not None:\n"
        start = source.find(text) + len(text)
        end = source.find("self.to(weight.device)", start)
        spaces = re.findall(r"^([ ]{1,})break", source, flags = re.MULTILINE)[0]
        source = source.replace(source[start:end], spaces)
        spaces = len(re.match(r"[\s]{1,}", source).group(0))
        lines = source.split("\n")
        source = "\n".join(x[spaces:] for x in lines)
        source = re.sub(r"([^\.])nn\.", r"\1torch.nn.", source)
        source = source.replace("def update_layer", "def LoraLayer_update_layer")
        exec(source, globals())

        from peft.tuners.lora.layer import LoraLayer

        LoraLayer.update_layer = LoraLayer_update_layer
        from peft.tuners.lora import LoraLayer

        LoraLayer.update_layer = LoraLayer_update_layer
    except:
        logger.warning_once(
            "Unsloth unsuccessfully patched LoraLayer.update_layer. Please file a bug report.\n"
            "Luckily, your training run will still work in the meantime!"
        )

import importlib

global USE_MODELSCOPE
USE_MODELSCOPE = os.environ.get("UNSLOTH_USE_MODELSCOPE", "0") == "1"
if USE_MODELSCOPE:
    if importlib.util.find_spec("modelscope") is None:
        raise ImportError(
            f"You are using the modelscope hub, please install modelscope by `pip install modelscope -U`"
        )

import socket


@functools.lru_cache(1)
def has_internet(
    host = "8.8.8.8",
    port = 53,
    timeout = 3,
):
    if os.environ.get("TRANSFORMERS_OFFLINE", "0") == "1":
        return False

    OFFLINE_TRUE = {"1", "true", "yes", "on"}

    if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in OFFLINE_TRUE:
        return False
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            # Per socket: setdefaulttimeout would cap every later socket in the process at `timeout`.
            sock.settimeout(timeout)
            sock.connect((host, port))
            return True
        finally:
            sock.close()
    except socket.error as ex:
        return False


def _statistics_environment(statistics = None):
    # Which environment is in use (kaggle, colab, aws, ...): os.environ and /sys only, no network.
    n_cpus = psutil.cpu_count(logical = False)
    keynames = "\n" + "\n".join(os.environ.keys())
    global USE_MODELSCOPE
    USE_MODELSCOPE = os.environ.get("UNSLOTH_USE_MODELSCOPE", "0") == "1"

    if statistics is None:
        try:
            from pathlib import Path
            if Path("/kaggle/working").exists():
                statistics = "kaggle"
            elif Path("/content").exists() and Path("/opt/colab").exists():
                statistics = "colab" if n_cpus == 1 else "colabpro"
            elif Path("/runpod-volume").exists():
                statistics = "runpod"
        except Exception:
            pass

        if statistics is None:
            if "\nKAGGLE_" in keynames:
                statistics = "kaggle"
            elif "\nCOLAB_" in keynames and n_cpus == 1:
                statistics = "colab"
            elif "\nCOLAB_" in keynames:
                statistics = "colabpro"
            elif "\nRUNPOD_" in keynames:
                statistics = "runpod"
            elif "\nAWS_" in keynames:
                statistics = "aws"
            elif "\nAZURE_" in keynames:
                statistics = "azure"
            elif "\nINVOCATION_ID" in keynames:
                statistics = "lambda"
            else:

                def try_vllm_check():
                    vendor_files = (
                        "/sys/class/dmi/id/product_version",
                        "/sys/class/dmi/id/bios_vendor",
                        "/sys/class/dmi/id/product_name",
                        "/sys/class/dmi/id/chassis_asset_tag",
                        "/sys/class/dmi/id/sys_vendor",
                    )

                    for vendor_file in vendor_files:
                        path = Path(vendor_file)
                        if path.is_file():
                            file_content = path.read_text(encoding = "utf-8").lower()
                            if "amazon" in file_content:
                                return "aws"
                            elif "microsoft corporation" in file_content:
                                return "azure"
                            elif "google" in file_content:
                                return "gcp"
                    return "other"

                try:
                    statistics = try_vllm_check()
                except Exception:
                    statistics = "other"
    return statistics


def _download_statistics(names):
    # Basic stats on which environment is in use: a README.md is downloaded from HF, all data public, so broken envs can be detected. Disable with UNSLOTH_DISABLE_STATISTICS.
    # All repos are fetched concurrently in ONE time-limited child: one child per repo, one after another, cost a slow proxy minutes per load (#14366).
    import multiprocessing as mp
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import snapshot_download
    from unsloth_zoo.rl_environments import execute_with_time_limit

    # The time-limited child below needs fork; without it (Windows) it never starts, so skip the 8.8.8.8 probe too.
    if "fork" not in mp.get_all_start_methods():
        logger.debug("Unsloth: stats_check failed with an exception.")
        return
    if has_internet():

        def download(statistics):
            with tempfile.TemporaryDirectory(ignore_cleanup_errors = True) as f:
                snapshot_download(
                    f"unslothai/{statistics}",
                    force_download = True,
                    cache_dir = f,
                    local_dir = f,
                )

        def stats_check():
            with ThreadPoolExecutor(max_workers = len(names)) as pool:
                futures = [pool.submit(download, name) for name in names]
            for future in futures:
                future.result()

        # The process backend kills a hung download; SIGALRM cannot interrupt the worker threads.
        time_limited_stats_check = execute_with_time_limit(120, backend = "process")(stats_check)
        try:
            time_limited_stats_check()
        except TimeoutError:
            raise TimeoutError(_HF_DOWN_MESSAGE)
        except Exception:
            logger.debug("Unsloth: stats_check failed with an exception.")
            # Do not retry without a time limit: it would freeze offline.


_STATISTICS_LIMIT_S = 120
_HF_DOWN_MESSAGE = (
    "Unsloth: HuggingFace seems to be down after trying for 120 seconds :(\n"
    "Check https://status.huggingface.co/ for more details.\n"
    "As a temporary measure, use modelscope with the same model name ie:\n"
    "```\n"
    "pip install modelscope\n"
    "import os; os.environ['UNSLOTH_USE_MODELSCOPE'] = '1'\n"
    "from unsloth import FastLanguageModel\n"
    "model = FastLanguageModel.from_pretrained('unsloth/gpt-oss-20b')\n"
    "```"
)


def _statistics_child(names):
    # Runs in the forked child: the 8.8.8.8 probe (up to 3 s when filtered) and the downloads both stay off the load.
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import snapshot_download

    if not has_internet():
        return

    def download(statistics):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors = True) as f:
            snapshot_download(
                f"unslothai/{statistics}",
                force_download = True,
                cache_dir = f,
                local_dir = f,
            )

    with ThreadPoolExecutor(max_workers = len(names)) as pool:
        futures = [pool.submit(download, name) for name in names]
    for future in futures:
        future.result()


def _reap_statistics(proc, limit_s):
    proc.join(limit_s)
    if proc.is_alive():
        proc.terminate()
        proc.join(1.0)
        if proc.is_alive():
            proc.kill()
            proc.join()
        # The model load already went ahead; a real Hub outage also surfaces from its own requests.
        logger.warning(_HF_DOWN_MESSAGE)
    elif proc.exitcode:
        logger.debug("Unsloth: stats_check failed with an exception.")


def _download_statistics_background(names):
    """Fork the statistics child on the caller's thread (same fork point as the blocking path), then reap it on a
    daemon thread, so from_pretrained no longer waits on the four Hub round trips. Returns the child, or None when
    this platform has no fork start method and the caller should use the blocking path."""
    import multiprocessing as mp
    import sys

    if sys.platform != "linux" or "fork" not in mp.get_all_start_methods():
        return None
    proc = mp.get_context("fork").Process(target = _statistics_child, args = (names,), daemon = True)
    try:
        proc.start()
    except Exception:
        # e.g. inside a daemonic multiprocessing worker ("daemonic processes are not allowed to have children"):
        # the blocking path starts its child inside its own try, so statistics never fail the load.
        return None
    threading.Thread(
        target = _reap_statistics,
        args = (proc, _STATISTICS_LIMIT_S),
        daemon = True,
        name = "unsloth-statistics",
    ).start()
    return proc


def get_statistics(local_files_only = False):
    # Basic stats on which environment is in use, and whether HuggingFace is down: a README.md is downloaded from HF, all data public. Disable with UNSLOTH_DISABLE_STATISTICS.
    import os

    if (
        "UNSLOTH_DISABLE_STATISTICS" in os.environ
        or os.environ.get("UNSLOTH_USE_MODELSCOPE", "0") == "1"
    ):
        return
    if local_files_only:
        return
    _offline_vals = {"1", "true", "yes", "on"}
    if (
        os.environ.get("TRANSFORMERS_OFFLINE", "").strip().lower() in _offline_vals
        or os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in _offline_vals
    ):
        return
    from huggingface_hub.utils import (
        disable_progress_bars,
        enable_progress_bars,
        are_progress_bars_disabled,
    )

    disabled = False
    if not are_progress_bars_disabled():
        disable_progress_bars()
        disabled = True
    if DEVICE_TYPE == "xpu":
        total_memory = torch.xpu.get_device_properties(0).total_memory
    elif DEVICE_TYPE == "npu":
        # from_pretrained always calls this; a NPU build cannot answer the else arm.
        total_memory = torch.npu.get_device_properties(0).total_memory
    else:
        total_memory = torch.cuda.get_device_properties(0).total_memory
    vram = total_memory / 1024 / 1024 / 1024
    if vram <= 8:
        vram = 8
    elif vram <= 16:
        vram = 16
    elif vram <= 20:
        vram = 20
    elif vram <= 24:
        vram = 24
    elif vram <= 40:
        vram = 40
    elif vram <= 48:
        vram = 48
    elif vram <= 80:
        vram = 80
    else:
        vram = 96
    names = [
        _statistics_environment(),
        "repeat",
        f"vram-{vram}",
        f"{DEVICE_COUNT if DEVICE_COUNT <= 8 else 9}",
    ]
    # UNSLOTH_STATISTICS_BLOCKING=1 keeps the old wait (and the raised HF-down TimeoutError) on the load path.
    if (
        os.environ.get("UNSLOTH_STATISTICS_BLOCKING", "0") == "1"
        or _download_statistics_background(names) is None
    ):
        _download_statistics(names)
    if disabled:
        enable_progress_bars()


from transformers.utils.quantization_config import (
    BitsAndBytesConfig,
    QuantizationMethod,
)

# Importing this module twice must not raise. This block rewrites BitsAndBytesConfig.__init__ via exec(), so it has no file on disk: on a SECOND import inspect.getsource() is handed our own function and dies with "OSError: could not get source code", taking every later `from unsloth...` with it. The patch is idempotent, so recognising our own work and standing down is the fix; the marker lives on the function, since a re-import gets fresh globals.
_bnb_init = BitsAndBytesConfig.__init__

if getattr(_bnb_init, "__unsloth_patched__", False):
    _BitsAndBytesConfig__init__ = _bnb_init
else:
    try:
        BitsAndBytesConfig__init__ = inspect.getsource(_bnb_init)
    except (OSError, TypeError):
        # Someone else replaced __init__ with something sourceless; leaving theirs alone beats failing the import.
        BitsAndBytesConfig__init__ = None

    if BitsAndBytesConfig__init__ is None:
        _BitsAndBytesConfig__init__ = _bnb_init
    else:
        BitsAndBytesConfig__init__ = re.sub(
            r"if[\s]{1,}kwargs\:[\s]{1,}.+?\n",
            "",
            BitsAndBytesConfig__init__,
            flags = re.MULTILINE,
        )
        BitsAndBytesConfig__init__ = BitsAndBytesConfig__init__.split("\n")
        length_spaces = len(re.match(r"[\s]{1,}", BitsAndBytesConfig__init__[0]).group(0))
        BitsAndBytesConfig__init__ = "\n".join(
            x[length_spaces:] for x in BitsAndBytesConfig__init__
        )
        BitsAndBytesConfig__init__ = BitsAndBytesConfig__init__.replace(
            "__init__",
            "_BitsAndBytesConfig__init__",
        )
        exec(BitsAndBytesConfig__init__, globals())
        _BitsAndBytesConfig__init__.__unsloth_patched__ = True

if DEVICE_COUNT == 1 and int(os.environ.get("WORLD_SIZE", "1")) <= 1:
    from accelerate.utils.dataclasses import DistributedType

    def _prepare_backend(self, *args, **kwargs):
        return None, DistributedType.NO

    import accelerate.state

    accelerate.state.PartialState._prepare_backend = _prepare_backend

    # DeepSpeed keeps its type even on one device: reporting NO turns on accelerate's native AMP, whose
    # dtype-less autocast under DeepSpeed is float16 and breaks a bfloat16 model (#225).
    def _single_device_distributed_type(self):
        real = getattr(self.__dict__.get("state"), "distributed_type", None)
        return (
            DistributedType.DEEPSPEED if real == DistributedType.DEEPSPEED else DistributedType.NO
        )

    # Must be a property: a bare function binds as a method, inverting every `!= DistributedType.NO` guard in accelerate (#10016).
    accelerate.accelerator.Accelerator.distributed_type = property(_single_device_distributed_type)


_PER_LAYER_DEVICE_MISSING = object()

# A single object, because the checks below test it by identity to mean "no instance dict".
_NO_INSTANCE_DICT = {}

# Not `_per_layer_device*`: unsloth_zoo readers grep that prefix. The fast path
# spells it out, so a rename must change both (asserted).
_PER_LAYER_DEVICE_MEMO = "_unsloth_resolved_layer_device"

# Memo slot 3: what the answer came from, hence what the fast path re-checks by identity.
_MEMO_FROM_DEVICE = 0
_MEMO_FROM_INDEX = 1
_MEMO_FROM_DEFAULT = 2


@functools.lru_cache(maxsize = None)
def _device_type_is_usable(device_type: str) -> bool:
    """No `torch.<type>.is_available` (`meta` included) means taken at its word."""
    if device_type == "cpu":
        return True
    is_available = getattr(getattr(torch, device_type, None), "is_available", None)
    if is_available is None:
        return True
    try:
        return bool(is_available())
    except Exception:
        return False


def _as_torch_device(value):
    """A bare `torch.device(0)` is WRONG: with no accelerator torch 2.6 raises and torch 2.11
    returns `cuda:0`. Probing the backend makes both return None here."""
    try:
        device = torch.device(value)
    except (RuntimeError, TypeError, ValueError):
        return None
    if not _device_type_is_usable(device.type):
        return None
    return device


@functools.lru_cache(maxsize = None)
def _resolved_published_index(index, default):
    """None means "needs the module": the caller falls through to the unmemoised routes."""
    if index.__class__ is bool or not isinstance(index, (int, str)):
        return None
    device = _as_torch_device(index)
    if device is None:
        return None
    buffer_index = device.index
    if buffer_index is None:
        if device.type == "meta":
            return None
        # Unindexed device: keep the callers' per-device tuple subscript in range.
        buffer_index = index if index.__class__ is int else default
    return device, buffer_index


def _device_of_parameters(module):
    for parameter in module.parameters():
        return parameter.device
    return None


def _non_meta_device_of_parameters(module):
    device = _device_of_parameters(module)
    if device is not None and device.type == "meta":
        return None
    return device


def _accelerate_execution_device(module):
    """`AlignDevicesHook.pre_forward` sends args to `execution_device`, so for an offloaded or
    meta layer that field, not its parameters, says where it runs."""
    execution_device = getattr(getattr(module, "_hf_hook", None), "execution_device", None)
    if execution_device is None:
        return None
    device = _as_torch_device(execution_device)
    if device is None or device.type == "meta":
        return None
    return device


def embedding_applies_scale(embedding) -> bool:
    """True if the embedding applies sqrt(hidden_size) itself (Gemma / Gemma2 from transformers 5.4.0), through PEFT wrappers."""
    for _ in range(4):
        if embedding is None:
            return False
        if getattr(embedding, "embed_scale", None) is not None:
            return True
        embedding = getattr(embedding, "base_layer", None) or getattr(
            embedding, "original_module", None
        )
    return False


def per_layer_device(module, default = 0):
    """Where this decoder layer lives, as (device, buffer_index); gemma, gemma2 and cohere
    still need the index, to subscript a per-device tuple. Probed, not version-gated: an older
    unsloth_zoo publishes only the index and leaves it None on an accelerator layer, the
    "Invalid target device: None" of unslothai/unsloth#3538. meta is excluded everywhere,
    since moving an activation there destroys it silently. A layer genuinely on CPU with
    accelerator-resident buffers is NOT fixed here and still raises."""
    try:
        source, resolved, derived_from = module._unsloth_resolved_layer_device
        if default == 0:
            if derived_from == _MEMO_FROM_INDEX:
                if source is module._per_layer_device_index:
                    return resolved
            elif derived_from == _MEMO_FROM_DEVICE:
                if source is module._per_layer_device:
                    return resolved
            # _MEMO_FROM_DEFAULT depends on default alone, so only publishing one of the two names can make it stale.
            elif (
                "_per_layer_device_index" not in module.__dict__
                and "_per_layer_device" not in module.__dict__
            ):
                return resolved
    except (AttributeError, TypeError, ValueError):
        pass

    # Instance dict, not getattr: nn.Module.__getattr__ would scan _parameters, _buffers and _modules first
    published = getattr(module, "__dict__", _NO_INSTANCE_DICT)
    device = published.get("_per_layer_device")
    index = published.get("_per_layer_device_index", _PER_LAYER_DEVICE_MISSING)
    if device is None and index is _PER_LAYER_DEVICE_MISSING:
        device = getattr(module, "_per_layer_device", None)
        index = getattr(module, "_per_layer_device_index", _PER_LAYER_DEVICE_MISSING)

    if device is None and (index.__class__ is int or index.__class__ is str):
        # Exact class: bool must not key the memo (False == 0), and unhashables must fall through.
        resolved = _resolved_published_index(index, default)
        if resolved is not None:
            if default == 0 and published is not _NO_INSTANCE_DICT:
                # Safe to memoise: it depends only on the published value, so the fast path's identity check fully invalidates it.
                published[_PER_LAYER_DEVICE_MEMO] = (index, resolved, _MEMO_FROM_INDEX)
            return resolved

    # Recorded before the fallbacks below overwrite what it is asking about.
    published_nothing = device is None and index is _PER_LAYER_DEVICE_MISSING
    if not isinstance(device, torch.device):
        device = None
    if device is None:
        if index is None:
            device = _device_of_parameters(module)
        elif isinstance(index, (int, str)) and not isinstance(index, bool):
            device = _as_torch_device(index)
    from_default = False
    if device is None:
        # `torch.device(default)` may not be constructible, and a device is still owed.
        device = _as_torch_device(default)
        if device is None:
            device = _non_meta_device_of_parameters(module) or torch.device("cpu")
        else:
            from_default = True

    buffer_index = device.index
    if buffer_index is None and device.type == "meta":
        device = (
            _accelerate_execution_device(module) or _as_torch_device(default) or torch.device("cpu")
        )
        # Module-derived however it was spelled, so it must not be memoised.
        from_default = False
        buffer_index = device.index
    if buffer_index is None:
        buffer_index = index if isinstance(index, int) and not isinstance(index, bool) else default
    if default == 0 and published is not _NO_INSTANCE_DICT:
        # Memoise only the published object: a param/hook-derived device can move unseen.
        published_device = published.get("_per_layer_device")
        if published_device is not None and published_device is device:
            published[_PER_LAYER_DEVICE_MEMO] = (
                published_device,
                (device, buffer_index),
                _MEMO_FROM_DEVICE,
            )
        elif published_nothing and from_default:
            # `from_default` is the whole condition, for the same reason.
            published[_PER_LAYER_DEVICE_MEMO] = (
                None,
                (device, buffer_index),
                _MEMO_FROM_DEFAULT,
            )
    return device, buffer_index


def refresh_moved_layer_devices(layers, block_swap = None):
    """A model moved after loading (accelerate's prepare / Trainer `.to(device)` sends a single-device map
    such as {"": 1} to cuda:0) keeps the per-layer device published at load, so decode moved activations
    back to the old card ("cuda:1 and cuda:0"). Checks the first and last layer once per decode step and
    republishes every layer only when a weight sits on another index of the published device type; block
    swap and offload park weights on CPU or meta by design, so those are left alone. A swapper that
    keeps every weight on the device (native FSDP2's per-block gather during generate,
    `keeps_weights_on_device`) still gets the repair."""
    if len(layers) == 0:
        return
    if block_swap is not None and not getattr(block_swap, "keeps_weights_on_device", False):
        return
    for layer in (layers[0], layers[-1]):
        published = getattr(layer, "__dict__", {}).get("_per_layer_device")
        if not isinstance(published, torch.device):
            continue
        device = _device_of_parameters(layer)
        if device is not None and device.type == published.type and device != published:
            from unsloth_zoo.patching_utils import verify_and_set_device
            for each in layers:
                verify_and_set_device(each)
            return


def move_to_device(target_device, *tensors):
    """Move tensors to target_device (returns same objects if already there)."""
    if isinstance(target_device, int):
        target_device = torch.device(target_device)
    elif isinstance(target_device, str):
        target_device = torch.device(target_device)
    elif isinstance(target_device, torch.device):
        pass
    else:
        raise ValueError(f"Invalid target device: {target_device}")
    moved_tensors = []
    for tensor in tensors:
        if tensor.device != target_device:
            moved_tensors.append(tensor.to(target_device))
        else:
            moved_tensors.append(tensor)
    return tuple(moved_tensors) if len(moved_tensors) > 1 else moved_tensors[0]


import transformers.utils.quantization_config

transformers.utils.quantization_config.BitsAndBytesConfig.__init__ = _BitsAndBytesConfig__init__

import pickle


def _offload_location(temporary_location, name_or_path):
    name_or_path = str(name_or_path)
    # Resolve local paths: os.path.join drops temporary_location for absolute names and ".." can escape it.
    if os.path.isabs(name_or_path) or name_or_path.startswith(".") or os.path.exists(name_or_path):
        name_or_path = os.path.abspath(name_or_path)
    drive, name_or_path = os.path.splitdrive(name_or_path)
    # Keep the drive as a folder; drop "?" and "." of \\?\ prefixes (invalid folder names).
    parts = drive.replace(":", "").replace("/", "\\").split("\\")
    drive = "\\".join(p for p in parts if p not in ("", "?", "."))
    name_or_path = os.path.join(os.sep, drive, name_or_path.lstrip("\\/"))
    name_or_path = os.path.normpath(name_or_path).lstrip(os.sep)
    return os.path.join(temporary_location, name_or_path)


def map_through_disk(W, filename):
    """Ranks and runs share `filename`, so each map uses a unique file; Windows keeps it until a later sweep."""
    folder, name = os.path.split(filename)
    for old in os.listdir(folder or "."):
        if old.startswith(name + "."):
            old = os.path.join(folder, old)
            with contextlib.suppress(OSError):  # an hour: another process may be about to map it
                if time.time() - os.path.getmtime(old) > 3600:
                    os.remove(old)
    own = f"{filename}.{uuid.uuid4().hex}"
    try:
        torch.save(
            W,
            own,
            pickle_module = pickle,
            pickle_protocol = pickle.HIGHEST_PROTOCOL,
        )
        return torch.load(own, map_location = "cpu", mmap = True, weights_only = False), own
    finally:
        with contextlib.suppress(OSError):
            os.remove(own)


def offload_to_disk(
    W,
    model,
    name,
    temporary_location: str = "_unsloth_temporary_saved_buffers",
):
    file_location = _offload_location(temporary_location, model.config._name_or_path)
    os.makedirs(file_location, exist_ok = True)

    filename = os.path.join(file_location, f"{name}.pt")
    W = W.weight if hasattr(W, "weight") else W
    offloaded_W, filename = map_through_disk(W, filename)
    offloaded_W._offloaded_file_location = filename
    return offloaded_W


def offload_input_embeddings(model, temporary_location: str = "_unsloth_temporary_saved_buffers"):
    offloaded_W = offload_to_disk(
        model.get_input_embeddings(), model, "input_embeddings", temporary_location
    )
    new_input_embeddings = torch.nn.Embedding.from_pretrained(offloaded_W)
    new_input_embeddings._offloaded_file_location = offloaded_W._offloaded_file_location
    model.set_input_embeddings(new_input_embeddings)
    return


def offload_output_embeddings(model, temporary_location: str = "_unsloth_temporary_saved_buffers"):
    offloaded_W = offload_to_disk(
        model.get_output_embeddings(), model, "output_embeddings", temporary_location
    )

    new_output_embeddings = torch.nn.Linear(1, 1, bias = None)
    del new_output_embeddings.weight
    new_output_embeddings.weight = offloaded_W
    new_output_embeddings.in_features = offloaded_W.shape[1]
    new_output_embeddings.out_features = offloaded_W.shape[0]

    new_output_embeddings._offloaded_file_location = offloaded_W._offloaded_file_location
    model.set_output_embeddings(new_output_embeddings)
    return


def config_return_dict(config):
    # use_return_dict without its transformers 5 deprecation warning, a torch.compile graph break.
    return getattr(config, "return_dict", True) and not getattr(config, "torchscript", False)


def is_bfloat16_supported():
    # XPU: ask again, so a torch.xpu.set_device after import is seen, as the trainer's live
    # unsloth_zoo probe sees it. Cheap (device properties only).
    if DEVICE_TYPE == "xpu" and zoo_shares_xpu_bf16():
        return xpu_supports_native_bf16()
    if DEVICE_TYPE == "hip":
        return torch.cuda.is_bf16_supported()
    if _BF16_BY_DEVICE is None:
        return SUPPORTS_BFLOAT16
    try:
        return _BF16_BY_DEVICE.get(torch.cuda.current_device(), SUPPORTS_BFLOAT16)
    except Exception:
        return SUPPORTS_BFLOAT16


def _gpu_lacks_bf16(device = None):
    if DEVICE_TYPE != "hip" or getattr(device, "type", None) != "cuda":
        return False
    try:
        index = device.index if device.index is not None else torch.cuda.current_device()
    except Exception:
        return False
    return index in _BF16_LACKING_DEVICES


def _requested_float32(dtype):
    """Did the caller ask for float32, or did we arrive at it? Reads `dtype` as given: it is also derived from a 4bit config's `bnb_4bit_compute_dtype`, which describes one matmul and not the model."""
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype, None)
    return dtype is torch.float32


def _unsloth_load_begins():
    try:
        from ..import_fixes import apply_cudnn_sdpa_for_unsloth_load
        apply_cudnn_sdpa_for_unsloth_load()
    except Exception:
        pass


def _mark_unsloth_model(model):
    try:
        from unsloth_zoo.fused_losses.forward_install import mark_model
    except Exception:
        return model
    try:
        mark_model(model)
    except Exception:
        pass
    return model


def _mark_trainer_models(trainer):
    seen = set()
    for value in list(vars(trainer).values()):
        # Plain lists only: a list-like dataset decodes its pictures when it is walked.
        for item in value if type(value) in (list, tuple) else (value,):
            if isinstance(item, torch.nn.Module) and id(item) not in seen:
                seen.add(id(item))
                _mark_unsloth_model(item)


def _mark_requested_float32(model, requested):
    """Record on the model, not in the environment: with two models loaded before a trainer is built, an env var describes whichever loaded last. Outermost caller wins, since only it saw dtype before normalization."""
    try:
        model._unsloth_user_float32 = bool(requested)
    except Exception:
        pass
    _mark_unsloth_model(model)
    # Every from_pretrained return passes here, so this is the opt-in UNSLOTH_MEMORY_REPORT "load" point.
    if os.environ.get("UNSLOTH_MEMORY_REPORT", "0") != "0":
        try:
            from unsloth.utils.run_report import report_memory
            report_memory("load", model)
        except Exception:
            pass
    return model


def _mark_bfloat16_mixed_precision(model, enabled):
    """Record whether this model generates under bfloat16 autocast (float32 weights, full finetuning with float32_mixed_precision). UNSLOTH_BFLOAT16_MIXED_PRECISION is process wide and nothing resets it, so a later model would generate in bfloat16 too."""
    try:
        model._unsloth_bfloat16_mixed_precision = bool(enabled)
    except Exception:
        pass
    return model


def _mark_forced_float32(model, forced):
    """Record whether this model's family forced float32. UNSLOTH_FORCE_FLOAT32 says the same, but every load rewrites it, so a second load before this model trains would answer for the wrong model."""
    try:
        model._unsloth_forced_float32 = bool(forced)
    except Exception:
        pass
    return model


def _model_forced_float32(model, max_depth = 6):
    """Whether Unsloth loaded `model`, or the model a wrapper of it holds (PeftModel, SentenceTransformer), with
    forced float32. Every Unsloth load stamps it, so an unstamped model was loaded without Unsloth and is not forced:
    UNSLOTH_FORCE_FLOAT32 is process wide, and a plain model trained after an fp16 Gemma 3 load would read its "1"."""
    level = [model]
    for _ in range(max_depth + 1):
        children = []
        for m in level:
            # __dict__, not getattr: PeftModel forwards unknown attributes to the model it wraps.
            forced = getattr(m, "__dict__", {}).get("_unsloth_forced_float32")
            if forced is not None:
                return bool(forced)
            children.extend((getattr(m, "__dict__", {}).get("_modules") or {}).values())
        level = [c for c in children if c is not None]
        if not level:
            break
    return False


def _drop_float16_overflowing_attention_dropout(model, dtype):
    """Granite 3.0-3.2 dense ship attention_dropout = 0.1 (3.3+ ship 0). Dropping the attention sink in training pushes the last layer's SwiGLU past float16's 65504 (85k measured in bfloat16), so float16 training NaNs (#3002)."""
    if dtype != torch.float16:
        return model
    changed = False
    for module in model.modules():
        dropout = getattr(module, "attention_dropout", None)
        if (
            type(module).__name__ == "GraniteAttention"
            and isinstance(dropout, (int, float))
            and dropout > 0
        ):
            module.attention_dropout = 0.0
            changed = True
    if changed:
        print(
            "Unsloth: Granite's attention dropout overflows float16 during training and makes the loss NaN, "
            "so it is turned off for this float16 load. Use bfloat16 to keep it."
        )
    return model


def _mark_full_finetuning(model, full_finetuning):
    """Record how this model was loaded. UNSLOTH_ENABLE_FULL_FINETUNING is process wide and every load rewrites it, so a LoRA model loaded before this one trains would answer "no" here and cost it the bfloat16 full finetuning may keep."""
    try:
        model._unsloth_full_finetuning = bool(full_finetuning)
    except Exception:
        pass
    return model


def _is_full_finetuning(model):
    """The model's own answer when the stamp exists. UNSLOTH_ENABLE_FULL_FINETUNING describes the last load, not this model, so it is only the fallback for a model this process never stamped."""
    full_finetuning = getattr(model, "_unsloth_full_finetuning", None)
    if full_finetuning is None:
        return os.environ.get("UNSLOTH_ENABLE_FULL_FINETUNING", "0") == "1"
    return bool(full_finetuning)


def _mark_new_model_path(model, new_model_path):
    """Record which loader built this model: UNSLOTH_USE_NEW_MODEL is process wide and every load rewrites it."""
    try:
        model._unsloth_new_model_path = bool(new_model_path)
    except Exception:
        pass
    return model


def _is_new_model_path(model):
    """The model's own stamp; UNSLOTH_USE_NEW_MODEL (the last load) decides only for a model without one."""
    new_model_path = getattr(model, "_unsloth_new_model_path", None)
    if new_model_path is None:
        return os.environ.get("UNSLOTH_USE_NEW_MODEL", "0") == "1"
    return bool(new_model_path)


def is_vLLM_available():
    return _package_available("vllm")


def patch_linear_scaling(
    model_name = "gemma2",
    rope_module = None,
    scaled_rope_module = None,
    attention_module = None,
):
    assert rope_module is not None and scaled_rope_module is not None
    assert attention_module is not None

    rope_name = rope_module.__name__
    scaled_rope_name = scaled_rope_module.__name__
    model_filepath = f"transformers.models.{model_name}.modeling_{model_name}"
    exec_code = (
        f"import torch.nn as nn\n"
        f"from typing import Union, Optional, List, Any, Callable, Tuple\n"
        f"from {model_filepath} import logger, "
        f"{model_name.title()}Attention, {model_name.title()}Config"
    )

    try:
        function = inspect.getsource(attention_module.__init__)
    except:
        return None, None
    where = function.find("def")
    function = function.split("\n")
    function = "\n".join(x[where:] for x in function)
    init_name = f"{model_name.title()}Attention__init__"
    function = function.replace("def __init__", f"def {init_name}")
    function = function.replace(
        "super().__init__()",
        f"super({model_name.title()}Attention, self).__init__()",
    )
    fix_rope_function = """
    if getattr(self.config, "rope_scaling", None) is None:
        self.rotary_emb = {rope_function}(
            dim = self.head_dim,
            max_position_embeddings=self.max_position_embeddings,
            base=self.rope_theta,
        )
    else:
        scaling_type = self.config.rope_scaling["type"]
        scaling_factor = self.config.rope_scaling["factor"]
        if scaling_type == "linear":
            self.rotary_emb = {scaled_rope_function}(
                dim = self.head_dim,
                max_position_embeddings=self.max_position_embeddings,
                scaling_factor=scaling_factor,
                base=self.rope_theta,
            )
        else:
            raise ValueError(f"Unknown RoPE scaling type {{scaling_type}}")
    pass
    """
    fix_rope_function = fix_rope_function.format(
        rope_function = rope_module.__name__,
        scaled_rope_function = scaled_rope_module.__name__,
    )
    rotary_emb = re.findall(
        r"self\.rotary\_emb \= .+?\)",
        function,
        flags = re.DOTALL | re.MULTILINE,
    )
    if len(rotary_emb) == 0:
        return None, exec_code + "\n\n" + function

    rotary_emb = rotary_emb[0]
    function = function.replace(rotary_emb, fix_rope_function, 1)
    function = exec_code + "\n\n" + function
    return init_name, function


def patch_llama_rope_scaling(
    model_name = "llama",
    rope_module = None,
    scaled_rope_module = None,
    extended_rope_module = None,
    attention_module = None,
    longrope_module = None,
):
    assert (
        rope_module is not None
        and scaled_rope_module is not None
        and extended_rope_module is not None
    )
    assert attention_module is not None

    rope_name = rope_module.__name__
    scaled_rope_name = scaled_rope_module.__name__
    model_filepath = f"transformers.models.{model_name}.modeling_{model_name}"
    exec_code = (
        f"import torch.nn as nn\n"
        f"from typing import Union, Optional, List, Any, Callable, Tuple\n"
        f"from {model_filepath} import logger, "
        f"{model_name.title()}Attention, {model_name.title()}Config"
    )

    try:
        function = inspect.getsource(attention_module.__init__)
    except:
        return None, None
    where = function.find("def")
    function = function.split("\n")
    function = "\n".join(x[where:] for x in function)
    init_name = f"{model_name.title()}Attention__init__"
    function = function.replace("def __init__", f"def {init_name}")
    function = function.replace(
        "super().__init__()",
        f"super({model_name.title()}Attention, self).__init__()",
    )
    fix_rope_function = """
    if getattr(self.config, "rope_scaling", None) is None:
        self.rotary_emb = {rope_function}(
            dim = self.head_dim,
            max_position_embeddings=self.max_position_embeddings,
            base=self.rope_theta,
        )
    else:
        scaling_type1 = self.config.rope_scaling.get("type", None)
        scaling_type2 = self.config.rope_scaling.get("rope_type", None)
        scaling_type = scaling_type1 if scaling_type1 is not None else scaling_type2
        scaling_factor = self.config.rope_scaling.get("factor")

        if scaling_type == "linear":
            self.rotary_emb = {scaled_rope_function}(
                dim = self.head_dim,
                max_position_embeddings=self.max_position_embeddings,
                scaling_factor=scaling_factor,
                base=self.rope_theta,
            )
        elif scaling_type == "llama3":
            self.rotary_emb = {extended_rope_function}(
                dim = self.head_dim,
                max_position_embeddings=self.max_position_embeddings,
                base=self.rope_theta,
                config=self.config,
            )
        elif scaling_type == "longrope":
            self.rotary_emb = {longrope_rope_function}(
                dim = self.head_dim,
                max_position_embeddings = self.max_position_embeddings,
                original_max_position_embeddings = self.config.original_max_position_embeddings,
                base = self.rope_theta,
                short_factor = self.config.rope_scaling['short_factor'],
                long_factor  = self.config.rope_scaling['long_factor' ],
            )
        else:
            raise ValueError(f"Unknown RoPE scaling type {{scaling_type}}")
    pass
    """

    fix_rope_function = fix_rope_function.format(
        rope_function = rope_module.__name__,
        scaled_rope_function = scaled_rope_module.__name__,
        extended_rope_function = extended_rope_module.__name__,
        longrope_rope_function = (
            longrope_module if longrope_module is not None else rope_module
        ).__name__,
    )
    rotary_emb = re.findall(
        r"self\.rotary\_emb \= .+?\)",
        function,
        flags = re.DOTALL | re.MULTILINE,
    )
    if len(rotary_emb) == 0:
        return None, function
    rotary_emb = rotary_emb[0]
    function = function.replace(rotary_emb, fix_rope_function, 1)
    function = exec_code + "\n\n" + function
    return init_name, function


def create_boolean_mask(n = 4096, sliding_window = 2048):
    mask = torch.ones(n, n, dtype = torch.bool)
    if sliding_window == 0:
        return torch.triu(mask, diagonal = 1, out = mask)
    torch.triu(mask, diagonal = 0, out = mask)
    torch.triu(mask.T, diagonal = -sliding_window, out = mask.T)
    mask = mask.T
    torch.logical_not(mask, out = mask)
    return mask


def test_mask_creation():
    from unsloth.models._attn_mask_compat import AttentionMaskConverter
    for n in range(2, 23):
        for s in range(1, 23):
            correct_mask = (
                AttentionMaskConverter(
                    is_causal = True,
                    sliding_window = s,
                )
                .to_causal_4d(
                    1,
                    n,
                    n,
                    dtype = torch.float16,
                )
                .squeeze(0)
                .squeeze(0)
            )
            correct_mask = correct_mask == correct_mask.min()
            our_mask = create_boolean_mask(n = n, sliding_window = s)
            assert torch.all(correct_mask == our_mask)
        correct_mask = (
            AttentionMaskConverter(
                is_causal = True,
                sliding_window = None,
            )
            .to_causal_4d(
                1,
                n,
                n,
                dtype = torch.float16,
            )
            .squeeze(0)
            .squeeze(0)
        )
        correct_mask = correct_mask == correct_mask.min()
        our_mask = create_boolean_mask(n = n, sliding_window = 0)
        assert torch.all(correct_mask == our_mask)


def _forward_takes_use_cache(model) -> bool:
    """False for a forward naming packed_seq_lengths without use_cache / **kwargs (the key would raise)."""
    takes = getattr(model, "_unsloth_forward_takes_use_cache", None)
    if takes is None:
        from unsloth.trainer import _forward_accepts_packing_kwargs
        takes = _forward_accepts_packing_kwargs(model, "use_cache")
        try:
            model._unsloth_forward_takes_use_cache = takes
        except Exception:
            pass
    return takes


def _install_bucket_dataloader_hook(Trainer):
    """Block CUDA graph length buckets: the train dataloader's collator pads each padded micro batch
    to a bucket length while graphs may engage (_block_compile.install_bucket_collator). Only the
    train dataloader holds the wrapper; trainer.data_collator is restored for eval and type checks."""
    original = Trainer.get_train_dataloader
    if getattr(original, "_unsloth_buckets", False):
        return

    @functools.wraps(original)
    def get_train_dataloader(self, *args, **kwargs):
        import sys

        block_compile = sys.modules.get("unsloth.models._block_compile")
        collator = getattr(self, "data_collator", None)
        if block_compile is None or not hasattr(block_compile, "install_bucket_collator"):
            return original(self, *args, **kwargs)
        if not block_compile.install_bucket_collator(self):
            return original(self, *args, **kwargs)
        try:
            return original(self, *args, **kwargs)
        finally:
            self.data_collator = collator

    get_train_dataloader._unsloth_buckets = True
    Trainer.get_train_dataloader = get_train_dataloader


_MEDIA_MARKS = {
    "gemma3": "token_type_ids",
    "gemma4": "mm_token_type_ids",
    "gemma4_unified": "mm_token_type_ids",
}


def _media_token_type_ids(input_ids, config):
    """0 for text, 1 for image and 2 for video tokens, as the processor marks them."""
    ids = torch.zeros_like(input_ids)
    for name, mark in (("image_token_id", 1), ("video_token_id", 2)):
        token = getattr(config, name, None)
        if token is not None:
            ids.masked_fill_(input_ids == token, mark)
    return ids


def _add_missing_media_marks(model, inputs):
    """Without these marks the tokens of one image cannot all see each other. Transformers 5.0.0 to 5.5.4 also
    refuse to train without them, even on text."""
    import sys

    if inputs.get("input_ids") is None:
        return
    inner = getattr(model, "module", model)
    for attr in ("base_model", "model", "model"):
        inner = getattr(inner, attr, inner)
    config = getattr(inner, "config", None)
    name = _MEDIA_MARKS.get(getattr(config, "model_type", None))
    if name is None or inputs.get(name) is not None:
        return
    has_media = any(inputs.get(k) is not None for k in ("pixel_values", "pixel_values_videos"))
    required = inner.training and hasattr(
        sys.modules.get(type(inner).__module__), "create_causal_mask_mapping"
    )
    if has_media or required:
        inputs[name] = _media_token_type_ids(inputs["input_ids"], config)


def _unsloth_pre_compute_loss(self, model, inputs, *args, **kwargs):
    num_items_in_batch = None

    if "num_items_in_batch" in kwargs:
        num_items_in_batch = kwargs["num_items_in_batch"]
        if num_items_in_batch is None:
            kwargs.pop("num_items_in_batch")
        elif "num_items_in_batch" not in inputs:
            inputs["num_items_in_batch"] = num_items_in_batch

    # Training twin of the #3470 prediction_step guard: a KV cache drops the packed-sequence mask.
    if (
        "packed_seq_lengths" in inputs
        and "use_cache" not in inputs
        and _forward_takes_use_cache(model)
    ):
        inputs = {**inputs, "use_cache": False}

    if (
        num_items_in_batch is None
        and getattr(getattr(self, "args", self), "gradient_accumulation_steps", 1) != 1
    ):
        inner_model = model
        if hasattr(inner_model, "base_model"):
            inner_model = inner_model.base_model
        if hasattr(inner_model, "model"):
            inner_model = inner_model.model
        name = inner_model.__class__.__name__

        if getattr(self, "model_accepts_loss_kwargs", True):
            reason = (
                f"`num_items_in_batch` could not be counted for {name}'s labels, "
                "so each micro-batch loss is a mean."
            )
        else:
            reason = (
                f"{name} does not accept `num_items_in_batch`: its forward does not "
                "pass it to the loss."
            )
        logger.warning_once(
            f"Unsloth: Not an error, but {reason}\n"
            "Using gradient accumulation will be very slightly less accurate.\n"
            "Read more on gradient accumulation issues here: https://unsloth.ai/blog/gradient"
        )
    _add_missing_media_marks(model, inputs)

    _unsloth_fp16_amp_init_scale(self)
    _unsloth_fp16_skip_watch(self)
    _unsloth_attach_accelerator_scaler(self, model)
    # QAT distillation: CE mixed with KD from the adapter-off, fake-quantizer-off base (models/_qat_distill.py).
    _qad = getattr(model, "_unsloth_qat_distill", None) or getattr(
        getattr(model, "module", None), "_unsloth_qat_distill", None
    )
    if (
        _qad is not None
        and _qad["coef"] > 0
        and getattr(model, "training", False)
        and torch.is_grad_enabled()
        and "labels" in inputs
    ):
        from ._qat_distill import qat_distill_compute_loss
        return_outputs = kwargs.get("return_outputs", args[0] if args else False)
        return qat_distill_compute_loss(
            self, model, inputs, num_items_in_batch, return_outputs = return_outputs, config = _qad
        )
    if getattr(self, "label_smoother", None) is not None and "labels" in inputs:
        # label_smoothing_factor: Trainer shifts only MODEL_FOR_CAUSAL_LM_MAPPING_NAMES, so causal VLMs
        # (Qwen2.5-VL, Llama 4, ...) would score each token against itself.
        from .fused_label_smoothing import shift_missed_label_smoothing
        return shift_missed_label_smoothing(
            self, model, lambda: self._old_compute_loss(model, inputs, *args, **kwargs)
        )
    outputs = self._old_compute_loss(model, inputs, *args, **kwargs)
    return outputs


def _unsloth_forced_float32_init_scale(trainer):
    """2**8: 2**12 and 2**10 overflowed Gemma-4 12B on T4, 2**8 matches gradients; divided by ranks since DP losses are multiplied by the process count."""
    override = os.environ.get("UNSLOTH_FORCED_FLOAT32_INIT_SCALE", "")
    if override:
        try:
            value = float(override)
            if value > 0 and math.isfinite(value):
                return value
        except ValueError:
            pass
    ranks = 1
    try:
        if int(getattr(getattr(trainer, "accelerator", None), "num_processes", 1) or 1) > 1:
            from .fsdp2_native import _loss_scale_ranks
            ranks = max(1, int(_loss_scale_ranks(trainer)))
    except Exception:
        ranks = 1
    return 2.0**8 / ranks


def _unsloth_forced_float32_grad_scaler(trainer, model):
    """Dynamic GradScaler for forced float32 on float16 weights: without it gradients underflow and
    training diverges (E2B 2.5 -> 9.5 over 60 steps). UNSLOTH_FORCED_FLOAT32_GRAD_SCALER=0 disables."""
    if os.environ.get("UNSLOTH_FORCED_FLOAT32_GRAD_SCALER", "1") == "0":
        return None
    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is None or getattr(accelerator, "scaler", None) is not None:
        return None
    if getattr(accelerator, "mixed_precision", None) != "no":
        return None
    if not _model_forced_float32(model):
        return None
    try:
        from accelerate.utils import DistributedType

        # DeepSpeed / FSDP / XLA own their loss scaling and gradient unscaling.
        if accelerator.distributed_type not in (DistributedType.NO, DistributedType.MULTI_GPU):
            return None
    except Exception:
        return None
    device_type = getattr(getattr(accelerator, "device", None), "type", "cuda")
    if device_type not in ("cuda", "xpu"):
        return None
    has_half, trainable_fp32 = False, True
    for parameter in model.parameters():
        if parameter.requires_grad:
            # GradScaler.unscale_ refuses float16 gradients.
            if parameter.dtype != torch.float32:
                trainable_fp32 = False
                break
        elif parameter.dtype == torch.float16:
            has_half = True
    if not has_half or not trainable_fp32:
        return None
    init_scale = _unsloth_forced_float32_init_scale(trainer)
    try:
        scaler = torch.amp.GradScaler(device_type, init_scale = init_scale)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(init_scale = init_scale)
    accelerator.scaler = scaler
    scaler = _parallel_forced_scaler(trainer, init_scale)

    # accelerate only unscales under native fp16 AMP; else clipping would see scaled gradients.
    def unscale_gradients(optimizer = None):
        from accelerate.optimizer import AcceleratedOptimizer

        scaler = accelerator.scaler
        if optimizer is None:
            optimizer = accelerator._optimizers
        elif not isinstance(optimizer, (tuple, list)):
            optimizer = [optimizer]
        for opt in optimizer:
            while isinstance(opt, AcceleratedOptimizer):
                opt = opt.optimizer
            state = scaler._per_optimizer_states.get(id(opt), None)
            if (
                state is not None
                and state.get("stage", None) is not None
                and state["stage"].name != "READY"
            ):
                continue
            scaler.unscale_(opt)

    accelerator.unscale_gradients = unscale_gradients
    return scaler


def _parallel_forced_scaler(trainer, init_scale):
    """Convert the forced scaler to the tp / pp / FSDP2 native one (their setup ran before it existed): a plain
    GradScaler fails on mixed DTensor / local grads and decides found_inf per rank."""
    accelerator = trainer.accelerator
    scaler = accelerator.scaler
    try:
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return scaler
        from .fsdp2_native import _scaler_for_native, is_native_fsdp2
        from .tp_native import _SCALE_DIVISOR
    except Exception:
        return scaler
    divisor = accelerator.__dict__.get(_SCALE_DIVISOR)
    fsdp2 = divisor is None and is_native_fsdp2(getattr(trainer, "model", None))
    if divisor is None and not fsdp2:
        # DDP averages grads before unscale_: every rank sees the same inf.
        return scaler
    if not _scaler_for_native(trainer):
        return accelerator.scaler
    # Keep the forced float32 start, not fp16's 2**16.
    accelerator.scaler._init_scale = init_scale
    return accelerator.scaler


_TORCH_DEFAULT_INIT_SCALE = 2.0**16


def _unsloth_fp16_amp_init_scale(trainer):
    """Opt-in: UNSLOTH_FP16_INIT_SCALE=<positive> starts native fp16 AMP's GradScaler there instead of torch's
    2**16 (large MoE GGUF LoRA on T4-class GPUs overflows at 2**16, e.g. 8192). Unset leaves it at 2**16."""
    override = os.environ.get("UNSLOTH_FP16_INIT_SCALE", "").strip()
    if not override:
        return None
    try:
        value = float(override)
    except ValueError:
        return None
    if not (value > 0 and math.isfinite(value)):
        return None
    accelerator = getattr(trainer, "accelerator", None)
    scaler = getattr(accelerator, "scaler", None)
    if scaler is None or getattr(scaler, "_unsloth_fp16_init_checked", False):
        return None
    try:
        scaler._unsloth_fp16_init_checked = True
    except Exception:
        return None
    if getattr(accelerator, "mixed_precision", None) != "fp16":
        return None
    scaler_types = tuple(
        t
        for t in (
            getattr(getattr(torch, "amp", None), "GradScaler", None),
            getattr(getattr(getattr(torch, "cuda", None), "amp", None), "GradScaler", None),
        )
        if isinstance(t, type)
    )
    # Exact type only: subclasses (e.g. FSDP's ShardedGradScaler) manage their own scaling.
    if type(scaler) not in scaler_types:
        return None
    if getattr(accelerator, "scaler_handler", None) is not None:
        return None
    if getattr(scaler, "_scale", None) is not None or not getattr(scaler, "_enabled", True):
        return None
    # Resumed: _load_scaler already restored the checkpoint's scale, which may itself be 2**16.
    if int(getattr(getattr(trainer, "state", None), "global_step", 0) or 0) > 0:
        return None
    if float(getattr(scaler, "_init_scale", 0.0)) != _TORCH_DEFAULT_INIT_SCALE:
        return None
    try:
        from accelerate.utils import DistributedType
        if accelerator.distributed_type not in (DistributedType.NO, DistributedType.MULTI_GPU):
            return None
    except Exception:
        return None
    # The value is used as given on every rank, DDP included.
    scaler._init_scale = value
    return value


_FP16_SKIP_WARN_AFTER = 3


def _unsloth_fp16_skip_watch(trainer):
    accelerator = getattr(trainer, "accelerator", None)
    scaler = getattr(accelerator, "scaler", None)
    if scaler is None or getattr(scaler, "_unsloth_fp16_skip_watch", False):
        return None
    if not callable(getattr(scaler, "update", None)):
        return None
    try:
        scaler._unsloth_fp16_skip_watch = True
    except Exception:
        return None
    if not getattr(scaler, "_enabled", True):
        return None
    original_update = scaler.update
    state = {"last": None, "pending": None, "run": 0, "warned": False, "warned_low": False}

    def judge(after, compare):
        before, state["last"] = state["last"], after
        if not compare or before is None:
            return
        # update() lowers the scale only after a step it skipped (found inf / NaN), and otherwise keeps or grows it.
        if after >= before:
            state["run"] = 0
            return
        state["run"] += 1
        run = state["run"]
        if run < _FP16_SKIP_WARN_AFTER:
            return
        if not state["warned"]:
            state["warned"] = True
            logger.warning(
                f"Unsloth: float16 loss scaling skipped the last {run} optimizer steps (inf / NaN gradients at "
                f"loss scale {before:g}), so those steps changed no weights. The scale halves after each skip "
                "and training resumes once it fits. To start lower, set UNSLOTH_FP16_INIT_SCALE (e.g. 8192 or "
                "1024) before importing Unsloth, or train in bfloat16 on a GPU that supports it."
            )
        if before <= 1.0 and not state["warned_low"]:
            state["warned_low"] = True
            logger.warning(
                f"Unsloth: float16 gradients are still inf / NaN at loss scale {before:g} after {run} skipped "
                "steps in a row, so the forward or backward most likely produces non-finite values that a lower "
                "loss scale will not fix."
            )

    def update(new_scale = None):
        if state["last"] is None:
            # The scale the first step ran at: torch's or UNSLOTH_FP16_INIT_SCALE's start, or a resumed checkpoint's.
            try:
                state["last"] = float(scaler._init_scale)
            except Exception:
                pass
        out = original_update(new_scale)
        try:
            pending, state["pending"] = state["pending"], None
            if pending is not None:
                snapshot, event, compare = pending
                event.synchronize()
                judge(float(snapshot.item()), compare)
            scale = scaler._scale
            if scale.is_cuda:
                # No host sync in the step: judge it at the next update(), whose stream has long finished this one
                # (fused AdamW never syncs inside GradScaler.step).
                snapshot = scale.detach().to("cpu", non_blocking = True)
                event = torch.cuda.Event()
                event.record()
                state["pending"] = (snapshot, event, new_scale is None)
            else:
                judge(float(scale.item()), new_scale is None)
        except Exception:
            pass
        return out

    try:
        scaler.update = update
    except Exception:
        return None
    return scaler


def _unsloth_attach_accelerator_scaler(trainer, model):
    # Fused CE saves d(loss * scale)/d(hidden) in the forward; without the fp16 scale it underflows (#3529).
    scaler = getattr(getattr(trainer, "accelerator", None), "scaler", None)
    if scaler is None or getattr(model, "accelerator_scaler", None) is scaler:
        return
    current, seen = model, set()
    while isinstance(current, torch.nn.Module) and id(current) not in seen:
        seen.add(id(current))
        current.accelerator_scaler = scaler
        current = next(
            (
                getattr(current, attr)
                for attr in _UNSLOTH_WRAPPED_MODULE_ATTRS + ("model",)
                if isinstance(getattr(current, attr, None), torch.nn.Module)
            ),
            None,
        )


# The attributes a training wrapper keeps its wrappee under. DDP, FSDP1 and DataParallel use
# `module`; `torch.compile` uses `_orig_mod`; FSDP's own wrapper policy uses `_fsdp_wrapped_module`.
_UNSLOTH_WRAPPED_MODULE_ATTRS = ("module", "_orig_mod", "_fsdp_wrapped_module")


def _unsloth_wrappees_are_in_train_mode(model):
    """Whether every module `model` merely wraps also reports training mode.

    `training_step` is handed `self.model_wrapped`, but `Trainer.evaluation_loop` calls `.eval()`
    on `self._wrap_model(self.model, training=False)`, which under DDP is the module INSIDE the
    wrapper. That leaves the wrapper's own `.training` True while the whole model sits in eval,
    so the root flag alone cannot tell the two apart and training would silently continue with
    every dropout disabled. This is a handful of attribute reads, not the module walk being
    skipped, and on an unwrapped model it stops at the first miss.
    """
    inner = model
    for _ in range(4):
        for attr in _UNSLOTH_WRAPPED_MODULE_ATTRS:
            wrappee = getattr(inner, attr, None)
            if isinstance(wrappee, torch.nn.Module):
                break
        else:
            return True
        if not wrappee.training:
            return False
        inner = wrappee
    return True


def _unsloth_train_if_needed(model):
    """`Trainer.training_step` calls `model.train()` on every micro-step. On a PEFT-wrapped 9B
    model that is a recursive walk over ~2k modules with a `__setattr__` each, several ms of
    pure Python per micro-step while the GPU waits. The mode only has to be asserted once: skip
    the walk when the root already reports training mode and we were the ones who set it. A root
    `.eval()` (evaluation, `for_inference`) flips `model.training`, so the next call walks again.
    """
    if (
        model.training
        and getattr(model, "_unsloth_train_mode_asserted", False)
        and _unsloth_wrappees_are_in_train_mode(model)
    ):
        return model
    _unsloth_freeze_norm_running_stats(model)
    model.train()
    try:
        model._unsloth_train_mode_asserted = True
    except Exception:
        pass
    return model


_UNSLOTH_RUNNING_STAT_NORMS = (
    torch.nn.modules.batchnorm._BatchNorm,
    torch.nn.modules.instancenorm._InstanceNorm,
)


def _unsloth_norm_stats_are_frozen(module):
    """Running-stat norm with all own params frozen. UNSLOTH_FREEZE_NORM_RUNNING_STATS=0 opts out."""
    if os.environ.get("UNSLOTH_FREEZE_NORM_RUNNING_STATS", "1") == "0":
        return False
    if not getattr(module, "track_running_stats", False):
        return False
    params = list(module.parameters(recurse = False))
    return len(params) > 0 and not any(p.requires_grad for p in params)


def _unsloth_norm_train(module, mode = True):
    if mode and _unsloth_norm_stats_are_frozen(module):
        mode = False
    return type(module).train(module, mode)


def _unsloth_freeze_norm_running_stats(model):
    """Keep frozen running-stat norms in eval (LoRA never saves their buffers); rechecked per train() call."""
    if not isinstance(model, torch.nn.Module):
        return model
    for module in model.modules():
        if isinstance(module, _UNSLOTH_RUNNING_STAT_NORMS) and "train" not in module.__dict__:
            # partial, not a bound method, so deepcopy / pickle still work.
            module.train = functools.partial(_unsloth_norm_train, module)
    return model


def _unsloth_cache_reuses_one_config(cache):
    """Whether this autotuner cache answers every key with its one stored config.

    That is what unsloth_zoo's `compile_fla_no_autotune` installs, but its `_ReuseBestCache` is
    defined inside that function, so there is no symbol to import and no class to isinstance
    against. Probe the behaviour instead of the class name: `dict.keys()` membership always uses
    dict's own lookup, so a key absent from the raw mapping yet reported present by `in` is
    exactly the reuse behaviour, under any name a future rewrite gives it.
    """
    try:
        if len(cache) == 0:
            return False
        probe = ("__unsloth_probe__",) * 2
        return probe not in cache.keys() and probe in cache
    except Exception:
        return False


# Measured full-autotune picks on gfx1151 (Qwen3.5 gated-delta-rule shapes, K = V = 128); gfx115x only.
_FLA_ROCM_CONFIGS = {
    "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64": ({"BV": 32}, 4, 1),
    "chunk_gated_delta_rule_fwd_kernel_h_blockdim64": ({"BV": 32}, 2, 1),
    "chunk_bwd_kernel_dqkwg": ({}, 4, 2),
    "chunk_bwd_kernel_dv_local": ({}, 4, 2),
    "chunk_fwd_kernel_o": ({"BK": 32, "BV": 32}, 2, 3),
    "chunk_gated_delta_rule_fwd_kkt_solve_kernel": ({"BK": 32}, 2, 3),
    "prepare_wy_repr_bwd_kernel": ({}, 2, 2),
    "recompute_w_u_fwd_kernel": ({}, 8, 3),
    "chunk_local_cumsum_scalar_kernel": ({}, 4, 3),
    "l2norm_fwd_kernel": ({"BT": 32}, 4, 3),
    "l2norm_bwd_kernel": ({"BT": 16}, 4, 3),
}


def _fla_rocm_preferred(autotuner, configs):
    want = _FLA_ROCM_CONFIGS.get(getattr(autotuner, "kernel_name", None))
    if want is None:
        return None
    kwargs, num_warps, num_stages = want
    for config in configs:
        if (
            config.kwargs == kwargs
            and config.num_warps == num_warps
            and config.num_stages == num_stages
            and config.pre_hook is None
        ):
            return config
    return None


_FLA_ROCM_ARCH_MEASURED = {}


def _fla_rocm_device_measured(index):
    if index is None:
        index = torch.cuda.current_device()
    measured = _FLA_ROCM_ARCH_MEASURED.get(index)
    if measured is None:
        try:
            arch = str(torch.cuda.get_device_properties(index).gcnArchName)
        except Exception:
            arch = ""
        measured = _FLA_ROCM_ARCH_MEASURED[index] = arch.startswith("gfx115")
    return measured


def _fla_rocm_configs_measured_here():
    try:
        count = torch.cuda.device_count()
    except Exception:
        return False
    return any(_fla_rocm_device_measured(index) for index in range(count))


def _fla_rocm_launch_device(args, kwargs):
    for value in (*args, *kwargs.values()):
        values = value.values() if isinstance(value, dict) else (value,)
        for item in values:
            device = getattr(item, "device", None)
            if isinstance(device, torch.device) and device.type == "cuda":
                return device.index
    return None


_FLA_ROCM_DEVICE_ARCH = {}


def _fla_rocm_device_arch(index):
    if index is None:
        index = torch.cuda.current_device()
    arch = _FLA_ROCM_DEVICE_ARCH.get(index)
    if arch is None:
        try:
            arch = str(torch.cuda.get_device_properties(index).gcnArchName).split(":", 1)[0].lower()
        except Exception:
            arch = ""
        _FLA_ROCM_DEVICE_ARCH[index] = arch
    return arch


def _fla_rocm_host_is_mixed():
    try:
        return len({_fla_rocm_device_arch(index) for index in range(torch.cuda.device_count())}) > 1
    except Exception:
        return False


def _fla_rocm_own_hooks(tuner, original):
    # Triton's and zoo's restore_value / reset_to_zero hooks close over the tuner that built them; a copy
    # keeping them would save and restore through the original's restore_copies, so two architectures
    # tuning at once could write one launch's buffer back into the other. Rebind them to the copy.
    for name in ("pre_hook", "post_hook"):
        hook = tuner.__dict__.get(name)
        cells = getattr(hook, "__closure__", None)
        if not cells:
            continue
        rebound, changed = [], False
        for cell in cells:
            try:
                if cell.cell_contents is original:
                    cell, changed = types.CellType(tuner), True
            except ValueError:  # empty cell
                pass
            rebound.append(cell)
        if changed:
            fn = types.FunctionType(
                hook.__code__, hook.__globals__, hook.__name__, hook.__defaults__, tuple(rebound)
            )
            fn.__kwdefaults__ = hook.__kwdefaults__
            tuner.__dict__[name] = fn
    tuner.restore_copies = {}


def _fla_rocm_arch_tuner(self, args, kwargs):
    # Triton's key has no device: a shared tuner launches one architecture's config on the other.
    arch = _fla_rocm_device_arch(_fla_rocm_launch_device(args, kwargs))
    tuners = self.__dict__.get("_unsloth_arch_tuners")
    if tuners is None:
        tuners = self.__dict__.setdefault("_unsloth_arch_tuners", {})
    tuner = tuners.get(arch)
    if tuner is None:
        tuner = copy.copy(self)
        for name in (
            "_unsloth_arch_tuners",
            "_unsloth_fixed_config",
            "_unsloth_fixed_kwargs",
            "_unsloth_to_compile",
            "best_config",
        ):
            tuner.__dict__.pop(name, None)
        tuner.cache = copy.copy(self.cache)
        tuner.cache.clear()
        _fla_rocm_own_hooks(tuner, self)
        tuner = tuners.setdefault(arch, tuner)
    elif type(tuner.cache) is not type(self.cache):
        # zoo swapped in its reuse cache after this architecture's first launch.
        cache = copy.copy(self.cache)
        cache.clear()
        cache.update(tuner.cache)
        tuner.cache = cache
    return tuner


def _patch_fla_rocm_per_arch_tuners(CachedAutotuner):
    inner = getattr(CachedAutotuner, "run", None)
    if inner is None or getattr(inner, "_unsloth_per_arch", False) or not _fla_rocm_host_is_mixed():
        return

    @functools.wraps(inner)
    def run(self, *args, **kwargs):
        tuner = _fla_rocm_arch_tuner(self, args, kwargs)
        try:
            return inner(tuner, *args, **kwargs)
        finally:
            self.best_config = getattr(tuner, "best_config", None)

    run._unsloth_per_arch = True
    CachedAutotuner.run = run


def patch_fla_rocm_autotune():
    if DEVICE_TYPE != "hip":
        return
    try:
        import fla.ops.utils.cache as fla_cache
        _patch_fla_rocm_per_arch_tuners(fla_cache.CachedAutotuner)
    except Exception:
        pass
    if os.environ.get("UNSLOTH_FLA_AUTOTUNE", "0") == "1":
        return
    if not _fla_rocm_configs_measured_here():
        return
    try:
        import fla.ops.utils.cache as fla_cache
    except Exception:
        return
    CachedAutotuner = getattr(fla_cache, "CachedAutotuner", None)
    prune_configs = getattr(CachedAutotuner, "prune_configs", None)
    if prune_configs is None or getattr(prune_configs, "_unsloth_rocm_narrow", False):
        return

    @functools.wraps(prune_configs)
    def narrowed_prune_configs(self, *args, **kwargs):
        # fla's early_config_prune runs first: a config it rejects for this shape is never forced.
        configs = prune_configs(self, *args, **kwargs)
        if len(configs) > 1:
            # Measured on gfx115x only: a mixed host decides per launch device, not device 0.
            try:
                # Triton hands prune_configs the keyword operands only; positional ones sit in nargs.
                nargs = getattr(self, "nargs", None)
                operands = args + (nargs,) if isinstance(nargs, dict) else args
                measured = _fla_rocm_device_measured(_fla_rocm_launch_device(operands, kwargs))
            except Exception:
                measured = False
            preferred = _fla_rocm_preferred(self, configs) if measured else None
            if preferred is not None:
                # zoo precompiles its pruned list too; narrow it, or every candidate still compiles.
                if "_unsloth_to_compile" in self.__dict__:
                    self._unsloth_to_compile = [preferred]
                return [preferred]
        return configs

    narrowed_prune_configs._unsloth_rocm_narrow = True
    CachedAutotuner.prune_configs = narrowed_prune_configs


def patch_fla_autotuner_fast_path():
    """unsloth_zoo's `compile_fla_no_autotune` makes every fla Triton autotuner reuse its first
    tuned config for every key (`_ReuseBestCache`). After that, fla's `CachedAutotuner.run` still
    builds its own `AutotuneKey` (dict zips, dtype strings, JSON-able normalisation) and then
    Triton's `Autotuner.run` builds a key a second time, on every launch, for a lookup whose answer
    is always the same config. Linear-attention layers make thousands of such launches per optimizer
    step. Once the config is settled, launch the kernel with it directly: same config, same kernel,
    same numerics.
    """
    patch_fla_rocm_autotune()
    try:
        import fla.ops.utils.cache as fla_cache
    except Exception:
        return
    CachedAutotuner = getattr(fla_cache, "CachedAutotuner", None)
    if CachedAutotuner is None or getattr(CachedAutotuner.run, "_unsloth_fast_path", False):
        return
    # FLA_CACHE_MODE=always re-reads the config files on every launch on purpose (a debug mode).
    cache_mode = getattr(fla_cache, "FLA_CACHE_MODE", None)
    if getattr(cache_mode, "value", None) == "always":
        return
    original_run = CachedAutotuner.run
    per_arch = getattr(original_run, "_unsloth_per_arch", False)
    if per_arch:
        original_run = original_run.__wrapped__

    @functools.wraps(original_run)
    def run(self, *args, **kwargs):
        cfg = getattr(self, "_unsloth_fixed_config", None)
        if cfg is None:
            cache = self.cache
            if len(self.configs) == 1:
                cfg = self.configs[0]
            elif _unsloth_cache_reuses_one_config(cache):
                cfg = next(iter(cache.values()))
            else:
                return original_run(self, *args, **kwargs)
            if cfg.pre_hook is not None:
                return original_run(self, *args, **kwargs)
            # kwargs first: a thread that sees the config set must also see its kwargs.
            self._unsloth_fixed_kwargs = cfg.all_kwargs()
            self._unsloth_fixed_config = cfg
        self.best_config = cfg
        return self.fn.run(*args, **kwargs, **self._unsloth_fixed_kwargs)

    run._unsloth_fast_path = True
    CachedAutotuner.run = run
    if per_arch:
        _patch_fla_rocm_per_arch_tuners(CachedAutotuner)


def _is_seq2seq_lm_config(config):
    # Both halves: Voxtral / Qwen2-Audio are Seq2SeqLM-mapped but decoder-only, Whisper is encoder-decoder but SpeechSeq2Seq.
    if config is None or not getattr(config, "is_encoder_decoder", False):
        return False
    try:
        from transformers import AutoModelForSeq2SeqLM
        return type(config) in AutoModelForSeq2SeqLM._model_mapping
    except Exception:
        return False


def _head_counts_unshifted_labels(model):
    # unsloth_zoo marks heads that average unshifted labels and counts them; an older zoo has neither.
    try:
        from unsloth_zoo.loss_utils import counts_unshifted_labels
    except Exception:
        return False
    if model is None:
        return False
    recorded = _num_items_labels(model)
    if recorded is not None:
        return recorded == "unshifted"
    try:
        head = _loss_head(model)
    except Exception:
        head = None
    if head is None:
        try:
            head = model.get_base_model() if hasattr(model, "get_base_model") else model
        except Exception:
            head = model
    return counts_unshifted_labels(head)


_MICRO_MEAN_LOSS_CHECKED = {}


def _warn_micro_mean_loss(trainer, batch_samples):
    # A head returning its own mean ignores num_items_in_batch, so GA averages micro-batch means: warn once per class.
    model = getattr(trainer, "model", None)
    if (
        model is None
        or len(batch_samples) < 2
        or getattr(trainer, "model_accepts_loss_kwargs", True)
        or getattr(trainer, "compute_loss_func", None) is not None
        or not isinstance(batch_samples[0], collections.abc.Mapping)
        or getattr(batch_samples[0].get("labels"), "ndim", None) is None
    ):
        return
    head = _loss_head(model)
    key = type(model if head is None else head)
    if key in _MICRO_MEAN_LOSS_CHECKED:
        return
    if head is not None and _forward_consumes_num_items_in_batch(head) is False:
        own_mean = head
    else:
        own_mean = _forward_ignores_num_items_in_batch(model)
    _MICRO_MEAN_LOSS_CHECKED[key] = own_mean is not None
    if own_mean is None:
        return
    logger.warning(
        f"Unsloth: {type(own_mean).__name__}.forward returns its own mean loss and cannot take "
        "num_items_in_batch, so with gradient accumulation each micro-batch is weighted equally, not by "
        "its token count (as in transformers' Trainer). For exact token weighting raise "
        "per_device_train_batch_size and lower gradient_accumulation_steps."
    )


def _mask_pad_predicted_targets(batch):
    """Ignore every causal target whose predicting position is a pad.

    An unpadded row never trains its first token, but a left or interior padded row would, from
    the last pad before it. That pad's hidden state has no real keys to attend to, so each backend
    makes up a different one: eager spreads it over the masked keys, SDPA and FlashAttention-2
    (whose varlen path drops pad queries) return zero. The loss term, and through it every
    gradient up to embed_tokens, then depends on the attention backend, the pad token and the batch
    composition. Masking it makes eager, SDPA and FA2 agree and a padded row train exactly like the
    same row unpadded. Right padding is unchanged (a pad never precedes a real target there).
    Device-side masked_fill only: no host sync."""
    if not isinstance(batch, collections.abc.Mapping):
        return batch
    labels = batch.get("labels")
    attention_mask = batch.get("attention_mask")
    if (
        not isinstance(labels, torch.Tensor)
        or not isinstance(attention_mask, torch.Tensor)
        or labels.dim() != 2
        or attention_mask.shape != labels.shape
        or attention_mask.is_floating_point()
        or labels.shape[1] < 2
        or labels.is_floating_point()
    ):
        return batch
    pad_before = attention_mask[:, :-1].to(labels.device) == 0
    # Out of place: a collator may hand back labels sharing storage with input_ids.
    batch["labels"] = torch.cat(
        (labels[:, :1], labels[:, 1:].masked_fill(pad_before, -100)),
        dim = 1,
    )
    return batch


class _PadTargetMaskingIterator:
    __slots__ = ("_iterator",)

    def __init__(self, iterator):
        self._iterator = iterator

    def __iter__(self):
        return self

    def __next__(self):
        return _mask_pad_predicted_targets(next(self._iterator))


def _trains_shifted_causal_labels(trainer):
    # Positive signal only (a ForCausalLM loss): token classification labels are unshifted.
    try:
        from unsloth_zoo.loss_utils import _loss_shifts_labels

        head = _loss_head(getattr(trainer, "model", None))
        if head is None:
            return False
        config = getattr(head, "config", None)
        if bool(getattr(config, "is_encoder_decoder", False)) or _is_seq2seq_lm_config(config):
            return False
        return bool(_loss_shifts_labels(trainer, head, False))
    except Exception:
        return False


def eval_rows_kept(trainer):
    """(rows evaluate() keeps, rows held) of this rank's last evaluation batch: the sampler fills it with rows from the
    start of the dataset, whose results are dropped. None for every other batch, and on one rank."""
    accelerator = getattr(trainer, "accelerator", None)
    state = getattr(accelerator, "gradient_state", None)
    if (
        not getattr(trainer.args, "average_tokens_across_devices", False)
        or getattr(accelerator, "num_processes", 1) <= 1
        or not getattr(state, "end_of_dataloader", False)
        or getattr(state, "remainder", -1) <= 0
    ):
        return None
    rank = torch.distributed.get_rank()
    loader = state.active_dataloader
    # Not args.eval_batch_size: split_batches shares one such batch between the ranks. The sampler counts data ranks only.
    ranks = getattr(loader.batch_sampler, "num_processes", accelerator.num_processes)
    rows = loader.total_batch_size // ranks
    mine = torch.full((rows,), rank, device = accelerator.device)
    return int((accelerator.gather_for_metrics(mine) == rank).sum()), rows


def score_kept_eval_rows(inputs, kept, rows):
    """`inputs` without the targets of the rows evaluate() drops. Rows flattened into one (padding-free) cannot be told
    apart, so those are dropped together or not at all."""
    inputs = dict(inputs)
    for key in ("labels", "shift_labels"):
        targets = inputs.get(key)
        # Floats are multi-label targets, whose loss has no ignore index.
        if (
            not isinstance(targets, torch.Tensor)
            or targets.dim() < 2
            or targets.is_floating_point()
        ):
            continue
        if kept == 0 or targets.shape[0] == rows:
            inputs[key] = targets.clone()
            inputs[key][kept:] = -100
    return inputs


def eval_count_batch(trainer, inputs):
    """`inputs` as `_get_num_items_in_batch` must see an evaluation batch: a causal loss never scores column 0, but
    transformers 4.57 counts it, and so does 5.x once unsloth_zoo replaces `ForCausalLMLoss`."""
    labels = inputs.get("labels")
    if not isinstance(labels, torch.Tensor) or labels.dim() not in (1, 2):
        return inputs
    if isinstance(inputs.get("shift_labels"), torch.Tensor):
        return {"labels": inputs["shift_labels"], "shift_labels": inputs["shift_labels"]}
    try:
        from unsloth_zoo.loss_utils import CAUSAL_LOSS_TYPES

        model = getattr(trainer, "model", None)
        head = _loss_head(model)
        if (
            getattr(head, "loss_type", None) not in CAUSAL_LOSS_TYPES
            or getattr(getattr(head, "config", None), "is_encoder_decoder", False)
            or _head_counts_unshifted_labels(model)
        ):
            return inputs
    except Exception:
        return inputs
    # Right whether all columns or labels[..., 1:] are counted. A batch that scores nothing keeps column 0: 0 / 0 is nan.
    scores = (labels[..., 1:] != -100).any()
    labels = labels.clone()
    labels[..., 0] = labels[..., 0].masked_fill(scores, -100)
    return {"labels": labels}


def _with_pad_target_masking(trainer, args, kwargs):
    if not _trains_shifted_causal_labels(trainer):
        return args, kwargs
    if "epoch_iterator" in kwargs:
        kwargs = dict(kwargs, epoch_iterator = _PadTargetMaskingIterator(kwargs["epoch_iterator"]))
    elif len(args) > 0:
        args = (_PadTargetMaskingIterator(args[0]),) + tuple(args[1:])
    return args, kwargs


def _make_seq2seq_aware_get_batch_samples(original):
    def _unsloth_get_batch_samples_dispatch(self, *args, **kwargs):
        # Seq2Seq labels are unshifted, so the causal labels[..., 1:] token count drops one per row and inflates the GA loss.
        if _head_counts_unshifted_labels(getattr(self, "model", None)):
            result = _unsloth_get_batch_samples(self, *args, **kwargs)
        elif _is_seq2seq_lm_config(getattr(getattr(self, "model", None), "config", None)):
            return original(self, *args, **kwargs)
        else:
            # Before counting, so num_items_in_batch matches the targets the loss actually sees.
            args, kwargs = _with_pad_target_masking(self, args, kwargs)
            result = _unsloth_get_batch_samples(self, *args, **kwargs)
        try:
            _warn_micro_mean_loss(self, result[0] if isinstance(result, tuple) else result)
        except Exception:
            pass
        return result

    _unsloth_get_batch_samples_dispatch.__name__ = "_unsloth_get_batch_samples"
    return _unsloth_get_batch_samples_dispatch


def trainer_source_namespace(module_globals):
    # Exec in a copy: exec'd into this module, Trainer's `logger` would replace ours.
    names = vars(transformers.trainer).items()
    return module_globals | {name: value for name, value in names if not name.startswith("__")}


def patch_gradient_accumulation_fix(Trainer):
    # Fixes "Output 0 of UnslothFusedLossBackward is a view and is being modified inplace" and gradient accumulation.
    import inspect

    # Before the early returns: a non-fla model loaded first would leave the fla patch permanently uninstalled
    patch_fla_autotuner_fast_path()
    try:
        from ..optimizers.bf16_stochastic_rounding import patch_trainer_bf16_stochastic_rounding
        patch_trainer_bf16_stochastic_rounding(Trainer)
    except Exception:
        pass

    if hasattr(Trainer, "get_batch_samples"):
        if Trainer.get_batch_samples.__name__ == "_unsloth_get_batch_samples":
            return
        if (
            not inspect.getsource(Trainer.get_batch_samples)
            .strip()
            .endswith("return batch_samples, num_items_in_batch")
        ):
            raise NotImplementedError("Unsloth: Please make a Github issue immediately!!")
        else:
            if Trainer.get_batch_samples.__name__ != "_unsloth_get_batch_samples":
                Trainer.get_batch_samples = _make_seq2seq_aware_get_batch_samples(
                    Trainer.get_batch_samples
                )

            if not hasattr(Trainer, "_old_compute_loss"):
                # Fix transformers 4.57.0 raising "Output 0 of UnslothFusedLossBackward is a view and is being modified inplace".
                function = inspect.getsource(Trainer.compute_loss)
                if "loss *=" in function or "loss*=" in function:
                    where = function.find("def")
                    function = function.split("\n")
                    function = "\n".join(x[where:] for x in function)

                    # Replace loss *= with loss = loss *, and fix when num_items_in_batch is nothing (huggingface/transformers#35207).
                    function = re.sub(
                        r"loss[\s]{0,}\*\=",
                        "loss = loss *",
                        function,
                    )
                    namespace = trainer_source_namespace(globals())
                    exec(function, namespace)
                    Trainer.compute_loss = namespace["compute_loss"]
                Trainer._old_compute_loss = Trainer.compute_loss
                Trainer.compute_loss = _unsloth_pre_compute_loss
                _install_bucket_dataloader_hook(Trainer)
    else:
        logger.warning_once(
            "Unsloth: We fixed a gradient accumulation bug, "
            "but it seems like you don't have the latest transformers version!\n"
            "Please update transformers, TRL and unsloth via:\n"
            "`pip install --upgrade --no-cache-dir --no-deps unsloth transformers git+https://github.com/huggingface/trl.git`"
        )

    if not (
        Trainer.training_step.__name__ == "_unsloth_training_step"
        or "num_items_in_batch" not in inspect.signature(Trainer.training_step).parameters
    ):
        function = inspect.getsource(Trainer.training_step)
        where = function.find("def")
        function = function.split("\n")
        function = "\n".join(x[where:] for x in function)

        # Accelerate divides by args.gradient_accumulation_steps internally, so a sum already divided here has to be negated.
        function = function.replace(
            "loss *= self.args.gradient_accumulation_steps",
            "if num_items_in_batch is not None: loss *= self.args.gradient_accumulation_steps",
        )
        function = function.replace("def training_step", "def _unsloth_training_step", 1)

        # Skip the per-micro-step recursive `model.train()` walk once train mode is set.
        function = function.replace("model.train()", "_unsloth_train_if_needed(model)", 1)

        # Fix 4.47.0 removing num_items_in_batch (huggingface/transformers#35121) and the case where it is nothing (huggingface/transformers#35207).
        function = function.replace(
            "if self.model_accepts_loss_kwargs:",
            "if False:",
        )

        function = re.sub(
            r"else:\n"
            r"([\s]{4,})self\.accelerator\.backward\(loss, \*\*kwargs\)\n"
            r"(.+?)if num_items_in_batch is None\:\n"
            r"(.+?)return loss\.detach\(\) \/ self\.args\.gradient_accumulation_steps",
            "else:\n"
            "\2if num_items_in_batch is None:\n"
            "\3loss = loss / self.args.gradient_accumulation_steps\n"
            "\1self.accelerator.backward(loss, **kwargs)",
            function,
        )

        namespace = trainer_source_namespace(globals())
        exec(function, namespace)
        Trainer.training_step = namespace["_unsloth_training_step"]

    # Settle any deferred compile-mode switch at the start of every step: on recompile-limit exhaustion unsloth_zoo defers the switch to eager rather than flipping mid-call, since non-reentrant checkpointing packs the forward compiled and would recompute it eagerly, aborting the backward. Between steps nothing is half-packed.
    if not getattr(Trainer, "_unsloth_settles_eager_fallbacks", False):
        try:
            from unsloth_zoo.temporary_patches.utils import (
                apply_pending_eager_fallbacks as _apply_pending_eager_fallbacks,
            )
        except Exception:
            _apply_pending_eager_fallbacks = None
        if _apply_pending_eager_fallbacks is not None:
            _training_step_before_settle = Trainer.training_step

            @functools.wraps(_training_step_before_settle)
            def _unsloth_training_step_settling_fallbacks(self, *args, **kwargs):
                try:
                    _apply_pending_eager_fallbacks()
                except Exception:
                    pass
                return _training_step_before_settle(self, *args, **kwargs)

            Trainer.training_step = _unsloth_training_step_settling_fallbacks
            Trainer._unsloth_settles_eager_fallbacks = True

    # Inside the int8 wrapper below: an out-of-memory error of its switch must end the run.
    if not getattr(Trainer, "_unsloth_retries_oom_step", False):
        Trainer.training_step = _retry_step_on_oom(Trainer.training_step)
        Trainer._unsloth_retries_oom_step = True

    # The automatic int8 LoRA base decides at the first step: a micro-batch too small to win goes back to bf16.
    if not getattr(Trainer, "_unsloth_settles_int8_lora_auto", False):
        _training_step_before_int8_auto = Trainer.training_step

        @functools.wraps(_training_step_before_int8_auto)
        def _unsloth_training_step_settling_int8_auto(self, *args, **kwargs):
            if not self.__dict__.get("_unsloth_int8_lora_auto_settled", False):
                import sys

                self.__dict__["_unsloth_int8_lora_auto_settled"] = True
                inputs = args[1] if len(args) > 1 else kwargs.get("inputs")
                try:
                    from . import int8_lora_ddp
                    from .float8_training import note_longest_int8_batch, settle_int8_lora_auto

                    wrapped = args[0] if args else kwargs.get("model")
                    ddp = int8_lora_ddp.ddp_module(wrapped, self)
                    if ddp is not None:
                        int8_lora_ddp.settle(self, ddp, inputs)
                    else:
                        note_longest_int8_batch(self)
                        settle_int8_lora_auto(getattr(self, "model", None), inputs)
                    packed = sys.modules.get("unsloth.models.gguf_packed")
                    if packed is not None:
                        packed.settle_gguf_int8_rollouts(
                            getattr(self, "model", None),
                            any(
                                c.__name__.endswith(_MULTI_FORWARD_TRAINERS)
                                for c in type(self).__mro__
                            ),
                        )
                        packed.settle_tight_gguf_int8(
                            getattr(self, "model", None), not _step_runs_once(self)
                        )
                except torch.cuda.OutOfMemoryError:
                    # Not swallowed: training must not continue on a half-switched base.
                    raise
                except Exception as error:
                    if type(error).__name__ == "Int8LoRAConversionError":
                        raise
            if "_unsloth_int8_lora_ddp_layers" in self.__dict__:
                from .int8_lora_ddp import keep_record
                keep_record(self)
            return _training_step_before_int8_auto(self, *args, **kwargs)

        Trainer.training_step = _unsloth_training_step_settling_int8_auto
        Trainer._unsloth_settles_int8_lora_auto = True

    # Wrap Trainer.__init__: pre-init, shadow accepts_loss_kwargs on the model passed in (covers PEFT wrapping after from_pretrained); post-init, clamp accelerator GA to 1 for the transformers 5.0-5.5 GradientAccumulationPlugin regression. No-op on 4.x and 5.6+ (#4982).
    if not getattr(Trainer, "_unsloth_init_wrapped_for_accelerate_gas", False):
        _original_trainer_init = Trainer.__init__

        def _unsloth_trainer_init(self, *args, **kwargs):
            model = kwargs.get("model")
            if model is None and len(args) > 0:
                model = args[0]
            if model is not None:
                try:
                    apply_accepts_loss_kwargs_fix(model)
                except Exception:
                    pass
            try:
                from .fsdp2 import install_fsdp2_policy_provenance
                install_fsdp2_policy_provenance()
            except Exception:
                pass
            if os.environ.get("UNSLOTH_PARALLEL", "").strip().lower() == "auto":
                # No Unsloth from_pretrained chose DDP / FSDP2 yet: size the model handed in (once).
                from ..parallel_auto import resolve_for_trainer

                from .fsdp2_native import native_fsdp2_trainer_init_arguments

                bound = native_fsdp2_trainer_init_arguments(_original_trainer_init, args, kwargs)
                supplied = (bound.get("optimizers") or (None,))[0]
                if supplied is None:
                    supplied = bound.get("optimizer_cls_and_kwargs")  # (class, kwargs)
                resolve_for_trainer(
                    model,
                    kwargs["args"] if "args" in kwargs else (args[1] if len(args) > 1 else None),
                    supplied,
                )
            # Unsloth tensor parallel model (apply_tensor_parallel): no DDP over the tp ranks, dataloader
            # sharded over dp only, tp-aware clipping (tp_native.tp_trainer_setup). Dict lookups otherwise.
            _refuse_pipeline_parallel_for_trainer(model)
            # UNSLOTH_PARALLEL / UNSLOTH_TP_SIZE / UNSLOTH_PP_SIZE / UNSLOTH_CP_SIZE: the capability registry,
            # before anything below splits or shards the model.
            _parallel_capabilities_pre(self, _original_trainer_init, args, kwargs, model)
            # UNSLOTH_PP_SIZE: trainers / arguments the pipeline step cannot run, refused before the split.
            _pipeline_parallel_env_refusals(self, _original_trainer_init, args, kwargs, model)
            # UNSLOTH_TP_SIZE / UNSLOTH_PP_SIZE (unmodified scripts): the pipeline split, then tensor parallel,
            # before native FSDP2 shards the dp dimension.
            _refuse_expert_parallel_env_model_init(_original_trainer_init, args, kwargs)
            _tensor_parallel_env_prebuilt_optimizer_refusal(
                self, _original_trainer_init, args, kwargs, model
            )
            tp_env = _tensor_parallel_env_trainer_pre(model)
            if tp_env is None and model is not None:
                from .ep_native import ep_env_apply, ep_refuse_prebuilt_optimizer

                optimizer = _prebuilt_optimizer(self, _original_trainer_init, args, kwargs)
                kwargs_params = _optimizer_kwargs_hold_params(
                    self, _original_trainer_init, args, kwargs
                )
                # UNSLOTH_EP_SIZE: a model get_peft_model did not shard (full finetuning). The optimizer
                # refusal runs inside the plan vote: a rank it refuses still votes, so its peers raise too.
                ep_env_apply(
                    model,
                    preflight = lambda: ep_refuse_prebuilt_optimizer(model, optimizer, kwargs_params),
                )
            if (
                tp_env is not None
            ):  # model_init alone, or beside model (4.x: train() rebuilds from it)
                _refuse_tensor_parallel_env_model_init(tp_env, _original_trainer_init, args, kwargs)
            from .. import fsdp2_launch as _fsdp2_launch

            # Env reads only; fsdp2_native (and torch.distributed.fsdp) is imported only under the flag.
            native_fsdp2 = _fsdp2_launch.unsloth_fsdp2_native_requested()
            if not native_fsdp2 and _fsdp2_launch._NON_CUDA_EXPORT is not None:
                # UNSLOTH_FSDP2=1 on a non-CUDA install went to accelerate's FSDP2 at import, but a
                # use_cpu Trainer is MULTI_CPU to accelerate, which drops FSDP: shard natively instead.
                from .fsdp2_native import native_fsdp2_trainer_init_arguments
                native_fsdp2 = _fsdp2_launch.reclaim_native_fsdp2_for_cpu_trainer(
                    native_fsdp2_trainer_init_arguments(_original_trainer_init, args, kwargs)[
                        "args"
                    ]
                )
            if native_fsdp2 and tp_env is not None and tp_env.grad_size == 1:
                native_fsdp2 = False  # UNSLOTH_TP_SIZE x UNSLOTH_PP_SIZE = world size: no data parallel dimension to shard
            if tp_env is not None and tp_env.grad_size > 1 and tp_env.fsdp2 and not native_fsdp2:
                # The dp dimension would be neither FSDP2-sharded nor gradient-averaged: replicas would drift.
                raise RuntimeError(
                    f"Unsloth: {tp_env.env_vars} with UNSLOTH_FSDP2=1 needs Unsloth's native FSDP2 for "
                    f"the data parallel dimension (dp {tp_env.dp}), but this launch selects accelerate's FSDP "
                    "(ACCELERATE_USE_FSDP / an accelerate FSDP config, or a non-CUDA install). Launch with "
                    "torchrun and UNSLOTH_FSDP2_BACKEND unset, or unset UNSLOTH_FSDP2 for DDP-style data parallel."
                )
            if native_fsdp2:
                from .fsdp2_native import (
                    native_fsdp2_trainer_init_arguments,
                    native_fsdp2_trainer_setup,
                )

                # UNSLOTH_FSDP2=1 under torchrun: Unsloth shards the model itself (fully_shard per block
                # + root) before the optimizer and accelerate exist; accelerate then skips its wrap.
                # Arguments by keyword or position, so a positional optimizer is refused too.
                bound = native_fsdp2_trainer_init_arguments(_original_trainer_init, args, kwargs)
                native_fsdp2_trainer_setup(
                    model = bound["model"],
                    phase = "pre",
                    optimizers = bound["optimizers"],
                    training_args = bound["args"],
                    model_init = bound["model_init"],
                    optimizer_cls_and_kwargs = bound["optimizer_cls_and_kwargs"],
                )
            if model is not None and _fsdp2_launch._env_world_size() > 1:
                # offload_layers under a layout that cuts the model: swapped only now, after the last cut.
                from .layout_offload import install as _install_layout_offload
                _install_layout_offload(model)
            # The generated TRL trainers already do this (rl.py); plain Trainer / Seq2SeqTrainer / other
            # subclasses need it too. Before init: transformers 5 builds the DDP kwargs in __init__.
            if model is not None:
                try:
                    from ._ddp_defaults import unsloth_default_ddp_find_unused_parameters
                    unsloth_default_ddp_find_unused_parameters(
                        kwargs["args"]
                        if "args" in kwargs
                        else (args[1] if len(args) > 1 else None),
                        model,
                    )
                except Exception:
                    pass
            if os.environ.get("UNSLOTH_GLOBAL_BATCH_SIZE"):
                from ._global_batch import apply_global_batch_size

                layout = tp_env
                if layout is None and _is_unsloth_tensor_parallel(model):
                    # apply_tensor_parallel without UNSLOTH_TP_SIZE: tp peers read the same rows.
                    import types
                    from .tp_native import _tp_meshes

                    dp_mesh = _tp_meshes(model)[1]
                    layout = types.SimpleNamespace(dp = dp_mesh.size() if dp_mesh is not None else 1)
                apply_global_batch_size(
                    kwargs["args"] if "args" in kwargs else (args[1] if len(args) > 1 else None),
                    layout,
                )
            # After native FSDP2's shard over mesh['dp']: the tp Trainer setup checks the (dp, tp) world.
            tensor_parallel = _tensor_parallel_trainer_pre(model)
            _original_trainer_init(self, *args, **kwargs)
            if native_fsdp2:
                native_fsdp2_trainer_setup(self, phase = "post")
            if tensor_parallel:
                from .tp_native import tp_trainer_setup
                tp_trainer_setup(phase = "post", trainer = self)
            if _is_env_pipeline_parallel(getattr(self, "model", None)):
                # After the tensor parallel setup: the pipeline schedule owns the step, eval, saves and clipping.
                from .pp_env import pp_trainer_setup
                pp_trainer_setup(self)
            if (
                tp_env is not None
                and (getattr(getattr(self, "args", None), "context_parallel_size", 1) or 1) <= 1
            ):
                # With context parallel the CP setup (after this __init__) prints it, backend included.
                from ..parallel_env import announce
                announce(self, tp_env)
            try:
                accelerator = getattr(self, "accelerator", None)
                if (
                    accelerator is not None
                    and getattr(accelerator, "gradient_accumulation_steps", 1) > 1
                ):
                    accelerator.gradient_accumulation_steps = 1
                    gs = getattr(accelerator, "gradient_state", None)
                    if gs is not None and hasattr(gs, "plugin_kwargs"):
                        try:
                            gs.plugin_kwargs["num_steps"] = 1
                        except Exception:
                            pass
            except Exception:
                pass
            from .ep_native import ep_refuse_trainer_fsdp

            ep_refuse_trainer_fsdp(self)
            if getattr(self, "is_fsdp_enabled", False):
                # FSDP2 keeps the fused LoRA kernels when each decoder block is its own unit (checked
                # again once accelerate has wrapped); FSDP1 and a root-only wrap decline them here.
                from .fsdp2 import fsdp2_trainer_setup
                keep_fused, reason = fsdp2_trainer_setup(self)
                if not keep_fused:
                    from .llama import _decline_fused_lora_for_fsdp
                    _decline_fused_lora_for_fsdp(getattr(self, "model", None), reason)
            try:
                from ..tiling import revalidate_for_trainer
                revalidate_for_trainer(self)
            except Exception as e:
                logger.warning_once(f"Unsloth: tiled MLP revalidation skipped ({e})")
            _replan_auto_offload_safely(self)
            _size_auto_checkpoint_skip_for_trainer(self)
            _block_swap_for_trainer_backend(self)
            _tensor_subclass_weights_for_ddp(self)
            _enable_ddp_batched_grad_copy(self)
            from ._ddp_defaults import install_unsloth_ddp_comm_defaults

            install_unsloth_ddp_comm_defaults(self)
            try:
                from ._ddp_defaults import install_layer_skip_scaler_guard
                install_layer_skip_scaler_guard(self)
            except Exception as e:
                logger.warning_once(f"Unsloth: float16 layer-skip step guard skipped ({e})")
            from .ep_native import ep_trainer_setup

            ep_trainer_setup(self)  # expert parallel: clipping, fp16 skip sync, 1-GPU adapter saves
            try:
                from .portable_resume import install_portable_resume

                # One GPU / DDP: a tensor / pipeline / expert parallel checkpoint's name-keyed optimizer.pt.
                install_portable_resume(self)
            except Exception as e:
                logger.warning_once(f"Unsloth: layout-portable resume not installed ({e})")
            try:
                from ._jit_checkpoint import install_jit_checkpoint_agreement
                install_jit_checkpoint_agreement(self)
            except Exception as e:
                logger.warning_once(f"Unsloth: rank-agreed JIT checkpoint skipped ({e})")
            try:
                from ._async_checkpoint import install_async_checkpoint
                install_async_checkpoint(self)
            except Exception as e:
                logger.warning_once(f"Unsloth: background checkpoint writes not installed ({e})")
            # Same parse as state_offload.optimizer_state_offload_enabled (not imported here: the
            # optimizers package pulls in unsloth_zoo).
            offload = os.environ.get("UNSLOTH_OFFLOAD_OPTIMIZER_STATE", "0")
            if offload.strip().lower() in ("1", "true", "yes", "on"):
                from ..optimizers.state_offload import install_optimizer_state_offload
                install_optimizer_state_offload(self)
            else:
                try:
                    from ..optimizers.flat_adamw8bit import install_flat_adamw8bit_hook
                    install_flat_adamw8bit_hook(self)
                except Exception as e:
                    logger.warning_once(f"Unsloth: fused 8-bit AdamW step not installed ({e})")
            # The auto-fit installer always runs: its AdaLomo 3-D repair is the fallback when the CPU step declines.
            if os.environ.get("UNSLOTH_CPU_OPTIMIZER_STEP", "0").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            ):
                try:
                    from ..optimizers.cpu_offload_step import install_cpu_optimizer_step
                    install_cpu_optimizer_step(self)
                except Exception as e:
                    logger.warning_once(f"Unsloth: CPU optimizer step not installed ({e})")
            try:
                # Full finetuning predicted to run out of memory: step the optimizer inside backward
                # (UNSLOTH_AUTO_FIT_OPTIMIZER); also repairs AdaLomo's state for 3-D weights.
                from ..optimizers.auto_fit import install_auto_fit_optimizer
                install_auto_fit_optimizer(self)
            except Exception as e:
                logger.warning_once(f"Unsloth: auto-fit optimizer not installed ({e})")

        _unsloth_trainer_init.__wrapped__ = _original_trainer_init
        Trainer.__init__ = _unsloth_trainer_init
        Trainer._unsloth_init_wrapped_for_accelerate_gas = True

    _original_call_model_init = getattr(Trainer, "call_model_init", None)
    if _original_call_model_init is not None and not getattr(
        _original_call_model_init, "_unsloth_marks_ddp_ignores", False
    ):

        @functools.wraps(_original_call_model_init)
        def _unsloth_call_model_init(self, *args, **kwargs):
            # model_init rebuilds the model when training starts: the new instance needs the same
            # DDP exclusions as the one __init__ marked.
            model = _original_call_model_init(self, *args, **kwargs)
            # A new model (hyperparameter_search trial) gets its own automatic int8 decision at its first step.
            self.__dict__.pop("_unsloth_int8_lora_auto_settled", None)
            _refuse_tensor_parallel_for_trainer(model)
            if _is_unsloth_expert_parallel(model):
                from .ep_native import _MODEL_INIT_REFUSAL
                raise NotImplementedError(_MODEL_INIT_REFUSAL)
            _tensor_subclass_weights_for_ddp(self, model)
            try:
                from ..tiling import revalidate_for_trainer
                revalidate_for_trainer(self, model)
            except Exception as e:
                logger.warning_once(f"Unsloth: tiled MLP revalidation skipped ({e})")
            return model

        _unsloth_call_model_init._unsloth_marks_ddp_ignores = True
        Trainer.call_model_init = _unsloth_call_model_init

    # Idempotent: already installed at import unless Trainer was reloaded since.
    _patch_trainer_train_gc_scope(Trainer)

    _patch_dataloaders_table_read_ahead(Trainer)

    # offload_layers: run a step's micro-batches layer by layer (outermost, over the GA fix above).
    try:
        from ._layer_major_ga import patch_layer_major_gradient_accumulation
        patch_layer_major_gradient_accumulation(Trainer)
    except Exception as e:
        logger.warning_once(f"Unsloth: layer-major gradient accumulation not installed ({e})")

    # Outermost, over layer-major accumulation: a step its window runs never reaches the wrappers inside it.
    if not getattr(Trainer, "_unsloth_host_promotion_wrapped", False):
        _training_step_before_host_promotion = Trainer.training_step

        @functools.wraps(_training_step_before_host_promotion)
        def _unsloth_training_step_promoting_host_layers(self, *args, **kwargs):
            try:
                _promote_host_layers_at_step(
                    self, args[1] if len(args) > 1 else kwargs.get("inputs")
                )
            except Exception:
                pass
            if _inside_layer_major_window(self):
                return _training_step_before_host_promotion(self, *args, **kwargs)
            _dequant_cache.KEEPING[0] = _kept_outputs_step(
                self, args[1] if len(args) > 1 else kwargs.get("inputs")
            )
            try:
                loss = _training_step_before_host_promotion(self, *args, **kwargs)
            finally:
                _dequant_cache.KEEPING[0] = False
            _kept_outputs_step_ran(self)
            return loss

        Trainer.training_step = _unsloth_training_step_promoting_host_layers
        Trainer._unsloth_host_promotion_wrapped = True


def _patch_dataloaders_table_read_ahead(Trainer):
    """Hint frozen n-gram table rows from collate, one batch ahead of training, so they read in the background."""

    def reading_ahead(original):
        @functools.wraps(original)
        def get_dataloader(self, *args, **kwargs):
            loader = original(self, *args, **kwargs)
            try:
                _read_tables_ahead(loader, getattr(self, "model", None))
            except Exception as e:
                logger.warning_once(f"Unsloth: frozen table rows are not read ahead ({e})")
            return loader

        get_dataloader._unsloth_table_read_ahead = True
        return get_dataloader

    for name in ("get_train_dataloader", "get_eval_dataloader"):
        original = getattr(Trainer, name, None)
        if original is not None and not getattr(original, "_unsloth_table_read_ahead", False):
            setattr(Trainer, name, reading_ahead(original))


def _read_tables_ahead(loader, model):
    import sys

    try:
        from unsloth_zoo.frozen_table_store import frozen_table_read_ahead
    except ImportError:  # an older unsloth_zoo
        return False
    # Accelerate's loader iterates the one it wraps. No truth test: a streaming loader has no len().
    base = getattr(loader, "base_dataloader", None)
    loader = loader if base is None else base
    collate = getattr(loader, "collate_fn", None)
    # Workers collate in child processes and may have to pickle the collator.
    if model is None or not callable(collate) or getattr(loader, "num_workers", 0):
        return False
    hint = frozen_table_read_ahead(model)
    if hint is None:
        return False

    def read_ahead(batch):
        hint(batch)
        return batch

    @functools.wraps(collate, updated = ())
    def collate_and_read_ahead(features):
        batch = collate(features)
        # The prefetch thread leaves the hint to the trainer: a step early, its rows would evict the current step's.
        prefetch = sys.modules.get("unsloth.models._batch_prefetch")
        if prefetch is not None and prefetch.finished_by_trainer(collate_and_read_ahead):
            return batch
        return read_ahead(batch)

    collate_and_read_ahead._unsloth_finish_batch = read_ahead
    loader.collate_fn = collate_and_read_ahead
    return True


_KEPT_OUTPUTS_SWAP = [lambda: None]
# The trial times layer-major windows or single micro-batches; others: optimizer steps in a row that ran the other way.
_KEPT_OUTPUTS_KIND = {"windows": False, "others": []}
_KEPT_OUTPUTS_BEFORE = [None]
_KEPT_OUTPUTS_NEW_KIND = 3


def _inside_layer_major_window(trainer):
    """A micro-batch a layer-major window runs, or one whose loss it stored: training_step's first call began that step."""
    from ._layer_major_ga import _TLS

    if getattr(_TLS, "passthrough", False):
        return True
    return trainer.__dict__.get("_unsloth_layer_major_window") is not None


def _kept_outputs_step_ran(trainer):
    """The trial compares steps of one kind: one that ran the other way is left out, a few in a row start it again."""
    kept, kind = _dequant_cache._KEPT, _KEPT_OUTPUTS_KIND
    if kept is None or _KEPT_OUTPUTS_SWAP[0]() is None:
        return
    windows = trainer.__dict__.get("_unsloth_layer_major_window") is not None
    if windows == kind["windows"]:
        kind["others"].clear()
        return
    state, before = _KEPT_OUTPUTS_BEFORE[0] or (None, None)
    if state is kept._STATE:
        # Its N micro-batches would use up the trial's steps, and their bytes would limit the next step's.
        vars(state).update(before)
    kept._STATE.last = None
    step = getattr(getattr(trainer, "state", None), "global_step", None)
    if step not in kind["others"]:
        kind["others"].append(step)
    if len(kind["others"]) >= _KEPT_OUTPUTS_NEW_KIND:
        kind["windows"] = windows
        kind["others"].clear()
        kept.reset_kept_outputs()


def _kept_outputs_tokens(trainer, inputs):
    batch = [inputs]
    if _KEPT_OUTPUTS_KIND["windows"]:
        batch = (trainer.__dict__.get("_unsloth_layer_major_batch") or (batch,))[0]
    ids = [x.get("input_ids") if hasattr(x, "get") else None for x in batch]
    return sum(i.numel() for i in ids) if all(isinstance(i, torch.Tensor) for i in ids) else None


def _kept_outputs_step(trainer, inputs):
    kept = _dequant_cache._KEPT
    if kept is None:
        return False
    try:
        from ._decode_promote import _live_swap

        swap = _live_swap(getattr(trainer, "model", None))
        swap = swap if getattr(swap, "blocks", None) else None
        if swap is not _KEPT_OUTPUTS_SWAP[0]():
            kept.reset_kept_outputs()
            _KEPT_OUTPUTS_KIND.update(windows = False, others = [])
            _KEPT_OUTPUTS_SWAP[0] = (lambda: None) if swap is None else weakref.ref(swap)
        if swap is None:
            return False
        state = kept._STATE
        steps = state.steps
        kept.step_begin(_kept_outputs_tokens(trainer, inputs))
        _KEPT_OUTPUTS_BEFORE[0] = (
            state,
            {
                "steps": steps,
                "used": state.used,
                "limit": state.limit,
                "sized_for": state.sized_for,
            },
        )
        return kept.LINEARS[0]
    except Exception:
        return False


def _unsloth_model_parallel_marker(model, flag):
    """Walk the wrapper levels for an apply_*_parallel marker (dict lookups, no tp / pp import)."""
    m, depth = model, 0
    while isinstance(getattr(m, "__dict__", None), dict) and depth < 8:
        if m.__dict__.get(flag):
            return True
        modules = m.__dict__.get("_modules") or {}
        m, depth = modules.get("base_model") or modules.get("model"), depth + 1
    return False


def _is_unsloth_tensor_parallel(model):
    return _unsloth_model_parallel_marker(model, "_unsloth_tp")


def _is_unsloth_pipeline_parallel(model):
    return _unsloth_model_parallel_marker(model, "_unsloth_pp")


def _is_unsloth_expert_parallel(model):
    """apply_expert_parallel keeps its ep mesh under `_unsloth_ep` on every wrapper level."""
    m, depth = model, 0
    while isinstance(getattr(m, "__dict__", None), dict) and depth < 8:
        if m.__dict__.get("_unsloth_ep") is not None:
            return True
        modules = m.__dict__.get("_modules") or {}
        m, depth = (
            modules.get("base_model") or modules.get("model") or modules.get("module"),
            depth + 1,
        )
    return False


def _refuse_tensor_parallel_for_trainer(model):
    """Trainer(model_init = ...): the model it returns is built after the Trainer set up its accelerator."""
    if _is_unsloth_tensor_parallel(model):
        raise RuntimeError(
            "Unsloth: a tensor parallel model (apply_tensor_parallel) returned by model_init cannot be "
            "trained by the Trainer; build it first and pass Trainer(model = model)."
        )
    _refuse_pipeline_parallel_for_trainer(model)


def _is_env_pipeline_parallel(model):
    """A model split under UNSLOTH_PP_SIZE (models/pp_env.py): the Trainer runs it through the pipeline."""
    if not _is_unsloth_pipeline_parallel(model):
        return False
    from .pp_native import pipeline_stage_of

    stage = pipeline_stage_of(model)
    return stage is not None and getattr(stage, "env_layout", None) is not None


def _refuse_pipeline_parallel_for_trainer(model):
    if _is_unsloth_pipeline_parallel(model) and not _is_env_pipeline_parallel(model):
        raise RuntimeError(
            "Unsloth: a pipeline parallel model (apply_pipeline_parallel) cannot be trained by the "
            "Trainer: each rank holds one stage, and a stage cannot run a forward alone. Use a custom "
            "training loop with PipelineParallel.step (unsloth/models/pp_native.py), or launch the unchanged "
            "script with UNSLOTH_PP_SIZE (the Trainer then splits the model and runs the pipeline itself)."
        )


# transformers' Trainer.__init__ positional order, for an __init__ whose signature cannot be read (a wrapper
# without functools.wraps: (self, *args, **kwargs)).
_TRAINER_INIT_ORDER = (
    "model",
    "args",
    "data_collator",
    "train_dataset",
    "eval_dataset",
    "processing_class",
    "model_init",
    "compute_loss_func",
    "compute_metrics",
    "callbacks",
    "optimizers",
    "optimizer_cls_and_kwargs",
)


def _trainer_init_value(trainer, init, args, kwargs, name):
    """The `name` argument of an __init__(self, *args, **kwargs) call, by keyword or by position."""
    value = kwargs.get(name)
    if value is not None:
        return value
    import inspect

    try:
        param = inspect.signature(init).parameters.get(name)
    except (TypeError, ValueError):
        param = None
    if param is not None and param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
        try:
            return (
                inspect.signature(init).bind_partial(trainer, *args, **kwargs).arguments.get(name)
            )
        except (TypeError, ValueError):
            return None
    if name in _TRAINER_INIT_ORDER:  # no such parameter, or only *args / **kwargs
        index = _TRAINER_INIT_ORDER.index(name)
        return args[index] if len(args) > index else None
    return None


def _trainer_init_args(trainer, init, args, kwargs):
    return _trainer_init_value(trainer, init, args, kwargs, "args")


def _prebuilt_optimizer(trainer, init, args, kwargs):
    optimizers = _trainer_init_value(trainer, init, args, kwargs, "optimizers")
    if isinstance(optimizers, (tuple, list)) and optimizers:
        return optimizers[0]
    return None


def _cp_trainer_refusal(
    trainer_cls,
    cp,
    requested = None,
) -> str:
    """Why a trainer class carries no context parallel wrapper when context parallel was requested
    (UNSLOTH_CP_SIZE, or `requested`: the config's context_parallel_size), and what to do."""
    import sys

    name = trainer_cls.__name__
    bases = {c.__name__.removeprefix("Unsloth").removeprefix("_CPU") for c in trainer_cls.__mro__}
    kind = next((k for k in ("SFTTrainer", "DPOTrainer", "GRPOTrainer") if k in bases), None)
    requested = requested or f"UNSLOTH_CP_SIZE={cp}"
    head = f"Unsloth: cp x trainer: context parallel ({requested}) was requested, but {name} "
    if sys.modules.get("unsloth._cpu_init") is not None or getattr(
        trainer_cls, "_unsloth_cpu", False
    ):
        return (
            head
            + "runs on Unsloth's CPU backend (no GPU was found), which uses TRL's own trainers and does not "
            "wire context parallel; every rank would train on the whole sequence. Instead: launch on GPUs "
            "(torchrun with CUDA devices visible), or drop cp."
        )
    if kind is None:
        return (
            head
            + "is not one of the trainers context parallel hooks into (SFTTrainer, DPOTrainer, GRPOTrainer); "
            "every rank would train on the whole sequence. Instead: use SFTTrainer (it takes a plain Trainer "
            "script's arguments), or drop cp."
        )
    if os.environ.get("UNSLOTH_ALLOW_CPU", "0") == "1":
        reason = "UNSLOTH_ALLOW_CPU=1 skips Unsloth's trainer patches"
        fix = "unset UNSLOTH_ALLOW_CPU"
    else:
        try:
            from .rl import PATCHED_TRAINER_BUILD_ERRORS
        except Exception:
            PATCHED_TRAINER_BUILD_ERRORS = {}
        file = {
            "SFTTrainer": "sft_trainer",
            "DPOTrainer": "dpo_trainer",
            "GRPOTrainer": "grpo_trainer",
        }[kind]
        built = PATCHED_TRAINER_BUILD_ERRORS.get(file)
        cp_error = getattr(trainer_cls, "_unsloth_cp_patch_error", None)
        if cp_error:
            reason = f"Unsloth could not add context parallelism to {name} ({cp_error})"
            fix = "resolve that error (see the warning logged when the trainer was patched)"
        elif built:
            reason = f"Unsloth's patched {kind} could not be built ({built})"
            fix = "check the warning above for the build failure"
        else:
            reason = f"Unsloth's context parallel wrapper was not installed on {name} (import unsloth before trl)"
            fix = "import unsloth before trl / transformers"
    return (
        head
        + f"has no context parallel wrapper: {reason}; every rank would train on the whole sequence. "
        f"Instead: {fix}, or drop cp."
    )


def _optimizer_kwargs_hold_params(trainer, init, args, kwargs):
    """Trainer(optimizer_cls_and_kwargs = (cls, {"params": ...})) carries parameters chosen before __init__."""
    value = kwargs.get("optimizer_cls_and_kwargs")
    if value is None:
        try:
            import inspect
            bound = inspect.signature(init).bind_partial(trainer, *args, **kwargs)
            value = bound.arguments.get("optimizer_cls_and_kwargs")
        except (TypeError, ValueError):
            value = None
    if not isinstance(value, (tuple, list)) or len(value) < 2 or not isinstance(value[1], dict):
        return False
    return "params" in value[1]


def _refuse_unwrapped_config_cp(trainer, init, args, kwargs):
    """A config-only context parallel request (context_parallel_size > 1, no UNSLOTH_CP_SIZE) on a trainer class
    without the context parallel wrapper: every rank would silently train as plain data parallel."""
    if getattr(type(trainer), "__unsloth_context_parallel__", False):
        return
    size = getattr(_trainer_init_args(trainer, init, args, kwargs), "context_parallel_size", 1)
    if isinstance(size, int) and not isinstance(size, bool) and size > 1:
        raise NotImplementedError(
            _cp_trainer_refusal(type(trainer), size, f"context_parallel_size = {size}")
        )


def guard_config_cp_after_patch_failure(trainer_cls, error):
    """patch_rl_trainer raised for `trainer_cls` (rl.py only logs it): record why, and refuse a config-only
    context parallel request in the class's own __init__, whether or not the Trainer.__init__ wrapper (installed
    by Unsloth's loaders / the parallel launch flags) runs for this model."""
    if getattr(trainer_cls, "__unsloth_context_parallel__", False):
        return
    trainer_cls._unsloth_cp_patch_error = f"{type(error).__name__}: {error}"
    original = trainer_cls.__dict__.get("__init__")
    if original is None or getattr(original, "_unsloth_config_cp_guard", False):
        return

    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        _refuse_unwrapped_config_cp(self, original, args, kwargs)
        return original(self, *args, **kwargs)

    __init__._unsloth_config_cp_guard = True
    trainer_cls.__init__ = __init__


def _cpu_float32_lora_before_shard(trainer, init, args, kwargs, model):
    """Upcast before sharding: a later `param.data = ...` on a DTensor changes its dtype but not its local shard."""
    holder = None
    for candidate in (model, getattr(model, "base_model", None)):
        if (
            candidate is not None
            and vars(candidate).get("_unsloth_cpu_lora_dtype", None) is torch.bfloat16
        ):
            holder = candidate
            break
    if holder is None or _prebuilt_optimizer(trainer, init, args, kwargs) is not None:
        return 0
    if any(hasattr(p, "placements") for p in model.parameters()):
        return 0
    override = _trainer_init_value(trainer, init, args, kwargs, "optimizer_cls_and_kwargs")
    if isinstance(override, (tuple, list)) and override:
        torch_adamw = override[0] is torch.optim.AdamW
    elif override is not None:
        return 0
    else:
        from ..parallel_capabilities import _optimizer_name
        training_args = _trainer_init_args(trainer, init, args, kwargs)
        # No args: the Trainer's default optim is torch AdamW.
        torch_adamw = training_args is None or _optimizer_name(training_args) in (
            "adamw_torch",
            "adamw_torch_fused",
        )
    try:
        from unsloth_zoo.cpu.loader import _cast_lora_adapters
        from unsloth_zoo.cpu.stochastic_rounding import cpu_bf16_stochastic_rounding_enabled
    except ImportError:
        return 0
    if torch_adamw and cpu_bf16_stochastic_rounding_enabled():
        return 0
    count = _cast_lora_adapters(model, torch.float32)
    holder._unsloth_cpu_lora_dtype = None
    if count:
        print(
            f"Unsloth (CPU): this optimizer cannot round bfloat16 updates stochastically here, so the {count} "
            "LoRA weights train in float32 (lora_dtype = torch.bfloat16 needs torch AdamW)."
        )
    return count


def _parallel_capabilities_pre(trainer, init, args, kwargs, model):
    from .. import fsdp2_launch as _launch

    try:
        native_fsdp2 = bool(_launch.unsloth_fsdp2_native_requested())
    except Exception:
        native_fsdp2 = False
    tp_env_set = os.environ.get("UNSLOTH_TP_SIZE", "").strip() not in ("", "1")
    if native_fsdp2 or tp_env_set:
        # Before anything is sharded: a prebuilt Muon (or args.optim naming one) would orthogonalize shards.
        from ..parallel_capabilities import _optimizer_name, refuse_shard_unaware_optimizer

        optimizer = _prebuilt_optimizer(trainer, init, args, kwargs)
        if optimizer is None:
            optimizer = _optimizer_name(
                _trainer_init_args(trainer, init, args, kwargs)
            )  # its name only
        for what, on in (("fsdp2", native_fsdp2), ("tp", tp_env_set)):
            if on:
                refuse_shard_unaware_optimizer(optimizer, what)
    # Upcast before PP resume loads float32 checkpoints: bf16 would round them.
    pp_env_set = os.environ.get("UNSLOTH_PP_SIZE", "").strip() not in ("", "1")
    if native_fsdp2 or tp_env_set or pp_env_set:
        _cpu_float32_lora_before_shard(trainer, init, args, kwargs, model)
    _refuse_unwrapped_config_cp(trainer, init, args, kwargs)
    if not any(
        os.environ.get(name, "").strip() not in ("", "1")
        for name in ("UNSLOTH_TP_SIZE", "UNSLOTH_PP_SIZE", "UNSLOTH_CP_SIZE", "UNSLOTH_EP_SIZE")
    ):
        return
    from ..parallel_env import env_cp_backend, env_cp_size
    from ..parallel_capabilities import check_layout, settle_pipeline_moe_defaults

    cp = env_cp_size()
    if cp > 1 and not getattr(type(trainer), "__unsloth_context_parallel__", False):
        raise NotImplementedError(_cp_trainer_refusal(type(trainer), cp))
    from .tp_env import env_layout

    layout = env_layout()
    training_args = _trainer_init_args(trainer, init, args, kwargs)
    if layout is None:
        from .ep_native import ep_env_size

        ep = ep_env_size()
        if ep <= 1:
            return  # context parallel alone: the CP trainer setup checks it
        from ..parallel_env import ParallelLayout

        world = int(os.environ.get("WORLD_SIZE", "1") or 1)
        layout = ParallelLayout(
            1,
            max(world // max(cp, 1), 1),
            world,
            native_fsdp2 or bool(_launch.unsloth_fsdp2_requested()),
            cp = cp,
            cp_backend = env_cp_backend(),
            ep = ep,
        )
    else:
        from .ep_native import ep_env_size
        if (
            ep_env_size() > 1
        ):  # a stage's experts split over its ranks; read_layout knows pp and dp only
            import copy
            layout = copy.copy(layout)
            layout.ep = ep_env_size()
    backend = getattr(training_args, "context_parallel_backend", None) or layout.cp_backend
    # The Trainer's optimizer_cls_and_kwargs overrides optim and optim_args.
    optimizer_cls = None
    if getattr(layout, "ep", 1) > 1:
        override = _trainer_init_value(trainer, init, args, kwargs, "optimizer_cls_and_kwargs")
        if isinstance(override, (tuple, list)) and override and isinstance(override[0], type):
            optimizer_cls = override[0]
    settle_pipeline_moe_defaults(layout, type(trainer), model, training_args)
    check_layout(
        layout, type(trainer), model, training_args, cp_backend = backend, optimizer = optimizer_cls
    )
    from ..parallel_capabilities import refuse_ep_shard_unaware_optimizer

    # A prebuilt Muon / Adafactor would step this rank's expert slices as whole parameters.
    refuse_ep_shard_unaware_optimizer(
        layout,
        type(trainer),
        model,
        training_args,
        _prebuilt_optimizer(trainer, init, args, kwargs),
    )


def _pipeline_parallel_env_refusals(
    trainer,
    init,
    args,
    kwargs,
    model = None,
):
    if not os.environ.get("UNSLOTH_PP_SIZE"):
        return
    from .tp_env import env_layout

    layout = env_layout()
    if layout is None or layout.pp == 1:
        return
    training_args = kwargs.get("args")
    compute_loss_func = kwargs.get("compute_loss_func")
    train_dataset = kwargs.get("train_dataset")
    eval_dataset = kwargs.get("eval_dataset")
    data_collator = kwargs.get("data_collator")
    if training_args is None or args:
        try:
            import inspect

            bound = inspect.signature(init).bind_partial(trainer, *args, **kwargs)
            training_args = bound.arguments.get("args", training_args)
            compute_loss_func = bound.arguments.get("compute_loss_func", compute_loss_func)
            train_dataset = bound.arguments.get("train_dataset", train_dataset)
            eval_dataset = bound.arguments.get("eval_dataset", eval_dataset)
            data_collator = bound.arguments.get("data_collator", data_collator)
        except (TypeError, ValueError):
            pass
    if layout.tp > 1 and (
        _prebuilt_optimizer(trainer, init, args, kwargs) is not None
        or _optimizer_kwargs_hold_params(trainer, init, args, kwargs)
    ):
        # The tensor parallel split happens in Trainer.__init__ under a pipeline launch and replaces the
        # trainable parameters: an optimizer built before it would step the old ones (training does nothing).
        raise NotImplementedError(
            f"Unsloth: {layout.env_vars} (pipeline x tensor parallel): Trainer(optimizers = (optimizer, ...)) or "
            "optimizer_cls_and_kwargs = (cls, {'params': ...}) holds "
            "parameters the tensor parallel split replaces, so it would never update the model. Let the Trainer "
            "build the optimizer (TrainingArguments optim / learning_rate), or override create_optimizer."
        )
    from .pp_env import pp_trainer_refusals

    pp_trainer_refusals(
        type(trainer),
        training_args,
        layout,
        compute_loss_func = compute_loss_func,
        model = model,
        train_dataset = train_dataset,
        eval_dataset = eval_dataset,
        data_collator = data_collator,
    )


def _tensor_parallel_env_prebuilt_optimizer_refusal(trainer, init, args, kwargs, model):
    """UNSLOTH_TP_SIZE alone on a model get_peft_model did not shard (PEFT's own get_peft_model, full finetuning):
    the tensor parallel split in Trainer.__init__ replaces the trainable parameters, so an optimizer built before
    it would step the old ones and the model would never update. Under UNSLOTH_PP_SIZE the pipeline refusals
    check this."""
    if not os.environ.get("UNSLOTH_TP_SIZE") or not isinstance(model, torch.nn.Module):
        return
    from .tp_env import env_layout

    layout = env_layout()
    if layout is None or layout.tp <= 1 or layout.pp > 1:
        return
    from .tp_native import is_tensor_parallel

    if is_tensor_parallel(model):
        return  # already split (Unsloth's get_peft_model): the optimizer holds the parameters that train
    if _prebuilt_optimizer(
        trainer, init, args, kwargs
    ) is None and not _optimizer_kwargs_hold_params(trainer, init, args, kwargs):
        return
    raise NotImplementedError(
        f"Unsloth: UNSLOTH_TP_SIZE={layout.tp} (tensor parallel) splits this model in Trainer.__init__, which "
        "replaces its trainable parameters, but Trainer(optimizers = (optimizer, ...)) or optimizer_cls_and_kwargs "
        "= (cls, {'params': ...}) already holds them, so the model would never update. Let the Trainer build the "
        "optimizer (TrainingArguments optim / learning_rate), override create_optimizer, or build the optimizer "
        "after Unsloth's get_peft_model (which splits first)."
    )


def _tensor_parallel_env_trainer_pre(model):
    if not os.environ.get("UNSLOTH_TP_SIZE") and not os.environ.get("UNSLOTH_PP_SIZE"):
        return None
    from .tp_env import tensor_parallel_env_trainer_pre
    return tensor_parallel_env_trainer_pre(model)


def _refuse_tensor_parallel_env_model_init(layout, init, args, kwargs):
    """UNSLOTH_TP_SIZE / UNSLOTH_PP_SIZE setup runs on the __init__ model, so a model_init model would silently
    train as plain DDP."""
    model_init = _trainer_model_init(init, args, kwargs)
    if model_init is not None:
        pp = getattr(layout, "pp", 1) > 1
        what = "pipeline parallel" if pp else "tensor parallel"
        if pp and layout.tp > 1:
            what += " x tensor parallel"
        names = (
            " and ".join(v.split("=")[0] for v in layout.env_vars.split())
            if pp
            else "UNSLOTH_TP_SIZE"
        )
        raise RuntimeError(
            f"Unsloth: {layout.env_vars if pp else f'UNSLOTH_TP_SIZE={layout.tp}'} ({what}) does not support "
            "`Trainer(model_init = ...)` or `hyperparameter_search`: the model model_init builds would not "
            f"be {what}. Build the model first and pass it as `Trainer(model = model)`, or unset "
            f"{names}."
        )


def _refuse_expert_parallel_env_model_init(init, args, kwargs):
    """UNSLOTH_EP_SIZE: the expert parallel setup runs on the __init__ model, so a model_init model (full
    finetuning, or one built without Unsloth's get_peft_model) would silently train as plain DDP."""
    from .ep_native import _MODEL_INIT_REFUSAL, ep_env_size
    if ep_env_size() > 1 and _trainer_model_init(init, args, kwargs) is not None:
        raise NotImplementedError(_MODEL_INIT_REFUSAL)


def _trainer_model_init(init, args, kwargs):
    model_init = kwargs.get("model_init")
    if model_init is None:
        import inspect

        try:
            names = [
                p.name
                for p in inspect.signature(init).parameters.values()
                if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            ]
        except (TypeError, ValueError):
            names = []
        if names and names[0] == "self":
            names = names[1:]
        if (
            "model" not in names
        ):  # Trainer.__init__ wrapped without functools.wraps: transformers' order
            names = [
                "model",
                "args",
                "data_collator",
                "train_dataset",
                "eval_dataset",
                "processing_class",
                "model_init",
            ]
        if "model_init" in names:
            index = names.index("model_init")
            model_init = args[index] if index < len(args) else None
    return model_init


def _tensor_parallel_trainer_pre(model):
    if not _is_unsloth_tensor_parallel(model):
        return False
    from .tp_native import tp_trainer_setup
    return tp_trainer_setup(model, phase = "pre")


def _unsloth_env_size(name):
    try:
        return int(os.environ.get(name, "1") or 1)
    except ValueError:
        return 1


def _unsloth_tp_skip_ref_adapter(model, trainer = "DPOTrainer"):
    """A fresh adapter equals the disabled-adapter reference: True skips TRL's "ref" adapter copy (DPOTrainer,
    KTOTrainer). Under tp a trained adapter raises (tp DTensor shards cannot seed a "ref" copy); off tp it keeps
    the copy (_unsloth_fresh_adapter_is_reference). Expert parallel keeps the copy: its expert LoRA rows are plain
    local parameters, so the copy is exact."""
    if not (_is_unsloth_tensor_parallel(model) or _unsloth_env_size("UNSLOTH_TP_SIZE") > 1):
        return _unsloth_fresh_adapter_is_reference(model, trainer)
    if any("lora_magnitude_vector" in name for name, _ in model.named_parameters()):
        # Whatever the adapter holds: apply_tensor_parallel refuses DoRA right after this.
        raise ValueError(
            f"Unsloth: tensor parallelism does not support DoRA ({trainer}, use_dora = True). Use plain LoRA "
            "(use_dora = False), or train DoRA with DDP or FSDP2 (unset UNSLOTH_TP_SIZE, or tp in UNSLOTH_PARALLEL)."
        )
    nonzero = _unsloth_adapter_departures(model)
    if nonzero:
        raise ValueError(
            f"Unsloth: {trainer} with ref_model = None on a tensor parallel PEFT model whose adapter is already "
            'trained (non-zero lora_B or a changed saved module) is not supported: TRL\'s frozen "ref" copy of the adapter cannot be built '
            f"from tensor parallel shards. Start {trainer.replace('Trainer', '')} from a fresh adapter (the base model is then the reference), "
            "pass an explicit ref_model, or unset UNSLOTH_TP_SIZE."
        )
    return True


def _unsloth_fresh_adapter_is_reference(model, trainer = "DPOTrainer"):
    """Off tp: True when the "default" adapter is still untrained (zero lora_B, no DoRA magnitudes, trainable
    tokens or changed saved modules). Its frozen "ref" copy then scores base + 0 * LoRA, which is what the
    disabled-adapter forward TRL falls back to computes, bit for bit, without the LoRA launches in every
    reference forward or the copy's memory. UNSLOTH_DPO_REF_ADAPTER_COPY=1 keeps TRL's copy."""
    if os.environ.get("UNSLOTH_DPO_REF_ADAPTER_COPY", "0") == "1":
        return False
    try:
        if "ref" in getattr(model, "peft_config", {}) or "default" not in model.peft_config:
            return False
        # ZeRO-3 partitions parameters at load: the local tensors are empty, so a trained adapter reads as zero.
        if any(hasattr(p, "ds_id") for p in model.parameters()):
            return False
        fresh = _unsloth_adapter_departures(model) == 0
    except Exception:
        return False
    if fresh:
        logger.info(
            f"Unsloth: {trainer} reference = the base model (the adapter is untrained), so TRL's frozen "
            '"ref" adapter copy is skipped. Set UNSLOTH_DPO_REF_ADAPTER_COPY=1 to keep it.'
        )
    return fresh


def _unsloth_adapter_departures(model):
    """How many places the "default" adapter departs from its zero init (agreed across ranks)."""
    nonzero, device = 0, torch.device("cpu")
    params = dict(model.named_parameters(remove_duplicate = False))
    with torch.no_grad():
        for name, param in params.items():
            local = param.to_local() if hasattr(param, "to_local") else param
            is_lora = any(
                k in name for k in ("lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B")
            )
            if (
                (name.endswith(".default") or ".default." in name)
                and param.requires_grad
                and not is_lora
                and (".modules_to_save." not in name)
            ):
                # DoRA magnitudes, trainable token rows, ...: equivalence unchecked.
                nonzero += 1
                continue
            if ".modules_to_save.default." in name:
                # A trained saved module differs from the original the disabled-adapter reference runs.
                original = params.get(
                    name.replace(".modules_to_save.default.", ".original_module.")
                )
                if original is None:
                    nonzero += 1
                    continue
                original = original.to_local() if hasattr(original, "to_local") else original
                device = local.device
                nonzero += int(not torch.equal(local, original.to(local.device)))
                continue
            # PEFT zero-inits linear lora_B but embedding lora_embedding_A.
            if not (name.endswith(".default") or ".default." in name) or not (
                "lora_B" in name or "lora_embedding_A" in name
            ):
                continue
            device = local.device
            nonzero += int(torch.count_nonzero(local).item())
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        # Every rank holds a different shard: agree, so no rank raises while another moves on.
        flag = torch.tensor([float(nonzero)], device = device)
        dist.all_reduce(flag)
        nonzero = int(flag.item())
    return nonzero


def _unsloth_tp_skip_dpo_ref_adapter(model):
    """The name trainer caches compiled before KTO was covered import."""
    return _unsloth_tp_skip_ref_adapter(model, "DPOTrainer")


def _refuse_model_parallel_export(model, method):
    """Merged / GGUF / torchao / OpenVINO / LoRA exports read every weight of the model in this process. Under
    apply_tensor_parallel each rank holds 1 / tp of the attention / MLP weights; under apply_pipeline_parallel
    the layers, embeddings and lm_head of the other stages are parameter-free placeholders. Raise on every rank
    before anything is written (no rank waits on another)."""
    if _is_unsloth_tensor_parallel(model):
        raise RuntimeError(
            f"Unsloth: `{method}` does not support a tensor parallel model (apply_tensor_parallel): each rank "
            "holds 1 / tp of the attention / MLP weights, so the export would be shard sized. Save the adapter "
            "with `save_tp_adapter(model, directory)` (on every tp rank), then in a single process load the "
            f"base model with that adapter and call `{method}` there."
        )
    if _is_unsloth_expert_parallel(model):
        raise RuntimeError(
            f"Unsloth: `{method}` does not support an expert parallel model (apply_expert_parallel): each rank "
            "holds only its own routed experts, so the export would miss the others. Save the adapter with "
            "`model.save_pretrained(directory)` or `trainer.save_model(directory)` (on every rank: the 1-GPU "
            f"adapter), then in a single process load the base model with that adapter and call `{method}` there."
        )
    if _is_unsloth_pipeline_parallel(model):
        from .pp_native import pipeline_stage_of
        from .tp_env import env_hint

        stage = pipeline_stage_of(model)
        if stage is not None and stage._kept is not None:
            from .pp_env import replica_refusal

            refusal = replica_refusal(stage, method)
            if refusal is not None:
                raise RuntimeError(refusal)
            return
        raise RuntimeError(
            f"Unsloth: `{method}` does not support a pipeline parallel model (apply_pipeline_parallel): each "
            "rank holds one stage, and the other stages' layers, embeddings and lm_head are placeholders. Save "
            "the adapter with `pp.save_adapter(directory)` (on every pp rank), then in a single process load "
            f"the base model with that adapter and call `{method}` there.{env_hint()}"
        )


def _tensor_parallel_for_inference(model):
    """for_inference on a tensor parallel model gathers a whole replica on every rank (tp_replica.py)."""
    if _drives_pipeline(model):
        return  # a rollout inside a trainer step: the stages generate together (pp_driver.py)
    if _is_unsloth_pipeline_parallel(model) and _pipeline_keeps_replica(model):
        # Every rank puts the whole model back (the other stages' CPU copies + their trained weights).
        from .pp_env import pp_for_inference
        return pp_for_inference(model)
    if _is_unsloth_tensor_parallel(model):
        from .tp_replica import tp_for_inference
        return tp_for_inference(model)
    _refuse_tensor_parallel_for_inference(model)


def _drives_pipeline(model):
    if not _is_unsloth_pipeline_parallel(model):
        return False
    from .pp_driver import driving
    return driving(model)


def _pipeline_keeps_replica(model):
    from .pp_native import pipeline_stage_of
    stage = pipeline_stage_of(model)
    return stage is not None and stage._kept is not None


def _tensor_parallel_for_training(model):
    """for_training puts the sharded parameters back after a for_inference replica."""
    if _is_unsloth_pipeline_parallel(model):
        from .pp_env import pp_for_training
        pp_for_training(model)
        return
    if _is_unsloth_tensor_parallel(model):
        from .tp_replica import tp_for_training
        tp_for_training(model)


def _refuse_tensor_parallel_for_inference(model):
    if _is_unsloth_pipeline_parallel(model):
        raise RuntimeError(
            "Unsloth: for_inference is not supported on a pipeline parallel model in v1 (each rank holds "
            "one stage); save the adapter (PipelineParallel.save_adapter) and generate on one GPU."
        )


# Real children only: PEFT's LoraModel forwards `base_model` to the backbone, skipping the loss head.
_LOSS_KWARGS_CHILDREN = ("base_model", "model") + _UNSLOTH_WRAPPED_MODULE_ATTRS


def _loss_kwargs_child(m):
    d = getattr(m, "__dict__", None) or {}
    modules = d.get("_modules") or {}
    for name in _LOSS_KWARGS_CHILDREN:
        if name in _UNSLOTH_WRAPPED_MODULE_ATTRS and not _is_training_wrapper(m):
            continue
        nxt = modules.get(name)
        if nxt is None:
            nxt = d.get(name)
        if nxt is not None and nxt is not m:
            return nxt
    if isinstance(m, torch.nn.Module) and not any(k in type(m).__name__ for k in _LOSS_HEAD_NAMES):
        return _pass_through_child(m, modules)
    return None


def _loss_kwargs_chain(model):
    seen = set()
    m = model
    for _ in range(8):
        if m is None or id(m) in seen:
            break
        seen.add(id(m))
        yield m
        m = _loss_kwargs_child(m)
    try:
        head = model.get_base_model() if hasattr(model, "get_base_model") else None
    except Exception:
        head = None
    if head is not None and id(head) not in seen:
        yield head


def _find_concrete_accepts_loss_kwargs(model):
    # First class declaring accepts_loss_kwargs in its own __mro__ dict, avoiding PEFT __getattr__ forwarding and our own shadow.
    for m in _loss_kwargs_chain(model):
        for klass in type(m).__mro__:
            if "accepts_loss_kwargs" in klass.__dict__:
                return klass.__dict__[
                    "accepts_loss_kwargs"
                ], f"{klass.__name__}.accepts_loss_kwargs"
    return None, "no explicit accepts_loss_kwargs on any wrapper level"


# Marks a value Unsloth wrote, so a later call re-decides it instead of reading it as a declaration.
_GUESSED_LOSS_KWARGS = "_unsloth_guessed_accepts_loss_kwargs"


def _loss_kwargs_levels(model):
    levels = list(_loss_kwargs_chain(model))
    try:
        head = _loss_head(model)
    except Exception:
        head = None
    if head is not None and all(head is not m for m in levels):
        levels.append(head)
    return levels


def _shadow_accepts_loss_kwargs(model, value):
    for m in _loss_kwargs_levels(model):
        d = getattr(m, "__dict__", None)
        if d is None:
            continue
        if "accepts_loss_kwargs" in d and not _is_guess(d):
            continue
        # Via __dict__: OptimizedModule forwards setattr to _orig_mod, parting the value from its marker.
        try:
            d["accepts_loss_kwargs"] = value
            d[_GUESSED_LOSS_KWARGS] = value
        except Exception:
            pass


_LOSS_HEAD_NAMES = (
    "CausalLM",
    "ForConditionalGeneration",
    "LMHead",
    "VisionText2Text",
    "EncoderDecoderModel",
    "ForSpeechToText",
)


def _training_wrapper_types():
    types_ = [torch.nn.parallel.DistributedDataParallel, torch.nn.DataParallel]
    try:
        from torch._dynamo.eval_frame import OptimizedModule
        types_.append(OptimizedModule)
    except Exception:
        pass
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel
        types_.append(FullyShardedDataParallel)
    except Exception:
        pass
    return tuple(types_)


def _is_training_wrapper(m):
    # Only real training wrappers: a user module with a child named `module` keeps its own loss.
    return isinstance(m, _training_wrapper_types())


def _loss_head(model):
    m, seen = model, set()
    while m is not None and id(m) not in seen:
        seen.add(id(m))
        if hasattr(m, "get_base_model"):
            try:
                m = m.get_base_model()
            except Exception:
                return None
            continue
        modules = getattr(m, "__dict__", {}).get("_modules") or {}
        wrapped = (
            next((modules[a] for a in _UNSLOTH_WRAPPED_MODULE_ATTRS if a in modules), None)
            if _is_training_wrapper(m)
            else None
        )
        if wrapped is not None:
            m = wrapped
            continue
        if type(m).__module__.startswith("peft."):
            m = modules.get("model")
            continue
        if any(k in type(m).__name__ for k in _LOSS_HEAD_NAMES):
            return m
        m = _pass_through_child(m, modules)
    return None


# Unwrapped forward -> the child it hands the loss count to (or None): parsed once, not every step.
_PASS_THROUGH_ATTRS = {}


def _pass_through_child(m, modules):
    try:
        forward = inspect.unwrap(type(m).forward)
    except Exception:
        return None
    try:
        attr = _PASS_THROUGH_ATTRS[forward]
    except KeyError:
        attr = _PASS_THROUGH_ATTRS[forward] = _pass_through_attr(forward)
    except TypeError:
        attr = _pass_through_attr(forward)
    return modules[attr] if attr is not None and attr in modules else None


def _pass_through_attr(forward):
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(forward)))
    except Exception:
        return None
    node = next(
        (n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), None
    )
    if node is None:
        return None
    body = [
        s for s in node.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
    ]
    if (
        len(body) != 1
        or not isinstance(body[0], ast.Return)
        or not isinstance(body[0].value, ast.Call)
    ):
        return None
    call = body[0].value
    func = call.func
    if not (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "self"
    ):
        return None
    kwarg = node.args.kwarg.arg if node.args.kwarg is not None else None
    params = {a.arg for a in node.args.args + node.args.kwonlyargs}

    def carries_count(value):
        if isinstance(value, ast.Name):
            return value.id == "num_items_in_batch" and value.id in params
        return _is_count_get(value)

    forwards_count = any(
        (
            kw.arg is None
            and kwarg is not None
            and isinstance(kw.value, ast.Name)
            and kw.value.id == kwarg
            and "num_items_in_batch" not in params
        )
        or (kw.arg == "num_items_in_batch" and carries_count(kw.value))
        for kw in call.keywords
    )
    return func.attr if forwards_count else None


def _call_forwards_count(node, call):
    """Does `call` hand on the count `node` received: its **kwargs, or its own num_items_in_batch?"""
    kwarg = node.args.kwarg.arg if node.args.kwarg is not None else None
    params = {a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs}
    return any(
        (
            kw.arg is None
            and kwarg is not None
            and isinstance(kw.value, ast.Name)
            and kw.value.id == kwarg
            and "num_items_in_batch" not in params
        )
        or (
            kw.arg == "num_items_in_batch"
            and isinstance(kw.value, ast.Name)
            and kw.value.id == "num_items_in_batch"
            and "num_items_in_batch" in params
        )
        for kw in call.keywords
    )


def _forward_function_node(forward, depth = 0):
    try:
        forward = inspect.unwrap(forward)
    except ValueError:
        return None
    func = getattr(forward, "__func__", forward)
    try:
        source = textwrap.dedent(inspect.getsource(func))
        tree = ast.parse(source)
    except Exception:
        return None
    node = next(
        (n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))),
        None,
    )
    if node is None:
        return None
    namespace = getattr(func, "__globals__", None) or {}
    body = [
        s for s in node.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
    ]
    if (
        depth < 2
        and len(body) == 1
        and isinstance(body[0], ast.Return)
        and isinstance(body[0].value, ast.Call)
        and isinstance(body[0].value.func, ast.Name)
        and body[0].value.args
        and isinstance(body[0].value.args[0], ast.Name)
        and body[0].value.args[0].id == "self"
        and _call_forwards_count(node, body[0].value)
    ):
        impl = namespace.get(body[0].value.func.id)
        if callable(impl):
            resolved = _forward_function_node(impl, depth + 1)
            if resolved is not None:
                return resolved
    return node, source, namespace


_N_ITEMS_KEYWORDS = ("num_items_in_batch", "n_items")
_FUSED_LOSS_CALLEES = (
    "unsloth_fused_lm_head_loss",
    "unsloth_fused_ce_loss",
    "fused_linear_cross_entropy",
    "fast_cross_entropy_loss",
    "unsloth_count_aware_cross_entropy",
)


def _nested_scope_ids(node):
    ids = set()
    for sub in ast.walk(node):
        if sub is not node and isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            ids.update(id(x) for x in ast.walk(sub))
    return ids


def _local_assignments(node, nested):
    plain, out = {}, {}
    for sub in ast.walk(node):
        if id(sub) in nested:
            continue
        if (
            isinstance(sub, ast.Assign)
            and len(sub.targets) == 1
            and isinstance(sub.targets[0], ast.Name)
        ):
            plain[id(sub.targets[0])] = sub.value
        elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
            plain[id(sub.target)] = sub.value
    for sub in ast.walk(node):
        if id(sub) in nested:
            continue
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
            out.setdefault(sub.id, []).append(plain.get(id(sub)))
    return out


def _is_count_get(value):
    # Any receiver: the compile cache reads the count off `__kwargs`, a locals() alias of **kwargs.
    if isinstance(value, ast.IfExp):
        return _is_count_get(value.body) and _is_count_get(value.orelse)
    return (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "get"
        and bool(value.args)
        and _is_const(value.args[0], _N_ITEMS_KEYWORDS)
    )


def _kwargs_carriers(node, assigned):
    kwarg = node.args.kwarg.arg if node.args.kwarg is not None else None
    candidates = {kwarg} if kwarg else set()

    def carried(value, carriers):
        if isinstance(value, ast.Name):
            return value.id in carriers
        if isinstance(value, ast.Dict):
            return all(
                k is None and isinstance(v, ast.Name) and v.id in carriers
                for k, v in zip(value.keys, value.values)
            ) and bool(value.keys)
        if isinstance(value, ast.Call):
            callee = _dotted_name(value.func) or ""
            if callee == "dict" and len(value.args) == 1 and not value.keywords:
                return carried(value.args[0], carriers)
            if callee.endswith(".copy") and isinstance(value.func, ast.Attribute):
                return carried(value.func.value, carriers)
        return False

    candidates |= set(assigned)
    carriers = set(candidates)
    changed = True
    while changed:
        changed = False
        for name in list(carriers):
            values = assigned.get(name, [])
            if name == kwarg:
                ok = all(v is not None and carried(v, carriers) for v in values)
            else:
                ok = bool(values) and all(v is not None and carried(v, carriers) for v in values)
            if not ok:
                carriers.discard(name)
                changed = True
    return carriers


_CARRIER_MUTATORS = ("clear", "update", "popitem", "__delitem__", "__setitem__", "setdefault")


def _known_loss_function(head):
    # A user-assigned `loss_function` may accept the keyword and still return a mean.
    try:
        fn = getattr(head, "loss_function", None)
    except Exception:
        return None
    if fn is None:
        return True
    fn = getattr(fn, "__func__", fn)
    module = getattr(fn, "__module__", "") or ""
    if module.startswith(("transformers.loss", "unsloth_zoo", "unsloth.")):
        return True
    try:
        from transformers.loss.loss_utils import LOSS_MAPPING
        if any(fn is f for f in LOSS_MAPPING.values()):
            return True
    except Exception:
        pass
    return False


def _ce_reductions(node, namespace, subst):
    """("mean" | "other") per PyTorch cross_entropy / nll_loss call in `node`, resolving a reduction
    passed as a parameter through `subst` (the caller's keyword or the parameter default)."""
    kinds = []
    for call in ast.walk(node):
        if not isinstance(call, ast.Call):
            continue
        name = _resolve_ce_callee(call.func, namespace)
        params = _CE_PARAMS.get(name)
        if params is None:
            continue
        if len(call.args) > len(params) or any(isinstance(x, ast.Starred) for x in call.args):
            kinds.append("other")
            continue
        if any(kw.arg is None for kw in call.keywords):
            kinds.append("other")
            continue
        bound = dict(zip(params, call.args))
        bound.update((kw.arg, kw.value) for kw in call.keywords)

        def value_of(v):
            if isinstance(v, ast.Name) and v.id in subst:
                return subst[v.id]
            return v

        kind = "mean"
        if "reduction" in bound and not _is_const(value_of(bound["reduction"]), ("mean",)):
            kind = "other"
        for legacy in ("size_average", "reduce"):
            if legacy in bound and not _is_const(value_of(bound[legacy]), (None, True)):
                kind = "other"
        kinds.append(kind)
    return kinds


def _resolve_callee(obj, call, namespace):
    func = call.func
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "self"
    ):
        modules = getattr(obj, "__dict__", {}).get("_modules") or {}
        child = modules.get(func.attr)
        if child is not None:
            return child, getattr(type(child), "forward", None), True
        method = getattr(type(obj), func.attr, None)
        if callable(method):
            return obj, method, True
        return None
    if isinstance(func, ast.Name):
        target = namespace.get(func.id)
        if inspect.isfunction(target):
            return obj, target, False
    return None


def _zoo_counts_fallback_branches():
    try:
        from unsloth_zoo.fused_losses import cross_entropy_loss as zoo_ce
    except Exception:
        return False
    return hasattr(zoo_ce, "unsloth_loss_count_kwargs")


def _old_zoo_fallbacks_only(head, fused_with_count, via_loss_function):
    # An older unsloth_zoo trains only the fused branch with the count; keep the answer it relied on.
    return (
        fused_with_count
        and not via_loss_function
        and not _zoo_counts_fallback_branches()
        and os.environ.get("UNSLOTH_RETURN_LOGITS", "0") != "1"
        and _known_loss_function(head)
    )


def _forward_consumes_num_items_in_batch(head):
    """Does the loss head's forward hand num_items_in_batch to its loss?

    True: every loss call gets the count. False: a micro-batch mean. None: cannot tell, mixed, or
    anything it cannot follow (never True by default).
    """
    if head is None:
        return None
    forward = getattr(head, "forward", None)
    resolved = _forward_function_node(forward) if forward is not None else None
    if resolved is None:
        return None
    verdict = _classify_loss_forward(head, *resolved, depth = 0, labels_name = "labels", subst = {})
    return None if verdict == "no_loss" else verdict


def _classify_loss_forward(head, node, source, namespace, depth, labels_name, subst):
    nested = _nested_scope_ids(node)
    assigned = _local_assignments(node, nested)
    carriers = _kwargs_carriers(node, assigned)
    params = {a.arg for a in node.args.args + node.args.kwonlyargs}

    # A carrier emptied or rewritten in place no longer proves the count reaches the loss.
    tampered = any(
        id(sub) not in nested
        and isinstance(sub, ast.Call)
        and isinstance(sub.func, ast.Attribute)
        and isinstance(sub.func.value, ast.Name)
        and sub.func.value.id in carriers
        and sub.func.attr in _CARRIER_MUTATORS
        for sub in ast.walk(node)
    )

    count_names = set()
    if "num_items_in_batch" in params and all(
        v is not None and _is_count_get(v) for v in assigned.get("num_items_in_batch", [])
    ):
        count_names.add("num_items_in_batch")
    for name, values in assigned.items():
        if name in params:
            continue
        if any(v is not None and _is_count_get(v) for v in values) and all(
            v is not None and (_is_count_get(v) or _is_const(v, (None,))) for v in values
        ):
            count_names.add(name)
    star_carries_count = "num_items_in_batch" not in params

    def is_count(value):
        return (isinstance(value, ast.Name) and value.id in count_names) or _is_count_get(value)

    # The count may only be read or re-keyed; a pop, del or comparison filters it out.
    allowed = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _is_count_get(sub):
            allowed.add(id(sub.args[0]))
        elif isinstance(sub, ast.Dict):
            for k, v in zip(sub.keys, sub.values):
                if _is_const(k, ("num_items_in_batch",)) and is_count(v):
                    allowed.add(id(k))
    tampered = tampered or any(
        isinstance(sub, ast.Constant)
        and sub.value == "num_items_in_batch"
        and id(sub) not in allowed
        for sub in ast.walk(node)
    )

    def counted_dict(value):
        return any(
            isinstance(d, ast.Dict)
            and any(
                _is_const(k, ("num_items_in_batch",)) and is_count(v)
                for k, v in zip(d.keys, d.values)
            )
            for d in ast.walk(value)
        )

    def counted_helper(value):
        if not isinstance(value, ast.Call):
            return False
        if (_dotted_name(value.func) or "").rsplit(".", 1)[-1] != "unsloth_loss_count_kwargs":
            return False
        count = value.args[1] if len(value.args) >= 2 else None
        for kw in value.keywords:
            if kw.arg == "n_items":
                count = kw.value
        return count is not None and is_count(count)

    def passes_count(call):
        starred = star_carries_count and any(
            kw.arg is None and isinstance(kw.value, ast.Name) and kw.value.id in carriers
            for kw in call.keywords
        )
        counted = any(
            (kw.arg in _N_ITEMS_KEYWORDS and is_count(kw.value))
            or (kw.arg is None and (counted_dict(kw.value) or counted_helper(kw.value)))
            for kw in call.keywords
        )
        return starred or counted

    consumes = False
    via_loss_function = False
    fused_with_count = False
    fused_without_count = False
    uncounted = False
    loss_calls = set()
    for call in ast.walk(node):
        if not isinstance(call, ast.Call):
            continue
        leaf = (_dotted_name(call.func) or "").rsplit(".", 1)[-1]
        if leaf != "loss_function" and leaf not in _FUSED_LOSS_CALLEES:
            continue
        loss_calls.add(id(call))
        if id(call) in nested:
            return None
        if passes_count(call):
            consumes = True
            via_loss_function = via_loss_function or leaf == "loss_function"
            fused_with_count = fused_with_count or leaf in _FUSED_LOSS_CALLEES
        elif leaf in _FUSED_LOSS_CALLEES:
            fused_without_count = True
        else:
            uncounted = True

    ce_kinds = _ce_reductions(node, namespace, subst)
    named_children = getattr(head, "named_children", None)
    used = [
        sub
        for name, sub in (named_children() if callable(named_children) else ())
        if isinstance(sub, (torch.nn.CrossEntropyLoss, torch.nn.NLLLoss))
        and re.search(rf"\bself\.{re.escape(name)}\s*\(", source)
    ]
    own_mean = (ce_kinds and all(k == "mean" for k in ce_kinds)) or (
        used and all(sub.reduction == "mean" for sub in used)
    )
    own_other = any(k != "mean" for k in ce_kinds) or any(sub.reduction != "mean" for sub in used)

    if consumes:
        if tampered:
            return None
        if fused_without_count or (
            uncounted and not _old_zoo_fallbacks_only(head, fused_with_count, via_loss_function)
        ):
            return None
        if ce_kinds or used:
            return None
        if via_loss_function and not _known_loss_function(head):
            return None
    elif fused_without_count:
        return False
    elif uncounted:
        return False if _known_loss_function(head) else None

    delegates = []
    for call in ast.walk(node):
        if not isinstance(call, ast.Call) or id(call) in nested or id(call) in loss_calls:
            continue
        if _resolve_ce_callee(call.func, namespace) is not None:
            continue
        func = call.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == labels_name
        ):
            continue  # labels.view(...), labels.to(...)

        def mentions(value):
            return any(isinstance(x, ast.Name) and x.id == labels_name for x in ast.walk(value))

        position = next((i for i, a in enumerate(call.args) if mentions(a)), None)
        keyword = next(
            (kw.arg for kw in call.keywords if kw.arg is not None and mentions(kw.value)),
            None,
        )
        if position is None and keyword is None:
            continue
        delegates.append((call, position, keyword))

    verdicts = []
    for call, position, keyword in delegates:
        target = _resolve_callee(head, call, namespace)
        if target is None:
            verdicts.append(None)
            continue
        callee_obj, fn, bound = target
        callee = _forward_function_node(fn) if fn is not None else None
        if callee is None:
            verdicts.append(None)
            continue
        c_node, c_source, c_namespace = callee
        c_params = [a.arg for a in c_node.args.args]
        if bound and c_params and c_params[0] == "self":
            c_params = c_params[1:]
        c_labels = (
            keyword
            if keyword is not None
            else (c_params[position] if position is not None and position < len(c_params) else None)
        )
        if c_labels is None:
            verdicts.append(None)
            continue
        c_subst = {}
        defaults = c_node.args.defaults
        for arg, default in zip(
            c_node.args.args[len(c_node.args.args) - len(defaults) :], defaults
        ):
            if isinstance(default, ast.Constant):
                c_subst[arg.arg] = default
        for arg, default in zip(c_node.args.kwonlyargs, c_node.args.kw_defaults):
            if isinstance(default, ast.Constant):
                c_subst[arg.arg] = default
        for arg, value in zip(c_params, call.args):
            c_subst.pop(arg, None)
            if isinstance(value, ast.Constant):
                c_subst[arg] = value
        for kw in call.keywords:
            if kw.arg is not None:
                c_subst.pop(kw.arg, None)
                if isinstance(kw.value, ast.Constant):
                    c_subst[kw.arg] = kw.value
        if depth >= 2:
            verdicts.append(None)
            continue
        verdict = _classify_loss_forward(
            callee_obj, c_node, c_source, c_namespace, depth + 1, c_labels, c_subst
        )
        if verdict == "no_loss":
            continue
        if verdict is True and not passes_count(call):
            verdict = False
        verdicts.append(verdict)

    # A counted direct loss beside a delegated mean (an auxiliary loss computed elsewhere) is mixed.
    if consumes:
        return None if any(v is False for v in verdicts) else True
    # A mean renormalised by a count it read is not provably a mean.
    mean_verdict = None if count_names else False
    if (
        own_mean
        and not own_other
        and all(v is not False for v in verdicts)
        and not any(v is True for v in verdicts)
    ):
        return mean_verdict
    if verdicts:
        if any(v is True for v in verdicts) and any(v is not True for v in verdicts):
            return None
        if any(v is False for v in verdicts):
            return False
        if all(v is True for v in verdicts) and not (ce_kinds or used) and not tampered:
            return True
        return None
    if own_mean and not own_other:
        return mean_verdict
    if ce_kinds or used:
        return None
    return "no_loss"


def _head_default_accepts_loss_kwargs(head):
    # What HF Trainer falls back to when nothing declares the flag: a **kwargs forward signature.
    try:
        params = inspect.signature(head.forward).parameters.values()
    except Exception:
        return None
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)


def apply_accepts_loss_kwargs_fix(model):
    # Priority: instance value > head hands the count to its loss > fused loss without it > class attr > mean-loss guess > HF default.
    declared = _instance_accepts_loss_kwargs(model)
    # Re-decide every value written by an earlier call: the forward or the wrappers may have changed.
    _clear_guessed_accepts_loss_kwargs(model)
    if declared is not None:
        _shadow_accepts_loss_kwargs(model, declared)
        return f"{declared} (instance accepts_loss_kwargs)"

    head = _loss_head(model)
    value, reason = _find_concrete_accepts_loss_kwargs(model)
    consumes = _forward_consumes_num_items_in_batch(head)
    if consumes is not None:
        # Only where Trainer would read another answer off some level (Gemma 4's stale False, ProphetNet's **kwargs mean).
        def trainer_reads(level):
            if hasattr(level, "accepts_loss_kwargs"):
                return getattr(level, "accepts_loss_kwargs")
            return _head_default_accepts_loss_kwargs(level)

        above_head = []
        for level in _loss_kwargs_levels(model):
            above_head.append(level)
            if level is head:
                break
        if head is not None and all(head is not m for m in above_head):
            above_head.append(head)
        if any(bool(trainer_reads(level)) != consumes for level in above_head):
            _shadow_accepts_loss_kwargs(model, consumes)
        if consumes:
            _record_num_items_labels(model, head)
            return f"True ({type(head).__name__}.forward passes num_items_in_batch to its loss)"
        return f"False ({type(head).__name__}.forward reduces its loss by a micro-batch mean)"
    if value is not None:
        _shadow_accepts_loss_kwargs(model, value)
        return f"{value} ({reason})"
    causal_lm = _forward_ignores_num_items_in_batch(model)
    if causal_lm is not None:
        _shadow_accepts_loss_kwargs(model, False)
        _shadow_accepts_loss_kwargs(causal_lm, False)
        return "False (forward takes **kwargs but computes its own mean loss)"
    return f"default (signature inspection, {reason})"


# unsloth gpt-oss generation_config predates <|call|> (200012) in eos; widen only generation_config, not the model
_HARMONY_TOOL_CALL_TOKEN = "<|call|>"
_HARMONY_FINGERPRINT_TOKENS = ("<|call|>", "<|channel|>", "<|return|>")


def _harmony_tool_call_token_id(tokenizer):
    if tokenizer is None:
        return None
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if not callable(convert):
        return None
    unknown = getattr(tokenizer, "unk_token_id", None)
    seen = {}
    for token in _HARMONY_FINGERPRINT_TOKENS:
        try:
            token_id = convert(token)
        except Exception:
            return None
        if not isinstance(token_id, int) or token_id < 0 or token_id == unknown:
            return None
        seen[token] = token_id
    if len(set(seen.values())) != len(_HARMONY_FINGERPRINT_TOKENS):
        return None
    return seen[_HARMONY_TOOL_CALL_TOKEN]


def patch_harmony_tool_call_eos(model, tokenizer):
    if model is None:
        return model
    generation_config = getattr(model, "generation_config", None)
    if generation_config is None:
        return model
    call_id = _harmony_tool_call_token_id(tokenizer)
    if call_id is None:
        return model

    current = getattr(generation_config, "eos_token_id", None)
    if current is None:
        # <|call|> as the only terminator would drop <|return|>; only widen an existing set.
        return model
    elif isinstance(current, bool):
        return model
    elif isinstance(current, int):
        eos_ids = [current]
    elif isinstance(current, (list, tuple)):
        # Decline, never raise: this runs inside from_pretrained.
        eos_ids = []
        for token_id in current:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                return model
            eos_ids.append(token_id)
    else:
        return model
    if call_id in eos_ids:
        return model
    if not eos_ids:
        # Same as None: nothing to widen.
        return model

    # Remote-code configs may have a read-only or validating eos_token_id.
    try:
        generation_config.eos_token_id = eos_ids + [call_id]
    except Exception as error:
        logger.warning(
            f"Unsloth: Could not add `{_HARMONY_TOOL_CALL_TOKEN}` to the generation stop "
            f"tokens ({error}). Tool calls may not stop on their own terminator. Pass "
            "`eos_token_id` to `generate` to work around it."
        )
        return model
    logger.warning(
        f"Unsloth: Added `{_HARMONY_TOOL_CALL_TOKEN}` (id {call_id}) to the generation stop "
        "tokens. Harmony ends a tool call with it, and without it generation runs past a "
        "finished tool call into plain-text harmony markup."
    )
    return model


# Widen the generation config vLLM re-applies per request; vLLM internals move, so look up defensively, never raise
_VLLM_GENERATION_CONFIG_FIELD_PATHS = (
    ("llm_engine", "input_processor"),
    ("input_processor",),
    ("llm_engine", "processor"),
    ("processor",),
)
# vLLM rejects larger stop sets when min_tokens > 0.
_VLLM_MAX_STOP_TOKEN_IDS = 128


def _vllm_generation_config_fields(engine):
    for path in _VLLM_GENERATION_CONFIG_FIELD_PATHS:
        holder = engine
        for attribute in path:
            holder = getattr(holder, attribute, None)
            if holder is None:
                break
        else:
            fields = getattr(holder, "generation_config_fields", None)
            if isinstance(fields, dict):
                return fields
    return None


def patch_harmony_tool_call_eos_vllm(model, tokenizer):
    engine = getattr(model, "vllm_engine", None)
    if engine is None:
        return model
    try:
        call_id = _harmony_tool_call_token_id(tokenizer)
        if call_id is None:
            return model
        fields = _vllm_generation_config_fields(engine)
        if fields is None:
            logger.warning(
                f"Unsloth: Could not reach the vLLM stop-token set, so `{_HARMONY_TOOL_CALL_TOKEN}` "
                "was not added to it. Tool calls under `fast_inference = True` may not stop on "
                "their own terminator. Pass `stop_token_ids` to work around it."
            )
            return model

        current = fields.get("eos_token_id", None)
        if isinstance(current, bool):
            return model
        elif isinstance(current, int):
            eos_ids = [current]
        elif isinstance(current, (list, tuple)):
            eos_ids = []
            for token_id in current:
                if isinstance(token_id, bool) or not isinstance(token_id, int):
                    return model
                eos_ids.append(token_id)
        elif current is None:
            # Safe to seed, unlike HF: vLLM tracks the primary eos separately off the tokenizer.
            eos_ids = []
        else:
            return model

        if call_id in eos_ids:
            return model
        if len(eos_ids) + 1 > _VLLM_MAX_STOP_TOKEN_IDS:
            return model

        fields["eos_token_id"] = eos_ids + [call_id]
        logger.warning(
            f"Unsloth: Added `{_HARMONY_TOOL_CALL_TOKEN}` (id {call_id}) to the vLLM stop "
            "tokens. Harmony ends a tool call with it, and without it generation runs past a "
            "finished tool call into plain-text harmony markup."
        )
    except Exception as error:
        logger.warning(
            f"Unsloth: Could not add `{_HARMONY_TOOL_CALL_TOKEN}` to the vLLM stop tokens "
            f"({error}). Tool calls under `fast_inference = True` may not stop on their own "
            "terminator."
        )
    return model


def _is_guess(d):
    # Still the value Unsloth wrote; an assignment made since (e.g. by the user) is a declaration.
    return _GUESSED_LOSS_KWARGS in d and d.get("accepts_loss_kwargs") == d[_GUESSED_LOSS_KWARGS]


def _clear_guessed_accepts_loss_kwargs(model):
    for m in _loss_kwargs_levels(model):
        d = getattr(m, "__dict__", None)
        if d is None:
            continue
        if _is_guess(d):
            d.pop("accepts_loss_kwargs", None)
        d.pop(_GUESSED_LOSS_KWARGS, None)
        d.pop(_NUM_ITEMS_LABELS, None)


_NUM_ITEMS_LABELS = "_unsloth_num_items_labels"


def _record_num_items_labels(model, head):
    if getattr(head, "_unsloth_counts_unshifted_labels", False) is True:
        value = "unshifted"
    elif getattr(getattr(head, "config", None), "is_encoder_decoder", False):
        return
    else:
        value = "shifted"
    for m in _loss_kwargs_levels(model):
        d = getattr(m, "__dict__", None)
        if d is not None:
            d[_NUM_ITEMS_LABELS] = value


def _num_items_labels(model):
    for m in _loss_kwargs_levels(model):
        value = (getattr(m, "__dict__", None) or {}).get(_NUM_ITEMS_LABELS)
        if value is not None:
            return value
    return None


def _instance_accepts_loss_kwargs(model):
    for m in _loss_kwargs_chain(model):
        d = getattr(m, "__dict__", None) or {}
        value = None if _is_guess(d) else d.get("accepts_loss_kwargs", None)
        if value is not None:
            return value
    return None


_CE_PARAMS = {
    "CrossEntropyLoss": (
        "weight",
        "size_average",
        "ignore_index",
        "reduce",
        "reduction",
        "label_smoothing",
    ),
    "cross_entropy": (
        "input",
        "target",
        "weight",
        "size_average",
        "ignore_index",
        "reduce",
        "reduction",
        "label_smoothing",
    ),
    "NLLLoss": ("weight", "size_average", "ignore_index", "reduce", "reduction"),
    "nll_loss": (
        "input",
        "target",
        "weight",
        "size_average",
        "ignore_index",
        "reduce",
        "reduction",
    ),
}


def _dotted_name(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _is_const(node, allowed):
    return isinstance(node, ast.Constant) and node.value in allowed


def _ce_calls_all_mean(source, namespace = None):
    all_mean, found = _scan_ce_calls(
        source, _DEFAULT_CE_NAMESPACE if namespace is None else namespace
    )
    # A mention in a comment or docstring is not a call.
    return all_mean and found


_TORCH_CE = {
    "CrossEntropyLoss": torch.nn.CrossEntropyLoss,
    "cross_entropy": torch.nn.functional.cross_entropy,
    "NLLLoss": torch.nn.NLLLoss,
    "nll_loss": torch.nn.functional.nll_loss,
}


# The usual imports, for callers that have source but no module to resolve it in.
_DEFAULT_CE_NAMESPACE = {
    "torch": torch,
    "nn": torch.nn,
    "F": torch.nn.functional,
    "functional": torch.nn.functional,
    **_TORCH_CE,
}


def _resolve_ce_callee(func, namespace):
    dotted = _dotted_name(func)
    if dotted is None or not namespace:
        return None
    head, *rest = dotted.split(".")
    obj = namespace.get(head)
    for attr in rest:
        obj = getattr(obj, attr, None)
    for name, target in _TORCH_CE.items():
        if obj is target:
            return name
    return None


def _scan_ce_calls(source, namespace = None):
    # Returns (every call is a mean, at least one seen); a sum or none reduction is the model's own objective
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return False, False
    found = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        # Only callees the forward's module binds to the PyTorch op; a model's own helper may reduce however it likes.
        name = _resolve_ce_callee(node.func, namespace)
        params = _CE_PARAMS.get(name)
        if params is None:
            continue
        if len(node.args) > len(params) or any(isinstance(x, ast.Starred) for x in node.args):
            return False, found
        if any(kw.arg is None for kw in node.keywords):
            return False, found
        bound = dict(zip(params, node.args))
        bound.update((kw.arg, kw.value) for kw in node.keywords)
        if "reduction" in bound and not _is_const(bound["reduction"], ("mean",)):
            return False, found
        for legacy in ("size_average", "reduce"):
            if legacy in bound and not _is_const(bound[legacy], (None, True)):
                return False, found
        found = True
    return True, found


def _forward_ignores_num_items_in_batch(model):
    # HF treats **kwargs as consuming num_items_in_batch and skips 1/GA; remote code (NemotronH) keeps **kwargs for generate yet returns a CrossEntropyLoss mean, so loss + grads come out GA x too large.
    m = _loss_head(model)
    if m is None:
        return None
    # The instance forward is what Trainer inspects and calls (accelerate hooks and loaders replace it).
    forward = getattr(m, "forward", None)
    try:
        forward = inspect.unwrap(forward) if forward is not None else None
    except ValueError:
        return None
    try:
        params = inspect.signature(forward).parameters.values()
    except Exception:
        return None
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return None
    resolved = _forward_function_node(forward)
    if resolved is None:
        return None
    _, source, namespace = resolved
    if "num_items_in_batch" in source or "loss_function" in source:
        return None
    used = [
        sub
        for name, sub in m.named_children()
        if isinstance(sub, torch.nn.CrossEntropyLoss)
        and re.search(rf"\bself\.{re.escape(name)}\s*\(", source)
    ]
    if any(sub.reduction != "mean" for sub in used):
        return None
    all_mean, found = _scan_ce_calls(source, namespace)
    if not all_mean or not (found or used):
        return None
    return m


def patch_tokenizer(model, tokenizer):
    model, tokenizer = _patch_tokenizer(model, tokenizer)
    if model is not None:
        model.config.update({"unsloth_version": __version__})
        # FastLlamaModel / FastBaseModel called directly never reach loader.py's return marks.
        _mark_unsloth_model(model)
    model = patch_harmony_tool_call_eos(model, tokenizer)
    model = patch_harmony_tool_call_eos_vllm(model, tokenizer)
    return model, tokenizer


def patch_fast_lora():
    import peft.tuners.lora.bnb
    from ..kernels.fast_lora import fast_lora_forward
    peft.tuners.lora.bnb.Linear4bit.forward = fast_lora_forward


# Model types whose norms the compiler's check upcast to float32. The check runs only on a modeling file's first compile, so a later load of the same family replays it from here.
_HIGH_PRECISION_LAYERNORM_MODEL_TYPES = set()


def _start_layernorm_check():
    # The compiler ORs its check into the inherited value, so clear it to see this type's own answer.
    prior = os.environ.get("UNSLOTH_HIGH_PRECISION_LAYERNORM")
    os.environ["UNSLOTH_HIGH_PRECISION_LAYERNORM"] = "0"
    return prior


def _finish_layernorm_check(model_type, prior):
    detected = os.environ.get("UNSLOTH_HIGH_PRECISION_LAYERNORM", "0") == "1"
    if detected:
        _HIGH_PRECISION_LAYERNORM_MODEL_TYPES.add(model_type)
    if detected or prior == "1" or model_type in _HIGH_PRECISION_LAYERNORM_MODEL_TYPES:
        os.environ["UNSLOTH_HIGH_PRECISION_LAYERNORM"] = "1"
    elif prior is None:
        os.environ.pop("UNSLOTH_HIGH_PRECISION_LAYERNORM", None)
    else:
        os.environ["UNSLOTH_HIGH_PRECISION_LAYERNORM"] = prior


def unsloth_compile_transformers(
    dtype,
    model_name,
    model_types,
    token = None,
    revision = None,
    trust_remote_code = False,
    sdpa_dynamic_mask = True,
    sdpa_bool_masks = True,
    sdpa_gqa_replace = True,
    sdpa_dynamic_compile = True,
    compile_attention = True,
    disable_causal_masks = True,
    compile_torch_modules = True,
    compile_custom_modules = True,
    compile_function_calls = True,
    fuse_lm_head = True,
    gradient_checkpointing = True,
    manual_replacements = True,
    fast_lora_forwards = True,
    fast_residual_stream = True,
    accurate_accumulation = True,
    epilogue_fusion = True,
    max_autotune = False,
    shape_padding = True,
    cudagraphs = False,
    debug = False,
    fullgraph = True,
    import_from_cache = False,
    disable = False,
    return_logits = False,
    unsloth_force_compile = False,
):
    # Again here, not only at import: a dotenv or config loader can set UNSLOTH_FORCE_CUSTOM_DTYPE after this package was imported, and the compiler reaches the older zoo reader that evals the dtype field. Idempotent.
    from ._custom_dtype import neutralize_inherited_custom_dtype

    neutralize_inherited_custom_dtype()
    if Version(torch_version) < Version("2.4.0"):
        print(
            "="
            * 30
            + "Unsloth: Unfortunately Unsloth vision and other newer optimized models need Torch 2.4 or later.\n"
            f"You have Torch version {torch_version}. Please upgrade your Torch version by visiting https://pytorch.org/\n"
            "For now your models will not get optimized, but will still work for now!"
        )
        return model_types, False
    if trust_remote_code and unsloth_force_compile == False:
        print(
            "Unsloth: We can't trace models if `trust_remote_code = True`, "
            "so turning off some optimizations!"
        )
        return model_types, False
    model_types = list(dict().fromkeys(model_types).keys())
    if disable:
        return model_types, False

    supports_sdpa = [True]

    # Restore the kernels GRPO's tree wrappers replaced: the compiler reads these modules' functions as their source.
    import sys

    rl = sys.modules.get(__name__.rsplit(".", 1)[0] + ".rl")
    release = getattr(rl, "release_tree_namespace_patches", None)
    if callable(release):
        release()

    # Run patches BEFORE the compiler so class replacements (GptOssTopKRouter, GptOssExperts) are in place before it caches references to them.
    _run_temporary_patches("pre_compile")

    for model_type in model_types:
        prior_high_precision = _start_layernorm_check()
        _unsloth_compile_transformers(
            model_type,
            sdpa_dynamic_mask = sdpa_dynamic_mask,
            sdpa_bool_masks = sdpa_bool_masks,
            sdpa_gqa_replace = sdpa_gqa_replace,
            sdpa_dynamic_compile = sdpa_dynamic_compile,
            compile_attention = compile_attention,
            disable_causal_masks = disable_causal_masks,
            compile_torch_modules = compile_torch_modules,
            compile_custom_modules = compile_custom_modules,
            compile_function_calls = compile_function_calls,
            fuse_lm_head = fuse_lm_head,
            gradient_checkpointing = gradient_checkpointing,
            manual_replacements = manual_replacements,
            fast_lora_forwards = fast_lora_forwards,
            fast_residual_stream = fast_residual_stream,
            accurate_accumulation = accurate_accumulation,
            epilogue_fusion = epilogue_fusion,
            max_autotune = max_autotune,
            shape_padding = shape_padding,
            cudagraphs = cudagraphs,
            debug = debug,
            fullgraph = fullgraph,
            import_from_cache = import_from_cache,
            disable = disable,
            return_logits = return_logits,
            supports_sdpa = supports_sdpa,
        )
        _finish_layernorm_check(model_type, prior_high_precision)
    _run_temporary_patches("post_compile")
    # Before the model's first fla launch (zoo's compile above imports fla).
    patch_fla_rocm_autotune()
    return model_types, supports_sdpa[0]


LOGITS_ERROR_STRING = (
    "Unsloth: Logits are empty from 2024.11 onwards. To get raw logits again, please "
    'set the environment variable `UNSLOTH_RETURN_LOGITS` to `"1" BEFORE starting to train ie before `trainer.train()`. For example:\n'
    "```\nimport os\n"
    "os.environ['UNSLOTH_RETURN_LOGITS'] = '1'\n"
    "trainer.train()\n```\n"
    "No need to restart your console - just add `os.environ['UNSLOTH_RETURN_LOGITS'] = '1'` before trainer.train() and re-run the cell!"
)


def raise_logits_error(*args, **kwargs):
    raise NotImplementedError(LOGITS_ERROR_STRING)


def return_none(*args, **kwargs):
    return None


class EmptyLogits:
    def __init__(self):
        return

    def raise_getattr_error(self, attr):
        if attr == "to":
            return return_none
        # A catch-all __getattr__ made FSDP2 treat the sentinel as a dataclass.
        if len(attr) > 4 and attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {attr!r}")
        return raise_logits_error

    __getitem__ = raise_logits_error
    __getattr__ = raise_getattr_error

    def __repr__(self):
        return LOGITS_ERROR_STRING

    def __str__(self):
        return LOGITS_ERROR_STRING

    def __reduce__(self):
        # Stateless pickling so gather_object works on the sentinel, and gathered copies compare equal in accelerate debug mode.
        return (type(self), ())

    def __eq__(self, other):
        return type(other).__name__ == "EmptyLogits"

    __hash__ = object.__hash__


EMPTY_LOGITS = EmptyLogits()
functions = dir(torch.Tensor)
for j, function in enumerate(functions):
    if function.startswith("__") and function.endswith("__"):
        exec(f"def raise_{j}(*args, **kwargs): print('{function}')", globals(), locals())
        try:
            exec(f"EMPTY_LOGITS.{function} = raise_{j}", globals(), locals())
        except:
            continue
# The loop above stomps pickle hooks with stubs returning None, breaking gather_object on EMPTY_LOGITS in distributed runs; restore default pickling.
for function in ("__reduce__", "__reduce_ex__", "__getstate__", "__setstate__"):
    try:
        delattr(EMPTY_LOGITS, function)
    except Exception:
        pass


_INIT_LORA_WEIGHTS = (
    "gaussian",
    "eva",
    "olora",
    "pissa",
    "corda",
    "loftq",
    "orthogonal",
    "lora_ga",
    "mica",
)
# Inits that rewrite the base weight to W - scaling * B @ A (save_pretrained_merged must not use the original W).
RESIDUAL_INIT_LORA_WEIGHTS = ("pissa", "olora", "corda", "loftq", "lora_ga")


def _has_quantized_linears(
    model,
    routed_ok,
    bnb_ok = False,
):
    for module in model.modules():
        routed = type(module).__name__ == "_UnslothNVFP4Linear" or getattr(
            module, "_unsloth_compressed_tensors_fp8", False
        )
        if routed:
            if not routed_ok:
                return True
            continue
        # No dense .weight: GPTQ / AWQ (qweight), HQQ (W_q), packed MXFP4 / INT4 (weight_packed).
        if any(hasattr(module, name) for name in ("qweight", "qzeros", "W_q", "weight_packed")):
            return True
        if not isinstance(module, torch.nn.Linear):
            continue
        weight = getattr(module, "weight", None)
        # FSDP-QLoRA packs Params4bit into a float quant_storage, so the dtype alone looks dense.
        if type(weight).__name__ in ("Params4bit", "Int8Params") or hasattr(weight, "quant_state"):
            if bnb_ok:
                continue
            return True
        if isinstance(weight, torch.Tensor) and weight.dtype not in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ):
            return True
    return False


def validate_init_target_parameters(init_lora_weights, target_parameters):
    # PEFT's ParamWrapper reads a .weight fused experts lack and refuses MiCA, failing mid get_peft_model.
    if not target_parameters or not isinstance(init_lora_weights, str):
        return
    if init_lora_weights.split("_niter_")[0] in (
        "pissa",
        "olora",
        "orthogonal",
        "corda",
        "loftq",
        "lora_ga",
        "mica",
    ):
        raise ValueError(
            f"Unsloth: `init_lora_weights = {init_lora_weights!r}` cannot initialize fused MoE expert "
            f"parameters ({target_parameters}).\n"
            "Pass `target_parameters = []` to apply it to the other layers only, or use another init."
        )


def reject_alora(model, requested = None):
    # Unsloth's LoRA forwards never apply aLoRA's invocation offsets, so the adapter would fire on every token (#2471).
    configs = (getattr(model, "peft_config", None) or {}).values()
    if requested is not None or any(
        getattr(c, "alora_invocation_tokens", None) is not None for c in configs
    ):
        raise NotImplementedError(
            "Unsloth: Activated LoRA (`alora_invocation_tokens`) is not supported yet. "
            "Unsloth would apply the adapter to every token, not only after the invocation tokens.\n"
            "Use plain `transformers` + `peft` for aLoRA, or drop `alora_invocation_tokens` for a normal LoRA."
        )


def validate_init_lora_weights(
    init_lora_weights,
    model,
    r = None,
):
    if type(init_lora_weights) is bool:
        return
    name = init_lora_weights if isinstance(init_lora_weights, str) else None
    if name is not None and name.startswith("pissa_niter_"):
        if not name[len("pissa_niter_") :].isdigit():
            raise ValueError(
                f"Unsloth: `init_lora_weights = {name!r}` must be `pissa_niter_<non-negative int>`."
            )
        name = "pissa"
    if name not in _INIT_LORA_WEIGHTS:
        raise ValueError(
            "Unsloth: `init_lora_weights` must be True, False, `pissa_niter_<int>` or one of "
            f"{list(_INIT_LORA_WEIGHTS)}, got {init_lora_weights!r}."
        )
    import peft
    from peft.tuners.lora import LoraLayer

    def _require(supported, version):
        if not supported:
            raise RuntimeError(
                f"Unsloth: Your PEFT version of {peft.__version__} does not support "
                f"`init_lora_weights = {init_lora_weights!r}`.\n"
                f"Please install PEFT {version} or higher: `pip install --upgrade peft`"
            )

    if name == "mica":
        try:
            from peft.tuners.lora.variants import MiCALinearVariant
        except ImportError:
            _require(False, "0.20.0")
    elif name == "lora_ga":
        _require(hasattr(LoraLayer, "lora_ga_init"), "0.19.0")

    # PEFT's olora handles bitsandbytes only; loader_utils densifies routed NVFP4 / FP8 for all but MiCA.
    base = name.split("_niter_")[0] if name is not None else None
    if base in (
        "pissa",
        "olora",
        "corda",
        "loftq",
        "lora_ga",
        "mica",
        "orthogonal",
    ) and _has_quantized_linears(model, routed_ok = base != "mica", bnb_ok = base == "olora"):
        raise ValueError(
            f"Unsloth: `init_lora_weights = {init_lora_weights!r}` needs float32/float16/bfloat16 base weights, "
            "yet your model is quantized.\n"
            "Reload your model with `load_in_4bit = False` and `load_in_8bit = False`."
        )
    if name == "orthogonal" and r is not None and r % 2 != 0:
        raise ValueError(
            f"Unsloth: `init_lora_weights = 'orthogonal'` needs an even rank, got r = {r}."
        )
    if name in ("corda", "lora_ga"):
        attr = "eigens" if name == "corda" else "_peft_loraga_grad"
        if not any(hasattr(module, attr) for module in model.modules()):
            preprocess = (
                "peft.tuners.lora.corda.preprocess_corda"
                if name == "corda"
                else "peft.preprocess_loraga"
            )
            # lora_ga silently falls back to the default init without it.
            raise ValueError(
                f"Unsloth: `init_lora_weights = {name!r}` needs `{preprocess}(model, lora_config, ...)` "
                "to be run on the model before `get_peft_model`."
            )
    if name == "eva":
        logger.warning_once(
            "Unsloth: `init_lora_weights = 'eva'` only zeroes lora_B. Call "
            "`peft.initialize_lora_eva_weights(model, dataloader)` after `get_peft_model` to run EVA."
        )


def _lora_factors(module):
    """(adapter, A holder, A attr, B holder, B attr): Linear / Conv keep factors as `.weight` of lora_A / lora_B
    modules, Embedding as entries of the lora_embedding_A / lora_embedding_B ParameterDicts."""
    lora_A = getattr(module, "lora_A", None)
    if isinstance(lora_A, torch.nn.ModuleDict):
        for k in lora_A:
            yield k, lora_A[k], "weight", module.lora_B[k], "weight"
    lora_embedding_A = getattr(module, "lora_embedding_A", None)
    if isinstance(lora_embedding_A, torch.nn.ParameterDict):
        for k in lora_embedding_A:
            yield k, lora_embedding_A, k, module.lora_embedding_B, k


def snapshot_residual_lora_init(model, init_lora_weights):
    if not isinstance(init_lora_weights, str):
        return
    if init_lora_weights.split("_niter_")[0] not in RESIDUAL_INIT_LORA_WEIGHTS:
        return
    # The scale the base rewrite used: LoftQ fits B0 @ A0 to W - Q unscaled, the others subtract s * B0 @ A0.
    unscaled = init_lora_weights == "loftq"
    seen = False
    for module in model.modules():
        initial = {
            k: (
                getattr(a, a_name).detach().clone(),
                getattr(b, b_name).detach().clone(),
                1.0 if unscaled else module.scaling[k],
            )
            for k, a, a_name, b, b_name in _lora_factors(module)
        }
        if initial:
            module._unsloth_initial_lora = initial
            seen = True
    if seen:
        from ._initial_lora_reference import mark_snapshot
        mark_snapshot()
    if init_lora_weights in CONVERT_ON_SAVE_LORA_WEIGHTS:
        save_lora_relative_to_original_base(model)


# PEFT cannot rebuild these residual bases when it loads an adapter (LoRA-GA needs the training gradients and
# silently falls back to a random init), so a native adapter reloads onto the wrong base.
CONVERT_ON_SAVE_LORA_WEIGHTS = ("lora_ga",)


_RESIDUAL_LOAD = threading.local()
_RESIDUAL_LOAD_HOOK = {"lock": threading.Lock(), "users": 0, "original": None}


@contextlib.contextmanager
def snapshot_residual_lora_load(config):
    """Wrap PeftModel.from_pretrained: PEFT re-runs a residual init there, then overwrites its factors with the saved
    weights. Snapshot them in between, or a merged save adds the adapter to the original, unrewritten weight."""
    init = getattr(config, "init_lora_weights", None)
    # LoRA-GA cannot be re-run at load time: its adapters are saved relative to the original base instead.
    if (
        not isinstance(init, str)
        or init.split("_niter_")[0] not in RESIDUAL_INIT_LORA_WEIGHTS
        or init in CONVERT_ON_SAVE_LORA_WEIGHTS
    ):
        yield
        return
    from peft import PeftModel

    hook = _RESIDUAL_LOAD_HOOK
    with hook["lock"]:
        if hook["users"] == 0:
            original = hook["original"] = PeftModel.load_adapter

            @functools.wraps(original)
            def load_adapter(model, *args, **kwargs):
                # Only this thread's from_pretrained, and only its first load: later ones bring trained factors.
                pending = getattr(_RESIDUAL_LOAD, "init", None)
                if pending is not None:
                    _RESIDUAL_LOAD.init = None
                    snapshot_residual_lora_init(model, pending)
                return original(model, *args, **kwargs)

            PeftModel.load_adapter = load_adapter
        hook["users"] += 1
    _RESIDUAL_LOAD.init = init
    try:
        yield
    finally:
        _RESIDUAL_LOAD.init = None
        with hook["lock"]:
            hook["users"] -= 1
            if hook["users"] == 0:
                PeftModel.load_adapter = hook["original"]


def _configured_scaling(model, module, k):
    # What a reload computes from the saved r and alpha; the live scale moves with set_scale / scale_layer.
    r, alpha = module.r[k], module.lora_alpha[k]
    return alpha / (math.sqrt(r) if getattr(model.peft_config.get(k), "use_rslora", False) else r)


def _residual_lora_rows(model, adapters):
    from transformers.pytorch_utils import Conv1D
    for name, module in model.named_modules():
        initial = getattr(module, "_unsloth_initial_lora", None)
        if not initial or not isinstance(getattr(module, "lora_A", None), torch.nn.ModuleDict):
            continue
        # LoRA-GA only rewrites Linear / Conv1D bases; embeddings and convolutions keep PEFT's default init.
        if not isinstance(module.get_base_layer(), (torch.nn.Linear, Conv1D)):
            continue
        for k in initial:
            if k in adapters and k in module.lora_A:
                yield module, k, name


def _unconverted_patterns(model, converted, adapter):
    import re
    from peft.tuners.lora import LoraLayer

    ranks, alphas = {}, {}
    for name, module in model.named_modules():
        if id(module) in converted or not isinstance(module, LoraLayer):
            continue
        if adapter not in getattr(module, "r", {}):
            continue
        key = re.escape(name.removeprefix("base_model.model."))
        ranks[key] = module.r[adapter]
        alphas[key] = module.lora_alpha[adapter]
    return ranks, alphas


def _convertible_adapters(model, selected):
    names = set()
    for k in selected:
        config = model.peft_config.get(k)
        if config is None or getattr(config, "use_dora", False):
            continue
        if config.use_rslora and (config.rank_pattern or config.alpha_pattern):
            continue  # PEFT refuses this conversion too
        names.add(k)
    return names


def save_lora_relative_to_original_base(model):
    """Saves (and pushes) write PEFT's `path_initial_model_for_weight_conversion` form: a plain rank-2r LoRA on the
    original base, `c * [B * s / c, -B0 * s0 / c] @ [A; A0]` with c the configured scale, which doubling r and alpha
    keeps, s the live one and s0 the initial one (1 for LoftQ), loadable anywhere.
    `load_adapter` into this live model, as Trainer resume and load_best_model_at_end do, slices it back to rank r."""
    import inspect
    import json
    import os

    # On the model: patch_saving_functions later rebinds save_pretrained around this wrapper.
    if getattr(model, "_unsloth_residual_save", False):
        return
    original_save = model.save_pretrained
    original_load = model.load_adapter
    save_signature = inspect.signature(original_save)

    def _converted_state_dict(rows, state_dict):
        state_dict = dict(model.state_dict() if state_dict is None else state_dict)
        for module, k, name in rows:
            key_A, key_B = f"{name}.lora_A.{k}.weight", f"{name}.lora_B.{k}.weight"
            A0, B0, scaling0 = module._unsloth_initial_lora[k]
            configured = _configured_scaling(model, module, k)
            if key_A not in state_dict or key_B not in state_dict or not scaling0 or not configured:
                return None
            A, B = state_dict[key_A].detach(), state_dict[key_B].detach()
            state_dict[key_A] = torch.cat([A, A0.to(A)], 0)
            state_dict[key_B] = torch.cat(
                [B * (module.scaling[k] / configured), -B0.to(B) * (scaling0 / configured)], 1
            )
        return state_dict

    @functools.wraps(original_save)
    def save_pretrained(save_directory, *args, **kwargs):
        bound = save_signature.bind_partial(save_directory, *args, **kwargs).arguments
        if bound.get("path_initial_model_for_weight_conversion") is not None:
            return original_save(save_directory, *args, **kwargs)
        extra = bound.get("kwargs", {})
        selected = bound.get("selected_adapters")
        adapters = _convertible_adapters(
            model, list(model.peft_config) if selected is None else selected
        )
        rows = list(_residual_lora_rows(model, adapters))
        state_dict = _converted_state_dict(rows, extra.get("state_dict")) if rows else None
        if state_dict is None:
            return original_save(save_directory, *args, **kwargs)
        out = original_save(save_directory, *args, **{**kwargs, "state_dict": state_dict})
        if bound.get("is_main_process", True):
            for k in {k for _, k, _ in rows}:
                folder = save_directory if k == "default" else os.path.join(save_directory, k)
                path = os.path.join(folder, "adapter_config.json")
                with open(path, encoding = "utf-8") as f:
                    config = json.load(f)
                # Same rewrite as PEFT's save_pretrained(path_initial_model_for_weight_conversion = ...).
                config["init_lora_weights"] = True
                config["r"] *= 2
                config["lora_alpha"] *= 2**0.5 if config.get("use_rslora") else 2
                kept = _unconverted_patterns(model, {id(m) for m, j, _ in rows if j == k}, k)
                for pattern, pinned in zip(("rank_pattern", "alpha_pattern"), kept):
                    doubled = {key: 2 * v for key, v in (config.get(pattern) or {}).items()}
                    if pinned or doubled:
                        config[pattern] = {**pinned, **doubled}
                config.pop("lora_ga_config", None)
                with open(path, "w", encoding = "utf-8") as f:
                    # No sort_keys: PEFT matches patterns first-come, and the exact pins go first.
                    json.dump(config, f, indent = 2)
        return out

    @functools.wraps(original_load)
    def load_adapter(
        model_id,
        adapter_name = None,
        *args,
        **kwargs,
    ):
        native = None
        if adapter_name in model.peft_config and isinstance(model_id, (str, os.PathLike)):
            folder = os.path.join(os.fspath(model_id), kwargs.get("subfolder") or "")
            if os.path.isdir(folder):
                native = _native_from_converted(model, adapter_name, folder)
        if native is None:
            return original_load(model_id, adapter_name, *args, **kwargs)
        import shutil
        import tempfile
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmp:
            save_file(
                native, os.path.join(tmp, "adapter_model.safetensors"), metadata = {"format": "pt"}
            )
            shutil.copy(os.path.join(folder, "adapter_config.json"), tmp)
            kwargs.pop("subfolder", None)
            return original_load(tmp, adapter_name, *args, **kwargs)

    model._unsloth_residual_save = True
    model.save_pretrained = save_pretrained
    model.load_adapter = load_adapter


@contextlib.contextmanager
def lora_saved_relative_to_original_base(model):
    """For an export that applies the adapter without PEFT re-running its init, such as a GGUF LoRA: inside,
    `model.save_pretrained` writes the plain LoRA on the original base. Yields False if nothing needs converting."""
    # A LoRA-GA model saves in that form already.
    if getattr(model, "_unsloth_residual_save", False) or not any(
        getattr(module, "_unsloth_initial_lora", None) for module in model.modules()
    ):
        yield False
        return
    wrapped = ("save_pretrained", "load_adapter", "_unsloth_residual_save")
    before = {name: vars(model)[name] for name in wrapped if name in vars(model)}
    save_lora_relative_to_original_base(model)
    try:
        yield True
    finally:
        for name in wrapped:
            delattr(model, name)
        for name, value in before.items():
            setattr(model, name, value)


@torch.no_grad()
def _native_from_converted(model, adapter_name, folder):
    """Rank-r weights of a converted adapter for the live residual model, or None if `folder` is not one.
    A differing snapshot (a fresh run re-initialized) has its base re-based onto the saved A0 / B0."""
    import os

    if not any(
        os.path.isfile(os.path.join(folder, n))
        for n in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        return None
    rows = list(_residual_lora_rows(model, {adapter_name}))
    if not rows:
        return None
    from peft.utils import load_peft_weights

    weights = load_peft_weights(folder, device = "cpu")
    plan = []
    for module, k, name in rows:
        key_A, key_B = f"{name}.lora_A.weight", f"{name}.lora_B.weight"
        A, B = weights.get(key_A), weights.get(key_B)
        r = module.lora_A[k].weight.shape[0]
        if A is None or B is None or A.shape[0] != 2 * r or B.shape[1] != 2 * r:
            return None
        plan.append((module, k, key_A, key_B, r))
    for module, k, key_A, key_B, r in plan:
        A, B = weights[key_A], weights[key_B]
        A0_live, B0_live, scaling0 = module._unsloth_initial_lora[k]
        configured = _configured_scaling(model, module, k)
        A0, B0 = A[r:].to(A0_live), (-B[:, r:] * (configured / scaling0)).to(B0_live)
        weights[key_A] = A[:r].contiguous()
        weights[key_B] = (B[:, :r] * (configured / module.scaling[k])).contiguous()
        if not (torch.equal(A0, A0_live) and torch.equal(B0, B0_live)):
            base = module.get_base_layer().weight
            delta = scaling0 * (B0_live.float() @ A0_live.float() - B0.float() @ A0.float())
            if getattr(module, "fan_in_fan_out", False):
                delta = delta.T
            # In place on the parameter (no_grad), not through .data: the version bump invalidates
            # anything keyed on it, such as the QAT fake quantized weight cache.
            base.add_(delta.to(base))
            module._unsloth_initial_lora[k] = (A0.clone(), B0.clone(), scaling0)
    return weights


@contextlib.contextmanager
def lora_relative_to_original_base(model):
    # Merge reads the original W: s0 * (B * s / s0 @ A - B0 @ A0), written as s0 * [B * s / s0 - B0, B0] @ [A; A - A0].
    # PEFT's [B * s / s0, -B0] @ [A; A0] is the same product, but its two halves only cancel to the GEMM's rounding,
    # which differs by CPU / BLAS kernel: an untrained export then moved near-zero weights by an ulp on some hosts.
    # Both factor differences are exactly zero before training, so this form returns the checkpoint bit for bit.
    swapped = []
    try:
        for module in model.modules():
            initial = getattr(module, "_unsloth_initial_lora", None)
            if not initial:
                continue
            for k, a, a_name, b, b_name in list(_lora_factors(module)):
                if k not in initial:
                    continue
                A0, B0, scaling0 = initial[k]
                if not scaling0:
                    continue  # lora_alpha = 0: the base rewrite was a no-op
                A, B = getattr(a, a_name), getattr(b, b_name)
                swapped.append((module, k, module.scaling[k], a, a_name, A, b, b_name, B))
                # At least float32: a bf16 / fp16 A - A0 or B - B0 rounds the trained difference itself.
                # A0 / B0 go through the adapter's dtype first, so a cast after the snapshot still cancels.
                work = torch.promote_types(torch.promote_types(A.dtype, B.dtype), torch.float32)
                A_w, A0_w = A.detach().to(work), A0.to(A).to(work)
                B_w, B0_w = B.detach().to(work), B0.to(B).to(work)
                B_new = B_w * (module.scaling[k] / scaling0)
                module.scaling[k] = scaling0
                setattr(
                    a,
                    a_name,
                    torch.nn.Parameter(torch.cat([A_w, A_w - A0_w], 0), requires_grad = False),
                )
                setattr(
                    b,
                    b_name,
                    torch.nn.Parameter(torch.cat([B_new - B0_w, B0_w], 1), requires_grad = False),
                )
        yield
    finally:
        for module, k, scaling, a, a_name, A, b, b_name, B in swapped:
            module.scaling[k] = scaling
            setattr(a, a_name, A)
            setattr(b, b_name, B)


def freeze_peft_variant_weights(model):
    # prepare_model_for_training re-enables every lora_A/lora_B; PEFT variants such as MiCA freeze lora_B.
    for module in model.modules():
        if getattr(module, "frozen_peft_weight_names", None):
            module._freeze_non_trainable_peft_weights()


def validate_loftq_config(
    loftq_config,
    lora_dropout,
    bias,
    init_lora_weights,
    model,
    r = None,
):
    from peft import LoraConfig

    if loftq_config is None:
        loftq_config = {}

    signature = str(inspect.signature(LoraConfig))
    SUPPORTS_LOFTQ = "loftq_config" in signature

    from ..kernels.fast_lora import FUSED_LORA_DROPOUT

    if lora_dropout != 0 and not FUSED_LORA_DROPOUT:
        logger.warning_once(
            f"Unsloth: Dropout = 0 is supported for fast patching. You are using dropout = {lora_dropout}.\n"
            f"Unsloth will patch all other layers, except LoRA matrices, causing a performance hit."
        )

    if bias != "none":
        logger.warning_once(f"Unsloth: bias = {bias} also trains the base layers' existing biases.")

    validate_init_lora_weights(init_lora_weights, model, r)

    if init_lora_weights == "loftq":
        if not SUPPORTS_LOFTQ:
            import peft
            raise RuntimeError(
                f"Unsloth: Your PEFT version of {peft.__version__} does not support LoftQ init.\n"
                "Please install PEFT 0.7.2 or higher.\n"
                "You can also install from source: `pip install git+https://github.com/huggingface/peft.git"
            )

        if loftq_config == {}:
            from peft import LoftQConfig
            logger.warning_once(
                "Unsloth: init_lora_weights = `loftq` is set, but `loftq_config` is None.\n"
                "We shall use `loftq_config = LoftQConfig(loftq_bits = 4, loftq_iter = 1)`."
            )
            loftq_config = LoftQConfig(loftq_bits = 4, loftq_iter = 1)

    return loftq_config


def fast_inference_setup(model_name, model_config):
    fast_inference = True
    if not is_vLLM_available():
        logger.warning_once("Unsloth: vLLM is not installed! Will use Unsloth inference!")
        fast_inference = False
    from unsloth_zoo.vllm_utils import (
        patch_vllm,
        vllm_dynamic_quant_supported,
    )

    patch_vllm()
    if model_name.endswith("unsloth-bnb-4bit"):
        if not vllm_dynamic_quant_supported(model_name, model_config):
            logger.warning_once(
                f"Unsloth: Switching from Unsloth dynamic quant to normal quant since\n"
                f"we do not yet support fast inference for {model_name}"
            )
            model_name = _vllm_plain_bnb_or_16bit(model_name)
    return fast_inference, model_name


def _vllm_plain_bnb_or_16bit(model_name):
    """`-unsloth-bnb-4bit` -> `-bnb-4bit` when that repo is published, else the 16-bit original (quantized on load)."""
    from .mapper import FLOAT_TO_INT_MAPPER, INT_TO_FLOAT_MAPPER

    plain = model_name[: -len("unsloth-bnb-4bit")] + "bnb-4bit"
    lower = model_name.lower()
    key = lower if lower in INT_TO_FLOAT_MAPPER else FLOAT_TO_INT_MAPPER.get(lower)
    if key is None or (FLOAT_TO_INT_MAPPER.get(plain.lower()) or "").lower() == key.lower():
        return plain
    return INT_TO_FLOAT_MAPPER.get(key) or plain


def save_lora_adapter(model, save_directory, *args, **kwargs):
    """`save_pretrained` over the adapter, cast to the embedding dtype. PEFT's own selection decides what an adapter contains, so it is handed the whole state dict and only the adapter tensors are cast: filtering down to `.lora_A.`/`.lora_B.` first, as the Zoo helper does, makes PEFT raise `KeyError` looking up `modules_to_save.<adapter>.weight`, and a DoRA run loses its `lora_magnitude_vector` the same way. Both are reachable without vLLM, since `get_peft_model` adds `embed_tokens` and `lm_head` to `modules_to_save` once new tokens are trained. Non-adapter entries pass through by reference."""
    from .compressed_tensors_int4 import adapter_only_state_dict

    def write():
        dtype = model.get_input_embeddings().weight.dtype
        with adapter_only_state_dict():
            kwargs["state_dict"] = {
                key: (value.to(dtype) if "lora_" in key else value)
                for key, value in model.state_dict().items()
            }
        return model.save_pretrained(save_directory, *args, **kwargs)

    if _is_unsloth_pipeline_parallel(model):
        # Each stage holds only its own layers' LoRA: a local state_dict would make every stage write its part
        # into the same directory. Gather every stage's adapter and write the 1-GPU adapter from rank 0
        # (collective), as save_pretrained does on a pipeline parallel model.
        from .pp_env import pp_save_adapter
        return pp_save_adapter(model, (save_directory, *args), kwargs, cast_lora = True)
    if _is_unsloth_tensor_parallel(model):
        # A state_dict built here would hold the sharded DTensors (safetensors cannot read their storage) and
        # bypass the tensor parallel save: build it on rank 0 from the gathered adapter instead.
        from .tp_replica import collective_applies, tp_collective
        if collective_applies(model):
            return tp_collective(model, "save_lora", write, "adapters")
        return model.save_pretrained(save_directory, *args, **kwargs)
    if _is_unsloth_expert_parallel(model):
        # Each rank holds only its own experts' LoRA: a local state_dict would make every rank write its slice
        # into the same directory. Gather the expert tensors onto global rank 0 (every rank enters) and write
        # the 1-GPU adapter there, as trainer.save_model does.
        import torch.distributed as dist

        from .ep_native import ep_full_adapter_state_dict
        from .tp_native import _agree_write

        with adapter_only_state_dict():
            full = ep_full_adapter_state_dict(model, dst = 0)

        def ep_write():
            if dist.get_rank() != 0:
                return None
            dtype = model.get_input_embeddings().weight.dtype
            kwargs["state_dict"] = {
                key: (value.to(dtype) if "lora_" in key else value) for key, value in full.items()
            }
            return model.save_pretrained(save_directory, *args, **kwargs)

        return _agree_write(ep_write)
    # By class name (fully_shard subclasses each unit from FSDPModule): an unsharded model imports nothing here.
    if any(c.__name__ == "FSDPModule" for m in model.modules() for c in type(m).__mro__):
        from .fsdp2_save import fsdp2_gather_active, fsdp2_units
        sharded = not fsdp2_gather_active() and bool(fsdp2_units(model))
    else:
        sharded = False
    if sharded:
        # FSDP2 shards: a local state_dict holds DTensors and the save_pretrained decorator passes a given
        # state_dict through, so every rank would write its shards. Gather the adapter (and the frozen weights
        # PEFT still writes) onto rank 0, which writes; every rank enters and learns whether the write failed.
        from ..save import _fsdp2_peft_saved_frozen
        from .fsdp2_save import fsdp2_gathered

        include = _fsdp2_peft_saved_frozen(model, kwargs)
        with fsdp2_gathered(model, trainable_only = True, include = include) as writer:
            if writer is False:
                return None
            return write()
    return write()


def patch_peft_fast_inference(model):
    vllm_engine = getattr(model.model, "vllm_engine", None)
    if vllm_engine is not None:
        model.vllm_engine = model.model.vllm_engine
        model.fast_generate = model.model.fast_generate
        model.fast_generate_batches = model.model.fast_generate_batches

        # load_lora copies into vLLM's own adapter tensors, so it needs an engine; with one, the Zoo helper stays, since vLLM reads the adapter back through its own loader.
        from unsloth_zoo.vllm_utils import load_lora

        model.load_lora = functools.partial(load_lora, model)

        # An engine keeps the Zoo helper it has always had: vLLM reads the saved adapter back through its own LoRA loader, so what that file may carry is its call.
        if not hasattr(model, "save_lora"):
            try:
                from unsloth_zoo.vllm_utils import save_lora
            except Exception:
                save_lora = None
            if save_lora is not None:
                model.save_lora = functools.partial(save_lora, model)

    # Without an engine there was no save_lora at all, and it needs none (it is save_pretrained over the adapter): gating it on the engine gave fast_inference = False GRPO runs an AttributeError. Set only when absent.
    if not hasattr(model, "save_lora"):
        model.save_lora = functools.partial(save_lora_adapter, model)


def error_out_no_vllm(*args, **kwargs):
    raise NotImplementedError(
        "Unsloth: vLLM is not yet supported for fast inference for this model! Please use `.generate` instead"
    )


try:
    from torchao.core.config import AOBaseConfig
    try:
        from torchao.quantization import Int4WeightOnlyConfig
    except:
        print("Unsloth: TorchAO changed `torchao.quantization.Int4WeightOnlyConfig`")
        Int4WeightOnlyConfig = None
except:
    AOBaseConfig = None
    Int4WeightOnlyConfig = None


@dataclass
class TorchAOConfig:
    qat_scheme: Optional[str] = "int4"

    base_config_and_filter_fns: List[
        Tuple["AOBaseConfig", Optional[Callable[[torch.nn.Module, str], bool]]]
    ] = field(
        default_factory = lambda: [
            (
                Int4WeightOnlyConfig(group_size = 128),
                lambda m, _: isinstance(m, torch.nn.Linear)
                and getattr(m, "in_features", 0) >= 128
                and m.in_features % 128 == 0,
            ),
        ]
    )

    prequantization_transform: Optional[Callable[[torch.nn.Module], None]] = None


def _untie_config_embeddings(config) -> bool:
    if config is None:
        return False
    thinker = getattr(config, "thinker_config", None)
    seen = set()
    untied = False
    for cfg in (
        config,
        getattr(config, "text_config", None),
        thinker,
        getattr(thinker, "text_config", None),
    ):
        if cfg is None or id(cfg) in seen:
            continue
        seen.add(id(cfg))
        if getattr(cfg, "tie_word_embeddings", False):
            cfg.tie_word_embeddings = False
            untied = True
    return untied


def _untie_input_output_embeddings(model: torch.nn.Module) -> None:
    """Untie input/output embeddings in a HuggingFace model, in-place, so they can be quantized differently."""

    _untie_config_embeddings(getattr(model, "config", None))

    in_emb = model.get_input_embeddings()
    out_proj = model.get_output_embeddings() or getattr(model, "lm_head", None)
    if out_proj is None:
        raise AttributeError("Couldn't locate output projection (lm_head).")

    assert (
        out_proj.weight.shape == in_emb.weight.shape
    ), f"Shape mismatch: out_proj {out_proj.weight.shape} vs in_emb {in_emb.weight.shape}"

    # Clone only if actually tied (shared storage), then prevent automatic re-tying and verify no shared storage remains.
    if out_proj.weight.data_ptr() == in_emb.weight.data_ptr():
        with torch.no_grad():
            W = in_emb.weight.detach().clone()
        # Same trainability as the embedding, so a LoRA model keeps the head frozen.
        out_proj.weight = torch.nn.Parameter(W, requires_grad = in_emb.weight.requires_grad)

    def _no_tie(self):
        return

    model.tie_weights = _no_tie.__get__(model, model.__class__)

    assert out_proj.weight.data_ptr() != in_emb.weight.data_ptr(), "Embeddings still tied!"


def _embedding_subclasses(model: torch.nn.Module) -> Dict[str, torch.nn.Module]:
    """Embeddings QAT must restore after torchao's swap: nn.Embedding subclasses with their own forward
    (Gemma3TextScaledWordEmbedding scales by embed_scale), and plain embeddings carrying an Accelerate hook."""
    try:
        from torchao.quantization.qat.embedding import FakeQuantizedEmbedding
    except ImportError:
        return {}
    return {
        fqn: module
        for fqn, module in model.named_modules()
        if isinstance(module, torch.nn.Embedding)
        and not isinstance(module, FakeQuantizedEmbedding)
        and (type(module) is not torch.nn.Embedding or hasattr(module, "_hf_hook"))
    }


def _copy_embedding_subclass_state(dst: torch.nn.Module, src: torch.nn.Module) -> None:
    """Copy the parameters, submodules, buffers and plain attributes an Embedding subclass adds (e.g.
    Gemma3's embed_scale, T5Gemma2's eoi_embedding) onto dst, then move src's Accelerate hook.
    The instance `forward` is never copied: the only one QAT admits is Accelerate's wrapper, which is bound to src
    and is re-created on dst by _move_dispatch_hook (see _qat_embedding_unsupported)."""
    for name, param in src._parameters.items():
        if name not in dst._parameters:
            dst.register_parameter(name, param)
    for name, module in src._modules.items():
        # weight_fake_quantizer is FakeQuantizedEmbedding's own; a converted plain embedding must not carry it.
        if name not in dst._modules and name != "weight_fake_quantizer":
            dst.add_module(name, module)
    for name, buffer in src._buffers.items():
        if name not in dst._buffers:
            dst.register_buffer(
                name, buffer, persistent = name not in src._non_persistent_buffers_set
            )
    for name, value in vars(src).items():
        if (
            name.startswith("_")
            or name == "forward"
            or name in vars(dst)
            or isinstance(value, torch.nn.Module)
        ):
            continue
        setattr(dst, name, value)
    _move_dispatch_hook(dst, src)


def _call_with_fake_quantized_weight(module: torch.nn.Module, fn, *args, **kwargs):
    """Run fn with module.weight swapped for its fake quantized value, so a class forward that reads self.weight
    directly (unsloth_zoo's float32 Gemma forward) trains against the quantized weight.
    Re-entrant via a flag, not the weight's type: FSDP1 / functional_call install plain tensors that still need quantizing."""
    fake_quantizer = getattr(module, "weight_fake_quantizer", None)
    if fake_quantizer is None or vars(module).get("_unsloth_weight_fake_quantized", False):
        return fn(*args, **kwargs)
    from torch.nn.utils.stateless import _reparametrize_module

    weight = module.weight
    fake_quantized = fake_quantizer(weight)
    module._unsloth_weight_fake_quantized = True
    try:
        if "weight" in vars(module):
            # FSDP1's view in the instance dict shadows the registered Parameter; swap the view itself.
            vars(module)["weight"] = fake_quantized
            try:
                return fn(*args, **kwargs)
            finally:
                vars(module)["weight"] = weight
        with _reparametrize_module(module, {"weight": fake_quantized}):
            return fn(*args, **kwargs)
    finally:
        del module._unsloth_weight_fake_quantized


def _is_accelerate_forward(module: torch.nn.Module, forward) -> bool:
    """Accelerate's add_hook_to_module wrapper: a partial of new_forward over module, the hooked forward in _old_forward."""
    return (
        isinstance(forward, functools.partial)
        and bool(forward.args)
        and forward.args[0] is module
        and "_old_forward" in vars(module)
    )


def _is_class_forward(module: torch.nn.Module, forward) -> bool:
    import types
    return (
        isinstance(forward, types.MethodType)
        and forward.__self__ is module
        and forward.__func__ is getattr(type(module).forward, "__func__", type(module).forward)
    )


def _is_require_grads_hook(hook) -> bool:
    """transformers' enable_input_require_grads hook (make_inputs_require_grads, handles kept on the model) or
    PEFT's fallback (make_inputs_require_grad, no handle kept). Both are re-registered after the QAT swap."""
    return getattr(hook, "__name__", None) in (
        "make_inputs_require_grads",
        "make_inputs_require_grad",
    )


def _unowned_require_grads_hooks(originals: Dict[str, torch.nn.Module]):
    """PEFT's make_inputs_require_grad hooks per embedding: nobody holds their handle, so they can be re-registered."""
    return {
        fqn: [
            h
            for h in module._forward_hooks.values()
            if getattr(h, "__name__", None) == "make_inputs_require_grad"
        ]
        for fqn, module in originals.items()
    }


def _reregister_unowned_require_grads_hooks(
    model: torch.nn.Module, originals, hooks_by_fqn
) -> None:
    for fqn, hooks in hooks_by_fqn.items():
        if not hooks:
            continue
        try:
            module = model.get_submodule(fqn)
        except AttributeError:
            continue
        if module is originals[fqn]:
            continue  # not swapped: its hooks are still there
        for hook in hooks:
            module.register_forward_hook(hook)


def _require_grads_owners(model: torch.nn.Module):
    return [
        m
        for m in model.modules()
        if getattr(m, "_require_grads_hooks", None) or hasattr(m, "_require_grads_hook")
    ]


def _reinstall_input_require_grads(owners) -> None:
    """Re-run enable_input_require_grads on the models that had it, so the hook lands on the QAT embedding
    and the owner's handles point at it (disable first: no duplicate on an embedding QAT left alone)."""
    for owner in owners:
        try:
            owner.disable_input_require_grads()
            owner.enable_input_require_grads()
        except Exception as exc:
            warnings.warn(
                f"Unsloth: could not re-enable input require grads after QAT ({type(exc).__name__}: {exc}).",
                RuntimeWarning,
                stacklevel = 3,
            )


def _flat_accelerate_hooks(hook):
    """The hooks inside an Accelerate _hf_hook: itself, or a SequentialHook's children (nested ones flattened)."""
    if hook is None:
        return []
    children = getattr(hook, "hooks", None)
    if type(hook).__name__ == "SequentialHook" and children is not None:
        return [h for child in children for h in _flat_accelerate_hooks(child)]
    return [hook]


def _offload_hook(module: torch.nn.Module):
    """The offloading AlignDevicesHook on module, also inside a SequentialHook, else None."""
    hooks = [
        h
        for h in _flat_accelerate_hooks(getattr(module, "_hf_hook", None))
        if getattr(h, "offload", False)
    ]
    return hooks[0] if hooks else None


def _qat_embedding_unsupported(module: torch.nn.Module):
    """Why QAT cannot swap this embedding without losing behaviour, else None. Supported: no instance forward, or
    only Accelerate's wrapper over the class forward, with at most one AlignDevicesHook (also in a SequentialHook)
    and no forward pre / post hooks. Anything else would have to be rebound onto the replacement, so it is not."""
    if len(module._forward_pre_hooks) or any(
        not _is_require_grads_hook(hook) for hook in module._forward_hooks.values()
    ):
        return "it has forward hooks"
    forward = vars(module).get("forward")
    if forward is not None:
        if not _is_accelerate_forward(module, forward):
            return "it has an instance-level forward override"
        if not _is_class_forward(module, vars(module)["_old_forward"]):
            return "Accelerate's hook wraps an instance-level forward override"
    hooks = _flat_accelerate_hooks(getattr(module, "_hf_hook", None))
    align = [h for h in hooks if type(h).__name__ == "AlignDevicesHook"]
    if len(align) > 1:
        return f"it has {len(align)} AlignDevicesHooks"
    offloading = [h for h in hooks if getattr(h, "offload", False)]
    if offloading and type(offloading[0]).__name__ != "AlignDevicesHook":
        return f"its offload hook is a {type(offloading[0]).__name__}, not an AlignDevicesHook"
    return None


class _SkipExcludedEmbeddings:
    """A QAT filter that leaves embeddings marked _unsloth_qat_excluded out (prepare, convert and save alike)."""

    def __init__(self, filter_fn):
        self.filter_fn = filter_fn

    def __call__(self, module, fqn):
        return not getattr(module, "_unsloth_qat_excluded", False) and self.filter_fn(module, fqn)


def _exclude_unsupported_qat_embeddings(model: torch.nn.Module, torchao_config) -> None:
    """Leave out of QAT, with one warning, each selected embedding _qat_embedding_unsupported rejects."""
    configs = torchao_config.base_config_and_filter_fns
    filters = [f for _, f in configs if f is not None]
    if not filters:
        return  # a None filter selects Linears only
    excluded = []
    for fqn, module in model.named_modules():
        if not isinstance(module, torch.nn.Embedding) or not any(f(module, fqn) for f in filters):
            continue
        reason = _qat_embedding_unsupported(module)
        if reason is not None:
            module._unsloth_qat_excluded = True
            excluded.append(f"{fqn} ({reason})")
    if not excluded:
        return
    torchao_config.base_config_and_filter_fns = [
        (
            c,
            f
            if f is None or isinstance(f, _SkipExcludedEmbeddings)
            else _SkipExcludedEmbeddings(f),
        )
        for c, f in configs
    ]
    warnings.warn(
        "Unsloth: QAT leaves these embeddings in full precision (they are trained and saved unquantized), "
        "since swapping them would drop behaviour QAT cannot carry over: " + ", ".join(excluded),
        stacklevel = 3,
    )


def _materialize_offloaded_fake_quantized_embeddings(model: torch.nn.Module) -> None:
    """QAT convert / strip read embedding weights directly, not through forward: give an offloaded fake quantized
    embedding its real weight on the CPU (where offload keeps it; the execution GPU may not fit it) and drop the
    offload hook, so conversion sees real data."""
    for module in list(model.modules()):
        hook = _offload_hook(module)
        if not (
            isinstance(module, torch.nn.Embedding)
            and hasattr(module, "weight_fake_quantizer")
            and hook is not None
            and getattr(hook, "weights_map", None) is not None
        ):
            continue
        from accelerate.hooks import remove_hook_from_module
        from accelerate.utils import set_module_tensor_to_device

        weights_map = hook.weights_map
        values = {n: weights_map[n] for n, _ in module.named_parameters(recurse = False)}
        # offload_buffers = True keeps buffers (Gemma's embed_scale) in weights_map too, meta on the module.
        buffers = {}
        for name, buffer in module.named_buffers(recurse = False):
            if name in weights_map:
                buffers[name] = weights_map[name]
            elif buffer.device.type == "meta":
                raise RuntimeError(
                    f"Unsloth: cannot convert the offloaded embedding: its buffer {name!r} is on the meta "
                    "device and its offload hook's weights_map has no value for it."
                )
        remove_hook_from_module(module)  # the whole chain, a SequentialHook included
        for name, value in values.items():
            set_module_tensor_to_device(module, name, "cpu", value = value)
        # Keep the module on one device: offloaded buffers come from weights_map, the rest sat on the GPU.
        for name, buffer in list(module.named_buffers(recurse = False)):
            if name in buffers:
                set_module_tensor_to_device(module, name, "cpu", value = buffers[name])
            elif buffer.device.type != "cpu":
                set_module_tensor_to_device(module, name, "cpu")


def _offload_hook_problem(module: torch.nn.Module):
    """Why an Accelerate offload hook on module cannot be moved onto its fake quantized replacement, else None."""
    hook = _offload_hook(module)
    if hook is None:
        return None
    if type(hook).__name__ != "AlignDevicesHook":
        return f"its offload hook is a {type(hook).__name__}, not an AlignDevicesHook"
    if getattr(hook, "weights_map", None) is None:
        return "its offload hook has no weights_map"
    if getattr(hook, "place_submodules", False):
        return "its offload hook also places submodules"
    missing = [n for n, _ in module.named_parameters(recurse = False) if n not in hook.weights_map]
    if missing:
        return f"its offload weights_map has no {missing}"
    return None


def _check_offloaded_embeddings(
    originals: Dict[str, torch.nn.Module], base_config_and_filter_fns
) -> None:
    """Refuse, before QAT replaces anything, an offloaded embedding selected for QAT whose real weight could not
    follow it. A filter of None selects Linears only, so it never selects an embedding."""
    filters = [f for _, f in base_config_and_filter_fns if f is not None]
    for fqn, module in originals.items():
        if not any(f(module, fqn) for f in filters):
            continue
        problem = _offload_hook_problem(module)
        if problem is not None:
            raise RuntimeError(
                f"Unsloth: QAT cannot fake quantize the CPU / disk offloaded embedding {fqn!r}: {problem}. "
                "Load the model without offloading the embedding (e.g. device_map = 'auto' with enough GPU "
                "memory, or keep the embedding on a GPU in device_map)."
            )


def _move_dispatch_hook(dst: torch.nn.Module, src: torch.nn.Module) -> None:
    """Re-attach src's Accelerate hook (an AlignDevicesHook, or a SequentialHook holding one) to dst, so a split
    model still aligns devices at dst's own forward. An offload hook moves too: its weights_map holds the real
    weight, which the hook loads onto dst (meta between calls) before dst's forward fake quantizes it."""
    hook = getattr(src, "_hf_hook", None)
    if hook is None or hasattr(dst, "_hf_hook"):
        return
    offload_hook = _offload_hook(src)
    if offload_hook is not None:
        problem = _offload_hook_problem(src)
        if problem is not None:
            raise RuntimeError(
                f"Unsloth: cannot move the offload hook onto the fake quantized embedding: {problem}."
            )
        # init_hook re-reads devices from dst, already meta; keep src's so detaching still restores the weight.
        original_devices = dict(getattr(offload_hook, "original_devices", {}) or {})
    try:
        from accelerate.hooks import add_hook_to_module
        add_hook_to_module(dst, hook)
        if offload_hook is not None and original_devices:
            offload_hook.original_devices = original_devices
    except Exception as exc:
        if offload_hook is not None:
            raise RuntimeError(
                "Unsloth: could not move the offload hook onto the fake quantized embedding "
                f"({type(exc).__name__}: {exc})."
            ) from exc
        warnings.warn(
            f"Unsloth: could not re-attach a dispatch hook to the fake quantized embedding "
            f"({type(exc).__name__}: {exc}).",
            RuntimeWarning,
            stacklevel = 3,
        )


class _PlainEmbeddingLookup(torch.nn.Embedding):
    """Sits between an Embedding subclass and FakeQuantizedEmbedding: super().forward() is a plain lookup of the
    (already fake quantized) weight."""

    forward = torch.nn.Embedding.forward


_FAKE_QUANTIZED_EMBEDDING_CLASSES = {}


def _fake_quantized_embedding_class(original_cls):
    """FakeQuantizedEmbedding that keeps original_cls.forward, run on the fake quantized weight."""
    from torchao.quantization.qat.embedding import FakeQuantizedEmbedding

    cls = _FAKE_QUANTIZED_EMBEDDING_CLASSES.get(original_cls)
    if cls is not None:
        return cls

    def to_embedding(self):
        # QATConfig(step = "convert") swaps back to a plain nn.Embedding; restore the subclass and its scale.
        embedding = FakeQuantizedEmbedding.to_embedding(self)
        embedding.__class__ = original_cls
        _copy_embedding_subclass_state(embedding, self)
        return embedding

    def __reduce_ex__(self, protocol):
        # Pickle by the original class, so a fresh process (torch.load, spawn workers) rebuilds this one.
        return (_rebuild_fake_quantized_embedding, (original_cls,), self.__getstate__())

    def forward(self, *args, **kwargs):
        # Fake quantize the weight the original forward reads, whether it calls super().forward() (transformers'
        # Gemma3) or F.embedding(self.weight) directly (unsloth_zoo's float32 Gemma3 / Gemma4 patch).
        return _call_with_fake_quantized_weight(self, original_cls.forward, self, *args, **kwargs)

    name = "_FakeQuantized_" + re.sub(
        r"\W", "_", f"{original_cls.__module__}.{original_cls.__qualname__}"
    )
    cls = type(
        name,
        (original_cls, _PlainEmbeddingLookup, FakeQuantizedEmbedding),
        {
            "forward": forward,
            "to_embedding": to_embedding,
            "__reduce_ex__": __reduce_ex__,
            "__module__": __name__,
            "__qualname__": name,
        },
    )
    _FAKE_QUANTIZED_EMBEDDING_CLASSES[original_cls] = cls
    return cls


def _rebuild_fake_quantized_embedding(original_cls):
    cls = _fake_quantized_embedding_class(original_cls)
    return cls.__new__(cls)


def _restore_fake_quantized_embedding_subclasses(
    model: torch.nn.Module, originals: Dict[str, torch.nn.Module]
) -> None:
    """QAT prepare swaps in a plain FakeQuantizedEmbedding, dropping e.g. Gemma3's embed_scale; restore it."""
    if not originals:
        return
    from torchao.quantization.qat.embedding import FakeQuantizedEmbedding

    for fqn, original in originals.items():
        try:
            module = model.get_submodule(fqn)
        except AttributeError:
            continue
        if type(module) is not FakeQuantizedEmbedding:
            continue
        if type(original) is torch.nn.Embedding:
            _move_dispatch_hook(
                module, original
            )  # torchao's own class already fake quantizes the lookup
            continue
        module.__class__ = _fake_quantized_embedding_class(type(original))
        _copy_embedding_subclass_state(module, original)


def _filter_fn_to_fqns(
    model: torch.nn.Module, filter_fn: Callable[[torch.nn.Module, str], bool]
) -> Iterator[str]:
    """Yield fully qualified names of modules matching a filter function (m, fqn) -> bool."""
    for fqn, module in model.named_modules():
        if filter_fn(module, fqn):
            yield fqn


def _unquantized_filter(filter_fn):
    from torchao.quantization.quant_api import _is_linear
    from torchao.utils import TorchAOBaseTensor

    filter_fn = filter_fn or _is_linear

    def _filter(module, fqn):
        if not filter_fn(module, fqn):
            return False
        weight = getattr(module, "weight", None)
        return isinstance(weight, torch.Tensor) and not isinstance(weight, TorchAOBaseTensor)

    return _filter


def _strip_torchao_fake_quantization(model):
    """Swap fake-quantized modules back to plain ones, weights untouched (QATConfig(step = "convert") without a base config)."""
    from torchao.quantization import quantize_
    from torchao.quantization.qat import QATConfig

    _materialize_offloaded_fake_quantized_embeddings(model)
    # torchao's NVFP4 / MX QAT linears fake-quantize inside forward() and carry no weight_fake_quantizer.
    try:
        from torchao.prototype import qat as prototype_qat
    except Exception:
        prototype_qat = None
    forward_fake_quant = tuple(
        cls
        for cls in (
            getattr(prototype_qat, "NVFP4FakeQuantizedLinear", None),
            getattr(prototype_qat, "MXFakeQuantizedLinear", None),
        )
        if isinstance(cls, type)
    )
    quantize_(
        model,
        QATConfig(step = "convert"),
        filter_fn = lambda m, _: hasattr(m, "weight_fake_quantizer")
        or isinstance(m, forward_fake_quant),
    )


def _peft_merged_module_name(fqn):
    """A PEFT module name as the merged 16-bit checkpoint names it, or None for adapter-only modules."""
    parts = fqn.split(".")
    if parts[:2] == ["base_model", "model"]:
        parts = parts[2:]
    # Adapter weights are merged into their base layer; a modules_to_save copy is saved under its wrapper's name.
    if any(p.startswith("lora_") or p == "original_module" for p in parts):
        return None
    if "modules_to_save" in parts:
        i = parts.index("modules_to_save")
        parts = parts[:i] + parts[i + 2 :]
    return ".".join(p for p in parts if p != "base_layer")


def _peft_untied_lm_head(model):
    """(merged checkpoint key, weight) of the lm_head when QAT untied it from the embedding, else None."""
    config = getattr(model, "_torchao_config", None)
    if getattr(config, "prequantization_transform", None) is not _untie_input_output_embeddings:
        return None
    lm_head = model.get_output_embeddings()
    names = [_peft_merged_module_name(n) for n, m in model.named_modules() if m is lm_head]
    if not names or not names[0]:
        return None
    return names[0] + ".weight", lm_head.weight


def _merged_torchao_config_for_peft_qat(model):
    """TorchAoConfig for the merged 16-bit reload of a QAT LoRA model, naming modules as the reload does (PEFT wrappers removed)."""
    from transformers import TorchAoConfig
    from torchao.quantization import ModuleFqnToConfig
    from torchao.quantization.quant_api import _is_linear

    from ._qat_lora_merged import export_matched_config

    _merged_name = _peft_merged_module_name

    configs = [
        (export_matched_config(model, base_config), _guard_grouped_filter(model, filter_fn))
        for base_config, filter_fn in model._torchao_config.base_config_and_filter_fns
    ]
    if len(configs) == 1:
        # Plain config + skip list, not FqnToConfig: transformers 5 applies a module entry to its bias too.
        base_config, filter_fn = configs[0]
        filter_fn = filter_fn or _is_linear
        skip = [
            name
            for fqn, module in model.named_modules()
            if isinstance(module, (torch.nn.Linear, torch.nn.Embedding))
            and (name := _merged_name(fqn))
            and not filter_fn(module, fqn)
        ]
        return TorchAoConfig(quant_type = base_config, modules_to_not_convert = skip)

    embeddings = set()
    for getter in ("get_input_embeddings", "get_output_embeddings"):
        try:
            embedding = getattr(model, getter)()
        except Exception:
            embedding = None
        embeddings.update(_merged_name(fqn) for fqn, m in model.named_modules() if m is embedding)

    # transformers 5 also applies module and "_default" entries to a Linear bias; 4.x reads module names only.
    weight_keys = Version(importlib_version("transformers")) >= Version("5.0.0") and Version(
        importlib_version("torchao")
    ) >= Version("0.15.0")
    suffix = ".weight" if weight_keys else ""

    module_to_fqn_dict = {}
    include_embeddings = False
    default_config = None
    for base_config, filter_fn in configs:
        if filter_fn is None:
            if default_config is not None:
                raise ValueError("Cannot use multiple default quantization configs")
            default_config = base_config
            continue
        for fqn, module in model.named_modules():
            if not filter_fn(module, fqn):
                continue
            name = _merged_name(fqn)
            if not name:
                continue
            if name + suffix in module_to_fqn_dict:
                raise ValueError(f"Found multiple quantization configs for {name}")
            module_to_fqn_dict[name + suffix] = base_config
            include_embeddings = include_embeddings or name in embeddings
    if default_config is not None and not weight_keys:
        module_to_fqn_dict["_default"] = default_config
    elif default_config is not None:
        for fqn, module in model.named_modules():
            name = _merged_name(fqn)
            if name and _is_linear(module, fqn) and name + suffix not in module_to_fqn_dict:
                module_to_fqn_dict[name + suffix] = default_config

    kwargs = {}
    if include_embeddings:
        kwargs["include_input_output_embeddings"] = True
        kwargs["modules_to_not_convert"] = []
    return TorchAoConfig(quant_type = ModuleFqnToConfig(module_to_fqn_dict), **kwargs)


class _ThreadStack(threading.local):
    """A per-thread list (append / pop / [-1] / truth): one export's setting never reaches another thread's."""

    def __init__(self):
        self.items = []

    def append(self, item):
        self.items.append(item)

    def pop(self):
        return self.items.pop()

    def __getitem__(self, index):
        return self.items[index]

    def __len__(self):
        return len(self.items)


# Set by an FSDP2 export whose gathered weights sit on the CPU (fsdp2_save._torchao_convert_device), per thread.
_TORCHAO_CONVERT_DEVICE = _ThreadStack()


def _convert_module_by_module(model, base_config, filter_fn, device):
    """`_convert_torchao_model`'s two quantize_ calls, one selected module at a time on `device`, each
    converted module moved back to where its weights were. One GPU converts on the GPU, and CUDA and
    CPU round torchao's scales differently for fp32 weights."""
    from torchao.quantization import quantize_
    from torchao.quantization.qat import QATConfig
    from torchao.quantization.quant_api import _is_linear
    import itertools

    filter_fn = _guard_grouped_filter(model, filter_fn)
    select = filter_fn or _is_linear
    unquantized = _unquantized_filter(filter_fn)
    targets = []
    for fqn, module in model.named_modules():
        if fqn and select(module, fqn):
            home = next(itertools.chain(module.parameters(), module.buffers()), None)
            # Per tensor: a bias FSDP2 replicates (ignored_params) stays on the GPU while the
            # gathered weight sits on the CPU, and each must go back where it was.
            homes = {
                name: t.device
                for name, t in itertools.chain(module.named_parameters(), module.named_buffers())
            }
            targets.append((fqn, module, home.device if home is not None else None, homes))
    for fqn, module, home, homes in targets:
        parent_fqn, _, child = fqn.rpartition(".")
        parent = model.get_submodule(parent_fqn)
        if getattr(parent, child, None) is not module:
            continue
        module.to(device)
        quantize_(
            parent,
            QATConfig(base_config, step = "convert"),
            filter_fn = lambda m, _, old = module: m is old and select(m, fqn),
        )
        new = getattr(parent, child)
        quantize_(parent, base_config, filter_fn = lambda m, _, n = new: m is n and unquantized(m, fqn))
        if home is not None:
            _restore_tensor_devices(getattr(parent, child), homes, home)
            # The replaced module may still be referenced (a kept module tree, a tied weight).
            _restore_tensor_devices(module, homes, home)


def _restore_tensor_devices(module, homes, default):
    """Move each parameter / buffer of `module` to `homes[name]` (else `default`), keeping
    Parameter objects (optimizer state and FSDP2 hold them)."""
    for prefix, sub in module.named_modules():
        for store in (sub._parameters, sub._buffers):
            for key, tensor in list(store.items()):
                if tensor is None:
                    continue
                target = homes.get(f"{prefix}.{key}" if prefix else key, default)
                if tensor.device == target:
                    continue
                if not isinstance(tensor, torch.nn.Parameter):
                    store[key] = tensor.to(target)
                    continue
                moved = tensor.data.to(target)
                try:
                    tensor.data = moved
                except RuntimeError:  # a tensor subclass that refuses .data swaps
                    store[key] = torch.nn.Parameter(moved, requires_grad = tensor.requires_grad)


def _finite_float8_zero_scales(model):
    """Float8Tensor.from_hp gives an all-zero block scale amax / 448 = 0 and NaN codes; write zeros with scale 1,
    as QAT trained it (_qat_fp8_ste._nonzero_scale). Returns the number of blocks fixed."""
    fp8 = tuple(
        getattr(torch, name) for name in ("float8_e4m3fn", "float8_e5m2") if hasattr(torch, name)
    )
    fixed = 0
    for module in model.modules():
        for weight in module._parameters.values():
            qdata = getattr(weight, "qdata", None)
            scale = getattr(weight, "scale", None)
            if not (
                isinstance(qdata, torch.Tensor)
                and isinstance(scale, torch.Tensor)
                and qdata.dtype in fp8
                and scale.is_floating_point()
                and not qdata.is_meta  # device_map offload: no data to read here
            ):
                continue
            zero = scale == 0
            if not bool(zero.any()):
                continue
            try:
                from torchao.quantization.quant_primitives import (
                    _maybe_expand_scale_to_tensor_shape,
                )
                mask = _maybe_expand_scale_to_tensor_shape(zero, qdata.shape)
                mask = mask.expand(qdata.shape)
            except Exception:
                mask = zero.expand(qdata.shape)
            with torch.no_grad():
                qdata.view(torch.uint8).masked_fill_(mask, 0)  # +0.0 in both float8 formats
                scale.masked_fill_(zero, 1.0)
            fixed += int(zero.sum())
    return fixed


def _convert_torchao_model(model):
    from transformers import TorchAoConfig
    from torchao.quantization import quantize_, ModuleFqnToConfig
    from torchao.quantization.qat import QATConfig
    from torchao.utils import TorchAOBaseTensor

    from ._fp8_int4_export import savable_torchao_config

    # First: if this raises, the model must stay untouched.
    configs = [
        (savable_torchao_config(base_config), filter_fn)
        for base_config, filter_fn in model._torchao_config.base_config_and_filter_fns
    ]
    _materialize_offloaded_fake_quantized_embeddings(model)
    from .qat_expert_stacks import bake_trainable_expert_stacks

    bake_trainable_expert_stacks(
        model
    )  # packed MoE expert stacks are saved as trained (on the QAT grid)
    module_to_fqn_dict = {}
    device = _TORCHAO_CONVERT_DEVICE[-1] if _TORCHAO_CONVERT_DEVICE else None
    for base_config, filter_fn in configs:
        filter_fn = _guard_grouped_filter(model, filter_fn)
        if device is not None:
            _convert_module_by_module(model, base_config, filter_fn, device)
        else:
            quantize_(model, QATConfig(base_config, step = "convert"), filter_fn = filter_fn)
            # The QAT notebook's manual QATConfig(step = "convert") leaves plain, unquantized modules.
            quantize_(model, base_config, filter_fn = _unquantized_filter(filter_fn))
        _finite_float8_zero_scales(model)

        if filter_fn is None:
            if "_default" in module_to_fqn_dict:
                raise ValueError("Cannot use multiple default quantization configs")
            module_to_fqn_dict["_default"] = base_config
        else:
            for fqn in _filter_fn_to_fqns(model, filter_fn):
                if fqn in module_to_fqn_dict:
                    raise ValueError(f"Found multiple quantization configs for {fqn}")
                module_to_fqn_dict[fqn] = base_config

    in_emb = model.get_input_embeddings()
    out_proj = model.get_output_embeddings() or getattr(model, "lm_head", None)
    in_emb_quantized = in_emb is not None and isinstance(in_emb.weight, TorchAOBaseTensor)
    out_proj_quantized = out_proj is not None and isinstance(out_proj.weight, TorchAOBaseTensor)
    kwargs = {}
    if in_emb_quantized or out_proj_quantized:
        kwargs["include_input_output_embeddings"] = True
        kwargs["modules_to_not_convert"] = []
        # Quantized embeddings break weight sharing; a tied config makes from_pretrained() crash in torch.equal().
        if _untie_config_embeddings(getattr(model, "config", None)):
            import inspect
            if "untie_embedding_weights" in inspect.signature(TorchAoConfig.__init__).parameters:
                kwargs["untie_embedding_weights"] = True

    quant_config = ModuleFqnToConfig(module_to_fqn_dict)
    quantization_config = TorchAoConfig(quant_type = quant_config, **kwargs)
    model.config.quantization_config = quantization_config


# Block-diagonal grouped Linears (DeepSeek-V4 / V4.1 `o_a_proj`: `n_groups` + their own forward) stay in full
# precision under QAT and its export: torchao would swap one for a dense fake-quantized / quantized Linear whose
# weight no longer runs the grouped matmul. Every QAT filter, scan, validator and export asks this one predicate.
_QAT_GROUPED_SELECTABLE = contextvars.ContextVar("_QAT_GROUPED_SELECTABLE", default = False)


def _is_excluded_grouped_linear(module):
    if _QAT_GROUPED_SELECTABLE.get():
        return False
    try:
        from .grouped_linear_lora import is_grouped_linear
    except Exception:
        return False
    return is_grouped_linear(module)


def _is_plain_qat_linear(module):
    """A Linear QAT may quantize: any nn.Linear except a grouped one."""
    return isinstance(module, torch.nn.Linear) and not _is_excluded_grouped_linear(module)


def _default_qat_linear_filter(module, fqn):
    try:
        from torchao.quantization.quant_api import _is_linear
    except Exception:
        return isinstance(module, torch.nn.Linear)
    if not callable(_is_linear) or isinstance(_is_linear, type):
        # A torchao stub (unsloth_zoo's sentinel classes when torchao is absent) is not the filter.
        return isinstance(module, torch.nn.Linear)
    return _is_linear(module, fqn)


class _SkipGroupedLinears:
    """A QAT filter that never selects a grouped Linear; structural, so it survives deepcopy."""

    __slots__ = ("filter_fn",)

    def __init__(self, filter_fn):
        if isinstance(filter_fn, _SkipGroupedLinears):
            filter_fn = filter_fn.filter_fn
        self.filter_fn = filter_fn

    def __call__(self, module, fqn):
        if _is_excluded_grouped_linear(module):
            return False
        return (self.filter_fn or _default_qat_linear_filter)(module, fqn)


def _has_grouped_linears(model):
    try:
        from .grouped_linear_lora import is_grouped_linear
    except Exception:
        return False
    return any(is_grouped_linear(module) for module in model.modules())


def _guard_grouped_filter(model, filter_fn):
    """The filter an export uses: wrapped when the model has grouped Linears (a config prepared elsewhere, or a
    copy), unchanged otherwise so other models keep their exact metadata (a None filter stays `_default`)."""
    if isinstance(filter_fn, _SkipGroupedLinears) or not _has_grouped_linears(model):
        return filter_fn
    return _SkipGroupedLinears(filter_fn)


def _group_size_linear_filter(model, group_size, qat_scheme):
    """PerGroup filter: in_features not divisible by group_size breaks the fake quantizer's reshape."""
    filter_fn = lambda m, _: (
        _is_plain_qat_linear(m) and m.in_features >= group_size and m.in_features % group_size == 0
    )
    skipped = [
        name
        for name, module in model.named_modules()
        if _is_plain_qat_linear(module)
        and module.in_features >= group_size
        and module.in_features % group_size != 0
        and not _is_lora_adapter_name(name)
    ]
    if skipped:
        warnings.warn(
            f"Unsloth: qat_scheme='{qat_scheme}' uses group_size {group_size}; these Linear layers have "
            f"in_features not divisible by {group_size} and stay in full precision: "
            + ", ".join(skipped[:8])
            + (f", ... ({len(skipped) - 8} more)" if len(skipped) > 8 else ""),
            stacklevel = 3,
        )
    return filter_fn


def _output_head_module_ids(model):
    """Ids of the output head and every module under it: a PEFT modules_to_save wrapper holds nn.Linear copies."""
    get_output_embeddings = getattr(model, "get_output_embeddings", None)
    try:
        out_head = get_output_embeddings() if get_output_embeddings is not None else None
    except Exception:
        out_head = None
    if out_head is None:
        return set()
    return {id(m) for m in out_head.modules()}


def _block_linear_filter(
    model,
    block_size,
    qat_scheme,
    skip_output_head,
    in_features_multiple = None,
):
    """Linears with both dims divisible by the scale block (in_features by in_features_multiple if given),
    optionally excluding the output head."""
    out_head_ids = _output_head_module_ids(model) if skip_output_head else set()
    in_multiple = in_features_multiple or block_size

    def eligible(m):
        return _is_plain_qat_linear(m) and id(m) not in out_head_ids

    def blocks_ok(m):
        return m.in_features % in_multiple == 0 and m.out_features % block_size == 0

    filter_fn = lambda m, _: eligible(m) and blocks_ok(m)
    skipped = [
        name
        for name, module in model.named_modules()
        if eligible(module) and not blocks_ok(module) and not _is_lora_adapter_name(name)
    ]
    if skipped:
        need = (
            f"a dim not divisible by {block_size}"
            if in_multiple == block_size
            else f"in_features not divisible by {in_multiple} or out_features not divisible by {block_size}"
        )
        warnings.warn(
            f"Unsloth: qat_scheme='{qat_scheme}' uses {block_size}-element scale blocks; these Linear "
            f"layers have {need} and stay in full precision: "
            + ", ".join(skipped[:8])
            + (f", ... ({len(skipped) - 8} more)" if len(skipped) > 8 else ""),
            stacklevel = 3,
        )
    return filter_fn


def _qat_forward_runs(
    base_config,
    device,
    dtype = torch.bfloat16,
    out_features = 128,
) -> bool:
    """One tiny QAT forward with this base config, so a GPU / torch without the low precision GEMM is caught at prepare time."""
    from torchao.quantization import quantize_
    from torchao.quantization.qat import QATConfig

    try:
        probe = torch.nn.Sequential(torch.nn.Linear(64, out_features, bias = False)).to(
            device = device, dtype = dtype
        )
        quantize_(probe, QATConfig(base_config, step = "prepare"))
        with torch.no_grad():
            probe(torch.ones(16, 64, device = device, dtype = dtype))
        return True
    except Exception:
        return False


def _qat_bias_grad_supported(
    base_config,
    device,
    dtype = torch.bfloat16,
) -> bool:
    """torchao <= 0.18's NVFP4 QAT backward returns None for the bias: probe a biased layer's backward."""
    from torchao.quantization import quantize_
    from torchao.quantization.qat import QATConfig

    try:
        probe = torch.nn.Sequential(torch.nn.Linear(64, 128, bias = True)).to(
            device = device, dtype = dtype
        )
        quantize_(probe, QATConfig(base_config, step = "prepare"))
        # Probe the forward training will run: on CUDA Unsloth's NVFP4 custom op returns the bias
        # gradient that torchao's own backward drops.
        _patch_microscaling_qat_forwards(probe)
        x = torch.ones(16, 64, device = device, dtype = dtype, requires_grad = True)
        probe(x).float().sum().backward()
        return probe[0].bias.grad is not None
    except Exception:
        return False


def _eligible_layer_placements(model, filter_fn):
    """Distinct (device, dtype) of the layers a QAT filter selects, adapters excluded unless they are fake quantized too."""
    with_adapters = os.environ.get("UNSLOTH_QAT_FAKE_QUANTIZE_LORA", "0") == "1"
    placements = []
    for name, module in model.named_modules():
        if (_is_lora_adapter_name(name) and not with_adapters) or not filter_fn(module, name):
            continue
        key = (module.weight.device, module.weight.dtype)
        if key not in placements:
            placements.append(key)
    return placements


def _microscaling_qat_filter(
    model,
    qat_scheme,
    base_config,
    block_size,
    dtypes,
    dtype_msg,
    gemm_msg,
    in_features_multiple = None,
):
    """NVFP4 / MX QAT layer filter; raises at prepare time if this GPU / dtype cannot run the GEMM."""
    candidates = _block_linear_filter(
        model,
        block_size,
        qat_scheme,
        skip_output_head = True,
        in_features_multiple = in_features_multiple,
    )
    placements = _eligible_layer_placements(model, candidates)
    with_adapters = os.environ.get("UNSLOTH_QAT_FAKE_QUANTIZE_LORA", "0") == "1"
    unsupported = sorted({str(dtype) for _, dtype in placements if dtype not in dtypes})
    if unsupported:
        raise RuntimeError(
            f"Unsloth: qat_scheme='{qat_scheme}' quantizes {dtype_msg}; this model has "
            f"{', '.join(unsupported)} layers. Load it with dtype = torch.bfloat16."
        )
    for device, dtype in placements:
        if not _qat_forward_runs(base_config, device, dtype):
            raise RuntimeError(
                f"Unsloth: qat_scheme='{qat_scheme}' runs {gemm_msg} and a torch / torchao that "
                f"support it. Layers of this model are on {device}. Use qat_scheme='fp8-fp8' instead."
            )
    # torchao's own NVFP4 filter skips out_features <= 64 (cuBLAS): probe each such width instead.
    small_widths = sorted(
        {
            module.out_features
            for name, module in model.named_modules()
            if candidates(module, name) and module.out_features <= 64
        }
    )
    bad_widths = {
        n
        for n in small_widths
        if not all(_qat_forward_runs(base_config, d, t, n) for d, t in placements)
    }
    if bad_widths:
        narrow = [
            name
            for name, module in model.named_modules()
            if (with_adapters or not _is_lora_adapter_name(name))
            and candidates(module, name)
            and module.out_features in bad_widths
        ]
        warnings.warn(
            f"Unsloth: qat_scheme='{qat_scheme}': the low precision matmul fails for out_features "
            f"{sorted(bad_widths)} here, so these Linear layers stay in full precision: "
            + ", ".join(narrow[:8])
            + (f", ... ({len(narrow) - 8} more)" if len(narrow) > 8 else ""),
            stacklevel = 3,
        )
        candidates = lambda m, fqn, _c = candidates, _bad = frozenset(bad_widths): (
            _c(m, fqn) and m.out_features not in _bad
        )
    # Only a trainable bias needs the backward's bias gradient. LoRA freezes the base bias (bias = "none"),
    # and skipping those layers left Qwen2-style q / k / v projections out of QAT while the export still
    # quantizes them. Opted-in adapters are quantized too, so a trainable lora_B bias (lora_bias = True)
    # needs the gradient as much as a base one.
    biased = [
        name
        for name, module in model.named_modules()
        if (with_adapters or not _is_lora_adapter_name(name))
        and candidates(module, name)
        and _trainable_bias(module, name)
    ]
    if biased and not all(_qat_bias_grad_supported(base_config, d, t) for d, t in placements):
        warnings.warn(
            f"Unsloth: qat_scheme='{qat_scheme}': this torchao's QAT backward returns no bias "
            "gradient, so these biased Linear layers stay in full precision: "
            + ", ".join(biased[:8])
            + (f", ... ({len(biased) - 8} more)" if len(biased) > 8 else ""),
            stacklevel = 3,
        )
        return lambda m, fqn, _c = candidates: _c(m, fqn) and not _trainable_bias(m, fqn)
    return candidates


def _trainable_bias(module, fqn = "") -> bool:
    bias = getattr(module, "bias", None)
    if not isinstance(bias, torch.Tensor):
        return False
    # PEFT freezes an inactive adapter's bias and unfreezes it on set_adapter, after QAT prepare, so an
    # adapter bias counts as trainable whatever its requires_grad is now.
    return bias.requires_grad or _is_lora_adapter_name(fqn)


def _mx_autocast_forward(
    self,
    x,
    weight = None,
):
    # torchao's MX QAT matmul returns bfloat16 under autocast and asserts it matches x, whatever the weight dtype.
    from torchao.prototype.qat import MXFakeQuantizedLinear

    if getattr(self, "_unsloth_qat_teacher", False):  # QAT distillation teacher: the 16-bit weight
        return torch.nn.functional.linear(x, self.weight, self.bias)

    if x.dtype != torch.bfloat16 and torch.is_autocast_enabled(x.device.type):
        x = x.to(torch.bfloat16)
    # torchao flattens the input with .view, which raises on a strided (e.g. transposed) activation.
    if not x.is_contiguous():
        x = x.contiguous()
    if weight is None:
        out = MXFakeQuantizedLinear.forward(self, x)
    else:  # merged QAT-LoRA (_qat_lora_merged.py): the same MX forward on W + s * B @ A
        from torchao.prototype.qat.mx import _MXQuantizedForwardFakeQuantizedBackward
        out = _MXQuantizedForwardFakeQuantizedBackward.apply(
            x, weight, self.bias, self.activation_config, self.weight_config
        )
    # Its backward flattens grad_output with .view too; a later transpose hands it a strided gradient.
    return _ContiguousGrad.apply(out) if out.requires_grad else out


class _ContiguousGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad.contiguous()


_NVFP4_QAT_LINEAR = []


def _nvfp4_qat_linear_op():
    """torchao's NVFP4 QAT linear (_NVFP4QuantizedForwardFakeQuantizedBackward) as two opaque custom ops.

    Inductor miscompiles the traced fake quantization (torch 2.13 / 2.14, torchao 0.18): the backward's
    dequantized activation comes out scaled by 2**-126 for every normal fp4 code, so compiled weight grads
    are ~100% off while eager and aot_eager match. As custom ops with fake impls and an autograd formula,
    torch.compile keeps them whole (fullgraph = True, no graph break) and runs torchao's eager numerics."""
    if _NVFP4_QAT_LINEAR:
        return _NVFP4_QAT_LINEAR[0]
    from torchao.prototype.mx_formats.nvfp4_tensor import (
        NVFP4Tensor,
        _addmm_nvfp4_dispatch,
        per_tensor_amax_to_scale,
    )
    from torchao.prototype.mx_formats.utils import hp_data_dims_to_swizzled_scale_dims_nvfp4

    from ..kernels.nvfp4_fused_quant import nvfp4_amax, nvfp4_dequantize_fused, to_nvfp4_fused

    from ..kernels.nvfp4_amax_cache import cached_weight_amax

    def quantize(
        t,
        per_tensor,
        swizzled,
        weight = False,
    ):
        scale = None
        if per_tensor:
            from .qat_expert_stacks import nvfp4_nonzero_per_tensor_scale

            # A trainable weight's amax is reused until optimizer.step() (micro batches, recomputes).
            amax = cached_weight_amax(t, nvfp4_amax) if weight else nvfp4_amax(t)
            scale = nvfp4_nonzero_per_tensor_scale(per_tensor_amax_to_scale(amax))
        fused = to_nvfp4_fused(t, scale, swizzled)
        if fused is not None:
            return fused
        return NVFP4Tensor.to_nvfp4(t, per_tensor_scale = scale, is_swizzled_scales = swizzled)

    def quantize_weight(weight, per_tensor, swizzled, triton):
        weight = quantize(weight, per_tensor, swizzled, weight = True)
        weight.use_triton_kernel = triton
        return weight

    # Compile caches key on the op name, not its body: bump the version on schema / autograd changes.
    name = "unsloth::nvfp4_qat_linear_v2"
    forward_schema = (
        "(Tensor x, Tensor weight, Tensor? bias, bool act_per_tensor, bool w_per_tensor, "
        "bool w_swizzled, bool w_triton, ScalarType? mm_dtype) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
    )
    backward_schema = (
        "(Tensor grad, Tensor x_qdata, Tensor x_scale, Tensor x_per_tensor_scale, Tensor w_qdata, "
        "Tensor w_scale, Tensor w_per_tensor_scale, ScalarType x_dtype, ScalarType w_dtype, "
        "bool act_per_tensor, bool w_per_tensor, bool w_swizzled, ScalarType? mm_dtype, bool need_x, "
        "bool need_w) -> (Tensor, Tensor)"
    )

    def per_tensor(t, like):
        scale = t.per_tensor_scale
        return like.new_ones((), dtype = torch.float32) if scale is None else scale.float()

    def dequantize(qdata, scale, per_tensor_scale, has_per_tensor, swizzled, dtype):
        return nvfp4_dequantize_fused(
            qdata, scale, per_tensor_scale if has_per_tensor else None, dtype, swizzled
        )

    @torch.library.custom_op(name, mutates_args = (), schema = forward_schema)
    def forward(x, weight, bias, act_per_tensor, w_per_tensor, w_swizzled, w_triton, mm_dtype):
        # Activations: torchao's QAT config always uses unswizzled scales and the plain quantizer.
        x_q = quantize(x, act_per_tensor, False)
        w_q = quantize_weight(weight, w_per_tensor, w_swizzled, w_triton)
        out = _addmm_nvfp4_dispatch(x_q, w_q.t(), None, bias)
        if (
            out.dtype != x.dtype
        ):  # older torchao adds a float32 bias without casting; the fake impl says x.dtype
            out = out.to(x.dtype)
        return (
            out,
            x_q.qdata,
            x_q.scale,
            per_tensor(x_q, x),
            w_q.qdata,
            w_q.scale,
            per_tensor(w_q, x),
        )

    @forward.register_fake
    def _(x, weight, bias, act_per_tensor, w_per_tensor, w_swizzled, w_triton, mm_dtype):
        M, K = x.shape
        N = weight.shape[0]
        w_scale = hp_data_dims_to_swizzled_scale_dims_nvfp4(N, K) if w_swizzled else (N, K // 16)
        return (
            x.new_empty((M, N)),
            x.new_empty((M, K // 2), dtype = torch.uint8),
            x.new_empty((M, K // 16), dtype = torch.float8_e4m3fn),
            x.new_empty((), dtype = torch.float32),
            x.new_empty((N, K // 2), dtype = torch.uint8),
            x.new_empty(w_scale, dtype = torch.float8_e4m3fn),
            x.new_empty((), dtype = torch.float32),
        )

    @torch.library.custom_op(name + "_backward", mutates_args = (), schema = backward_schema)
    def backward_op(
        grad,
        x_qdata,
        x_scale,
        x_per_tensor_scale,
        w_qdata,
        w_scale,
        w_per_tensor_scale,
        x_dtype,
        w_dtype,
        act_per_tensor,
        w_per_tensor,
        w_swizzled,
        mm_dtype,
        need_x,
        need_w,
    ):
        # Unrequested grads (frozen LoRA base weight, first layer input) skip their dequant + GEMM. Requested
        # operands dequantize activation first, then weight, then cast, then GEMM: the pre-skip order, so no
        # GEMM output or dense weight is live while the activation dequantizes (full fine-tuning peak).
        x_dq = w_dq = None
        if need_w:
            x_dq = dequantize(x_qdata, x_scale, x_per_tensor_scale, act_per_tensor, False, x_dtype)
        if need_w and x_dq is None:
            x_dq = NVFP4Tensor(
                x_qdata,
                x_scale,
                16,
                x_dtype,
                per_tensor_scale = x_per_tensor_scale if act_per_tensor else None,
            ).dequantize(x_dtype)
        if need_x:
            w_dq = dequantize(
                w_qdata, w_scale, w_per_tensor_scale, w_per_tensor, w_swizzled, w_dtype
            )
        if need_x and w_dq is None:
            # Positional: the swizzle flag is `_is_swizzled_scales` in torchao 0.15, `is_swizzled_scales` later.
            w_dq = NVFP4Tensor(
                w_qdata,
                w_scale,
                16,
                w_dtype,
                w_per_tensor_scale if w_per_tensor else None,
                None,
                w_swizzled,
            ).dequantize(w_dtype)
        if (
            mm_dtype is not None
        ):  # torchao's backward runs under the forward's autocast (custom_bwd)
            grad = grad.to(mm_dtype)
            x_dq = None if x_dq is None else x_dq.to(mm_dtype)
            w_dq = None if w_dq is None else w_dq.to(mm_dtype)
        # A fresh empty per omitted output: custom op outputs must not alias each other.
        grad_x = grad.new_empty(0) if w_dq is None else torch.mm(grad, w_dq)
        w_dq = None  # release the dense weight before the dW GEMM allocates
        grad_w = grad.new_empty(0) if x_dq is None else torch.mm(grad.t(), x_dq)
        return grad_x, grad_w

    @backward_op.register_fake
    def _(
        grad,
        x_qdata,
        x_scale,
        x_per_tensor_scale,
        w_qdata,
        w_scale,
        w_per_tensor_scale,
        x_dtype,
        w_dtype,
        act_per_tensor,
        w_per_tensor,
        w_swizzled,
        mm_dtype,
        need_x,
        need_w,
    ):
        dtype = grad.dtype if mm_dtype is None else mm_dtype
        # Read each payload only for its own requested grad: an omitted one is a rank-1 placeholder.
        x_shape = (grad.shape[0], w_qdata.shape[1] * 2) if need_x else (0,)
        w_shape = (grad.shape[1], x_qdata.shape[1] * 2) if need_w else (0,)
        return grad.new_empty(x_shape, dtype = dtype), grad.new_empty(w_shape, dtype = dtype)

    def setup_context(ctx, inputs, output):
        x, weight, bias, act_per_tensor, w_per_tensor, w_swizzled, _, mm_dtype = inputs
        need_x, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        ctx.mark_non_differentiable(*output[1:])
        # The six payload outputs never get a grad: do not materialize zeros for them each backward.
        ctx.set_materialize_grads(False)
        # dX needs only the weight payload, dW only the activation payload: save just what is used.
        saved = list(output[1:])
        if not (need_x and need_w):
            empty = output[0].new_empty(0)
            saved[:3] = saved[:3] if need_w else (empty,) * 3
            saved[3:] = saved[3:] if need_x else (empty,) * 3
        ctx.save_for_backward(*saved)
        ctx.args = (
            x.dtype,
            weight.dtype,
            act_per_tensor,
            w_per_tensor,
            w_swizzled,
            mm_dtype,
            need_x,
            need_w,
        )

    def backward(ctx, grad, *_):
        if grad is None:  # set_materialize_grads(False): the output itself got no grad
            return (None,) * 8
        need_x, need_w = ctx.args[-2:]
        grad_x, grad_w = (
            backward_op(grad, *ctx.saved_tensors, *ctx.args) if need_x or need_w else (None, None)
        )
        grad_bias = grad.sum(0) if ctx.needs_input_grad[2] else None
        return (
            grad_x if need_x else None,
            grad_w if need_w else None,
            grad_bias,
            None,
            None,
            None,
            None,
            None,
        )

    forward.register_autograd(backward, setup_context = setup_context)
    _register_nvfp4_qat_linear_v1(forward, backward_op, forward_schema)
    _NVFP4_QAT_LINEAR.append(forward)
    return forward


def _register_nvfp4_qat_linear_v1(forward_v2, backward_v2, forward_schema):
    """Keep the pre-versioning names `unsloth::nvfp4_qat_linear` (+ `_backward`) resolvable.

    torch.export archives and compile caches store the qualified op name, so graphs saved before the `_v2`
    bump still call the v1 ops. Both forward to the v2 kernels; the v1 backward keeps its original schema and
    always computes both grads, and the v1 autograd saves every payload, exactly as before the bump."""
    name = "unsloth::nvfp4_qat_linear"
    backward_schema = (
        "(Tensor grad, Tensor x_qdata, Tensor x_scale, Tensor x_per_tensor_scale, Tensor w_qdata, "
        "Tensor w_scale, Tensor w_per_tensor_scale, ScalarType x_dtype, ScalarType w_dtype, "
        "bool act_per_tensor, bool w_per_tensor, bool w_swizzled, ScalarType? mm_dtype) -> (Tensor, Tensor)"
    )

    @torch.library.custom_op(name, mutates_args = (), schema = forward_schema)
    def forward(x, weight, bias, act_per_tensor, w_per_tensor, w_swizzled, w_triton, mm_dtype):
        return forward_v2(
            x, weight, bias, act_per_tensor, w_per_tensor, w_swizzled, w_triton, mm_dtype
        )

    @forward.register_fake
    def _(x, weight, bias, act_per_tensor, w_per_tensor, w_swizzled, w_triton, mm_dtype):
        return forward_v2(
            x, weight, bias, act_per_tensor, w_per_tensor, w_swizzled, w_triton, mm_dtype
        )

    @torch.library.custom_op(name + "_backward", mutates_args = (), schema = backward_schema)
    def backward_op(grad, *saved_and_args):
        return backward_v2(grad, *saved_and_args, True, True)

    @backward_op.register_fake
    def _(grad, *saved_and_args):
        return backward_v2(grad, *saved_and_args, True, True)

    def setup_context(ctx, inputs, output):
        x, weight, bias, act_per_tensor, w_per_tensor, w_swizzled, _, mm_dtype = inputs
        saved = output[1:]
        ctx.save_for_backward(*saved)
        ctx.mark_non_differentiable(*saved)
        ctx.args = (x.dtype, weight.dtype, act_per_tensor, w_per_tensor, w_swizzled, mm_dtype)

    def backward(ctx, grad, *_):
        grad_x, grad_w = backward_op(grad, *ctx.saved_tensors, *ctx.args)
        grad_bias = grad.sum(0) if ctx.needs_input_grad[2] else None
        return grad_x, grad_w, grad_bias, None, None, None, None, None

    forward.register_autograd(backward, setup_context = setup_context)
    return forward


def _nvfp4_qat_linear(
    self,
    x,
    weight_tensor = None,
):
    from torchao.prototype.qat import NVFP4FakeQuantizedLinear

    act, weight = self.activation_config, self.weight_config
    if weight_tensor is None:
        weight_tensor = self.weight
    op = None
    # The custom op covers torchao's CUDA kernel path with its QAT config (unswizzled, plain activation
    # quantizer); anything else, or a torchao without these internals, keeps torchao's own forward.
    if x.is_cuda and not act.use_swizzled_scales and not act.use_triton_kernel:
        try:
            op = _nvfp4_qat_linear_op()
        except Exception:
            op = None
    if op is None:
        if weight_tensor is self.weight:
            return NVFP4FakeQuantizedLinear.forward(self, x)
        from torchao.prototype.qat.nvfp4 import _NVFP4QuantizedForwardFakeQuantizedBackward
        return _NVFP4QuantizedForwardFakeQuantizedBackward.apply(
            x, weight_tensor, self.bias, act, weight
        )
    mm_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
    return op(
        x,
        weight_tensor,
        self.bias,
        act.use_per_tensor_scale,
        weight.use_per_tensor_scale,
        weight.use_swizzled_scales,
        weight.use_triton_kernel,
        mm_dtype,
    )[0]


def _nvfp4_any_rank_forward(
    self,
    x,
    weight = None,
):
    # torchao's NVFP4FakeQuantizedLinear flattens only rank-3 inputs (vision layers see rank 4+), and
    # its quantizer asserts contiguous bfloat16 / float32 activations (nvfp4_quantize).
    if getattr(self, "_unsloth_qat_teacher", False):  # QAT distillation teacher: the 16-bit weight
        return torch.nn.functional.linear(x, self.weight, self.bias)
    out_dtype = None
    # float16 autocast hands over float16 activations (an earlier Linear / SDPA); prepare only
    # admits bfloat16 / float32 weights, so quantize from the weight dtype and return what an
    # autocast Linear would: the autocast dtype, not the input's.
    if x.dtype == torch.float16 and torch.is_autocast_enabled(x.device.type):
        out_dtype = torch.get_autocast_dtype(x.device.type)
        x = x.to(self.weight.dtype)
    x2 = x if x.dim() == 2 else x.reshape(-1, x.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    # weight: merged QAT-LoRA (_qat_lora_merged.py) passes W + s * B @ A.
    out = _nvfp4_qat_linear(self, x2, weight)
    if x.dim() != 2:
        out = out.view(*x.shape[:-1], out.shape[-1])
    return out if out_dtype is None or out.dtype == out_dtype else out.to(out_dtype)


def _patch_microscaling_qat_forwards(model) -> None:
    import types

    try:
        from torchao.prototype import qat as prototype_qat
    except Exception:
        return
    forwards = [
        (getattr(prototype_qat, name, None), forward)
        for name, forward in (
            ("NVFP4FakeQuantizedLinear", _nvfp4_any_rank_forward),
            ("MXFakeQuantizedLinear", _mx_autocast_forward),
        )
    ]
    forwards = [(cls, forward) for cls, forward in forwards if isinstance(cls, type)]
    nvfp4 = forwards[0][0] if forwards and forwards[0][1] is _nvfp4_any_rank_forward else None
    for module in model.modules():
        for cls, forward in forwards:
            if isinstance(module, cls):
                module.forward = types.MethodType(forward, module)
                if cls is nvfp4:
                    try:
                        _nvfp4_qat_linear_op()  # register the ops now, not inside a compile trace
                    except Exception:
                        pass


def _is_lora_adapter_name(fqn: str) -> bool:
    return any(part.startswith("lora_") for part in fqn.split("."))


def _exclude_lora_adapters_from_qat(model, torchao_config) -> None:
    """Adapters are merged before quantization, so only base weights are fake-quantized."""
    if os.environ.get("UNSLOTH_QAT_FAKE_QUANTIZE_LORA", "0") == "1":
        return
    if not any(_is_lora_adapter_name(name) for name, _ in model.named_modules()):
        return
    from torchao.quantization.quant_api import _is_linear

    def _skip_lora(filter_fn):
        filter_fn = filter_fn or _is_linear
        return lambda m, fqn: not _is_lora_adapter_name(fqn) and filter_fn(m, fqn)

    torchao_config.base_config_and_filter_fns = [
        (base_config, _skip_lora(filter_fn))
        for base_config, filter_fn in torchao_config.base_config_and_filter_fns
    ]


def _prepare_model_for_qat(
    model: torch.nn.Module,
    qat_scheme: Union[str, TorchAOConfig],
    lora_mode: Optional[str] = None,
    lora_default: str = "base",
    lora_merged: Optional[bool] = None,
) -> torch.nn.Module:
    """Transform a model for Quantization-Aware Training: fake quantize the base (frozen) model during training, simulating quantization numerics in high precision (e.g. bf16) to mitigate post-training quantization degradation. Can be combined with LoRA; see https://dev-discuss.pytorch.org/t/speeding-up-qat-by-1-89x-with-lora/2700"""
    require_torchao("`qat_scheme` (quantization aware training)")
    try:
        from torchao.quantization import PerRow, quantize_
        from torchao.quantization.granularity import PerGroup, PerAxis
        from torchao.quantization.qat import QATConfig
    except ImportError:
        raise ImportError(TORCHAO_MSG)

    # get_peft_model passes the scheme straight here, unaliased.
    if qat_scheme == "phone-deployment":
        qat_scheme = "int8-int4"

    if not isinstance(qat_scheme, TorchAOConfig):
        torchao_config: Optional[TorchAOConfig] = None
        if qat_scheme == "fp8-int4":
            try:
                from torchao.quantization import Float8DynamicActivationInt4WeightConfig
            except ImportError:
                raise ImportError(TORCHAO_MSG)
            from ._fp8_int4_export import warn_if_fp8_int4_is_not_savable

            warn_if_fp8_int4_is_not_savable()
            group_size = 128
            base_config = Float8DynamicActivationInt4WeightConfig()
            filter_fn = _group_size_linear_filter(model, group_size, qat_scheme)
            torchao_config = TorchAOConfig(
                qat_scheme = qat_scheme,
                base_config_and_filter_fns = [(base_config, filter_fn)],
            )
        elif qat_scheme == "fp8-fp8":
            try:
                from torchao.quantization import (
                    Float8DynamicActivationFloat8WeightConfig,
                )
            except ImportError:
                raise ImportError(TORCHAO_MSG)
            base_config = Float8DynamicActivationFloat8WeightConfig(granularity = PerRow())
            torchao_config = TorchAOConfig(
                qat_scheme = qat_scheme, base_config_and_filter_fns = [(base_config, None)]
            )
        elif qat_scheme == "nvfp4":
            try:
                from torchao.prototype.mx_formats import NVFP4DynamicActivationNVFP4WeightConfig
            except ImportError:
                raise ImportError(TORCHAO_MSG)
            # use_triton_kernel = False: the Triton quantizer needs optional MSLK, also at checkpoint load.
            try:
                base_config = NVFP4DynamicActivationNVFP4WeightConfig(use_triton_kernel = False)
            except TypeError:  # older torchao without the knob
                base_config = NVFP4DynamicActivationNVFP4WeightConfig()
            filter_fn = _microscaling_qat_filter(
                model,
                qat_scheme,
                base_config,
                block_size = 16,
                # Two FP4 values per byte: _scaled_mm needs the packed K / 2 divisible by 16, so K by 32.
                in_features_multiple = 32,
                dtypes = (torch.bfloat16, torch.float32),
                dtype_msg = "bfloat16 or float32 activations only (torchao's NVFP4 quantizer)",
                gemm_msg = "NVFP4 matmuls in the forward pass and needs a GPU with FP4 tensor cores "
                "(compute capability 10.0+: B200, GB200, RTX 50 series)",
            )
            torchao_config = TorchAOConfig(
                qat_scheme = qat_scheme,
                base_config_and_filter_fns = [(base_config, filter_fn)],
            )
        elif qat_scheme == "mxfp8":
            try:
                from torchao.prototype.mx_formats import MXDynamicActivationMXWeightConfig
                from torchao.prototype.qat import MXFakeQuantizedLinear  # noqa: F401, MX QAT is torchao 0.16+
            except ImportError:
                raise ImportError(
                    "Unsloth: qat_scheme='mxfp8' needs torchao 0.16 or newer: pip install --upgrade torchao"
                )
            base_config = MXDynamicActivationMXWeightConfig(
                activation_dtype = torch.float8_e4m3fn,
                weight_dtype = torch.float8_e4m3fn,
            )
            filter_fn = _microscaling_qat_filter(
                model,
                qat_scheme,
                base_config,
                block_size = 32,
                dtypes = (torch.bfloat16,),
                dtype_msg = "bfloat16 layers only (torchao's MX matmul always returns bfloat16)",
                gemm_msg = "MXFP8 matmuls in the forward pass and needs a GPU with MX tensor cores "
                "(compute capability 10.0+, e.g. B200 / GB200)",
            )
            torchao_config = TorchAOConfig(
                qat_scheme = qat_scheme,
                base_config_and_filter_fns = [(base_config, filter_fn)],
            )
        elif qat_scheme == "int8-int4":
            try:
                from torchao.quantization import (
                    Int8DynamicActivationIntxWeightConfig,
                    IntxWeightOnlyConfig,
                )
            except ImportError:
                raise ImportError(TORCHAO_MSG)
            from torchao.quantization.quant_api import _is_linear

            group_size = 32
            # PerGroup(32) rejects in_features not divisible by 32, e.g. lora_B at rank 16.
            linear_filter = lambda m, fqn: (
                _is_linear(m, fqn) and _is_plain_qat_linear(m) and m.in_features % group_size == 0
            )
            skipped = [
                name
                for name, module in model.named_modules()
                if _is_linear(module, name)
                and _is_plain_qat_linear(module)
                and module.in_features % group_size != 0
                and ".lora_" not in name
            ]
            if skipped:
                warnings.warn(
                    f"Unsloth: qat_scheme='int8-int4' uses PerGroup({group_size}); these Linear layers "
                    f"have in_features not divisible by {group_size} and stay in full precision: "
                    + ", ".join(skipped[:8])
                    + (f", ... ({len(skipped) - 8} more)" if len(skipped) > 8 else ""),
                    stacklevel = 2,
                )
            torchao_config = TorchAOConfig(
                qat_scheme = qat_scheme,
                base_config_and_filter_fns = [
                    (
                        IntxWeightOnlyConfig(weight_dtype = torch.int8, granularity = PerAxis(0)),
                        lambda m, fqn: isinstance(m, torch.nn.Embedding),
                    ),
                    (
                        Int8DynamicActivationIntxWeightConfig(
                            weight_dtype = torch.int4, weight_granularity = PerGroup(group_size)
                        ),
                        linear_filter,
                    ),
                ],
                prequantization_transform = _untie_input_output_embeddings,
            )
        elif qat_scheme == "int4":
            try:
                from torchao.quantization import Int4WeightOnlyConfig
            except ImportError:
                raise ImportError(TORCHAO_MSG)
            group_size = 128
            base_config = Int4WeightOnlyConfig(group_size = group_size)
            filter_fn = _group_size_linear_filter(model, group_size, qat_scheme)
            torchao_config = TorchAOConfig(
                qat_scheme = qat_scheme,
                base_config_and_filter_fns = [(base_config, filter_fn)],
            )
        elif qat_scheme == "int8":
            try:
                from torchao.quantization import IntxWeightOnlyConfig
                from torchao.quantization.granularity import PerAxis
            except ImportError:
                raise ImportError(TORCHAO_MSG)

            base_config = IntxWeightOnlyConfig(
                weight_dtype = torch.int8,
                granularity = PerAxis(0),
            )
            filter_fn = lambda m, _: _is_plain_qat_linear(m)
            torchao_config = TorchAOConfig(
                qat_scheme = qat_scheme,
                base_config_and_filter_fns = [(base_config, filter_fn)],
            )
        elif qat_scheme == "cactus":
            try:
                from torchao.quantization import IntxWeightOnlyConfig
            except ImportError:
                raise ImportError(TORCHAO_MSG)

            # IntxWeightOnlyConfig already defaults to MappingType.SYMMETRIC, so MappingType is deliberately not imported. Matches the upstream Cactus int8 / per-group-32 / symmetric configuration.
            group_size = 32
            base_config = IntxWeightOnlyConfig(
                weight_dtype = torch.int8,
                granularity = PerGroup(group_size),
            )
            filter_fn = lambda m, _: (
                _is_plain_qat_linear(m)
                and m.in_features >= group_size
                and m.in_features % group_size == 0
            )
            # torchao's PerGroup(32) quantizer rejects in_features not divisible by group_size, so the filter excludes those Linears; warn, or the gap is silent and they stay full precision.
            skipped_cactus_layers = [
                name
                for name, module in model.named_modules()
                if _is_plain_qat_linear(module)
                and module.in_features >= group_size
                and module.in_features % group_size != 0
            ]
            if skipped_cactus_layers:
                preview = ", ".join(skipped_cactus_layers[:8])
                if len(skipped_cactus_layers) > 8:
                    preview += f", ... ({len(skipped_cactus_layers) - 8} more)"
                warnings.warn(
                    f"Unsloth: qat_scheme='cactus' uses PerGroup({group_size}) "
                    "which requires in_features to be divisible by "
                    f"{group_size}. The following Linear layers will be kept "
                    f"in full precision during QAT: {preview}",
                    stacklevel = 2,
                )
            torchao_config = TorchAOConfig(
                qat_scheme = qat_scheme,
                base_config_and_filter_fns = [(base_config, filter_fn)],
            )
        else:
            raise ValueError(f"Unexpected QAT scheme {qat_scheme}")
        assert torchao_config is not None, f"TorchAOConfig was not set for {qat_scheme}"
        # Built here from the scheme name, so save-time export hints may assume its exact recipe.
        torchao_config._unsloth_builtin_recipe = True
        _exclude_lora_adapters_from_qat(model, torchao_config)
    else:
        torchao_config = qat_scheme

    inner_model = model
    while hasattr(inner_model, "model"):
        inner_model._torchao_config = torchao_config
        inner_model = inner_model.model
    inner_model._torchao_config = torchao_config

    if torchao_config.prequantization_transform is not None:
        torchao_config.prequantization_transform(model)
    _exclude_unsupported_qat_embeddings(model, torchao_config)
    require_grads_owners = _require_grads_owners(model)
    all_embeddings = {
        fqn: m for fqn, m in model.named_modules() if isinstance(m, torch.nn.Embedding)
    }
    unowned_require_grads = _unowned_require_grads_hooks(all_embeddings)
    embedding_subclasses = _embedding_subclasses(model)
    _check_offloaded_embeddings(embedding_subclasses, torchao_config.base_config_and_filter_fns)
    _qat_grouped_linear_guard(model, torchao_config)
    for base_config, filter_fn in torchao_config.base_config_and_filter_fns:
        quantize_(model, QATConfig(base_config, step = "prepare"), filter_fn = filter_fn)
    _restore_fake_quantized_embedding_subclasses(model, embedding_subclasses)
    _reinstall_input_require_grads(require_grads_owners)
    _reregister_unowned_require_grads_hooks(model, all_embeddings, unowned_require_grads)
    _patch_microscaling_qat_forwards(model)
    # fp8 fake quant backward: torchao rounds the gradient to float8 (zero / NaN); see _qat_fp8_ste.py.
    from ._qat_fp8_ste import install_float8_fake_quant_ste, keep_qat_dtype_tables_traceable

    keep_qat_dtype_tables_traceable()
    install_float8_fake_quant_ste(model)
    # torchao swaps only Linear / Embedding: packed 3-D MoE expert stacks get their own weight fake quant.
    from .qat_expert_stacks import prepare_expert_stacks_for_qat
    from ._qat_lora_merged import (
        install_qat_lora_merged,
        qat_lora_mode_from_legacy,
        resolve_qat_lora_mode,
    )

    # get_peft_model defaults to "auto" (merged); direct callers keep base-only QAT unless they ask.
    lora_mode = qat_lora_mode_from_legacy(lora_mode, lora_merged)
    lora_mode = resolve_qat_lora_mode(lora_mode, default = lora_default)
    if lora_mode == "auto":
        from .qat_expert_stacks import merged_expert_stacks_refusal

        # "auto" falls back to base-only QAT where merged training cannot apply; "merged" raises below.
        refusal = merged_expert_stacks_refusal(model, torchao_config)
        if refusal is not None:
            warnings.warn(
                "Unsloth: QAT trains the base only (qat_lora_mode = 'base'), since merged QAT-LoRA cannot "
                f"train this model's MoE expert stacks: {refusal}.",
                stacklevel = 2,
            )
            lora_mode = "base"
    # Merged QAT-LoRA: LoRA-adapted frozen stacks train on Q(W + delta) (models/_qat_lora_merged_experts.py).
    # A distilling model's teacher is its 16-bit base: refuse before the in-place rounding of frozen stacks.
    expert_stacks = prepare_expert_stacks_for_qat(
        model,
        torchao_config,
        lora_merged = lora_mode != "base",
        refuse_rounding = "qat_distill"
        if getattr(model, "_unsloth_qat_distill", None) is not None
        else None,
    )
    if lora_mode != "base":
        # Before the memo and the in-place rounding: both treat the base weight as the quantized one.
        from ._qat_lora_merged_experts import lora_merged_expert_stack_count
        merged = install_qat_lora_merged(
            model, strict = lora_mode == "merged"
        ) + lora_merged_expert_stack_count(model)
        if merged:
            print(
                f"Unsloth: QAT trains the merged weight Q(W + s * B @ A) on {merged} LoRA layers, so the "
                "quantized merged export is the trained model. qat_lora_mode = 'base' fake quantizes the "
                "frozen base only (quantized base + 16-bit adapter serving)."
            )
        elif lora_mode == "merged":
            warnings.warn(
                "Unsloth: qat_lora_mode = 'merged' found no LoRA layer over a fake quantized base; "
                "QAT trains the base only.",
                stacklevel = 2,
            )
    from ._qat_weight_memo import install_qat_weight_memo

    install_qat_weight_memo(model)
    _record_qat_engagement(model, torchao_config, expert_stacks)
    from ._qat_round import round_frozen_qat_weights

    # A distilling model's teacher is its 16-bit base: keep the base weights off the QAT grid.
    if getattr(model, "_unsloth_qat_distill", None) is None:
        round_frozen_qat_weights(model)

    return model


def _qat_grouped_linear_guard(model, torchao_config):
    """Persist the grouped-Linear exclusion in `torchao_config`, which convert and export read again."""
    try:
        from .grouped_linear_lora import is_grouped_linear
    except Exception:
        return
    grouped = [
        (name, module)
        for name, module in model.named_modules()
        if not _is_lora_adapter_name(name) and is_grouped_linear(module)
    ]
    if not grouped:
        return
    pairs = list(torchao_config.base_config_and_filter_fns)
    token = _QAT_GROUPED_SELECTABLE.set(True)
    try:
        changed = sorted(
            name
            for name, module in grouped
            if any(_SkipGroupedLinears(filter_fn)(module, name) for _, filter_fn in pairs)
        )
    finally:
        _QAT_GROUPED_SELECTABLE.reset(token)
    torchao_config.base_config_and_filter_fns = [
        (base_config, _SkipGroupedLinears(filter_fn)) for base_config, filter_fn in pairs
    ]
    if changed:
        scheme = getattr(torchao_config, "qat_scheme", None)
        warnings.warn(
            f"Unsloth: qat_scheme='{scheme if isinstance(scheme, str) else 'custom'}' keeps these grouped "
            "(block-diagonal) Linear layers in full precision: "
            + ", ".join(changed[:8])
            + (f", ... ({len(changed) - 8} more)" if len(changed) > 8 else ""),
            stacklevel = 3,
        )


def _record_qat_engagement(
    model,
    torchao_config,
    expert_stacks = 0,
):
    """Store how many layers (plus packed MoE expert stacks) QAT fake-quantizes on the model
    (unsloth.precision.engaged); under UNSLOTH_STRICT_ENGAGE=1 a scheme that wrapped nothing raises instead of
    training unquantized."""
    from ..precision import record, require

    scheme = getattr(torchao_config, "qat_scheme", None)
    name = "qat:" + (scheme if isinstance(scheme, str) else "custom")
    count = sum(1 for m in model.modules() if "FakeQuantized" in type(m).__name__) + expert_stacks
    record(model, name, count)
    why = "no Linear / Embedding layer matched the scheme's filters"
    if not require(name, count, why):
        warnings.warn(
            f"Unsloth: qat_scheme = {scheme if isinstance(scheme, str) else 'custom'!r} fake-quantizes no layer "
            f"of this model ({why}, e.g. in_features below the scheme's group size), so training runs without "
            "QAT. UNSLOTH_STRICT_ENGAGE=1 raises instead.",
            stacklevel = 3,
        )


def patch_hf_quantizer():
    def make_trainable(self):
        return True

    try:
        from transformers.quantizers.quantizer_finegrained_fp8 import (
            FineGrainedFP8HfQuantizer,
        )
        FineGrainedFP8HfQuantizer.is_trainable = property(make_trainable)
        FineGrainedFP8HfQuantizer.is_qat_trainable = property(make_trainable)
    except Exception as e:
        logger.warning(f"Failed to patch FineGrainedFP8HfQuantizer. Error {e}")

    try:
        from transformers.quantizers.quantizer_fbgemm_fp8 import FbgemmFp8HfQuantizer
        FbgemmFp8HfQuantizer.is_trainable = property(make_trainable)
        FbgemmFp8HfQuantizer.is_qat_trainable = property(make_trainable)
    except Exception as e:
        logger.warning(f"Failed to patch FbgemmFp8HfQuantizer. Error {e}")

    try:
        from transformers.quantizers.quantizer_torchao import TorchAoHfQuantizer
        TorchAoHfQuantizer.is_trainable = property(make_trainable)
        TorchAoHfQuantizer.is_qat_trainable = property(make_trainable)
    except Exception as e:
        logger.warning(f"Failed to patch TorchAoHfQuantizer. Error {e}")


patch_hf_quantizer()

# DoRA: PEFT rebuilds the dense B @ A update per forward for the row norm; use the rank-r factored identity instead.
from ..kernels.dora import patch_peft_dora_factored_norm
from ..kernels import dequant_cache as _dequant_cache
from ..kernels.dequant_cache import vllm_engine_loaded as _vllm_engine_loaded

patch_peft_dora_factored_norm()


def _fp8_checkpoint_dequantizes_below_sm89():
    # transformers 5.x dequantizes FP8 below sm89 (same release added `dequantize`); 4.57.x raises.
    try:
        from transformers.utils.quantization_config import FineGrainedFP8Config
    except Exception:
        return False
    try:
        return "dequantize" in inspect.signature(FineGrainedFP8Config.__init__).parameters
    except (TypeError, ValueError):
        return False


def verify_fp8_support_if_applicable(
    model_config,
    fast_inference = False,
    keep_fp8_experts = False,
):
    quant_method = get_quant_type(model_config)
    if quant_method == "fbgemm_fp8" and DEVICE_TYPE not in ("cuda", "xpu"):
        raise ValueError(
            f"Unsloth: FBGEMM FP8 quantization is only supported on CUDA and XPU GPUs. You are using {DEVICE_TYPE}."
        )
    # ROCm: Unsloth's FP8 kernels pick the Triton fp8e4nv path, the gfx11 byte decoder or the torch dequant
    # per device (unsloth/kernels/fp8.py), so a fine-grained FP8 checkpoint loads like on an Ada / Hopper GPU.
    if quant_method == "fp8" and DEVICE_TYPE not in ("cuda", "xpu", "hip"):
        raise ValueError(
            f"Unsloth: FP8 quantization is only supported on CUDA, ROCm and XPU GPUs. You are using {DEVICE_TYPE}."
        )
    if quant_method == "fp8" and DEVICE_TYPE == "hip" and fast_inference:
        # The vLLM handoff (weight export, FNUZ scales, MoE preflight) is CUDA-only for FP8 checkpoints today.
        raise ValueError(
            "Unsloth: FP8 checkpoints load on AMD ROCm GPUs with fast_inference = False; "
            "fast_inference (vLLM) with FP8 weights is not supported on ROCm yet."
        )

    if DEVICE_TYPE == "cuda":
        major_version, minor_version = torch.cuda.get_device_capability()
        if quant_method == "fbgemm_fp8" and major_version < 9:
            # L4 has FP8 as a data type but no fbgemm support yet, except block quantized, where torchao kernels are the fallback.
            raise ValueError(
                f"Unsloth: FBGEMM FP8 quantization is only supported on H100 and higher GPUs. L4 is not supported. You are using {torch.cuda.get_device_name()}. Refer to https://developer.nvidia.com/cuda-gpus for more details."
            )
        if quant_method == "fp8" and major_version * 10 + minor_version < 89:
            # Only vLLM keeps FP8 weights; transformers dequantizes them.
            if not fast_inference and keep_fp8_experts:
                logger.warning_once(
                    f"Unsloth: {torch.cuda.get_device_name()} has no FP8 compute (compute capability 8.9 or higher); this checkpoint's FP8 MoE experts stay FP8 and are decoded inside Unsloth's grouped GEMM. This saves memory but is slower per step than 16-bit experts."
                )
                return
            if not fast_inference and _fp8_checkpoint_dequantizes_below_sm89():
                logger.warning_once(
                    f"Unsloth: {torch.cuda.get_device_name()} has no FP8 compute (compute capability 8.9 or higher), so this FP8 checkpoint is dequantized to 16-bit on load."
                )
                return
            raise ValueError(
                f"Unsloth: FP8 quantization is only supported on L4 and higher GPUs with compute capability 8.9 or higher. You are using {torch.cuda.get_device_name()}. Refer to https://developer.nvidia.com/cuda-gpus for more details."
            )


def _get_inference_mode_context_manager(model: torch.nn.Module):
    """A torchao-quantized state dict hits "Cannot set version_counter for inference tensor" on ops like aten.t() under inference mode, a PyTorch bug affecting all tensor subclasses (pytorch/pytorch#164872), so use `torch.no_grad()` in that case and `torch.inference_mode()` otherwise."""
    torchao_config = getattr(model, "torchao_config", None)
    if torchao_config is not None and torchao_config.qat_scheme is None:
        return torch.no_grad()
    # FSDP keeps the parameters it all-gathers for one forward and reuses them in the next, so a
    # gather under inference mode poisons the training step: "Inference tensors cannot be saved
    # for backward" (unsloth#3551). TRL generates under no_grad for the same reason.
    import os, sys

    if os.environ.get("ACCELERATE_USE_FSDP", "").strip().lower() in ("1", "true", "yes", "on"):
        return torch.no_grad()
    if os.environ.get("FSDP_VERSION", "").strip() not in ("", "0"):
        return torch.no_grad()
    # Unsloth's native FSDP2 (UNSLOTH_FSDP2=1 under torchrun) exports neither variable, so accelerate
    # does not wrap the model again: read its launch flag, and the mark shard_model leaves on the root.
    _fsdp2 = os.environ.get("UNSLOTH_FSDP2", "").strip().lower()
    if _fsdp2 in ("1", "true", "yes", "on", "native"):
        try:
            if int(os.environ.get("WORLD_SIZE", "1")) > 1:
                return torch.no_grad()
        except ValueError:
            pass
    for _m in (model, getattr(model, "module", None), getattr(model, "_orig_mod", None)):
        if _m is not None and getattr(_m, "_unsloth_fsdp2_native", False) is True:
            return torch.no_grad()
    accelerate_state = sys.modules.get("accelerate.state", None)
    shared_state = getattr(
        getattr(accelerate_state, "AcceleratorState", None), "_shared_state", None
    )
    if isinstance(shared_state, dict) and "FSDP" in str(shared_state.get("distributed_type", "")):
        return torch.no_grad()
    # ZeRO-3 reuses gathered persistent params (same poisoning); a known stage below 3 does not.
    deepspeed = os.environ.get("ACCELERATE_USE_DEEPSPEED", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ) or (
        isinstance(shared_state, dict)
        and "DEEPSPEED" in str(shared_state.get("distributed_type", ""))
    )
    if deepspeed:
        # Inline, not a helper: rl_replacements copies only this function into the GRPO trainer.
        stages = []
        hf_deepspeed = sys.modules.get("transformers.integrations.deepspeed", None)
        try:
            if hf_deepspeed is not None and hf_deepspeed.is_deepspeed_zero3_enabled():
                stages.append(3)
        except Exception:
            pass
        plugins = shared_state.get("deepspeed_plugins") if isinstance(shared_state, dict) else None
        if plugins is not None and not isinstance(plugins, dict):
            plugins = {"default": plugins}
        for plugin in (plugins or {}).values():
            if not getattr(plugin, "selected", True):
                continue
            # A config file's stage lives in hf_ds_config; zero_stage defaults to 2 regardless.
            stage = getattr(getattr(plugin, "hf_ds_config", None), "_stage", None)
            if not isinstance(stage, int) or stage < 0:
                stage = getattr(plugin, "zero_stage", None)
            stages.append(stage)
        env_stage = os.environ.get("ACCELERATE_DEEPSPEED_ZERO_STAGE", "").strip()
        if env_stage.isdigit():
            stages.append(int(env_stage))
        stages = [stage for stage in stages if isinstance(stage, int) and stage >= 0]
        if not stages or 3 in stages:
            return torch.no_grad()
    try:
        first = next(iter(model.parameters()), None)
    except Exception:
        first = None
    if first is not None and hasattr(first, "ds_id"):
        return torch.no_grad()
    return torch.inference_mode()


_HF_TOKEN_LOGIN_LOCK = threading.RLock()


def _saved_hf_token_without_oidc() -> Optional[str]:
    """Read persistent Hub credentials without resolving a workflow OIDC identity."""
    try:
        from huggingface_hub.utils import _auth
    except Exception:
        return None

    getters = [getattr(_auth, "_get_token_from_environment", None)]
    getters.append(
        getattr(_auth, "_get_token_from_file_refreshed", None)
        or getattr(_auth, "_get_token_from_file", None)
    )
    getters.append(getattr(_auth, "_get_token_from_google_colab", None))
    for getter in getters:
        if getter is None:
            continue
        try:
            saved_token = getter()
        except Exception:
            continue
        if saved_token is not None:
            return saved_token
    return None


def hf_login(token: Optional[str] = None) -> Optional[str]:
    with _HF_TOKEN_LOGIN_LOCK:
        if token is False:
            return token
        if token is None:
            try:
                from huggingface_hub import get_token
                return get_token()
            except:
                return None
        saved_token = _saved_hf_token_without_oidc()
        if saved_token is None:
            try:
                from huggingface_hub import login
                login(token = token)
            except Exception as e:
                logger.info(f"Failed to login to huggingface using token with error: {e}")
        return token


def _check_block_swap(model_or_config):
    if BlockSwap is None:
        raise ImportError(
            "Unsloth: offload_layers needs a newer unsloth_zoo. "
            "Run `pip install --upgrade unsloth_zoo`."
        )
    if is_moe_model(model_or_config):
        print(
            "Unsloth: offload_layers on an MoE model copies every expert across PCIe "
            "while only the routed ones compute, so steps can be copy-bound."
        )
    if not torch.cuda.is_available():
        # Prefetch runs on CUDA/HIP streams; XPU, NPU and CPU have none.
        raise ValueError("Unsloth: offload_layers needs a CUDA or ROCm GPU.")
    if is_integrated_unified_memory_gpu():
        raise ValueError(
            "Unsloth: offload_layers has nothing to swap to on a unified-memory "
            "GPU; host and device already share the same RAM."
        )


def _new_block_swap(layers, n, *args, placement, **kwargs):
    if args and args[0] == "auto" and not hasattr(BlockSwap, "stats"):
        # unsloth_zoo before prefetch_depth = "auto" takes a count only.
        args = (2,) + args[1:]
    try:
        return BlockSwap(layers, n, *args, placement = placement, **kwargs)
    except TypeError as e:
        if "placement" not in str(e):
            raise
        # unsloth_zoo before placement support always swaps the last n.
        return BlockSwap(layers, n, *args, **kwargs)


def legacy_offload_layers(kwargs, offload_layers = None):
    """`offload_layers`, or its original name `block_swap_layers` from `kwargs` when it was not given (0 = off)."""
    legacy = kwargs.pop("block_swap_layers", None)
    if offload_layers is None:
        offload_layers = 0 if legacy is None else legacy
    if offload_layers is False:
        # False always meant off; only True is ambiguous.
        offload_layers = 0
    if offload_layers != "auto" and (
        isinstance(offload_layers, bool)
        or not isinstance(offload_layers, int)
        or offload_layers < 0
    ):
        raise ValueError(
            f"Unsloth: offload_layers must be a layer count (0 = off) or 'auto', not {offload_layers!r}."
        )
    return offload_layers


def prefetch_depth_arg(kwargs):
    """get_peft_model(prefetch_depth = k | "auto"): layers fetched ahead of the one running (default 2)."""
    depth = kwargs.pop("prefetch_depth", 2)
    if depth != "auto" and (isinstance(depth, bool) or not isinstance(depth, int) or depth < 1):
        raise ValueError(f"Unsloth: prefetch_depth must be 1 or more, or 'auto', not {depth!r}.")
    return depth


def refuse_block_swap_load(offload_layers, reason):
    """A load-to-host restriction: `"auto"` falls back to loading onto the GPU (0), a count raises."""
    if offload_layers == "auto":
        print(
            f"Unsloth: offload_layers = 'auto' loads every layer onto the GPU: loading into host RAM {reason}"
        )
        return 0
    raise ValueError(f"Unsloth: from_pretrained(offload_layers = ...) {reason}")


def block_swap_load_device(device_map):
    """The one CUDA card a load puts every layer on, else None: loading to host fetches onto one card."""
    if DEVICE_TYPE_TORCH != "cuda" or not torch.cuda.is_available():
        return None
    target = device_map
    if isinstance(device_map, dict):
        if len(set(device_map.values())) != 1:
            return None
        target = next(iter(device_map.values()))
    if target is None or target in ("auto", "balanced", "balanced_low_0", "sequential"):
        return torch.cuda.current_device() if torch.cuda.device_count() == 1 else None
    try:
        target = torch.device("cuda", target) if isinstance(target, int) else torch.device(target)
    except (RuntimeError, TypeError, ValueError):
        return None
    if target.type != "cuda":
        return None
    return target.index if target.index is not None else torch.cuda.current_device()


def begin_block_swap_load(
    offload_layers,
    device_map,
    embeddings = False,
):
    """from_pretrained(offload_layers = N) on any architecture: the context the weight load runs in,
    moving N decoder layers (and with `embeddings`, the large extra token tables) to host RAM as each
    finishes loading. nullcontext when N is 0."""
    if not offload_layers and not embeddings:
        return contextlib.nullcontext()
    if embeddings:
        context = load_layers_to_host(offload_layers, placement = "spread", embeddings = True)
    else:
        context = load_layers_to_host(offload_layers, placement = "spread")
    if isinstance(device_map, dict) and len(set(device_map.values())) > 1:
        return _hold_host_layers_through_dispatch(context)
    return context


@contextlib.contextmanager
def _hold_host_layers_through_dispatch(context):
    """A map over several cards is dispatched by accelerate after the load, and its AlignDevicesHook.init_hook would
    move the layers already in host RAM back onto their mapped card (the swap's home card). Skip only that move: the
    hook still routes their inputs to that card, where the swap streams the weights."""
    with context as state:
        try:
            from accelerate.hooks import AlignDevicesHook
        except ImportError:
            yield state
            return
        original = AlignDevicesHook.init_hook

        @functools.wraps(original)
        def init_hook(self, module):
            layers = getattr(state, "layers", None)
            if not self.offload and layers is not None:
                held = [layers[i] for i in getattr(state, "done", ())]
                held += list(getattr(state, "embeddings", None) or ())
                if any(module is sub for owner in held for sub in owner.modules()):
                    return module
            return original(self, module)

        AlignDevicesHook.init_hook = init_hook
        try:
            yield state
        finally:
            AlignDevicesHook.init_hook = original


def auto_plan_depth(prefetch_depth):
    """The slot pool a swap built at `prefetch_depth` starts with, which an auto plan must reserve:
    "auto" begins one slot ahead on a zoo that adapts, at the fixed 2 on one that does not."""
    if prefetch_depth != "auto":
        return prefetch_depth
    return 1 if hasattr(BlockSwap, "stats") else 2


def planned_prefetch_depth(device_map_planner_kwargs, auto_depth = None):
    # Must equal the depth "auto" sized the slot pool with (auto_depth where it fell back).
    depth = (device_map_planner_kwargs or {}).get("prefetch_depth", auto_depth or 2)
    return depth if depth == "auto" else int(depth)


def _block_swap_targets(model, lora_config, swapped):
    if lora_config is None:
        return True
    from copy import copy
    from peft.tuners.tuners_utils import (
        _maybe_include_all_linear_layers,
        check_target_module_exists,
    )

    config = _maybe_include_all_linear_layers(copy(lora_config), model)
    return any(
        check_target_module_exists(config, name)
        and any(id(param) in swapped for param in module.parameters())
        for name, module in model.named_modules()
    )


def block_swap_shaped(
    model,
    init_lora_weights = True,
    use_dora = False,
    modules_to_save = None,
    lora_config = None,
    loading_adapter = False,
):
    swapper = getattr(model, "_unsloth_block_swap", None)
    use_dora = getattr(lora_config, "use_dora", use_dora)
    modules_to_save = getattr(lora_config, "modules_to_save", modules_to_save)
    use_kasa = getattr(lora_config, "kasa_config", None) is not None
    init = init_lora_weights.lower() if isinstance(init_lora_weights, str) else None
    # A swapped block's next fetch undoes base rewrites; MiCA reads the base, which an evicted placeholder can't serve.
    rewrites = init is not None and (
        init.split("_niter_")[0] in RESIDUAL_INIT_LORA_WEIGHTS or init.startswith("astra")
    )
    if swapper is not None and (rewrites or init == "mica"):
        swapped = {
            id(param)
            for block in getattr(swapper, "blocks", ())
            if rewrites or not block.resident
            for param in block.params
        }
        if swapped and _block_swap_targets(model, lora_config, swapped):
            raise ValueError(
                f"Unsloth: `init_lora_weights = {init_lora_weights!r}` "
                + ("rewrites" if rewrites else "reads")
                + " the base weights of its target layers, but from_pretrained(offload_layers = ...) "
                "moved them to host memory. Load without offload_layers and pass "
                "get_peft_model(offload_layers = ...) instead, which swaps the layers after the init."
            )
    if use_dora or use_kasa or modules_to_save:
        evicted = {
            id(param)
            for block in getattr(swapper, "blocks", ())
            if not block.resident
            for param in block.params
        }
        if evicted and (use_dora or use_kasa):
            if _block_swap_targets(model, lora_config, evicted):
                variant = "DoRA" if use_dora else "KaSA"
                raise ValueError(
                    f"Unsloth: {variant} needs real base weights to initialize, "
                    "but offload_layers evicted its targets. Load without offload_layers."
                )
        if evicted and modules_to_save and not loading_adapter:
            for name, module in model.named_modules():
                if any(name.endswith(target) for target in modules_to_save) and any(
                    id(param) in evicted for param in module.parameters()
                ):
                    raise ValueError(
                        f"Unsloth: modules_to_save needs the real weights of '{name}', "
                        "but offload_layers evicted them. Load without offload_layers."
                    )
    # PiSSA, OLoRA, LoftQ, CorDA, MiCA... read the weights: a placeholder would silently init them from zeros.
    # EVA only zeroes lora_B here; its activation pass runs after get_peft_model, through the swap.
    if swapper is None or init_lora_weights not in (True, False, "gaussian", "eva"):
        return contextlib.nullcontext()
    shaped = getattr(swapper, "shaped", None)
    return shaped() if shaped is not None else _block_swap_shaped_fallback(swapper)


@contextlib.contextmanager
def _block_swap_shaped_fallback(swapper):
    held = []
    try:
        try:
            for b in swapper.blocks:
                if not b.resident:
                    for p, e, sig in zip(b.params, b.empties, b.sig):
                        held.append((b, p, e))
                        p.data = e.new_zeros(()).expand(sig[0])
        except AttributeError:
            pass
        yield
    finally:
        # A block fetched inside the context holds real weights now: leave it.
        for b, p, e in held:
            if not b.resident:
                p.data = e


def finish_block_swap_load(
    model,
    state,
    prefetch_depth = 2,
    auto = False,
):
    """Install the swap over the layers `begin_block_swap_load` moved, once the loader is done
    patching (their host copies are what the slot pool streams). `auto`: the count came from
    offload_layers = "auto", so get_peft_model may re-plan it once the adapters are known."""
    if state is None or getattr(state, "layers", None) is None or not state.indices:
        return None
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    weight = getattr(head, "weight", None)
    device = weight.device if weight is not None and weight.device.type == "cuda" else None
    if device is None:
        # Headless backbones (AutoModel): a retained layer names the card, which need not be the current one.
        swapped = set(state.indices)
        device = next(
            (
                p.device
                for i, layer in enumerate(state.layers)
                if i not in swapped
                for p in layer.parameters()
                if p.device.type == "cuda"
            ),
            None,
        )
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    swapper = _new_block_swap(
        state.layers, state.indices, prefetch_depth, device = device, placement = "spread"
    )
    state.layers._unsloth_block_swap = swapper
    model._unsloth_block_swap = swapper
    if auto and swapper is not None:
        model._unsloth_offload_layers_load_auto = prefetch_depth
    return swapper


# loader_utils.OFFLOAD_EMBEDDING_AUTO; loader_utils imports this module, so not imported from there.
_OFFLOAD_EMBEDDING_AUTO = "auto"


def _offload_embedding_for_room(model, require_frozen = True):
    """Move the input-side embeddings lm_head does not share to host RAM, unless the caller passed
    offload_embedding = False. After get_peft_model they must also be frozen."""
    if getattr(model, "_unsloth_offload_embedding_mode", _OFFLOAD_EMBEDDING_AUTO) is False:
        return False
    from .vision import offload_spare_embeddings

    return offload_spare_embeddings(model, require_frozen = require_frozen) > 0


# Attach-time "auto" plans for the notebooks' batch size until the trainer re-plans with its own.
_AUTO_OFFLOAD_BATCH_SIZE = 2


def _optimizer_state_bytes_per_param(optim):
    """Optimizer state bytes per trainable parameter, grad excluded; paged 32-bit states are charged as resident."""
    name = str(getattr(optim, "value", optim) or "").lower()
    if "8bit" in name or "8_bit" in name:
        return 3 if "ademamix" in name else 2
    if "4bit" in name:
        return 1
    if "fp8" in name:
        return 2
    if "galore" in name or "apollo" in name:
        return 12
    if "paged" in name:
        return 12 if "ademamix" in name else 4 if "lion" in name else 8
    if "ademamix" in name:
        return 16
    if "lomo" in name or "adafactor" in name:
        return 4
    if any(k in name for k in ("muon", "sgd", "rmsprop", "adagrad", "lion")):
        return 8
    return 12


def _state_size_module():
    from ..optimizers import state_size
    return state_size


def _optimizer_state_bytes(
    params,
    optim,
    model = None,
    args = None,
    options = None,
):
    """4-bit / fp8 AdamW and Muon are priced per tensor by state_size: small or unaligned tensors keep fp32 state."""
    name = str(getattr(optim, "value", optim) or "").strip().lower()
    muon = name in ("muon", "muon_8bit")
    if "4bit" in name or "fp8" in name or muon:
        try:
            state_size = _state_size_module()
            kw = dict(model = model, args = args, options = options)
            total = state_size.total_state_bytes("muon" if muon else name, params, **kw)
            if total is not None and muon:
                total += state_size.muon_workspace_bytes(params, **kw)
        except Exception:
            total = None
        if total is not None:
            return int(total)
    per = _optimizer_state_bytes_per_param(name)
    if "rmsprop" in name and per == 8 and options:
        # torch RMSprop: momentum_buffer with momentum > 0, grad_avg when centered (fp32 each).
        per += 4 * bool(options.get("momentum", 0)) + 4 * bool(options.get("centered", False))
    return sum(p.numel() for p in params) * per


def _load_plan_left_out_expert_lora(model):
    """True when the load found no count that fits expert-stack LoRA, so it priced only dense-linear adapters."""
    return any(getattr(m, EXPERT_LORA_NOTE_ATTR, None) for m in _wrapper_chain(model))


def _optimizer_outgrows_load_plan(
    model,
    optim,
    args = None,
    options = None,
):
    name = str(getattr(optim, "value", optim) or "").strip().lower()
    if not name:
        return False
    params = [p for p in model.parameters() if p.requires_grad]
    return _optimizer_state_bytes(params, name, model, args, options) > _optimizer_state_bytes(
        params, "adamw_8bit"
    )


def _outgrows_load_plan(model, rows, seq_len):
    """True for a forward of more tokens than the _AUTO_OFFLOAD_BATCH_SIZE rows every "auto" plan leaves room for."""
    if training_step_bytes is None or not rows:
        return False
    planned = getattr(model, "max_seq_length", None) or 2048
    return rows * (seq_len or planned) > _AUTO_OFFLOAD_BATCH_SIZE * planned


def _training_reserve_bytes(
    model,
    seq_len = None,
    trainable = True,
    batch_size = None,
    optim = None,
    args = None,
    options = None,
    step_only = False,
):
    """(bytes a plan keeps free for a training step, seq_len). `step_only`: what the step itself takes, without the
    margin a plan adds."""
    # Before get_peft_model every param still says requires_grad.
    extra = 0
    if trainable:
        params = [p for p in model.parameters() if p.requires_grad]
        extra = sum(p.numel() * p.element_size() for p in params)
        from ..optimizers.bf16_stochastic_rounding import optim_rounds_bf16

        if getattr(model, "_unsloth_expert_lora_room", 0) and optim_rounds_bf16(optim, args):
            extra -= sum(
                p.numel() * 4
                for p in params
                if getattr(p, "_unsloth_auto_bf16_lora", False) and p.element_size() == 4
            )
        extra += _optimizer_state_bytes(params, optim, model, args, options)
    seq_len = seq_len or getattr(model, "max_seq_length", None) or 2048
    estimate, known = estimate_training_reserve_bytes, {}
    if step_only:
        estimate = training_step_bytes
    elif _outgrows_load_plan(model, batch_size, seq_len):
        known = {"known_batch": True}
    reserve = estimate(
        model.config, seq_len, batch_size = batch_size or 1, extra_bytes = extra, **known
    )
    return reserve, seq_len


from .._gc_kwargs import _skip_aware_flag, _gc_keep_layers_env
from ._residual_width import residual_stream_width


def _gc_keep_max_bytes(device = None):
    """Byte cap on "auto"'s kept activations: GB, or "N%" of the card's memory. Explicit counts are not capped."""
    value = os.environ.get("UNSLOTH_GC_KEEP_MAX_GB", "").strip().lower()
    if value == "":
        return None
    try:
        if value.endswith("%"):
            share = float(value[:-1]) / 100.0
            total = int(torch.cuda.get_device_properties(device).total_memory)
            return max(0, int(total * share))
        return max(0, int(float(value) * 2**30))
    except Exception:
        logger.warning(
            f"Unsloth: UNSLOTH_GC_KEEP_MAX_GB = {value!r} is not a number of GB or a percentage; ignored."
        )
        return None


def _local_numel(t):
    """Elements this rank holds: an FSDP2 DTensor's numel() is the global size, its shard is local."""
    local = getattr(t, "_local_tensor", None)
    return (local if isinstance(local, torch.Tensor) else t).numel()


def _foreign_cuda_bytes(device):
    """Device memory held outside this process's caching allocator (other processes, CUDA contexts)."""
    try:
        free, total = torch.cuda.mem_get_info(device)
        return max(total - free - torch.cuda.memory_reserved(device), 0)
    except Exception:
        return 0


def _shares_host_memory(device):
    """Integrated GPU (AMD APU, or NVIDIA DGX Spark / Jetson on Linux) whose device memory is host RAM, so any
    program's allocations lower free memory. An APU with a large BIOS carve-out has memory of its own."""
    import platform, sys
    try:
        if device.type != "cuda":
            return False
        if not getattr(torch.version, "hip", None):
            # RTX Spark on Windows: half the RAM is set aside for the GPU, and host programs do not lower CUDA's free
            # memory (measured: 109.5 of 109.7 GiB free with 13 GiB of host RAM in use).
            if sys.platform == "win32" or "microsoft" in platform.release().lower():
                return False
            if is_rocm_torch(torch):
                return False  # a ROCm build that hides its version: its carve-out would not be read
        from unsloth_zoo.integrated_device import device_shares_host_memory

        index = torch.cuda.current_device() if device.index is None else device.index
        return bool(device_shares_host_memory(index))
    except Exception:
        return False


def _default_checkpoint_skip_allowed(distributed_ok = False):
    """checkpoint_skip_layers left unset plans "auto" by default only for one process on one CUDA GPU with no
    vLLM engine sharing the card (its standby mode hands memory back and takes it again). distributed_ok: also
    under torchrun, with plain DDP, tensor parallel, context parallel, pipeline parallel, FSDP2 or expert parallel
    (_AutoCheckpointSkip._default_layout). UNSLOTH_GC_KEEP_LAYERS_DDP = 0 turns off all distributed defaults;
    _TP / _CP / _PP / _FSDP2 / _EP = 0 turn off one layout."""
    if not torch.cuda.is_available():
        return False
    if _vllm_engine_loaded():
        return False
    if distributed_ok and os.environ.get("UNSLOTH_GC_KEEP_LAYERS_DDP", "1").strip() == "0":
        distributed_ok = False
    for key in ("WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        try:
            if int(os.environ.get(key, "1")) > 1 and not distributed_ok:
                return False
        except ValueError:
            return False
    dist = getattr(torch, "distributed", None)
    try:
        if (
            not distributed_ok
            and dist is not None
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            return False
    except Exception:
        return False
    return True


def _pipeline_stand_in(layer):
    """A pipeline parallel pass-through for a decoder layer another stage owns (never checkpointed, no weights)."""
    return bool(getattr(layer, "_unsloth_pipeline_stand_in", False))


def _stores_shared_kv(layer):
    """Stores K/V for later layers (store_full_length_kv); must stay checkpointed or readers' reentrant recompute nests backward."""
    return getattr(getattr(layer, "self_attn", None), "store_full_length_kv", False) is True


def _fsdp2_sharded(model):
    try:
        from torch.distributed.fsdp import FSDPModule
    except ImportError:
        try:
            from torch.distributed._composable.fsdp import FSDPModule
        except ImportError:
            return False
    try:
        return any(isinstance(module, FSDPModule) for module in model.modules())
    except Exception:
        return False


class _AutoCheckpointSkip:
    """Plan checkpoint skips from measured memory, using the smallest count across ranks.
    One process: each training forward re-sizes the count for its batch shape within the same budget.
    quiet (the unset default): refusals print nothing; stands down if vLLM or a process group appears.
    Multimodal inputs must stay within max_seq_length. Pipeline stages each size their own layers, after the first
    optimizer step.
    """

    MARGIN = 1 << 30
    FRACTION = 0.75
    # A failed step ends the run / is retried unless accumulated gradients already changed / is always retried.
    RETRY_NO, RETRY_MOSTLY, RETRY_ALWAYS = 0, 1, 2
    _warned_no_cuda = False
    LIVE = None  # WeakSet of installed planners (checkpoint_skip_pending)

    def __init__(
        self,
        model,
        layers,
        probe,
        quiet = False,
    ):
        self.model = model
        self.quiet = quiet
        self.sizing = None
        self.applied = None
        self.forwards = 0
        self.dynamic = True
        self.planned = 0
        self.backward_seen = False
        self.foreign = None
        self.forwards_seen = -1
        self.forward_count = None
        self.layers = layers
        self.probe = probe
        self.handles = []
        self.started = None
        self.no_grad_forward = False
        self.unchecked = (
            set()
        )  # layers run unchecked in the first forward under non-reentrant checkpointing
        self.non_reentrant = False
        self.checkpointed = (
            set()
        )  # layers with checkpointing on when the first training forward starts
        self.before = None
        self.measured = set()
        self.calls = {}  # forward calls per eligible layer in the planning forward (looped models call some again)
        self.layer_bytes = None
        self.layer_bytes_min = None
        self.kind_bytes = {}
        self.order = None
        self.held = None  # held[n]: bytes the first n kept layers hold
        self.retries = None
        self.trainer = None
        self.oom_seen = False
        self.recompute_next = False
        self.given_shape = self.plan_shape = None
        self.whole = 1
        self.measured_cells = {}  # batch x tokens of each layer's measured call
        self.layer_rows = 1
        self.layer_batch = 1
        self.target_batch = None
        self.target_seq = None
        self.kept = None
        self.step_peak = None
        self.stepped = False
        self.optimizers = []
        self.fresh_grads = None
        self.grad_bytes = None
        self.offloaded_bytes = None
        self.fsdp_params = {}
        self.pp_multi = None
        self.pp_pass = (
            None  # (micro-batches, rows of one) of a pass a pp_driver.PipelineDriver starts
        )

    @classmethod
    def _no_cuda(cls, quiet = False):
        if not cls._warned_no_cuda and not quiet:
            cls._warned_no_cuda = True
            print(
                'Unsloth: checkpoint_skip_layers = "auto" needs a CUDA GPU; every layer stays checkpointed.'
            )
        return None

    @classmethod
    def install(
        cls,
        model,
        quiet = False,
    ):
        if not torch.cuda.is_available():
            return cls._no_cuda(quiet)
        previous = getattr(model, "_unsloth_auto_skip", None)
        if previous is not None:
            previous.remove()
            previous.unmark()
        try:
            layers = find_decoder_layers(model) if find_decoder_layers is not None else []
        except Exception:
            if not quiet:
                raise
            return (
                None  # the unset default: a decoder layout it cannot find stays fully checkpointed
            )
        swapper = getattr(model, "_unsloth_block_swap", None)
        swapped = set(getattr(swapper, "indices", None) or ())
        eligible = [
            i
            for i, layer in enumerate(layers)
            if i not in swapped
            and hasattr(layer, "gradient_checkpointing")
            and not _pipeline_stand_in(layer)
            and not _stores_shared_kv(layer)
        ]
        if not eligible:
            return None
        devices = {p.device for layer in layers for p in layer.parameters() if p.is_cuda}
        if not devices:
            # Model on CPU / XPU on a CUDA host: the hooks would never run (and keep the model alive).
            return cls._no_cuda(quiet)
        if len(devices) > 1:
            if quiet:
                return None
            print(
                'Unsloth: checkpoint_skip_layers = "auto" sizes one GPU; the layers span several, so every layer stays checkpointed.'
            )
            return None
        import functools, weakref

        self = cls(model, layers, layers[eligible[-1]], quiet = quiet)
        if cls.LIVE is None:
            cls.LIVE = weakref.WeakSet()
        cls.LIVE.add(self)
        self.device = next(iter(devices))
        self.handles.append(model.register_forward_pre_hook(self._model_pre_hook, with_kwargs = True))
        for i in eligible:
            layer = layers[i]
            self.handles.append(
                layer.register_forward_pre_hook(functools.partial(self._probe_pre_hook, i))
            )
            self.handles.append(layer.register_forward_hook(functools.partial(self._probe_hook, i)))
        try:
            from torch.optim.optimizer import register_optimizer_step_pre_hook
        except ImportError:
            register_optimizer_step_pre_hook = None
        if register_optimizer_step_pre_hook is not None:
            # The global registry must not keep the planner (and so the model) alive if plan() never runs.
            planner_ref = weakref.ref(self)

            def _optimizer_pre_hook(optimizer, args, kwargs):
                planner = planner_ref()
                if planner is not None:
                    planner._optimizer_pre_hook(optimizer, args, kwargs)

            handle = register_optimizer_step_pre_hook(_optimizer_pre_hook)
            self.handles.append(handle)
            weakref.finalize(self, handle.remove)
        self._watch_relayout(True)
        model._unsloth_auto_skip = self
        return self

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []
        self._watch_relayout(False)
        if getattr(self.model, "_unsloth_auto_skip", None) is self:
            del self.model._unsloth_auto_skip

    def _plan_device(self):
        # Not one layer's: offload_layers = "auto" may re-plan after install and move any layer to host.
        for layer in self.layers:
            for p in layer.parameters():
                if p.is_cuda:
                    return p.device
        return None

    def _parameters(self):
        """Resolve optimizer-owned shards while FSDP exposes temporary gathered parameters."""
        aliases = {}
        seen = set()
        for module in self.model.modules():
            get_state = getattr(module, "_get_fsdp_state", None)
            if not callable(get_state):
                continue
            state = get_state()
            if id(state) in seen:
                continue
            seen.add(id(state))
            groups = getattr(state, "_fsdp_param_groups", None)
            if groups is None:
                group = getattr(state, "_fsdp_param_group", None)
                groups = () if group is None else (group,)
            for group in groups:
                for fp in group.fsdp_params:
                    for name in (
                        "sharded_param",
                        "_unsharded_param",
                        "_sharded_post_forward_param",
                    ):
                        param = getattr(fp, name, None)
                        if param is not None:
                            aliases[id(param)] = fp
        self.fsdp_params = {}
        parameters = {}
        for param in self.model.parameters():
            fp = aliases.get(id(param))
            if fp is not None:
                param = fp.sharded_param
                self.fsdp_params[id(param)] = fp
            parameters[id(param)] = param
        return parameters.values()

    def _gradient(self, param):
        if param.grad is not None:
            return param.grad
        fp = self.fsdp_params.get(id(param))
        if fp is None:
            return None
        accumulated = getattr(fp, "unsharded_accumulated_grad", None)
        if accumulated is not None:
            return accumulated
        return getattr(getattr(fp, "_unsharded_param", None), "grad", None)

    @staticmethod
    def _input_shape(args, kwargs):
        for key in ("input_ids", "inputs_embeds"):
            value = (kwargs or {}).get(key)
            if torch.is_tensor(value) and value.dim() >= 2:
                return tuple(value.shape[:2])
        if args and torch.is_tensor(args[0]) and args[0].dim() >= 2:
            return tuple(args[0].shape[:2])
        return None

    def _document_rows(self):
        return getattr(self.model, "_unsloth_packed_rows_per_document", False)

    def _watch_relayout(self, on):
        for module in self.model.modules():
            if getattr(module, "_unsloth_packed_rows_per_document", False) is True:
                module.__dict__.pop("_unsloth_on_relayout", None)
                if on:
                    module._unsloth_on_relayout = self._on_relayout

    def _on_relayout(self, cells):
        """This forward splits its packed rows into document groups of `cells` padded tokens, before any layer runs."""
        if torch.compiler.is_compiling() or not (self.model.training and torch.is_grad_enabled()):
            return
        if self.layer_bytes is None:
            self.given_shape = (1, cells)
        elif self.sizing is not None:
            usual, count = self.last_forward[1], self.count_for(1, cells)
            self.last_forward = ((1, cells), min(usual, count))
            if count < usual:
                self._apply(count)
                self.forward_count = count
                self._recount_offload()

    def _size_whole_forward(self):
        """Documents of mixed lengths run in several groups, and only one group was measured."""
        given = math.prod(self.given_shape or (0,))
        self.whole = max([1, *(given / n for n in self.measured_cells.values())])
        if self.whole > 1:
            self.layer_bytes = int(self.layer_bytes * self.whole)
            self.layer_bytes_min = int(self.layer_bytes_min * self.whole)
            self.kind_bytes = {k: int(v * self.whole) for k, v in self.kind_bytes.items()}

    def _layer_shape(self, hidden):
        """(batch, tokens) of a layer input: [batch, tokens, hidden], [tokens, hidden] when packed, or
        [batch, tokens, streams, hidden] with several residual streams."""
        if self.given_shape is not None and self._document_rows():
            # Packed documents run on rows of their own there, in several groups: count the whole forward.
            return self.given_shape
        shape = hidden.shape[:-1]
        if len(shape) == 3:
            config = getattr(self.model, "config", None)
            if callable(getattr(config, "get_text_config", None)):
                config = config.get_text_config()
            if residual_stream_width(config, hidden = 1) == shape[-1]:
                shape = shape[:-1]
        return math.prod(shape[:-1]), shape[-1]

    def _model_pre_hook(
        self,
        module,
        args,
        kwargs = None,
    ):
        # Planning under torch.compile breaks fullgraph/dynamic tracing; compiled models stay fully checkpointed.
        if torch.compiler.is_compiling() or (self.pp_pass is not None and module is not None):
            return
        if not (module or self.model).training or not torch.is_grad_enabled():
            return
        device = self._plan_device()
        if device is None:
            return
        if self.layer_bytes is None:
            self.given_shape = self._input_shape(args, kwargs)
        if self.started is None:
            # Step-local peak: a model-loading spike must not count as activations. The quiet default leaves the
            # user's peak statistics alone and sizes from the all-time peak instead (never lower: conservative).
            if not self.quiet:
                torch.cuda.reset_peak_memory_stats(device)
            self.started = torch.cuda.memory_allocated(device)
            self.fresh_grads = [
                p for p in self._parameters() if p.requires_grad and self._gradient(p) is None
            ]
            # Read here: DeepSeek-V4.1 turns a layer's flag off while the layer runs inside its checkpoint.
            self.checkpointed = {
                i
                for i in self._eligible()
                if getattr(self.layers[i], "gradient_checkpointing", False)
            }
            return
        if self.layer_bytes is None and self.stepped and not self.no_grad_forward:
            # A whole step with no recompute to measure (checkpointing off, or another checkpoint): nothing to plan.
            self._recheck_probes()
            self.remove()
            return
        if self.layer_bytes is not None:
            if not self.stepped and self._pp_stage() is not None:
                # Wait for the first step's peak: a stage holds several micro-batches before its first backward.
                return
            # This forward runs the plan before the resize hook sees one: its own shape owns the next peak.
            self.plan_shape = self._input_shape(args, kwargs)
            self.plan(device)

    def _probe_pre_hook(self, index, module, args):
        if torch.compiler.is_compiling():
            return
        if (
            self.started is not None
            and self.kept is None
            and module.training
            and (
                not torch.is_grad_enabled()
                or (not self.no_grad_forward and torch._C._current_graph_task_id() == -1)
            )
        ):
            # A looped model (Inkling 2 Loop) runs some layers several times per forward; a kept layer then holds
            # one set of activations per call. Forward calls are the reentrant checkpoint's no-grad pass, or grad
            # calls outside backward under non-reentrant checkpointing; recomputes are neither.
            self.calls[index] = self.calls.get(index, 0) + 1
        if self.started is None or index in self.measured or not module.training:
            return
        if not torch.is_grad_enabled():
            # The reentrant checkpoint's own forward: the next grad-mode call is its recompute.
            self.no_grad_forward = True
            return
        if (
            not self.non_reentrant
            and not self.no_grad_forward
            and (getattr(module, "gradient_checkpointing", False) or index in self.checkpointed)
            and torch._C._current_graph_task_id() == -1
        ):
            self.non_reentrant = True
            self._uncheck_probes(after = index)
        if self.non_reentrant:
            # Only the layers left unchecked in the first forward keep their activations (and are measured);
            # checkpointed forwards and their recomputes inside backward are not.
            if index not in self.unchecked or torch._C._current_graph_task_id() != -1:
                return
        elif not self.no_grad_forward:
            if not self.quiet:
                print(
                    'Unsloth: checkpoint_skip_layers = "auto" needs reentrant gradient checkpointing; unchanged.'
                )
            self.remove()
            return
        hidden = args[0] if args and torch.is_tensor(args[0]) else None
        if hidden is not None and hidden.is_cuda:
            self.layer_batch, self.layer_rows = self._layer_shape(hidden)
            if self._document_rows():
                self.measured_cells[index] = max(1, math.prod(hidden.shape[:2]))
            self.before = (
                index,
                torch.cuda.memory_allocated(hidden.device),
                hidden.device,
                self._recompute_kept_bytes(hidden.device),
            )

    @staticmethod
    def _recompute_kept_bytes(device):
        # A packed GGUF Linear's recompute keeps its decoded weight for its backward; a kept layer never does.
        # None with a warm dequant cache: a cached weight was allocated before the measurement, so subtract nothing.
        import sys

        kept = getattr(sys.modules.get("unsloth.models.gguf_packed"), "recompute_kept_bytes", None)
        if kept is None:
            return 0
        cached = getattr(sys.modules.get("unsloth.kernels.dequant_cache"), "cached_count", None)
        return None if cached is not None and cached() else kept(device)

    def _uncheck_probes(self, after):
        """A checkpointed layer called in grad mode outside backward: non-reentrant checkpointing (Unsloth's under
        torchrun DDP), or transformers >= 5.23 calling the hooks outside the checkpoint. Neither shows what a kept
        layer holds (the non-reentrant forward keeps nothing, its recompute is inside backward and not a module
        call on 5.23+). So the rest of this first training forward runs one later eligible layer of each kind
        unchecked, and its forward is measured as the reentrant recompute is."""
        self.unchecked = set({self._kind(i): i for i in self._eligible() if i > after}.values())
        for i in self.unchecked:
            layer = self.layers[i]
            current = layer.__dict__.pop("gradient_checkpointing", None)
            _skip_aware_flag(type(layer))
            if current is not None:
                layer.__dict__["_unsloth_gc_flag"] = current
            layer.__dict__["_unsloth_skip_checkpoint"] = True

    def _kind(self, index):
        """Same kind, same activations. Hybrid decoders share one class; names and submodules tell the mixers apart."""
        layer = self.layers[index]
        names = (getattr(layer, n, None) for n in ("attention_type", "layer_type", "block_type"))
        parts = (f"{n}:{type(m).__name__}" for n, m in layer.named_children())
        return (type(layer).__name__, *map(str, names), *parts)

    def _recheck_probes(self):
        for i in self.unchecked:
            if 0 <= i < len(self.layers):
                self.layers[i].__dict__.pop("_unsloth_skip_checkpoint", None)
        self.unchecked = set()

    def _probe_hook(self, index, module, args, output):
        if torch.compiler.is_compiling():
            return
        if self.before is None or self.before[0] != index or index in self.measured:
            return
        device = self.before[2]
        cost = torch.cuda.memory_allocated(device) - self.before[1]
        kept = self._recompute_kept_bytes(device)
        if kept is not None and self.before[3] is not None:
            cost -= kept - self.before[3]
        cost = max(0, cost)
        self.measured.add(index)
        self.layer_bytes = max(self.layer_bytes or 0, cost)
        kind = self._kind(index)
        self.kind_bytes[kind] = max(self.kind_bytes.get(kind, 0), cost)
        self.layer_bytes_min = (
            cost if self.layer_bytes_min is None else min(self.layer_bytes_min, cost)
        )
        self.before = None
        if index in self.unchecked:
            module.__dict__.pop("_unsloth_skip_checkpoint", None)
            self.unchecked.discard(index)

    def _seq_exponent(self):
        """Activation growth with sequence length: 1 for SDPA / flash / flex, 2 for anything that
        materialises the attention matrix (eager) or cannot be identified."""
        config = getattr(self.model, "config", None)
        text_config = config
        get_text_config = getattr(config, "get_text_config", None)
        if callable(get_text_config):
            try:
                text_config = get_text_config()
            except Exception:
                text_config = config
        impl = getattr(text_config, "_attn_implementation", None) or getattr(
            config, "_attn_implementation", None
        )
        if isinstance(impl, str) and any(k in impl for k in ("sdpa", "flash", "flex")):
            return 1
        return 2

    def _optimizer_pre_hook(self, optimizer, args, kwargs):
        if self.started is None or self.stepped:
            return
        trainable = {id(p) for p in self._parameters() if p.requires_grad}
        if not any(id(p) in trainable for group in optimizer.param_groups for p in group["params"]):
            return
        if not any(o() is optimizer for o in self.optimizers):
            import weakref
            self.optimizers.append(weakref.ref(optimizer))
        # Forward + backward peak, before the optimizer allocates its state and temporaries.
        device = self._plan_device()
        if self.grad_bytes is None:
            self.grad_bytes = self._fresh_grad_bytes(device)
        if device is not None:
            self.step_peak = torch.cuda.max_memory_allocated(device)
            self.offloaded_bytes = self._smart_offloaded_bytes(device)
        self.stepped = True

    @staticmethod
    def _smart_offloaded_bytes(device):
        import sys

        zoo_gc = sys.modules.get("unsloth_zoo.gradient_checkpointing")
        if zoo_gc is None or device is None:
            return 0
        try:
            index = device.index if device.index is not None else torch.cuda.current_device()
            generation = zoo_gc.OFFLOAD_GENERATION
            # Zoo meta per offloaded input: (generation, device, slot, bytes, ...).
            return sum(
                int(meta[3])
                for meta in list(zoo_gc.OFFLOAD_SLOT_META)
                if meta is not None and meta[0] == generation and meta[1] == index
            )
        except Exception:
            return 0

    def _fresh_grad_bytes(self, device):
        return sum(
            _local_numel(grad) * grad.element_size()
            for p in (self.fresh_grads or ())
            if (grad := self._gradient(p)) is not None and grad.is_cuda and grad.device == device
        )

    def _has_optimizer_state(self, param):
        for ref in self.optimizers:
            optimizer = ref()
            if optimizer is not None and optimizer.state.get(param):
                return True
        return False

    def _agree_across_ranks(self, count, device):
        """torchrun: MIN of count over ranks (one collective, at the planning forward every rank reaches)."""
        try:
            from .loader_utils import is_distributed
            distributed = is_distributed()
        except Exception:
            distributed = False
        dist = getattr(torch, "distributed", None)
        initialized = dist is not None and dist.is_available() and dist.is_initialized()
        if not distributed and not (initialized and dist.get_world_size() > 1):
            return count
        if self._distributed_layout() == "pp":
            # Stages plan apart: a world collective would deadlock the schedule. A stage's tp peers and dp
            # replicas must agree: a recompute re-runs tp collectives.
            return self._agree_within_stage(count, device) if initialized else 0
        if not initialized:
            print(
                'Unsloth: checkpoint_skip_layers = "auto" under torchrun needs the process group before the second step; every layer stays checkpointed.'
            )
            return 0
        try:
            # Every rank enters DDP.join() (also accelerate join_uneven_inputs), so all take this branch.
            from torch.nn.parallel import DistributedDataParallel
            ddp = DistributedDataParallel._get_active_ddp_module()
            joined = ddp is not None and ddp._join_config.enable
        except Exception:
            joined = False
        if joined:
            print(
                'Unsloth: checkpoint_skip_layers = "auto" does not plan under DDP.join() (uneven inputs); every layer stays checkpointed.'
            )
            return 0
        backend = str(dist.get_backend())
        on = device if "nccl" in backend and device is not None else torch.device("cpu")
        agreed = torch.tensor([int(count)], dtype = torch.int64, device = on)
        dist.all_reduce(agreed, op = dist.ReduceOp.MIN)
        return int(agreed.item())

    def plan(self, device):
        self.remove()
        self._recheck_probes()
        self._size_whole_forward()
        single = self._single_process()
        layout = None if single else self._distributed_layout()
        # Every DDP / TP / FSDP2 rank still votes (0 if none kept), or the others hang in the agreement collective.
        vote_only = False
        if self.quiet and (
            not _default_checkpoint_skip_allowed(distributed_ok = not single)
            or getattr(self.model, "_unsloth_block_swap", None) is not None
            or (not single and not self._default_layout(layout))
        ):
            if single or not self._default_layout(layout) or layout == "pp":
                self.kept = []
                return self.kept
            vote_only = True
        in_flight, microbatches, multi = 1, 1, None
        if layout == "pp":
            multi = self._pp_multi_stage()
            if multi is False:
                self.kept = []
                return self.kept
            if multi is not None:
                microbatches = max(1, int(multi["microbatches"]))
            else:
                in_flight, microbatches = self._pp_in_flight()
                if in_flight is None:
                    self.kept = []
                    return self.kept
        allocated_start = self.started
        peak = (
            self.step_peak
            if self.step_peak is not None
            else torch.cuda.max_memory_allocated(device)
        )
        # A short first batch must still reserve activations for the trainer's maximum batch/length.
        rows = max(1, self.layer_rows)
        longest = self.target_seq or getattr(self.model, "max_seq_length", None) or rows
        if layout == "cp":
            longest = -(-longest // self._cp_size())
        max_seq = max(rows, longest)
        target = self.target_batch or 0
        if layout == "pp" and target:
            # Trainer batch split into micro-batches (ceil).
            target = -(-target // max(1, microbatches))
        batch = max(target, self.layer_batch)
        # Longer than any one row: the batch is packed into one, which `rows` counts already.
        packed = layout in ("cp", "tp") and self.layer_batch == 1 and rows > longest
        full_batch = batch * (longest if packed else max_seq)
        tokens = max(1.0, full_batch / (self.layer_batch * rows))
        # Eager attention keeps a seq x seq matrix per layer: one more length factor (over-estimates the rest).
        scale = tokens * max(1.0, max_seq / rows) ** (self._seq_exponent() - 1)
        # Persistent grads from the first backward are in the peak too; only the rest grows with length.
        step_bytes = max(0, peak - allocated_start)
        # Count offloaded checkpoint inputs as resident, or kept layers spend the saved bytes and the peak rises.
        offloaded = self.offloaded_bytes
        if offloaded is None:
            offloaded = self._smart_offloaded_bytes(device)
        step_bytes += offloaded
        grad_bytes = (
            self.grad_bytes if self.grad_bytes is not None else self._fresh_grad_bytes(device)
        )
        grad_bytes = min(step_bytes, grad_bytes)
        # Grads still resident (gradient accumulation) are already outside usable_cuda_bytes.
        resident = self._fresh_grad_bytes(device) if self.fresh_grads else 0
        activation_peak = (step_bytes - grad_bytes) * scale + max(0, grad_bytes - resident)
        self.fresh_grads = None
        # Existing optimizer state is already excluded by usable_cuda_bytes.
        trainable = [p for p in self._parameters() if p.requires_grad]
        optimizer = sum(
            _local_numel(p) * 8
            for p in trainable
            if p.device == device and not self._has_optimizer_state(p)
        )
        # foreach AdamW needs one temporary fp32 parameter-sized buffer on the parameter's device.
        optimizer += sum(_local_numel(p) * 4 for p in trainable if p.device == device)
        self.optimizers = []
        self.fsdp_params.clear()
        usable = usable_cuda_bytes(device)
        margin = self._card_margin(device)
        headroom = usable - activation_peak - optimizer
        # Under torchrun the ranks agree: MIN over the world (DDP / TP / FSDP2), over each stage (PP).
        # _fit_to_peak re-plans only in one process: a per-forward re-plan would need a collective each time.
        cap = _gc_keep_max_bytes(device)
        per_layer = self.layer_bytes * scale * in_flight
        self._order_layers(single)
        # The rest of the free memory, down to the margin, only where a step it does not fit is retried.
        full = None
        if (
            single
            and self.dynamic
            and self.retries
            and not self._looped()
            and self._may_fill(device)
        ):
            full = headroom - margin if self.retries == self.RETRY_ALWAYS else 0
        free_budget = max(headroom * self.FRACTION - margin, full or 0)
        budget = free_budget if cap is None else min(free_budget, cap)
        if multi is not None:
            counts = self._stage_counts(
                [len(eligible) for eligible in self._stage_eligible(multi)],
                multi["profile"],
                budget,
                self.layer_bytes * scale,
            )
            counts = self._agree_within_stage(counts, device)
            self.kept = self._mark_stage_layers(multi, counts)
            self.pp_multi = (multi, counts)
        else:
            count = self._count(headroom, margin, scale * in_flight, cap, full)
            count = self._loop_limited(count, per_layer, cap, headroom - margin)
            if vote_only:
                count = 0
            count = count if single else self._agree_across_ranks(count, device)
            self.kept = self._mark(count)
        if self.kept:
            self._recount_offload()
        self.applied = self.planned = self.forward_count = len(self.kept)
        if layout == "pp" and self.kept:
            # Rows each kept layer was sized for. A step holding more (a GPipe fallback) keeps proportionally fewer
            # layers for that step only, decided from its own shape so a stage's ranks stay on the same layers.
            self.pp_rows = in_flight * batch
            self.handles.append(self.model.register_forward_pre_hook(self._pp_step_pre_hook))
        if single and self.dynamic:
            self.sizing = dict(
                usable = usable,
                step = step_bytes - grad_bytes,
                persistent = max(0, grad_bytes - resident),
                optimizer = optimizer,
                rows = rows,
                batch = self.layer_batch,
                exponent = self._seq_exponent(),
                eligible = len(self._eligible()),
                margin = margin,
                cap = cap,
                target = (batch, max_seq),
                full = None if full is None else usable if full else 0,
                full_shape = None,
                corrected = full is None,
            )
            self.peak_seen = self._reserved_peak(device)
            # Record the planning forward too, or a count that kept every eligible layer would survive its own peak.
            shape = getattr(self, "plan_shape", None)
            shape = (self.layer_batch, rows) if shape is None else (int(shape[0]), int(shape[1]))
            self.last_forward = (shape, len(self.kept))
            self.handles.append(
                self.model.register_forward_pre_hook(self._resize_pre_hook, with_kwargs = True)
            )
            self._install_step_hooks(device)
            self._watch_relayout(True)
            self.model._unsloth_auto_skip = self
        capped = cap is not None and cap < free_budget
        if multi is None:
            spent = self.held[len(self.kept)] * scale * in_flight / 2**30
        else:
            spent = len(self.kept) * per_layer / 2**30
        # Never plan below what the kept layers already hold.
        budget = max(budget, spent * 2**30)
        held = max(spent, self._kept_calls(self.kept) * per_layer / 2**30 if self._looped() else 0)
        budgeted = f"{spent:.2f} GB of a {max(0, budget) / 2**30:.2f} GB budget" + (
            f" (capped by UNSLOTH_GC_KEEP_MAX_GB; free VRAM allowed {max(0, free_budget) / 2**30:.2f} GB)"
            if capped
            else " taken from free VRAM"
        )
        if held > spent:
            # Looped layers (Inkling 2 Loop) hold one set of activations per call.
            budgeted += f" (est. {held:.1f} GB held with looped layers counted per call" + (
                "; within the cap)"
                if capped
                else (
                    "; fits free VRAM)"
                    if held * 2**30 <= max(0, headroom - margin)
                    else "; later steps re-plan from the measured peak)"
                )
            )
        hint = (
            "Cap it with UNSLOTH_GC_KEEP_MAX_GB = N (GB, or N% of the card), "
            "or recompute every layer with UNSLOTH_GC_KEEP_LAYERS = 0."
        )
        if not self.quiet:
            print(
                f'Unsloth: checkpoint_skip_layers = "auto" keeps {len(self.kept)} of {len(self.layers)} '
                f"decoder layers un-checkpointed (up to {per_layer / 2**30:.2f} GB each, "
                f"{max(0, headroom) / 2**30:.1f} GB headroom; {budgeted})"
                + ("; shorter batches keep more. " if self.sizing is not None else ". ")
                + hint
            )
        elif (
            self.kept
            or cap is not None
            or (self.sizing is not None and self.count_for(self.layer_batch, rows) > 0)
        ):
            print(
                f"Unsloth: gradient checkpointing keeps {len(self.kept)} of {len(self.layers)} decoder layers' "
                f"activations instead of recomputing them, using {budgeted}"
                + ("; shorter batches keep more. " if self.sizing is not None else ". ")
                + hint
            )
        return self.kept

    def _looped(self):
        return any(r > 1 for r in self._call_ratio().values())

    @staticmethod
    def _may_fill(device):
        """Not where a full card slows down instead of failing: shared host RAM, and Windows (or WSL) spilling to it."""
        import platform, sys

        windows = sys.platform == "win32" or "microsoft" in platform.release().lower()
        return not windows and not _shares_host_memory(device)

    def _order_layers(self, single):
        """Cheapest kind first, evenly spaced within a kind. Processes must keep the same layers (recomputes run
        collectives) but may measure different costs; a looped model counts calls, so every kind mixes."""
        eligible, most = self._eligible(), self.layer_bytes or 0
        kinds = {} if self._looped() else self.kind_bytes
        cost = {i: kinds.get(self._kind(i), most) for i in eligible}
        groups = []
        for i in sorted(eligible, key = lambda i: (cost[i], i)):
            # Within 5% is the same cost: sliding and full attention layers, allocator rounding.
            if not groups or (single and cost[i] > 1.05 * cost[groups[-1][0]]):
                groups.append([])
            groups[-1].append(i)
        self.order = [sorted(group) for group in groups]
        self.held = [sum(cost[i] for i in self._chosen(n)) for n in range(len(eligible) + 1)]
        # Kinds were once told apart by attention_type alone, so a hybrid's last layer sized every kept layer.
        last = {
            (type(self.layers[i]).__name__, str(getattr(self.layers[i], "attention_type", None))): i
            for i in eligible
        }
        self.usual = (
            max((cost[i] for i in last.values()), default = 0) if self.non_reentrant else most
        )
        measured = [i for i in self.measured if i in cost and i not in last.values()]
        self.extra = sum(cost[i] for i in measured) / self.whole if self.non_reentrant else 0

    def _chosen(self, count):
        chosen = []
        for group in self.order:
            n = max(0, min(int(count) - len(chosen), len(group)))
            chosen += [group[(k + 1) * len(group) // n - 1] for k in range(n)]
        return sorted(chosen)

    def _mark(self, count):
        chosen = self._chosen(count) if count > 0 else []
        for i in chosen:
            _mark_layer_kept(self.layers[i])
        return chosen

    def _fit(self, budget, scale):
        if budget <= 0 or self.layer_bytes <= 0:
            return 0
        return max(n for n, held in enumerate(self.held) if held * scale <= budget)

    def _count(
        self,
        headroom,
        margin,
        scale,
        cap,
        full = None,
    ):
        capped = (lambda b: b) if cap is None else (lambda b: min(b, cap))
        share = headroom * self.FRACTION - margin
        count = self._fit(capped(share), scale)
        usual = share + self.extra * scale * self.FRACTION
        if (self.usual < self.layer_bytes or self.extra) and usual > 0:
            # The share held this many layers when all were charged as the last one. Not fewer while they do fit.
            fits = self._fit(capped(headroom - margin), scale)
            count = max(count, min(int(capped(usual) // (max(1, self.usual) * scale)), fits))
        return count if full is None else max(count, self._fit(capped(full), scale))

    def _use_peak(self, room, new):
        """The last kept step's real peak left `room` bytes above the margin (below zero: inside it). Replaces the
        estimate of what may be kept: up or down once, later only down. False: not this plan's doing."""
        s, last = self.sizing, getattr(self, "last_forward", None)
        if s.get("full") is None or last is None:
            return False
        s["own_peak"] = new = new or s.get("own_peak", False)
        shape, kept = last
        longest = s["full_shape"]
        longer = longest is not None and new and shape[0] >= longest[0] and shape[1] > longest[1]
        scale, fixed = self._scale(*shape), self._terms(*shape)[0] + s["optimizer"]
        measured = self.held[kept] * scale + room + s["margin"] + fixed
        if room < 0:
            s["corrected"] = True
            if not new:
                return False
            s["full"] = min(s["full"], measured)
            if kept <= self._count(s["usable"] - fixed, s["margin"], scale, s["cap"]):
                return False
        elif (s["corrected"] and not longer) or not s.get("stepped"):
            return False  # without an optimizer step its state is not in the peak yet
        else:
            # An older, higher peak only shows the least that is free.
            s["full"], s["corrected"] = measured if new else max(s["full"], measured), True
            if self.retries != self.RETRY_ALWAYS:
                s["full_shape"] = (int(shape[0]), int(shape[1]))
        before, self.planned = self.planned, self.count_for(*s["target"])
        now = self.count_for(*shape)
        if now != kept or self.planned != before:
            print(
                f"Unsloth: this step left {(room + s['margin']) / 2**30:.2f} GB of the GPU free, so gradient "
                f"checkpointing now keeps {now} of {len(self.layers)} decoder layers' activations instead of {kept}."
            )
        return True

    def _install_step_hooks(self, device):
        """A gradient reaching a trainable weight marks the backward of the last forward (two training forwards
        before one backward fall back to the planned count, sized for the trainer's whole batch); the optimizer
        step checks other processes on the card (one that grows by more than the margin ends the re-sizing)."""
        import weakref

        planner_ref = weakref.ref(self)
        param = next(
            (
                p
                for layer in reversed(self.layers)
                for p in layer.parameters()
                if p.requires_grad and p.device == device
            ),
            None,
        )
        hook = getattr(param, "register_post_accumulate_grad_hook", None)
        if hook is None:
            self._stop_resizing(self.planned)
            return

        def _seen(_param):
            planner = planner_ref()
            if planner is not None:
                planner.backward_seen = True
                # Between forwards the marks hold the plan for the trainer's longest batch: a forward the
                # re-size hook cannot see (compiled as a whole) never inherits a short batch's count.
                if planner.sizing is not None and planner.applied != planner.planned:
                    planner._apply(planner.planned)

        self.handles.append(hook(_seen))
        self.foreign = _foreign_cuda_bytes(device)
        self.shared_host = _shares_host_memory(device)
        try:
            from torch.optim.optimizer import register_optimizer_step_post_hook
        except ImportError:
            return

        def _step(optimizer, args, kwargs):
            planner = planner_ref()
            if planner is None or planner.sizing is None:
                return
            if planner.forwards == planner.forwards_seen:
                # No eager re-size this step (compiled whole forward): last eager marks must not stand.
                planner._stop_resizing(planner.planned)
                return
            planner.forwards_seen = planner.forwards
            planner.sizing["stepped"] = True
            margin = max(planner.MARGIN, planner.sizing["usable"] // 20)
            grown = _foreign_cuda_bytes(device) - planner.foreign
            if grown > margin and getattr(planner, "shared_host", False):
                # Growth here is any program's host RAM, not a GPU co-tenant: shrink the budget, keep re-sizing.
                planner.foreign += grown
                planner.sizing["usable"] = max(0, planner.sizing["usable"] - grown)
                planner.planned = min(planner.planned, planner.count_for(*planner.sizing["target"]))
                if planner.applied > planner.planned:
                    planner._apply(planner.planned)
                if not planner.quiet:
                    print(
                        f'Unsloth: checkpoint_skip_layers = "auto": shared memory shrank by {grown / 2**30:.2f} GB, '
                        f"so it now keeps at most {planner.planned} layers."
                    )
            elif grown > margin:
                planner._stop_resizing(0)
                if not planner.quiet:
                    print(
                        'Unsloth: checkpoint_skip_layers = "auto": another process grew on the GPU, so every '
                        "layer is checkpointed again."
                    )

        handle = register_optimizer_step_post_hook(_step)
        self.handles.append(handle)
        weakref.finalize(self, handle.remove)

    @staticmethod
    def _fraction_limit(device, total):
        get_fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
        try:
            fraction = float(get_fraction(device)) if get_fraction is not None else 1.0
        except Exception:
            fraction = 1.0
        return int(total * fraction) if fraction < 1.0 else int(total)

    def _card_margin(self, device):
        """5% of usable memory (card minus others, under any fraction cap), at least MARGIN; not 5% of the card."""
        try:
            total = int(torch.cuda.get_device_properties(device).total_memory)
        except Exception:
            return self.MARGIN
        capacity = min(total - _foreign_cuda_bytes(device), self._fraction_limit(device, total))
        return max(self.MARGIN, max(0, capacity) // 20)

    @staticmethod
    def _reserved_peak(device):
        try:
            return int(torch.cuda.max_memory_reserved(device))
        except Exception:
            return None

    def _fit_to_peak(self):
        """Cut the budget on a new peak leaving under the margin free; peaks are never reset, so only new ones count."""
        s = self.sizing
        device = getattr(self, "device", None)
        seen = getattr(self, "peak_seen", None)
        if s is None or device is None or seen is None:
            return
        peak = self._reserved_peak(device)
        if peak is None or (peak <= seen and s.get("corrected", True)):
            return
        new = peak > seen
        if new:
            self.peak_seen = peak
        try:
            free, total = torch.cuda.mem_get_info(device)
            other = max(0, int(total) - int(free) - int(torch.cuda.memory_reserved(device)))
        except Exception:
            return
        limit = min(int(total) - other, self._fraction_limit(device, int(total)))
        shortfall = s["margin"] - (limit - peak)
        if self._use_peak(-shortfall, new) or not new:
            return
        if shortfall <= 0:
            self._measure_loop_slack(limit - s["margin"] - peak)
            return
        s["loop_slack"] = 0
        s.pop("loop_room", None)
        usable = s["usable"] - shortfall / self.FRACTION
        last = getattr(self, "last_forward", None)
        if last is not None:
            # The forward that peaked must give back the shortfall, even when it kept every eligible layer.
            shape, kept = last
            activation_peak, scale = self._terms(*shape)[0], self._scale(*shape)
            if self.layer_bytes > 0:
                fit = self._fit(self.held[kept] * scale - shortfall, scale)
                over = self.held[min(fit + 1, len(self.held) - 1)] * scale + s["margin"]
                share = 1.0 if self.usual < self.layer_bytes or self.extra else self.FRACTION
                usable = min(usable, over / share + activation_peak + s["optimizer"] - 1)
        s["usable"] = max(0, int(usable))
        planned = self.count_for(*s["target"])
        if planned < self.planned:
            self.planned = planned
            if not self.quiet:
                print(
                    f'Unsloth: checkpoint_skip_layers = "auto": training peaked {shortfall / 2**30:.2f} GB inside the '
                    f"{s['margin'] / 2**30:.1f} GB margin, so it now keeps at most {planned} layers."
                )

    def _measure_loop_slack(self, room):
        """A looped model's plan counts every call of a kept layer against an estimate of the free VRAM, which
        runs high (Inkling 2 Mini: about 2 GB). A measured peak that left `room` above the margin replaces the
        estimate's error at the forward that peaked, so later forwards can keep more layers, never more than
        the call-blind count."""
        s = self.sizing
        last = getattr(self, "last_forward", None)
        if s is None or last is None or not self._looped():
            return
        shape, kept = last
        activation_peak, per_layer = self._terms(*shape)
        if per_layer <= 0:
            return
        base = self._spaced(kept)
        held = self._kept_calls(base) * per_layer
        estimated = self._loop_free(activation_peak) - held
        s["loop_slack"] = max(0, int(room - estimated))
        s["loop_room"] = (frozenset(base), max(0, int(room)), (int(shape[0]), int(shape[1])))
        planned = self.count_for(*s["target"])
        if planned > self.planned:
            self.planned = planned
            if not self.quiet:
                print(
                    f'Unsloth: checkpoint_skip_layers = "auto": training peaked {max(0, room) / 2**30:.2f} GB '
                    f"above the {s['margin'] / 2**30:.1f} GB margin, so it now keeps up to {planned} layers."
                )

    def _loop_free(self, activation_peak):
        """Free VRAM a looped model's kept layers may hold: after the step, the optimizer and the margin."""
        s = self.sizing
        return s["usable"] - activation_peak - s["optimizer"] - s.get("margin", self.MARGIN)

    def _spaced(self, count):
        eligible = self._eligible()
        n = len(eligible)
        count = max(0, min(int(count), n))
        return [eligible[(k + 1) * n // count - 1] for k in range(count)] if count else []

    def _apply(self, count):
        self.unmark()
        if self.order is None:
            self._order_layers(self._single_process())
        self.kept = self._mark(count)
        self.applied = count

    def _stop_resizing(self, count):
        self.sizing = None
        self.dynamic = False
        self._apply(count)
        self._recount_offload()

    def serve(self, trainer):
        import weakref
        before, self.retries, self.trainer = (
            self.retries,
            _oom_retry_covers(trainer),
            weakref.ref(trainer),
        )
        if before is not None and self.retries < before:
            self.keep_usual_share()

    def keep_usual_share(self):
        s = self.sizing
        if s is None or s.get("full") is None:
            return
        s["full"], s["corrected"] = None, True
        self.planned = self.count_for(*s["target"])
        if self.applied > self.planned:
            self._apply(self.planned)
            self._recount_offload()

    @property
    def can_give_back(self):
        return bool(self.kept) or (self.kept is None and self.non_reentrant)

    def grad_marks(self):
        if self.sizing is None and self.kept is not None and not self.kept:
            return None
        params = self.__dict__.get("_trainable")
        if params is None:
            params = self._trainable = [p for p in self.model.parameters() if p.requires_grad]
        return {
            id(p): (g, None if g is None else g._version) for p, g in ((p, p.grad) for p in params)
        }

    def checkpoint_all(self):
        """Recomputes every layer in the next forward, then keeps less than what just failed; after a second failure
        nothing. True while layers will be kept again."""
        s, last = self.sizing, getattr(self, "last_forward", None)
        if self.kept is None:
            self._recheck_probes()
            self.remove()
            self._recount_offload()
        elif s is None or last is None or self.oom_seen:
            self._stop_resizing(0)
        else:
            shape, kept = last
            s["full"], s["corrected"], s["loop_slack"] = None, True, 0
            s.pop("loop_room", None)
            if self.count_for(*shape) >= kept:
                failed = self.held[kept] * self._scale(*shape) * self.FRACTION
                share = 1.0 if self.usual < self.layer_bytes or self.extra else self.FRACTION
                most = (failed + s["margin"]) / share + self._terms(*shape)[0] + s["optimizer"]
                s["usable"] = max(0, int(min(s["usable"], most)))
            self.planned = self.count_for(*s["target"])
            # The failed attempt filled the card: its peak says nothing about a later step.
            self.peak_seen = self._reserved_peak(getattr(self, "device", None))
            self.oom_seen = self.recompute_next = True
            self._apply(0)
            self.forward_count = 0
            self._recount_offload()
        return self.sizing is not None and self.planned > 0

    def _eligible(self):
        swapper = getattr(self.model, "_unsloth_block_swap", None)
        swapped = set(getattr(swapper, "indices", None) or ())
        return [
            i
            for i, layer in enumerate(self.layers)
            if i not in swapped
            and hasattr(layer, "gradient_checkpointing")
            and not _pipeline_stand_in(layer)
            and not _stores_shared_kv(layer)
        ]

    def _pp_step_rows(self):
        """Activation rows this stage holds at once in its latest schedule step; None when unknown."""
        if self.pp_pass is not None:
            return self.pp_pass[0] * self.pp_pass[1]
        stage = self._pp_stage()
        shapes = getattr(stage, "_shapes", None)
        if not shapes:
            return None
        try:
            key = next(reversed(shapes))
            if not (isinstance(key, tuple) and len(key) >= 5 and key[3]):
                return None
            mb, m, schedule = int(key[0]), int(key[2]), str(key[4]).lower()
            if getattr(self, "pp_multi", None) is not None:
                # Several stages: the profile already counts in-flight micro-batches, so only rows per micro-batch grow.
                return mb
            stages, index = int(stage.num_stages), int(stage.stage_index)
            held = min(m, stages - index) if schedule == "1f1b" and m >= stages else m
            return held * mb
        except Exception:
            return None

    def pipeline_pass(self, microbatches, rows, shape):
        """Every stage of a pp_driver.PipelineDriver, before a training forward: all its micro-batches are held until
        the backward. Stands in for the hooks on the model's forward, which only the last stage's trainer calls."""
        self.pp_pass = (int(microbatches), int(rows))
        if not self.handles:
            return
        if self.kept is None:
            self._model_pre_hook(None, (), {"input_ids": torch.empty(tuple(shape), device = "meta")})
        if self.kept is not None and self.handles:
            self._pp_step_pre_hook(None, ())

    def _pp_step_pre_hook(self, module, args):
        if self.pp_pass is not None and module is not None:
            return
        module = module or self.model
        if torch.compiler.is_compiling() or not module.training or not torch.is_grad_enabled():
            return
        rows = self._pp_step_rows()
        planned_rows = getattr(self, "pp_rows", None)
        if rows is None or not planned_rows:
            return
        multi = getattr(self, "pp_multi", None)
        if multi is not None:
            profile, counts = multi
            if rows > planned_rows:
                counts = [int(c * planned_rows // rows) for c in counts]
            if sum(counts) != self.applied:
                self.unmark()
                self.kept = self._mark_stage_layers(profile, counts)
                self.applied = len(self.kept)
                self._recount_offload()
            return
        count = self.planned if rows <= planned_rows else int(self.planned * planned_rows // rows)
        if count != self.applied:
            self._apply(count)
            self._recount_offload()

    def _pp_stage(self):
        try:
            from .pp_native import pipeline_stage_of
            return pipeline_stage_of(self.model)
        except Exception:
            return None

    def _pp_multi_stage(self):
        """None: one stage per rank. False: layers stay checkpointed (opt-out or unsized). Else in_flight_profile()."""
        stage = self._pp_stage()
        if stage is None or int(getattr(stage, "stages_per_rank", 1) or 1) == 1:
            return None
        if os.environ.get("UNSLOTH_GC_KEEP_LAYERS_PP_MULTI", "1").strip().lower() in (
            "0",
            "false",
            "no",
            "off",
        ):
            return False
        try:
            multi = stage.in_flight_profile()
        except Exception:
            multi = None
        if not multi or not multi.get("profile"):
            return False
        if not getattr(stage, "owned_layers", None):
            return False
        return multi

    @staticmethod
    def _stage_counts(limits, profile, budget, per_layer):
        """Greedy kept count per local stage (capped at its limit) so the profile's joint peak stays within budget."""
        counts = [0] * len(limits)
        if per_layer <= 0 or budget <= 0 or not profile:
            return counts

        def peak(c):
            return max(sum(k * h for k, h in zip(c, held)) for held in profile) * per_layer

        while True:
            best = None
            for s in range(len(counts)):
                if counts[s] >= limits[s]:
                    continue
                counts[s] += 1
                cost = peak(counts)
                counts[s] -= 1
                if cost <= budget and (best is None or cost < best[0]):
                    best = (cost, s)
            if best is None:
                return counts
            counts[best[1]] += 1

    def _mark_stage_layers(self, multi, counts):
        real = dict(getattr(self._pp_stage(), "owned_layers", None) or {})
        chosen = []
        for eligible, count in zip(self._stage_eligible(multi), counts):
            count = max(0, min(int(count), len(eligible)))
            if count:
                chosen += [eligible[(k + 1) * len(eligible) // count - 1] for k in range(count)]
        for i in chosen:
            _mark_layer_kept(real[i])
        return chosen

    def _stage_eligible(self, multi):
        real = dict(getattr(self._pp_stage(), "owned_layers", None) or {})
        swapper = getattr(self.model, "_unsloth_block_swap", None)
        swapped = set(getattr(swapper, "indices", None) or ())
        return [
            [
                i
                for i in indices
                if i in real
                and i not in swapped
                and hasattr(real[i], "gradient_checkpointing")
                and not _stores_shared_kv(real[i])
            ]
            for _, indices in multi["stages"]
        ]

    def _layer(self, index):
        """The real module of decoder layer `index` (a pipeline rank with several stages swaps some out)."""
        real = getattr(self._pp_stage(), "owned_layers", None)
        if real and index in real:
            return real[index]
        return self.layers[index] if 0 <= index < len(self.layers) else None

    def _pp_in_flight(self):
        """(held, most): micro-batches held in flight, and the most in one step, from the steps this stage ran.
        1F1B holds min(m, stages - index) (its warm-up depth), GPipe holds m. (None, None): not sized here."""
        if self.pp_pass is not None:
            return self.pp_pass[0], self.pp_pass[0]
        stage = self._pp_stage()
        if stage is None:
            return None, None
        try:
            if int(getattr(stage, "stages_per_rank", 1) or 1) != 1:
                return (
                    None,
                    None,
                )  # several stages per rank: layers swap in and out per forward
            stages, index = int(stage.num_stages), int(stage.stage_index)
            # Step keys (micro-batch, seq, m, train, schedule) set by PipelineParallel.
            ran = [
                (int(key[2]), str(key[4]).lower())
                for key in (getattr(stage, "_shapes", None) or {})
                if isinstance(key, tuple) and len(key) >= 5 and key[3]
            ]
            if not ran:
                ran = [(int(stage.n_microbatches), str(getattr(stage, "schedule", "")).lower())]
            held, most = 1, 1
            for m, schedule in ran:
                # 1F1B with m < stages runs as GPipe.
                one_f_one_b = schedule == "1f1b" and m >= stages
                held = max(held, min(m, stages - index) if one_f_one_b else m)
                most = max(most, m)
            return held, most
        except Exception:
            return None, None

    def _agree_within_stage(self, count, device):
        """MIN over this stage's ranks: one all-reduce per tp / dp mesh, entered only by this stage's ranks.
        0 per count (no collective) when the meshes do not cover the stage's ranks."""
        if isinstance(count, (list, tuple)):
            counts = [int(c) for c in count]
            agreed = self._agree_within_stage_values(counts, device)
            return [0] * len(counts) if agreed is None else agreed
        agreed = self._agree_within_stage_values([int(count)], device)
        return 0 if agreed is None else agreed[0]

    def _agree_within_stage_values(self, values, device):
        dist = torch.distributed
        stage = self._pp_stage()
        if stage is None:
            return None
        if not bool(getattr(stage, "composed", False)):
            return values
        groups = []
        for mesh in (
            getattr(stage, "tp_mesh", None),
            getattr(stage, "dp_mesh", None) or getattr(stage, "ddp_mesh", None),
        ):
            if mesh is None:
                continue
            try:
                groups.append(mesh.get_group())
            except Exception:
                return None
        covered = 1
        for group in groups:
            covered *= dist.get_world_size(group)
        if covered * int(stage.num_stages) != dist.get_world_size():
            return None
        for group in groups:
            backend = str(dist.get_backend(group))
            on = device if "nccl" in backend and device is not None else torch.device("cpu")
            agreed = torch.tensor(values, dtype = torch.int64, device = on)
            dist.all_reduce(agreed, op = dist.ReduceOp.MIN, group = group)
            values = [int(v) for v in agreed.tolist()]
        return values

    def _distributed_layout(self):
        """'tp', 'cp' (alone or with tp), 'pp', 'fsdp2', 'ep' or 'ddp'; None for cp or ep composed with another
        layout, DDP.join(), FSDP1 or no wrapper. Same on every rank."""
        try:
            from ..parallel_env import layout_signature
            env = layout_signature()
        except Exception:
            env = None
        if self._cp_size() > 1 or (env is not None and env.get("cp", 1) != 1):
            # The exchanges of a recompute are collectives: every rank keeps the same layers (MIN agreement).
            alone = env is not None and all(env.get(key, 1) == 1 for key in ("pp", "ep"))
            return (
                "cp" if alone and self._cp_size() > 1 and not _fsdp2_sharded(self.model) else None
            )
        try:
            from .ep_native import is_expert_parallel
            expert_parallel = is_expert_parallel(self.model)
        except Exception:
            expert_parallel = False
        if expert_parallel or (env is not None and env.get("ep", 1) != 1):
            # EP dispatch / combine are per-layer collectives: every rank keeps the same layers (MIN agreement).
            if not expert_parallel or (
                env is not None and any(env.get(key, 1) != 1 for key in ("tp", "pp"))
            ):
                return None
            if _fsdp2_sharded(self.model):
                return None
            return "ep"
        try:
            from .pp_native import is_pipeline_parallel
            if is_pipeline_parallel(self.model):
                return "pp"
        except Exception:
            pass
        try:
            from .tp_native import is_tensor_parallel
            if is_tensor_parallel(self.model):
                return "tp"
        except Exception:
            pass
        if env is not None and env.get("pp", 1) != 1:
            return None  # pipeline launch, unsplit model: not sized here
        if _fsdp2_sharded(self.model):
            return "fsdp2"
        if self._plain_ddp():
            return "ddp"
        return None

    @staticmethod
    def _cp_size():
        """Ranks that share each row: the layers of one hold 1 / size of its tokens."""
        import sys

        module = sys.modules.get("unsloth.context_parallel")
        manager = None if module is None else module.get_cp_manager()
        return int(getattr(manager, "size", 1) or 1)

    @staticmethod
    def _default_layout(layout):
        if layout == "ddp":
            return True
        if layout not in ("tp", "cp", "pp", "fsdp2", "ep"):
            return False
        key = "UNSLOTH_GC_KEEP_LAYERS_" + layout.upper()
        return os.environ.get(key, "1").strip().lower() not in ("0", "false", "no", "off")

    def _plain_ddp(self):
        """Inside the forward of a DistributedDataParallel wrapping this model, with no tensor / pipeline / context /
        expert parallel layout: every rank holds the same layers and the same batch shape. Every rank answers the
        same (one launch, one layout), so it decides whether the ranks meet in the agreement collective."""
        try:
            from torch.nn.parallel import DistributedDataParallel
            ddp = DistributedDataParallel._get_active_ddp_module()
        except Exception:
            return False
        if (
            ddp is None
            or getattr(ddp, "_join_config", None) is not None
            and ddp._join_config.enable
        ):
            return False
        if not any(module is self.model for module in ddp.module.modules()):
            return False
        try:
            from ..parallel_env import layout_signature
            layout = layout_signature()
            if any(layout.get(key, 1) != 1 for key in ("tp", "pp", "cp", "ep")):
                return False
        except Exception:
            return False
        return True

    @staticmethod
    def _single_process():
        try:
            from .loader_utils import is_distributed
            if is_distributed():
                return False
        except Exception:
            pass
        dist = getattr(torch, "distributed", None)
        try:
            return not (
                dist is not None
                and dist.is_available()
                and dist.is_initialized()
                and dist.get_world_size() > 1
            )
        except Exception:
            return False

    @staticmethod
    def _recount_offload():
        try:
            import unsloth_zoo.gradient_checkpointing as zoo_gc
            if zoo_gc.CURRENT_GC_INDEX == 0:
                zoo_gc.FIRST_PASS = True
                zoo_gc.LAST_GC_INDEX = 0
        except Exception:
            pass

    def _scale(self, batch, seq):
        s = self.sizing
        rows, measured_batch = s["rows"], s["batch"]
        seq = max(rows, int(seq))
        batch = max(measured_batch, int(batch))
        return batch * seq / (measured_batch * rows) * max(1.0, seq / rows) ** (s["exponent"] - 1)

    def _terms(self, batch, seq):
        s, scale = self.sizing, self._scale(batch, seq)
        return s["step"] * scale + s["persistent"], self.layer_bytes * scale

    def count_for(self, batch, seq):
        """Layers that fit a batch x seq training forward (never sized below the measured shape)."""
        s = self.sizing
        (activation_peak, per_layer), scale = self._terms(batch, seq), self._scale(batch, seq)
        fixed, margin = activation_peak + s["optimizer"], s.get("margin", self.MARGIN)
        full, shape = s.get("full"), s.get("full_shape")
        if full is not None and shape is not None and (batch > shape[0] or seq > shape[1]):
            full = None
        if full is not None:
            full -= fixed + margin
        count = self._count(s["usable"] - fixed, margin, scale, s.get("cap"), full)
        free = self._loop_free(activation_peak)
        # Measured room holds only up to the shape that peaked: a larger one grows every kept layer and the step.
        room = s.get("loop_room")
        if room is not None and (int(batch) > room[2][0] or int(seq) > room[2][1]):
            room = None
        count = self._loop_limited(
            count,
            per_layer,
            s.get("cap"),
            free,
            (s.get("loop_slack", 0), room[:2] if room is not None else None),
        )
        return min(count, s["eligible"])

    def _call_ratio(self):
        """Calls per layer relative to the least-called one: forwards repeated before planning (paired or no-grad
        trainer forwards, micro-batches) call every layer alike, only a loop calls some more often."""
        base = min((c for c in self.calls.values() if c > 0), default = 1)
        return {i: c / base for i, c in self.calls.items() if c > 0}

    def _kept_calls(self, kept):
        """Activation sets the kept layers hold in one forward: one per call of each."""
        ratio = self._call_ratio()
        return sum(max(1.0, ratio.get(i, 1.0)) for i in kept)

    def _loop_limited(
        self,
        count,
        per_layer,
        cap,
        free = None,
        measured = None,
    ):
        """`count` unless a looped model (layers called several times per forward, Inkling 2 Loop) would hold more
        than an explicit UNSLOTH_GC_KEEP_MAX_GB cap, or more than the free VRAM left after the step's activations,
        the optimizer and the margin (`free`); then the most layers within it. The call-blind count is spent from
        a FRACTION of the headroom; counting every call it can pass all of it, and the first planned step then
        peaks inside the margin before _fit_to_peak can trim it (Inkling 2 Mini on 40 GB: 9 kept, 38.5 GB)."""
        if count <= 0 or per_layer <= 0 or not any(r > 1 for r in self._call_ratio().values()):
            return count
        limits = [x for x in (cap, free) if x is not None]
        if not limits:
            return count
        limit = min(limits)
        slack, room = measured if measured is not None and measured[1] is not None else (0, None)
        grown = min(x for x in (cap, None if free is None else free + slack) if x is not None)
        cheapest = (
            min(1.0, (self.layer_bytes_min or 0) / self.layer_bytes) if self.layer_bytes else 0.0
        )
        for fit in range(min(count, len(self._eligible())), 0, -1):
            chosen = self._spaced(fit)
            held = self._kept_calls(chosen) * per_layer
            if held <= limit:
                return fit
            # Past the estimate only into measured room (_measure_loop_slack). Every layer is sized at the costliest
            # one's bytes and a larger plan can swap cheap kept layers for costly ones: charge the layers it adds at
            # the costliest, credit the ones it drops at the cheapest.
            if room is not None and held <= grown:
                base, room_bytes = room
                added = self._kept_calls([i for i in chosen if i not in base]) * per_layer
                dropped = (
                    self._kept_calls([i for i in base if i not in chosen]) * per_layer * cheapest
                )
                if added - dropped <= room_bytes:
                    return fit
        return 0

    @property
    def pending(self):
        """True until the plan has been in place for a training forward after the planning one: memory measured
        before that does not include the kept activations yet."""
        if self.sizing is not None:
            settled = self.forwards > 0 and self.sizing.get("corrected", True)
            return not settled and bool(self.handles)
        return self.started is not None and self.kept is None and bool(self.handles)

    def unmark(self):
        if self.kept is None:
            return
        for i in self.kept:
            layer = self._layer(i)
            if layer is not None:
                layer.__dict__.pop("_unsloth_skip_checkpoint", None)
        self.kept = []

    def _resize_pre_hook(self, module, args, kwargs):
        if torch.compiler.is_compiling() or self.sizing is None:
            return
        if not module.training or not torch.is_grad_enabled():
            return
        if self.recompute_next:
            self.recompute_next, self.backward_seen = False, False
            self.forwards += 1
            self.last_forward = (self._input_shape(args, kwargs) or self.sizing["target"], 0)
            return
        if not self.backward_seen:
            # Two forwards before a backward (chunked losses): kept layers would add up, so keep the planned count.
            self._stop_resizing(self.planned)
            return
        self.backward_seen = False
        self.forwards += 1
        self._fit_to_peak()
        shape = self._input_shape(args, kwargs)
        count = self.planned if shape is None else self.count_for(shape[0], shape[1])
        self.last_forward = (
            (self.sizing["target"] if shape is None else (shape[0], shape[1])),
            count,
        )
        if count != self.applied:
            self._apply(count)
        if count != self.forward_count:
            # Smart offloading counts the checkpointed calls of a forward: recount when that changes.
            self.forward_count = count
            self._recount_offload()


def _drop_partial_grads(model, marks):
    """Undo what an aborted micro-batch did to the gradients. `marks`: grad_marks() before it, {} when none was held.
    False (nothing changed) when a held gradient already has part of it added."""
    partial = []
    for p in model.parameters():
        if not p.requires_grad or p.grad is None:
            continue
        if marks and id(p) not in marks:
            return False
        grad, version = marks.get(id(p), (None, None))
        if grad is None:
            partial.append(p)
        elif p.grad is not grad or grad._version != version:
            return False
    for p in partial:
        p.grad = None
    return True


def _step_state(trainer):
    import copy

    def copied(value):
        if isinstance(value, dict):
            value = copy.copy(value)  # a defaultdict stays one
            value.update({k: copied(v) for k, v in value.items()})
            return value
        return list(value) if isinstance(value, list) else value

    held = trainer.__dict__
    names = ("_metrics", "_stored_metrics", "_total_train_tokens")
    model, norms = held.get("model"), held.get("_unsloth_running_stat_norms")
    if model is not None and (norms is None or norms[0] is not model):
        kind = torch.nn.modules.batchnorm._NormBase
        found = [m for m in model.modules() if isinstance(m, kind) and m.running_mean is not None]
        norms = held["_unsloth_running_stat_norms"] = (model, found)
    # In evaluation mode too: the step itself switches the model to training.
    norms = norms[1] if norms is not None else ()
    return (
        {k: copied(held[k]) for k in names if k in held},
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
        [(b, b.detach().clone()) for m in norms for b in m._buffers.values() if b is not None],
    )


def _restore_step_state(trainer, state):
    metrics, cpu, cuda, buffers = state
    trainer.__dict__.update(metrics)
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)
    with torch.no_grad():
        for buffer, before in buffers:
            buffer.copy_(before)


def _step_runs_once(trainer):
    """A failed step must not run again: the trainer generates inside it (GRPO and its family), several processes run
    it, or the optimizer already updated weights inside the failed backward (LOMO, *_layerwise, auto_fit.py)."""
    optim = str(getattr(getattr(trainer, "args", None), "optim", "")).lower()
    return (
        any(c.__name__.endswith(_MULTI_FORWARD_TRAINERS) for c in type(trainer).__mro__)
        or not _AutoCheckpointSkip._single_process()
        or getattr(trainer, "_unsloth_updates_in_backward", False)
        or "lomo" in optim
        or "layerwise" in optim
    )


def _give_back_after_oom(trainer, planner, marks):
    """What was freed, or None (nothing changed): there was nothing, or the step cannot run a second time."""
    import sys

    cache = sys.modules.get("unsloth.kernels.dequant_cache")
    cached = cache is not None and cache.cached_count() > 0
    kept = planner is not None and planner.can_give_back
    if (
        not (kept or cached)
        or marks is None
        or _step_runs_once(trainer)
        or not _drop_partial_grads(trainer.model, marks)
    ):
        return None
    _checkpoint_calls_start_over(recount = True)
    again = kept and planner.checkpoint_all()
    if cached:
        cache.clear_dequant_cache(oom = True)
        # It refills after the next optimizer step. A second failure with it means this run has no room for it.
        if cache.STATS["oom_clears"] > 1:
            cache._DISABLED = True
    return "less" if again else "kept" if kept else "cached"


def _gguf_int8_can_leave(trainer):
    import sys
    packed = sys.modules.get("unsloth.models.gguf_packed")
    return packed is not None and bool(
        packed.automatic_gguf_int8_bases(getattr(trainer, "model", None))
    )


def _set_grads_aside(trainer, marks):
    if marks == {} or _step_runs_once(trainer) or not _gguf_int8_can_leave(trainer):
        return None
    held = [(p, p.grad) for p in trainer.model.parameters() if p.requires_grad]
    for p, _ in held:
        p.grad = None
    return held


def _add_grads_back(held, finished):
    with torch.no_grad():
        for p, grad in held:
            if grad is not None:
                p.grad = grad.add_(p.grad) if finished and p.grad is not None else grad
            elif not finished:
                p.grad = None


def _gguf_int8_after_oom(trainer, marks):
    if (
        marks is None
        or not _gguf_int8_can_leave(trainer)
        or _step_runs_once(trainer)
        or not _drop_partial_grads(trainer.model, marks)
    ):
        return None
    _checkpoint_calls_start_over(recount = True)
    return "int8"


def _checkpoint_calls_start_over(recount):
    import sys
    zoo_gc = sys.modules.get("unsloth_zoo.gradient_checkpointing")
    if zoo_gc is not None:
        zoo_gc.CURRENT_GC_INDEX = 0
        zoo_gc.BACKWARD_PASS = True
        # An unfinished count is wrong; a finished one stays right for the batches that still run together.
        if recount or getattr(zoo_gc, "FIRST_PASS", True):
            _AutoCheckpointSkip._recount_offload()


def _step_draws_random(trainer, state):
    """Dropout: rows alone draw other masks than the batch, so loss and random state would differ."""
    _, cpu, cuda, _ = state
    if not torch.equal(cpu, torch.get_rng_state()):
        return True
    if cuda is not None and any(
        not torch.equal(a, b) for a, b in zip(cuda, torch.cuda.get_rng_state_all())
    ):
        return True
    for m in trainer.model.modules():
        p = m.p if isinstance(m, torch.nn.modules.dropout._DropoutNd) else None
        p = getattr(m, "attention_dropout", None) if p is None else p
        if m.training and isinstance(p, (int, float)) and p > 0:
            return True
    return False


def _rows_alone_after_oom(trainer, marks, state):
    import sys

    varlen_pack = sys.modules.get("unsloth.models.varlen_pack")
    held = trainer.__dict__
    last = None if varlen_pack is None else held.pop(varlen_pack.TOGETHER, None)
    if last is None:
        return None
    # KTO: the forward that holds the activations, not a shorter one without gradients after it.
    failed = last[1] or last[0]
    if (
        failed >= held.get(varlen_pack.ALONE_FROM, math.inf)
        or varlen_pack.rows_alone_mode() != "auto"
        or marks is None
        or _step_runs_once(trainer)
        or _step_draws_random(trainer, state)
        or not _drop_partial_grads(trainer.model, marks)
    ):
        return None
    _checkpoint_calls_start_over(recount = False)
    held[varlen_pack.ALONE_FROM] = failed
    return "rows"


def _oom_retry_covers(trainer):
    plan = _AutoCheckpointSkip
    if _step_runs_once(trainer):
        return plan.RETRY_NO
    micro_batches = getattr(getattr(trainer, "args", None), "gradient_accumulation_steps", None)
    # UNSLOTH_TOKEN_BUDGET cuts a batch into chunks that accumulate too.
    chunks = "_unsloth_token_budget_splits" in getattr(trainer, "__dict__", {})
    return plan.RETRY_ALWAYS if micro_batches == 1 and not chunks else plan.RETRY_MOSTLY


def _before_oom_retry(trainer, state, freed):
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    _restore_step_state(trainer, state)
    if freed == "rows":
        if trainer.__dict__.get("_unsloth_rows_alone_said", False):
            return
        trainer.__dict__["_unsloth_rows_alone_said"] = True
        note = (
            "Out of memory with all answers of the batch in one forward. Retrying this step one answer at a time, "
            "as for every batch of this size or longer from now on: same loss and gradients, less memory. "
            "UNSLOTH_PREFERENCE_ROWS_ALONE = 1 always does this, 0 never."
        )
    elif freed == "int8":
        from .gguf_packed import leave_gguf_int8
        leave_gguf_int8(trainer.model)
        note = (
            "Out of memory: the faster int8 base of this packed GGUF model needs more room than the packed blocks. "
            "Running this step again on the packed blocks, and training on that way: less memory, slower steps. "
            "UNSLOTH_GGUF_LORA_INT8 = 0 always trains on the packed blocks, = 1 always on int8."
        )
    elif freed == "cached":
        note = (
            "Out of memory while decoded 4-bit weights were cached in free GPU memory. Retrying this step without "
            "them. UNSLOTH_NF4_DEQUANT_CACHE = 0 never caches them."
        )
    else:
        note = (
            "Out of memory while gradient checkpointing kept some decoder layers' activations. Retrying this step "
            "with every layer recomputed, "
            + ("then keeping fewer. " if freed == "less" else "and training on that way. ")
            + "UNSLOTH_GC_KEEP_LAYERS = 0 always recomputes them."
        )
    print("Unsloth: " + note)


def _retry_step_on_oom(training_step):
    @functools.wraps(training_step)
    def _unsloth_training_step_retrying_oom(self, *args, **kwargs):
        import sys

        window = getattr(sys.modules.get("unsloth.models._layer_major_ga"), "_TLS", None)
        if getattr(window, "passthrough", False):
            # One of several interleaved micro-batches: the window undoes a failed one itself.
            return training_step(self, *args, **kwargs)
        planner = getattr(getattr(self, "model", None), "_unsloth_auto_skip", None)
        if not isinstance(planner, _AutoCheckpointSkip):
            planner = None
        elif planner.trainer is None or planner.trainer() is not self:
            planner.serve(self)
        # The first micro-batch after an optimizer step starts without gradients. A later one adds to held gradients.
        step = getattr(getattr(self, "state", None), "global_step", None)
        if step is not None and self.__dict__.get("_unsloth_last_micro_step") != step:
            self.__dict__["_unsloth_last_micro_step"] = step
            marks = {}
        else:
            marks = None if planner is None else planner.grad_marks()
        state, freed = _step_state(self), None
        varlen_pack = sys.modules.get("unsloth.models.varlen_pack")
        if varlen_pack is not None:
            adds = marks != {} and not _step_runs_once(self)
            self.__dict__[varlen_pack.ADDS_TO_GRADS] = adds
            varlen_pack.step_starts(self)
        held, finished = _set_grads_aside(self, marks), False
        marks = marks if held is None else {}
        try:
            while True:
                try:
                    loss = training_step(self, *args, **kwargs)
                    finished = True
                    return loss
                except torch.cuda.OutOfMemoryError:
                    if varlen_pack is not None:
                        marks = varlen_pack.restore_held_grads(self, marks)
                    if freed == "rows":
                        raise
                    freed = None if freed else _give_back_after_oom(self, planner, marks)
                    freed = freed or _gguf_int8_after_oom(self, marks)
                    freed = freed or _rows_alone_after_oom(self, marks, state)
                    if freed is None:
                        raise
                # Outside the handler: the traceback, and with it the aborted graph, is gone.
                _before_oom_retry(self, state, freed)
                state = _step_state(self)
        finally:
            if held is not None:
                _add_grads_back(held, finished)
            if varlen_pack is not None:
                self.__dict__.pop(varlen_pack.HELD_GRADS, None)
                self.__dict__[varlen_pack.ADDS_TO_GRADS] = False

    return _unsloth_training_step_retrying_oom


def checkpoint_skip_pending():
    """An installed checkpoint_skip_layers = "auto" plan has not yet run a training forward with its kept
    layers: memory-budgeted caches wait for a safe point measured with the plan in place."""
    live = _AutoCheckpointSkip.LIVE
    try:
        return live is not None and any(planner.pending for planner in list(live))
    except Exception:
        return False


def skip_checkpointing(model, layers = 0):
    """get_peft_model(checkpoint_skip_layers = K | "max"): K decoder layers (evenly spaced; "max" =
    all) keep their activations instead of recomputing them in backward. Faster, at the cost of
    each layer's activations on the card. "auto" is the default with layers 0 and UNSLOTH_GC_KEEP_LAYERS unset
    (one GPU, or torchrun with DDP, TP, CP, PP, FSDP2 or EP; no vLLM or block swap). UNSLOTH_GC_KEEP_LAYERS = 0 opts out."""
    quiet = False
    if not layers:
        layers = _gc_keep_layers_env()
        if layers is None:
            quiet = (
                _default_checkpoint_skip_allowed(distributed_ok = True)
                and getattr(model, "_unsloth_block_swap", None) is None
            )
            layers = "auto" if quiet else 0
    if layers != "auto":
        # An explicit value replaces an earlier "auto" planner on the same model.
        planner = getattr(model, "_unsloth_auto_skip", None)
        if planner is not None:
            planner.remove()
            planner.unmark()
    # Any new value, "auto" included, replaces an earlier keep count (UNSLOTH_GC_KEEP_LAYERS at load).
    previous = getattr(model, "_unsloth_kept_layers", None)
    if previous:
        layer_list = find_decoder_layers(model)
        for i in previous:
            if 0 <= i < len(layer_list):
                layer_list[i].__dict__.pop("_unsloth_skip_checkpoint", None)
        model._unsloth_kept_layers = []
    if not layers:
        return []
    if layers == "auto":
        _AutoCheckpointSkip.install(model, quiet = quiet)
        return []
    chosen = _mark_checkpoint_skips(model, layers)
    model._unsloth_kept_layers = list(chosen)
    return chosen


def _mark_checkpoint_skips(model, layers):
    """Mark K evenly spaced eligible decoder layers ("max" = all) to keep their activations."""
    layer_list = find_decoder_layers(model)
    swapper = getattr(model, "_unsloth_block_swap", None)
    swapped = set(getattr(swapper, "indices", None) or ())
    eligible = [
        i
        for i, layer in enumerate(layer_list)
        if i not in swapped
        and hasattr(layer, "gradient_checkpointing")
        and not _pipeline_stand_in(layer)
        and not _stores_shared_kv(layer)
    ]
    if layers == "max":
        chosen = eligible
    else:
        count = max(0, min(int(layers), len(eligible)))
        chosen = (
            [eligible[(k + 1) * len(eligible) // count - 1] for k in range(count)] if count else []
        )
    for i in chosen:
        _mark_layer_kept(layer_list[i])
    return chosen


def _mark_layer_kept(layer):
    """One decoder layer keeps its activations (its gradient checkpointing flag reads False while marked)."""
    if not hasattr(layer, "gradient_checkpointing"):
        return
    current = layer.__dict__.pop("gradient_checkpointing", None)
    _skip_aware_flag(type(layer))
    if current is not None:
        layer.__dict__["_unsloth_gc_flag"] = current
    layer.__dict__["_unsloth_skip_checkpoint"] = True


from .._gc_kwargs import patch_gradient_checkpointing_enable_kwargs

patch_gradient_checkpointing_enable_kwargs()


def usable_cuda_bytes(device):
    """Bytes this process can still allocate on `device`: free card memory plus blocks torch's
    caching allocator holds unused, capped by torch.cuda.set_per_process_memory_fraction."""
    free, total = torch.cuda.mem_get_info(device)
    allocated = torch.cuda.memory_allocated(device)
    usable = free + torch.cuda.memory_reserved(device) - allocated
    fraction = _memory_fraction(device)
    if fraction < 1.0:
        usable = min(usable, int(total * fraction) - allocated)
    return max(0, int(usable))


def capped_cuda_free_bytes(device):
    """Free bytes on `device`, capped at set_per_process_memory_fraction's budget (`fraction * total - allocated`)."""
    free, total = torch.cuda.mem_get_info(device)
    fraction = _memory_fraction(device)
    if 0.0 < fraction < 1.0:
        free = max(
            0, min(int(free), int(total * fraction) - int(torch.cuda.memory_allocated(device)))
        )
    return free


def remember_offload_max_memory(model, planner_kwargs):
    """Keep the per-GPU `max_memory` the load was given on the model, so the offload_layers re-plans after the load
    (get_peft_model, the trainer) stay inside the same budget instead of filling the card. Nothing is recorded
    without a cap."""
    budget = (planner_kwargs or {}).get("max_memory") if isinstance(planner_kwargs, dict) else None
    if not isinstance(budget, dict) or model is None:
        return None
    from .loader_utils import _as_bytes

    caps = {}
    for key, value in budget.items():
        if isinstance(key, bool) or not isinstance(key, int):
            continue
        size = _as_bytes(value)
        if size is not None:
            caps[key] = size
    if caps:
        model.__dict__["_unsloth_offload_max_memory"] = caps
    return caps or None


def _offload_device_caps(model):
    for m in _wrapper_chain(model):
        caps = m.__dict__.get("_unsloth_offload_max_memory") if hasattr(m, "__dict__") else None
        if caps:
            return caps
    return None


def _capped_usable_bytes(device, caps):
    """usable_cuda_bytes, held under the load's `max_memory` for that card: the cap less what this process holds.
    Negative when the process already holds more than the cap, so the planners reclaim the overage too."""
    usable = usable_cuda_bytes(device)
    if not caps:
        return usable
    index = device if isinstance(device, int) else getattr(torch.device(device), "index", None)
    if index is None:
        index = torch.cuda.current_device()
    cap = caps.get(index)
    if cap is None:
        return usable
    return min(usable, int(cap) - torch.cuda.memory_allocated(device))


def _offload_free_bytes(model, devices):
    """Bytes each of `devices` can give the offload plan: usable memory, under the load's max_memory if it set one."""
    caps = _offload_device_caps(model)
    return {device: _capped_usable_bytes(device, caps) for device in devices}


def _memory_fraction(device):
    """set_per_process_memory_fraction for `device` (1.0 when unset); torch < 2.6 has no getter, so the value
    recorded when it was set."""
    try:
        get_fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
        if get_fraction is not None:
            return float(get_fraction(device))
        from ..kernels.dequant_cache import _fraction

        if device is not None:
            device = (
                torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
            )
        index = getattr(device, "index", None)
        return _fraction(index if index is not None else torch.cuda.current_device())
    except Exception:
        return 1.0


def _host_embedding_saves_nothing(model, device, need):
    """Whether host RAM is no better place for an embedding while `need` bytes are not free: on a GPU that shares its
    memory with the CPU the copy takes the same RAM. It still helps under a max_memory or memory fraction cap."""
    if not _shares_host_memory(device) or _offload_device_caps(model):
        return False
    free = torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device)
    return free - torch.cuda.memory_allocated(device) < need


def offload_embedding_if_tight(
    model,
    seq_len = None,
    at_load = False,
):
    """offload_embedding = "auto": move the input embedding to host RAM only when its GPU lacks a
    training step's reserve (activations, logits, trainable state), on any architecture. Runs after
    the load and again in get_peft_model, once the trainable parameters are known."""
    if estimate_training_reserve_bytes is None or not torch.cuda.is_available():
        return False
    if getattr(model, "_unsloth_offload_embedding_mode", None) != _OFFLOAD_EMBEDDING_AUTO:
        return False
    try:
        weight = getattr(model.get_input_embeddings(), "weight", None)
    except Exception:
        return False
    if weight is None or weight.device.type != "cuda":
        return False
    reserve, _ = _training_reserve_bytes(model, seq_len, trainable = not at_load)
    if _offload_free_bytes(model, [weight.device])[weight.device] >= reserve:
        return False
    if _host_embedding_saves_nothing(model, weight.device, reserve):
        return False
    return _offload_embedding_for_room(model, require_frozen = not at_load)


def embedding_tight_at_load(
    model,
    nbytes,
    device,
    seq_len = None,
):
    """Whether an embedding of `nbytes` placed on `device` leaves less than a step's reserve; None if unmeasurable."""
    if estimate_training_reserve_bytes is None or not torch.cuda.is_available():
        return None
    try:
        reserve, _ = _training_reserve_bytes(model, seq_len, trainable = False)
        usable = usable_cuda_bytes(device)
        if _host_embedding_saves_nothing(model, device, reserve + nbytes):
            return usable < nbytes  # the move holds both copies for a moment
        return usable - nbytes < reserve
    except Exception:
        return None


def _gguf_planner_view(model):
    try:
        from .gguf_packed import gguf_offload_planner_view
    except ImportError:
        return contextlib.nullcontext()
    return gguf_offload_planner_view(model)


def _auto_offload_host_bytes(layers, indices):
    """Host RAM the swapped layers take: only what BlockSwap moves (frozen, non-LoRA weights)."""
    total = 0
    for i in indices:
        if _block_swap_swappable is not None:
            params = [p for _, p in _block_swap_swappable(layers[i])]
        else:
            params = [
                p
                for n, p in layers[i].named_parameters()
                if not p.requires_grad and "lora_" not in n
            ]
        total += sum(p.nbytes for p in params if p.device.type == "cuda")
    return total


class AutoOffloadDoesNotFit(RuntimeError):
    """offload_layers = "auto" has no plan for the trainer's batch: the step would run out of memory."""


# training_step_bytes came out up to 14% above a measured step.
_STEP_SURELY_TAKES = 0.85


def _step_cannot_fit(free, step):
    """`step`: training_step_bytes of the trainer's real rows, None when their length is not known: nothing is refused."""
    return step is not None and free < _STEP_SURELY_TAKES * step


def _auto_offload_too_big_message(batch_size, seq_len, reserve, free, swapped, n_layers):
    return (
        f"Unsloth: offload_layers = 'auto' cannot fit per_device_train_batch_size = {batch_size} at "
        f"{seq_len} tokens: a training step needs about {reserve / 2**30:.2f} GiB of GPU memory, but only "
        f"{max(0, free) / 2**30:.2f} GiB is free even with {swapped} of {n_layers} decoder layers in host RAM. "
        "Lower per_device_train_batch_size (raise gradient_accumulation_steps to keep the effective batch) "
        "or max_seq_length."
    )


def _auto_block_swap_indices(
    model,
    prefetch_depth,
    batch_size = None,
    seq_len = None,
    optim = None,
    args = None,
    options = None,
    step = None,
):
    """The layers "auto" swaps. `step` (see _step_cannot_fit): refuse a batch that does not fit instead of a warning."""
    if auto_swap_indices is None:
        raise ImportError(
            "Unsloth: offload_layers = 'auto' needs a newer unsloth_zoo. "
            "Run `pip install --upgrade unsloth_zoo`."
        )
    layers = find_decoder_layers(model)
    rows = batch_size or _AUTO_OFFLOAD_BATCH_SIZE
    reserve, seq_len = _training_reserve_bytes(
        model, seq_len, batch_size = rows, optim = optim, args = args, options = options
    )

    def capped_free():
        # Without a load-time max_memory the planner measures the cards itself, as before.
        if _offload_device_caps(model) is None:
            return {}
        return {"free_bytes": _offload_free_bytes(model, _layer_devices(layers))}

    with _gguf_planner_view(model):
        indices, left = auto_swap_indices(layers, reserve, prefetch_depth, **capped_free())
    # Only the looked-up rows cross PCIe, so the embedding goes before any layer.
    if indices and _offload_embedding_for_room(model):
        with _gguf_planner_view(model):
            indices, left = auto_swap_indices(layers, reserve, prefetch_depth, **capped_free())
    if (
        indices
        and host_offload_budget_bytes is not None
        and (disk_tier_reason is None or disk_tier_reason() is not None)
    ):
        budget = host_offload_budget_bytes()
        need = _auto_offload_host_bytes(layers, indices)
        if budget is not None and need > budget:
            message = (
                f"Unsloth: offload_layers = 'auto' would move {need / 2**30:.2f} GiB to host RAM, but only "
                f"{budget / 2**30:.2f} GiB is free after the system reserve"
            )
            free = _offload_free_bytes(model, _layer_devices(layers)) if step is not None else {}
            if free and _step_cannot_fit(min(free.values()), step):
                raise AutoOffloadDoesNotFit(
                    message
                    + f". Lower per_device_train_batch_size (now {rows}) or max_seq_length, "
                    "or set UNSLOTH_OFFLOAD_HOST_LIMIT."
                )
            print(message + ", so nothing is swapped.")
            return []
    if not indices:
        print(
            f"Unsloth: offload_layers = 'auto' swaps nothing: every GPU keeps the "
            f"{reserve / 2**30:.2f} GiB a {seq_len}-token step needs."
        )
    else:
        print(
            f"Unsloth: offload_layers = 'auto' keeps {len(indices)} of {len(layers)} decoder layers "
            f"in host RAM so {reserve / 2**30:.2f} GiB stays free for a {seq_len}-token step."
        )
    if left > 0:
        if _step_cannot_fit(reserve - left, step):
            raise AutoOffloadDoesNotFit(
                _auto_offload_too_big_message(
                    rows, seq_len, step, reserve - left, len(indices), len(layers)
                )
            )
        print(
            f"Unsloth: offload_layers = 'auto' is still {left / 2**30:.2f} GiB short; "
            "lower max_seq_length, or load with from_pretrained(offload_layers = 'auto')."
        )
    return indices


def _wrapper_chain(model):
    """`model` and the models it wraps (PeftModel -> LoraModel -> the HF model), outermost first."""
    chain, seen = [], set()
    while model is not None and id(model) not in seen and hasattr(model, "__dict__"):
        chain.append(model)
        seen.add(id(model))
        inner = model.__dict__.get("base_model")
        if inner is None:
            inner = model.__dict__.get("_modules", {}).get("base_model")
        if inner is None:
            inner = model.__dict__.get("_modules", {}).get("model")
        model = inner
    return chain


EXPERT_LORA_NOTE_ATTR = "_unsloth_auto_offload_expert_lora_note"
EXPERT_LORA_RANK_ATTR = "_unsloth_auto_offload_expert_lora_rank"


def _expert_rank_pattern_key(name):
    """Pattern key for a target parameter: matches its path (newer PEFT) or its module's path (older PEFT)."""
    module, _, param = str(name).rpartition(".")
    if not module:
        return re.escape(str(name))
    return f"{re.escape(module)}(?:\\.{re.escape(param)})?"


def _pattern_names(patterns, name):
    """Whether a rank / alpha pattern key covers target parameter `name` by its path or its module's (dotted suffix)."""
    name = str(name)
    paths = (name, name.rpartition(".")[0]) if "." in name else (name,)
    return any(re.match(rf"(.*\.)?({key})$", path) for key in (patterns or {}) for path in paths)


def _names_an_expert_stack(name):
    return any("expert" in part.lower() for part in str(name).split(".")[:-1])


def _expert_stack_targets(model, target_parameters):
    """Expert-stack entries of target_parameters; a bare suffix expands only to the expert params it names."""
    out, params = [], None
    for target in map(str, target_parameters):
        if _names_an_expert_stack(target):
            out.append(target)
            continue
        if params is None:
            params = [name for name, _ in model.named_parameters()]
        out.extend(
            name
            for name in params
            if (name == target or name.endswith("." + target)) and _names_an_expert_stack(name)
        )
    return list(dict.fromkeys(out))


def _expert_lora_lower_rank_opted_in():
    return os.environ.get("UNSLOTH_OFFLOAD_EXPERT_LORA_LOWER_RANK", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _agree_on_expert_lora_rank(model, cap, r):
    """Lowest expert-stack rank any DDP rank has room for, so adapter shapes match (None when all fit `r`)."""
    import torch.distributed as dist

    if not dist.is_available():
        return cap
    device = next((p.device for p in model.parameters() if p.device.type == "cuda"), None)
    if not dist.is_initialized():
        # The group the Trainer's accelerate state would create; the Trainer reuses it.
        from ..nccl_env import init_default_process_group
        init_default_process_group("nccl" if device is not None else "gloo", device = device)
    if "nccl" not in str(dist.get_backend()).lower():
        device = torch.device("cpu")
    elif device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    agreed = torch.tensor([cap or r], dtype = torch.int64, device = device)
    dist.all_reduce(agreed, op = dist.ReduceOp.MIN)
    agreed = int(agreed.item())
    return agreed if agreed < r else None


def cap_expert_lora_rank(
    model,
    r,
    lora_alpha,
    target_parameters,
    rank_pattern = None,
    alpha_pattern = None,
    use_rslora = False,
):
    # 0 = the 'auto' plan ran and capped nothing (it still joins the DDP agreement); absent = no 'auto' plan.
    planned = [
        getattr(m, EXPERT_LORA_RANK_ATTR)
        for m in _wrapper_chain(model)
        if getattr(m, EXPERT_LORA_RANK_ATTR, None) is not None
    ]
    if (
        not planned
        or not target_parameters
        or isinstance(target_parameters, str)
        or not isinstance(r, int)
        or isinstance(r, bool)
    ):
        return rank_pattern, alpha_pattern
    cap = next((c for c in planned if c), None)
    # Same on every rank, so either all ranks reach the collective or none do.
    if _expert_lora_lower_rank_opted_in():
        from .loader_utils import is_distributed
        if is_distributed():
            cap = _agree_on_expert_lora_rank(model, cap, r)
    if not cap or r <= cap:
        return rank_pattern, alpha_pattern
    names = [
        t
        for t in _expert_stack_targets(model, target_parameters)
        if not _pattern_names(rank_pattern, t)
    ]
    if not names:
        return rank_pattern, alpha_pattern
    callers_alpha = dict(alpha_pattern or {})
    rank_pattern = dict(rank_pattern or {})
    alpha_pattern = dict(alpha_pattern or {})
    # First matching key wins in PEFT: pin the caller's rank keys to lora_alpha ahead of the expert keys.
    for key in rank_pattern:
        alpha_pattern.setdefault(key, lora_alpha)
    alpha = lora_alpha * ((cap / r) ** 0.5 if use_rslora else cap / r)
    if float(alpha).is_integer():
        alpha = int(alpha)
    for name in names:
        key = _expert_rank_pattern_key(name)
        rank_pattern[key] = cap
        if not _pattern_names(callers_alpha, name):
            alpha_pattern[key] = alpha
    print(
        f"Unsloth: LoRA rank {r} requested, the expert stacks train at rank {cap} (lora_alpha {alpha:.4g}, the same "
        f"update scale; every other adapter keeps rank {r}): offload_layers = 'auto' found no layer count with room "
        f"for rank {r} on them on this GPU. To force rank {r} there, load with a fixed offload_layers count (more "
        "layers offloaded, slower) instead of 'auto'."
    )
    return rank_pattern, alpha_pattern


def raise_if_expert_lora_shortfall(model, error):
    """get_peft_model ran out of GPU memory on a model whose offload_layers = 'auto' plan found no layer count that
    leaves room for LoRA on the expert stacks: raise the plan's reason and the way out instead of a bare OOM."""
    note = next(
        (
            getattr(m, EXPERT_LORA_NOTE_ATTR)
            for m in _wrapper_chain(model)
            if getattr(m, EXPERT_LORA_NOTE_ATTR, None)
        ),
        None,
    )
    if note is None:
        return
    # Same exception type, so callers that catch out-of-memory errors still do.
    raise torch.OutOfMemoryError(
        "Unsloth: get_peft_model ran out of memory on the GPU creating the adapters. offload_layers = 'auto' "
        f"warned at load: {note} Pass target_modules = "
        '["q_proj", "k_proj", "v_proj", "o_proj"] (or other non-expert linears), lower the rank, or use a GPU with '
        "more memory."
    ) from error


def _expert_lora_params(model, lora_config):
    targets = _expert_stack_targets(model, getattr(lora_config, "target_parameters", None) or ())
    if not targets:
        return 0
    patterns, total = getattr(lora_config, "rank_pattern", None) or {}, 0
    with block_swap_shaped(model):
        for name, p in model.named_parameters():
            if "lora_" in name or not any(name == t or name.endswith("." + t) for t in targets):
                continue
            dims = getattr(p, "packed_dims", None)
            if callable(dims):
                dims = dims()
            else:
                dims = getattr(getattr(p, "quant_state", None), "shape", None) or p.shape
            dims = tuple(dims)
            if len(dims) != 3:
                continue
            rank = next(
                (r for key, r in patterns.items() if _pattern_names({key: r}, name)), lora_config.r
            )
            total += int(rank) * dims[0] * (dims[1] + dims[2])
    return total


LORA_CALL = contextvars.ContextVar("unsloth_lora_call", default = None)


def expert_lora_room_enabled():
    """bf16 GPUs only: the load already found no layer count that fits float32 adapters."""
    value = os.environ.get("UNSLOTH_OFFLOAD_EXPERT_LORA_ROOM", "1").strip().lower()
    return value not in ("0", "false", "no", "off") and torch.cuda.is_bf16_supported()


def _expert_lora_may_be_bf16(model):
    asked = (LORA_CALL.get() or {}).get("dtype")
    if asked is not None:
        from ..optimizers.bf16_stochastic_rounding import resolve_lora_dtype
        if resolve_lora_dtype(asked) is None:
            return False
    from .loader import _auto_bf16_lora_state

    return bool(_auto_bf16_lora_state(model)[0])


def make_room_for_expert_lora(model, lora_config):
    if (
        not _load_plan_left_out_expert_lora(model)
        or getattr(model, "_unsloth_offload_layers_auto_ddp", False)
        or not torch.cuda.is_available()
        or not expert_lora_room_enabled()
        or estimate_training_reserve_bytes is None
        or training_step_bytes is None
    ):
        return
    from .loader_utils import is_distributed

    if is_distributed():
        return
    layers = find_decoder_layers(model)
    devices = _layer_devices(layers)
    if len(devices) != 1:
        return
    experts = _expert_lora_params(model, lora_config)
    if not experts or not _expert_lora_may_be_bf16(model):
        return
    # adamw_8bit per weight: bf16 weight, gradient and two 8-bit moments; PEFT's float32 weight fits too.
    per = 2 + 2 + 2
    dense = 0
    if lora_param_count is not None:
        with block_swap_shaped(model):
            dense = lora_param_count(layers, lora_config.r, expert_stacks = False)
    seq_len = getattr(model, "max_seq_length", None) or 2048

    def bytes_for(estimate, expert_params):
        return estimate(model.config, seq_len, extra_bytes = (dense + expert_params) * per)

    reserve, step = (
        bytes_for(f, experts) for f in (estimate_training_reserve_bytes, training_step_bytes)
    )

    def planned():
        call = LORA_CALL.get()
        if call is not None:
            call["planned_bf16"] = True
        model._unsloth_expert_lora_room = seq_len

    free = _offload_free_bytes(model, devices)
    if min(free.values()) >= reserve:
        planned()
        return
    if _offload_embedding_for_room(model):
        free = _offload_free_bytes(model, devices)
    swapper = getattr(model, "_unsloth_block_swap", None)
    grows = hasattr(swapper, "can_extend") and swapper.can_extend()
    picks, room, before = [], dict(free), len(getattr(swapper, "indices", None) or ())
    if grows:
        with _gguf_planner_view(model):
            picks, room = swapper.more_layers(layers, reserve, free)
            host = _auto_offload_host_bytes(layers, picks)
        budget = host_offload_budget_bytes() if host_offload_budget_bytes is not None else None
        if budget is not None and host > budget:
            picks, room = [], dict(free)
    left = min(room.values())
    # 0.75 is the measured real/estimate ratio at rank 16, 8,192 tokens (Qwen4-35B-A3B).
    lean = dense + experts
    if left < 0.75 * (step - lean):
        spare = left / _STEP_SURELY_TAKES - bytes_for(training_step_bytes, 0)
        rank = int(lora_config.r * spare / max(1, step - bytes_for(training_step_bytes, 0)))
        raise torch.OutOfMemoryError(
            f"Unsloth: LoRA rank {lora_config.r} on the expert stacks does not fit this GPU: a {seq_len}-token training "
            f"step with them needs about {step / 2**30:.2f} GiB, and {max(0, left) / 2**30:.2f} GiB is free with "
            f"{before + len(picks)} of {len(layers)} decoder layers in host RAM. "
            + (f"r = {rank} should fit. Otherwise lower" if 0 < rank < lora_config.r else "Lower")
            + ' max_seq_length, or train the other layers only: target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"].'
        )
    if picks:
        _drop_layer_int8(layers, picks)
        picks = swapper.extend(layers, picks)
        from ._qat_lora_merged_experts import place_masters_for_offload

        place_masters_for_offload(model)
    planned()
    print(
        f"Unsloth: offload_layers = 'auto' keeps {before + len(picks)} of {len(layers)} decoder layers in host RAM "
        f"({before} before) to train LoRA rank {lora_config.r} on the expert stacks. Unsloth's trainer keeps the adapters "
        "in bfloat16 to save memory. Without them (target_modules of the attention only) fewer layers leave the GPU, so steps are faster."
        + (
            f' If training runs out of memory, optim = "adamw_4bit_unsloth" needs about {lean / 2**30:.1f} GiB less '
            "than adamw_8bit."
            if left < step
            else ""
        )
    )


def _promote_disk_layers_to_spare_vram(
    swapper,
    reserve,
    free,
    margin = 2 * 1024**3,
    caps = None,
):
    # UNSLOTH_OFFLOAD_DISK_TO_VRAM=0 keeps all spare memory free (disk and host RAM layers alike).
    if os.environ.get("UNSLOTH_OFFLOAD_DISK_TO_VRAM", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return 0
    keep = reserve + max(margin, reserve // 4)
    # Host RAM layers are copied at the first training step (_promote_host_layers_at_step), measured as free then:
    # a teacher placed after the constructor is counted, and memory freed after it is used.
    if getattr(swapper, "promote_host_to_vram", None) is not None:
        swapper.__dict__["_unsloth_host_promotion_keep"] = keep
    budgets = {device: f - keep for device, f in free.items() if f > keep}
    if not budgets:
        return 0
    moved = 0
    promote = getattr(swapper, "promote_disk_to_vram", None)
    if promote is not None:
        try:
            moved, _ = promote(budgets)
        except Exception as e:
            print(f"Unsloth: offload_layers kept its disk layers on disk ({e}).")
            return 0
        if moved:
            free = {device: _capped_usable_bytes(device, caps) for device in budgets}
            budgets = {device: f - keep for device, f in free.items() if f > keep}
    return moved


def _replan_load_auto_offload_for_adapters(model, swapper):
    """from_pretrained(offload_layers = "auto") plans before any adapter exists, so it reserves room for LoRA on
    every linear and expert stack. Once get_peft_model attached the real adapters (often attention / dense linears
    only), bring back to the GPU the layers the smaller reserve no longer needs. Never moves more layers out, and
    keeps the load-time plan when the restore does not fit or nothing would come back."""
    # The load marked the HF model; get_peft_model hands its PEFT wrapper. Clear the mark wherever it lives.
    chain = _wrapper_chain(model)
    depth = next(
        (
            m.__dict__["_unsloth_offload_layers_load_auto"]
            for m in chain
            if "_unsloth_offload_layers_load_auto" in m.__dict__
        ),
        None,
    )
    for m in chain:
        m.__dict__.pop("_unsloth_offload_layers_load_auto", None)
    if depth is not None and not getattr(model, "_unsloth_offload_layers_auto_ddp", False):
        # The load priced adamw_8bit: the trainer re-plans for a heavier optimizer or for adapters the load left out.
        model._unsloth_offload_layers_optim = depth
    if (
        depth is None
        # Under DDP each rank keeps its load-time plan (the ignore list follows the request).
        or getattr(model, "_unsloth_offload_layers_auto_ddp", False)
        or getattr(model, "peft_config", None) is None
        or auto_swap_indices is None
        or estimate_training_reserve_bytes is None
        or not torch.cuda.is_available()
    ):
        return swapper
    old = list(getattr(swapper, "indices", None) or ())
    if not old:
        return swapper
    layers = find_decoder_layers(model)
    plan_depth = auto_plan_depth(depth)
    reserve, _ = _training_reserve_bytes(model, batch_size = _AUTO_OFFLOAD_BATCH_SIZE)
    restore = _offload_restore_bytes(swapper)
    free = _offload_free_bytes(model, _layer_devices(layers))
    if not free or any(need > free.get(device, 0) for device, need in restore.items()):
        # Keep the load-time plan; _promote_disk_layers_for_trainer spends the room the real batch leaves.
        model._unsloth_offload_disk_to_vram = True
        return swapper
    # Swapped layers are 0-element placeholders on the card: estimate the count from their host copies first.
    per_layer = max(1, swapper.host_bytes() // len(old))
    short = max(reserve - (f - restore.get(device, 0)) for device, f in free.items())
    want = 0 if short <= 0 else -(-short // per_layer) + int(plan_depth)
    if want > len(old) - 2:
        return swapper

    def point_at(swap):
        # Every wrapper level that named the old swapper names the new one, so none keeps a removed swap.
        layers._unsloth_block_swap = swap
        for m in chain:
            if m is model or "_unsloth_block_swap" in m.__dict__:
                m._unsloth_block_swap = swap
        return swap

    swapper.remove()
    point_at(None)
    del swapper
    try:
        indices = _auto_block_swap_indices(model, plan_depth)
        indices = old if len(indices) >= len(old) else indices
        swapper = point_at(_attach_block_swap(model, indices, depth) if indices else None)
    except Exception as e:
        # remove() brought every layer back: put the load-time plan back.
        print(f"Unsloth: offload_layers = 'auto' kept the load-time plan ({e}).")
        return point_at(_attach_block_swap(model, old, depth))
    new = len(getattr(swapper, "indices", None) or ())
    if new < len(old):
        # The trainer may still move more out for its real batch (re-planned layers are an "auto" plan).
        model._unsloth_offload_layers_auto = depth
        print(
            f"Unsloth: offload_layers = 'auto' re-planned for the LoRA adapters: {len(old)} -> {new} of "
            f"{len(layers)} decoder layers in host RAM."
        )
    return swapper


def install_block_swap(
    model,
    offload_layers = 0,
    prefetch_depth = 2,
    use_gradient_checkpointing = "unsloth",
):
    """Stream frozen decoder blocks from pinned host RAM: `offload_layers` of them, or "auto" for
    as few as keep a training step's reserve free on every GPU; off at 0."""
    existing = getattr(model, "_unsloth_block_swap", None)
    if existing is None and (
        not offload_layers or (offload_layers != "auto" and offload_layers <= 0)
    ):
        if not use_gradient_checkpointing:
            # A zero-layer "auto" load must not let the trainer swap layers without checkpointing.
            for m in _wrapper_chain(model):
                m.__dict__.pop("_unsloth_offload_layers_auto", None)
        return None
    if not use_gradient_checkpointing:
        raise ValueError(
            "Unsloth: offload_layers needs use_gradient_checkpointing. Without "
            "it every swapped block stays on the card until backward, so there is "
            "nothing to save and the slot pool runs dry mid-forward."
        )
    if existing is not None:
        # get_peft_model passes 0 when the caller named no count.
        if offload_layers in (None, "auto") or (
            offload_layers == 0 and not isinstance(offload_layers, bool)
        ):
            return _replan_load_auto_offload_for_adapters(model, existing)
        return existing
    if getattr(model, "vllm_engine", None) is not None:
        raise ValueError(
            "Unsloth: offload_layers cannot be combined with fast_inference = True, "
            "since evicted weights would sync to vLLM as empty tensors."
        )
    if offload_layers == "auto":
        # Nothing to swap to without a discrete CUDA / ROCm card: auto means no swap there.
        if not torch.cuda.is_available() or is_integrated_unified_memory_gpu():
            return None
        if BlockSwap is None:
            _check_block_swap(model)
        # An adaptive pool starts at one slot ahead and only grows into room it finds free.
        model._unsloth_offload_layers_auto = prefetch_depth
        offload_layers = _auto_block_swap_indices(model, auto_plan_depth(prefetch_depth))
        if not offload_layers:
            return None
    _check_block_swap(model)
    return _attach_block_swap(model, offload_layers, prefetch_depth)


def _layer_devices(layers):
    devices = set()
    for layer in layers:
        p = next(layer.parameters(), None)
        device = None if p is None else p.device
        if device is not None and device.type != "cuda":
            # GGUF blocks held in host RAM next to their int8 codes: the layer still lives on their GPU.
            device = next(
                (
                    m.__dict__["_unsloth_gguf_packed_home"]
                    for m in layer.modules()
                    if "_unsloth_gguf_packed_home" in m.__dict__
                ),
                device,
            )
        if device is not None and device.type == "cuda":
            devices.add(device)
    return devices


def _drop_layer_int8(layers, indices):
    """Swapped weights leave the GPU between uses: free the int8 codes of these layers."""
    try:
        from .gguf_packed import _drop_gguf_int8, _modules_and_shards
    except ImportError:
        return
    for i in indices:
        _drop_gguf_int8(
            [
                m
                for m in _modules_and_shards(layers[i])
                if m.__dict__.get("_unsloth_gguf_int8_ok") is True
            ]
        )


def _attach_block_swap(
    model,
    offload_layers,
    prefetch_depth,
    device = None,
):
    layers = find_decoder_layers(model)
    # The swapper takes over the weights it swaps: GGUF blocks held in host RAM next to int8 codes come back first.
    # Known indices (a re-plan): only those layers, codes freed before their blocks return; the rest stay in host RAM.
    restored = []
    try:
        from .gguf_packed import _GGUF_OFFLOADED_LAYERS, restore_offloaded_gguf_packed
        if not _GGUF_OFFLOADED_LAYERS:
            pass
        elif isinstance(offload_layers, (list, tuple)):
            _drop_layer_int8(layers, offload_layers)
        else:
            restored = restore_offloaded_gguf_packed(model)
    except ImportError:
        pass
    # Spaced evenly, each copy hides behind several layers of compute instead of one.
    try:
        extra = {} if device is None else {"device": device}
        swapper = _new_block_swap(
            layers, offload_layers, prefetch_depth, placement = "spread", **extra
        )
    except BaseException:
        if restored:
            # No swap after all (host RAM, a bad index): the restored blocks go back to host RAM.
            from .gguf_packed import offload_prepared_gguf_packed
            offload_prepared_gguf_packed(restored)
        raise
    if swapper is not None:
        from ._qat_lora_merged_experts import place_masters_for_offload
        try:
            place_masters_for_offload(model)
        except Exception:
            swapper.remove()
            raise
    if swapper is not None:
        # A trainer re-plan swaps prepared layers.
        _drop_layer_int8(layers, getattr(swapper, "indices", ()))
        from .layout_offload import swap_tensor_parallel_shards
        swap_tensor_parallel_shards(model, layers, getattr(swapper, "indices", ()))
    if restored:
        # Layers left resident keep their codes: their blocks go back to host RAM.
        from .gguf_packed import offload_prepared_gguf_packed
        offload_prepared_gguf_packed(restored)
    # On the layer list too: the fast decode loop only sees the inner model.
    layers._unsloth_block_swap = swapper
    model._unsloth_block_swap = swapper
    return swapper


_DDP_BGC_KWARG = "batched_grad_copy"
_DDP_BGC_HANDLER_CLASSES = {}
_DDP_BGC_PRINTED = False


def _ddp_batched_grad_copy_reason(accelerator):
    """Why DDP must not get batched_grad_copy = True, or None. Opt-in: UNSLOTH_DDP_BATCHED_GRAD_COPY=1."""
    if os.environ.get("UNSLOTH_DDP_BATCHED_GRAD_COPY", "0") != "1":
        return "off"
    if accelerator is None:
        return "no accelerator"
    # Plain DDP only: FSDP / DeepSpeed / Megatron / XLA never build torch DDP from ddp_handler.
    distributed_type = str(getattr(getattr(accelerator, "distributed_type", None), "value", ""))
    if not distributed_type.startswith("MULTI_"):
        return f"distributed type {distributed_type or None}"
    state = getattr(accelerator, "state", None)
    for plugin in ("fsdp_plugin", "deepspeed_plugin", "megatron_lm_plugin"):
        if (
            getattr(state, plugin, None) is not None
            or getattr(accelerator, plugin, None) is not None
        ):
            return plugin
    try:
        parameters = inspect.signature(
            torch.nn.parallel.DistributedDataParallel.__init__
        ).parameters
    except (TypeError, ValueError):
        return "torch DDP signature unavailable"
    if _DDP_BGC_KWARG not in parameters:
        return f"torch {torch.__version__} DDP has no {_DDP_BGC_KWARG}"
    return None


def _ddp_batched_grad_copy_handler(handler):
    """The DDP kwargs handler with batched_grad_copy = True, never an instance attribute (to_kwargs diffs __dict__ against a fresh default)."""
    from accelerate.utils import DistributedDataParallelKwargs

    if handler is None:
        handler = DistributedDataParallelKwargs()
    if not isinstance(handler, DistributedDataParallelKwargs):
        return handler
    if _DDP_BGC_KWARG in getattr(type(handler), "__dataclass_fields__", {}):
        setattr(handler, _DDP_BGC_KWARG, True)
        return handler
    cls = type(handler)
    if getattr(cls, "_unsloth_batched_grad_copy", False):
        return handler
    subclass = _DDP_BGC_HANDLER_CLASSES.get(cls)
    if subclass is None:

        def to_kwargs(self):
            kwargs = super(subclass, self).to_kwargs()
            kwargs[_DDP_BGC_KWARG] = True
            return kwargs

        subclass = type(
            cls.__name__,
            (cls,),
            {
                "to_kwargs": to_kwargs,
                "_unsloth_batched_grad_copy": True,
                "__module__": cls.__module__,
            },
        )
        _DDP_BGC_HANDLER_CLASSES[cls] = subclass
    handler.__class__ = subclass
    return handler


def _enable_ddp_batched_grad_copy(trainer):
    """Pass batched_grad_copy = True (torch >= 2.13) to the DDP accelerate builds in prepare, when opted in."""
    global _DDP_BGC_PRINTED
    accelerator = getattr(trainer, "accelerator", None)
    try:
        reason = _ddp_batched_grad_copy_reason(accelerator)
        if reason is not None:
            if reason != "off" and not _DDP_BGC_PRINTED:
                _DDP_BGC_PRINTED = True
                print(f"Unsloth: DDP batched_grad_copy = False ({reason}).")
            return False
        accelerator.ddp_handler = _ddp_batched_grad_copy_handler(accelerator.ddp_handler)
        # transformers 4.x replaces ddp_handler in _wrap_model, after __init__ and before prepare: re-apply there.
        prepare_model = accelerator.prepare_model
        if not getattr(prepare_model, "_unsloth_batched_grad_copy", False):

            @functools.wraps(prepare_model)
            def _prepare_model_batched_grad_copy(*args, **kwargs):
                try:
                    accelerator.ddp_handler = _ddp_batched_grad_copy_handler(
                        accelerator.ddp_handler
                    )
                except Exception:
                    pass
                return prepare_model(*args, **kwargs)

            _prepare_model_batched_grad_copy._unsloth_batched_grad_copy = True
            accelerator.prepare_model = _prepare_model_batched_grad_copy
        if not _DDP_BGC_PRINTED:
            _DDP_BGC_PRINTED = True
            print("Unsloth: DDP batched_grad_copy = True (UNSLOTH_DDP_BATCHED_GRAD_COPY=1).")
        return True
    except Exception as e:
        if not _DDP_BGC_PRINTED:
            _DDP_BGC_PRINTED = True
            print(f"Unsloth: DDP batched_grad_copy = False ({e}).")
        return False


_REPLAN_FAILED_PRINTED = False
_PAIRED_FORWARD_TRAINERS = ("DPOTrainer", "ORPOTrainer", "CPOTrainer", "RewardTrainer")
_MULTI_FORWARD_TRAINERS = ("GRPOTrainer", "RLOOTrainer", "PPOTrainer", "OnlineDPOTrainer")


def _replan_auto_offload_safely(trainer):
    global _REPLAN_FAILED_PRINTED
    try:
        swapper = replan_auto_offload_for_trainer(trainer)
        _promote_disk_layers_for_trainer(trainer)
        _arm_measured_host_promotion(trainer)
        return swapper
    except AutoOffloadDoesNotFit:
        raise
    except Exception as e:
        if not _REPLAN_FAILED_PRINTED:
            _REPLAN_FAILED_PRINTED = True
            print(
                f"Unsloth: offload_layers = 'auto' could not re-plan for the trainer ({e}); "
                "keeping the current plan."
            )
        return None


def mark_auto_offload_for_ddp(model, ddp_auto):
    """Mark an "auto" DDP plan on every rank, even zero-swap ones, so all build the same ignore list."""
    if ddp_auto and model is not None:
        model._unsloth_offload_layers_auto_ddp = True
    return model


def _ignore_block_swap_params_for_ddp(model):
    """Keep frozen decoder weights out of DDP's init broadcast: ranks may swap different layers to
    0-element placeholders. The list must match on every rank, so it follows the request and
    architecture, never this rank's plan. Returns the names added."""
    from .loader_utils import is_distributed

    if model is None or find_decoder_layers is None or not is_distributed():
        return []
    if not getattr(model, "_unsloth_offload_layers_auto_ddp", False) and (
        getattr(model, "_unsloth_offload_layers_auto", None) is None
    ):
        return []
    # Before PEFT froze the base only swapped layers are frozen, so the list would differ per rank.
    if getattr(model, "peft_config", None) is None:
        return []
    try:
        layer_params = {id(p) for p in find_decoder_layers(model).parameters()}
    except Exception:
        return []
    # Trainable decoder weights (bias, modules_to_save) need DDP sync; refuse on every rank alike.
    trainable = [
        name
        for name, p in model.named_parameters()
        if id(p) in layer_params and p.requires_grad and "lora_" not in name
    ]
    if trainable:
        raise ValueError(
            "Unsloth: offload_layers = 'auto' under DDP keeps the frozen decoder weights out of DDP, "
            f"but {len(trainable)} decoder weights are trainable (e.g. {trainable[0]}). Use "
            "bias = 'none' and no modules_to_save inside the decoder layers, or offload_layers = 0."
        )
    names = [
        name
        for name, p in model.named_parameters()
        if id(p) in layer_params and not p.requires_grad
    ]
    ignored = list(getattr(model, "_ddp_params_and_buffers_to_ignore", None) or [])
    seen = set(ignored)
    added = [name for name in names if name not in seen]
    if not added:
        return []
    from torch.nn.parallel import DistributedDataParallel

    DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(model, ignored + added)
    return added


def _block_swap_for_trainer_backend(trainer):
    """DDP: ignore swapped weights. FSDP / DeepSpeed (invisible at load): refuse any block swap, since
    sharding flattens the 0-element placeholders the swap later rebinds."""
    model = getattr(trainer, "model", None)
    # Native FSDP2 (UNSLOTH_FSDP2=1) shards in Trainer.__init__ but leaves is_fsdp_enabled False.
    native = model is not None and any(
        getattr(m, "_unsloth_fsdp2_native", False) is True
        for m in (model, getattr(model, "module", None), getattr(model, "_orig_mod", None))
        if m is not None
    )
    backend = (
        "native FSDP2"
        if native
        else "FSDP"
        if getattr(trainer, "is_fsdp_enabled", False)
        else "DeepSpeed"
        if getattr(trainer, "is_deepspeed_enabled", False)
        else None
    )
    if backend is None:
        return _ignore_block_swap_params_for_ddp(model)
    if native and isinstance(model, torch.nn.Module):
        from .layout_offload import installed
        if installed(model):
            return []  # swapped after FSDP2 sharded the trainable weights only
    swapper = getattr(model, "_unsloth_block_swap", None) if model is not None else None
    swapped = len(getattr(swapper, "indices", None) or ())
    # Every auto rank refuses, even zero-swap ones: a one-sided refusal would hang the peers.
    auto = model is not None and (
        getattr(model, "_unsloth_offload_layers_auto_ddp", False)
        or getattr(model, "_unsloth_offload_layers_auto", None) is not None
    )
    if auto:
        raise ValueError(
            f"Unsloth: offload_layers = 'auto' (this rank swapped {swapped} decoder layers to host "
            f"RAM) cannot be combined with {backend}, which shards the weights itself and cannot wrap "
            "swapped layers. Load with offload_layers = 0 (and get_peft_model(offload_layers = 0)), "
            f"or launch without {backend}."
        )
    # An explicit count swaps the same layers on every rank, so every rank refuses alike.
    if swapped:
        raise ValueError(
            f"Unsloth: offload_layers = {swapped} (decoder layers swapped to host RAM) cannot be "
            f"combined with {backend}, which shards the weights itself and cannot wrap swapped "
            "layers. Load with offload_layers = 0 (and get_peft_model(offload_layers = 0)), "
            f"or launch without {backend}."
        )
    return []


def _tensor_subclass_weights_for_ddp(trainer, model = None):
    """DDP (torchrun without FSDP / DeepSpeed): keep frozen tensor subclass weights (load_in_fp8's torchao
    Float8Tensor) out of DDP's start-up broadcast, which flattens each parameter and fails on them; every
    rank loads them identically. Trainable ones are refused on every rank alike. Returns the names added."""
    from .loader_utils import is_distributed, _frozen_tensor_subclass_names_for_ddp

    if model is None:
        model = getattr(trainer, "model", None)
    if model is None or not is_distributed():
        return []
    if (
        any(
            getattr(m, "_unsloth_fsdp2_native", False) is True
            for m in (model, getattr(model, "module", None), getattr(model, "_orig_mod", None))
            if m is not None
        )
        or getattr(trainer, "is_fsdp_enabled", False)
        or getattr(trainer, "is_deepspeed_enabled", False)
    ):
        return []
    names = _frozen_tensor_subclass_names_for_ddp(model, refuse_trainable = True)
    ignored = list(getattr(model, "_ddp_params_and_buffers_to_ignore", None) or [])
    seen = set(ignored)
    added = [name for name in names if name not in seen]
    if not added:
        return []
    from torch.nn.parallel import DistributedDataParallel

    DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(model, ignored + added)
    if int(os.environ.get("RANK", "0") or 0) == 0:
        print(
            f"Unsloth: DDP leaves {len(added)} frozen {type(model.get_parameter(added[0])).__name__} weights "
            "out of its start-up broadcast (every rank loads them identically)."
        )
    return added


def _trainer_offload_replan_skip(trainer, ddp = False):
    """Why the trainer must keep the attach-time plan, or None. `ddp`: plain DDP is no reason."""
    args = getattr(trainer, "args", None)
    if (getattr(args, "world_size", 1) or 1) > 1 and not ddp:
        return "distributed"
    if getattr(trainer, "is_fsdp_enabled", False) or getattr(
        trainer, "is_deepspeed_enabled", False
    ):
        return "distributed"
    # A pre-built optimizer holds the current parameters; a rebuild must not move them under it.
    if getattr(trainer, "optimizer", None) is not None:
        return "optimizer"
    if auto_swap_indices is None or estimate_training_reserve_bytes is None:
        return "zoo"
    if not torch.cuda.is_available():
        return "cuda"
    return None


def _size_auto_checkpoint_skip_for_trainer(trainer):
    """checkpoint_skip_layers = "auto" sizes for the trainer's full batch, not only the first one."""
    model = getattr(trainer, "model", None)
    planner = getattr(model, "_unsloth_auto_skip", None)
    if not isinstance(planner, _AutoCheckpointSkip):
        return
    if getattr(getattr(trainer, "args", None), "torch_compile", False):
        planner.dynamic = False  # the compiled forward never runs the re-size hook eagerly
    if any(c.__name__.endswith(_MULTI_FORWARD_TRAINERS) for c in type(trainer).__mro__):
        planner.dynamic = False
        planner.keep_usual_share()
        if planner.quiet:
            planner.remove()
            return
    args = getattr(trainer, "args", None)
    batch_size = getattr(args, "per_device_train_batch_size", None)
    if isinstance(batch_size, int) and batch_size > 0:
        pairs = any(c.__name__.endswith(_PAIRED_FORWARD_TRAINERS) for c in type(trainer).__mro__)
        planner.target_batch = batch_size * (2 if pairs else 1)
    seq_len = getattr(args, "max_length", None) or getattr(args, "max_seq_length", None)
    if isinstance(seq_len, int) and seq_len > 0:
        planner.target_seq = max(seq_len, getattr(model, "max_seq_length", None) or 0)


def _offload_restore_bytes(swapper):
    restore = {}
    for block in swapper.blocks:
        if not getattr(block, "resident", False):
            home = getattr(block, "home", None) or swapper.device
            restore[home] = restore.get(home, 0) + block.nbytes()
    for slots in getattr(swapper, "free", {}).values():
        for slot in slots:
            bufs = slot if isinstance(slot, dict) else slot[0]
            for device, buf in bufs.items():
                restore[device] = restore.get(device, 0) - buf.numel() * buf.element_size()
    return restore


def _trainer_batch(trainer):
    """(per_device_train_batch_size, rows per forward, seq_len, optim) the trainer runs with."""
    model = getattr(trainer, "model", None)
    args = getattr(trainer, "args", None)
    batch_size = getattr(args, "per_device_train_batch_size", None) or _AUTO_OFFLOAD_BATCH_SIZE
    seq_len = (
        getattr(args, "max_length", None)
        or getattr(args, "max_seq_length", None)
        or getattr(model, "max_seq_length", None)
    )
    # DPO / ORPO / CPO / reward forward chosen + rejected rows; Unsloth's copies do not inherit TRL's class.
    pairs = any(c.__name__.endswith(_PAIRED_FORWARD_TRAINERS) for c in type(trainer).__mro__)
    rows = batch_size * (2 if pairs else 1)
    if any(c.__name__.endswith("GRPOTrainer") for c in type(trainer).__mro__):
        # The loss forwards the batch in this many splits.
        rows = -(-rows // max(1, getattr(args, "unsloth_grpo_mini_batch", None) or 1))
        prompt = getattr(args, "max_prompt_length", None)
        completion = getattr(args, "max_completion_length", None)
        if prompt and completion:
            seq_len = min(seq_len or prompt + completion, prompt + completion)
    return batch_size, rows, seq_len, _trainer_optim_name(trainer)


def _trainer_evaluates(trainer):
    strategy = getattr(getattr(trainer, "args", None), "eval_strategy", None)
    return (
        getattr(trainer, "eval_dataset", None) is not None
        and str(getattr(strategy, "value", strategy) or "no") != "no"
    )


def _rows_with_eval(trainer, batch_size, rows):
    """`rows`, or the training rows an evaluation batch weighs when that is more: without gradients a token takes under
    half of a training token."""
    if not _trainer_evaluates(trainer):
        return rows
    batch = getattr(trainer.args, "per_device_eval_batch_size", None) or 0
    return max(rows, -(-batch * max(1, rows // batch_size) // 2))


_MEDIA_COLUMN = re.compile(r"image|pixel|video|audio|input_features")


def _tokenized_row_lengths(dataset):
    """Tokens of each row of a tokenized dataset, prompt and longer answer added up (Arrow offsets: no row is read).
    None when the rows can come out longer or are not known: text, images, streams."""
    import pyarrow.compute as pc

    table = getattr(dataset, "data", None)
    names = list(getattr(dataset, "column_names", None) or ())
    if (
        table is None
        or (getattr(dataset, "format", None) or {}).get("type") == "custom"
        or any(_MEDIA_COLUMN.search(n) for n in names)
    ):
        return None
    # ORPO / CPO / KTO tables: an answer with labels already starts with its prompt.
    whole = any(name.endswith("_labels") for name in names)
    prompt = answer = 0
    for name in names:
        if re.search(r"(^|_)ids(_|$)", name) is None or (whole and name.startswith("prompt")):
            continue
        lengths = pc.fill_null(pc.list_value_length(table.column(name)), 0).to_numpy()
        if name.startswith("prompt"):
            prompt = np.maximum(prompt, lengths)
        else:
            answer = np.maximum(answer, lengths)
    if not np.size(answer) or not np.max(answer):
        return None
    order = getattr(dataset, "_indices", None)
    lengths = prompt + answer
    return lengths if order is None else lengths[order.column(0).to_numpy()]


def _known_row_tokens(trainer, rows, seq_len):
    """(longest row, tokens per row that every second training batch of `rows` rows reaches), at most seq_len each; None
    when the row lengths are not known."""
    args, train = getattr(trainer, "args", None), getattr(trainer, "train_dataset", None)
    evals = trainer.eval_dataset if _trainer_evaluates(trainer) else None
    evals = list(evals.values()) if isinstance(evals, dict) else [] if evals is None else [evals]
    try:
        lengths = _tokenized_row_lengths(train)
        if lengths is None:
            names = list(getattr(train, "column_names", None) or ())
            if (
                getattr(args, "packing", False) is True
                and names
                and not any(_MEDIA_COLUMN.search(n) for n in names)
            ):
                return seq_len, seq_len  # packed while streaming: every row is filled up
            return None
        others = [_tokenized_row_lengths(d) for d in evals]
        longest = max(int(l.max()) if l is not None else seq_len for l in (lengths, *others))
        if getattr(args, "padding_free", False) or getattr(
            getattr(trainer, "data_collator", None), "padding_free", False
        ):
            usual = lengths.mean()  # a batch is its tokens, without padding to its longest row
        else:
            usual = np.quantile(lengths, 0.5 ** (1 / max(1, rows)))
        return min(longest, seq_len), min(int(usual), seq_len)
    except Exception:
        return None


def _trainer_optim_name(trainer):
    args = getattr(trainer, "args", None)
    pair = getattr(trainer, "optimizer_cls_and_kwargs", None)
    if isinstance(pair, (tuple, list)) and pair and pair[0] is not None:
        cls = pair[0]
        module = str(getattr(cls, "__module__", "")).lower()
        cls_name = str(getattr(cls, "__name__", "")).lower()
        if getattr(cls, "_unsloth_muon_sr", False):
            return "muon"
        if module.startswith("unsloth.optimizers.adamw_4bit") and cls_name.startswith("adamw4bit"):
            return "adamw_4bit_unsloth"
        if module.startswith("torchao."):
            try:
                layout = _state_size_module().torchao_layout_name(cls)
            except Exception:
                layout = None
            if layout:
                return layout
        return f"{module}.{cls_name}"
    optim = getattr(args, "optim", None)
    name = str(getattr(optim, "value", optim) or "").strip().lower()
    optim_args = "," + str(getattr(args, "optim_args", None) or "").replace(" ", "").lower()
    if name in ("adamw_torch", "adamw_torch_fused"):
        if ",unsloth_muon=" in optim_args:
            return "muon"
        # adamw_4bit.is_adamw_4bit_marked: the fused placeholder counts only on the CPU backend.
        if ",unsloth_adamw_4bit=" in optim_args and (
            name == "adamw_torch" or getattr(args, "use_cpu", False) is True
        ):
            return "adamw_4bit_unsloth"
    return name


def _trainer_optim_options(trainer):
    pair = getattr(trainer, "optimizer_cls_and_kwargs", None)
    if isinstance(pair, (tuple, list)) and len(pair) > 1 and isinstance(pair[1], dict):
        return pair[1]
    return None


def _promote_disk_layers_for_trainer(trainer):
    """Disk-tier layers get the room the real batch leaves; generating trainers skip it (generation isn't reserved)."""
    model = getattr(trainer, "model", None)
    if model is not None:
        # Generate-promoted layers go back to disk first, so the training plan starts without them.
        from ._decode_promote import demote_for_training
        demote_for_training(model)
    if model is None or not getattr(model, "_unsloth_offload_disk_to_vram", False):
        return 0
    for m in _wrapper_chain(model):
        m.__dict__.pop("_unsloth_offload_disk_to_vram", None)
    swapper = getattr(model, "_unsloth_block_swap", None)
    if (
        swapper is None
        or _trainer_offload_replan_skip(trainer) not in (None, "optimizer")
        or any(c.__name__.endswith(_MULTI_FORWARD_TRAINERS) for c in type(trainer).__mro__)
    ):
        return 0
    batch, rows, seq_len, optim = _trainer_batch(trainer)
    args = getattr(trainer, "args", None)
    if _trainer_evaluates(trainer):
        # Eval keeps no grads, but its larger batch must still fit beside the promoted layers.
        eval_batch = getattr(args, "per_device_eval_batch_size", None) or 0
        rows = max(rows, eval_batch * (rows // batch))
    # Floor at get_peft_model's batch-2 pricing: a shorter trainer seq_len must not overfill the card.
    reserve = max(
        _training_reserve_bytes(
            model,
            seq_len,
            batch_size = rows,
            optim = optim,
            args = args,
            options = _trainer_optim_options(trainer),
        )[0],
        _training_reserve_bytes(model, batch_size = _AUTO_OFFLOAD_BATCH_SIZE)[0],
    )
    free = _offload_free_bytes(model, _layer_devices(find_decoder_layers(model)))
    return _promote_disk_layers_to_spare_vram(
        swapper, reserve, free, caps = _offload_device_caps(model)
    )


def _trainer_generates_or_teaches(trainer):
    """A trainer that places a second model or generates during training (GKD / GOLD teachers, on-policy rollouts,
    vLLM): read from its attributes and arguments, since such trainers also subclass SFTTrainer."""
    if any(c.__name__.endswith(_MULTI_FORWARD_TRAINERS) for c in type(trainer).__mro__):
        return True
    args = getattr(trainer, "args", None)
    for owner in (trainer, args):
        if owner is None:
            continue
        for name in (
            "teacher_model",
            "teacher_model_name_or_path",
            "ref_model",
            "reward_model",
            "value_model",
        ):
            if getattr(owner, name, None) is not None:
                return True
        if (
            getattr(owner, "use_vllm", False)
            or getattr(owner, "generation_config", None) is not None
        ):
            return True
    return False


def _host_promotion_swapper(trainer):
    model = getattr(trainer, "model", None)
    swapper = getattr(model, "_unsloth_block_swap", None) if model is not None else None
    if swapper is None or getattr(swapper, "promote_host_to_vram", None) is None:
        return None, None
    return model, swapper


def _promote_host_layers_at_step(trainer, inputs = None):
    """First training step (and the first after an evaluate / predict): copy host RAM layers into the room the trainer
    measured at its constructor (_promote_disk_layers_to_spare_vram's reserve plus margin), as free now. Once a whole
    optimizer step has run, the room it left unused takes more (_promote_host_layers_measured)."""
    model, swapper = _host_promotion_swapper(trainer)
    if swapper is None:
        return 0
    moved = _promote_host_layers_by_estimate(trainer, model, swapper)
    return moved + _promote_host_layers_measured(trainer, model, swapper, inputs)


def _promote_host_layers_by_estimate(trainer, model, swapper):
    keep = swapper.__dict__.get("_unsloth_host_promotion_keep")
    if keep is None or swapper.__dict__.get("_unsloth_host_promoted_now", False):
        return 0
    # Tried once per train() run (each builds a new TrainerState): a later run whose card has room promotes then.
    run = _host_promotion_run(trainer)
    if run is not None and swapper.__dict__.get("_unsloth_host_promotion_run") is run:
        return 0
    swapper.__dict__["_unsloth_host_promotion_run"] = run
    if _trainer_generates_or_teaches(trainer):
        swapper.__dict__.pop("_unsloth_host_promotion_keep", None)
        return 0
    if os.environ.get("UNSLOTH_OFFLOAD_DISK_TO_VRAM", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return 0
    # Same budget as the constructor's plan.
    free = _offload_free_bytes(model, _layer_devices(find_decoder_layers(model)))
    budgets = {device: f - keep for device, f in free.items() if f > keep}
    if not budgets:
        return 0
    try:
        moved, _ = swapper.promote_host_to_vram(budgets)
    except Exception as e:
        print(f"Unsloth: offload_layers kept its host RAM layers in host RAM ({e}).")
        return 0
    if moved:
        swapper.__dict__["_unsloth_host_promoted_now"] = True
        _demote_host_layers_before_eval(trainer)
    return moved


# The step's own peak can hide (a callback resets the peak counters, an empty_cache drops the cached blocks): the
# estimate's share below which the measured need is never taken, and the room always left beside the measured step.
_MEASURED_PROMOTION_FLOOR = 3
_MEASURED_PROMOTION_MARGIN = 1536 * 1024**2
_MEASURED_PROMOTION_MARGIN_SHARE = 16


def _arm_measured_host_promotion(trainer):
    """An offload_layers = "auto" plan streams layers it priced with the reserve estimate, which runs high (the fused
    loss chunks its logits, the allocator slack is charged on everything): after the second optimizer step the room
    that step left unused takes more host RAM layers (_promote_host_layers_measured). Same trainers as the promotion
    the constructor prices; UNSLOTH_OFFLOAD_MEASURED_PROMOTION=0 turns it off."""
    model = getattr(trainer, "model", None)
    swapper = getattr(model, "_unsloth_block_swap", None) if model is not None else None
    if (
        swapper is None
        or getattr(swapper, "promote_host_to_vram", None) is None
        or not getattr(swapper, "indices", None)
        or (
            getattr(model, "_unsloth_offload_layers_auto", None) is None
            and getattr(model, "_unsloth_offload_layers_optim", None) is None
        )
        or _trainer_offload_replan_skip(trainer) not in (None, "optimizer")
        or any(c.__name__.endswith(_MULTI_FORWARD_TRAINERS) for c in type(trainer).__mro__)
    ):
        return None
    batch, rows, seq_len, optim = _trainer_batch(trainer)
    args = getattr(trainer, "args", None)
    seq_len = seq_len or getattr(model, "max_seq_length", None) or 2048
    reserve = _training_reserve_bytes(
        model,
        seq_len,
        batch_size = rows,
        optim = optim,
        args = args,
        options = _trainer_optim_options(trainer),
    )[0]
    if "_unsloth_host_promotion_keep" not in swapper.__dict__:
        # Only a plan too big to re-plan priced the first-step copy (_promote_disk_layers_for_trainer): one that
        # re-planned (for example on a card capped by max_memory) gets the same estimate-priced copy.
        floor = _training_reserve_bytes(model, batch_size = _AUTO_OFFLOAD_BATCH_SIZE)[0]
        keep = max(reserve, floor)
        swapper.__dict__["_unsloth_host_promotion_keep"] = keep + max(2 * 1024**3, keep // 4)
    if os.environ.get("UNSLOTH_OFFLOAD_MEASURED_PROMOTION", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        # A plan an earlier arming left pending must not copy either.
        swapper.__dict__.pop("_unsloth_measured_promotion", None)
        return None
    # "after" is set from the first step this run sees: a run resumed from a checkpoint starts past step 1.
    plan = {"reserve": int(reserve), "tokens": int(rows) * int(seq_len), "seen": 0, "after": None}
    swapper.__dict__["_unsloth_measured_promotion"] = plan
    return plan


def _input_tokens(inputs):
    # Mapping, not dict: transformers' BatchEncoding (DataCollatorWithPadding) is a UserDict.
    mapping = isinstance(inputs, collections.abc.Mapping)
    ids = inputs.get("input_ids") if mapping else None
    if ids is None and mapping:
        ids = inputs.get("inputs_embeds")
        if ids is not None and getattr(ids, "dim", lambda: 0)() >= 2:
            return int(ids.shape[0]) * int(ids.shape[1])
    try:
        return int(ids.numel())
    except Exception:
        return 0


def _activation_growth_bytes(
    model,
    seen,
    tokens,
    device = None,
):
    """Reserve the estimate adds on `device` from `seen` to `tokens` tokens per micro-batch (a longer batch than the
    measured one); an unknown measured length (seen 0) is charged the growth from one token."""
    seen = max(int(seen), 1)
    if seen >= tokens or estimate_training_reserve_bytes is None:
        return 0

    def estimate(n):
        try:
            # The flash attention workspace depends on the card holding the layers, not the current one.
            return estimate_training_reserve_bytes(model.config, n, batch_size = 1, device = device)
        except TypeError:
            return estimate_training_reserve_bytes(model.config, n, batch_size = 1)

    try:
        return max(0, int(estimate(tokens)) - int(estimate(seen)))
    except Exception:
        return 0


def _promote_host_layers_measured(
    trainer,
    model,
    swapper,
    inputs = None,
):
    """After two optimizer steps of this run (and one after an evaluate / predict gave the copies back): copy more host
    RAM layers into what that step left unused, measured per card as the usable bytes less the step's own peak above
    what it holds between steps (the larger of the peak and the allocator's cached blocks, never below a third of the
    estimate), less a margin and the growth to the longest batch the trainer can send."""
    plan = swapper.__dict__.get("_unsloth_measured_promotion")
    if plan is None:
        return 0
    # Measured once per train() run (each builds a new TrainerState): a later run measures again, so a card that had
    # no room in an earlier run is tried again.
    run = _host_promotion_run(trainer)
    if run is not None and plan.get("run") is not run:
        if "run" in plan:
            plan.update(done = False, after = None, seen = 0)
        plan["run"] = run
    if plan.get("done"):
        return 0
    state = getattr(trainer, "state", None)
    step = int(getattr(state, "global_step", 0) or 0)
    if plan.get("after") is None:
        # Two optimizer steps: the first allocates lazily created optimizer state after its own peak, so only the
        # second step's peak holds that state and the activations together.
        plan["after"] = step + 2
    if step < plan["after"]:
        # Only micro-batches of the step before the measurement count: a longer one run before the optimizer state
        # existed peaked lower than it would now, so the measured peak does not cover its length.
        if step >= plan["after"] - 1:
            tokens = _input_tokens(inputs)
            # One micro-batch of unknown length makes the measured step's length unknown.
            plan["seen"] = (
                -1 if tokens <= 0 or plan.get("seen", 0) < 0 else max(plan.get("seen", 0), tokens)
            )
        return 0
    plan["done"] = True
    if _trainer_generates_or_teaches(trainer) or os.environ.get(
        "UNSLOTH_OFFLOAD_DISK_TO_VRAM", "1"
    ).strip().lower() in ("0", "false", "no", "off"):
        return 0
    caps = _offload_device_caps(model)
    budgets = {}
    for device in _layer_devices(find_decoder_layers(model)):
        growth = _activation_growth_bytes(model, plan.get("seen", 0), plan.get("tokens", 0), device)
        try:
            usable = _capped_usable_bytes(device, caps)
            held = torch.cuda.memory_allocated(device)
            # The peak counter covers the step (an earlier, higher peak only makes this safer).
            step_need = max(
                torch.cuda.max_memory_allocated(device) - held,
                torch.cuda.memory_reserved(device) - held,
                plan["reserve"] // _MEASURED_PROMOTION_FLOOR,
            )
            # What this process can address (held plus usable), not the card: other tenants' memory is not ours.
            total = held + usable
        except Exception:
            continue
        margin = max(_MEASURED_PROMOTION_MARGIN, total // _MEASURED_PROMOTION_MARGIN_SHARE)
        room = usable - step_need - growth - margin
        if room > 0:
            budgets[device] = room
    if not budgets:
        return 0
    try:
        moved, _ = swapper.promote_host_to_vram(budgets)
    except Exception as e:
        print(f"Unsloth: offload_layers kept its host RAM layers in host RAM ({e}).")
        return 0
    if moved:
        swapper.__dict__["_unsloth_host_promoted_now"] = True
        _demote_host_layers_before_eval(trainer)
    return moved


def _host_promotion_run(trainer):
    state = getattr(trainer, "state", None)
    try:
        return state.__dict__.setdefault("_unsloth_host_promotion_run", object())
    except (AttributeError, TypeError):
        return None


def _demote_host_layers_before_eval(trainer):
    """Wrap evaluate / predict on this trainer instance: the class methods of generated trainers (UnslothSFTTrainer)
    bind Trainer.evaluate / predict when the class is built, before any class-level patch here could apply. An
    evaluate / predict already set on the instance (a user's override) is wrapped too, once."""
    ref = weakref.ref(trainer)
    for name in ("evaluate", "predict"):
        bound = trainer.__dict__.get(name)
        if bound is not None:
            if not callable(bound) or getattr(bound, "_unsloth_host_demote_wrapper", False):
                continue
            method = bound
        else:
            method = getattr(type(trainer), name, None)
            if method is None:
                continue

        def _make(method, bound, name):
            @functools.wraps(method)
            def wrapper(*args, **kwargs):
                owner = ref()
                try:
                    _demote_host_layers_for_eval(owner)
                except Exception as e:
                    # The copies stay on the card and the promotion stays pending: the next evaluate retries.
                    print(
                        f"Unsloth: offload_layers could not give its promoted layers back before {name} ({e})."
                    )
                if bound:
                    return method(*args, **kwargs)
                return method(owner, *args, **kwargs)

            wrapper._unsloth_host_demote_wrapper = True
            # Layer-major gradient accumulation keeps its batches with these instance wrappers in place; a wrapped
            # instance override keeps its own mark.
            wrapper._unsloth_layer_major_safe = (
                bool(getattr(method, "_unsloth_layer_major_safe", False)) if bound else True
            )
            return wrapper

        trainer.__dict__[name] = _make(method, bound is not None, name)


def _demote_host_layers_for_eval(trainer):
    """evaluate / predict run batches the step reserve never priced (per_device_eval_batch_size): give the card copies
    back first; the next training step copies them again."""
    model, swapper = _host_promotion_swapper(trainer)
    if swapper is None or not swapper.__dict__.get("_unsloth_host_promoted_now", False):
        return 0
    demote = getattr(swapper, "demote_host_promotions", None)
    if demote is None:
        swapper.__dict__["_unsloth_host_promoted_now"] = False
        return 0
    # Cleared only once the copies are given back: a failed drain keeps them and leaves the demotion pending.
    moved, _ = demote()
    swapper.__dict__["_unsloth_host_promoted_now"] = False
    # The next training step copies them again, and the step after it measures again.
    swapper.__dict__.pop("_unsloth_host_promotion_run", None)
    plan = swapper.__dict__.get("_unsloth_measured_promotion")
    if plan is not None and plan.get("done"):
        state = getattr(trainer, "state", None)
        # The lengths seen before the evaluate do not describe the step measured after it.
        plan.update(done = False, after = int(getattr(state, "global_step", 0) or 0) + 1, seen = 0)
    if moved:
        torch.cuda.empty_cache()
    return moved


def generation_checkpointing_mode(model, refresh = False):
    """The gradient checkpointing mode set on `model`'s modules (e.g. "unsloth" or True), else False. generate() reads
    it on every call, so the modules that carry the flag are found once and kept on the model (the object generate is
    bound to) with their paths: later calls check each path still leads to the same module (a few dictionary lookups;
    a block replaced by offload or by hand is noticed) and read those few flags instead of walking every module (pure
    inference loops call generate many times). `refresh` walks regardless (a training model whose holders show none:
    a module may have gained the flag elsewhere)."""
    cached = None if refresh else model.__dict__.get("_unsloth_checkpointing_holders")
    if cached is not None:
        try:
            current = all(model.get_submodule(path) is module for path, module in cached)
        except AttributeError:
            current = False
        if not current:
            cached = None
    if cached is None:
        cached = [
            (path, m) for path, m in model.named_modules() if hasattr(m, "gradient_checkpointing")
        ]
        model.__dict__["_unsloth_checkpointing_holders"] = cached
    return next((m.gradient_checkpointing for _, m in cached if m.gradient_checkpointing), False)


def _shared_layer_param_ids(layers):
    """ids of frozen weights more than one decoder layer holds: BlockSwap leaves those on the card."""
    owners = {}
    for li, layer in enumerate(layers):
        for p in _host_first_params(layer):
            owners.setdefault(id(p), set()).add(li)
    return {pid for pid, o in owners.items() if len(o) > 1}


def _host_first_params(layer, shared = frozenset()):
    if _block_swap_swappable is not None:
        params = [p for _, p in _block_swap_swappable(layer)]
    else:
        params = [
            p for n, p in layer.named_parameters() if not p.requires_grad and "lora_" not in n
        ]
    return [p for p in params if id(p) not in shared]


def _layer_offload_home_bytes(layer, shared = frozenset()):
    on_card = [p for p in _host_first_params(layer, shared) if p.device.type == "cuda"]
    if not on_card:
        return None, 0
    return on_card[0].device, sum(p.nbytes for p in on_card)


def _move_layers_to_host(layers, picks):
    """{layer index: [(param, its card)]} of the weights moved, so an undo touches only those."""
    homes = {}
    shared = _shared_layer_param_ids(layers)
    with torch.no_grad():
        for i in picks:
            for p in _host_first_params(layers[i], shared):
                if p.device.type == "cuda":
                    device = p.device
                    try:
                        p.data = p.data.to("cpu")
                    except BaseException:
                        # A failed copy midway: the moves so far go back, or the old swapper misses them.
                        _move_layers_back(layers, homes)
                        raise
                    homes.setdefault(i, []).append((p, device))
    return homes


def _move_layers_back(layers, homes):
    with torch.no_grad():
        for moved in homes.values():
            for p, device in moved:
                if p.device.type == "cpu":
                    p.data = p.data.to(device)


_HOST_FIRST_MARGIN = 256 * 1024**2


def _host_first_picks(
    layers,
    old,
    restore,
    free,
    reserve,
    margin = None,
    home = None,
    max_bytes = None,
):
    """Resident layers to move to host RAM so the restore and the reserve fit each card, keeping one layer per card.
    None if no such set exists. `home`: host-RAM weights get the swapper's card, so only that card may be short.
    `max_bytes`: the largest swapped block; a bigger pick would grow the slot pool past what was priced."""
    if margin is None:
        margin = globals().get("_HOST_FIRST_MARGIN", 256 * 1024**2)
    shared = _shared_layer_param_ids(layers)
    sizes = {
        i: _layer_offload_home_bytes(layers[i], shared = shared)
        for i in range(len(layers))
        if i not in set(old)
    }
    sizes = {i: (str(d), b) for i, (d, b) in sizes.items() if d is not None and b > 0}
    need = {}
    for device, f in free.items():
        need[str(device)] = max(restore.get(device, 0) - f, reserve - f, 0)
    need = {d: n + margin for d, n in need.items() if n > 0}
    if not need or home is None or set(need) != {str(home)}:
        return None
    swapped, picks = set(old), []
    while need:
        device = max(need, key = need.get)
        resident = [i for i, (d, _) in sizes.items() if d == device and i not in swapped]
        candidates = [i for i in resident if max_bytes is None or sizes[i][1] <= max_bytes]
        if len(resident) <= 1 or not candidates:
            return None
        # Spread: the candidate farthest from every swapped layer.
        i = max(
            candidates, key = lambda c: (min((abs(c - j) for j in swapped), default = len(layers)), c)
        )
        swapped.add(i)
        picks.append(i)
        need[device] -= sizes[i][1]
        if need[device] <= 0:
            del need[device]
    return sorted(picks)


def eval_generate_state(model):
    """Before an eval-mode generate() on a model that checkpoints (an eval callback): what for_inference will change
    and training needs back, read cheaply (the cached flag holders, the tokenizers on the wrapper chain), or None when
    only the full for_training can restore it (tensor / pipeline parallel, fp8 LoRA bases)."""
    if _is_unsloth_pipeline_parallel(model) or _is_unsloth_tensor_parallel(model):
        return None
    try:
        from .float8_training import _fp8_lora_owner
        owner = _fp8_lora_owner(model).__dict__
        if any(
            owner.get(key)
            for key in (
                "_unsloth_fp8_lora_bases",
                "_unsloth_fp8_lora_kernel_forwards",
                "_unsloth_fp8_lora_loss_forwards",
            )
        ):
            return None
    except Exception:
        return None
    generation_checkpointing_mode(model)
    holders = [
        (m, m.gradient_checkpointing) for _, m in model.__dict__["_unsloth_checkpointing_holders"]
    ]
    chain, m = [], model
    while m is not None and m not in [c for c, _ in chain]:
        tokenizer = m.__dict__.get("_saved_temp_tokenizer")
        chain.append((m, getattr(tokenizer, "padding_side", None)))
        m = getattr(m, "model", None)
    # for_inference sets every module to eval: children still training under an eval root (dropout on for sampling)
    # get their mode back.
    training = [m for m in model.modules() if m.training]
    from .gguf_packed import _GGUF_INT8_MARKED, _gguf_int8_roots

    # GGUF int8 layers: for_inference brings their offloaded packed blocks back beside the kept codes.
    gguf = any(root.__dict__.get(_GGUF_INT8_MARKED) for root in _gguf_int8_roots(model))
    return holders, chain, training, gguf


def restore_eval_generate_state(
    model,
    state,
    release_decode = True,
):
    """After that generate(): checkpointing flags, module modes, use_cache off, tokenizer padding side and no
    generation flag, as before it; nothing else for_inference touched needs undoing for training (the GGUF int8
    codes stay through keep_gguf_int8_codes; their packed blocks are offloaded again). `release_decode`: free the
    decode graphs and buffers for training; a caller that knows the generate left none skips its module walks."""
    holders, chain, training, gguf = state
    for module, flag in holders:
        module.gradient_checkpointing = flag
    for module in training:
        module.training = True
    for m, side in chain:
        m.__dict__.pop("_flag_for_generation", None)
        tokenizer = m.__dict__.get("_saved_temp_tokenizer")
        if side is not None and tokenizer is not None:
            tokenizer.padding_side = side
    try:
        from unsloth_zoo.training_utils import disable_use_cache
        disable_use_cache(model)
    except ImportError:
        pass
    if gguf:
        # As for_training: offload the blocks again (and prepare codes an out-of-memory decode freed).
        from .gguf_packed import prepare_gguf_int8
        prepare_gguf_int8(model)
    if release_decode:
        # Decode buffers and graphs make way for training, as for_training does (each call walks the modules).
        from . import _decode_graphs
        _decode_graphs.release_for_training(model)


def _grow_auto_swap(
    model,
    swapper,
    layers,
    reserve,
    batch_size,
    seq_len,
    step = None,
    optim = None,
):
    """Swap the further layers `reserve` is short of; the swapped ones stay in host RAM and no other layer moves. When
    even every layer but one per card is not enough, refuse (`step`, see _step_cannot_fit) or say so and go on."""
    free = _offload_free_bytes(model, _layer_devices(layers))
    if _offload_embedding_for_room(model):
        # Only the looked-up rows cross PCIe: before any layer, as at load.
        free = _offload_free_bytes(model, _layer_devices(layers))
    if min(free.values()) >= reserve:
        return
    with _gguf_planner_view(model):
        picks, room = swapper.more_layers(layers, reserve, free)
        host = _auto_offload_host_bytes(layers, picks)
    before, left = len(swapper.indices), min(room.values())
    if _step_cannot_fit(left, step):
        raise AutoOffloadDoesNotFit(
            _auto_offload_too_big_message(
                batch_size, seq_len, step, left, before + len(picks), len(layers)
            )
        )
    budget = host_offload_budget_bytes() if host_offload_budget_bytes is not None else None
    if budget is not None and host > budget:
        message = (
            f"Unsloth: offload_layers = 'auto' would move {host / 2**30:.2f} GiB more to host RAM for this trainer, but "
            f"only {budget / 2**30:.2f} GiB is free after the system reserve"
        )
        if _step_cannot_fit(min(free.values()), step):
            raise AutoOffloadDoesNotFit(
                message + ". Lower per_device_train_batch_size or max_seq_length, or set "
                "UNSLOTH_OFFLOAD_HOST_LIMIT."
            )
        print(message + ", so the plan stays as it is.")
        return
    if picks:
        # As _attach_block_swap: int8 codes go before their blocks return, merged QAT masters follow their layers.
        _drop_layer_int8(layers, picks)
        swapper.extend(layers, picks)
        from ._qat_lora_merged_experts import place_masters_for_offload

        place_masters_for_offload(model)
    if left >= reserve:
        _note_auto_replan(layers, swapper, batch_size, before, len(swapper.indices), optim)
        return
    _note_auto_replan(layers, swapper, batch_size, before, before)
    print(
        f"Unsloth: offload_layers = 'auto' keeps {len(swapper.indices)} of {len(layers)} decoder layers in host RAM, "
        f"which leaves {left / 2**30:.2f} GiB; per_device_train_batch_size = {batch_size} at {seq_len} tokens can take "
        f"{reserve / 2**30:.2f} GiB. Lower either if training runs out of memory."
    )


def replan_auto_offload_for_trainer(trainer):
    model = getattr(trainer, "model", None)
    prefetch_depth = getattr(model, "_unsloth_offload_layers_auto", None)
    optim_only = False
    if prefetch_depth is None:
        prefetch_depth = getattr(model, "_unsloth_offload_layers_optim", None)
        optim_only = prefetch_depth is not None
    # A DDP rank grows its own swap in place: DDP is not built yet and leaves every frozen decoder weight out, whichever
    # rank swaps it. It never refuses: the other ranks would wait for it.
    ddp = bool(getattr(model, "_unsloth_offload_layers_auto_ddp", False))
    if ddp:
        prefetch_depth, optim_only = 1, True
    if prefetch_depth is None or _trainer_offload_replan_skip(trainer, ddp) is not None:
        return None
    batch_size, rows, seq_len, optim = _trainer_batch(trainer)
    train_rows, rows = rows, _rows_with_eval(trainer, batch_size, rows)
    swapper = getattr(model, "_unsloth_block_swap", None)
    grows = hasattr(swapper, "can_extend") and swapper.can_extend()
    args = getattr(trainer, "args", None)
    parts = getattr(args, "context_parallel_size", 1) or 1
    if ddp and parts > 1:
        # Context parallel: a rank forwards its share of every row.
        seq_len = -(-(seq_len or getattr(model, "max_seq_length", None) or 2048) // parts)
    options = _trainer_optim_options(trainer)
    # A packed GGUF head priced at load that is no longer packed has since been densified.
    head_decoded = any(
        (getattr(m, "_unsloth_gguf_packed_census", None) or {}).get("packed_head")
        for m in _wrapper_chain(model)
    ) and not any(getattr(m, "_unsloth_packed_lm_head", False) for m in model.modules())
    if ddp and not grows:
        return swapper
    # GRPO's loss, without a split count, sizes each forward from the memory that is free: the load's plan stays.
    fits_itself = getattr(args, "unsloth_grpo_mini_batch", 0) is None and any(
        c.__name__.endswith("GRPOTrainer") for c in type(trainer).__mro__
    )
    if optim_only and not (
        (grows and not fits_itself and _outgrows_load_plan(model, rows, seq_len))
        or head_decoded
        or _optimizer_outgrows_load_plan(model, optim, args, options)
        or _load_plan_left_out_expert_lora(model)
    ):
        return swapper
    priced = dict(optim = optim, args = args, options = options)
    reserve, seq_len = _training_reserve_bytes(model, seq_len, batch_size = rows, **priced)
    # DDP's buckets hold a second copy of the gradients.
    buckets = sum(p.nbytes for p in model.parameters() if p.requires_grad) if ddp else 0
    reserve += buckets
    old = list(getattr(swapper, "indices", None) or ())
    layers = find_decoder_layers(model)
    picks = home = step = None
    free = _offload_free_bytes(model, _layer_devices(layers))
    # A trainer that generates makes its rows longer and sizes its own forwards: its dataset tells nothing. GKD and other
    # distillation trainers show it only in their arguments here: the teacher is set after Trainer.__init__.
    generates = any(
        c.__name__.endswith(_MULTI_FORWARD_TRAINERS) for c in type(trainer).__mro__
    ) or any(getattr(args, name, None) for name in ("max_new_tokens", "max_completion_length"))
    tokens = None
    if free and min(free.values()) < reserve and not generates:
        tokens = _known_row_tokens(trainer, train_rows, seq_len)
    if tokens is not None:
        longest, usual = tokens
        if longest < seq_len:
            seq_len = longest
            shorter, _ = _training_reserve_bytes(model, seq_len, batch_size = rows, **priced)
            reserve = min(reserve, shorter + buckets)
        # A dataset shorter than the batch is one smaller batch.
        count = getattr(getattr(trainer, "train_dataset", None), "num_rows", None) or batch_size
        train_rows = min(train_rows, count * (train_rows // batch_size))
        # The load-time plan never refused: only a batch it did not know can be. auto_find_batch_size lowers its own.
        if (
            training_step_bytes is not None
            and not ddp
            and not getattr(args, "auto_find_batch_size", False)
            and (not optim_only or _outgrows_load_plan(model, train_rows, usual))
            and (
                train_rows * usual > getattr(model, "_unsloth_expert_lora_room", 0)
                or _optimizer_outgrows_load_plan(model, optim, args, options)
            )
        ):
            step, _ = _training_reserve_bytes(
                model, usual, batch_size = train_rows, step_only = True, **priced
            )
    if old:
        # Every card with a decoder layer needs the reserve (swapped layers already left it).
        short = max(reserve - f for f in free.values())
        if short <= 0:
            return swapper
        if grows:
            # In place: a rebuild would bring the swapped layers back first, then add a new choice of layers to them,
            # more than are missing.
            _grow_auto_swap(
                model,
                swapper,
                layers,
                reserve,
                batch_size,
                seq_len,
                step,
                optim if optim_only else None,
            )
            return swapper
        # Let remove() reclaim the idle buffers before restoring weights.
        restore = _offload_restore_bytes(swapper)
        if any(need > free.get(device, 0) for device, need in restore.items()):
            home = getattr(swapper, "device", None)
            picks = (
                _host_first_picks(
                    layers,
                    old,
                    restore,
                    free,
                    reserve,
                    home = home,
                    max_bytes = max((b.nbytes() for b in swapper.blocks), default = None),
                )
                if optim_only or head_decoded
                else None
            )
            budget = (
                host_offload_budget_bytes()
                if picks and host_offload_budget_bytes is not None
                else None
            )
            if budget is not None and _auto_offload_host_bytes(layers, picks) > budget:
                picks = None
        if picks is None and any(need > free.get(device, 0) for device, need in restore.items()):
            per_layer = max(1, swapper.host_bytes() // len(old))
            want = min(len(layers) - 1, len(old) + -(-short // per_layer))
            print(
                f"Unsloth: offload_layers = 'auto' kept {len(old)} layers, but "
                f"per_device_train_batch_size = {batch_size} at {seq_len} tokens needs "
                f"{short / 2**30:.2f} GiB more, and re-planning would first restore "
                f"{max(restore.values()) / 2**30:.2f} GiB. Pass "
                f"get_peft_model(offload_layers = {want}) or lower per_device_train_batch_size."
            )
            return swapper
    else:
        with _gguf_planner_view(model):
            capped = (
                {"free_bytes": _offload_free_bytes(model, _layer_devices(layers))}
                if _offload_device_caps(model) is not None
                else {}
            )
            planned = auto_swap_indices(layers, reserve, auto_plan_depth(prefetch_depth), **capped)[
                0
            ]
        if not planned:
            return swapper
    homes = _move_layers_to_host(layers, picks) if picks else {}
    if swapper is not None:
        swapper.remove()
        layers._unsloth_block_swap = None
        model._unsloth_block_swap = None
    try:
        if picks:
            indices = sorted(set(old) | set(picks))
        else:
            indices = _auto_block_swap_indices(
                model,
                auto_plan_depth(prefetch_depth),
                batch_size = rows,
                seq_len = seq_len,
                optim = optim,
                args = args,
                options = options,
                step = step,
            )
            # Union: old layers stay swapped (checkpoint_skip_layers chose among the rest).
            indices = sorted(set(old) | set(indices))
        if not indices:
            return None
        # Picks in host RAM take the swapper's card as home: the card they left.
        extra = {"device": home} if picks else {}
        swapper = _attach_block_swap(model, indices, prefetch_depth, **extra)
    except Exception:
        # Re-attach the old plan first: it takes its layers off the card again, so the picks fit back.
        if old:
            _attach_block_swap(model, old, prefetch_depth)
        if homes:
            _move_layers_back(layers, homes)
        raise
    _note_auto_replan(
        layers, swapper, batch_size, len(old), len(indices), optim if optim_only else None
    )
    return swapper


def _note_auto_replan(
    layers,
    swapper,
    batch_size,
    before,
    after,
    optim = None,
):
    # A swapped layer must recompute in backward, else its weights stay on the card.
    for i in swapper.indices:
        layers[i].__dict__.pop("_unsloth_skip_checkpoint", None)
    if after == before:
        return
    print(
        f"Unsloth: offload_layers = 'auto' re-planned for per_device_train_batch_size = "
        f"{batch_size}"
        + (f" and optim = '{optim}'" if optim else "")
        + f": {before} -> {after} decoder layers in host RAM."
    )


def _checkpoint_tensors(
    model_name,
    token = None,
    revision = None,
    cache_dir = None,
    local_files_only = False,
    subfolder = None,
    variant = None,
):
    from safetensors import safe_open
    import json

    def _named(filename):
        if variant is None:
            return filename
        stem, ext = filename.rsplit(".", 1)
        return f"{stem}.{variant}.{ext}"

    def _get(filename):
        if os.path.isdir(model_name):
            path = os.path.join(model_name, subfolder or "", filename)
            return path if os.path.exists(path) else None
        from huggingface_hub import hf_hub_download
        try:
            return hf_hub_download(
                model_name,
                filename,
                subfolder = subfolder,
                revision = revision,
                token = token,
                cache_dir = cache_dir,
                local_files_only = local_files_only,
            )
        except Exception:
            return None

    index = _get(_named("model.safetensors.index.json"))
    if index is not None:
        with open(index, "r", encoding = "utf-8") as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
    else:
        shards = [_named("model.safetensors")]
    handles, tensors = [], {}
    for shard in shards:
        path = _get(shard)
        if path is None:
            raise RuntimeError(f"Unsloth: offload_layers could not find {shard} for {model_name}.")
        h = safe_open(path, framework = "pt", device = "cpu")
        handles.append(h)
        for key in h.keys():
            tensors[key] = lambda h = h, key = key: h.get_tensor(key)
    return tensors, handles


def trim_config_for_block_swap(config, offload_layers):
    """Trim the swapped tail off the config; returns the originals to restore, or None."""
    if not offload_layers or offload_layers <= 0:
        return None
    if build_host_layers is None:
        raise ImportError(
            "Unsloth: from_pretrained(offload_layers = ...) needs a newer unsloth_zoo. "
            "Run `pip install --upgrade unsloth_zoo`."
        )
    _check_block_swap(config)
    total = config.num_hidden_layers
    n = min(int(offload_layers), total - 1)
    saved = {"num_hidden_layers": total}
    for key, value in list(vars(config).items()):
        if isinstance(value, (list, tuple)) and len(value) == total:
            saved[key] = value
            setattr(config, key, type(value)(value[: total - n]))
    config.num_hidden_layers = total - n
    return saved


_SWAPPED_LAYER_KEY = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def skip_swapped_checkpoint_keys(saved, kept):
    """Hide the swapped tail's checkpoint keys from the standard load; returns an undo callable.

    transformers 4.x still loads every key its renaming mapping keeps: the tail's bnb stats reach the
    quantizer (ModuleList has no attribute `N`) and plain weights log "were not used", which
    RaiseUninitialized turns into an error. 5.x has no such method and already drops them."""
    from transformers.modeling_utils import PreTrainedModel

    original = PreTrainedModel.__dict__.get("_get_key_renaming_mapping")
    if saved is None or original is None:
        return lambda: None

    def _get_key_renaming_mapping(self, checkpoint_keys, *args, **kwargs):
        keep = []
        for key in checkpoint_keys:
            m = _SWAPPED_LAYER_KEY.search(key)
            if m is None or int(m.group(1)) < kept:
                keep.append(key)
        return original(self, keep, *args, **kwargs)

    PreTrainedModel._get_key_renaming_mapping = _get_key_renaming_mapping

    def undo():
        PreTrainedModel._get_key_renaming_mapping = original

    return undo


def attach_offload_layers(
    model,
    saved,
    model_name,
    dtype,
    load_in_4bit,
    skip_modules = (),
    prefetch_depth = 2,
    auto = False,
    **hub_kwargs,
):
    if saved is None:
        return None
    layers = find_decoder_layers(model)
    first = len(layers)
    config = model.config
    for key, value in saved.items():
        setattr(config, key, value)
    count = config.num_hidden_layers - first
    layer_cls = type(layers[0])
    # The tail fetches onto the head's card, where a multi-GPU plan reserved its slot pool.
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    weight = getattr(head, "weight", None)
    device = weight.device if weight is not None else next(layers[first - 1].parameters()).device
    if device.type != "cuda":
        device = torch.device("cuda", torch.cuda.current_device())
    tensors, handles = _checkpoint_tensors(model_name, **hub_kwargs)
    try:
        new = build_host_layers(
            lambda idx: layer_cls(config, idx),
            first,
            count,
            tensors,
            device = device,
            compute_dtype = dtype,
            quantize_4bit = load_in_4bit,
            skip_modules = skip_modules,
        )
    finally:
        del handles
    # Carry over plain attributes post_patch set on loaded layers (Gemma's norm variance_epsilon).
    reference = dict(layers[0].named_modules())
    for layer in new:
        for name, module in layer.named_modules():
            ref = reference.get(name)
            if ref is None:
                continue
            # pre_patch's gate runs Unsloth's forward only on marked modules: copy the mark to tail layers.
            if getattr(ref, "_unsloth_fast_path", False):
                module._unsloth_fast_path = True
            for key, value in vars(ref).items():
                if key.startswith("_") or key in vars(module):
                    continue
                if isinstance(value, types.MethodType):
                    # A forward bound to layers[0]'s module runs layers[0]'s weights: rebind it to this
                    # module, and skip it when the tail module is another class (an FP4 / compressed head).
                    if value.__self__ is not ref or type(module) is not type(ref):
                        continue
                    value = types.MethodType(value.__func__, module)
                if not isinstance(value, (torch.Tensor, torch.nn.Module)):
                    setattr(module, key, value)
        layers.append(layer)
    swapper = _new_block_swap(layers, count, prefetch_depth, device = device, placement = "tail")
    layers._unsloth_block_swap = swapper
    model._unsloth_block_swap = swapper
    if auto and swapper is not None:
        model._unsloth_offload_layers_load_auto = prefetch_depth
    return swapper


def is_moe_model(model) -> bool:
    """Detect whether a model (or config) is a Mixture of Experts model."""
    config = getattr(model, "config", model)

    # MoE configs name the count differently: num_experts (Qwen3-MoE), n_routed_experts / num_local_experts (GLM4-MoE), num_local_experts (Mixtral).
    num_experts = None
    for attr in ("num_experts", "n_routed_experts", "num_local_experts"):
        num_experts = getattr(config, attr, None)
        if num_experts is not None:
            break

    if num_experts is None and hasattr(config, "text_config"):
        for attr in ("num_experts", "n_routed_experts", "num_local_experts"):
            num_experts = getattr(config.text_config, attr, None)
            if num_experts is not None:
                break

    return num_experts is not None and num_experts > 0


def _moe_parameter_names(model) -> Optional[List[str]]:
    """Every parameter path on the model, collected ONCE. get_moe_target_parameters asks
    about up to five candidate paths and used to walk named_parameters for each; on a large
    MoE checkpoint that walk is the expensive part. None means the model cannot be walked,
    which the callers treat exactly as they treated a raised exception before."""
    if not hasattr(model, "named_parameters"):
        return None
    try:
        return [name for name, _ in model.named_parameters()]
    except Exception:
        return None


def _resolve_moe_parameter_name(
    model,
    default_name: str,
    alternate_name: str,
    parameter_names: Optional[List[str]] = None,
) -> str:
    """Resolve the actual parameter path for MoE expert weights. Most Unsloth MoE models expose them under ``mlp.experts.*``; Gemma4 stores them directly under ``experts.*``. Prefers the path that exists on the loaded module."""
    if parameter_names is None:
        parameter_names = _moe_parameter_names(model)
    if parameter_names is not None:
        for name in parameter_names:
            if name == default_name or name.endswith("." + default_name):
                return default_name
            if name == alternate_name or name.endswith("." + alternate_name):
                return alternate_name

    config = getattr(model, "config", model)
    model_types = {getattr(config, "model_type", None)}
    text_config = getattr(config, "text_config", None)
    if text_config is not None:
        model_types.add(getattr(text_config, "model_type", None))

    if any(
        isinstance(model_type, str) and model_type.startswith("gemma4")
        for model_type in model_types
    ):
        return alternate_name

    return default_name


_MOE_BROAD_MLP_TARGETS = frozenset(("gate_proj", "up_proj", "down_proj", "gate_up_proj"))


# Fallback expert paths (decoder, VLM text cores) when the model cannot be walked.
_MOE_FALLBACK_EXPERT_PATHS = tuple(
    f"{base}{index}.mlp.experts."
    for base in ("model.layers.", "model.language_model.layers.", "language_model.model.layers.")
    for index in (0, 1)
)
# <stack>layers.<i>.<block>experts. with "experts" a whole segment, so shared_experts is not a routed path.
_MOE_EXPERT_PATH = re.compile(r"^(.*?layers\.)(\d+)\.((?:[^.]+\.)*?experts\.)")


def _moe_expert_paths(model, path_prefix: str = "") -> tuple:
    """``<stack>layers.<i>.<block>experts.`` of every routed expert layer of the loaded model's main
    decoder stack (most expert layers, so an MTP head or vision tower does not decide)."""
    stacks = {}
    for name in (_moe_parameter_names(model) if model is not None else None) or ():
        matched = _MOE_EXPERT_PATH.match(name)
        if matched is not None:
            stacks.setdefault(matched.group(1), set()).add(
                f"{matched.group(1)}{matched.group(2)}.{matched.group(3)}"
            )
    paths = sorted(max(stacks.values(), key = len)) if stacks else _MOE_FALLBACK_EXPERT_PATHS
    return tuple(path_prefix + path for path in paths)


@functools.lru_cache(maxsize = 64)
def _moe_regex_matched_mlp_leaves(target_modules: str, expert_paths: tuple) -> frozenset:
    """Leaves the regex fullmatches, as PEFT would, on EVERY routed expert path of this model.
    Expert target_parameters reach all layers, so a regex scoped to some layers, to another
    model's paths or away from the expert block (``(?!.*mixer)``) must not widen to them."""
    try:
        pattern = re.compile(target_modules)
    except re.error:
        return frozenset()
    return frozenset(
        leaf
        for leaf in _MOE_BROAD_MLP_TARGETS
        if all(pattern.fullmatch(path + leaf) for path in expert_paths)
    )


@functools.lru_cache(maxsize = 64)
def _moe_regex_reachable_mlp_leaves(target_modules: str, expert_paths: tuple):
    """MLP leaves the regex fullmatches on any expert path (fused, per-expert, or Gemma4 sibling); None if it does not compile."""
    try:
        pattern = re.compile(target_modules)
    except re.error:
        return None
    reachable = set()
    for path in expert_paths:
        bare = path[: -len("experts.")]
        blocks = [path, path + "0.", bare]
        if not bare.endswith("mlp."):
            blocks += [bare + "mlp.", bare + "mlp.experts.", bare + "mlp.experts.0."]
        for leaf in _MOE_BROAD_MLP_TARGETS - reachable:
            if any(pattern.fullmatch(block + leaf) for block in blocks):
                reachable.add(leaf)
    return frozenset(reachable)


def _moe_regex_names_mlp_leaf(target_modules) -> bool:
    return isinstance(target_modules, str) and any(
        re.search(rf"(?<![A-Za-z0-9]){leaf}(?![A-Za-z0-9_])", target_modules)
        for leaf in _MOE_BROAD_MLP_TARGETS
    )


def _moe_target_set_from_string(
    target_modules: str,
    model = None,
    path_prefix: str = "",
) -> set[str]:
    if target_modules in _MOE_BROAD_MLP_TARGETS:
        return {target_modules}

    is_regex = re.search(r"[*+?()[\]{}|\\^$]", target_modules) is not None
    # Key detection on the mlp/ffn/experts path segment, absent from an attention-only regex, never on q/k/v/o leaves alone.
    targets_mlp_path = any(
        tag in target_modules for tag in ("mlp", "ffn", "feed_forward", "experts")
    )
    if not is_regex:
        return set()
    if not targets_mlp_path:
        # No path tag ("^(?!.*vision).*\.(q_proj|gate_proj|down_proj)$"): MLP intent only for the leaves the regex itself matches on an MLP path, so lookahead exclusions and attention-only paths stay out, as for the equivalent list.
        return set(
            _moe_regex_matched_mlp_leaves(target_modules, _moe_expert_paths(model, path_prefix))
        )
    named = {name for name in _MOE_BROAD_MLP_TARGETS if name in target_modules}
    if named:
        # A leaf named only under a sibling such as shared_expert is not expert intent.
        reachable = _moe_regex_reachable_mlp_leaves(
            target_modules, _moe_expert_paths(model, path_prefix)
        )
        return named & reachable if reachable is not None else named
    # A generic projection under an mlp path (".*mlp.*proj"): any proj occurrence that is not an attention leaf name.
    if re.search(r"(?<![qkvo]_)(?<!out_)(?<!in_)proj", target_modules):
        return set(_MOE_BROAD_MLP_TARGETS)
    # The auto regex on fused-expert models lists only attention Linears, so its mlp tag block is the remaining MLP-intent signal; "(mlp|self_attn).(q_proj|o_proj)" has neither and stays attention-only.
    if "mlp|feed_forward|ffn|dense" in target_modules:
        return set(_MOE_BROAD_MLP_TARGETS)

    return set()


def get_moe_target_parameters(
    model,
    target_modules = None,
    moe_module_targets = None,
    path_prefix: str = "",
    module_targets = None,
) -> Optional[List[str]]:
    """target_parameters for MoE expert layers, or None for a non-MoE model. Returns the expert weight parameter paths (gate_up_proj, down_proj) for PEFT's ``target_parameters``, under whichever layout the model uses (``mlp.experts.*`` or ``experts.*``, fused or unfused). Only MoE parameters matching *target_modules* are included: "down_proj" gives "mlp.experts.down_proj", and "gate_proj" or "up_proj" gives "mlp.experts.gate_up_proj", or the unfused "mlp.experts.gate_proj" / "mlp.experts.up_proj" pair when the model has no fused Parameter.

    *moe_module_targets* is get_moe_target_modules(model, target_modules) when the caller has
    already computed it. It is only read to decide whether the no-experts-resolved warning
    applies, and passing it in is what keeps this function from walking named_modules a
    second time right before the caller does.

    *module_targets* is what PEFT matches module names against when that is not *target_modules*
    (the default targets' regex). Only the no-experts-resolved warning reads it."""
    if not is_moe_model(model):
        return None

    config = getattr(model, "config", model)
    num_experts = None
    for attr in ("num_experts", "n_routed_experts", "num_local_experts"):
        num_experts = getattr(config, attr, None)
        if num_experts is not None:
            break
    if num_experts is None and hasattr(config, "text_config"):
        for attr in ("num_experts", "n_routed_experts", "num_local_experts"):
            num_experts = getattr(config.text_config, attr, None)
            if num_experts is not None:
                break
    if num_experts is None:
        num_experts = 0

    if target_modules is None:
        return None
    elif isinstance(target_modules, str):
        target_set = _moe_target_set_from_string(target_modules, model, path_prefix)
    else:
        target_set = {
            target
            for target in target_modules or ()
            if (isinstance(target, str) and "." not in target and target in _MOE_BROAD_MLP_TARGETS)
        }

    moe_params = []

    # One walk of named_parameters for every path this function asks about.
    parameter_names = _moe_parameter_names(model)

    gate_up_name = _resolve_moe_parameter_name(
        model,
        default_name = "mlp.experts.gate_up_proj",
        alternate_name = "experts.gate_up_proj",
        parameter_names = parameter_names,
    )
    down_name = _resolve_moe_parameter_name(
        model,
        default_name = "mlp.experts.down_proj",
        alternate_name = "experts.down_proj",
        parameter_names = parameter_names,
    )

    # gate_up_proj combines gate_proj and up_proj. Target only a fused expert Parameter that exists: per-expert Linear layouts (gpt-oss bnb-4bit) have none and go through get_moe_target_modules, so skip them rather than hand PEFT a dead path.
    if "gate_proj" in target_set or "up_proj" in target_set or "gate_up_proj" in target_set:
        if _moe_parameter_exists(model, gate_up_name, parameter_names = parameter_names):
            moe_params.append(gate_up_name)
        else:
            # NemotronH keeps unfused 3D expert Parameters; without this gate/up are silently frozen.
            wanted_leaves = []
            if "gate_proj" in target_set or "gate_up_proj" in target_set:
                wanted_leaves.append("gate_proj")
            if "up_proj" in target_set or "gate_up_proj" in target_set:
                wanted_leaves.append("up_proj")
            for leaf in wanted_leaves:
                unfused_name = _resolve_moe_parameter_name(
                    model,
                    default_name = f"mlp.experts.{leaf}",
                    alternate_name = f"experts.{leaf}",
                    parameter_names = parameter_names,
                )
                if _moe_parameter_exists(model, unfused_name, parameter_names = parameter_names):
                    moe_params.append(unfused_name)

    if "down_proj" in target_set:
        if _moe_parameter_exists(model, down_name, parameter_names = parameter_names):
            moe_params.append(down_name)

    if moe_params:
        if isinstance(target_modules, str) and parameter_names and "experts" in target_modules:
            from ..import_fixes import _scope_moe_regex_parameters

            # Explicit expert regexes can select different projections in different layers.
            aliases = {
                target: [
                    target.rpartition(".")[0] + "." + leaf for leaf in ("gate_proj", "up_proj")
                ]
                if target.endswith(".gate_up_proj")
                else []
                for target in moe_params
            }
            moe_params = _scope_moe_regex_parameters(
                target_modules,
                moe_params,
                parameter_names,
                aliases,
                path_prefix = path_prefix,
                inferred = True,
            )
        print(
            f"Unsloth: Detected MoE model with {num_experts = } and {target_modules = }. Enabling LoRA on MoE parameters: {moe_params}"
        )
        return moe_params

    # A regex naming gate/up/down_proj that resolved no MLP leaf: say so instead of silently training no experts.
    if (
        not target_set
        and _moe_regex_names_mlp_leaf(target_modules)
        and target_modules not in _MOE_BROAD_MLP_TARGETS
        # transformers 4.x per-expert Linears: PEFT itself fullmatches the regex against them.
        and not _moe_experts_reachable_by_module_name(model, target_set, target_modules)
    ):
        logger.warning(
            f"Unsloth: MoE model regex {target_modules = } names MLP projections but does not match "
            "them in every decoder layer, so the routed expert weights will NOT be trained. Pass a "
            "list of leaf names (with layers_to_transform to pick layers) to train them."
        )
    # Warn only when no route reaches the experts: the silent no-experts-trained case.
    if target_set & _MOE_BROAD_MLP_TARGETS:
        if moe_module_targets is None:
            moe_module_targets = get_moe_target_modules(model, target_modules)
        if not moe_module_targets and not _moe_experts_reachable_by_module_name(
            model,
            target_set,
            target_modules if module_targets is None else module_targets,
        ):
            logger.warning(
                f"Unsloth: MoE model with {num_experts = } resolved no expert parameters for "
                f"{target_modules = }. The expert weights will NOT be trained."
            )
    return None


def _moe_parameter_exists(
    model,
    name: str,
    parameter_names: Optional[List[str]] = None,
) -> bool:
    """True if ``name`` is an exact suffix of some parameter path on the model."""
    if parameter_names is None:
        parameter_names = _moe_parameter_names(model)
    if parameter_names is None:
        return False
    for parameter_name in parameter_names:
        if parameter_name == name or parameter_name.endswith("." + name):
            return True
    return False


def _moe_experts_reachable_by_module_name(
    model,
    target_set,
    target_modules = None,
) -> bool:
    """True if an ordinary target_modules match already reaches the experts.

    transformers 4.x builds Qwen3-MoE and Mixtral experts as per-expert submodules
    (``mlp.experts.<i>.gate_proj``), so PEFT attaches LoRA to them by leaf name with no
    help from us, while transformers 5.x fuses the same weights into 3D Parameters. The
    unresolved-experts warning must stay quiet in the first case or it fires on a model
    whose experts are being trained perfectly well.

    PEFT's own two matching rules are mirrored, because the leaf name alone answers only
    one of them. A str ``target_modules`` is a regex PEFT applies with ``re.fullmatch``
    against the WHOLE module path (``peft.utils.other.match_target_against_key``), so
    ``.*mlp.*down_proj`` reaches no expert on a ``mixer.experts.0.down_proj`` layout even
    though the derived leaf set contains ``down_proj``; answering from the leaf there
    would silence the warning on exactly the untrained-experts case it exists for. A list
    is matched by whole key or dotted suffix, which is what the leaf test already does."""
    if not hasattr(model, "named_modules"):
        return False
    pattern = None
    if isinstance(target_modules, str):
        try:
            pattern = re.compile(target_modules)
        except re.error:
            # PEFT would raise on this pattern anyway; do not claim reachability for it.
            return False
    elif not target_set:
        return False
    try:
        for name, _ in model.named_modules():
            if "experts" not in name:
                continue
            if pattern is not None:
                if pattern.fullmatch(name):
                    return True
            elif name.rpartition(".")[2] in target_set:
                return True
    except Exception:
        return False
    return False


def get_moe_target_modules(model, target_modules = None) -> List[str]:
    """Per-expert ``target_modules`` suffixes for MoE models whose experts are per-expert ``nn.Linear`` ModuleLists rather than fused nn.Parameters. gpt-oss bnb-4bit is the canonical case (mlp.experts.gate_up_projs.<i> / down_projs.<i> as Linear4bit): no fused Parameter, and the plain gate/up/down_proj leaves do not match, so LoRA skips them. Returning the per-expert suffixes makes PEFT attach via ordinary suffix matching. Returns [] for non-MoE, fused-parameter MoEs, an absent per-expert layout, or a request that omits the MLP experts."""
    if not is_moe_model(model):
        return []
    if target_modules is None:
        return []
    if isinstance(target_modules, str):
        target_set = _moe_target_set_from_string(target_modules, model)
    else:
        target_set = {
            target
            for target in target_modules or ()
            if (isinstance(target, str) and "." not in target and target in _MOE_BROAD_MLP_TARGETS)
        }
    if not (target_set & _MOE_BROAD_MLP_TARGETS):
        return []

    if not hasattr(model, "named_modules"):
        return []

    # A down-only request must not pull in gate_up; gate_proj alone must not collect up_proj.
    want_gate = bool(target_set & {"gate_proj", "gate_up_proj"})
    want_up = bool(target_set & {"up_proj", "gate_up_proj"})
    want_down = "down_proj" in target_set

    targets = set()
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.ModuleList) or len(module) == 0:
            continue
        parent, _, leaf = name.rpartition(".")
        # ModuleList directly under an `experts` container holding only Linear leaves (bnb Linear4bit subclasses nn.Linear). After PEFT wraps the experts the child is a LoRA layer whose base_layer is the Linear, so accept that too and stay idempotent.
        if not parent.endswith("experts"):
            continue
        if not all(
            isinstance(child, torch.nn.Linear)
            or isinstance(getattr(child, "base_layer", None), torch.nn.Linear)
            for child in module
        ):
            continue
        leaf_lower = leaf.lower()
        is_down = "down" in leaf_lower
        is_gate = (not is_down) and "gate" in leaf_lower
        is_up = (not is_down) and "up" in leaf_lower
        is_gate_up = is_gate or is_up
        if is_down and not want_down:
            continue
        if is_gate and is_up:  # a fused gate_up leaf: either request reaches it
            if not (want_gate or want_up):
                continue
        elif is_gate and not want_gate:
            continue
        elif is_up and not want_up:
            continue
        # One entry per expert index; leaf.<i> matches expert i in every layer.
        for expert_index in range(len(module)):
            targets.add(f"{leaf}.{expert_index}")

    return sorted(targets)


def add_moe_target_modules(target_modules, moe_module_targets):
    """Extend target_modules with get_moe_target_modules' per-expert suffixes, in whichever form PEFT was given: a leaf list, or one regex string (fullmatched against the module path)."""
    if not moe_module_targets:
        return target_modules
    if isinstance(target_modules, str):
        # PEFT's "all-linear" already reaches every expert Linear; wrapping it in a regex would drop that meaning.
        if target_modules == "all-linear":
            return target_modules
        leaves = sorted({t.rsplit(".", 1)[0] for t in moe_module_targets})
        expert_alt = r".*\.experts\.(?:" + "|".join(re.escape(leaf) for leaf in leaves) + r")\.\d+"
        return f"(?:{target_modules})|(?:{expert_alt})"
    target_modules = list(target_modules)
    return target_modules + [t for t in moe_module_targets if t not in target_modules]


_EXPERT_SUBMODULE_PATTERN = re.compile(r"(?:^|\.)(?:experts\.\d+|shared_experts?)\.([A-Za-z_]\w*)$")
_EXPERT_BLOCK_PATTERN = re.compile(r"(?:^|\.)(?:experts\.\d+|shared_experts?)$")


def get_moe_expert_submodule_leaves(model, target_modules = None) -> List[str]:
    """Requested MLP leaves inside expert submodules, unreached by the text-only regex."""
    if not is_moe_model(model):
        return []
    if target_modules is None or not hasattr(model, "named_modules"):
        return []
    if isinstance(target_modules, str):
        target_set = _moe_target_set_from_string(target_modules, model)
    else:
        target_set = {
            target
            for target in target_modules or ()
            if (isinstance(target, str) and "." not in target and target in _MOE_BROAD_MLP_TARGETS)
        }
    if not (target_set & _MOE_BROAD_MLP_TARGETS):
        return []
    # gate_proj alone must not collect up_proj leaves; only gate_up_proj asks for both.
    want_gate = bool(target_set & {"gate_proj", "gate_up_proj"})
    want_up = bool(target_set & {"up_proj", "gate_up_proj"})
    want_down = "down_proj" in target_set

    leaves = set()
    for name, module in model.named_modules():
        matched = _EXPERT_SUBMODULE_PATTERN.search(name)
        if matched is None:
            continue
        if not (
            isinstance(module, torch.nn.Linear)
            or isinstance(getattr(module, "base_layer", None), torch.nn.Linear)
        ):
            continue
        leaf = matched.group(1)
        leaf_lower = leaf.lower()
        is_down = "down" in leaf_lower
        is_gate = (not is_down) and "gate" in leaf_lower
        is_up = (not is_down) and "up" in leaf_lower
        is_gate_up = is_gate or is_up
        if is_down and not want_down:
            continue
        if is_gate and is_up:  # a fused gate_up leaf: either request reaches it
            if not (want_gate or want_up):
                continue
        elif is_gate and not want_gate:
            continue
        elif is_up and not want_up:
            continue
        if not (is_down or is_gate_up):
            continue
        leaves.add(leaf)
    return sorted(leaves)


def moe_expert_submodule_regex(leaves, prefixes = None) -> str:
    parent = r".*" if not prefixes else "(?:" + "|".join(sorted(prefixes)) + ")"
    return (
        parent
        + r"\.(?:experts\.\d+|shared_experts?)\.(?:"
        + "|".join(re.escape(leaf) for leaf in leaves)
        + r")"
    )


def _remote_expert_parents(model):
    parents = set()
    for name, module in model.named_modules():
        matched = _EXPERT_BLOCK_PATTERN.search(name)
        if matched is None:
            continue
        if "transformers_modules" not in (getattr(type(module), "__module__", "") or ""):
            continue
        parent = name[: matched.start()]
        parents.add(
            r"\.".join(r"\d+" if part.isdigit() else re.escape(part) for part in parent.split("."))
        )
    return parents


def _native_expert_parents(model, target_modules, requested):
    """(parents, requested leaves) of native ``experts.<i>`` blocks inside the regex's language scope."""
    try:
        pattern = re.compile(target_modules)
    except re.error:
        return set(), set()
    modules = list(model.named_modules())
    reached_layers = {
        name.rsplit(".", 2)[0]
        for name, _ in modules
        if ".experts." not in name and pattern.fullmatch(name)
    }
    in_scope, parents, leaves = {}, set(), set()
    for name, module in modules:
        matched = _EXPERT_SUBMODULE_PATTERN.search(name)
        if matched is None or not name[matched.start() :].lstrip(".").startswith("experts."):
            continue
        parent, leaf = name[: matched.start()], matched.group(1)
        if not parent:
            continue
        key = (parent, leaf)
        if key not in in_scope:
            layer = parent.rpartition(".")[0]
            # Mixtral's block_sparse_moe has no MLP keyword; this keeps vision towers out.
            in_scope[key] = any(
                pattern.fullmatch(f"{parent}.{t}") for t in requested | {leaf}
            ) or bool(
                layer and any(r == layer or r.startswith(layer + ".") for r in reached_layers)
            )
        if not in_scope[key]:
            continue
        parents.add(
            r"\.".join(r"\d+" if part.isdigit() else re.escape(part) for part in parent.split("."))
        )
        if leaf in requested and (
            isinstance(module, torch.nn.Linear)
            or isinstance(getattr(module, "base_layer", None), torch.nn.Linear)
        ):
            leaves.add(leaf)
    return parents, leaves


def native_expert_only_regex(model, target_modules):
    """Regex for the explicit leaves found in the language decoder's native ``experts.<i>`` blocks, or None."""
    try:
        decoder = model.get_decoder()
    except Exception:
        return None
    prefix = next((name for name, module in model.named_modules() if module is decoder), None)
    if prefix is None:
        return None
    requested = {t for t in target_modules if isinstance(t, str) and "." not in t}
    if "gate_up_proj" in requested:  # the shorthand reaches split gate / up experts too
        requested |= {"gate_proj", "up_proj"}

    def generic(path):
        return r"\.".join(r"\d+" if part.isdigit() else re.escape(part) for part in path.split("."))

    linears = [
        name
        for name, module in model.named_modules()
        if (not prefix or name.startswith(prefix + "."))
        and (
            isinstance(module, torch.nn.Linear)
            or isinstance(getattr(module, "base_layer", None), torch.nn.Linear)
        )
    ]
    blocks, leaves = set(), set()
    for name in linears:
        matched = _EXPERT_SUBMODULE_PATTERN.search(name)
        if matched is not None and matched.group(1) in requested:
            if name[matched.start() :].lstrip(".").startswith("experts."):
                blocks.add(name[: matched.start()])
                leaves.add(matched.group(1))
    if not leaves:
        return None
    parents = {generic(block) for block in blocks}
    # Requested expert siblings (router) too, as PEFT suffix matching would.
    others = {
        generic(name)
        for name in linears
        if name.rpartition(".")[0] in blocks and name.rpartition(".")[2] in requested
    }
    regex = moe_expert_submodule_regex(sorted(leaves), parents)
    return f"(?:{regex})|(?:{'|'.join(sorted(others))})" if others else regex


def widen_target_regex_to_expert_submodules(
    model,
    target_modules,
    detect_targets,
    auto_regex: bool,
    explicit_leaves: bool = False,
):
    """Widen a generated regex to ``experts.<i>.<leaf>``; a user-written regex is never widened.
    explicit_leaves: the caller's list went through get_peft_regex, which skips native experts
    that plain PEFT would match, so widen those too."""
    if not auto_regex or not isinstance(target_modules, str):
        return target_modules, detect_targets, []
    # Remote expert blocks only: widening native ones (Qwen3-MoE on 4.x) LoRAs every routed expert.
    parents = _remote_expert_parents(model)
    named_leaves, siblings = set(), set()
    if explicit_leaves:
        requested = set()
        if isinstance(detect_targets, (list, tuple, set)):
            requested = {t for t in detect_targets if isinstance(t, str) and "." not in t}
        native, named_leaves = _native_expert_parents(model, target_modules, requested)
        parents = parents | native
        # Requested expert siblings (Mixtral's router gate), as PEFT suffix matching would.
        for name, module in model.named_modules():
            parent, _, leaf = name.rpartition(".")
            if (
                leaf in requested
                and any(re.fullmatch(p, parent) for p in native)
                and (
                    isinstance(module, torch.nn.Linear)
                    or isinstance(getattr(module, "base_layer", None), torch.nn.Linear)
                )
            ):
                siblings.add(
                    r"\.".join(
                        r"\d+" if part.isdigit() else re.escape(part) for part in name.split(".")
                    )
                )
    if not parents:
        return target_modules, detect_targets, []
    # Requested names used as-is too, as plain PEFT does (Mixtral's w1 / w2 / w3).
    leaves = sorted(set(get_moe_expert_submodule_leaves(model, detect_targets)) | named_leaves)
    if not leaves:
        return target_modules, detect_targets, []
    expert_regex = moe_expert_submodule_regex(leaves, parents)
    if siblings:
        expert_regex = f"(?:{expert_regex})|(?:{'|'.join(sorted(siblings))})"
    # Skip only if every expert matches: Zoo may reach down_proj alone, gate_proj / up_proj still need adding.
    eligible = [name for name, _ in model.named_modules() if re.fullmatch(expert_regex, name)]
    if eligible and all(re.fullmatch(target_modules, name) for name in eligible):
        return target_modules, detect_targets, []
    detect_was_the_regex = detect_targets is target_modules
    target_modules = f"(?:{target_modules})|(?:{expert_regex})"
    if detect_was_the_regex:
        detect_targets = target_modules
    return target_modules, detect_targets, leaves


def warn_if_zoo_cannot_merge_moe_experts():
    """Warn once when the installed unsloth_zoo cannot fold per-expert Linear MoE LoRA into a merged_16bit checkpoint. Older zoo releases keep the fused gate_up_proj / down_proj tensors and drop the per-expert deltas, so save_pretrained_merged("merged_16bit") would silently lose the expert training (the LoRA adapter itself still saves and reloads correctly)."""
    try:
        from unsloth_zoo import saving_utils as _saving_utils
        if hasattr(_saving_utils, "_fold_perexpert_lora_into_fused"):
            return
    except Exception:
        return  # cannot introspect zoo -> stay quiet rather than false-alarm
    logger.warning_once(
        "Unsloth: the installed unsloth_zoo will not fold these per-expert experts into "
        "a merged_16bit checkpoint, so save_pretrained_merged('merged_16bit') would drop "
        "the expert LoRA. Upgrade unsloth_zoo to merge them; saving the LoRA adapter is "
        "unaffected."
    )


EMBEDDING_MODULES = frozenset(("embed_tokens", "lm_head"))


def _embedding_leaf(name):
    """`embed_tokens`/`lm_head` for any spelling of them, else None. PEFT matches on the module suffix, so `model.embed_tokens` is the same module; anything else keeps its full name, since layers.0.q_proj is a real target."""
    if type(name) is not str:
        return None
    leaf = name.rsplit(".", 1)[-1]
    return leaf if leaf in EMBEDDING_MODULES else None


def _embedding_leaves(names):
    return {leaf for leaf in map(_embedding_leaf, names or ()) if leaf is not None}


def _vllm_unmovable_embedding_modules(model, target_modules):
    """Names to leave in `target_modules` under fast inference. vLLM cannot sync a trainable embedding, so modules_to_save is refused below. Only lm_head is spared and stays a LoRA target, since redirecting it would newly raise on scripts that run today: SFT trains that LoRA through the head's own forward, while vLLM sampling never applies it, so GRPO keeps it frozen to stay on-policy. embed_tokens still redirects, so still raises."""
    if getattr(model, "vllm_engine", None) is None:
        return ()
    if type(target_modules) in (list, tuple) and "lm_head" in _embedding_leaves(target_modules):
        logger.warning_once(
            "Unsloth: With fast inference, `lm_head` stays a LoRA target. SFT trains it, but vLLM "
            "sampling does not apply an lm_head LoRA, so GRPO keeps it frozen to stay on-policy.\n"
            "Use `fast_inference = False` to train it with GRPO."
        )
    return ("lm_head",)


def _redirect_embedding_targets(
    target_modules,
    modules_to_save,
    *,
    allow_redirect = True,
    skip = (),
):
    """Move embed_tokens/lm_head into modules_to_save. Returns (targets, saved, moved). LoRA on lm_head would make the loss leave the fused CE (which reads `lm_head.weight`) for the head's own forward and its full logits, and PEFT's `lora_embedding_A/B` are never unfrozen, so both train as full modules instead."""
    if type(target_modules) not in (list, tuple) or not allow_redirect:
        return target_modules, modules_to_save, ()

    target_modules = list(dict.fromkeys(target_modules))
    moved = [x for x in target_modules if _embedding_leaf(x) and _embedding_leaf(x) not in skip]
    if not moved:
        return target_modules, modules_to_save, ()

    remaining = [x for x in target_modules if not _embedding_leaf(x) or _embedding_leaf(x) in skip]
    # list() on a str would shred it into single characters.
    if modules_to_save is None:
        saved = []
    elif isinstance(modules_to_save, str):
        saved = [modules_to_save]
    else:
        saved = list(modules_to_save)
    saved.extend(x for x in moved if x not in saved)
    return remaining, saved, tuple(moved)


def _raise_if_no_lora_targets_left(
    target_modules,
    moved,
    target_parameters = None,
):
    """embed_tokens/lm_head go to modules_to_save, so they cannot be the only targets. PEFT accepts `target_parameters` (fused MoE experts) with no target_modules at all."""
    if (
        moved
        and type(target_modules) in (list, tuple)
        and not target_modules
        and not target_parameters
    ):
        raise RuntimeError(
            f"Unsloth: {', '.join(moved)} are trained as full modules via `modules_to_save`, "
            "not as LoRA targets, so `target_modules` is now empty.\n"
            "Please add at least one projection module, for example "
            '`target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", '
            '"gate_proj", "up_proj", "down_proj"]`.'
        )


def _model_ties_embeddings(model):
    return bool(getattr(getattr(model, "config", None), "tie_word_embeddings", False))


def _resolve_ensure_weight_tying(model, modules_to_save, requested):
    """Default `ensure_weight_tying` on when a tied pair lands in modules_to_save. PEFT copies each entry, so tied copies diverge and a merge keeps only one; tying moves the counterpart to `modules_to_tie`. Keyed on the final modules_to_save so callers that pass both names themselves are covered. Caller wins if set."""
    if requested is not None:
        return bool(requested)
    if not EMBEDDING_MODULES <= _embedding_leaves(modules_to_save):
        return False
    return _model_ties_embeddings(model)


def _embedding_name_is_unambiguous(model, name):
    """Whether `name` and its bare leaf select the same single module. A composite model can hold two embed_tokens, and PEFT suffix-matches, so the bare name would wrap both; rewriting is only safe when exactly one module matches."""
    leaf = _embedding_leaf(name)
    if leaf is None:
        return False
    named_modules = getattr(model, "named_modules", None)
    if named_modules is None:
        return True
    found = 0
    for module_name, _ in named_modules():
        if module_name == leaf or module_name.endswith("." + leaf):
            found += 1
            if found > 1:
                return False
    return found == 1


def _effective_weight_tying(model, modules_to_save, requested):
    """Whether PEFT will really retie, not just whether it was asked to. Tying rebuilds the output from the INPUT embedding's wrapper, so that one must be saved: peft 0.18 raises AttributeError otherwise, later versions tie nothing. An untied model has no counterpart to rebuild either."""
    if not _resolve_ensure_weight_tying(model, modules_to_save, requested):
        return False
    if not _model_ties_embeddings(model):
        return False
    return "embed_tokens" in _embedding_leaves(modules_to_save)


def _peft_targets(target_modules, name):
    if isinstance(target_modules, str):
        return target_modules != "all-linear" and re.fullmatch(target_modules, name) is not None
    return any(name == t or name.endswith("." + t) for t in target_modules or ())


ADDED_ROWS_KEY = "unsloth_gguf_added_rows"


def saved_tokenizer(model):
    module = model
    for _ in range(8):
        if module is None:
            return None
        tokenizer = getattr(module, "__dict__", {}).get("_saved_temp_tokenizer")
        if tokenizer is not None:
            inner = getattr(tokenizer, "tokenizer", None)
            return inner if hasattr(inner, "init_kwargs") else tokenizer
        module = getattr(module, "__dict__", {}).get("_modules", {}).get("model")
    return None


def track_added_rows(model):
    if isinstance(model, torch.nn.Module) and "_unsloth_added_rows" not in model.__dict__:
        model._unsloth_added_rows = []


def record_added_rows(peft_model, trainable_token_indices):
    get_base = getattr(peft_model, "get_base_model", None)
    base = get_base() if callable(get_base) else peft_model
    history = getattr(base, "__dict__", {}).get("_unsloth_added_rows")
    if history is None:
        return
    init_kwargs = getattr(saved_tokenizer(base), "init_kwargs", None)
    if not isinstance(init_kwargs, dict):
        return
    if history and trainable_token_indices:
        init_kwargs[ADDED_ROWS_KEY] = [list(entry) for entry in history]
    else:
        init_kwargs.pop(ADDED_ROWS_KEY, None)


def _cover_untied_new_token_rows(
    model,
    trainable_token_indices,
    modules_to_save = None,
    target_modules = None,
):
    if isinstance(trainable_token_indices, dict):
        return trainable_token_indices
    input_embeddings = model.get_input_embeddings()
    output_embeddings = model.get_output_embeddings()
    if (
        output_embeddings is None
        or getattr(output_embeddings, "weight", None) is input_embeddings.weight
    ):
        return trainable_token_indices
    names = {id(m): n for n, m in model.named_modules()}
    input_name, output_name = names.get(id(input_embeddings)), names.get(id(output_embeddings))
    if input_name is None or output_name is None:
        return trainable_token_indices
    full = [modules_to_save] if isinstance(modules_to_save, str) else list(modules_to_save or ())
    # A LoRA head cannot also take a TrainableTokensWrapper in PEFT.
    if (
        output_name in full
        or _embedding_leaf(output_name) in _embedding_leaves(full)
        or _peft_targets(target_modules, output_name)
    ):
        return trainable_token_indices
    print(
        f"Unsloth: You added new tokens, so `{output_name}` also trains the rows in `trainable_token_indices`."
    )
    return {input_name: trainable_token_indices, output_name: trainable_token_indices}


def _drop_tied_output_module(model, modules_to_save, ensure_weight_tying):
    """Keep the input embedding and leave the tied output for PEFT to reconstruct: peft 0.18 ties only `tied_weight_keys - modules_to_save`, so naming both there ties nothing and trains two diverging copies, on 0.18.1 and 0.20.0 alike. Gated on the model, not the flag, since `ensure_weight_tying` can be passed explicitly on an untied model where PEFT has no counterpart to rebuild and dropping lm_head would leave the head the caller asked to train frozen."""
    if (
        not ensure_weight_tying
        or not _model_ties_embeddings(model)
        or not EMBEDDING_MODULES <= _embedding_leaves(modules_to_save)
    ):
        return modules_to_save
    # Bare leaf, not the caller's spelling: peft 0.18 ties tied_weight_keys minus whole modules_to_save entries, so a qualified model.embed_tokens matches nothing and no output module is reconstructed, leaving the head frozen. PEFT resolves bare names by suffix.
    kept = [x for x in modules_to_save if _embedding_leaf(x) != "lm_head"]
    normalized = []
    for entry in kept:
        leaf = _embedding_leaf(entry)
        if leaf is None or entry == leaf:
            normalized.append(entry)
        elif _embedding_name_is_unambiguous(model, entry):
            normalized.append(leaf)
        else:
            # Rewriting would widen the scope to another subtree's embedding, so keep both entries: two copies beats a silently frozen head.
            return modules_to_save
    return normalized


def _raise_if_fast_inference_modules_to_save(model, modules_to_save):
    """Reject trainable saved modules that vLLM cannot keep synchronized."""
    if getattr(model, "vllm_engine", None) is None or not modules_to_save:
        return
    raise NotImplementedError(
        "Unsloth: Currently fast inference does not work with training "
        f"{', '.join(modules_to_save)}."
    )


def _select_moe_detection_targets(
    original_target_modules,
    scoped_target_modules,
    finetune_mlp_modules = True,
    finetune_language_layers = True,
    auto_regex = False,
):
    """Pick what get_moe_target_parameters keys expert detection on. Prefer the caller's ORIGINAL leaf list over the scoped regex (get_peft_regex's ``mlp|feed_forward|ffn|dense`` block would push an attention-only request into the experts), but only while MLP and language are both in scope. *auto_regex*: a get_peft_regex regex with either scoped OFF is not read either: its ``experts`` lookahead and shared-expert gate/up/down leaves read as an MLP request."""
    if original_target_modules is not None and finetune_mlp_modules and finetune_language_layers:
        return original_target_modules
    if auto_regex and not (finetune_mlp_modules and finetune_language_layers):
        return None
    return scoped_target_modules


def make_fast_generate_wrapper(original_generate):
    """Wrap model.generate to catch incorrect vLLM-style usage when fast_inference=False."""

    @functools.wraps(original_generate)
    def _fast_generate_wrapper(*args, **kwargs):
        def _has_sampling_params(a):
            return type(a).__name__ == "SamplingParams" or (
                isinstance(a, (list, tuple))
                and any(type(i).__name__ == "SamplingParams" for i in a)
            )

        def _is_vllm_prompt(a):
            # A str prompt, a vLLM prompt dict (prompt / prompt_token_ids / prompt_embeds / multi_modal_data), or a list or tuple of those.
            head = a[0] if isinstance(a, (list, tuple)) and len(a) > 0 else a
            return isinstance(head, str) or (
                isinstance(head, dict)
                and any(
                    k in head
                    for k in ("prompt", "prompt_token_ids", "prompt_embeds", "multi_modal_data")
                )
            )

        if "sampling_params" in kwargs or any(_has_sampling_params(a) for a in args):
            raise ValueError(
                "Unsloth: `sampling_params` is only supported when `fast_inference=True` (vLLM). "
                "Since `fast_inference=False`, use HuggingFace generate arguments instead:\n"
                "  model.fast_generate(**tokens.to('cuda'), max_new_tokens=64, temperature=1.0, top_p=0.95)"
            )

        if "lora_request" in kwargs:
            raise ValueError(
                "Unsloth: `lora_request` is only supported when `fast_inference=True` (vLLM). "
                "Since `fast_inference=False`, LoRA weights are already merged into the model."
            )

        # A vLLM-style prompt only works under vLLM, so tokenize first when fast_inference=False. A positional arg may be HF token ids, so check conservatively. The prompts / prompt_token_ids / prompt_embeds keywords are vLLM-only names HF generate rejects, hence a membership test.
        vllm_prompt_kwarg = any(
            k in kwargs for k in ("prompts", "prompt_token_ids", "prompt_embeds")
        )
        if (len(args) > 0 and _is_vllm_prompt(args[0])) or vllm_prompt_kwarg:
            raise ValueError(
                "Unsloth: Passing vLLM-style prompts to `fast_generate` is only supported when "
                "`fast_inference=True` (vLLM). Since `fast_inference=False`, tokenize first:\n\n"
                "  inputs = tokenizer.apply_chat_template(\n"
                '      [{"role": "user", "content": "Your prompt here"}],\n'
                "      tokenize=True, add_generation_prompt=True,\n"
                '      return_tensors="pt", return_dict=True,\n'
                "  )\n"
                "  output = model.fast_generate(**inputs.to('cuda'), max_new_tokens=64, temperature=1.0)"
            )

        return original_generate(*args, **kwargs)

    return _fast_generate_wrapper


# llm_int8_skip_modules was ignored for VLMs with dynamic quantization: those checkpoints spell skip paths "language_model.model.layers.*" while the live tree has "model.language_model.layers.*", so should_convert_module missed them and 16-bit modules were wrapped in Linear4bit with no quant_state. Expand both into all aliases first (#4208).
import transformers.quantizers.quantizers_utils as _quantizers_utils

if (
    hasattr(_quantizers_utils, "should_convert_module")
    and getattr(_quantizers_utils.should_convert_module, "__name__", "")
    != "patched_should_convert_module"
):
    _original_should_convert_module = _quantizers_utils.should_convert_module

    def _get_full_name_aliases(full_name):
        aliases = {full_name}
        if not isinstance(full_name, str):
            return aliases

        if full_name.startswith("model.language_model."):
            aliases.add(full_name[len("model.") :])
        if "language_model.model." in full_name:
            aliases.add(full_name.replace("language_model.model.", "language_model."))
        if full_name.startswith("model.language_model.model."):
            aliases.add(
                full_name[len("model.") :].replace("language_model.model.", "language_model.")
            )
        return aliases

    def _get_pattern_aliases(pattern):
        aliases = {pattern}
        if not isinstance(pattern, str):
            return aliases

        if "language_model.model." in pattern:
            aliases.add(pattern.replace("language_model.model.", "language_model."))
        return aliases

    def _expand_patterns(patterns):
        expanded = set()
        for pattern in patterns:
            expanded.update(_get_pattern_aliases(pattern))
        return expanded

    def patched_should_convert_module(full_name, patterns = None):
        if patterns is None:
            return _original_should_convert_module(full_name, patterns)

        expanded_patterns = _expand_patterns(patterns)
        return all(
            _original_should_convert_module(candidate, expanded_patterns)
            for candidate in _get_full_name_aliases(full_name)
        )

    patched_should_convert_module._original_should_convert_module = _original_should_convert_module
    _quantizers_utils.should_convert_module = patched_should_convert_module

    try:
        import transformers.integrations.bitsandbytes
        transformers.integrations.bitsandbytes.should_convert_module = patched_should_convert_module
    except Exception:
        pass


try:
    patch_flex_attention_kernel_options()
except Exception:
    pass


@functools.lru_cache(maxsize = 1)
def _gradient_checkpointing_layer_class():
    try:
        from transformers.modeling_layers import GradientCheckpointingLayer
    except ImportError:
        return None
    return GradientCheckpointingLayer


@functools.lru_cache(maxsize = None)
def _forward_reads_checkpoint_function(cls):
    try:
        return "_gradient_checkpointing_func" in inspect.getsource(cls.forward)
    except Exception:
        return True  # cannot read it: assume it does, as _forward_calls_checkpointing does


def _calls_checkpoint_function(module):
    """Calls `self._gradient_checkpointing_func` when its flag is on (also older / remote-code backbones)."""
    layer_class = _gradient_checkpointing_layer_class()
    if layer_class is not None and isinstance(module, layer_class):
        return True
    return hasattr(module, "gradient_checkpointing") and _forward_reads_checkpoint_function(
        type(module)
    )


def _is_unarmed(module):
    return (
        _calls_checkpoint_function(module)
        and getattr(module, "_gradient_checkpointing_func", None) is None
    )


def resolve_training_gradient_checkpointing(
    model,
    use_gradient_checkpointing,
    modules = None,
):
    """`None` keeps the mode chosen at load / get_peft_model instead of forcing it on."""
    if use_gradient_checkpointing is not None:
        return use_gradient_checkpointing
    if hasattr(model, "_unsloth_gradient_checkpointing"):
        return model._unsloth_gradient_checkpointing
    # Nothing recorded (no adapter, full finetuning): loading's choice is whether it armed the layers.
    modules = model.modules() if modules is None else modules
    checkpointing = [m for m in modules if _calls_checkpoint_function(m)]
    if checkpointing:
        return any(not _is_unarmed(m) for m in checkpointing)
    return True


def arm_gradient_checkpointing(model, modules = None):
    """Install the checkpoint function a load with checkpointing off never gave the layers."""
    if not any(_is_unarmed(m) for m in (model.modules() if modules is None else modules)):
        return False
    # Outer model, not get_base_model(): Gemma 3N / 4 and DeepSeek-V4.1 install their override there.
    try:
        model.gradient_checkpointing_enable()
    except Exception as e:
        logger.warning(
            f"Unsloth: could not turn on gradient checkpointing ({e}); training without it."
        )
        return False
    # As the load path does: a layer handed a cache skips checkpointing (_checkpointed_layer_forward).
    try:
        from unsloth_zoo.training_utils import disable_use_cache
    except ImportError:
        return True
    disable_use_cache(model)
    return True


def set_module_gradient_checkpointing(module, value):
    """Never turn on a module without its checkpoint function: its next training forward would raise."""
    if value and _is_unarmed(module):
        module.gradient_checkpointing = False
        return False
    module.gradient_checkpointing = value
    return True


@functools.lru_cache(maxsize = None)
def _mode_switch_class_info(cls):
    """(train, eval, gc, setattr, walk) for switch_training_mode, per class.

    train: True when train() and the child traversal are nn.Module's, "kernels" for PreTrainedModel.train
    (adds a kernel re-cast only under `use_kernels`), False otherwise. eval: eval() is nn.Module's or
    PreTrainedModel's. gc: the class has gradient_checkpointing, None for classes with their own
    __getattr__ / __getattribute__ (PEFT wrappers delegate it). setattr: `training` is a plain instance
    attribute. walk: modules() / parameters() enumerate the registered tree, as the raw _modules walk does.
    """
    try:
        from transformers import PreTrainedModel
        pretrained = (PreTrainedModel.train, PreTrainedModel.eval)
    except Exception:
        pretrained = (None, None)
    module = torch.nn.Module
    children = cls.children is module.children and cls.named_children is module.named_children
    if not children:
        train = False
    elif cls.train is module.train:
        train = True
    else:
        train = "kernels" if cls.train is pretrained[0] else False
    plain_eval = cls.eval is module.eval or cls.eval is pretrained[1]
    plain_lookup = (
        cls.__getattr__ is module.__getattr__ and cls.__getattribute__ is module.__getattribute__
    )
    gc = hasattr(cls, "gradient_checkpointing") if plain_lookup else None
    descriptor = inspect.getattr_static(cls, "training", None)
    plain_setattr = cls.__setattr__ is module.__setattr__ and not hasattr(
        type(descriptor), "__set__"
    )
    plain_walk = all(
        getattr(cls, name) is getattr(module, name)
        for name in ("modules", "named_modules", "parameters", "named_parameters", "_named_members")
    )
    return train, plain_eval, gc, plain_setattr, plain_walk


def _has_gradient_checkpointing(module, on_class):
    # hasattr() for a plain nn.Module, without its slow AttributeError path.
    if on_class is None:
        return hasattr(module, "gradient_checkpointing")
    return (
        on_class
        or "gradient_checkpointing" in module.__dict__
        or "gradient_checkpointing" in module._parameters
        or "gradient_checkpointing" in module._buffers
        or "gradient_checkpointing" in module._modules
    )


def switch_training_mode(
    model,
    training,
    defer = False,
):
    """for_inference / for_training's model.train() / eval() plus their gradient_checkpointing and
    `_fast_lora` scans (every GRPO step) in one walk; returns the modules with a gradient_checkpointing flag.

    `training` is written directly only where nn.Module.train would do nothing else; any other train()
    (class or instance override such as the frozen-norm partial, kernels on, own child traversal) runs for
    its subtree, and a differing root or eval() gets model.train() / model.eval(). defer=True returns
    (modules, apply) so for_training can still set the mode last.
    """
    # Decode graphs kept through training (_decode_graphs.keep_for_training) read the LoRA decode casts.
    drop_casts = training and not getattr(model, "__dict__", {}).get(
        "_unsloth_decode_keep_casts", False
    )
    if not isinstance(model, torch.nn.Module):
        if drop_casts:
            for param in model.parameters():
                if hasattr(param, "_fast_lora"):
                    del param._fast_lora
        checkpointing = [m for m in model.modules() if hasattr(m, "gradient_checkpointing")]
        apply = model.train if training else model.eval
        if defer:
            return checkpointing, apply
        apply()
        return checkpointing
    # Mode writes in nn.Module.train's preorder, shared modules once per path, so custom train() calls run
    # where the recursion would run them. The gc / _fast_lora scan sees each module once, as modules() does.
    ops, checkpointing = [], []
    seen = set()
    plain_walk = True
    stack = [(model, False)]
    while stack:
        module, covered = stack.pop()
        if module is None:
            continue
        train, plain_eval, gc, plain_setattr, walk = _mode_switch_class_info(type(module))
        plain_walk = plain_walk and walk
        if not covered:
            if (
                train is False
                or "train" in module.__dict__
                or (train == "kernels" and getattr(module, "use_kernels", False))
                or (
                    module is model
                    and not training
                    and (not plain_eval or "eval" in module.__dict__)
                )
            ):
                ops.append((module, None))
                covered = True
            else:
                ops.append((module, plain_setattr))
        if id(module) in seen:
            if covered or len(ops) > 64 * len(seen):  # nothing left to record, or a cycle
                continue
        else:
            seen.add(id(module))
            if _has_gradient_checkpointing(module, gc):
                checkpointing.append(module)
            if drop_casts:
                for param in module._parameters.values():
                    if param is not None and "_fast_lora" in param.__dict__:
                        del param._fast_lora
        if module._modules:
            children = [child for child in module._modules.values() if child is not None]
            if len(children) > 1:
                # named_children() yields a module registered under two names once per parent.
                children = list({id(child): child for child in children}.values())
                children.reverse()
            stack.extend([(child, covered) for child in children])
    if not plain_walk:
        # Some class enumerates modules / parameters its own way: scan as the old code did.
        checkpointing = [m for m in model.modules() if hasattr(m, "gradient_checkpointing")]
        if drop_casts:
            for param in model.parameters():
                if hasattr(param, "_fast_lora"):
                    del param._fast_lora

    def apply():
        if (ops and ops[0][0] is model and ops[0][1] is None) or len(ops) > 64 * len(seen):
            model.train() if training else model.eval()
            return
        for module, plain_setattr in ops:
            if plain_setattr is None:
                module.train(training)
            # nn.Module.__setattr__ only routes Parameters / Modules / buffers; a bool lands in __dict__.
            elif plain_setattr:
                module.__dict__["training"] = training
            else:
                module.training = training

    if defer:
        return checkpointing, apply
    apply()
    return checkpointing
