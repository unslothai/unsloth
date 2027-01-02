# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

__all__ = [
    "PatchFastRL",
    "vLLMSamplingParams",
]

import ast
import torch
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union
import copy
import copyreg
import types
import functools
import importlib
import importlib.util
import collections
import contextvars
import inspect
import math
import os
import re
import shutil
import sys
import textwrap
import threading
import warnings
import weakref
import contextlib
from contextlib import contextmanager
from unsloth_zoo.compiler import create_new_function
from unsloth_zoo.log import logger
from unsloth_zoo.logging_utils import PatchRLStatistics
from unsloth_zoo.rl_replacements import RL_REPLACEMENTS

try:
    from unsloth_zoo.compiler import _compile_versions_scope
except ImportError:  # unsloth_zoo predates the scope

    def _compile_versions_scope(function):
        return function


from ..device_type import DEVICE_COUNT, DEVICE_TYPE, clean_gpu_cache
from . import _decode_graphs
from ._compute_device import compute_device
from ._method_to_wrap import method_to_wrap
from ._reference_marker import BASE_REFERENCE_MARKER, mark_base_reference, refuse_other_reference
from .rl_replacements import (
    _EXPERIMENTAL_FAST_GENERATE,
    _class_source,
    _unsloth_chat_template_end_of_turn_id,
    _unsloth_forward_returns_hidden_states,
    _unsloth_get_model_config,
    _unsloth_text_configs,
    RL_EXTRA_ARGS,
    RL_FUNCTIONS,
    RL_PRE_ITEMS,
    RL_CONFIG_CHANGES,
    RL_METRICS_CHANGES,
    RL_ADDITIONAL_FUNCTIONS,
)
from ..out_of_memory import out_of_memory_errors

try:
    from unsloth_zoo.device_map_planner import detect_logit_transforms
except Exception:
    detect_logit_transforms = None

torch_compile_options = {
    "epilogue_fusion": True,
    "max_autotune": False,
    "shape_padding": True,
    "trace.enabled": False,
    "triton.cudagraphs": False,
}

# TRL expects GuidedDecodingParams even when vLLM does not provide it.
try:
    import vllm.sampling_params as _unsloth_vllm_sp
    if not hasattr(_unsloth_vllm_sp, "GuidedDecodingParams"):

        class GuidedDecodingParams:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        _unsloth_vllm_sp.GuidedDecodingParams = GuidedDecodingParams
except Exception:
    pass

from trl import __version__ as trl_version_raw
from importlib.metadata import version as importlib_version
from unsloth_zoo.utils import Version

try:
    trl_version = Version(trl_version_raw)
except Exception:
    try:
        trl_version = Version(importlib_version("trl"))
    except Exception:
        trl_version = Version("0.0.0")

try:
    torch_version = Version(torch.__version__.split("+")[0].split("a")[0].split("b")[0])
except Exception:
    torch_version = Version("0.0.0")


def _persistent_tma_matmul_ok():
    # From torch 2.12 a compiled matmul may recompile per token count (pytorch/pytorch#172925).
    try:
        from unsloth_zoo.temporary_patches.common import _persistent_tma_matmul_ok as zoo_gate
    except Exception:
        return tuple(torch_version.release[:2]) < (2, 12)  # 2.12 nightlies count as 2.12
    return bool(zoo_gate())


try:
    from transformers import __version__ as _transformers_version_raw
    transformers_version = Version(_transformers_version_raw)
except Exception:
    transformers_version = Version("0.0.0")

# TrainingArguments falls back to this FSDP version when fsdp_config names none.
_FSDP_DEFAULT_VERSION = 2 if transformers_version >= Version("5.10.0") else 1

_GRPO_VLLM_SYNC_FUNCTIONS = frozenset(
    (
        "_move_model_to_vllm",
        "_sync_fsdp_params_to_vllm",  # TRL < 0.20
        "_sync_fsdp1_params_to_vllm",
        "_sync_fsdp2_params_to_vllm",
    )
)
_ONLINE_DPO_VLLM_SYNC_FUNCTIONS = frozenset(
    (
        "_move_model_to_vllm",
        "_move_model_to_vllm_inner",
        "_sync_fsdp1_params_to_vllm",
        "_sync_fsdp2_params_to_vllm",
    )
)

# Trainers whose vision forward sees the same images several times; KTO, ORPO and CPO pass each once.
_IMAGE_DEDUP_TRAINERS = ("grpo_trainer", "rloo_trainer", "dpo_trainer", "online_dpo_trainer")


def _image_dedup_post(trainer_file):
    """__init__ tail that encodes each distinct image once (UNSLOTH_GRPO_IMAGE_DEDUP=0 disables)."""
    if trainer_file not in _IMAGE_DEDUP_TRAINERS:
        return ""
    models = "getattr(self, 'model', None),"
    if trainer_file != "grpo_trainer":
        models += " getattr(self, 'ref_model', None),"
    return (
        "try:\n"
        "    from unsloth_zoo.vision_dedup import install_image_dedup as _unsloth_install_image_dedup\n"
        "except ImportError:\n"
        "    _unsloth_install_image_dedup = None\n"
        "if _unsloth_install_image_dedup is not None:\n"
        f"    for _unsloth_dedup_model in ({models}):\n"
        "        _unsloth_install_image_dedup(_unsloth_dedup_model)\n"
        "pass\n"
    )


def _strip_vllm_weight_loads(function, source, trainer_file):
    # TRL's own vLLM (colocate or server) needs these lines to receive the trainer weights.
    if trainer_file in ("grpo_trainer", "rloo_trainer") and function in _GRPO_VLLM_SYNC_FUNCTIONS:
        return source
    if trainer_file == "online_dpo_trainer" and function in _ONLINE_DPO_VLLM_SYNC_FUNCTIONS:
        return source
    # Each pattern needs its literal; the line-anchored scans are slow on long sources.
    if "model_executor.driver_worker" in source:
        source = re.sub(
            r"(\n[\s]{4,}).+?model_executor\.driver_worker.+?\n",
            r"\n\1pass\n",
            source,
        )
    if "load_weights(" in source:
        source = re.sub(
            r"(\n[\s]{4,}).+?load_weights\(.+?\n",
            r"\n\1pass\n",
            source,
        )
    if ".state_dict()" in source:
        source = re.sub(
            r"\.state_dict\(\)",
            r"",
            source,
        )
    return source


def vLLMSamplingParams(**kwargs):
    from vllm import SamplingParams

    sampling_params = SamplingParams(**kwargs)
    sampling_params._set_kwargs = kwargs
    return sampling_params


def _maybe_prepare_vllm_for_resume(trainer):
    if DEVICE_COUNT < 1:
        return

    llm = getattr(trainer, "llm", None)
    if llm is None:
        llm = getattr(getattr(trainer, "model", None), "vllm_engine", None)
    if llm is None:
        return

    model_config = getattr(
        getattr(getattr(llm, "llm_engine", None), "vllm_config", None),
        "model_config",
        None,
    )
    if not getattr(model_config, "enable_sleep_mode", False):
        return

    try:
        llm.sleep(1)
    except Exception:
        pass

    import gc

    for _ in range(3):
        gc.collect()
        clean_gpu_cache()


def _patch_resume_from_checkpoint_memory(trainer_class):
    original_train = method_to_wrap(trainer_class, "train")
    if original_train is None:
        return
    if getattr(original_train, "_unsloth_resume_guard", False):
        return

    def _unsloth_train_with_resume_guard(self, *args, **kwargs):
        resume_from_checkpoint = kwargs.get("resume_from_checkpoint", None)
        if resume_from_checkpoint is None:
            resume_from_checkpoint = kwargs.get("model_path", None)
        if resume_from_checkpoint is None and len(args) != 0:
            resume_from_checkpoint = args[0]

        if resume_from_checkpoint:
            _maybe_prepare_vllm_for_resume(self)
        return original_train(self, *args, **kwargs)

    _unsloth_train_with_resume_guard._unsloth_resume_guard = True
    trainer_class.train = _unsloth_train_with_resume_guard


def _generate_accepts_use_model_defaults():
    try:
        from transformers.generation.utils import GenerationMixin
        return "use_model_defaults" in inspect.signature(GenerationMixin.generate).parameters
    except Exception:
        return False


def _ban_rows_without_token(model, generation_config):
    config = getattr(model, "config", None)
    config = getattr(config, "get_text_config", lambda: config)()
    padded = getattr(config, "unsloth_vocab_pad_ids", None)
    if not padded:
        return generation_config
    generation_config = copy.copy(generation_config)
    banned = generation_config.suppress_tokens or ()
    generation_config.suppress_tokens = list(dict.fromkeys([*banned, *padded]))
    return generation_config


def _caller_sampling_only(model, kwargs):
    # transformers 4.50-4.x refills TRL's default-valued fields from the model, skewing rollout logprobs.
    generation_config = kwargs.get("generation_config", None)
    if generation_config is None or "use_model_defaults" in kwargs:
        return kwargs
    if getattr(generation_config, "suppress_tokens", None) is not None:
        generation_config = _ban_rows_without_token(model, generation_config)
        if generation_config is not kwargs["generation_config"]:
            kwargs = {**kwargs, "generation_config": generation_config}
    model_config = getattr(model, "generation_config", None)
    if not _generate_accepts_use_model_defaults():
        # The value at which each field does nothing.
        neutral = {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "typical_p": 1.0}
        neutral.update(epsilon_cutoff = 0.0, eta_cutoff = 0.0)
        neutral.update(repetition_penalty = 1.0, no_repeat_ngram_size = 0)
        defaults = getattr(model_config, "_get_default_generation_params", dict)()
        refilled = {}
        for key, off in neutral.items():
            if getattr(generation_config, key, None) is None:
                value = getattr(model_config, key, None)
                if (defaults.get(key) if value is None else value) not in (None, off):
                    refilled[key] = off
        if not refilled:
            return kwargs
        generation_config = copy.deepcopy(generation_config)
        for key, off in refilled.items():
            setattr(generation_config, key, off)
        return {**kwargs, "generation_config": generation_config}
    generation_config = copy.deepcopy(generation_config)
    for key in (
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "decoder_start_token_id",
        "suppress_tokens",
        "bad_words_ids",
    ):
        if getattr(generation_config, key, None) is None:
            setattr(generation_config, key, getattr(model_config, key, None))
    return {**kwargs, "generation_config": generation_config, "use_model_defaults": False}


def _loss_only_eval_keeps_nothing(trainer, prediction_loss_only) -> bool:
    args = getattr(trainer, "args", None)
    if args is None:
        return False
    if prediction_loss_only is None:
        prediction_loss_only = getattr(args, "prediction_loss_only", False)
    if not prediction_loss_only or getattr(args, "batch_eval_metrics", False):
        return False
    return "inputs" not in (getattr(args, "include_for_metrics", None) or ())


def _patch_loss_only_eval_flush(trainer_class) -> None:
    """Skip the eval_accumulation_steps empty_cache() flush for loss-only eval (nothing to offload)."""
    original = method_to_wrap(trainer_class, "evaluation_loop")
    if original is None or getattr(original, "_unsloth_loss_only_no_flush", False):
        return
    try:
        parameters = inspect.signature(original).parameters
    except (TypeError, ValueError):
        return
    if "prediction_loss_only" not in parameters:
        return
    names = list(parameters)

    @functools.wraps(original)
    def evaluation_loop(self, *args, **kwargs):
        if "prediction_loss_only" in kwargs:
            prediction_loss_only = kwargs["prediction_loss_only"]
        else:
            index = names.index("prediction_loss_only") - 1
            prediction_loss_only = args[index] if len(args) > index else None
        train_args = getattr(self, "args", None)
        saved = getattr(train_args, "eval_accumulation_steps", None)
        if (
            saved is None
            or os.environ.get("UNSLOTH_EVAL_EMPTY_CACHE", "0") == "1"
            or not _loss_only_eval_keeps_nothing(self, prediction_loss_only)
        ):
            return original(self, *args, **kwargs)
        train_args.eval_accumulation_steps = None
        try:
            return original(self, *args, **kwargs)
        finally:
            train_args.eval_accumulation_steps = saved

    evaluation_loop._unsloth_loss_only_no_flush = True
    trainer_class.evaluation_loop = evaluation_loop


def PatchRL(FastLanguageModel):
    try:
        from trl.models.utils import unwrap_model_for_generation
    except ImportError:
        try:
            from trl.models import unwrap_model_for_generation
        except ImportError:
            from contextlib import contextmanager as _cm

            @_cm
            def unwrap_model_for_generation(
                model,
                accelerator,
                gather_deepspeed3_params = True,
            ):
                unwrapped_model = accelerator.unwrap_model(model)
                from unsloth.models._gc_config_default import (
                    is_activation_checkpointing as _is_activation_checkpointing,
                )

                is_gc = _is_activation_checkpointing(unwrapped_model)
                if is_gc:
                    unwrapped_model.gradient_checkpointing_disable()
                if (
                    getattr(accelerator, "state", None) is not None
                    and getattr(accelerator.state, "deepspeed_plugin", None) is not None
                    and accelerator.state.deepspeed_plugin.zero_stage == 3
                ):
                    if not gather_deepspeed3_params:
                        yield accelerator.unwrap_model(model)
                    else:
                        import deepspeed
                        with deepspeed.zero.GatheredParameters(model.parameters()):
                            yield accelerator.unwrap_model(model)
                else:
                    yield unwrapped_model
                if is_gc:
                    unwrapped_model.gradient_checkpointing_enable()

    from contextlib import contextmanager

    @contextmanager
    def unsloth_unwrap_model_for_generation(model, *args, **kwargs):
        from unsloth.models._utils import (
            padding_sides,
            put_back_padding_sides,
            without_training_wrappers,
        )

        # The evaluation of a Trainer switches the bare model to eval, its wrapper stays in training.
        bare = without_training_wrappers(model)
        was_training = getattr(bare, "training", None)
        wrapper_was_training = getattr(model, "training", None)
        sides = padding_sides(bare) if was_training is False else []
        # Snapshot before TRL's unwrap turns checkpointing off; keep the mode, not a bool, to restore it.
        use_gradient_checkpointing = next(
            (
                v
                for v in (getattr(m, "gradient_checkpointing", False) for m in model.modules())
                if v
            ),
            False,
        )
        with unwrap_model_for_generation(model, *args, **kwargs) as unwrapped_model:
            from unsloth.models.gguf_packed import keep_gguf_int8_codes

            from unsloth.models.float8_training import park_fp8_lora_for_rollout

            # The for_training() below re-attaches the int8 / fp8 LoRA bases this detaches.
            with keep_gguf_int8_codes(), park_fp8_lora_for_rollout():
                FastLanguageModel.for_inference(model)

            # PPO's PolicyAndValueWrapper has no generate(); TRL generates through its .policy.
            generating_model = unwrapped_model
            if not hasattr(generating_model, "generate"):
                generating_model = getattr(unwrapped_model, "policy", unwrapped_model)

            # The clone is required because inference_mode is forced here.
            original_generate = generating_model.generate

            def generate_with_clone(*args, **kwargs):
                kwargs = _caller_sampling_only(generating_model, kwargs)
                # CUDA-graph decode defaults on for RL rollouts (UNSLOTH_DECODE_CUDA_GRAPHS=0 opts out).
                with _decode_graphs.rl_generation(), keep_gguf_int8_codes():
                    out = original_generate(*args, **kwargs)
                if isinstance(out, torch.Tensor):
                    return out.clone()
                return out

            generate_with_clone._unsloth_caller_sampling_only = True
            generating_model.generate = generate_with_clone

            # Continuous batching reads only the config it is given, never the model's own.
            original_generate_batch = getattr(generating_model, "generate_batch", None)

            def generate_batch_with_bans(*args, **kwargs):
                if kwargs.get("generation_config", None) is not None:
                    kwargs["generation_config"] = _ban_rows_without_token(
                        generating_model, kwargs["generation_config"]
                    )
                return original_generate_batch(*args, **kwargs)

            if original_generate_batch is not None:
                generating_model.generate_batch = generate_batch_with_bans

            try:
                yield unwrapped_model
            finally:
                generating_model.generate = original_generate
                if original_generate_batch is not None:
                    generating_model.generate_batch = original_generate_batch
                # Free the decode graphs and their KV cache for the backward pass, unless they fit beside it.
                _decode_graphs.release_for_training(model)
                FastLanguageModel.for_training(
                    model,
                    use_gradient_checkpointing = use_gradient_checkpointing,
                )
                # TRL's RLOO keys its rollout buffer on model.training, so restore eval after for_training().
                if was_training is False:
                    (bare if wrapper_was_training else model).eval()
                    put_back_padding_sides(sides)

    from transformers import Trainer
    from transformers.trainer_pt_utils import nested_detach

    @torch.no_grad()
    def unsloth_prediction_step(
        self,
        model,
        inputs,
        prediction_loss_only,
        ignore_keys = None,
    ):
        has_labels = (
            False
            if len(self.label_names) == 0
            else all(inputs.get(k) is not None for k in self.label_names)
        )
        # CLIP-like models may return a loss without labels when forward defaults return_loss to True.
        return_loss = inputs.get("return_loss", None)
        if return_loss is None:
            return_loss = self.can_return_loss
        loss_without_labels = True if len(self.label_names) == 0 and return_loss else False

        from unsloth.models._gc_train_scope import drop_whole_weights

        drop_whole_weights(self)
        inputs = self._prepare_inputs(inputs)
        # With a cache, transformers drops its packed-sequence mask and packed rows attend across (#3470).
        if "packed_seq_lengths" in inputs and "use_cache" not in inputs:
            from unsloth.models._utils import _forward_takes_use_cache
            if _forward_takes_use_cache(model):
                inputs = {**inputs, "use_cache": False}
        if ignore_keys is None:
            if hasattr(self.model, "config"):
                # transformers 5 names the KV cache "cache".
                ignore_keys = getattr(
                    self.model.config,
                    "keys_to_ignore_at_inference",
                    ["past_key_values", "cache"],
                )
            else:
                ignore_keys = []

        # labels may be popped when computing the loss (label smoothing), so grab them first.
        if has_labels or loss_without_labels:
            labels = nested_detach(tuple(inputs.get(name) for name in self.label_names))
            if len(labels) == 1:
                labels = labels[0]
        else:
            labels = None

        # Force logits only when they are kept, so a loss-only eval stays on the fused CE path (#1801).
        _old_return_logits = os.environ.get("UNSLOTH_RETURN_LOGITS", "0")
        if not prediction_loss_only:
            os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
        try:
            with torch.no_grad():
                if has_labels or loss_without_labels:
                    with self.compute_loss_context_manager():
                        from unsloth.models._utils import (
                            eval_count_batch,
                            eval_rows_kept,
                            score_kept_eval_rows,
                        )

                        kept = eval_rows_kept(self)
                        if kept is not None:
                            inputs = score_kept_eval_rows(inputs, *kept, self)
                        try:
                            num_items_in_batch = self._get_num_items_in_batch(
                                [eval_count_batch(self, inputs)], self.args.device
                            )
                        except (AttributeError, TypeError):
                            num_items_in_batch = None
                        loss, outputs = self.compute_loss(
                            model,
                            inputs,
                            return_outputs = True,
                            num_items_in_batch = num_items_in_batch,
                        )
                    loss = loss.mean().detach()
                    if kept is not None and num_items_in_batch is not None:
                        # Each rank holds its part of the batch's token mean, and evaluate() drops the ranks past the
                        # end of the dataset: give all of them the whole mean.
                        loss = loss if kept[0] else torch.zeros_like(loss)
                        loss = self.accelerator.gather(loss.reshape(1)).mean()

                    if isinstance(outputs, dict):
                        logits = tuple(
                            v for k, v in outputs.items() if k not in ignore_keys + ["loss"]
                        )
                    else:
                        logits = outputs[1:]
                else:
                    loss = None
                    with self.compute_loss_context_manager():
                        if "prompt" in inputs:
                            inputs = self.processing_class(
                                inputs["prompt"],
                                padding = True,
                                truncation = True,
                                return_tensors = "pt",
                            ).to(model.device)
                        outputs = model(**inputs)
                    if isinstance(outputs, dict):
                        logits = tuple(v for k, v in outputs.items() if k not in ignore_keys)
                    else:
                        logits = outputs
                    # transformers 5 has no past_index.
                    if getattr(self.args, "past_index", -1) >= 0:
                        self._past = outputs[self.args.past_index - 1]
        finally:
            # A raising eval must not leave UNSLOTH_RETURN_LOGITS=1 on, which blocks packing and padding-free
            os.environ["UNSLOTH_RETURN_LOGITS"] = _old_return_logits
        if prediction_loss_only:
            return (loss, None, None)

        logits = nested_detach(logits)
        if len(logits) == 1:
            logits = logits[0]

        return (loss, logits, labels)

    import trl.trainer

    trainers = dir(trl.trainer)
    trainers = [x for x in trainers if x.endswith("_trainer")]
    unwrap = "unwrap_model_for_generation"
    for trainer in trainers:
        try:
            current_trainer = getattr(trl.trainer, trainer)
        except:
            continue
        if hasattr(current_trainer, unwrap):
            try:
                setattr(current_trainer, unwrap, unsloth_unwrap_model_for_generation)
            except:
                continue

    @contextmanager
    def unsloth_unwrap_model_for_generation_experimental(model, *args, **kwargs):
        # An eval-mode model (GKD's frozen teacher) keeps TRL's context: Unsloth's exits into for_training().
        context = (
            unsloth_unwrap_model_for_generation if model.training else unwrap_model_for_generation
        )
        with context(model, *args, **kwargs) as unwrapped_model:
            yield unwrapped_model

    # Fast rollouts for trl.experimental; UNSLOTH_RL_EXPERIMENTAL_FAST_GENERATE=0 at import leaves only PPO's
    for name, experimental_module in _import_trl_experimental_trainers().items():
        if (_EXPERIMENTAL_FAST_GENERATE or name == "ppo") and hasattr(experimental_module, unwrap):
            wrapper = (
                unsloth_unwrap_model_for_generation
                if name == "ppo"
                else unsloth_unwrap_model_for_generation_experimental
            )
            try:
                setattr(experimental_module, unwrap, wrapper)
            except Exception:
                continue
    Trainer.prediction_step = unsloth_prediction_step
    _patch_loss_only_eval_flush(Trainer)


grpo_selective_log_softmax = RL_REPLACEMENTS["grpo_selective_log_softmax"]
selective_log_softmax = RL_REPLACEMENTS["selective_log_softmax"]
calculate_pad_tokens_in_prompt = RL_REPLACEMENTS["calculate_pad_tokens_in_prompt"]
create_completion_attention_mask = RL_REPLACEMENTS["create_completion_attention_mask"]
left_pack_padding = RL_REPLACEMENTS["left_pack_padding"]
align_logprobs_with_mask = RL_REPLACEMENTS["align_logprobs_with_mask"]
align_completion_tool_mask = RL_REPLACEMENTS.get("align_completion_tool_mask")
if align_completion_tool_mask is None:

    def align_completion_tool_mask(
        tool_mask: torch.Tensor, completion_mask: torch.Tensor
    ) -> torch.Tensor:
        if tool_mask is None:
            return completion_mask
        raise RuntimeError(
            "env_mask/tool_mask GRPO requires an unsloth_zoo build whose "
            "grpo_accumulated_loss handles tool_mask. Please upgrade "
            "unsloth_zoo."
        )


autotune_batch_and_chunks = RL_REPLACEMENTS["grpo_autotune_batch_and_chunks"]
sanitize_logprob = RL_REPLACEMENTS["sanitize_logprob"]

RLTrainer_replacement = '''
import os
import math
import logging
from typing import *
from dataclasses import dataclass, field
from packaging.version import Version
import torch
import numpy as np
from contextlib import nullcontext
from torch.nn import functional as F
import inspect
from transformers import DataCollatorForSeq2Seq, DataCollatorForLanguageModeling as TransformersDataCollatorForLanguageModeling
from transformers.training_args import ParallelMode
from unsloth._optimizer_groups import _KW_ONLY
from unsloth_zoo.device_type import DEVICE_TYPE, DEVICE_TYPE_TORCH, device_synchronize

# Wrap trainer with padding to right and enable training mode
import functools
from types import MethodType
try:
    from unsloth_zoo.gradient_checkpointing import reset_unsloth_gradient_checkpointing_buffers
except:
    def reset_unsloth_gradient_checkpointing_buffers(): pass
# Canonical reset lives in unsloth.models._utils so the SFT auto-packing wrapper and the plain
# Trainer loop can import the same helper; fall back to a no-op only if it can't be imported.
try:
    from unsloth.models._utils import _unsloth_reset_stray_compile_cache
except Exception:
    def _unsloth_reset_stray_compile_cache(self): pass
try:
    from unsloth.models._utils import _inside_training_step
except Exception:
    def _inside_training_step(): return False
try:
    from unsloth.models.loader_utils import _release_traceback_locals as _unsloth_release_traceback_locals
except Exception:
    def _unsloth_release_traceback_locals(error): pass
try:
    from unsloth.out_of_memory import is_out_of_memory as _unsloth_is_out_of_memory
except Exception:
    def _unsloth_is_out_of_memory(error): return isinstance(error, torch.OutOfMemoryError)
try:
    from unsloth.models._utils import _unsloth_dataset_column_names
except Exception:
    def _unsloth_dataset_column_names(dataset): return dataset.column_names
try:
    from unsloth.models._utils import _unsloth_tp_skip_ref_adapter
except Exception:
    def _unsloth_tp_skip_ref_adapter(model, trainer = None): return False
# Drops/renames config arguments the installed TRL no longer accepts, so a
# script pinned to an older TRL keeps working after an upgrade. Falls back to
# the historical raw passthrough so this can never break trainer construction.
try:
    from unsloth.models.rl_config_compat import filter_config_init_kwargs as _unsloth_filter_config_init_kwargs
    # A cache file generated here can be imported by an older Unsloth whose filter
    # predates `mirrored_from`, so drop the argument rather than raise TypeError.
    if "mirrored_from" not in inspect.signature(_unsloth_filter_config_init_kwargs).parameters:
        _unsloth_filter_config_init_kwargs_old = _unsloth_filter_config_init_kwargs
        def _unsloth_filter_config_init_kwargs(config_class, kwargs, **kw):
            return _unsloth_filter_config_init_kwargs_old(config_class, kwargs)
except Exception:
    def _unsloth_filter_config_init_kwargs(config_class, kwargs, **kw): return kwargs
def prepare_for_training_mode(f):
    @functools.wraps(f)
    def wrapper(self, *args, **kwargs):
        # Drop any torch.compile graph cache poisoned by a stray pre-train forward.
        try:
            _unsloth_reset_stray_compile_cache(self)
        except Exception as e:
            if type(e).__name__ == "UnsupportedBf16PlacementError":
                raise
        # Finish the previous W&B run if this is a subsequent train() call.
        # We do this at the START of train() (not the end) so that
        # evaluate() / log() still work after train() completes.
        # HF's WandbCallback.setup() will call wandb.init() for the new run.
        # See: https://github.com/unslothai/unsloth/issues/3954
        if getattr(self, '_unsloth_training_completed', False):
            try:
                import wandb
                if wandb.run is not None:
                    wandb.finish()
                    # Reset HF's WandbCallback so it calls wandb.init() for the new run
                    for cb in self.callback_handler.callbacks:
                        if type(cb).__name__ == 'WandbCallback':
                            cb._initialized = False
                            break
            except:
                pass
        # Enable training mode
        _was_training = None
        # Restore the GC mode the model was configured with at setup; fall back to
        # the training args only when it wasn't recorded (issue #4735). Use hasattr,
        # not a None sentinel, so a deliberately-recorded None is restored verbatim.
        _model = getattr(self, 'model', None)
        if hasattr(_model, '_unsloth_gradient_checkpointing'):
            use_gc = _model._unsloth_gradient_checkpointing
        else:
            use_gc = getattr(self.args, 'gradient_checkpointing', True)
        # Restored after a callback's for_inference(): the config's own True outranks the model's False.
        self._unsloth_run_checkpointing = getattr(self.args, 'gradient_checkpointing', False) if use_gc is False else use_gc
        if hasattr(self, 'model') and hasattr(self.model, "training"):
            _was_training = self.model.training
        if hasattr(self, 'model') and hasattr(self.model, "for_training"):
            self.model.for_training(use_gradient_checkpointing=use_gc)
        try:
            from unsloth.models.media_towers import keep_media_towers_in_ram_for_training
            keep_media_towers_in_ram_for_training(self)
        except Exception as e:
            print("Unsloth: The vision / audio weights stay on the GPU (" + type(e).__name__ + ": " + str(e)[:200] + ")")
        try:
            output = f(self, *args, **kwargs)
        except BaseException as error:
            # A second Ctrl-C starts the reset again. Several processes: it would wait for a rank that may be gone.
            alone = int(os.environ.get("WORLD_SIZE", "1") or 1) == 1
            for _ in range(3 if alone and not _inside_training_step() else 0):
                try:
                    # A notebook keeps the traceback, and its frames the stopped step's activations. Other errors
                    # keep their variables for a debugger until the next train().
                    if isinstance(error, KeyboardInterrupt) or _unsloth_is_out_of_memory(error):
                        _unsloth_release_traceback_locals(error)
                    reset_unsloth_gradient_checkpointing_buffers()
                    break
                except KeyboardInterrupt:
                    pass
                except Exception:
                    break
            raise
        # Restore previous mode when possible
        if hasattr(self, 'model') and hasattr(self.model, "for_inference"):
            if _was_training is False and getattr(self, '_unsloth_tensor_parallel', False):
                # Tensor / pipeline parallel: for_inference gathers a whole replica (refused for some layouts);
                # restoring the mode needs only eval, and generate gathers when it is asked for.
                self.model.eval()
            else:
                try:
                    if _was_training is False:
                        self.model.for_inference()
                    elif _was_training is True and hasattr(self.model, "for_training"):
                        self.model.for_training(use_gradient_checkpointing=use_gc)
                except Exception as e:
                    # Training is complete: a mode switch must not cost the caller its result. Several ranks still
                    # raise, since one of them carrying on alone would hang the others.
                    if int(os.environ.get("WORLD_SIZE", "1") or 1) > 1:
                        raise
                    # No braces: this source goes through str.format.
                    print(
                        "Unsloth: Training is complete, but switching the model back to its previous mode failed ("
                        + type(e).__name__ + ": " + str(e)[:300]
                        + "). Save the adapter with model.save_pretrained first."
                    )
        # Reset gradient checkpointing buffers to free memory while staying ready for next run
        try:
            reset_unsloth_gradient_checkpointing_buffers()
        except:
            pass
        # Mark that training completed so the next train() call can
        # finish this W&B run before starting a new one
        self._unsloth_training_completed = True
        return output
    return wrapper
pass

def _unsloth_train_to_wrap(self):
    # The train() prepare_for_training_mode wraps. An instance-level train is kept: the context parallel
    # wrapper (bound with MethodType) or a closure an __init__ hook set over it (optimizers/auto_fit.py),
    # which still calls the context parallel one. Falling back to the class method would drop both.
    train = self.__dict__.get('train')
    if train is None:
        return self.__class__.train
    if getattr(train, '__self__', None) is self and hasattr(train, '__func__'):
        return train.__func__
    @functools.wraps(train)
    def instance_train(self, *args, **kwargs):
        return train(*args, **kwargs)
    return instance_train
pass

torch_compile_options = {{
    "epilogue_fusion"   : True,
    "max_autotune"      : False,
    "shape_padding"     : True,
    "trace.enabled"     : False,
    "triton.cudagraphs" : False,
}}

{grpo_selective_log_softmax_code}
{selective_log_softmax_code}
{calculate_pad_tokens_in_prompt_code}
{create_completion_attention_mask_code}
{left_pack_padding_code}
{align_logprobs_with_mask_code}
{align_completion_tool_mask_code}
{autotune_batch_and_chunks_code}
{sanitize_logprob_code}

{RL_pre}

@dataclass
class Unsloth{RLConfig_name}({RLConfig_name}):
    """
    {__RLConfig_doc__}
    """
    _unsloth_accepts_adamw_flash = True
    _unsloth_accepts_muon = True
    vllm_sampling_params: Optional[Any] = field(
        default = None,
        metadata = {{'help': 'vLLM SamplingParams'}},
    )
    unsloth_num_chunks : Optional[int] = field(
        default = -1,
        metadata = {{'help': 'Chunk size to reduce memory usage. -1 is most efficient.'}},
    )
    unsloth_logit_chunk_multiplier : Optional[int] = field(
            default = None,
            metadata = {{'help': 'Multiplier for chunked logit computations.'}},
        )
    unsloth_grpo_mini_batch : Optional[int] = field(
        default = None,
        metadata = {{'help': 'Number of splits of each GRPO batch for hidden state accumulation (each forward takes ceil(rows / splits) rows). Default None sizes it from free memory.'}},
    )
    from unsloth.models._config_reuse import set_by_caller as __setattr__
    {max_seq_length_pre}
    # TrainingArguments.to_dict() and dataclasses.replace() keep only declared fields.
    loraplus_lr_ratio: Optional[float] = field(default = None, **_KW_ONLY)
    embedding_learning_rate: Optional[float] = field(default = None, **_KW_ONLY)
    def __init__({RLConfig_arguments},
        vllm_sampling_params = None,
        unsloth_num_chunks = -1,
        unsloth_logit_chunk_multiplier = None,
        unsloth_grpo_mini_batch = None,
        {max_seq_length_call}
        **kwargs,
    ):
{RLConfig_extra_args}
        # LoRA+ / embedding learning rates (UnslothTrainingArguments' options) on every TRL config: popped here,
        # since TRL's own __init__ would refuse them, then set below for the trainer's create_optimizer.
        _unsloth_lr_groups = {{_k: kwargs.pop(_k, None) for _k in ("loraplus_lr_ratio", "embedding_learning_rate")}}
        if _unsloth_lr_groups["loraplus_lr_ratio"] is not None and not _unsloth_lr_groups["loraplus_lr_ratio"] > 0:
            raise ValueError(
                f"Unsloth: loraplus_lr_ratio must be a positive number, got {{_unsloth_lr_groups['loraplus_lr_ratio']!r}}."
            )
        # One dict so the filter sees the mirrored parameters AND `**kwargs`:
        # filtering kwargs alone would double-bind any argument TRL renamed,
        # since the new name is itself a mirrored parameter.
        _unsloth_config_arguments = dict({RLConfig_call_args}{RLConfig_kwargs})
        _tp_batch = None
        if (
            "{RLConfig_name}" in ("GRPOConfig", "RLOOConfig")
            and _unsloth_config_arguments.get("generation_batch_size") is not None
            and _unsloth_config_arguments.get("steps_per_generation") is None
            and not _unsloth_config_arguments.get("use_vllm")
            and os.environ.get("UNSLOTH_TP_SIZE", "1") != "1"
        ):
            from unsloth.models.tp_native import _tp_explicit_generation_batch
            _tp_batch = _tp_explicit_generation_batch(_unsloth_config_arguments)
        super().__init__(**_unsloth_filter_config_init_kwargs({RLConfig_name}, _unsloth_config_arguments, mirrored_from = __class__))
        if _tp_batch is not None:
            self.generation_batch_size = _tp_batch
        self.vllm_sampling_params = vllm_sampling_params
        self.unsloth_num_chunks = unsloth_num_chunks
        if unsloth_grpo_mini_batch is not None:
            if 1 <= unsloth_grpo_mini_batch <= self.generation_batch_size:
                self.unsloth_grpo_mini_batch = unsloth_grpo_mini_batch
            else:
                raise ValueError(
                    f"Unsloth GRPO mini batch (the number of splits per batch) needs to be at least 1 and at most the effective generation batch size, "
                    f"which is self.per_device_train_batch_size * gradient_accumulation_steps."
                )
        self.unsloth_logit_chunk_multiplier = unsloth_logit_chunk_multiplier
        for _k, _v in _unsloth_lr_groups.items():
            # UnslothTrainingArguments sets its own before this runs: keep it unless a value came in here.
            if _v is not None or not hasattr(self, _k):
                setattr(self, _k, _v)
        {max_seq_length_post}
{RLConfig_post}
pass

{RLTrainer_extras}

from unsloth.models.rl_replacements import refused_trainer_leaves_model
class Unsloth{RLTrainer_name}(_Unsloth{RLTrainer_name}):
    """
    {__RLTrainer_doc__}
    """
{RLTrainer_decorator}    def __init__({RLTrainer_arguments},
        **kwargs
    ):
        if args is None: args = Unsloth{RLConfig_name}()
        from unsloth.models._config_reuse import config_for_trainer, config_values, noting_config_changes
{RLTrainer_config_reuse}        _unsloth_config_given = config_values(args)
{RLTrainer_extra_args}
        # [TODO] Fix up DataParallel multiplying batch sizes
        # [TODO] DDP works, but DP seems to not work? [TODO]
        if getattr(args, "parallel_mode", None) == ParallelMode.NOT_DISTRIBUTED and args.n_gpu > 1:
            if getattr(args, "_n_gpu", 1) != 1:
                args._n_gpu = 1
        if "model" in locals():
            try:
                from unsloth.models._gc_config_default import honour_gradient_checkpointing_off
                honour_gradient_checkpointing_off(args, model)
            except Exception:
                pass
        if "model" in locals():
            from unsloth.models._rl_scoring_length import allow_rows_rounded_up
            allow_rows_rounded_up(args, locals().get("data_collator"), model, locals().get("ref_model"), locals().get("teacher_model"))
        if "model" in locals() and hasattr(model, "for_training"):
            _use_gc = model._unsloth_gradient_checkpointing if hasattr(model, '_unsloth_gradient_checkpointing') else getattr(args, 'gradient_checkpointing', True)
            model.for_training(use_gradient_checkpointing=_use_gc)
        elif "model" in locals() and model is not None:
            # A plain transformers / PEFT model: TRL's prepare_peft_model was stripped above.
            from unsloth.models._plain_model_prep import prepare_plain_model_for_training
            prepare_plain_model_for_training(args, model)
        if "model" in locals():
            try:
                from unsloth.models._ddp_defaults import unsloth_default_ddp_find_unused_parameters
                unsloth_default_ddp_find_unused_parameters(args, model)
            except Exception:
                pass
        from unsloth.import_fixes import naming_an_empty_dataset
        from unsloth._template_drops import counting_dropped_text
        with naming_an_empty_dataset(locals().get("train_dataset")), counting_dropped_text(locals().get("model")), noting_config_changes(args, _unsloth_config_given, locals().get("model")): super().__init__({RLTrainer_call_args}{RLTrainer_kwargs})
        if __import__("os").environ.get("UNSLOTH_DEBUG_NONFINITE", "0") not in ("", "0"):
            try:
                from unsloth.utils.nonfinite_debug import install_nonfinite_debug
                install_nonfinite_debug(self)
            except Exception as _unsloth_exc:
                print(f"Unsloth: could not enable the non-finite module check ({{_unsloth_exc}}).")
        # TRL may have loaded the processor itself, or just replaced a missing pad token.
        from unsloth.models._processor_fields import show_tokenizer_fields
        show_tokenizer_fields(getattr(self, "processing_class", None))
        # A tensor parallel model (tp_native.tp_trainer_setup) stays on its training path: for_inference would
        # route the decoder layers onto decode paths outside the tensor parallel regions.
        if "model" in locals() and hasattr(model, "for_inference") and not getattr(self, "_unsloth_tensor_parallel", False):
            model.for_inference()
        # Opt-in UNSLOTH_NVTX=1 phase ranges; a no-op otherwise.
        from unsloth.utils.nvtx_ranges import maybe_install_nvtx_ranges
        maybe_install_nvtx_ranges(self)
{RLTrainer_post}
pass
'''


# Their eval loss can depend on the whole batch.
_KEEPS_CHOSEN_EVAL_BATCH = ("grpo_trainer", "rloo_trainer", "dpo_trainer", "kto_trainer")

# The patched config is renamed to its TRL name, so __name__ alone cannot tell it is patched.
_UNSLOTH_PATCHED_CONFIG_FLAG = "_unsloth_patched_rl_config"
# Set on the pristine config class, pointing at the Unsloth subclass that replaced it.
_UNSLOTH_CONFIG_PICKLE_TARGET = "_unsloth_config_pickle_target"
# Marks the SFTConfig stand-in so a second pass does not stack another one.
_UNSLOTH_SFT_CONFIG_SHIM_FLAG = "_unsloth_sft_config_widened_instance_check"


def _is_unsloth_patched_config(config_class):
    return bool(
        getattr(config_class, _UNSLOTH_PATCHED_CONFIG_FLAG, False)
        or getattr(config_class, "__name__", "").startswith("Unsloth")
    )


def _reduce_pristine_rl_config(config):
    """copyreg reducer: an instance of a replaced TRL config pickles under the patched class."""
    target = getattr(type(config), _UNSLOTH_CONFIG_PICKLE_TARGET, None)
    if target is None:
        target = type(config)
    getstate = getattr(config, "__getstate__", None)
    state = getstate() if getstate is not None else config.__dict__
    return (copyreg._reconstructor, (target, object, None), state)


def _patch_config_pickle_identity(pristine_config, patched_config):
    """Give the patched config the pristine module and name, else pickling trainer.args raises PicklingError."""
    if pristine_config is None or patched_config is None:
        return
    if pristine_config is patched_config:
        return
    home_module_name = getattr(pristine_config, "__module__", None)
    qualname = getattr(pristine_config, "__qualname__", None) or getattr(
        pristine_config, "__name__", None
    )
    if not home_module_name or not qualname or "." in qualname:
        return
    home_module = sys.modules.get(home_module_name)
    if home_module is None:
        try:
            home_module = importlib.import_module(home_module_name)
        except Exception:
            return
    # Pickle consults the pristine class's own __module__, which also covers trl.experimental wrappers.
    current = getattr(home_module, qualname, None)
    if current is not pristine_config and current is not patched_config:
        return
    try:
        setattr(home_module, qualname, patched_config)
        patched_config.__module__ = home_module_name
        patched_config.__qualname__ = qualname
        patched_config.__name__ = qualname
        setattr(patched_config, _UNSLOTH_PATCHED_CONFIG_FLAG, True)
    except Exception as e:
        logger.info(f"Unsloth: Could not repoint {qualname} for pickling: {e}")
        return
    _register_config_pickle_fallback(pristine_config, patched_config)


def _config_reduction_is_safe(displaced_config, patched_config):
    """Rebuilding an unrelated class would silently drop state."""
    if issubclass(patched_config, displaced_config):
        return True
    bases = set(displaced_config.__mro__[1:]) - {object}
    return bool(bases) and bases.issubset(set(patched_config.__mro__))


def _register_config_pickle_fallback(displaced_config, patched_config):
    """Route instances of a config class Unsloth displaced through the patched one."""
    if displaced_config is None or displaced_config is patched_config:
        return
    if not isinstance(displaced_config, type):
        return
    if not _config_reduction_is_safe(displaced_config, patched_config):
        return
    if copyreg.dispatch_table.get(displaced_config) is _reduce_pristine_rl_config:
        return
    try:
        setattr(displaced_config, _UNSLOTH_CONFIG_PICKLE_TARGET, patched_config)
        copyreg.dispatch_table[displaced_config] = _reduce_pristine_rl_config
    except Exception as e:
        logger.info(
            f"Unsloth: Could not make {getattr(displaced_config, '__name__', '?')} "
            f"instances picklable: {e}"
        )


def _accelerator_indices(device_map):
    """Accelerator devices in an ``hf_device_map``; cpu/disk/meta are offload targets."""
    indices = set()
    for value in device_map.values():
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            indices.add(value)
            continue
        text = str(value)
        if text.isdigit():
            indices.add(int(text))
            continue
        if text in ("cpu", "disk", "meta"):
            continue
        try:
            device = torch.device(text)
        except Exception:
            continue
        if device.type in ("cpu", "meta"):
            continue
        indices.add(0 if device.index is None else device.index)
    return indices


def _model_spans_devices(model):
    """Judged from real placement, not ``is_model_parallel`` (also True for a model on one non-default card)."""
    for module in model.modules():
        device_map = getattr(module, "hf_device_map", None)
        if not isinstance(device_map, dict):
            continue
        accelerators = _accelerator_indices(device_map)
        offloaded = any(str(v) in ("cpu", "disk", "meta") for v in device_map.values())
        if len(accelerators) > 1 or (accelerators and offloaded):
            return True
    devices = {t.device for t in model.parameters()}
    devices.update(t.device for t in model.buffers())
    return len(devices) > 1


def _place_for_full_eval(model, device):
    """Move to device, never cast: a cast rounds fp32 bases and corrupts packed Params4bit float quant storage."""
    if device is None or _model_spans_devices(model):
        return
    device = torch.device(device)
    if device.type == "cuda" and device.index is None and torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    if any(t.device != device for t in model.parameters()):
        model.to(device = device)


def _wrap_full_eval_keeps_trainable_dtype(trainer_cls):
    """Transformers casts the whole model on standalone full eval and never casts back."""
    for loop_name in ("evaluation_loop", "prediction_loop"):
        original = method_to_wrap(trainer_cls, loop_name)
        if original is None or getattr(original, "_unsloth_full_eval_wrapped", False):
            continue

        def _make(original, loop_name):
            def wrapped(self, *args, **kwargs):
                if not getattr(self, "is_in_train", False):
                    try:
                        from unsloth.models._utils import _unsloth_check_live_placement
                    except Exception:
                        _unsloth_check_live_placement = None
                    if _unsloth_check_live_placement is not None:
                        _unsloth_check_live_placement(self)
                train_args = getattr(self, "args", None)
                fp16_full_eval = getattr(train_args, "fp16_full_eval", False)
                bf16_full_eval = getattr(train_args, "bf16_full_eval", False)
                model = getattr(self, "model", None)
                if (
                    getattr(self, "is_in_train", False)
                    or not (fp16_full_eval or bf16_full_eval)
                    or not isinstance(model, torch.nn.Module)
                    # Sharded parameters are Transformers' and the engine's to cast.
                    or getattr(self, "is_deepspeed_enabled", False)
                    or getattr(self, "is_fsdp_enabled", False)
                ):
                    return original(self, *args, **kwargs)
                try:
                    _place_for_full_eval(model, getattr(train_args, "device", None))
                except Exception as e:
                    logger.info(f"Unsloth: Full eval could not move the model to args.device: {e}")
                if _unsloth_check_live_placement is not None:
                    # Again: the move above may have put a CPU-loaded model on a gfx10 card.
                    _unsloth_check_live_placement(self)
                try:
                    train_args.fp16_full_eval = False
                    train_args.bf16_full_eval = False
                    return original(self, *args, **kwargs)
                finally:
                    train_args.fp16_full_eval = fp16_full_eval
                    train_args.bf16_full_eval = bf16_full_eval

            wrapped.__name__ = getattr(original, "__name__", loop_name)
            wrapped.__qualname__ = getattr(original, "__qualname__", loop_name)
            wrapped.__doc__ = getattr(original, "__doc__", None)
            wrapped.__wrapped__ = original
            wrapped._unsloth_full_eval_wrapped = True
            return wrapped

        setattr(trainer_cls, loop_name, _make(original, loop_name))


def _ppo_padding_mask_modules(trainer):
    # Unsloth's training forward drops the attention mask, but PPO left-pads every query.
    seen = set()
    for name in ("policy_model", "value_model", "ref_model"):
        model = getattr(trainer, name, None)
        if model is None or not hasattr(model, "modules"):
            continue
        for module in model.modules():
            if hasattr(module, "embed_tokens") and id(module) not in seen:
                seen.add(id(module))
                yield module


def _wrap_ppo_train(trainer_cls):
    if not hasattr(trainer_cls, "train"):
        return
    original = method_to_wrap(trainer_cls, "train")
    if getattr(original, "_unsloth_ppo_train_wrapped", False):
        return

    def wrapped(self, *args, **kwargs):
        masked = list(_ppo_padding_mask_modules(self))
        for module in masked:
            module._unsloth_keep_padding_mask = True
        try:
            return original(self, *args, **kwargs)
        finally:
            for module in masked:
                module._unsloth_keep_padding_mask = False

    functools.update_wrapper(wrapped, original)
    wrapped._unsloth_ppo_train_wrapped = True
    trainer_cls.train = wrapped


def _wrap_nonfinite_loss_log(trainer_cls):
    """transformers' `tr_loss -= tr_loss` keeps a NaN, so clear it for real (UNSLOTH_CLEAR_NAN_LOSS=0 disables)."""
    original = method_to_wrap(trainer_cls, "_maybe_log_save_evaluate")
    if (
        original is None
        or getattr(original, "_unsloth_nonfinite_loss_log", False)
        or os.environ.get("UNSLOTH_CLEAR_NAN_LOSS", "1") == "0"
    ):
        return

    @functools.wraps(original)
    def wrapped(self, *args, **kwargs):
        # TRL's IterativeSFTTrainer passes nothing and keeps the running loss on itself.
        tr_loss = args[0] if args else kwargs.get("tr_loss", getattr(self, "tr_loss", None))
        logged = self._globalstep_last_logged
        total = getattr(self, "_total_loss_scalar", 0.0)
        start = total if math.isfinite(total) else 0.0
        self._total_loss_scalar = start
        try:
            return original(self, *args, **kwargs)
        finally:
            last = self._globalstep_last_logged
            # [finite sum, finite steps, non-finite steps] on the state, which each train() makes anew.
            seen = vars(self.state).setdefault("_unsloth_finite_loss", [0.0, 0, 0])
            if last != logged:
                tr_loss.zero_()
                window = self._total_loss_scalar - start
                if math.isfinite(window):
                    seen[0] += window
                    seen[1] += last - logged
                    if seen[2]:
                        self._total_loss_scalar = seen[0] * (seen[1] + seen[2]) / seen[1]
                else:
                    seen[2] += last - logged
            else:
                self._total_loss_scalar = total
                rest_steps = self.state.global_step - last
                if seen[2] and rest_steps and self.control.should_training_stop:
                    # transformers re-adds the unlogged tail itself, so pre-subtract it.
                    rest, finite = tr_loss.item(), seen[1] + rest_steps
                    self._total_loss_scalar = (seen[0] + rest) * (finite + seen[2]) / finite - rest

    wrapped._unsloth_nonfinite_loss_log = True
    trainer_cls._maybe_log_save_evaluate = wrapped


def _wrap_distillation_padding_mask(trainer_cls):
    original = getattr(trainer_cls, "_get_last_hidden_state", None)
    if original is None or getattr(original, "_unsloth_padding_mask_wrapped", False):
        return

    @functools.wraps(original)
    def wrapped(self, unwrapped_model, *args, **kwargs):
        # Distillation calls the backbone directly, bypassing CausalLM's _has_no_labels update.
        missing = object()
        # teacher_model = "base" holds no modules itself: flag the student it scores.
        modules_owner = getattr(
            unwrapped_model, "_unsloth_adapter_off_student_model", unwrapped_model
        )
        states = [
            (module, getattr(module, "_unsloth_keep_padding_mask", missing))
            for module in modules_owner.modules()
            if hasattr(module, "embed_tokens")
        ]
        for module, _ in states:
            module._unsloth_keep_padding_mask = True
        try:
            try:
                from .dpo_prefix_share import varlen_scope
            except Exception:
                varlen_scope = None
            if varlen_scope is None:
                return original(self, unwrapped_model, *args, **kwargs)
            with varlen_scope(self, modules_owner):
                return original(self, unwrapped_model, *args, **kwargs)
        finally:
            for module, previous in states:
                if previous is missing:
                    del module._unsloth_keep_padding_mask
                else:
                    module._unsloth_keep_padding_mask = previous

    wrapped._unsloth_padding_mask_wrapped = True
    trainer_cls._get_last_hidden_state = wrapped


def _park_optimizer_enabled(trainer):
    if not torch.cuda.is_available():
        return False
    # DeepSpeed / FSDP own their optimizer state layout; moving it behind their back is unsafe.
    if getattr(trainer, "is_deepspeed_enabled", False) or getattr(
        trainer, "is_fsdp_enabled", False
    ):
        return False
    # DDP may keep grads as bucket views; replacing them would detach the views.
    if getattr(getattr(trainer, "args", None), "world_size", 1) > 1:
        return False
    return getattr(trainer, "optimizer", None) is not None


def _is_parkable_tensor(value):
    # bitsandbytes paged state lives in unified memory and is paged by bnb itself.
    return (
        isinstance(value, torch.Tensor)
        and value.is_cuda
        and value.layout == torch.strided
        and not getattr(value, "is_paged", False)
    )


def _optimizer_state_is_flat(optimizer):
    # Layer-wise optimizers and Q-GaLore hide nested CUDA state that parking would miss, so decline.
    if hasattr(optimizer, "optimizer_dict"):
        return False
    for state in optimizer.state.values():
        for value in state.values():
            if not isinstance(value, (torch.Tensor, int, float, bool, type(None))):
                return False
    return True


def _park_optimizer_to_host(trainer):
    """Returns the record _restore_optimizer_from_host needs, or None if nothing was parked."""
    optimizer = trainer.optimizer
    optimizer = getattr(optimizer, "optimizer", optimizer)
    if not _optimizer_state_is_flat(optimizer):
        if not getattr(trainer, "_unsloth_park_declined", False):
            trainer._unsloth_park_declined = True
            print(
                f"Unsloth: UNSLOTH_PARK_OPTIMIZER_DURING_ROLLOUT does not support {type(optimizer).__name__} "
                "(nested optimizer state); the optimizer stays on the GPU during rollouts."
            )
        return None
    buffers = trainer.__dict__.setdefault("_unsloth_park_buffers", {})
    # Shared tensors (bitsandbytes qmap1/qmap2) are parked once so the sharing survives the restore.
    parked = {}
    states = []
    grads = []
    # Pinning can fail (WSL, memlock); a pageable buffer is slower, not wrong.
    pin = [os.environ.get("UNSLOTH_DISABLE_PINNED_MEMORY", "0") != "1"]

    def park(tensor, key):
        if id(tensor) in parked:
            return parked[id(tensor)][0]
        # torchao OptimState lacks empty_like/copy_: park its inner tensors and rebuild around them.
        flatten = getattr(tensor, "__tensor_flatten__", None)
        unflatten = getattr(type(tensor), "__tensor_unflatten__", None)
        if flatten is not None and unflatten is not None:
            names, context = flatten()
            hosts = {}
            for name in names:
                inner = getattr(tensor, name)
                if isinstance(inner, torch.Tensor):
                    inner = park(inner, (key, name))
                hosts[name] = inner
            host = unflatten(hosts, context, tensor.size(), tensor.stride())
            rebuild = (unflatten, hosts, context, tensor.size(), tensor.stride())
            parked[id(tensor)] = (host, None, rebuild)
            return host
        host = buffers.get(key)
        if (
            host is None
            or host.shape != tensor.shape
            or host.dtype != tensor.dtype
            or host.stride() != tensor.stride()
        ):
            # Same strides as the source: fused AdamW needs param, grad and moments in one layout.
            host = None
            if pin[0]:
                try:
                    host = torch.empty_like(tensor, device = "cpu", pin_memory = True)
                except RuntimeError:
                    pin[0] = False
            if host is None:
                host = torch.empty_like(tensor, device = "cpu")
            buffers[key] = host
        host.copy_(tensor, non_blocking = True)
        parked[id(tensor)] = (host, tensor.device, None)
        return host

    for group in optimizer.param_groups:
        for param in group["params"]:
            state = optimizer.state.get(param)
            if state:
                for name, value in state.items():
                    if _is_parkable_tensor(value):
                        states.append((state, name, park(value, (id(param), name))))
            grad = getattr(param, "grad", None)
            if _is_parkable_tensor(grad):
                grads.append((param, park(grad, (id(param), ".grad"))))
    if not states and not grads:
        return None
    # Hold flat_adamw8bit off while parked; the next step rebuilds its plans.
    optimizer.__dict__.pop("_unsloth_flat_plans", None)
    flat_owner = None
    if "_unsloth_flat_disabled" not in optimizer.__dict__:
        optimizer.__dict__["_unsloth_flat_disabled"] = "rollout parking"
        flat_owner = optimizer
    for state, name, host in states:
        state[name] = host
    for param, _ in grads:
        param.grad = None
    # Loop locals still hold the last CUDA tensors; drop them so empty_cache can release those blocks.
    value = grad = None
    # D2H copies must land on every device before the CUDA blocks are released.
    for device in {device for _, device, _ in parked.values() if device is not None}:
        torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    return (states, grads, parked, flat_owner)


def _restore_optimizer_from_host(record):
    states, grads, parked, flat_owner = record
    restored = {}
    # Inner tensors come first in `parked`, so they are restored before their subclass.
    for host, device, rebuild in parked.values():
        if rebuild is None:
            restored[id(host)] = host.to(device, non_blocking = True)
        else:
            unflatten, hosts, context, size, stride = rebuild
            inner = {
                name: restored[id(value)] if isinstance(value, torch.Tensor) else value
                for name, value in hosts.items()
            }
            restored[id(host)] = unflatten(inner, context, size, stride)
    for state, name, host in states:
        state[name] = restored[id(host)]
    for param, host in grads:
        param.grad = restored[id(host)]
    if flat_owner is not None:
        flat_owner.__dict__.pop("_unsloth_flat_disabled", None)


def _rollout_keeps_lora(model):
    try:
        from unsloth_zoo.vllm_utils import merged_rollout_keeps_lora
    except ImportError:
        return False
    return merged_rollout_keeps_lora(model)


def _wrap_grpo_vllm_lora_rounding(trainer_cls, always = False):
    """Run vLLM RL train/eval/predict under vllm_lora_rounding, then restore order (later SFT keeps the fused one)."""
    from ..kernels.utils import vllm_lora_rounding
    for name in ("train", "evaluate", "predict"):
        original = method_to_wrap(trainer_cls, name)
        if original is None or getattr(original, "_unsloth_vllm_lora_rounding", False):
            continue

        def wrapped(
            self,
            *args,
            _original = original,
            **kwargs,
        ):
            # TRL 0.22's Online DPO keeps the flag only on its args.
            use_vllm = getattr(self, "use_vllm", None)
            if use_vllm is None:
                use_vllm = getattr(getattr(self, "args", None), "use_vllm", False)
            model = getattr(self, "model", None)
            in_process = bool(use_vllm) and getattr(model, "vllm_engine", None) is not None
            outermost = in_process and getattr(model, "_unsloth_rollout_trainer", None) is None
            if outermost:
                # The rollout draws its chance rounding from the weight and this trainer's step.
                model._unsloth_rollout_trainer = weakref.ref(self)
            try:
                with vllm_lora_rounding(
                    always or (bool(use_vllm) and not (in_process and _rollout_keeps_lora(model)))
                ):
                    return _original(self, *args, **kwargs)
            finally:
                if outermost:
                    del model._unsloth_rollout_trainer

        functools.update_wrapper(wrapped, original)
        wrapped._unsloth_vllm_lora_rounding = True
        setattr(trainer_cls, name, wrapped)


def _parkable_optimizer_bytes(trainer):
    optimizer = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    if not _optimizer_state_is_flat(optimizer):
        return 0
    tensors = {}
    for group in optimizer.param_groups:
        for param in group["params"]:
            values = [*(optimizer.state.get(param) or {}).values(), getattr(param, "grad", None)]
            tensors.update((id(value), value) for value in values if _is_parkable_tensor(value))
    return sum(value.nbytes for value in tensors.values())


def _host_ram_left():
    """Host RAM that may still be taken after the system reserve; 0 when it cannot be read."""
    try:
        from unsloth_zoo.block_swap import host_offload_budget_bytes
    except ImportError:
        return 0
    return host_offload_budget_bytes() or 0


def _decode_promote():
    from . import _decode_promote as module
    return module


def _start_rollout_parking(trainer):
    """UNSLOTH_PARK_OPTIMIZER_DURING_ROLLOUT: 1 always parks, 0 never; auto for a full lift or a busy expert cache"""
    rollout = {"record": None, "swapper": None, "model": getattr(trainer, "model", None)}
    setting = os.environ.get("UNSLOTH_PARK_OPTIMIZER_DURING_ROLLOUT", "auto").strip().lower()
    if setting not in ("1", "auto") or not _park_optimizer_enabled(trainer):
        return rollout

    def park():
        # Under an outer inference_mode the restored state could not be updated in place by the next optimizer step.
        with torch.inference_mode(False), torch.no_grad():
            rollout["record"] = _park_optimizer_to_host(trainer)
        if rollout["record"] is not None:
            trainer._unsloth_park_count = getattr(trainer, "_unsloth_park_count", 0) + 1
        return rollout["record"] is not None

    def make_room(missing, *, max_bytes = None):
        if rollout["record"] is not None:
            return False
        size = _parkable_optimizer_bytes(trainer)
        if max_bytes is not None and size > max_bytes:
            return False
        # A second rollout reuses the host buffers of the first.
        if size < missing or (
            not getattr(trainer, "_unsloth_park_buffers", None) and _host_ram_left() < size
        ):
            return False
        try:
            return park()
        except (RuntimeError, MemoryError):
            # Nothing has moved yet: the state is swapped only once every copy is made.
            trainer.__dict__.pop("_unsloth_park_buffers", None)
            return False

    if setting == "1":
        park()
        return rollout
    rollout["swapper"] = _decode_promote()._live_swap(rollout["model"])
    if rollout["swapper"] is not None:
        rollout["swapper"].__dict__["_unsloth_make_room"] = make_room
    return rollout


def _end_rollout_parking(rollout):
    if rollout["swapper"] is not None:
        rollout["swapper"].__dict__.pop("_unsloth_make_room", None)
    if rollout["record"] is None:
        return
    with torch.inference_mode(False), torch.no_grad():
        try:
            # Layers that the rollout moved to the GPU may sit where the optimizer was.
            _decode_promote().demote_for_training(rollout["model"])
        finally:
            _restore_optimizer_from_host(rollout["record"])


def _wrap_grpo_generate_and_score(trainer_cls):
    if not hasattr(trainer_cls, "_generate_and_score_completions"):
        return
    original = trainer_cls._generate_and_score_completions
    if getattr(original, "_unsloth_restore_training_wrapped", False):
        return

    def wrapped(self, *args, **kwargs):
        was_training = getattr(getattr(self, "model", None), "training", None)
        if was_training is False:
            from unsloth.models._utils import padding_sides, put_back_padding_sides
            sides = padding_sides(self.model)
        parking = _start_rollout_parking(self)
        try:
            return original(self, *args, **kwargs)
        finally:
            _end_rollout_parking(parking)
            if was_training is False:
                # Not for_inference(): it also switches gradient checkpointing off, and a step that
                # reuses a rollout would train without it.
                self.model.eval()
                put_back_padding_sides(sides)

    wrapped._unsloth_restore_training_wrapped = True
    trainer_cls._generate_and_score_completions = wrapped


_PER_TOKEN = (
    "input_ids",
    "attention_mask",
    "labels",
    "completion_mask",
    "assistant_masks",
    "token_type_ids",
    "position_ids",
)


def _column_names(dataset):
    """Columns from metadata and from a row (either alone can be wrong), the split to use, and the probed row."""  # noqa: D208
    names = set(getattr(dataset, "column_names", None) or ())
    source = dataset
    try:
        iterator = iter(dataset)
        # Two iter() calls giving one object also catches an __iter__ that returns a stored generator.
        single_pass = iterator is dataset or iterator is iter(dataset)
        row = next(iterator, None)
        if single_pass and row is not None:
            import itertools
            source = itertools.chain([row], iterator)
    except Exception:
        row = None
    if isinstance(row, dict):
        names.update(row.keys())
    # Keep the probed row: on a one-shot stream no other row may be read.
    return tuple(names), source, (row if isinstance(row, dict) else None)


class _CappedBase:
    """Read-side cap for splits without map/filter, or whose with_transform rebuilds rows on every read."""

    def __init__(self, inner, cut, supervision, per_token):
        self._inner = inner
        self._cut = cut
        self._supervision = tuple(supervision)
        self._per_token = tuple(per_token)

    def _slice(self, row):
        # Check every row: an optional column that is a list in the probed row can be None later.
        if not isinstance(row, dict):
            return row
        try:
            width = len(row["input_ids"])
        except Exception:
            width = None
        out = {}
        for key, value in row.items():
            if key not in self._per_token:
                out[key] = value
                continue
            if key == "input_ids":
                out[key] = value[self._cut]
                continue
            try:
                aligned = width is not None and len(value) == width
            except Exception:
                aligned = False
            out[key] = value[self._cut] if aligned else value
        return out

    def _keep(self, row):
        if not self._supervision or not isinstance(row, dict):
            return True
        columns = [c for c in self._supervision if c in row]
        if not columns:
            return True
        return any(
            all((x != -100) if n == "labels" else x for n, x in zip(columns, values))
            for values in zip(*[row[c] for c in columns])
        )

    def __iter__(self):
        for row in self._inner:
            cut = self._slice(row)
            if self._keep(cut):
                yield cut

    def __getattr__(self, attribute):
        # Never forward dunders or _inner: unpickling in a DataLoader worker would recurse forever.
        inner = self.__dict__.get("_inner")
        if inner is None or attribute.startswith("__"):
            raise AttributeError(attribute)
        return getattr(inner, attribute)


class _CappedRows(_CappedBase):
    """Map-style cap; rows left with no supervised token are dropped, so indices are resolved up front."""

    def __init__(self, inner, cut, supervision, per_token):
        super().__init__(inner, cut, supervision, per_token)
        # Without supervision columns every row is kept; building the index would only run the transform on all rows.
        self._index = (
            None
            if not self._supervision
            else [i for i in range(len(inner)) if self._keep(self._slice(inner[i]))]
        )

    def __len__(self):
        return len(self._inner) if self._index is None else len(self._index)

    def __getitem__(self, i):
        return self._slice(self._inner[i if self._index is None else self._index[i]])

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


try:
    from torch.utils.data import IterableDataset as _IterableDatasetBase
except Exception:
    _IterableDatasetBase = object


class _CappedStream(_CappedBase, _IterableDatasetBase):
    """Must subclass IterableDataset (DataLoader checks isinstance) and stay module-level so spawn can pickle it."""


def _capped_stream(inner, cut, supervision, per_token):
    return _CappedStream(inner, cut, supervision, per_token)


def _is_stream(dataset):
    try:
        from torch.utils.data import IterableDataset
        if isinstance(dataset, IterableDataset):
            return True
    except Exception:
        pass
    return not hasattr(dataset, "__len__") or not hasattr(dataset, "__getitem__")


_SCAN_ROWS = 1024

# Placeholder tokens live in input_ids, so media splits are never cut. Markers match as substrings.
_MEDIA_COLUMN_MARKERS = (
    "pixel_values",
    "input_features",
    "input_values",
    "audio_values",
    "input_audio_embeds",
)

# Trust a producer's truncation claim if at or below the cap: scanning with_transform would tokenize every row
_TRUNCATION_ATTESTATION_ATTR = "_unsloth_truncated_to"


def _columns_that_count(columns):
    """TRL 1.7+ reads no mask beside labels, so a mask must not decide which rows are dropped."""
    if "labels" not in columns or len(columns) == 1:
        return columns
    try:
        from unsloth_zoo.dataset_utils import trl_collator_applies_masks
        return columns if trl_collator_applies_masks() else ["labels"]
    except Exception:
        return columns


def _attested_within_cap(dataset, cap):
    """Read __dict__, not getattr: _CappedBase forwards to the inner split, whose claim may not hold here."""
    own = getattr(dataset, "__dict__", None)
    if not isinstance(own, dict):
        return None
    claimed = own.get(_TRUNCATION_ATTESTATION_ATTR)
    if not isinstance(claimed, int) or isinstance(claimed, bool):
        return None
    return claimed <= cap


def _arrow_within_cap(dataset, cap):
    """Whether all input_ids fit cap, from Arrow list lengths; None when the row scan must decide."""
    try:
        import datasets
        import pyarrow
        import pyarrow.compute as pc
        from datasets.features.features import require_decoding

        if type(dataset) is not datasets.Dataset or dataset._format_type is not None:
            return None
        if any(require_decoding(feature) for feature in dataset.features.values()):
            return None
        column = dataset.data.column("input_ids")
        kind = column.type
        if not (
            pyarrow.types.is_list(kind)
            or pyarrow.types.is_large_list(kind)
            or pyarrow.types.is_fixed_size_list(kind)
        ):
            return None
        lengths = pc.list_value_length(column)
        if dataset._indices is not None:
            lengths = lengths.take(dataset._indices.column(0))
        if lengths.null_count:
            return None
        longest = pc.max(lengths).as_py()
        if longest is None or longest <= cap:
            return True
        # Hidden columns: the rows carry no input_ids to be too long.
        return False if dataset._format_columns is None else None
    except Exception:
        return None


def pretokenized_within_cap(dataset, cap):
    """Keep in sync with the copy inlined in the generated __init__. Unverifiable splits return False."""
    if dataset is None:
        return True
    attested = _attested_within_cap(dataset, cap)
    if attested is not None:
        return attested
    fits = _arrow_within_cap(dataset, cap)
    if fits is not None:
        return fits
    try:
        try:
            n = len(dataset)
        except Exception:
            n = None
        rows = iter(dataset)
        if rows is iter(dataset):
            return False
        seen = 0
        for row in rows:
            if "input_ids" not in row:
                return True
            if len(row["input_ids"]) > cap:
                return False
            seen += 1
            if n is None and seen >= _SCAN_ROWS:
                return False
    except Exception:
        return False
    return True


def splits_within_cap(splits, cap):
    every = splits.values() if isinstance(splits, dict) else [splits]
    return all(pretokenized_within_cap(s, cap) for s in every)


_CAP_SIGNATURE_ATTR = "_unsloth_cap_signature"
_EVAL_CAP_MEMO_MAX = 8


def _cap_signature(dataset):
    """Read __dict__, not getattr: _CappedBase would forward to the inner split's signature."""
    own = getattr(dataset, "__dict__", None)
    if isinstance(own, dict) and _CAP_SIGNATURE_ATTR in own:
        return own[_CAP_SIGNATURE_ATTR]
    return None


def _mutation_token(dataset):
    """None for custom transforms: _fingerprint covers the backing table, not what the transform yields."""
    try:
        fmt = getattr(dataset, "format", None)
        kind = fmt.get("type") if isinstance(fmt, dict) else None
        if (kind or getattr(dataset, "_format_type", None)) == "custom":
            return None
    except Exception:
        return None
    return getattr(dataset, "_fingerprint", None)


def _mark_capped(dataset, cap, drop_unsupervised):
    try:
        setattr(dataset, _CAP_SIGNATURE_ATTR, (cap, drop_unsupervised, _mutation_token(dataset)))
    except Exception:
        pass  # a split that refuses attributes just gets scanned twice
    return dataset


# Marks stream views _cap built itself: each row passes their own slice and filter, so the mark stays valid.
_CAP_OWN_STREAM_ATTR = "_unsloth_cap_own_stream"


def _mark_own_stream(dataset):
    try:
        setattr(dataset, _CAP_OWN_STREAM_ATTR, True)
    except Exception:
        pass
    return dataset


def _is_own_stream(dataset):
    own = getattr(dataset, "__dict__", None)
    return isinstance(own, dict) and own.get(_CAP_OWN_STREAM_ATTR) is True


def _cap_still_holds(dataset, cap, drop_unsupervised):
    """The caller may mutate a marked split between evaluate() calls, so its mutation token must still match."""
    signature = _cap_signature(dataset)
    if signature is None:
        return False
    if isinstance(dataset, _CappedBase) or _is_own_stream(dataset):
        return tuple(signature[:2]) == (cap, drop_unsupervised)
    token = _mutation_token(dataset)
    return token is not None and tuple(signature) == (cap, drop_unsupervised, token)


def _first_row_without_consuming(dataset):
    """Row 0, or None when reading one would cost the caller that row."""
    if not _is_stream(dataset):
        try:
            return dataset[0]
        except Exception:
            return None
    probe = iter(dataset)
    if probe is dataset or probe is iter(dataset):
        return None
    return next(probe, None)


def _is_token_vector(value, width):
    """Deliberately narrow: a string or a list of messages can match the row length by coincidence."""
    if isinstance(value, (str, bytes, dict)):
        return False
    try:
        if len(value) != width or width == 0:
            return False
    except Exception:
        return False
    for item in value:
        return not isinstance(item, (str, bytes, dict, list, tuple, set))
    return False


def _sliceable_per_token(
    dataset,
    names,
    cap,
    probed = None,
):
    """Judge by a row, not by name: a column may be None or have its token axis elsewhere."""
    # input_ids must come first: the map path reads the width off it while walking this list.
    known = [c for c in _PER_TOKEN if c in names]
    # Custom per-token fields (loss_mask, token_weights) must be cut with input_ids or collators get mismatches.
    custom = sorted(c for c in names if c not in _PER_TOKEN)
    per_token = known + custom
    if len(known) < 2 and not custom:
        return known
    # Prefer the probed row: reading another from a one-shot stream would lose that example.
    row = probed if isinstance(probed, dict) else _first_row_without_consuming(dataset)
    if not isinstance(row, dict):
        return ["input_ids"] if "input_ids" in names else []
    try:
        width = len(row.get("input_ids"))
    except Exception:
        return known
    kept = []
    for name in per_token:
        value = row.get(name)
        if name in custom and not _is_token_vector(value, width):
            continue
        try:
            # The first axis must be the token axis; a channel-major mrope position_ids ([3, seq_len]) is left alone.
            if len(value) != width:
                continue
        except Exception:
            continue
        kept.append(name)
    return kept


def _eval_packing_on(args):
    """Keep in sync with the generated block's _unsloth_eval_packing."""
    eval_packing = getattr(args, "eval_packing", None)
    if eval_packing is None:
        return bool(getattr(args, "packing", False))
    return bool(eval_packing)


def _trl_prepares_late_evals(trainer_cls):
    """True from TRL 1.7.0, whose SFTTrainer.evaluate calls _prepare_dataset, so its packer owns late evals."""
    for klass in getattr(trainer_cls, "__mro__", ()):
        method = klass.__dict__.get("evaluate")
        if method is None or getattr(method, "_unsloth_eval_cap_wrapped", False):
            continue
        try:
            return "_prepare_dataset" in inspect.getsource(method)
        except Exception:
            return False
    return False


def _pin_pristine_sft_loss_type(config_cls):
    """Pin nll on TRL's own SFTConfig: one imported before Unsloth would get chunked_nll on TRL >= 1.7.0."""
    field = getattr(config_cls, "__dataclass_fields__", {}).get("loss_type")
    if field is None or field.default is not None:
        return False
    init = config_cls.__dict__.get("__init__")
    if init is None:
        return False
    try:
        parameters = inspect.signature(init).parameters
    except (TypeError, ValueError):
        return False
    positional = [
        name
        for name, parameter in parameters.items()
        if parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        and parameter.default is not inspect.Parameter.empty
    ]
    defaults = init.__defaults__ or ()
    keyword_defaults = init.__kwdefaults__ or {}
    if "loss_type" in positional and len(defaults) == len(positional):
        index = positional.index("loss_type")
        if defaults[index] is not None:
            return False
        new_defaults = list(defaults)
        new_defaults[index] = "nll"
        init.__defaults__ = tuple(new_defaults)
    elif "loss_type" in keyword_defaults:
        if keyword_defaults["loss_type"] is not None:
            return False
        keyword_defaults["loss_type"] = "nll"
    else:
        return False
    field.default = "nll"
    # Keep the class attribute, the other copy of the default, in agreement with the field.
    setattr(config_cls, "loss_type", "nll")
    return True


_UNSLOTH_KBIT_PREP_GUARD_FLAG = "_unsloth_skips_kbit_prep_for_peft_models"

# Dense models (0 or 1 experts) need the aux loss off: TRL >= 1.7 enables it and they crash.
_DENSE_ROUTER_AUX_LOSS_OFF = (
    "if getattr(self, 'aux_loss_enabled', False) and hasattr(getattr(self, 'model', None), 'config'):\n"
    "    _text_config = self.model.config\n"
    "    if hasattr(_text_config, 'get_text_config'): _text_config = _text_config.get_text_config()\n"
    "    _n_experts = [getattr(_text_config, _k) for _k in ('num_local_experts', 'num_experts', 'n_routed_experts', 'moe_num_experts') if isinstance(getattr(_text_config, _k, None), int)]\n"
    "    if _n_experts and all(_n <= 1 for _n in _n_experts):\n"
    "        self.aux_loss_enabled = False\n"
    "        _text_config.output_router_logits = False\n"
    "pass\n"
)

# Reentrant checkpointing gives the aux loss no gradient; ZeRO-3 needs reentrant before DeepSpeed 0.19.3 (deepspeedai/DeepSpeed#8148).
_ROUTER_AUX_LOSS_NON_REENTRANT_GC = (
    "def _unsloth_zero3_needs_reentrant(args):\n"
    "    _ds_plugin = getattr(args, 'deepspeed_plugin', None)\n"
    "    _zero3 = _ds_plugin is not None and getattr(_ds_plugin, 'zero_stage', None) == 3\n"
    "    if not _zero3:\n"
    "        try:\n"
    "            from transformers.integrations import is_deepspeed_zero3_enabled as _is_z3\n"
    "            _zero3 = bool(_is_z3())\n"
    "        except Exception:\n"
    "            _zero3 = False\n"
    "    if not _zero3:\n"
    "        return False\n"
    "    try:\n"
    "        from importlib.metadata import version as _ds_version\n"
    "        from packaging.version import Version as _V\n"
    "        return _V(_ds_version('deepspeed')) < _V('0.19.3')\n"
    "    except Exception:\n"
    "        return True\n"
    "_unsloth_vision = __import__('sys').modules.get('unsloth.models.vision')\n"
    "if getattr(self, 'aux_loss_enabled', False) and hasattr(_unsloth_vision, 'ensure_router_aux_non_reentrant'):\n"
    "    if _unsloth_zero3_needs_reentrant(getattr(self, 'args', None)):\n"
    "        _unsloth_vision.keep_router_aux_reentrant(getattr(self, 'model', None))\n"
    "    else:\n"
    "        _unsloth_vision.ensure_router_aux_non_reentrant(getattr(self, 'model', None))\n"
    "if getattr(self, 'aux_loss_enabled', False) and getattr(getattr(self, 'args', None), 'gradient_checkpointing', False):\n"
    "    _gc_kwargs = getattr(self.args, 'gradient_checkpointing_kwargs', None)\n"
    "    _gc_type = str(getattr(getattr(getattr(self, 'model', None), 'config', None), 'model_type', '') or '').lower()\n"
    "    if (\n"
    "        isinstance(_gc_kwargs, dict) and _gc_kwargs.get('use_reentrant') is True\n"
    "        and getattr(self.args, '_unsloth_pinned_reentrant', False)\n"
    "        and not _gc_type.startswith(('gemma3n', 'gemma4'))\n"
    "        and not _unsloth_zero3_needs_reentrant(self.args)\n"
    "    ):\n"
    "        _gc_kwargs['use_reentrant'] = False\n"
    "        if isinstance(getattr(self.args, 'activation_checkpointing_kwargs', None), dict):\n"
    "            self.args.activation_checkpointing_kwargs['use_reentrant'] = False\n"
    "pass\n"
)

# tests/version_compat reads this without importing the module.
_GRPO_AUX_LOSS_ENABLED_LINE = r"^([ \t]*)self\.aux_loss_enabled = [^\n]+$"
# TRL's QLoRA adapter cast guard: `if _is_quantized_model:` (TRL 1.7.0+), `if _is_quantized_model and args.bf16:`
# (TRL main, huggingface/trl#8706). Unsloth sets the adapter dtype itself (patch_model_and_tokenizer).
_TRL_QLORA_CAST_GUARD = r"\bif _is_quantized_model(?: and args\.bf16)?:"
_GRPO_AUX_LOSS_REJECT = (
    'if self.aux_loss_enabled: raise NotImplementedError("Unsloth GRPO does not compute the MoE router '
    'auxiliary loss; set router_aux_loss_coef = 0 (the Unsloth default).")'
)


def _guard_kbit_prep_against_peft_models():
    """Stop TRL < 0.24.0 upcasting a prepared PEFT model's dense frozen lm_head to float32 (GKD still reaches it)."""
    try:
        import trl
    except Exception:
        return False
    try:
        if Version(trl.__version__) >= Version("0.24.0"):
            return False
    except Exception:
        # Unknown version from a source-tree TRL: fall through, do not bail.
        pass
    try:
        from trl.models import utils as trl_models_utils
    except Exception:
        return False

    original = getattr(trl_models_utils, "prepare_peft_model", None)
    if original is None or getattr(original, _UNSLOTH_KBIT_PREP_GUARD_FLAG, False):
        return False

    OLD = "if is_qlora and not is_sharded_qlora:"
    NEW = "if is_qlora and not is_sharded_qlora and not isinstance(model, PeftModel):"
    try:
        source = inspect.getsource(original)
    except Exception:
        return False
    if source.count(OLD) != 1:
        return False
    import functools, textwrap

    source = textwrap.dedent(source).replace(OLD, NEW)

    # exec against the module's LIVE __dict__ so later rebindings of its globals stay visible.
    namespace = vars(trl_models_utils)
    exec(compile(source, getattr(trl_models_utils, "__file__", "<unsloth>"), "exec"), namespace)
    patched = namespace.get("prepare_peft_model")
    if patched is None:
        return False
    functools.update_wrapper(patched, original)
    setattr(patched, _UNSLOTH_KBIT_PREP_GUARD_FLAG, True)

    # Each trainer module holds its own `from ..models import prepare_peft_model`.
    rebound = 0
    for module in list(sys.modules.values()):
        if module is None:
            continue
        try:
            if getattr(module, "prepare_peft_model", None) is original:
                setattr(module, "prepare_peft_model", patched)
                rebound += 1
        except Exception:
            continue
    logger.info(
        f"Unsloth: skipping the redundant float32 upcast in TRL {trl.__version__}'s "
        f"prepare_peft_model for already-PEFT models ({rebound} binding(s) rebound)."
    )
    return True


def _widen_sft_config_instance_check(patched_config):
    """Keep a config that subclasses TRL's own ``SFTConfig`` from being downcast to one.

    Replacing ``trl.trainer.sft_trainer.SFTConfig`` leaves two live classes of that name: ours, and the pristine one every ``SFTConfig`` subclass in TRL still derives from (``GKDConfig``, and any other trainer whose config builds on SFT). ``SFTTrainer.__init__`` guards with ``isinstance(args, TrainingArguments) and not isinstance(args, SFTConfig)`` and rebuilds ``args = SFTConfig(**args.to_dict())`` when it fires. Against our class that test is true for a ``GKDConfig``, so the config is rebuilt as a plain SFT one and every field the subclass added is dropped: ``lmbda``, ``beta``, ``temperature``, ``teacher_model_name_or_path``, ``teacher_model_init_kwargs``, ``disable_dropout`` and ``seq_kd`` all vanish with only an "is not a valid SFTConfig argument" line each, and the rebuilt config carries the mirrored ``eos_token`` placeholder, which then raises. See unslothai/unsloth#1941.

    The guard exists to convert a plain ``TrainingArguments``; a subclass of ``SFTConfig`` already is an SFT config, so widen the test to accept the pristine class while calling the name still builds ours. A plain ``TrainingArguments`` is still converted, so SFT itself is untouched.
    """
    import trl.trainer.sft_trainer as sft_trainer_module

    installed = getattr(sft_trainer_module, "SFTConfig", None)
    if installed is None or getattr(installed, _UNSLOTH_SFT_CONFIG_SHIM_FLAG, False):
        return False
    if installed is not patched_config:
        return False
    pristine = None
    for base in getattr(installed, "__mro__", ())[1:]:
        if not _is_unsloth_patched_config(base) and base.__name__ == installed.__name__:
            pristine = base
            break
    if pristine is None:
        return False

    class _WidenedInstanceCheck(type(installed)):
        def __instancecheck__(cls, instance):
            return isinstance(instance, (pristine, installed))

        def __subclasscheck__(cls, subclass):
            return issubclass(subclass, (pristine, installed))

    shim = _WidenedInstanceCheck(
        installed.__name__,
        (installed,),
        # Callers walk back to TRL's pristine class by checking for this marker in `cls.__dict__`.
        {
            _UNSLOTH_SFT_CONFIG_SHIM_FLAG: True,
            _UNSLOTH_PATCHED_CONFIG_FLAG: True,
        },
    )
    # pickle refuses unless __module__.__qualname__ is the class.
    shim.__qualname__ = installed.__name__
    shim.__name__ = installed.__name__
    shim.__module__ = getattr(sft_trainer_module, "__name__", installed.__module__)
    sft_trainer_module.SFTConfig = shim
    return True


def _sft_prediction_step_skips_unsloth(trainer_cls):
    """First class below transformers.Trainer whose prediction_step never calls super(), else None."""
    from transformers import Trainer

    for klass in trainer_cls.__mro__:
        if klass is Trainer:
            return None
        function = vars(klass).get("prediction_step")
        if function is None:
            continue
        try:
            source = inspect.getsource(function)
        except (OSError, TypeError):
            return klass.__qualname__
        if "super().prediction_step" not in source:
            return klass.__qualname__
    return None


def _wrap_lr_groups_optimizer(trainer_cls):
    """Honour loraplus_lr_ratio and embedding_learning_rate on every patched TRL trainer."""
    original = method_to_wrap(trainer_cls, "create_optimizer")
    if getattr(original, "_unsloth_lr_groups", False):
        return

    @functools.wraps(original)
    def create_optimizer(self, *args, **kwargs):
        training_args = getattr(self, "args", None)
        wants = (
            getattr(training_args, "loraplus_lr_ratio", None) is not None
            or getattr(training_args, "embedding_learning_rate", None) is not None
        )
        if wants and getattr(self, "optimizer", None) is None:
            from unsloth.trainer import UnslothTrainer
            if not isinstance(self, UnslothTrainer):
                return UnslothTrainer.create_optimizer(self, *args, **kwargs)
        return original(self, *args, **kwargs)

    create_optimizer._unsloth_lr_groups = True
    trainer_cls.create_optimizer = create_optimizer


def _wrap_sft_evaluate_cap(trainer_cls):
    """Cap splits given after init: the padding-free branch clears args.max_length, so they arrive uncapped."""

    def _supervision_columns(args, names):
        """Columns that decide whether a row still has a supervised token."""
        columns = ["labels"] if "labels" in names else []
        # The trainer's resolved value comes first: the collator uses it, and a split's own schema can mislead.
        only = getattr(args, "_unsloth_resolved_completion_only", None)
        if only is None:
            only = getattr(args, "_unsloth_completion_only_loss", None)
        if only is None:
            only = getattr(args, "completion_only_loss", None)
        if only is None:
            only = "prompt" in names and "completion" in names
        if only and "completion_mask" in names:
            columns.append("completion_mask")
        if "assistant_masks" in names:
            columns.append("assistant_masks")
        return _columns_that_count(columns)

    def _cap(
        dataset,
        cap,
        args,
        drop_unsupervised = True,
        packs_late = False,
    ):
        # evaluate() and get_eval_dataloader both reach here; re-capping a one-shot stream loses rows.
        if _cap_still_holds(dataset, cap, drop_unsupervised):
            return dataset
        names, dataset, probed = _column_names(dataset)
        if "input_ids" not in names:
            # No tokens here yet, so there is nothing to cut.
            return _mark_capped(dataset, cap, drop_unsupervised)
        # From TRL 1.7.0 evaluate() packs a late split itself, so capping rows first discards the overflow.
        if packs_late and _eval_packing_on(args):
            # Left uncapped for the packer, so it must not be marked as capped.
            return dataset
        media = any(m in str(name) for name in names for m in _MEDIA_COLUMN_MARKERS)
        # Slicing input_ids of a packed split would leave seq_lengths describing the longer row.
        if "seq_lengths" in names:
            return _mark_capped(dataset, cap, drop_unsupervised)
        try:
            # TRL slices [-max_length:] for keep_end, so the cap must too.
            mode = getattr(args, "truncation_mode", "keep_start")
            if mode not in ("keep_start", "keep_end"):
                print(
                    f"Unsloth: `truncation_mode = {mode}` is not one of "
                    "keep_start / keep_end, so this split is left uncapped."
                )
                return dataset
            cut = (
                slice(None)
                if media
                else slice(-cap, None)
                if mode == "keep_end"
                else slice(None, cap)
            )
            per_token = _sliceable_per_token(dataset, names, cap, probed)
            # predict must return one prediction per row in order, so it never drops rows.
            supervision = _supervision_columns(args, names) if drop_unsupervised else []
            # A stream has no length and cannot be rewound, so skip the length scan; any cap is applied lazily.
            overlength = not media
            if not media and not _is_stream(dataset):
                try:
                    from ..utils.token_budget import _stored_lengths

                    lengths = _stored_lengths(dataset)
                    if lengths is None:
                        lengths = [len(r) for r in dataset["input_ids"]]
                    overlength = max(lengths) > cap
                except Exception:
                    # The scan only avoids a pointless map; if it fails, still cap the split.
                    pass
            # A short row can still have labels that are all -100, which gives a NaN loss.
            if not overlength and not supervision:
                return _mark_capped(dataset, cap, drop_unsupervised)
            # with_transform recreates rows on every read, so map would have no effect; cap on read.
            transform = str((getattr(dataset, "format", None) or {}).get("type", "")).lower()
            if (
                not hasattr(dataset, "map")
                or not hasattr(dataset, "filter")
                or transform == "custom"
            ):
                if _is_stream(dataset):
                    return _mark_capped(
                        _capped_stream(dataset, cut, supervision, per_token), cap, drop_unsupervised
                    )
                return _mark_capped(
                    _CappedRows(dataset, cut, supervision, per_token), cap, drop_unsupervised
                )

            def _slice_row(
                example,
                _cut = cut,
                _cols = tuple(per_token),
            ):
                # Check each value: _sliceable_per_token judges by one row, and an optional column may be None later.
                out = {}
                width = None
                for name in _cols:
                    value = example[name]
                    try:
                        length = len(value)
                    except Exception:
                        continue
                    if name == "input_ids":
                        width = length
                    elif width is not None and length != width:
                        continue  # not aligned: leave it
                    out[name] = value[_cut]
                return out

            new = dataset if not overlength else dataset.map(_slice_row)
            # Masks apply onto the labels: a row with no token passing all of them is all -100 and can give a NaN loss.
            if supervision:
                kept = new.filter(
                    lambda e, c = tuple(supervision): any(
                        all((x != -100) if n == "labels" else x for n, x in zip(c, v))
                        for v in zip(*[e[n] for n in c])
                    )
                )
                try:
                    new = new if len(kept) == len(new) else kept
                except Exception:
                    new = kept
            # Never the caller's split; map-style copies use their fingerprint.
            if new is not dataset and _is_stream(new):
                _mark_own_stream(new)
            return _mark_capped(new, cap, drop_unsupervised)
        except Exception:
            return dataset  # never turn an eval call into a hard error

    def _memo_token(dataset):
        """What makes this split's cap reusable, or None; identity misses in-place changes between evaluate() calls."""
        return _mutation_token(dataset)

    def _cap_cached(
        trainer,
        dataset,
        cap,
        drop_unsupervised = True,
        packs_late = False,
    ):
        """Cap a split once per object: evaluate() runs at every eval step and the scan reads all of input_ids."""
        # _cap only sees args; False is a resolved answer too, so test `is not None`.
        resolved = getattr(trainer, "completion_only_loss", None)
        if resolved is not None:
            try:
                trainer.args._unsloth_resolved_completion_only = resolved
            except Exception:
                pass
        token = _memo_token(dataset)
        if token is None:
            return _cap(dataset, cap, trainer.args, drop_unsupervised, packs_late)
        memo = getattr(trainer, "_unsloth_eval_cap_memo", None)
        if memo is None:
            memo = {}
            try:
                trainer._unsloth_eval_cap_memo = memo
            except Exception:
                return _cap(dataset, cap, trainer.args, drop_unsupervised, packs_late)
        # truncation_mode shapes the slice, so it belongs in the key.
        key = (
            id(dataset),
            drop_unsupervised,
            getattr(trainer.args, "truncation_mode", "keep_start"),
            # evaluate and get_eval_dataloader see the same object, but only evaluate may skip the cut under eval_packing.
            packs_late,
        )
        seen = memo.get(key)
        if seen is not None and seen[0] is dataset and seen[1] == cap and seen[3] == token:
            memo[key] = memo.pop(key)  # most recently used goes last
            return seen[2]
        capped = _cap(dataset, cap, trainer.args, drop_unsupervised, packs_late)
        memo[key] = (dataset, cap, capped, token)
        # Bounded: every entry pins both the original split and the capped copy in memory.
        while len(memo) > _EVAL_CAP_MEMO_MAX:
            memo.pop(next(iter(memo)))
        return capped

    def _cap_splits(
        trainer,
        given,
        cap,
        drop_unsupervised = True,
        packs_late = False,
    ):
        # A string names a split in the stored dict, so cap that split and not the key.
        if isinstance(given, str):
            stored = getattr(trainer, "eval_dataset", None)
            if isinstance(stored, dict) and given in stored:
                capped = _cap_cached(trainer, stored[given], cap, drop_unsupervised, packs_late)
                # Staged for the caller to swap in and out: overwriting stored[given] would lose the uncapped original.
                if capped is not stored[given]:
                    trainer._unsloth_pending_split_swap = (stored, given, capped)
            return given
        if isinstance(given, dict):
            capped = {
                k: _cap_cached(trainer, v, cap, drop_unsupervised, packs_late)
                for k, v in given.items()
            }
            if all(capped[k] is v for k, v in given.items()):
                return given
            return capped
        return _cap_cached(trainer, given, cap, drop_unsupervised, packs_late)

    def _make(original, keyword, drop_unsupervised, packs_late):
        def wrapped(self, *args, **kwargs):
            cap = getattr(getattr(self, "args", None), "max_seq_length", None)
            retained = getattr(getattr(self, "args", None), "max_length", None)
            # A retained max_length does not prove the cap is enforced: TRL's collator never truncates input_ids rows.
            if retained is not None:
                cap = retained
            if not cap:
                return original(self, *args, **kwargs)
            given = kwargs.get(keyword, args[0] if args else None)
            if given is not None:
                self._unsloth_pending_split_swap = None
                capped = _cap_splits(self, given, cap, drop_unsupervised, packs_late)
                if keyword in kwargs:
                    kwargs[keyword] = capped
                else:
                    args = (capped,) + tuple(args[1:])
                swap = getattr(self, "_unsloth_pending_split_swap", None)
                if swap is None:
                    return original(self, *args, **kwargs)
                # Swap the capped copy in for this call only, so the caller keeps the uncapped original.
                container, key, replacement = swap
                self._unsloth_pending_split_swap = None
                previous = container[key]
                container[key] = replacement
                try:
                    return original(self, *args, **kwargs)
                finally:
                    container[key] = previous
            # The stored split may have been installed after construction, where the constructor's cap cannot see it.
            stored = getattr(self, keyword, None) if keyword == "eval_dataset" else None
            if stored is None:
                return original(self, *args, **kwargs)
            capped = _cap_splits(self, stored, cap, drop_unsupervised, packs_late)
            if capped is stored:
                return original(self, *args, **kwargs)
            # Swapped, not passed: Trainer.evaluate recurses over a dict of splits by name only when nothing was passed.
            setattr(self, keyword, capped)
            try:
                return original(self, *args, **kwargs)
            finally:
                setattr(self, keyword, stored)

        wrapped._unsloth_eval_cap_wrapped = True
        return wrapped

    # Read once before anything is wrapped, so the probe sees TRL's own methods.
    prepares_late = _trl_prepares_late_evals(trainer_cls)
    for name, keyword, drop_unsupervised, packs_late in (
        ("evaluate", "eval_dataset", True, prepares_late),
        ("predict", "test_dataset", False, False),
        ("get_eval_dataloader", "eval_dataset", True, False),
        ("get_test_dataloader", "test_dataset", False, False),
    ):
        original = method_to_wrap(trainer_cls, name)
        if original is None or getattr(original, "_unsloth_eval_cap_wrapped", False):
            continue
        setattr(trainer_cls, name, _make(original, keyword, drop_unsupervised, packs_late))


_UNSLOTH_RETURN_HIDDEN_STATES_SUPPORT_MARKER = "__UNSLOTH_SUPPORTS_RETURN_HIDDEN_STATES__"
_UNSLOTH_GRPO_HIDDEN_STATES_WRAPPED_ATTR = "_unsloth_grpo_hidden_states_forward_wrapped"
_UNSLOTH_GRPO_HIDDEN_STATES_WARNING_ATTR = "_unsloth_grpo_hidden_states_warning_issued"
# Whether the most recent forward returned real logits; the warning attribute above is never cleared.
_UNSLOTH_GRPO_HIDDEN_STATES_DEGRADED_ATTR = "_unsloth_grpo_hidden_states_degraded"


def _module_returns_logits(module):
    # get_output_embeddings() is None on decoder bodies and the head module on *ForCausalLM wrappers.
    if module is None:
        return False
    get_output_embeddings = getattr(module, "get_output_embeddings", None)
    if not callable(get_output_embeddings):
        return False
    try:
        return get_output_embeddings() is not None
    except Exception:
        return False


def _grpo_hidden_states_wrap_target(model):
    if model is None:
        return None
    get_base_model = getattr(model, "get_base_model", None)
    if callable(get_base_model):
        base_model = get_base_model()
        if base_model is not None and base_model is not model:
            return base_model
    for attr in ("base_model", "model"):
        child = getattr(model, attr, None)
        if child is None or child is model or not hasattr(child, "forward"):
            continue
        # Descend only if the child owns the head: a bare *ForCausalLM also has .model, its decoder body.
        if not _module_returns_logits(child):
            continue
        return child
    return model


def _model_supports_unsloth_return_hidden_states(model):
    target_model = _grpo_hidden_states_wrap_target(model)
    for candidate in (model, target_model):
        if candidate is None:
            continue
        if getattr(candidate, _UNSLOTH_RETURN_HIDDEN_STATES_SUPPORT_MARKER, False):
            return True
        if getattr(type(candidate), _UNSLOTH_RETURN_HIDDEN_STATES_SUPPORT_MARKER, False):
            return True
    # A fast CausalLM forward may have registered itself as returning hidden states.
    return _unsloth_forward_returns_hidden_states(model)


def _drop_forward_kwargs_consumed_positionally(forward_signature, args, kwargs):
    if len(args) == 0 or len(kwargs) == 0:
        return kwargs

    consumed_names = []
    for parameter in forward_signature.parameters.values():
        if parameter.kind == inspect.Parameter.VAR_POSITIONAL:
            break
        if parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            consumed_names.append(parameter.name)
        if len(consumed_names) >= len(args):
            break

    if len(consumed_names) == 0:
        return kwargs

    kwargs = dict(kwargs)
    for name in consumed_names:
        kwargs.pop(name, None)
    return kwargs


def _get_num_logits_to_keep(forward_signature, args, kwargs):
    try:
        bound = forward_signature.bind_partial(*args, **kwargs)
        arguments = bound.arguments
        num_logits_to_keep = arguments.get("num_logits_to_keep", 0) or 0
        logits_to_keep = arguments.get("logits_to_keep", 0) or 0
        for parameter in forward_signature.parameters.values():
            if parameter.kind != inspect.Parameter.VAR_KEYWORD:
                continue
            extra_kwargs = arguments.get(parameter.name, {})
            num_logits_to_keep = max(
                num_logits_to_keep,
                extra_kwargs.get("num_logits_to_keep", 0) or 0,
            )
            logits_to_keep = max(
                logits_to_keep,
                extra_kwargs.get("logits_to_keep", 0) or 0,
            )
            break
        return max(num_logits_to_keep, logits_to_keep)
    except TypeError:
        logger.debug(
            "Unsloth: Could not bind forward arguments for GRPO hidden-state fallback.",
            exc_info = True,
        )

    num_logits_to_keep = kwargs.get("num_logits_to_keep", 0) or 0
    logits_to_keep = kwargs.get("logits_to_keep", 0) or 0
    return max(num_logits_to_keep, logits_to_keep)


def _warn_grpo_hidden_states_fallback_once(model, message):
    # The degraded flag is per call: a forward may fail only for some batches, so it must not be sticky.
    setattr(model, _UNSLOTH_GRPO_HIDDEN_STATES_DEGRADED_ATTR, True)
    if getattr(model, _UNSLOTH_GRPO_HIDDEN_STATES_WARNING_ATTR, False):
        return
    setattr(model, _UNSLOTH_GRPO_HIDDEN_STATES_WARNING_ATTR, True)
    logger.warning(message)


def _note_grpo_hidden_states_success(model):
    setattr(model, _UNSLOTH_GRPO_HIDDEN_STATES_DEGRADED_ATTR, False)


def _minimise_logits_kwarg(forward_signature, args, forward_kwargs):
    """Asks for the logits of 1 position, not 0: 0 means all of them. A forward given labels needs real logits."""
    if forward_kwargs.get("labels") is not None:
        return None
    try:
        bound = forward_signature.bind_partial(*args, **forward_kwargs)
    except TypeError:
        return None
    # Labels passed positionally land in bound.arguments, never in forward_kwargs.
    if bound.arguments.get("labels") is not None:
        return None
    accepts_var_keyword = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in forward_signature.parameters.values()
    )
    for name in ("logits_to_keep", "num_logits_to_keep"):
        declared = name in forward_signature.parameters
        if not declared and not accepts_var_keyword:
            continue
        # If name was passed positionally, adding it by keyword is a TypeError; give up, do not try the next name.
        if name in bound.arguments and name not in forward_kwargs:
            return None
        forward_kwargs[name] = 1
        return name
    return None


def _drop_spare_hidden_states(outputs):
    """ModelOutput.__setattr__ skips the mapping unless the value is not None, so the dict entry is set directly."""
    try:
        if isinstance(outputs, collections.OrderedDict) and "hidden_states" in outputs:
            collections.OrderedDict.__setitem__(outputs, "hidden_states", None)
            object.__setattr__(outputs, "hidden_states", None)
        elif isinstance(outputs, dict) and "hidden_states" in outputs:
            outputs["hidden_states"] = None
        elif hasattr(outputs, "hidden_states"):
            outputs.hidden_states = None
    except Exception:
        logger.debug(
            "Unsloth: could not drop spare GRPO hidden states.",
            exc_info = True,
        )


def _replace_outputs_logits(outputs, hidden_states):
    if hasattr(outputs, "logits"):
        outputs.logits = hidden_states
        return outputs
    if isinstance(outputs, dict):
        outputs["logits"] = hidden_states
        return outputs
    if isinstance(outputs, tuple) and len(outputs) != 0:
        return (hidden_states,) + tuple(outputs[1:])
    raise TypeError(f"Unsupported output type for GRPO hidden-state fallback: {type(outputs)}")


# Sticky per model: its head input is not a hidden_states[-1] we can reproduce, so calls return real logits.
_UNSLOTH_GRPO_HIDDEN_STATES_UNSAFE_ATTR = "_unsloth_grpo_hidden_states_unsafe"
_UNSLOTH_GRPO_HIDDEN_STATES_VERIFIED_ATTR = "_unsloth_grpo_hidden_states_verified"
# Train/eval modes in which the forward itself returned the head input as .logits.
_UNSLOTH_GRPO_HIDDEN_STATES_RETURNS_HEAD_INPUT_ATTR = (
    "_unsloth_grpo_hidden_states_returns_head_input"
)


def _grpo_pre_head_hidden_divisor(model):
    """MiniCPM3 divides by logits_scaling before lm_head; hidden_states[-1] lacks it, except in compiled forwards."""
    for config in _unsloth_text_configs(getattr(model, "config", None)):
        if getattr(config, "model_type", None) == "minicpm3":
            scaling = getattr(config, "logits_scaling", None)
            return float(scaling) if scaling else None
    return None


def _grpo_hidden_states_reproduce_logits(model, hidden_states, logits):
    """Whether the head on our hidden states gives the forward's last-position logits; None if it cannot be checked."""
    get_output_embeddings = getattr(model, "get_output_embeddings", None)
    head = get_output_embeddings() if callable(get_output_embeddings) else None
    # Only its shape, dtype and device are read; `.weight` would decode a packed GGUF head.
    weight = getattr(head, "unsloth_scoring_weight", lambda: getattr(head, "weight", None))()
    if isinstance(weight, torch.Tensor) and weight.dim() == 2:
        config = _unsloth_get_model_config(model)
        for holder in (config, getattr(config, "text_config", None)):
            unpadded = getattr(holder, "unpadded_vocab_size", None)
            if type(unpadded) is int and 0 < unpadded < weight.shape[0]:
                return False
    if (
        detect_logit_transforms is None
        or not isinstance(weight, torch.Tensor)
        or weight.is_meta
        or not isinstance(logits, torch.Tensor)
        or logits.shape[-1] != weight.shape[0]
        or hidden_states.shape[-1] != weight.shape[-1]
    ):
        return None
    transforms = detect_logit_transforms(_unsloth_get_model_config(model))
    with torch.no_grad():
        # A dispatched model's top-level hook returns hidden states on the input device, not the head's.
        got = head(hidden_states[..., -1:, :].to(device = weight.device, dtype = weight.dtype)).float()
        if transforms["logit_scale_multiply"]:
            got = got * float(transforms["logit_scale_multiply"])
        if transforms["logit_scale_divide"]:
            got = got / float(transforms["logit_scale_divide"])
        if transforms["logit_softcapping"]:
            cap = float(transforms["logit_softcapping"])
            got = cap * torch.tanh(got / cap)
        want = logits[..., -1:, :].float().to(got.device)
        tolerance = 5e-2 * float(want.abs().max()) + 1e-3
        return bool(float((got - want).abs().max()) <= tolerance)


def _grpo_head_input_match_is_decisive(model, hidden_states):
    """Whether .logits == last hidden state proves a returned head input; a square head can map it to itself."""
    get_output_embeddings = getattr(model, "get_output_embeddings", None)
    head = get_output_embeddings() if callable(get_output_embeddings) else None
    weight = getattr(head, "unsloth_scoring_weight", lambda: getattr(head, "weight", None))()
    if not isinstance(weight, torch.Tensor) or weight.is_meta or weight.ndim != 2:
        return False
    if weight.shape[0] != hidden_states.shape[-1]:
        return True
    return _grpo_hidden_states_reproduce_logits(model, hidden_states, hidden_states) is False


def _cp_last_hidden_state_only(target_model, original_forward, kwargs):
    # CP gathers each hidden state to full length; keep only the last if others are unrequested and unread.
    import sys
    from contextlib import nullcontext

    module = sys.modules.get("unsloth.context_parallel")
    scope = getattr(module, "last_hidden_state_scope", None)
    if scope is None:
        return nullcontext(None)
    requested = kwargs.get("output_hidden_states")
    if requested is None:
        requested = getattr(getattr(target_model, "config", None), "output_hidden_states", False)
    # Always open a scope: it hides an enclosing forward's selection, and rank-local verdicts go into the CP vote.
    return scope(target_model, original_forward, requested = bool(requested))


def _install_grpo_hidden_states_forward_wrapper(model):
    if model is None or getattr(model, _UNSLOTH_GRPO_HIDDEN_STATES_WRAPPED_ATTR, False):
        return False
    if _model_supports_unsloth_return_hidden_states(model):
        return False

    target_model = _grpo_hidden_states_wrap_target(model)
    if getattr(target_model, _UNSLOTH_GRPO_HIDDEN_STATES_WRAPPED_ATTR, False):
        setattr(model, _UNSLOTH_GRPO_HIDDEN_STATES_WRAPPED_ATTR, True)
        return False

    original_forward = target_model.forward
    forward_signature = inspect.signature(original_forward)
    model_name = type(target_model).__name__
    divisor = _grpo_pre_head_hidden_divisor(target_model)

    def wrapped_forward(*args, **kwargs):
        # accelerate rebinds the forward as MethodType, so the module may arrive as a leading positional argument.
        while len(args) != 0 and args[0] is target_model:
            args = args[1:]
        if os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") != "1" or getattr(
            target_model, _UNSLOTH_GRPO_HIDDEN_STATES_UNSAFE_ATTR, False
        ):
            setattr(target_model, _UNSLOTH_GRPO_HIDDEN_STATES_DEGRADED_ATTR, True)
            return original_forward(*args, **kwargs)

        # Copy: the helper may return kwargs itself, and mutating it would poison the fallback calls.
        forward_kwargs = dict(
            _drop_forward_kwargs_consumed_positionally(forward_signature, args, kwargs)
        )
        num_logits_to_keep = _get_num_logits_to_keep(forward_signature, args, forward_kwargs)
        # The caller's own arguments, for the re-run that returns real logits.
        caller_kwargs = dict(forward_kwargs)
        forward_kwargs["output_hidden_states"] = True
        forward_kwargs["return_dict"] = True
        logits_kwarg = _minimise_logits_kwarg(
            forward_signature,
            args,
            forward_kwargs,
        )

        def rejected_hidden_states(message):
            return "output_hidden_states" in message or "return_dict" in message

        def forward_without_hidden_states():
            _warn_grpo_hidden_states_fallback_once(
                target_model,
                f"Unsloth: GRPO fallback could not request hidden states for unsupported model {model_name}; using logits directly.",
            )
            return original_forward(*args, **kwargs)

        try:
            with _cp_last_hidden_state_only(target_model, original_forward, kwargs) as selection:
                outputs = original_forward(*args, **forward_kwargs)
        except TypeError as error:
            message = str(error)
            if logits_kwarg is None or logits_kwarg not in message:
                if not rejected_hidden_states(message):
                    raise
                return forward_without_hidden_states()
            # The forward can refuse the logits limiter although its signature accepts it: retry without it.
            forward_kwargs.pop(logits_kwarg, None)
            logits_kwarg = None
            try:
                with _cp_last_hidden_state_only(
                    target_model, original_forward, kwargs
                ) as selection:
                    outputs = original_forward(*args, **forward_kwargs)
            except TypeError as retry_error:
                if not rejected_hidden_states(str(retry_error)):
                    raise
                return forward_without_hidden_states()

        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is None or len(hidden_states) == 0:
            _warn_grpo_hidden_states_fallback_once(
                target_model,
                f"Unsloth: GRPO fallback did not receive hidden states for unsupported model {model_name}; using logits directly.",
            )
            if logits_kwarg is None:
                # The caller gets this object, so never return one whose hidden states were cut to the last.
                if selection is not None and selection.truncated:
                    return original_forward(*args, **forward_kwargs)
                return outputs
            # These logits were cut to one position, so re-run with the caller's own arguments.
            del outputs
            return original_forward(*args, **caller_kwargs)

        hidden_states = hidden_states[-1]
        if divisor is not None:
            hidden_states = hidden_states / divisor
        # A forward may already return the head input as .logits; with a square head the check would call it unsafe.
        verified = getattr(target_model, _UNSLOTH_GRPO_HIDDEN_STATES_VERIFIED_ATTR, None)
        mode = bool(getattr(target_model, "training", False))
        head_input_modes = getattr(
            target_model, _UNSLOTH_GRPO_HIDDEN_STATES_RETURNS_HEAD_INPUT_ATTR, ()
        )
        returned_head_input = mode in head_input_modes
        if verified is None and not returned_head_input:
            native = getattr(outputs, "logits", None)
            returned_head_input = (
                isinstance(native, torch.Tensor)
                and native.ndim == hidden_states.ndim
                and native.shape[-1] == hidden_states.shape[-1]
                and native.shape[-2] >= 1
                and torch.equal(
                    native[..., -1:, :], hidden_states[..., -1:, :].to(device = native.device)
                )
            )
            if returned_head_input and _grpo_head_input_match_is_decisive(
                target_model, hidden_states[..., -1:, :]
            ):
                setattr(
                    target_model,
                    _UNSLOTH_GRPO_HIDDEN_STATES_RETURNS_HEAD_INPUT_ATTR,
                    frozenset(head_input_modes) | {mode},
                )
        # A head input we do not reproduce would silently train a different objective.
        if not returned_head_input and verified is None:
            verdict = _grpo_hidden_states_reproduce_logits(
                target_model, hidden_states, getattr(outputs, "logits", None)
            )
            if verdict is not None:
                setattr(target_model, _UNSLOTH_GRPO_HIDDEN_STATES_VERIFIED_ATTR, verdict)
            if verdict is False:
                setattr(target_model, _UNSLOTH_GRPO_HIDDEN_STATES_UNSAFE_ATTR, True)
                logger.warning(
                    f"Unsloth: {model_name}'s head input is not its last hidden state; GRPO will use its full logits instead."
                )
                setattr(target_model, _UNSLOTH_GRPO_HIDDEN_STATES_DEGRADED_ATTR, True)
                del outputs, hidden_states
                return original_forward(*args, **kwargs)
        if num_logits_to_keep != 0:
            hidden_states = hidden_states[:, -num_logits_to_keep:, :]
        # accelerate's AlignDevicesHook copies every returned tensor to the input device, so drop the unused layers.
        _drop_spare_hidden_states(outputs)
        _note_grpo_hidden_states_success(target_model)
        return _replace_outputs_logits(outputs, hidden_states)

    # generate() reads this signature; functools.wraps would let accelerate unwrap and drop this wrapper.
    wrapped_forward.__signature__ = forward_signature
    for _attribute in ("__name__", "__qualname__", "__doc__", "__module__"):
        try:
            setattr(wrapped_forward, _attribute, getattr(original_forward, _attribute))
        except Exception:
            pass
    wrapped_forward._unsloth_grpo_hidden_states_forward_wrapped = True
    wrapped_forward._unsloth_wrapped_forward = original_forward
    target_model.forward = wrapped_forward
    setattr(target_model, _UNSLOTH_GRPO_HIDDEN_STATES_WRAPPED_ATTR, True)
    setattr(model, _UNSLOTH_GRPO_HIDDEN_STATES_WRAPPED_ATTR, True)
    return True


def _calls_the_trained_model(model, trained):
    if not isinstance(model, torch.nn.Module) or not isinstance(trained, torch.nn.Module):
        return False
    if (
        model is trained
        or any(True for _ in model.children())
        or any(True for _ in model.parameters())
    ):
        return False
    try:
        head = model.get_output_embeddings()
    except Exception:
        return False
    inside = {id(module) for module in trained.modules()}
    # object.__setattr__ modules are not children; a held one outside the trained model is a teacher of its own.
    held = [value for value in vars(model).values() if isinstance(value, torch.nn.Module)]
    return id(head) in inside and all(id(module) in inside for module in held)


def _wrap_grpo_hidden_states_fallback(trainer_cls, attributes = ("model", "ref_model")):
    original_init = trainer_cls.__init__
    if getattr(original_init, "_unsloth_grpo_hidden_states_init_wrapped", False):
        return

    def wrapped_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        for attribute in attributes:
            model = getattr(self, attribute, None)
            # The trained model already returns the head input; a wrapper would find no hidden states and rerun it.
            if not _calls_the_trained_model(model, getattr(self, "model", None)):
                _install_grpo_hidden_states_forward_wrapper(model)

    wrapped_init._unsloth_grpo_hidden_states_init_wrapped = True
    trainer_cls.__init__ = wrapped_init


_UNSLOTH_DDP_GRAD_FORWARD_ATTR = "_unsloth_ddp_forward_with_grad"


def _unsloth_find_ddp(model):
    seen = 0
    while model is not None and seen < 4:
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            return model
        model = getattr(model, "_orig_mod", None)
        seen += 1
    return None


def _unsloth_note_ddp_forward(module, args):
    if torch.is_grad_enabled():
        setattr(module, _UNSLOTH_DDP_GRAD_FORWARD_ATTR, True)


def _unsloth_average_gradients(ddp, bucket_bytes = 64 << 20):
    """Averages trainable grads like DDP; a grad on any rank is zero-filled elsewhere so collectives match."""
    import torch.distributed as dist

    group = ddp.process_group
    world_size = dist.get_world_size(group)
    # DDP never reduces its ignored parameters: expert parallel keeps different experts there on each rank.
    ignored = getattr(ddp, "parameters_to_ignore", None) or ()
    params = [p for n, p in ddp.module.named_parameters() if p.requires_grad and n not in ignored]
    if world_size <= 1 or len(params) == 0:
        return
    device = params[0].device
    present = torch.tensor([p.grad is not None for p in params], dtype = torch.uint8, device = "cpu")
    # A pageable copy to CUDA drains the stream; pinned with non_blocking does not.
    if device.type == "cuda":
        try:
            present = present.pin_memory().to(device, non_blocking = True)
        except RuntimeError:
            # Pinning can fail (pinned limit, WSL); a pageable copy carries the same mask.
            present = present.to(device)
    else:
        present = present.to(device)
    dist.all_reduce(present, op = dist.ReduceOp.MAX, group = group)
    buckets = {}
    for p, has_grad in zip(params, present.tolist()):
        if not has_grad:
            continue
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        buckets.setdefault((p.grad.device, p.grad.dtype), []).append(p.grad)
    for grads in buckets.values():
        start = 0
        while start < len(grads):
            stop, size = start, 0
            while stop < len(grads) and (
                stop == start
                or size + grads[stop].numel() * grads[stop].element_size() <= bucket_bytes
            ):
                size += grads[stop].numel() * grads[stop].element_size()
                stop += 1
            chunk = grads[start:stop]
            if len(chunk) == 1 and chunk[0].is_contiguous():
                # Reduce in place: a lone gradient can be far larger than the bucket (a full-vocab head).
                dist.all_reduce(chunk[0], group = group)
                chunk[0].div_(world_size)
                start = stop
                continue
            flat = torch.cat([g.reshape(-1) for g in chunk])
            dist.all_reduce(flat, group = group)
            flat.div_(world_size)
            pieces = [
                x.view_as(g) for x, g in zip(torch.split(flat, [g.numel() for g in chunk]), chunk)
            ]
            # The fused copy needs matching strides: one mismatch slows the whole list.
            dst, src = [], []
            for g, x in zip(chunk, pieces):
                if g.stride() == x.stride():
                    dst.append(g)
                    src.append(x)
                else:
                    g.copy_(x)
            foreach_copy = getattr(torch, "_foreach_copy_", None)
            try:
                if foreach_copy is None:
                    raise NotImplementedError
                if dst:
                    foreach_copy(dst, src)
            except (RuntimeError, NotImplementedError, TypeError):
                # Private op: a torch build may lack or reject it.
                for g, x in zip(dst, src):
                    g.copy_(x)
            start = stop


def _wrap_grpo_ddp_gradient_sync(trainer_cls):
    """grpo_accumulated_loss runs the unwrapped model, so DDP never all-reduces its gradients."""
    original_training_step = method_to_wrap(trainer_cls, "training_step")
    if getattr(original_training_step, "_unsloth_grpo_ddp_sync_wrapped", False):
        return

    def training_step(self, model, *args, **kwargs):
        ddp = _unsloth_find_ddp(model)
        if ddp is None:
            device_map = getattr(model, "hf_device_map", None)
            if isinstance(device_map, dict) and len(_accelerator_indices(device_map)) > 1:
                # Concurrent multi-GPU replays race the compiler's trace state and shared activation buffers.
                with torch.autograd.grad_mode.set_multithreading_enabled(False):
                    return original_training_step(self, model, *args, **kwargs)
        else:
            if not getattr(ddp, "_unsloth_ddp_forward_hooked", False):
                ddp.register_forward_pre_hook(_unsloth_note_ddp_forward)
                ddp._unsloth_ddp_forward_hooked = True
            setattr(ddp, _UNSLOTH_DDP_GRAD_FORWARD_ATTR, False)
        loss = original_training_step(self, model, *args, **kwargs)
        # require_backward_grad_sync is False inside no_sync(): average only where DDP would reduce.
        if (
            ddp is not None
            and ddp.require_backward_grad_sync
            and not getattr(ddp, _UNSLOTH_DDP_GRAD_FORWARD_ATTR, False)
        ):
            _unsloth_average_gradients(ddp)
        return loss

    training_step._unsloth_grpo_ddp_sync_wrapped = True
    trainer_cls.training_step = training_step


def _backport_vision_dataset_gate(RLTrainer_source):
    """TRL 0.22.x keys vision paths off _is_vlm alone, which breaks a VLM fine-tuned on text-only data."""
    if 'self._is_vision_dataset = "image" in dataset_sample' in RLTrainer_source:
        return RLTrainer_source
    anchor = "        dataset_sample = next(iter(train_dataset))\n"
    if anchor not in RLTrainer_source:
        return RLTrainer_source

    RLTrainer_source = RLTrainer_source.replace(
        anchor,
        anchor + "        # Unsloth: back-port of TRL 0.24.0's dataset-based check, so a\n"
        "        # text-only fine-tune of a VLM is prepared and collated as text.\n"
        '        self._is_vision_dataset = "image" in dataset_sample or "images" in dataset_sample\n',
        1,
    )
    RLTrainer_source = RLTrainer_source.replace(
        "if data_collator is None and not self._is_vlm:",
        "if data_collator is None and not (self._is_vlm and self._is_vision_dataset):",
    )
    RLTrainer_source = RLTrainer_source.replace(
        "elif data_collator is None and self._is_vlm:",
        "elif data_collator is None and self._is_vlm and self._is_vision_dataset:",
    )
    RLTrainer_source = RLTrainer_source.replace(
        'args.dataset_kwargs.get("skip_prepare_dataset", False) or self._is_vlm',
        'args.dataset_kwargs.get("skip_prepare_dataset", False)'
        " or (self._is_vlm and self._is_vision_dataset)",
    )
    return RLTrainer_source


def _patch_ppo_policy_value_wrapper(module):
    # TRL < 1.0: PolicyAndValueWrapper lacks gradient checkpointing toggles; same fix as huggingface/trl#5245.
    wrapper = getattr(module, "PolicyAndValueWrapper", None)
    if wrapper is None:
        trainer_class = getattr(module, "PPOTrainer", None)
        wrapper = getattr(
            sys.modules.get(getattr(trainer_class, "__module__", "")),
            "PolicyAndValueWrapper",
            None,
        )
    if wrapper is None or hasattr(wrapper, "gradient_checkpointing_disable"):
        return

    def gradient_checkpointing_enable(self, **kwargs):
        self.policy.gradient_checkpointing_enable(**kwargs)
        self.is_gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        self.policy.gradient_checkpointing_disable()
        self.is_gradient_checkpointing = False

    wrapper.gradient_checkpointing_enable = gradient_checkpointing_enable
    wrapper.gradient_checkpointing_disable = gradient_checkpointing_disable


# Maps trainer_file to the error of its last failed build, so a later refusal can name the cause.
PATCHED_TRAINER_BUILD_ERRORS = {}


# Only SFT scores a packed GGUF lm_head by vocab chunks; other trainers must decode it once up front.
_PACKED_HEAD_TRAINERS = frozenset(("sft_trainer", "iterative_sft_trainer"))
_SHARED_PACKED_HEAD_TRAINERS = frozenset(("grpo_trainer",))


def _densify_packed_head_check(trainer_file, trainer_name, trainer_parameters):
    if trainer_file in _PACKED_HEAD_TRAINERS:
        return ""
    names = [name for name in ("model", "ref_model", "teacher_model") if name in trainer_parameters]
    if "model" not in names:
        return ""
    shared = ""
    if trainer_file in _SHARED_PACKED_HEAD_TRAINERS:
        shared = (
            "if _unsloth_densify_packed_heads is not None:\n"
            "    from unsloth.models.gguf_packed_head import share_packed_output_head as _unsloth_share_packed_head\n"
            "    if _unsloth_share_packed_head(model, args):\n"
            "        _unsloth_densify_packed_heads = None\n"
        )
    return (
        "try:\n"
        "    from unsloth.models.gguf_packed_head import densify_packed_output_heads as _unsloth_densify_packed_heads\n"
        "except ImportError:\n"
        "    _unsloth_densify_packed_heads = None\n"
        f"{shared}"
        "if _unsloth_densify_packed_heads is not None:\n"
        f"    _unsloth_densify_packed_heads({', '.join(names)}, reason = 'the {trainer_name} loss scores a dense lm_head')\n"
    )


def _patch_trl_rl_trainers(trainer_file = "grpo_trainer"):
    from .._same_trainer import several_ranks, trainer_class_of, watch_trainer_class
    import trl.trainer

    def found():
        if not several_ranks():
            return None
        try:
            return trainer_class_of(getattr(trl.trainer, trainer_file), trainer_file)
        except Exception:
            return None

    before, error = found(), None
    try:
        return _patch_trl_rl_trainers_impl(trainer_file)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        PATCHED_TRAINER_BUILD_ERRORS[trainer_file] = error
        # Warning, not info: the run silently falls back to TRL's trainer and loses Unsloth's fixes.
        logger.warning_once(
            f"Unsloth: Could not build the patched trl.trainer.{trainer_file}, "
            f"so training will use trl's own trainer instead: "
            f"{type(e).__name__}: {e}"
        )
        return
    finally:
        watch_trainer_class(before, trainer_file, error)
        if error is None:
            watch_trainer_class(found(), trainer_file)


# Zoo's sft_prepare_dataset drops main_process_first; this restores it under DDP for file-backed splits.
_SFT_PREPARE_DATASET_PATTERN = r"([ \t]*)train_dataset = self\._prepare_dataset\("
_SFT_PREPARE_DATASET_REPLACEMENT = (
    r"\1self._unsloth_model_ref = model\n"
    r"\1try:\n"
    r"\1    from unsloth_zoo.dataset_utils import rank_zero_first_prepare as _unsloth_rank_zero_first_prepare\n"
    r"\1    self._prepare_dataset = _unsloth_rank_zero_first_prepare(self._prepare_dataset)\n"
    r"\1except ImportError:\n"
    r"\1    pass\n"
    r"\1from unsloth.models._rows_a_run_reads import prepare_rows_on_request as _unsloth_prepare_rows_on_request\n"
    r"\1train_dataset = _unsloth_prepare_rows_on_request(self, self._prepare_dataset)("
)


def _route_default_gradient_checkpointing(arguments, call_args):
    """transformers >= 5.23 warns if only gradient_checkpointing is set, so move its default to the new name."""
    if not (
        re.search(r"\bactivation_checkpointing\b", call_args)
        and re.search(r"\bgradient_checkpointing\b", call_args)
    ):
        return arguments, ""
    new_default = re.search(r"\bactivation_checkpointing = ([^,\n]+),\n", arguments)
    if new_default is None or new_default.group(1).strip() != "None":
        return arguments, ""
    old_default = re.search(r"\bgradient_checkpointing = ([^,\n]+),\n", arguments)
    if old_default is None or old_default.group(1).strip() == "None":
        return arguments, ""
    default = old_default.group(1).strip()
    arguments = (
        arguments[: old_default.start()]
        + "gradient_checkpointing = None,\n"
        + arguments[old_default.end() :]
    )
    extra_args = (
        "if gradient_checkpointing is None and activation_checkpointing is None:\n"
        f"    activation_checkpointing = {default}\n"
    )
    return arguments, extra_args


def _patch_trl_rl_trainers_impl(trainer_file = "grpo_trainer"):
    import trl
    import trl.trainer

    try:
        trainer = eval(f"trl.trainer.{trainer_file}")
    except Exception as error:
        logger.info(f"Unsloth: Could not import trl.trainer.{trainer_file}: {error}")
        return

    if trainer_file == "ppo_trainer":
        _patch_ppo_policy_value_wrapper(trainer)

    name = [
        x
        for x in dir(trainer)
        if x.endswith("Trainer")
        and x != "Trainer"
        and not x.startswith("_")
        and trainer_file.split("_")[0] in x.lower()
    ]
    config = [
        x
        for x in dir(trainer)
        if x.endswith("Config")
        and x != "Config"
        and not x.startswith("_")
        and trainer_file.split("_")[0] in x.lower()
    ]
    if len(name) != 1:
        logger.info(
            f"Unsloth: Could not find Trainer class in trl.trainer.{trainer_file}. Found: {name}"
        )
        return
    if len(config) != 1:
        # TRL 0.26+: the Config may be in a *_config.py module or in the module of a parent trainer.
        config_module_name = trainer_file.replace("_trainer", "_config")
        try:
            config_mod = eval(f"trl.trainer.{config_module_name}")
            config = [
                x
                for x in dir(config_mod)
                if x.endswith("Config")
                and x != "Config"
                and not x.startswith("_")
                and trainer_file.split("_")[0] in x.lower()
            ]
        except Exception:
            pass
    if len(config) != 1 and len(name) == 1:
        try:
            _temp_cls = eval(f"trl.trainer.{trainer_file}.{name[0]}")
            for _parent in _temp_cls.__mro__[1:]:
                if _parent is object:
                    continue
                _parent_mod = inspect.getmodule(_parent)
                if _parent_mod is None or _parent_mod.__name__ == f"trl.trainer.{trainer_file}":
                    continue
                config = [
                    x
                    for x in dir(_parent_mod)
                    if x.endswith("Config")
                    and x != "Config"
                    and not x.startswith("_")
                    and trainer_file.split("_")[0] in x.lower()
                ]
                if len(config) == 1:
                    break
        except Exception:
            pass
    if len(config) != 1:
        logger.info(
            f"Unsloth: Could not find Config class in trl.trainer.{trainer_file}. Found: {config}"
        )
        return

    RLTrainer_name = name[0]
    RLConfig_name = config[0]
    try:
        RLTrainer = eval(f"trl.trainer.{trainer_file}.{RLTrainer_name}")
    except Exception as e:
        logger.info(
            f"Unsloth: Could not load {RLTrainer_name} from trl.trainer.{trainer_file}: {e}"
        )
        return
    if getattr(RLTrainer, "_unsloth_cpu", False):
        # Unsloth's CPU backend (no accelerator found) runs TRL's own trainer behind unsloth_zoo.cpu's defaults
        # subclass by design; that subclass has no readable source, so building from it would only fail.
        PATCHED_TRAINER_BUILD_ERRORS[trainer_file] = (
            "the CPU backend keeps TRL's own trainer (no GPU was found)"
        )
        logger.info(
            f"Unsloth: CPU backend: trl.trainer.{trainer_file} keeps TRL's own {RLTrainer_name} "
            "with unsloth_zoo.cpu's defaults."
        )
        return
    _config_resolved_module = None
    try:
        RLConfig = eval(f"trl.trainer.{trainer_file}.{RLConfig_name}")
    except Exception:
        try:
            config_module_name = trainer_file.replace("_trainer", "_config")
            RLConfig = eval(f"trl.trainer.{config_module_name}.{RLConfig_name}")
        except Exception:
            _config_loaded = False
            try:
                _temp_cls = eval(f"trl.trainer.{trainer_file}.{name[0]}")
                for _parent in _temp_cls.__mro__[1:]:
                    if _parent is object:
                        continue
                    _parent_mod = inspect.getmodule(_parent)
                    if _parent_mod is None or _parent_mod.__name__ == f"trl.trainer.{trainer_file}":
                        continue
                    if hasattr(_parent_mod, RLConfig_name):
                        RLConfig = getattr(_parent_mod, RLConfig_name)
                        _config_resolved_module = _parent_mod
                        _config_loaded = True
                        break
            except Exception:
                pass
            if not _config_loaded:
                logger.info(f"Unsloth: Could not load {RLConfig_name}")
                return

    if RLTrainer.__name__.startswith("Unsloth"):
        print(f"Unsloth: {RLTrainer.__name__} is already patched.")
        return
    if _is_unsloth_patched_config(RLConfig):
        print(f"Unsloth: {RLConfig.__name__} is already patched.")
        return

    # TRL 0.26+: trl.trainer classes may be thin shims whose real parent lives in trl.experimental.
    _trainer_resolved_module = None
    _trainer_src = _config_src = None
    _trainer_src_of = RLTrainer
    _config_src_of = RLConfig
    try:
        _trainer_src = _class_source(RLTrainer)
        _trainer_module = inspect.getmodule(RLTrainer)
        _trainer_module_src = inspect.getsource(_trainer_module) if _trainer_module else ""
        if not RLTrainer.__module__.startswith("trl.experimental.") and (
            "trl.experimental" in _trainer_src or "trl.experimental" in _trainer_module_src
        ):
            for _parent in RLTrainer.__mro__[1:]:
                if _parent is object:
                    continue
                _parent_mod = inspect.getmodule(_parent)
                if _parent_mod is None:
                    continue
                if "trl.experimental" in _parent_mod.__name__:
                    RLTrainer = _parent
                    _trainer_resolved_module = _parent_mod
                    break
    except Exception:
        pass

    try:
        _config_src = _class_source(RLConfig)
        _config_module = inspect.getmodule(RLConfig)
        _config_module_src = inspect.getsource(_config_module) if _config_module else ""
        if not RLConfig.__module__.startswith("trl.experimental.") and (
            "trl.experimental" in _config_src or "trl.experimental" in _config_module_src
        ):
            for _parent in RLConfig.__mro__[1:]:
                if _parent is object:
                    continue
                _parent_mod = inspect.getmodule(_parent)
                if _parent_mod is None:
                    continue
                if "trl.experimental" in _parent_mod.__name__:
                    RLConfig = _parent
                    break
    except Exception:
        pass

    if _trainer_src is None or RLTrainer is not _trainer_src_of:
        _trainer_src = _class_source(RLTrainer)
    old_RLTrainer_source = _trainer_src
    if _config_src is None or RLConfig is not _config_src_of:
        _config_src = _class_source(RLConfig)
    old_RLConfig_source = _config_src

    if _trainer_resolved_module is not None:
        all_imports = dir(_trainer_resolved_module)
    elif _config_resolved_module is not None:
        all_imports = dir(_config_resolved_module)
    else:
        all_imports = dir(trainer)
    imports = [x for x in all_imports if not x.startswith("__")]

    EMPTY = inspect.Parameter.empty
    processed = []
    for RLobject in [RLTrainer, RLConfig]:
        parameters = inspect.signature(RLobject.__init__).parameters
        types = (
            bool,
            type(None),
            int,
            float,
            str,
        )
        arguments = ["self"]
        call_args = []
        for k, v in parameters.items():
            if k == "self":
                continue
            v = v.default
            if v is EMPTY:
                arguments.append(k)
            elif type(v) is str:
                # repr: a newline, quote or backslash must survive in the generated source.
                arguments.append(f"{k} = {v!r}")
            # optimizers = (None, None): without it, every later argument given by position moves up by one.
            elif type(v) in types or (type(v) is tuple and v == (None, None)):
                arguments.append(f"{k} = {v}")
            else:
                continue
            call_args.append(f"{k} = {k}")
        arguments = f"\n{' ' * 8}" + f",\n{' ' * 8}".join(arguments)
        call_args = f"\n{' ' * 12}" + f",\n{' ' * 12}".join(call_args)
        processed.append(
            (
                arguments,
                call_args,
            )
        )

    arguments, call_args = processed[0]
    RLTrainer_post = ""

    if "tokenizer" not in parameters and "processing_class" in parameters:
        arguments += f",\n{' ' * 8}tokenizer = None"
        call_args = call_args.replace(
            "processing_class = processing_class",
            "processing_class = tokenizer if tokenizer is not None else processing_class",
        )

    extra_args = ""
    if "args" in call_args and "model" in call_args:
        mixed_precision = (
            "_unsloth_precision_requested = tuple(getattr(args, k, False) for k in ('fp16', 'bf16', 'fp16_full_eval', 'bf16_full_eval'))\n"
            "use_bf16 = getattr(args, 'bf16', False)\n"
            "if type(use_bf16) is not bool: use_bf16 = False\n"
            "use_fp16 = getattr(args, 'fp16', False)\n"
            "if type(use_fp16) is not bool: use_fp16 = False\n"
            "force_float32 = False\n"
            # The torch.cuda check is the fallback for older unsloth_zoo.
            "try:\n"
            "    from unsloth_zoo.device_type import device_is_bf16_supported as _bf16_supported\n"
            "except Exception:\n"
            "    _bf16_supported = torch.cuda.is_bf16_supported\n"
            "try:\n"
            "    from unsloth_zoo.device_type import DEVICE_TYPE as _unsloth_device_type\n"
            "except Exception:\n"
            "    _unsloth_device_type = None\n"
            # Stamped by from_pretrained: the env is process wide, so a later load could change it.
            "full_finetuning = getattr(model, '_unsloth_full_finetuning', None)\n"
            "if full_finetuning is None: full_finetuning = os.environ.get('UNSLOTH_ENABLE_FULL_FINETUNING', '0') == '1'\n"
            # Read from the model: a process-wide env would let an earlier forced load answer for this one.
            "from unsloth.models._utils import _model_forced_float32\n"
            "model_forced_float32 = _model_forced_float32(model)\n"
            "if model_forced_float32 and not (full_finetuning and _bf16_supported()):\n"
            "    print('Unsloth: Switching to float32 training since model cannot work with float16')\n"
            "    force_float32 = True\n"
            "mixed_precision_dtype = os.environ.get('UNSLOTH_MIXED_PRECISION', 'float32')\n"
            "dtype = getattr(model.config, 'dtype', None) or getattr(model.config, 'torch_dtype', None)\n"
            "if dtype is None: dtype = model.get_input_embeddings().weight.dtype\n"
            "from unsloth_zoo.utils import _get_dtype\n"
            "dtype = _get_dtype(dtype)\n"
            "float16 = dtype == torch.float16\n"
            "bfloat16 = dtype == torch.bfloat16\n"
            "float32 = dtype == torch.float32\n"
            # Set only when the caller passed dtype = torch.float32, not as a side effect of upcasting.
            "user_float32 = bool(getattr(model, '_unsloth_user_float32', False))\n"
            # config.dtype stays bfloat16 for a float32 load of a bf16 checkpoint, so check the embedding dtype.
            "if user_float32 and not float32:\n"
            "    _unsloth_embed = model.get_input_embeddings() if hasattr(model, 'get_input_embeddings') else None\n"
            "    if getattr(getattr(_unsloth_embed, 'weight', None), 'dtype', None) == torch.float32:\n"
            "        float32, float16, bfloat16 = True, False, False\n"
            "if full_finetuning:\n"
            "    if bfloat16 and use_fp16: use_fp16 = False\n"
            "    if float16 and use_bf16: use_bf16 = False\n"
            # XPU keeps an explicit bf16 load in bf16 even without native bf16 support, so follow the model.
            "if not force_float32 and bfloat16 and use_fp16 and _unsloth_device_type == 'xpu' and not _bf16_supported():\n"
            "    print('Unsloth: The model was loaded in bfloat16 on purpose, so training uses bfloat16 mixed precision instead of float16.')\n"
            "    use_fp16 = False\n"
            "    use_bf16 = True\n"
            "    args.fp16 = False\n"
            "    args.bf16 = True\n"
            "if not force_float32 and (float16 and use_bf16): raise TypeError('Unsloth: Model is in float16 precision but you want to use bfloat16 precision. Set fp16 to `True` and bf16 to `False`')\n"
            "if not force_float32 and (bfloat16 and use_fp16): raise TypeError('Unsloth: Model is in bfloat16 precision but you want to use float16 precision. Set fp16 to `False` and bf16 to `True`')\n"
            "keep_float32 = os.environ.get('UNSLOTH_FLOAT32_TRAINING', '0') == '1' and float32 and user_float32 and mixed_precision_dtype == 'float32' and not force_float32\n"
            "if keep_float32 and (use_bf16 or use_fp16):\n"
            # A config used by an earlier trainer holds what that trainer picked, not what the user set.
            "    _unsloth_picked = getattr(args, '_unsloth_picked_precision', None)\n"
            "    if _unsloth_picked is not None and _unsloth_picked[0] == (args.fp16, args.bf16):\n"
            "        args.fp16, args.bf16, args.fp16_full_eval, args.bf16_full_eval = _unsloth_picked[1]\n"
            "        use_bf16 = use_fp16 = False\n"
            "    else:\n"
            "        print('Unsloth: UNSLOTH_FLOAT32_TRAINING has no effect, because the config has ' + ('bf16' if use_bf16 else 'fp16') + ' = True (TRL sets bf16 = True itself when its config is imported before Unsloth). To train in float32, set bf16 = False and fp16 = False.')\n"
            "if force_float32:\n"
            "    # Forced float32 training\n"
            "    args.fp16 = False\n"
            "    args.bf16 = False\n"
            "    os.environ['ACCELERATE_MIXED_PRECISION'] = 'no'\n"
            "    if hasattr(args, 'mixed_precision'): args.mixed_precision = 'no'\n"
            "    # args.mixed_precision is a new argument which needs to be set now\n"
            "elif (not use_bf16 and not use_fp16) and mixed_precision_dtype == 'float32' and float32 and user_float32 and (keep_float32 or not _bf16_supported()):\n"
            # float16 autocast can overflow to inf then NaN; without user_float32, fp16 over fp32 weights is normal (#4082).
            "    if keep_float32: print('Unsloth: UNSLOTH_FLOAT32_TRAINING is 1, so training stays in float32.')\n"
            "    else: print('Unsloth: Model is in float32 and this device has no bfloat16 support, so training stays in float32. Pass fp16 = True to force float16 mixed precision instead.')\n"
            "    args.fp16 = False\n"
            "    args.bf16 = False\n"
            "    os.environ['ACCELERATE_MIXED_PRECISION'] = 'no'\n"
            "    if hasattr(args, 'mixed_precision'): args.mixed_precision = 'no'\n"
            "elif (not use_bf16 and not use_fp16) and mixed_precision_dtype == 'float32':\n"
            "    # Mixed precision training. bf16 only if the GPU supports it; V100/T4 use fp16.\n"
            # XPU keeps an explicit bf16 model in bf16 (emulated if need be), so autocast follows it.
            "    use_bf16_amp = (not float16) and (_bf16_supported() or (bfloat16 and _unsloth_device_type == 'xpu'))\n"
            "    use_fp16_amp = not use_bf16_amp\n"
            # On CPU use native bf16 only: emulation is slow, and fp16 over a bf16 model overflows.
            "    if _unsloth_device_type == 'cpu' and not float16:\n"
            "        from unsloth_zoo.cpu.runtime import cpu_autocast_dtype\n"
            "        use_bf16_amp = cpu_autocast_dtype() == torch.bfloat16\n"
            "        use_fp16_amp = float32 and cpu_autocast_dtype() == torch.float16\n"
            "    amp = 'bf16' if use_bf16_amp else 'fp16' if use_fp16_amp else 'no'\n"
            "    args.fp16 = use_fp16_amp\n"
            "    args.bf16 = use_bf16_amp\n"
            "    args._unsloth_picked_precision = ((use_fp16_amp, use_bf16_amp), _unsloth_precision_requested)\n"
            "    os.environ['ACCELERATE_MIXED_PRECISION'] = amp\n"
            "    if hasattr(args, 'mixed_precision'): args.mixed_precision = amp\n"
            "    # args.mixed_precision is a new argument which needs to be set now\n"
            "    print('Unsloth: Neither bf16 nor fp16 is set, so training uses ' + amp + ' mixed precision.')\n"
            "    if use_bf16_amp and float32 and user_float32:\n"
            "        print('Unsloth: You loaded the model in float32: its weights stay in float32, but most of the math runs in bf16. To train fully in float32 (slower, more memory), set os.environ[\\'UNSLOTH_FLOAT32_TRAINING\\'] = \\'1\\' before you create the trainer.')\n"
            "elif mixed_precision_dtype == 'bfloat16':\n"
            "    # Both False since bfloat16 full finetuning doesn't do any autocasting.\n"
            "    args.fp16 = False\n"
            "    args.bf16 = False\n"
            "    os.environ['ACCELERATE_MIXED_PRECISION'] = 'no'\n"
            "    if hasattr(args, 'mixed_precision'): args.mixed_precision = 'no'\n"
            "    # args.mixed_precision is a new argument which needs to be set now\n"
            "elif use_bf16 or use_fp16:\n"
            "    # transformers <5 exported this itself from fp16/bf16; 5.x dropped the write, so an\n"
            "    # explicit flag left it unset and GRPO readers defaulted to 'fp16', wrapping a\n"
            "    # bfloat16 model in a float16 autocast. See unslothai/unsloth#4891.\n"
            "    os.environ['ACCELERATE_MIXED_PRECISION'] = 'bf16' if use_bf16 else 'fp16'\n"
            "    if hasattr(args, 'mixed_precision'): args.mixed_precision = 'bf16' if use_bf16 else 'fp16'\n"
            # Accelerate refuses another trainer's precision; only creating a config clears the last one.
            "from accelerate.state import AcceleratorState as _unsloth_state\n"
            "amp = 'bf16' if args.bf16 else 'fp16' if args.fp16 else 'no'\n"
            "_unsloth_shared = _unsloth_state._shared_state\n"
            "if _unsloth_shared.get('_mixed_precision', amp) != amp and _unsloth_shared.get('distributed_type') != 'DEEPSPEED':\n"
            "    _unsloth_state._reset_state()\n"
            "\n"
        )
        extra_args += mixed_precision

    if "args" in call_args:
        if "eval_dataset" in call_args:
            check_eval_dataset = (
                "if getattr(args, 'eval_dataset', None) is not None and "
                "getattr(args, 'eval_strategy', 'no') == 'no':\n"
                "    args.eval_strategy = 'steps'\n"
                "    if getattr(args, 'eval_steps', None) is None: args.eval_steps = 0.1\n"
            )
            extra_args += check_eval_dataset

        check_ga = (
            "ga_steps = getattr(args, 'gradient_accumulation_steps', None)\n"
            "if ga_steps is not None and ga_steps > 1:\n"
            "    from transformers import __version__ as transformers_version\n"
            "    if Version(transformers_version) <= Version('4.45.2'):\n"
            "        print('**** Unsloth: Please use our fixed gradient_accumulation_steps by updating transformers, TRL and Unsloth!\\n'\n"
            "              '`pip install --upgrade --no-cache-dir --force-reinstall --no-deps unsloth transformers trl unsloth_zoo`')\n"
        )
        extra_args += check_ga

        # An 8 that nobody chose (TrainingArguments' default) shrinks to the training batch.
        chosen_eval = ""
        if trainer_file in _KEEPS_CHOSEN_EVAL_BATCH:
            extra_args += "from unsloth.models.rl_config_compat import keeps_chosen_eval_batch\n"
            chosen_eval = " and not keeps_chosen_eval_batch(args, model, eval_generations)"
        eval_changes = (
            "if getattr(args, 'eval_strategy', 'no') != 'no':\n"
            "    eval_bsz = getattr(args, 'per_device_eval_batch_size', 8)\n"
            "    eval_generations = getattr(args, 'num_generations_eval', None) or getattr(args, 'num_generations', None) or 1\n"
            f"    if eval_bsz == 8 and args.per_device_train_batch_size < eval_bsz and (args.per_device_train_batch_size * args.world_size) % eval_generations == 0{chosen_eval}:\n"
            "        self._unsloth_eval_batch_before_shrink = eval_bsz\n"
            "        args.per_device_eval_batch_size = args.per_device_train_batch_size\n"
            "    if getattr(args, 'eval_accumulation_steps', None) is None and ga_steps is not None: args.eval_accumulation_steps = ga_steps\n"
            "fp16_full_eval = getattr(args, 'fp16_full_eval', False)\n"
            "if type(fp16_full_eval) is not bool: fp16_full_eval = False\n"
            "bf16_full_eval = getattr(args, 'bf16_full_eval', False)\n"
            "if type(bf16_full_eval) is not bool: bf16_full_eval = False\n"
            "if args.fp16 and bf16_full_eval: args.bf16_full_eval = False; args.fp16_full_eval = True\n"
            "if args.bf16 and fp16_full_eval: args.bf16_full_eval = True; args.fp16_full_eval = False\n"
            "if force_float32:\n"
            "    args.bf16_full_eval = False\n"
            "    args.fp16_full_eval = False\n"
            "elif os.environ.get('UNSLOTH_MIXED_PRECISION', 'float32') == 'bfloat16':\n"
            "    args.bf16_full_eval = True\n"
            "    args.fp16_full_eval = False\n"
            "elif not bf16_full_eval and not fp16_full_eval:\n"
            "    args.bf16_full_eval = args.bf16\n"
            "    args.fp16_full_eval = args.fp16\n"
        )
        extra_args += eval_changes
        if "args" in call_args and "model" in call_args:
            # The switches above can contradict a DeepSpeed config already filled from the caller's flags.
            extra_args += (
                "if tuple(getattr(args, k, False) for k in ('fp16', 'bf16', 'fp16_full_eval', 'bf16_full_eval')) != _unsloth_precision_requested:\n"
                "    from unsloth.models.loader_utils import sync_deepspeed_mixed_precision\n"
                "    sync_deepspeed_mixed_precision(args)\n"
                "if model is not None:\n"
                "    from unsloth.models.loader_utils import apply_deepspeed_zero3_model_setup\n"
                "    apply_deepspeed_zero3_model_setup(model)\n"
            )

    if "model" in call_args:
        # Do not set UNSLOTH_RETURN_LOGITS=1 for compute_metrics here: it leaks into training (#3071).
        warnings_issued_check = (
            "if model is not None:\n"
            "    _warnings_issued = getattr(model, 'warnings_issued', None)\n"
            "    if _warnings_issued is None:\n"
            "        model.warnings_issued = {}\n"
            "    elif not isinstance(_warnings_issued, dict):\n"
            "        try:\n"
            "            model.warnings_issued = dict(_warnings_issued)\n"
            "        except Exception:\n"
            "            model.warnings_issued = {}\n"
        )
        extra_args += warnings_issued_check

    if "model" in call_args:
        model_length_default = "model.max_seq_length"
        explicit_max_length = ""
        if trainer_file == "sft_trainer":
            # Never widen a caller's limit; SFTConfig.max_length defaults to 1024, so do not cap on positive.
            explicit_max_length = (
                "_unsloth_explicit_max_length = None\n"
                "try:\n"
                "    import dataclasses as _unsloth_dc\n"
                "    _unsloth_cfg_cls = type(args)\n"
                # Back off the generated subclass to TRL's own dataclass, where the default lives.
                "    while '_unsloth_patched_rl_config' in _unsloth_cfg_cls.__dict__ or _unsloth_cfg_cls.__name__.startswith('Unsloth'):\n"
                "        _unsloth_cfg_cls = _unsloth_cfg_cls.__bases__[0]\n"
                "    _unsloth_default_max_length = None\n"
                "    for _unsloth_field in _unsloth_dc.fields(_unsloth_cfg_cls):\n"
                "        if _unsloth_field.name == 'max_length': _unsloth_default_max_length = _unsloth_field.default\n"
                "    _unsloth_given_max_length = getattr(args, 'max_length', None)\n"
                "    if (_unsloth_given_max_length or 0) > 0 and _unsloth_given_max_length != _unsloth_default_max_length:\n"
                "        _unsloth_explicit_max_length = _unsloth_given_max_length\n"
                "except Exception:\n"
                "    _unsloth_explicit_max_length = None\n"
                "_unsloth_vision_max_length = getattr(args, 'max_seq_length', None) or _unsloth_explicit_max_length\n"
            )
            model_length_default = (
                "min(model.max_seq_length, _unsloth_explicit_max_length) "
                "if _unsloth_explicit_max_length else model.max_seq_length"
            )
        extra_args += explicit_max_length
        length_check = (
            "if 'max_seq_length' not in locals() and not hasattr(args, 'max_seq_length'):\n"
            "    pass\n"
            "else:\n"
            "    model_max_seq_length = getattr(model, 'max_seq_length', None)\n"
            "    args_max_seq_length  = getattr(args,  'max_seq_length', None)\n"
            "    if args_max_seq_length is None and model_max_seq_length is not None:\n"
            f"        max_seq_length = {model_length_default}\n"
            "        if hasattr(args, 'max_seq_length'): args.max_seq_length = max_seq_length\n"
            "    elif args_max_seq_length is not None and model_max_seq_length is not None:\n"
            "        if args_max_seq_length > model_max_seq_length:\n"
            "            print('Unsloth: You set `max_seq_length` as ' + str(args_max_seq_length) + ' but '\n"
            "                   'the maximum the model supports is ' + str(model_max_seq_length) + '. We shall reduce it.')\n"
            "            args.max_seq_length = model_max_seq_length\n"
        )
        extra_args += length_check

        if trainer_file == "sft_trainer":
            # TRL would train padding stored in rows. Goes before the `max_length` cut, which would cut left-padded text.
            extra_args += (
                "try:\n"
                "    from unsloth_zoo.padded_rows import drop_padding, pads_rows\n"
                "except ImportError:\n"
                "    pass\n"
                "else:\n"
                "    if pads_rows(data_collator):\n"
                "        from unsloth.models._own_collator import padding_settings\n"
                "        _padding_settings = padding_settings(data_collator, args, train_dataset)\n"
                "        train_dataset = drop_padding(train_dataset, processing_class, **_padding_settings)\n"
                "        eval_dataset = drop_padding(eval_dataset, processing_class, **_padding_settings)\n"
            )
            max_length_check = (
                "if 'max_length' not in locals() and not hasattr(args, 'max_length'):\n"
                "    pass\n"
                "else:\n"
                "    if hasattr(args, 'max_seq_length') and args.max_seq_length is not None and args.max_seq_length > 0:\n"
                "        if hasattr(args, 'max_length'):\n"
                "            args.max_length = args.max_seq_length\n"
                "            max_length = args.max_length\n"
                "    else:\n"
                "        model_max_length = getattr(model, 'max_seq_length', None)\n"
                "        if model_max_length is None: model_max_length = getattr(model, 'max_length', None)\n"
                "        if model_max_length is not None:\n"
                "            args.max_length = min(_unsloth_explicit_max_length, model_max_length) if _unsloth_explicit_max_length else model_max_length\n"
                "            max_length = args.max_length\n"
                "        elif hasattr(args, 'max_length') and args.max_length is not None:\n"
                "            max_length = args.max_length\n"
                "            # if we are here, then we are in a weird case where max_length is set but max_seq_length is not set\n"
                "            setattr(model, 'max_seq_length', max_length)\n"
                "        else:\n"
                "            print('Unsloth: We did not find `max_seq_length` or `max_length` in the model or args. We will set it to 1024.')\n"
                "            args.max_length = 1024\n"
            )
            # TRL 1.0-1.17 refuses padding-free with max_length, no packing; always set max_seq_length; use None, not 0.
            if "`max_length` is not enforced" in old_RLTrainer_source or trl_version >= Version(
                "1.18.0"
            ):
                max_length_check += (
                    "if getattr(args, 'max_length', None) is not None and not ("
                    "getattr(args, 'packing', False) and getattr(args, 'eval_packing', None) is not False):\n"
                    "    _unsloth_prep_truncates = True\n"
                    "    _unsloth_skip_prepare = False\n"
                    "    try:\n"
                    "        _unsloth_dataset_kwargs = getattr(args, 'dataset_kwargs', None)\n"
                    "        if _unsloth_dataset_kwargs is not None and _unsloth_dataset_kwargs.get('skip_prepare_dataset', False):\n"
                    "            _unsloth_prep_truncates = False\n"
                    "            _unsloth_skip_prepare = True\n"
                    "    except Exception:\n"
                    "        pass\n"
                    # Reading a row consumes a one-shot stream; with_transform splits report backing columns, so probe their rows.
                    "    def _unsloth_is_transformed(_ds):\n"
                    "        _f = getattr(_ds, 'format', None)\n"
                    "        _f = _f.get('type') if isinstance(_f, dict) else None\n"
                    "        return (_f or getattr(_ds, '_format_type', None)) == 'custom'\n"
                    "    try:\n"
                    "        _unsloth_transformed = _unsloth_is_transformed(train_dataset)\n"
                    "        _unsloth_columns = None if _unsloth_transformed else getattr(train_dataset, 'column_names', None)\n"
                    "        if _unsloth_columns is None and train_dataset is not None:\n"
                    "            _unsloth_probe_cols = iter(train_dataset)\n"
                    "            if _unsloth_probe_cols is train_dataset or _unsloth_probe_cols is iter(train_dataset):\n"
                    "                _unsloth_prep_truncates = False\n"
                    "            else:\n"
                    "                _unsloth_first_row = next(_unsloth_probe_cols, None)\n"
                    "                if isinstance(_unsloth_first_row, dict): _unsloth_columns = list(_unsloth_first_row.keys())\n"
                    "        if _unsloth_columns is None and not _unsloth_transformed:\n"
                    "            _unsloth_columns = getattr(train_dataset, 'column_names', None)\n"
                    "            if isinstance(_unsloth_columns, dict):\n"
                    "                _unsloth_columns = [_c for _v in _unsloth_columns.values() for _c in (_v or [])]\n"
                    "        if _unsloth_columns is not None and ('input_ids' in _unsloth_columns or 'labels' in _unsloth_columns):\n"
                    "            _unsloth_prep_truncates = False\n"
                    "    except Exception:\n"
                    "        _unsloth_prep_truncates = False\n"
                    "    if getattr(args, 'packing', False): _unsloth_prep_truncates = True\n"
                    "    _unsloth_first_names = [(train_dataset, _unsloth_columns)] if locals().get('_unsloth_columns') else []\n"
                    "    def _unsloth_names(_ds):\n"
                    "        _cols = getattr(_ds, 'column_names', None)\n"
                    "        if isinstance(_cols, dict): return [_c for _v in _cols.values() for _c in (_v or [])]\n"
                    "        if _cols is None:\n"
                    "            from datasets import IterableDataset as _Stream\n"
                    "            if not isinstance(_ds, _Stream): return None\n"
                    "            for _seen, _cols in _unsloth_first_names:\n"
                    "                if _seen is _ds: return _cols\n"
                    "            _row = next(iter(_ds), None)\n"
                    "            _cols = list(_row) if isinstance(_row, dict) else []\n"
                    "            _unsloth_first_names.append((_ds, _cols))\n"
                    "        return _cols\n"
                    "    def _unsloth_truncatable(_ds):\n"
                    "        if _ds is None or not hasattr(_ds, 'map'): return False\n"
                    "        try:\n"
                    "            if str((getattr(_ds, 'format', None) or {}).get('type', '')).lower() == 'custom':\n"
                    "                return False\n"
                    "        except Exception:\n"
                    "            return False\n"
                    "        try:\n"
                    "            _cols = _unsloth_names(_ds)\n"
                    # Cutting input_ids of a packed split would leave seq_lengths describing the old row.
                    "            if 'seq_lengths' in (_cols or ()): return False\n"
                    "            if any(_m in str(_c) for _c in (_cols or ()) for _m in "
                    + repr(_MEDIA_COLUMN_MARKERS)
                    + "): return False\n"
                    "            return bool(_cols) and 'input_ids' in _cols\n"
                    "        except Exception:\n"
                    "            return False\n"
                    "    _unsloth_cap = args.max_length\n"
                    # TRL slices [-max_length:] for keep_end, used when the completion sits at the tail of a long prompt.
                    "    _unsloth_truncation_mode = getattr(args, 'truncation_mode', 'keep_start') or 'keep_start'\n"
                    # TRL's SFT path never reads truncation_mode, so an unknown value must not claim enforcement.
                    "    _unsloth_keep_end = _unsloth_truncation_mode == 'keep_end'\n"
                    "    _unsloth_known_mode = _unsloth_truncation_mode in ('keep_start', 'keep_end')\n"
                    "    _unsloth_slice = slice(-_unsloth_cap, None) if _unsloth_keep_end else slice(None, _unsloth_cap)\n"
                    # eval_packing overrides packing for the eval split, so it can be True while packing is False.
                    "    _unsloth_eval_packing = getattr(args, 'packing', False) if getattr(args, 'eval_packing', None) is None else getattr(args, 'eval_packing')\n"
                    "    _unsloth_completion_only = getattr(args, 'completion_only_loss', None)\n"
                    # Reading a row consumes a one-shot stream, so use column names first, except for with_transform splits.
                    "    if _unsloth_completion_only is None:\n"
                    "        try:\n"
                    # set_format may yield fewer columns than column_names lists, so prefer the format's own columns.
                    "            _unsloth_fmt = getattr(train_dataset, 'format', None)\n"
                    "            _unsloth_fmt = _unsloth_fmt if isinstance(_unsloth_fmt, dict) else {}\n"
                    "            _unsloth_shown = _unsloth_fmt.get('columns')\n"
                    "            if _unsloth_fmt.get('output_all_columns') or not _unsloth_shown:\n"
                    "                _unsloth_shown = _unsloth_names(train_dataset)\n"
                    "            _unsloth_train_sample = {} if _unsloth_is_transformed(train_dataset) else dict.fromkeys(\n"
                    "                _unsloth_shown or [])\n"
                    "            if not _unsloth_train_sample:\n"
                    "                _unsloth_probe = iter(train_dataset)\n"
                    "                if _unsloth_probe is train_dataset or _unsloth_probe is iter(train_dataset):\n"
                    "                    _unsloth_train_sample = {}\n"
                    "                else:\n"
                    "                    _unsloth_train_sample = next(_unsloth_probe, None) or {}\n"
                    "        except Exception:\n"
                    "            _unsloth_train_sample = {}\n"
                    "        _unsloth_completion_only = ('prompt' in _unsloth_train_sample and 'completion' in _unsloth_train_sample)\n"
                    # Kept on args so the later evaluate()/predict() cap uses the value resolved from the train schema.
                    "    args._unsloth_completion_only_loss = _unsloth_completion_only\n"
                    # Check all rows, or a bounded prefix of a stream: in the fallback branch nothing truncates a later long row.
                    "    _UNSLOTH_SCAN_ROWS = 1024\n"
                    "    def _unsloth_within_cap(_ds):\n"
                    "        if _ds is None: return True\n"
                    "        _unsloth_fast = _unsloth_fits_unread(_ds)\n"
                    "        if _unsloth_fast is not None: return _unsloth_fast\n"
                    "        try:\n"
                    "            try:    _n = len(_ds)\n"
                    "            except Exception: _n = None\n"
                    # Single-pass stream (iter() returns itself): scanning would consume it, so it can't be verified.
                    "            _unsloth_rows = iter(_ds)\n"
                    "            if _unsloth_rows is iter(_ds): return False\n"
                    "            _seen = 0\n"
                    "            for _row in _unsloth_rows:\n"
                    "                if 'input_ids' not in _row: return True\n"
                    "                if len(_row['input_ids']) > _unsloth_cap: return False\n"
                    # A clean prefix proves nothing: nothing truncates a later overlong pre-tokenized row.
                    "                _seen += 1\n"
                    "                if _n is None and _seen >= _UNSLOTH_SCAN_ROWS: return False\n"
                    "        except Exception:\n"
                    "            return False\n"
                    "        return True\n"
                    "    def _unsloth_fits_unread(_ds):\n"
                    # Trust a dataset's own _unsloth_truncated_to; read it from __dict__ so a wrapper does not inherit it.
                    "        _unsloth_own = getattr(_ds, '__dict__', None)\n"
                    "        if isinstance(_unsloth_own, dict):\n"
                    "            _unsloth_claim = _unsloth_own.get('_unsloth_truncated_to')\n"
                    "            if isinstance(_unsloth_claim, int) and not isinstance(_unsloth_claim, bool):\n"
                    "                return _unsloth_claim <= _unsloth_cap\n"
                    # Inline copy of _arrow_within_cap: anything it cannot prove falls through to the row loop.
                    "        try:\n"
                    "            import datasets as _unsloth_hfds, pyarrow as _unsloth_pa, pyarrow.compute as _unsloth_pc\n"
                    "            from datasets.features.features import require_decoding as _unsloth_decodes\n"
                    "            if type(_ds) is _unsloth_hfds.Dataset and _ds._format_type is None and not any(_unsloth_decodes(_f) for _f in _ds.features.values()):\n"
                    "                _unsloth_col = _ds.data.column('input_ids')\n"
                    "                _unsloth_t = _unsloth_col.type\n"
                    "                if _unsloth_pa.types.is_list(_unsloth_t) or _unsloth_pa.types.is_large_list(_unsloth_t) or _unsloth_pa.types.is_fixed_size_list(_unsloth_t):\n"
                    "                    _unsloth_lens = _unsloth_pc.list_value_length(_unsloth_col)\n"
                    "                    if _ds._indices is not None: _unsloth_lens = _unsloth_lens.take(_ds._indices.column(0))\n"
                    "                    if not _unsloth_lens.null_count:\n"
                    "                        _unsloth_longest = _unsloth_pc.max(_unsloth_lens).as_py()\n"
                    "                        if _unsloth_longest is None or _unsloth_longest <= _unsloth_cap: return True\n"
                    "                        if _ds._format_columns is None: return False\n"
                    "        except Exception:\n"
                    "            pass\n"
                    "        return None\n"
                    "    def _unsloth_can_skip_map(_ds):\n"
                    "        from datasets import Dataset as _Dataset\n"
                    "        from datasets.table import ConcatenationTable as _Concat, MemoryMappedTable as _Mapped\n"
                    "        if type(_ds) is not _Dataset or _ds._indices is not None: return False\n"
                    "        _table = _ds.data\n"
                    "        _blocks = _table.blocks if isinstance(_table, _Concat) else ((_table,),)\n"
                    "        if not all(isinstance(_block, _Mapped) for _row in _blocks for _block in _row): return False\n"
                    "        return _unsloth_fits_unread(_ds) is True\n"
                    # Prep never re-tokenizes rows carrying input_ids, so every eval split must be checked too.
                    "    def _unsloth_splits_within_cap(_ev):\n"
                    "        _splits = list(_ev.values()) if isinstance(_ev, dict) else [_ev]\n"
                    "        return all(_unsloth_within_cap(_s) for _s in _splits)\n"
                    # Do not gate on _unsloth_prep_truncates: a raw train split may come with a pre-tokenized eval split.
                    "    if not _unsloth_skip_prepare:\n"
                    # The helper maps dataset_num_proc = 1 to serial, as datasets >= 4.1 would fork a Pool(1) for it.
                    "        _unsloth_map_kw = {}\n"
                    "        try:\n"
                    "            try:\n"
                    "                from unsloth_zoo.dataset_num_proc import get_dataset_num_proc as _unsloth_get_nproc\n"
                    "            except ImportError:\n"
                    "                from unsloth.dataset_num_proc import get_dataset_num_proc as _unsloth_get_nproc\n"
                    "            _unsloth_nproc = _unsloth_get_nproc(getattr(args, 'dataset_num_proc', None))\n"
                    "        except Exception:\n"
                    "            _unsloth_nproc = None\n"
                    "        if _unsloth_nproc: _unsloth_map_kw['num_proc'] = _unsloth_nproc\n"
                    # Not imported from TRL: trl.data_utils pulls in the processor stack, and an ImportError would drop the cap.
                    "        def _unsloth_is_sequence_column(_col):\n"
                    "            try:\n"
                    "                if len(_col) == 0: return False\n"
                    "                _first = _col[0]\n"
                    "            except Exception:\n"
                    "                return False\n"
                    "            if isinstance(_first, (str, bytes)): return False\n"
                    # Use len(), not hasattr('__len__'): 0-dim torch tensors have __len__ but raise TypeError.
                    "            try:    len(_first)\n"
                    "            except Exception: return False\n"
                    "            return True\n"
                    # Cut only values as long as input_ids: a packed split's seq_lengths are document lengths. Values may be None.
                    "        def _unsloth_cut_value(_v, _r):\n"
                    "            try:\n"
                    "                if len(_v) != len(_r): return _v\n"
                    "            except Exception: return _v\n"
                    "            return _v[_unsloth_slice]\n"
                    "        def _unsloth_truncate_rows(_batch):\n"
                    "            _ids = _batch.get('input_ids')\n"
                    "            _out = {}\n"
                    "            for _k, _col in _batch.items():\n"
                    "                if not _unsloth_is_sequence_column(_col):\n"
                    "                    _out[_k] = _col\n"
                    "                elif _ids is None:\n"
                    "                    _out[_k] = [_v[_unsloth_slice] for _v in _col]\n"
                    "                else:\n"
                    "                    _out[_k] = [_unsloth_cut_value(_v, _r) for _v, _r in zip(_col, _ids)]\n"
                    "            return _out\n"
                    "        def _unsloth_truncate_row(_row):\n"
                    "            _ids = _row['input_ids']\n"
                    "            if len(_ids) <= _unsloth_cap: return {}\n"
                    "            return {_k: _unsloth_cut_value(_v, _ids) for _k, _v in _row.items() if not isinstance(_v, (str, bytes, dict))}\n"
                    "        def _unsloth_has_target(_row, _names):\n"
                    "            _cols = [(_x != -100 for _x in _row[_n]) if _n == 'labels' else _row[_n] for _n in _names if _row.get(_n) is not None]\n"
                    "            return not _cols or any(map(all, zip(*_cols)))\n"
                    # IterableDataset.map takes no num_proc and raises TypeError if given one.
                    "        def _unsloth_is_stream(_ds):\n"
                    "            try:    return not hasattr(_ds, '__len__')\n"
                    "            except Exception: return True\n"
                    "        def _unsloth_pretokenized(_ds):\n"
                    "            try:\n"
                    # A with_transform split reports backing columns, so probe a row; rows are rebuilt per read, voiding caps.
                    "                _cols = None if _unsloth_is_transformed(_ds) else _unsloth_names(_ds)\n"
                    "                if _cols is not None: return 'input_ids' in _cols\n"
                    "                _probe = iter(_ds)\n"
                    "                if _probe is _ds or _probe is iter(_ds): return True\n"
                    "                _row = next(_probe, None)\n"
                    "            except Exception: return True\n"
                    "            return isinstance(_row, dict) and 'input_ids' in _row\n"
                    # Without main_process_first, every rank would start num_proc workers against one Arrow cache.
                    "        def _unsloth_rank_first():\n"
                    "            try:\n"
                    "                from accelerate import PartialState\n"
                    "                return PartialState().main_process_first()\n"
                    "            except Exception:\n"
                    "                import contextlib\n"
                    "                return contextlib.nullcontext()\n"
                    "        def _unsloth_cap_split(_ds):\n"
                    "            with _unsloth_rank_first():\n"
                    "                return _unsloth_cap_one(_ds)\n"
                    "        def _unsloth_cap_one(_ds):\n"
                    "            if _ds is None: return _ds, True\n"
                    "            if not _unsloth_truncatable(_ds): return _ds, not _unsloth_pretokenized(_ds)\n"
                    "            if _unsloth_is_stream(_ds):\n"
                    "                _kw = {}\n"
                    "                _new = _ds.map(_unsloth_truncate_row)\n"
                    "            else:\n"
                    "                _kw = _unsloth_map_kw\n"
                    "                _new = _ds if _unsloth_can_skip_map(_ds) else _ds.map(_unsloth_truncate_rows, batched = True, **_kw)\n"
                    # Drop all -100 rows after truncation; masks as TRL's collator (completion_mask needs completion_only_loss).
                    "            _unsloth_cols = _unsloth_names(_ds) or ()\n"
                    # Use the mode resolved from the train split for every split, because the collator does.
                    "            _unsloth_masks = []\n"
                    "            if _unsloth_completion_only and 'completion_mask' in _unsloth_cols:\n"
                    "                _unsloth_masks.append('completion_mask')\n"
                    "            if 'assistant_masks' in _unsloth_cols:\n"
                    "                _unsloth_masks.append('assistant_masks')\n"
                    "            try:\n"
                    "                _unsloth_supervision = (['labels'] if 'labels' in _unsloth_cols else []) + _unsloth_masks\n"
                    "                from unsloth.models.rl import _columns_that_count as _unsloth_columns_that_count\n"
                    "                _unsloth_supervision = _unsloth_columns_that_count(_unsloth_supervision)\n"
                    # A token is supervised only where labels and all active masks agree, so filter on their intersection.
                    "                if _unsloth_supervision:\n"
                    "                    _new = _new.filter(_unsloth_has_target, fn_kwargs = {'_names': _unsloth_supervision}, **_kw)\n"
                    "            except Exception:\n"
                    "                pass\n"
                    # Recorded, not raised: the caller's broad `except Exception` would swallow a raise here.
                    "            try:\n"
                    "                if _unsloth_supervision and len(_new) == 0: _unsloth_emptied.append(1)\n"
                    "            except TypeError:\n"
                    "                pass\n"
                    "            if not _unsloth_is_stream(_new): return _new, _unsloth_within_cap(_new)\n"
                    # Attest the cut: a stream without column names cannot be checked for length.
                    "            _new._unsloth_truncated_to = _unsloth_cap\n"
                    "            return _new, True\n"
                    "        _unsloth_emptied = []\n"
                    "        _unsloth_orig_train = train_dataset\n"
                    "        _unsloth_orig_eval = eval_dataset if 'eval_dataset' in locals() else None\n"
                    "        try:\n"
                    "            _unsloth_capped = _unsloth_known_mode\n"
                    "            if not _unsloth_known_mode:\n"
                    "                print('Unsloth: `truncation_mode = ' + str(_unsloth_truncation_mode) + '` is not one of keep_start / keep_end, so `max_length` is not being enforced here.')\n"
                    # Keep the `and`: a plain assignment would discard the unknown truncation_mode refusal.
                    "            if _unsloth_known_mode and not _unsloth_prep_truncates:\n"
                    "                train_dataset, _unsloth_split_ok = _unsloth_cap_split(train_dataset)\n"
                    "                _unsloth_capped = _unsloth_capped and _unsloth_split_ok\n"
                    # An eval split TRL will pack must not be truncated first, so only drop the enforcement claim.
                    "            if _unsloth_eval_packing or not _unsloth_known_mode:\n"
                    "                _unsloth_capped = False\n"
                    "            elif 'eval_dataset' in locals() and eval_dataset is not None:\n"
                    "                if isinstance(eval_dataset, dict):\n"
                    "                    _unsloth_new_eval = {}\n"
                    "                    for _k, _v in eval_dataset.items():\n"
                    "                        _unsloth_new_eval[_k], _unsloth_split_ok = _unsloth_cap_split(_v)\n"
                    "                        _unsloth_capped = _unsloth_capped and _unsloth_split_ok\n"
                    "                    eval_dataset = _unsloth_new_eval\n"
                    "                else:\n"
                    "                    eval_dataset, _unsloth_split_ok = _unsloth_cap_split(eval_dataset)\n"
                    "                    _unsloth_capped = _unsloth_capped and _unsloth_split_ok\n"
                    "            _unsloth_prep_truncates = _unsloth_capped\n"
                    # Splits already truncated stay truncated even when a sibling split cannot be.
                    "            if not _unsloth_capped and getattr(args, 'padding_free', False) is True and not getattr(args, 'packing', False):\n"
                    "                print('Unsloth: `max_length` cannot be enforced for every split here, so padding-free batching is being turned off instead.')\n"
                    "        except Exception as _unsloth_truncate_error:\n"
                    "            train_dataset = _unsloth_orig_train\n"
                    "            if 'eval_dataset' in locals(): eval_dataset = _unsloth_orig_eval\n"
                    # A failure while capping an eval split must not leave this flag claiming enforcement.
                    "            _unsloth_prep_truncates = False\n"
                    "            print('Unsloth: could not truncate the pre-tokenized dataset to `max_length` (' + str(_unsloth_truncate_error) + ').')\n"
                    # Raised outside the handler: TRL 1.x would fail on an empty split with a bare StopIteration.
                    "        if _unsloth_emptied:\n"
                    "            raise ValueError('Unsloth: truncating to `max_length = ' + str(args.max_length) + '` left every row with no supervised token, so there is nothing to train on. The supervised part of your rows starts past that length: raise `max_length`, or set `truncation_mode = \"keep_end\"` if the completion sits at the end of each row.')\n"
                    # A producer that truncates every row enforces the cap, so padding-free can stay on.
                    "    if not _unsloth_prep_truncates and not _unsloth_eval_packing:\n"
                    "        def _unsloth_attests(_ds):\n"
                    "            if _ds is None: return True\n"
                    "            _own = getattr(_ds, '__dict__', None)\n"
                    "            if not isinstance(_own, dict): return False\n"
                    "            _claim = _own.get('_unsloth_truncated_to')\n"
                    "            if not isinstance(_claim, int) or isinstance(_claim, bool): return False\n"
                    "            return _claim <= _unsloth_cap\n"
                    "        _unsloth_attest_eval = eval_dataset if 'eval_dataset' in locals() else None\n"
                    "        _unsloth_attest_splits = list(_unsloth_attest_eval.values()) if isinstance(_unsloth_attest_eval, dict) else [_unsloth_attest_eval]\n"
                    "        if _unsloth_attests(train_dataset) and all(_unsloth_attests(_s) for _s in _unsloth_attest_splits):\n"
                    "            _unsloth_prep_truncates = True\n"
                    "    if getattr(args, 'padding_free', False) is not True or getattr(args, 'packing', False):\n"
                    "        pass\n"
                    "    elif _unsloth_prep_truncates:\n"
                    "        args.max_seq_length = args.max_length\n"
                    "        args.max_length = None\n"
                    "        max_length = None\n"
                    "    else:\n"
                    # TRL's collator does not truncate rows already carrying input_ids, so an overlong row must raise.
                    "        _unsloth_scan_eval = None if _unsloth_eval_packing else (eval_dataset if 'eval_dataset' in locals() else None)\n"
                    "        if not (_unsloth_within_cap(train_dataset) and _unsloth_splits_within_cap(_unsloth_scan_eval)):\n"
                    "            raise ValueError('Unsloth: `max_length = ' + str(args.max_length) + '` cannot be enforced. Your dataset already carries `input_ids` and holds rows longer than that, and nothing downstream truncates pre-tokenized rows. Truncate it yourself before passing it in, or drop `max_length`.')\n"
                    "        print('Unsloth: Turning padding-free batching off, since your dataset is already tokenized and cannot be truncated here. Padding-free batching cannot enforce a `max_length` of ' + str(args.max_length) + '.')\n"
                    "        args.padding_free = False\n"
                )
            extra_args += max_length_check
        elif trainer_file in ("dpo_trainer", "kto_trainer", "orpo_trainer", "cpo_trainer"):
            if "images" not in old_RLTrainer_source:
                # ORPO and CPO (SimPO) everywhere, KTO before TRL 1.6: their rows go through the text tokenizer alone.
                extra_args += (
                    "from unsloth._unread_pictures import refuse_unread_pictures\n"
                    f"refuse_unread_pictures('{RLTrainer_name}', model, train_dataset, eval_dataset)\n"
                )
            if trainer_file == "dpo_trainer":
                extra_args += (
                    "if getattr(args, 'padding_free', False) is True:\n"
                    "    from unsloth._packed_rows import _dpo_padding_free_allowed\n"
                    "    args.padding_free = _dpo_padding_free_allowed(model, locals())\n"
                )
            # The fast forward cuts input_ids to model.max_seq_length but labels use args.max_length, so longer rows crash.
            extra_args += (
                "_unsloth_model_msl = getattr(model, 'max_seq_length', None)\n"
                "if isinstance(_unsloth_model_msl, int) and _unsloth_model_msl > 0 and hasattr(args, 'max_length'):\n"
                "    if args.max_length is None or args.max_length > _unsloth_model_msl:\n"
                "        print('Unsloth: `max_length = ' + str(args.max_length) + '` exceeds the model max_seq_length of ' + str(_unsloth_model_msl) + ', so it is reduced to ' + str(_unsloth_model_msl) + '.')\n"
                "        args.max_length = _unsloth_model_msl\n"
                # ORPO / CPO / KTO resolve a None prompt limit to 128, which must stay below max_length.
                "        _unsloth_mpl = getattr(args, 'max_prompt_length', 0)\n"
                "        if (_unsloth_mpl is None and args.max_length <= 128) or (_unsloth_mpl is not None and _unsloth_mpl >= args.max_length):\n"
                "            args.max_prompt_length = args.max_length // 2\n"
            )

    if "model" in call_args:
        training_check = (
            "if model is not None and hasattr(model, 'for_training'):\n"
            "    _use_gc = model._unsloth_gradient_checkpointing if hasattr(model, '_unsloth_gradient_checkpointing') else getattr(args, 'gradient_checkpointing', True)\n"
            "    model.for_training(use_gradient_checkpointing=_use_gc)\n"
            "if 'tokenizer' in locals() and hasattr(tokenizer, 'padding_side'): tokenizer.padding_side = 'right'\n"
            "if 'processing_class' in locals():\n"
            "    if hasattr(processing_class, 'padding_side'): processing_class.padding_side = 'right'\n"
            "    if hasattr(processing_class, 'tokenizer') and hasattr(processing_class.tokenizer, 'padding_side'): "
            "processing_class.tokenizer.padding_side = 'right'\n"
        )
        extra_args += training_check

    if "data_collator" in call_args and "train_dataset" in call_args:
        data_collator_check = (
            "__tokenizer = processing_class if 'processing_class' in locals() else tokenizer\n"
        )
        if trainer_file == "sft_trainer":
            data_collator_check += (
                "from unsloth.trainer import _route_vision_assistant_only_loss\n"
                "data_collator = _route_vision_assistant_only_loss(args, data_collator, model, __tokenizer, train_dataset, "
                "eval_dataset if 'eval_dataset' in locals() else None)\n"
                "from unsloth._unread_pictures import warn_unread_pictures\n"
                "if (formatting_func if 'formatting_func' in locals() else None) is None:\n"
                "    warn_unread_pictures(model, data_collator, train_dataset, "
                "eval_dataset if 'eval_dataset' in locals() else None)\n"
                "from unsloth.models._own_collator import label_masked_evals, plain_rows_collator\n"
                "if 'eval_dataset' in locals(): eval_dataset = label_masked_evals(data_collator, args, train_dataset, eval_dataset)\n"
                "_plain_collator = plain_rows_collator(data_collator, args, __tokenizer)\n"
            )
        data_collator_check += (
            "from unsloth_zoo.vision_utils import UnslothVisionDataCollator\n"
            "from unsloth.models._own_collator import is_own_collator, labels_if_missing, let_processor_pad, loss_is_masked_later\n"
            "if not isinstance(data_collator, UnslothVisionDataCollator):\n"
            "    if is_own_collator(data_collator, DataCollatorForSeq2Seq):\n"
            + (
                "        if 'labels' not in _unsloth_dataset_column_names(train_dataset):\n"
                "            data_collator = labels_if_missing(data_collator, args, _unsloth_dataset_column_names(train_dataset))\n"
                if trainer_file == "sft_trainer"
                else "        pass\n"
            )
            + "    elif is_own_collator(data_collator, TransformersDataCollatorForLanguageModeling):\n"
            "        pass\n"
            + (
                "    elif loss_is_masked_later(data_collator, args, train_dataset, "
                "eval_dataset if 'eval_dataset' in locals() else None):\n"
                "        data_collator = None\n"
                if trainer_file == "sft_trainer"
                else ""
            )
            + "    elif isinstance(data_collator, DataCollatorForSeq2Seq) and 'labels' not in _unsloth_dataset_column_names(train_dataset):\n"
            "        data_collator = TransformersDataCollatorForLanguageModeling(\n"
            "            __tokenizer,\n"
            "            mlm = False,\n"
            "            mlm_probability = 0.0,\n"
            "            pad_to_multiple_of = getattr(args, 'pad_to_multiple_of', None),\n"
            "        )\n"
            "    elif isinstance(data_collator, TransformersDataCollatorForLanguageModeling) and 'labels' in _unsloth_dataset_column_names(train_dataset):\n"
            "        data_collator = DataCollatorForSeq2Seq(\n"
            "            __tokenizer,\n"
            "            pad_to_multiple_of = getattr(args, 'pad_to_multiple_of', None),\n"
            "        )\n"
            "else:\n"
            "    if hasattr(args, 'remove_unused_columns'): args.remove_unused_columns = False\n"
            "    if hasattr(args, 'dataset_text_field'): args.dataset_text_field = ''\n"
            "    if hasattr(args, 'dataset_kwargs'): args.dataset_kwargs = {'skip_prepare_dataset': True}\n"
        )
        if trainer_file == "sft_trainer":
            # Vision rows skip TRL's preparation (it cuts text rows), so the collator cuts them.
            data_collator_check += (
                "    from unsloth.trainer import _collator_within\n"
                "    data_collator = _collator_within(data_collator, _unsloth_vision_max_length, "
                "getattr(args, 'completion_only_loss', None))\n"
            )
        extra_args += data_collator_check

        # Preference collators such as DPODataCollatorWithPadding are left alone: they handle their own columns.
        pad_check = (
            "if not isinstance(data_collator, UnslothVisionDataCollator):\n"
            "    if not hasattr(__tokenizer, 'pad') and hasattr(__tokenizer, 'tokenizer'):\n"
            "        if (is_own_collator(data_collator, DataCollatorForSeq2Seq)\n"
            "                or is_own_collator(data_collator, TransformersDataCollatorForLanguageModeling)):\n"
            "            let_processor_pad(data_collator)\n"
            "        elif isinstance(data_collator, DataCollatorForSeq2Seq):\n"
            "            data_collator = DataCollatorForSeq2Seq(\n"
            "                __tokenizer.tokenizer,\n"
            "                pad_to_multiple_of = getattr(args, 'pad_to_multiple_of', None),\n"
            "            )\n"
            "        elif isinstance(data_collator, TransformersDataCollatorForLanguageModeling):\n"
            "            data_collator = TransformersDataCollatorForLanguageModeling(\n"
            "                __tokenizer.tokenizer,\n"
            "                mlm = False,\n"
            "                mlm_probability = 0.0,\n"
            "                pad_to_multiple_of = getattr(args, 'pad_to_multiple_of', None),\n"
            "            )\n"
        )
        extra_args += pad_check

    if "model" in call_args:
        neftune_check = (
            "if hasattr(self, 'neftune_hook_handle'):\n"
            "    self.neftune_hook_handle.remove()\n"
            "    if hasattr(self, 'neftune_hook_handle'): del self.neftune_hook_handle\n"
            "if getattr(args, 'neftune_noise_alpha', None) is not None:\n"
            "    model.get_input_embeddings().neftune_noise_alpha = self.neftune_noise_alpha\n"
            "pass\n"
        )
        RLTrainer_post += neftune_check

    if "model" in call_args:
        accelerator_check = (
            "if hasattr(self, 'accelerator'):\n"
            "    from unsloth.models._utils import _unsloth_forced_float32_grad_scaler\n"
            "    _unsloth_forced_float32_grad_scaler(self, model)\n"
            "    from unsloth.models._utils import _unsloth_fp16_amp_init_scale\n"
            "    _unsloth_fp16_amp_init_scale(self)\n"
            "    from unsloth.models._utils import _unsloth_fp16_skip_watch\n"
            "    _unsloth_fp16_skip_watch(self)\n"
            "    scaler = self.accelerator.scaler\n"
            "    current_model = model\n"
            "    while hasattr(current_model, 'model'):\n"
            "        current_model.accelerator_scaler = scaler\n"
            "        current_model = current_model.model\n"
            "    current_model.accelerator_scaler = scaler\n"
            "pass\n"
        )
        RLTrainer_post += accelerator_check

    if "model" in call_args:
        training_check = (
            "if hasattr(self, 'train'):\n"
            # A context parallel trainer binds its train wrapper on the instance (context_parallel.py).
            "    self.train = MethodType(prepare_for_training_mode(_unsloth_train_to_wrap(self)), self)\n"
            "pass\n"
        )
        RLTrainer_post += training_check

    # Base models may get a chat template after loading, which vLLM's tokenizer would lack.
    if "model" in call_args:
        vllm_chat_template_sync = (
            "if hasattr(self, 'llm') and self.llm is not None and hasattr(self.llm, 'get_tokenizer'):\n"
            "    _vllm_tok = self.llm.get_tokenizer()\n"
            "    _pc = getattr(self, 'processing_class', None) or getattr(self, 'tokenizer', None)\n"
            "    if _vllm_tok is not None and _pc is not None and getattr(_pc, 'chat_template', None) is not None and getattr(_vllm_tok, 'chat_template', None) is None:\n"
            "        _vllm_tok.chat_template = _pc.chat_template\n"
            "pass\n"
        )
        RLTrainer_post += vllm_chat_template_sync

    if "model" in call_args:
        RLTrainer_post += _DENSE_ROUTER_AUX_LOSS_OFF
        RLTrainer_post += _ROUTER_AUX_LOSS_NON_REENTRANT_GC

    # MoE CausalLMs cache router_aux_loss_coef at init; TRL >= 1.18 does not update it, so set the trainer's value.
    if trainer_file == "sft_trainer":
        RLTrainer_post += (
            "if hasattr(self, 'aux_loss_enabled') and hasattr(getattr(self, 'model', None), 'modules'):\n"
            "    _trainer_coef = getattr(self, 'router_aux_loss_coef', None)\n"
            "    for _module in self.model.modules():\n"
            "        _config = getattr(_module, 'config', None)\n"
            "        if 'router_aux_loss_coef' in vars(_module) and hasattr(_config, 'get_text_config'):\n"
            "            _coef = _trainer_coef if _trainer_coef is not None else getattr(_config.get_text_config(), 'router_aux_loss_coef', None)\n"
            "            if _coef is not None:\n"
            "                _module.router_aux_loss_coef = _coef\n"
            "if _plain_collator is not None:\n"
            "    from unsloth.models._own_collator import keep_plain_rows_collator\n"
            "    keep_plain_rows_collator(self, _plain_collator)\n"
            "pass\n"
        )

    # TRL >= 0.28 builds SamplingParams in VLLMGeneration, which never sees args.
    RLTrainer_post += (
        "if getattr(self, 'vllm_generation', None) is not None:\n"
        "    self.vllm_generation._unsloth_vllm_sampling_params = getattr(getattr(self, 'args', None), 'vllm_sampling_params', None)\n"
        "pass\n"
    )

    # fast_inference sizes vLLM max_num_seqs before the trainer exists, so warn if one generate call exceeds it.
    if trainer_file in ("grpo_trainer", "rloo_trainer"):
        RLTrainer_post += (
            "_unsloth_overrides = getattr(self.args, 'generation_kwargs', None) or {}\n"
            "self._unsloth_rollout_temperature = None if 'temperature' in _unsloth_overrides else getattr(self, 'temperature', None)\n"
        )
        RLTrainer_post += (
            "try:\n"
            "    from unsloth.models._vllm_batch_cap import grpo_check_max_num_seqs as _unsloth_check_max_num_seqs\n"
            "    _unsloth_check_max_num_seqs(self)\n"
            "except ImportError:\n"
            "    pass\n"
        )

    if trainer_file in ("grpo_trainer", "rloo_trainer", "online_dpo_trainer"):
        RLTrainer_post += (
            "try:\n"
            "    from unsloth.models._reward_model_batching import wrap_reward_models as _unsloth_wrap_reward_models\n"
            "    _unsloth_wrap_reward_models(self)\n"
            "except ImportError:\n"
            "    pass\n"
        )

    # unsloth_distillation_coef: the teacher defaults to the base model with the adapter off.
    if trainer_file == "grpo_trainer":
        RLTrainer_post += (
            "from unsloth.models._on_policy_distillation import grpo_setup_distillation as _unsloth_grpo_setup_distillation\n"
            "from unsloth.models._on_policy_distillation import grpo_check_sampler_kl as _unsloth_grpo_check_sampler_kl\n"
            "_unsloth_grpo_setup_distillation(self, locals().get('_unsloth_grpo_teacher_model', None))\n"
            "_unsloth_grpo_check_sampler_kl(self)\n"
        )

    RLTrainer_post += _image_dedup_post(trainer_file)

    if trainer_file == "grpo_trainer":
        RLTrainer_post += (
            "# R3 replays vLLM's rollout routes (fast_inference); R2 (UNSLOTH_GRPO_ROUTING_REPLAY_R2=1) replays pi_old's, no vLLM needed.\n"
            "_unsloth_replay_on = os.environ.get('UNSLOTH_GRPO_ROUTING_REPLAY', '0') == '1' and hasattr(model, 'vllm_engine')\n"
            "if _unsloth_replay_on or os.environ.get('UNSLOTH_GRPO_ROUTING_REPLAY_R2', '0') == '1':\n"
            "    try:\n"
            "        from unsloth_zoo.routing_replay import install_routing_replay\n"
            "    except ImportError:\n"
            "        print('Unsloth: MoE routing replay needs a newer unsloth_zoo: pip install -U unsloth_zoo')\n"
            "    else:\n"
            "        from unsloth.models._routing_replay import routing_replay_hook_snapshot, prepare_routing_replay, isolate_eval_routes\n"
            "        # TRL scores the PEFT reference through self.model.disable_adapter(), so prepare that object.\n"
            "        _unsloth_replay_model = getattr(self, 'model', None)\n"
            "        _unsloth_replay_model = model if _unsloth_replay_model is None else _unsloth_replay_model\n"
            "        _unsloth_replay_hooks_before = routing_replay_hook_snapshot(_unsloth_replay_model)\n"
            "        install_routing_replay(model, getattr(model, 'vllm_engine', None), getattr(self, 'processing_class', None))\n"
            "        # Pick the router weight formulas outside compilation; PEFT reference scoring routes naturally.\n"
            "        prepare_routing_replay(_unsloth_replay_model, _unsloth_replay_hooks_before)\n"
            "        isolate_eval_routes(self)\n"
            "pass\n"
        )

    if trainer_file == "rloo_trainer":
        RLTrainer_post += (
            "from unsloth.models._routing_replay import warn_routing_replay_inert as _unsloth_warn_replay_inert\n"
            "_unsloth_warn_replay_inert('RLOOTrainer')\n"
        )

    if trainer_file == "gkd_trainer":
        # Match native GKD's pure JSD at T=1 without changing the generation temperature.
        RLTrainer_post += (
            "if getattr(self, 'liger_jsd_loss', None) is not None:\n"
            "    self.liger_jsd_loss.weight_hard_loss = 0.0\n"
            "    self.liger_jsd_loss.weight_soft_loss = 1.0\n"
            "    self.liger_jsd_loss.temperature = 1.0\n"
        )

    extra_args += _densify_packed_head_check(
        trainer_file, RLTrainer_name, inspect.signature(RLTrainer.__init__).parameters
    )

    other_metrics_processor = ""
    if trainer_file in RL_METRICS_CHANGES:
        process_extra_args = RL_METRICS_CHANGES[trainer_file]
        for process_extra_arg in process_extra_args:
            other_metrics_processor += process_extra_arg(old_RLTrainer_source, old_RLConfig_source)

    extra_args += (
        "other_metrics = []\n"
        f"{other_metrics_processor}\n"
        "from unsloth_zoo.logging_utils import PatchRLStatistics\n"
        f"PatchRLStatistics('{trainer_file}', other_metrics)\n"
    )

    if trainer_file in RL_EXTRA_ARGS:
        process_extra_args = RL_EXTRA_ARGS[trainer_file]
        for process_extra_arg in process_extra_args:
            extra_args += process_extra_arg(call_args, extra_args)

    extra_args = extra_args.split("\n")
    extra_args = "\n".join(" " * 8 + x for x in extra_args)
    RLTrainer_post = RLTrainer_post.split("\n")
    RLTrainer_post = "\n".join(" " * 8 + x for x in RLTrainer_post)
    RLTrainer_arguments = arguments
    RLTrainer_extra_args = extra_args
    RLTrainer_call_args = call_args

    arguments, call_args = processed[1]
    extra_args = ""

    replacements = {
        "output_dir": None,
        "logging_nan_inf_filter": False,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 2,
        # LoRA weight decay pulls W to W_init, not to 0 as in full finetuning, so keep it small.
        "weight_decay": 0.001,
        "seed": 3407,
        "optim": "adamw_8bit",
        "learning_rate": 5e-05,
        "per_device_eval_batch_size": 4,
        "eval_accumulation_steps": 2,
        "torch_empty_cache_steps": 250,
        "logging_steps": 1,
        "max_seq_length": None,
        "num_generations": 8,
        "vllm_mode": "colocate",
        "generation_kwargs": None,
        "bf16": False,
        "fp16": False,
        "report_to": "none",
        "include_tokens_per_second": False,
        "include_num_input_tokens_seen": False,
        "auto_find_batch_size": False,  # Auto /2 batch size - too many people complained so removing
        "dataloader_pin_memory": True,
        "padding_free": None,  # None = user didn't set it, allows auto-enable detection
    }
    if transformers_version >= Version("5.0.0"):
        replacements["warmup_steps"] = 0.1
    else:
        replacements["warmup_ratio"] = 0.1
    # GOLD's num_generations is samples per prompt (default 1), not a GRPO group.
    if trainer_file == "gold_trainer":
        replacements.pop("num_generations")
    # SDFT needs the eval batch divisible by num_generations (8).
    if trainer_file == "sdft_trainer":
        replacements.pop("per_device_eval_batch_size")

    for k, v in replacements.items():
        x = rf"\b{k}( = [^,\n]{{1,}})?,\n"
        y = f"'{v}'" if type(v) is str else f"{v}"
        y = f"{k} = {y},\n"
        arguments = re.sub(x, y, arguments)

    if trainer_file == "grpo_trainer":
        replacements = {
            # None = unset: resolved below to "dapo" on TRL >= 0.22, else "bnpo" (huggingface/trl#3938).
            "loss_type": None,
            # None = unset: resolved below to 0.0 for dapo / dr_grpo, else 0.001 (huggingface/trl#3516).
            "beta": None,
            "auto_find_batch_size": False,  # Cannot work on GRPO
            # Keep on: colocated vLLM and the trainer score the same weights differently (huggingface/trl#3867).
            "vllm_importance_sampling_correction": True,
            # None = unset: resolved below to "token_truncate" instead of TRL's "sequence_mask".
            "vllm_importance_sampling_mode": None,
            # TRL >= 1.7.0 defaults this to 0.001, but the optimized GRPO forward does not compute the aux loss.
            "router_aux_loss_coef": 0.0,
            # None = unset, so the dapo check below can tell it from an explicit False.
            "mask_truncated_completions": None,
        }
        for k, v in replacements.items():
            x = rf"\b{k}( = [^,\n]{{1,}})?,\n"
            y = f"'{v}'" if type(v) is str else f"{v}"
            y = f"{k} = {y},\n"
            arguments = re.sub(x, y, arguments)

    # TRL >= 1.7.0 "chunked_nll" skips unsloth_fused_ce_loss (trl#5846) and may divide loss, grads by GA twice.
    if trainer_file == "sft_trainer":
        # None = unset: trainer.py packs text datasets by default.
        replacements = {"loss_type": "nll", "packing": None}
        for k, v in replacements.items():
            x = rf"\b{k}( = [^,\n]{{1,}})?,\n"
            y = f"'{v}'" if type(v) is str else f"{v}"
            y = f"{k} = {y},\n"
            arguments = re.sub(x, y, arguments)

    arguments, route_checkpointing = _route_default_gradient_checkpointing(arguments, call_args)
    extra_args += route_checkpointing

    # A {} default in the signature would be one dict for every config.
    if "generation_kwargs = generation_kwargs" in call_args:
        extra_args += "if generation_kwargs is None: generation_kwargs = {}\n"

    if "learning_rate" in call_args:
        learning_rate_check = (
            "if learning_rate < 1e-7: print(f'Unsloth: Your learning rate of `{learning_rate}` is too small and less than 1e-7! "
            "Consider increasing it, otherwise gradient updates will be close to 0!')\n"
            "if learning_rate > 1: print(f'Unsloth: Your learning rate of `{learning_rate}` is way too larger > 1! "
            "Consider decreasing it to 1e-1, otherwise gradient updates will explode!')\n"
        )
        extra_args += learning_rate_check

    # adamw_8bit is kept under FSDP2: bitsandbytes Adam/AdamW step on each local shard (unsloth#3551).
    if "optim" in call_args:
        extra_args += (
            "_unsloth_flash_adamw = str(getattr(optim, 'value', optim)).strip().lower() == 'adamw_flash'\n"
            "if _unsloth_flash_adamw: optim = 'adamw_torch'\n"
            "_unsloth_adamw_4bit = str(getattr(optim, 'value', optim)).strip().lower() == 'adamw_4bit_unsloth'\n"
            "if _unsloth_adamw_4bit: optim = 'adamw_torch'\n"
            "_unsloth_muon_8bit = str(getattr(optim, 'value', optim)).strip().lower() == 'muon_8bit'\n"
            "_unsloth_muon = _unsloth_muon_8bit or str(getattr(optim, 'value', optim)).strip().lower() == 'muon'\n"
            "if _unsloth_muon: optim = 'adamw_torch'\n"
        )

    # Trainer.__init__ does `args.num_train_epochs > 0`, a TypeError on None.
    if "num_train_epochs" in call_args:
        num_train_epochs_check = (
            "if num_train_epochs is None:\n"
            "    num_train_epochs = 3.0  # Default to 3 epochs if None, max_steps will override\n"
        )
        extra_args += num_train_epochs_check

    if "max_steps" in call_args:
        extra_args += "if max_steps is None: max_steps = -1\n"

    if "max_seq_length" not in call_args and "max_length" in call_args:
        max_seq_length_pre = """max_seq_length : Optional[int] = field(
        default = None,
        metadata = {'help': 'Maximum sequence length to truncate to.'},
    )"""
        max_seq_length_call = "max_seq_length = None,"
        max_seq_length_post = "self.max_seq_length = max_seq_length"
    else:
        max_seq_length_pre = ""
        max_seq_length_call = ""
        max_seq_length_post = ""

    # Read by unsloth.context_parallel; a field here keeps SFTConfig itself unpatched (pickling).
    if trainer_file == "sft_trainer" and "context_parallel_size" not in call_args:
        max_seq_length_pre += """
    context_parallel_size : Optional[int] = field(
        default = 1,
        metadata = {'help': 'Ranks per context parallel group. 1 disables it.'},
    )
    context_parallel_backend : Optional[str] = field(
        default = 'auto',
        metadata = {'help': 'Context parallel attention backend: auto (Ulysses unless the heads cannot be split, then ring), ulysses (keeps packing) or ring.'},
    )
    context_parallel_rotate_method : Optional[str] = field(
        default = 'allgather',
        metadata = {'help': 'Ring KV rotation: allgather or alltoall.'},
    )"""
        max_seq_length_call += (
            "context_parallel_size = 1,"
            "context_parallel_backend = 'auto',"
            "context_parallel_rotate_method = 'allgather',"
        )
        max_seq_length_post += (
            "\n        self.context_parallel_size = context_parallel_size"
            "\n        self.context_parallel_backend = context_parallel_backend"
            "\n        self.context_parallel_rotate_method = context_parallel_rotate_method"
        )
    elif (
        trainer_file in ("dpo_trainer", "grpo_trainer") and "context_parallel_size" not in call_args
    ):
        max_seq_length_pre += """
    context_parallel_size : Optional[int] = field(
        default = 1,
        metadata = {'help': 'Ranks per context parallel group (training forwards only). 1 disables it.'},
    )
    context_parallel_backend : Optional[str] = field(
        default = 'auto',
        metadata = {'help': 'Context parallel attention backend: auto (= ulysses); preference and RL trainers support ulysses.'},
    )"""
        max_seq_length_call += "context_parallel_size = 1,context_parallel_backend = 'auto',"
        max_seq_length_post += (
            "\n        self.context_parallel_size = context_parallel_size"
            "\n        self.context_parallel_backend = context_parallel_backend"
        )

    if trainer_file == "grpo_trainer" and "unsloth_distillation_coef" not in call_args:
        max_seq_length_pre += """
    unsloth_distillation_coef : Optional[float] = field(
        default = 0.0,
        metadata = {'help': 'On-policy distillation: adds -coef * (log q - log p_teacher) per sampled token to the advantages (Tinker uses 1.0). 0 disables it.'},
    )
    unsloth_distillation_teacher : Optional[str] = field(
        default = 'base',
        metadata = {'help': "Teacher for unsloth_distillation_coef: 'base' is the LoRA student's base model with the adapter disabled. Pass any other teacher as GRPOTrainer(teacher_model = model)."},
    )
    unsloth_distillation_terminal_tokens : Optional[str] = field(
        default = None,
        metadata = {'help': "Opt-in for unsloth_distillation_coef: comma separated stop tokens (e.g. '<|im_end|>,<|endoftext|>') scored as one stop action, their summed probability, for both student and teacher. None scores every token as itself."},
    )
    unsloth_sampler_kl_coef : Optional[float] = field(
        default = 0.0,
        metadata = {'help': 'StableReinforce: adds coef * KL(sampler || policy) per sampled token (Tinker uses 0.01). 0 disables it.'},
    )
    unsloth_sampler_kl_estimator : Optional[str] = field(
        default = 'k1',
        metadata = {'help': "Estimator for unsloth_sampler_kl_coef: 'k1' (log q - log p) or 'k3' (r - 1 - log r, r = p / q)."},
    )"""
        max_seq_length_call += (
            "unsloth_distillation_coef = 0.0,"
            "unsloth_distillation_teacher = 'base',"
            "unsloth_distillation_terminal_tokens = None,"
            "unsloth_sampler_kl_coef = 0.0,"
            "unsloth_sampler_kl_estimator = 'k1',"
        )
        max_seq_length_post += (
            "\n        self.unsloth_distillation_coef = unsloth_distillation_coef"
            "\n        self.unsloth_distillation_teacher = unsloth_distillation_teacher"
            "\n        self.unsloth_distillation_terminal_tokens = unsloth_distillation_terminal_tokens"
            "\n        self.unsloth_sampler_kl_coef = unsloth_sampler_kl_coef"
            "\n        self.unsloth_sampler_kl_estimator = unsloth_sampler_kl_estimator"
        )

    if "output_dir" in call_args:
        saving_check = (
            "if output_dir is None and save_strategy == 'steps' and save_steps == 500:\n"
            "    output_dir = 'unsloth_training_checkpoints'\n"
            "    save_strategy = 'no'\n"
        )
        extra_args += saving_check

    # sft_prepare_dataset reads a config None as unset, so SFT must not get None for serial.
    if "dataset_num_proc" in call_args:
        _serial_as_none = "False" if trainer_file == "sft_trainer" else "True"
        num_proc_check = (
            "try:\n"
            "    from unsloth_zoo.dataset_num_proc import get_dataset_num_proc as _unsloth_get_dataset_num_proc\n"
            "except Exception:\n"
            "    try:\n"
            "        from unsloth.dataset_num_proc import get_dataset_num_proc as _unsloth_get_dataset_num_proc\n"
            "    except Exception:\n"
            "        _unsloth_get_dataset_num_proc = None\n"
            "if _unsloth_get_dataset_num_proc is not None:\n"
            "    dataset_num_proc = _unsloth_get_dataset_num_proc("
            f"dataset_num_proc, serial_as_none = {_serial_as_none})\n"
        )
        extra_args += num_proc_check

    # TRL >= 1.16 defaults pad_to_multiple_of to "auto", so it counts as unset.
    if "pad_to_multiple_of" in call_args:
        pad_to_multiple_of = (
            "if os.environ.get('UNSLOTH_ENABLE_FLEX_ATTENTION', '0') == '1':\n"
            "    from unsloth_zoo.flex_attention import HAS_FLEX_ATTENTION\n"
            "    if HAS_FLEX_ATTENTION and (pad_to_multiple_of is None or pad_to_multiple_of == 'auto'):\n"
            "        from unsloth_zoo.flex_attention import FLEX_ATTENTION_BLOCK_SIZE\n"
            "        pad_to_multiple_of = FLEX_ATTENTION_BLOCK_SIZE\n"
            "\n"
        )
        extra_args += pad_to_multiple_of

    # Resolve the None loss_type / beta sentinels before any check reads them.
    if trainer_file == "grpo_trainer" and "loss_type" in call_args:
        _default_loss_type = "dapo" if trl_version >= Version("0.22.0") else "bnpo"
        extra_args += (
            "_unsloth_default_loss_type = loss_type is None\n"
            "if _unsloth_default_loss_type:\n"
            f"    loss_type = '{_default_loss_type}'\n"
        )
        if _default_loss_type == "dapo" and "beta" in call_args:
            extra_args += (
                "    if beta is None:\n"
                "        print(\"Unsloth: GRPO now defaults to TRL's loss_type = 'dapo' with beta = 0.0. Set loss_type = 'bnpo', beta = 0.001 for Unsloth's previous default.\")\n"
            )
    if trainer_file == "grpo_trainer" and "beta" in call_args:
        extra_args += (
            "if beta is None:\n"
            + (
                "    beta = 0.0 if str(loss_type).lower() in ('dapo', 'dr_grpo') else 0.001\n"
                if "loss_type" in call_args
                else "    beta = 0.001\n"
            )
            + "\n"
        )

    # sequence_mask multiplies token ratios, all < 1 under min_p / top_p, so the product shrinks with length.
    if trainer_file == "grpo_trainer" and "vllm_importance_sampling_mode" in call_args:
        extra_args += (
            "if vllm_importance_sampling_mode is None:\n"
            "    vllm_importance_sampling_mode = 'token_truncate'\n"
            + (
                "    if vllm_importance_sampling_correction:\n"
                "        print(\"Unsloth: the vLLM importance sampling correction is on by default, token-level truncated (vllm_importance_sampling_mode = 'token_truncate'). Set vllm_importance_sampling_correction = False to turn it off, or vllm_importance_sampling_mode = 'sequence_mask' for TRL's mode.\")\n"
                if "vllm_importance_sampling_correction" in call_args
                else ""
            )
        )

    # TRL >= 0.22 defaults scale_rewards to group.
    if "loss_type" in call_args and "scale_rewards" in call_args:
        check_dr_grpo = (
            "if loss_type.lower() == 'dr_grpo':\n"
            "    loss_type = 'dr_grpo'\n"
            "elif loss_type.lower() == 'dapo':\n"
            "    loss_type = 'dapo'\n"
            "if loss_type.lower() == 'dr_grpo':\n"
            "    if scale_rewards == None:\n"
            "        scale_rewards = True\n"
            "    elif scale_rewards == True or scale_rewards == 'group':\n"
            "        print('Unsloth: The Dr GRPO paper recommends setting `scale_rewards` to False! Will override. Set it to `None` to keep scaling.')\n"
            "        scale_rewards = False\n"
            # Only an explicit dapo gets the paper's settings: masking zeroes the update if all rows are truncated.
            "elif loss_type.lower() == 'dapo' and not _unsloth_default_loss_type:\n"
            "    if mask_truncated_completions is None:\n"
            "        print('Unsloth: The DAPO paper recommends `mask_truncated_completions = True` - we will set it.')\n"
            "        mask_truncated_completions = True\n"
            "    if epsilon_high is None:\n"
            "        print('Unsloth: The DAPO paper recommends `epsilon_high = 0.28` - we will set it.')\n"
            "        epsilon_high = 0.28\n"
            "    if beta != 0.0:\n"
            "        print(f'[WARNING] Unsloth: The DAPO paper recommends setting `beta = 0.0` to remove the KL term - You have set it to {beta}.')\n"
            # TRL clamps the CISPO weight at epsilon_high itself, so the 0.2 fallback would cap every weight below 1.
            "elif loss_type.lower() == 'cispo':\n"
            "    loss_type = 'cispo'\n"
            "    if epsilon_high is None:\n"
            "        print('Unsloth: CISPO caps the importance sampling weight at `epsilon_high`; the ScaleRL paper recommends `epsilon_high = 5.0` - we will set it.')\n"
            "        epsilon_high = 5.0\n"
            "    elif epsilon_high < 1.0:\n"
            "        print(f'[WARNING] Unsloth: CISPO caps the importance sampling weight at `epsilon_high` itself, not 1 + epsilon_high, so {epsilon_high} caps every weight below 1. The ScaleRL paper uses 4 to 8.')\n"
            "if mask_truncated_completions is None:\n"
            "    mask_truncated_completions = False\n"
            "\n"
        )
        if trainer_file != "grpo_trainer":
            check_dr_grpo = "_unsloth_default_loss_type = False\n" + check_dr_grpo
        extra_args += check_dr_grpo

    # GRPO on TRL < 0.20 crashes on the first step (no has_images / images, no reference logps path).
    if trainer_file == "grpo_trainer" and trl_version < Version("0.20.0"):
        extra_args += f"raise ImportError('Unsloth: GRPO needs trl >= 0.20.0, but trl=={trl_version} is installed. Please do `pip install --upgrade trl`.')\n"

    if (
        "per_device_train_batch_size" in call_args
        and "num_generations" in call_args
        and "steps_per_generation" in call_args
        and "generation_batch_size" in call_args
    ):
        check_num_generations = (
            "if steps_per_generation is None and generation_batch_size is None:\n"
            "    ga = gradient_accumulation_steps\n"
            "    world_size = int(os.environ.get('WORLD_SIZE', '1'))\n"
            "    if (ga * world_size * per_device_train_batch_size) % num_generations != 0:\n"
            "        print('Unsloth: We now expect `per_device_train_batch_size` * `gradient_accumulation_steps` * `world_size` to be a multiple of `num_generations`.\\n"
            "We will change the batch size of ' + str(per_device_train_batch_size) + ' to the `num_generations` of ' + str(num_generations))\n"
            "        per_device_train_batch_size = num_generations\n"
            "\n"
        )
        extra_args += check_num_generations
    # GOLD: TRL already checks generation_batch_size * num_generations == batch * grad accum.
    elif (
        "per_device_train_batch_size" in call_args
        and "num_generations" in call_args
        and trainer_file != "gold_trainer"
    ):
        if "steps_per_generation" not in call_args:
            print(f"Unsloth: Could not find `steps_per_generation` in {trainer_file}")
        if "generation_batch_size" not in call_args:
            print(f"Unsloth: Could not find `generation_batch_size` in {trainer_file}")

        check_num_generations = (
            "if (per_device_train_batch_size // num_generations) * num_generations != per_device_train_batch_size:\n"
            "    print('Unsloth: We now expect `per_device_train_batch_size` to be a multiple of `num_generations`.\\n"
            "We will change the batch size of ' + str(per_device_train_batch_size) + ' to the `num_generations` of ' + str(num_generations))\n"
            "    per_device_train_batch_size = num_generations\n"
            "\n"
        )
        extra_args += check_num_generations

    # These evaluate a prompt's answers together, so every evaluation batch must hold whole groups (TRL raises otherwise).
    if (
        trainer_file in ("grpo_trainer", "rloo_trainer", "sdft_trainer")
        and "per_device_eval_batch_size" in call_args
        and "num_generations" in call_args
    ):
        eval_generations = (
            "num_generations_eval or num_generations"
            if "num_generations_eval" in call_args
            else "num_generations"
        )
        extra_args += (
            f"_unsloth_eval_group = {eval_generations}\n"
            "if (per_device_eval_batch_size * int(os.environ.get('WORLD_SIZE', '1'))) % _unsloth_eval_group != 0:\n"
            "    _unsloth_eval_batch = -(-per_device_eval_batch_size // _unsloth_eval_group) * _unsloth_eval_group\n"
            "    if str(getattr(eval_strategy, 'value', eval_strategy)) != 'no':\n"
            "        print(f'Unsloth: Evaluation compares all {_unsloth_eval_group} answers of a prompt, so `per_device_eval_batch_size` changes from {per_device_eval_batch_size} to {_unsloth_eval_batch}.')\n"
            "    per_device_eval_batch_size = _unsloth_eval_batch\n"
            "\n"
        )

    if "eval_steps" in call_args and "eval_strategy" in call_args:
        check_eval_steps = (
            "if eval_steps is not None and eval_strategy != 'steps':\n"
            '    print(f\'Unsloth: `eval_steps = {eval_steps}` is ignored because `eval_strategy` is {getattr(eval_strategy, "value", eval_strategy)!r}. Set `eval_strategy = "steps"` to evaluate every `eval_steps` steps.\')\n'
            "\n"
        )
        extra_args += check_eval_steps

    if "temperature" in call_args:
        check_temperature = (
            "if temperature <= 0:\n"
            "    raise ValueError('Unsloth: Please set a positive non-zero temperature since your results will be wrong.')\n"
            "elif temperature >= 10:\n"
            "    raise ValueError('Unsloth: Please set a positive non-zero temperature less than 10, since sampling will be quite erratic.')\n"
            "\n"
        )
        extra_args += check_temperature

    if trainer_file in RL_CONFIG_CHANGES:
        process_extra_args = RL_CONFIG_CHANGES[trainer_file]
        for process_extra_arg in process_extra_args:
            extra_args += process_extra_arg(old_RLTrainer_source, old_RLConfig_source)

    extra_args = extra_args.split("\n")
    extra_args = "\n".join(" " * 8 + x for x in extra_args)
    RLConfig_arguments = arguments
    RLConfig_extra_args = extra_args
    RLConfig_call_args = call_args

    # Pin use_reentrant=True (non-reentrant aborts on packed compiled regions), except with context_fn/debug.
    RLConfig_post = (
        "        # Unsloth: keep the reentrant checkpoint path\n"
        "        if getattr(self, 'gradient_checkpointing', False):\n"
        "            _gc_kwargs = getattr(self, 'gradient_checkpointing_kwargs', None) or {}\n"
        "            if _gc_kwargs.get('context_fn') is None and not _gc_kwargs.get('debug', False):\n"
        "                # Remember a pin the user did not ask for: the MoE router aux loss needs it undone.\n"
        "                self._unsloth_pinned_reentrant = _gc_kwargs.get('use_reentrant') is not True\n"
        "                _gc_kwargs['use_reentrant'] = True\n"
        "                self.gradient_checkpointing_kwargs = _gc_kwargs\n"
        "                if hasattr(self, 'activation_checkpointing_kwargs'):\n"
        "                    self.activation_checkpointing_kwargs = _gc_kwargs\n"
    )

    if "optim" in call_args:
        RLConfig_post += (
            "        from unsloth.optimizers.flash_adamw import is_flash_adamw_marked, mark_flash_adamw, unmark_flash_adamw\n"
            "        if _unsloth_flash_adamw or is_flash_adamw_marked(self):\n"
            "            mark_flash_adamw(self)\n"
            "        else:\n"
            "            unmark_flash_adamw(self)\n"
            "        from unsloth.optimizers.adamw_4bit import is_adamw_4bit_marked, mark_adamw_4bit, unmark_adamw_4bit\n"
            "        if _unsloth_adamw_4bit or is_adamw_4bit_marked(self):\n"
            "            mark_adamw_4bit(self)\n"
            "        else:\n"
            "            unmark_adamw_4bit(self)\n"
            "        from unsloth.optimizers.muon import is_muon_marked, mark_muon, unmark_muon\n"
            "        if _unsloth_muon or is_muon_marked(self):\n"
            "            mark_muon(self, eight_bit = _unsloth_muon_8bit)\n"
            "        else:\n"
            "            unmark_muon(self)\n"
        )

    RLTrainer_extras = patch_functions(
        RLTrainer,
        trainer_file,
        RLTrainer_name,
        all_imports,
        imports,
        RLTrainer_source = old_RLTrainer_source,
    )
    if RLTrainer_extras is None:
        RLTrainer_extras = f"_Unsloth{RLTrainer_name} = {RLTrainer_name}"

    exec(f"from trl.trainer import ({RLTrainer_name}, {RLConfig_name},)")
    __RLTrainer_doc__ = eval(f"trl.trainer.{RLTrainer_name}").__doc__
    if __RLTrainer_doc__ is None:
        __RLTrainer_doc__ = ""
    __RLConfig_doc__ = eval(f"trl.trainer.{RLConfig_name}").__doc__
    if __RLConfig_doc__ is None:
        __RLConfig_doc__ = ""

    if trainer_file in RL_PRE_ITEMS:
        RL_pre = "\n".join(RL_PRE_ITEMS[trainer_file])
    else:
        RL_pre = ""

    if "SamplingParams" in old_RLTrainer_source:
        RL_pre = RL_pre + "\n" + inspect.getsource(vLLMSamplingParams)

    selective_log_softmax_code = inspect.getsource(selective_log_softmax)
    grpo_selective_log_softmax_code = inspect.getsource(grpo_selective_log_softmax)
    calculate_pad_tokens_in_prompt_code = inspect.getsource(calculate_pad_tokens_in_prompt)
    create_completion_attention_mask_code = inspect.getsource(create_completion_attention_mask)
    left_pack_padding_code = inspect.getsource(left_pack_padding)
    align_logprobs_with_mask_code = inspect.getsource(align_logprobs_with_mask)
    align_completion_tool_mask_code = inspect.getsource(align_completion_tool_mask)
    autotune_batch_and_chunks_code = inspect.getsource(autotune_batch_and_chunks)
    sanitize_logprob_code = inspect.getsource(sanitize_logprob)
    RLTrainer_source = RLTrainer_replacement.format(
        RLTrainer_name = RLTrainer_name,
        __RLTrainer_doc__ = __RLTrainer_doc__,
        RLTrainer_arguments = RLTrainer_arguments,
        # SFT asks in unsloth/trainer.py, before the packing choice, which can build the trainer twice.
        RLTrainer_config_reuse = ""
        if trainer_file == "sft_trainer"
        else "        args = config_for_trainer(args, locals().get('model'))\n",
        RLTrainer_extra_args = RLTrainer_extra_args,
        RLTrainer_decorator = "    @refused_trainer_leaves_model(drop = "
        f"{trainer_file in ('grpo_trainer', 'rloo_trainer')})\n"
        if "model" in inspect.signature(RLTrainer.__init__).parameters
        else "",
        RLTrainer_call_args = RLTrainer_call_args,
        RLTrainer_kwargs = ",**kwargs"[1 if RLTrainer_call_args.endswith(",") else 0 :],
        RLConfig_name = RLConfig_name,
        __RLConfig_doc__ = __RLConfig_doc__,
        RLConfig_arguments = RLConfig_arguments,
        RLConfig_extra_args = RLConfig_extra_args,
        RLConfig_call_args = RLConfig_call_args,
        RLConfig_kwargs = ",**kwargs"[1 if RLConfig_call_args.endswith(",") else 0 :],
        RLConfig_post = RLConfig_post,
        RLTrainer_extras = RLTrainer_extras,
        RLTrainer_post = RLTrainer_post,
        RL_pre = RL_pre,
        max_seq_length_pre = max_seq_length_pre,
        max_seq_length_call = max_seq_length_call,
        max_seq_length_post = max_seq_length_post,
        selective_log_softmax_code = selective_log_softmax_code,
        grpo_selective_log_softmax_code = grpo_selective_log_softmax_code,
        calculate_pad_tokens_in_prompt_code = calculate_pad_tokens_in_prompt_code,
        create_completion_attention_mask_code = create_completion_attention_mask_code,
        autotune_batch_and_chunks_code = autotune_batch_and_chunks_code,
        left_pack_padding_code = left_pack_padding_code,
        align_logprobs_with_mask_code = align_logprobs_with_mask_code,
        align_completion_tool_mask_code = align_completion_tool_mask_code,
        sanitize_logprob_code = sanitize_logprob_code,
    )

    if RLTrainer_name == "GRPOTrainer":
        base_options = """torch_compile_options = {
            "epilogue_fusion"   : True,
            "max_autotune"      : False,
            "shape_padding"     : True,
            "trace.enabled"     : False,
            "triton.cudagraphs" : False,"""

        if DEVICE_TYPE == "cuda":
            # TMA only if all visible cards are sm90+ (process-wide option); a card the probe cannot read means False.
            all_sm90 = (
                "(lambda caps: bool(caps) and len(caps) == torch.cuda.device_count() "
                "and min(c[0] for c in caps) >= 9)"
                '(__import__("unsloth.device_type", fromlist = ["cuda_visible_capabilities"])'
                ".cuda_visible_capabilities())"
            )
            # The sm90+ check only applies where zoo would request TMA at all.
            tma_matmul = all_sm90 if _persistent_tma_matmul_ok() else "False"
            cuda_options = f"""
            "triton.enable_persistent_tma_matmul": {tma_matmul},"""
            # cutlass options were added in PyTorch 2.8.0.
            if torch_version >= Version("2.8.0"):
                cuda_options += f"""
            "cuda.cutlass_epilogue_fusion_enabled": {all_sm90},
            "cuda.cutlass_tma_only": {all_sm90},"""
            # No cuda.* build knobs: CUTLASS only, and deprecated aliases that warn on torch 2.16.
            cuda_options += """
        }"""
            new_options = base_options + cuda_options
        else:
            new_options = (
                base_options
                + """
        }"""
            )

        pattern = r"torch_compile_options\s*=\s*\{[^}]*\}"

        RLTrainer_source = re.sub(pattern, new_options, RLTrainer_source, flags = re.DOTALL)

        if trl_version >= Version("1.4.0"):
            # The `elif is_peft_model(model) and args.beta != 0.0:` ref-adapter block exists from TRL 1.4.0 through 1.7.x. Anchored on the final ref_param copy so the following enable_input_require_grads() block is not swallowed.
            peft_pattern = (
                r"\s*elif is_peft_model\(model\) and args\.beta != 0\.0:"
                r".*?"
                r"ref_param\.data\.copy_\(param\.data\)"
            )

            replacement_comment = (
                "\n        # PEFT initialization logic removed via script for trl >= 1.4.0\n"
            )

            RLTrainer_source = re.sub(
                peft_pattern, replacement_comment, RLTrainer_source, flags = re.DOTALL
            )

            if trl_version >= Version("1.7.0"):
                # The optimized GRPO forward cannot compute the MoE router aux loss, so reject an explicit opt-in at init.
                RLTrainer_source = re.sub(
                    _GRPO_AUX_LOSS_ENABLED_LINE,
                    lambda m: m.group(0) + "\n" + m.group(1) + _GRPO_AUX_LOSS_REJECT,
                    RLTrainer_source,
                    count = 1,
                    flags = re.MULTILINE,
                )

        elif trl_version >= Version("0.27.0"):
            peft_pattern = (
                r"\s*if is_peft_available\(\) and is_peft_model\(model\) and args\.beta != 0\.0:"
                r".*?"
                r"param\.data = param\.data\.to\(torch\.bfloat16\)"
            )

            replacement_comment = (
                "\n        # PEFT initialization logic removed via script for trl >= 0.27.0\n"
            )

            RLTrainer_source = re.sub(
                peft_pattern, replacement_comment, RLTrainer_source, flags = re.DOTALL
            )

        elif trl_version >= Version("0.26.0"):
            peft_block_pattern = (
                r"\s*if is_peft_available\(\) and isinstance\(model, PeftModel\) and peft_config is not None:"
                r".*?"
                r"param\.data = param\.data\.to\(torch\.bfloat16\)"
            )

            RLTrainer_source = re.sub(
                peft_block_pattern,
                "\n        # TRL PEFT 0.26.0 initialization logic removed on unsloth side.\n",
                RLTrainer_source,
                flags = re.DOTALL,
            )

    # TRL 0.26.0's bfloat16 cast ignores the user's dtype and breaks GradScaler with fp16=True.
    RLTrainer_source = RLTrainer_source.replace(
        'if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):',
        "if False:",
    )
    RLTrainer_source = re.sub(_TRL_QLORA_CAST_GUARD, "if False:", RLTrainer_source)

    if RLTrainer_name == "SFTTrainer":
        original_text = (
            'self._signature_columns = ["input_ids", "attention_mask", "completion_mask"]'
        )
        new_text = (
            'self._signature_columns = ["input_ids", "attention_mask", "completion_mask","labels"]'
        )
        RLTrainer_source = RLTrainer_source.replace(original_text, new_text)

        # Do not force _is_vlm to False: that errors on a vision dataset in TRL 0.27.1+.
        _vlm_check_original = (
            '        self._is_vision_dataset = "image" in dataset_sample or "images" in dataset_sample\n'
            "        if self._is_vision_dataset and not self._is_vlm:"
        )
        _vlm_check_patched = (
            '        self._is_vision_dataset = "image" in dataset_sample or "images" in dataset_sample\n'
            "        # Unsloth: override _is_vlm for VLM models that pass a bare tokenizer\n"
            "        if not self._is_vlm and self._is_vision_dataset:\n"
            "            _m = model\n"
            '            if hasattr(_m, "model"): _m = _m.model\n'
            '            if hasattr(getattr(_m, "config", None), "vision_config") or \\\n'
            '               _m.__class__.__name__.endswith("ForConditionalGeneration"):\n'
            "                self._is_vlm = True\n"
            "        if self._is_vision_dataset and not self._is_vlm:"
        )
        if _vlm_check_original in RLTrainer_source:
            RLTrainer_source = RLTrainer_source.replace(_vlm_check_original, _vlm_check_patched)

        # TRL 0.22.x keys off _is_vlm, so its vision-only columns never overlap the tokenized ones.
        _sig_vlm_old = 'self._signature_columns = ["messages", "prompt", "completion", "images"]'
        _sig_vlm_new = (
            'self._signature_columns = ["messages", "prompt", "completion", "images",'
            ' "input_ids", "labels", "attention_mask", "seq_lengths", "completion_mask", "assistant_masks"]'
        )
        RLTrainer_source = RLTrainer_source.replace(_sig_vlm_old, _sig_vlm_new)

        RLTrainer_source = _backport_vision_dataset_gate(RLTrainer_source)

        # sft_prepare_dataset needs the model reference to detect token_type_ids.
        RLTrainer_source = re.sub(
            _SFT_PREPARE_DATASET_PATTERN,
            _SFT_PREPARE_DATASET_REPLACEMENT,
            RLTrainer_source,
            count = 1,
        )

    # Drop TRL's batch_size=1 padding-free warning; TRL has shipped both spellings.
    for _typo in ("anihilate", "annihilate"):
        _idx = RLTrainer_source.find(_typo)
        if _idx == -1:
            continue
        _block_start = RLTrainer_source.rfind("if args.per_device_train_batch_size == 1", 0, _idx)
        if _block_start == -1:
            continue
        _line_start = RLTrainer_source.rfind("\n", 0, _block_start)
        _close = RLTrainer_source.find(")", _idx)
        if _close == -1:
            continue
        _block_end = RLTrainer_source.find("\n", _close)
        if _block_end == -1:
            continue
        RLTrainer_source = RLTrainer_source[:_line_start] + RLTrainer_source[_block_end:]
        break

    # TRL converts a plain TrainingArguments to its own config, which lacks the unsloth fields (#3931).
    RLTrainer_source = RLTrainer_source.replace(
        f"args = {RLConfig_name}(**dict_args)",
        f"args = Unsloth{RLConfig_name}(**dict_args)",
    )

    if __RLConfig_doc__ != "" and RLTrainer_source.count(__RLTrainer_doc__) == 2:
        RLTrainer_source = RLTrainer_source.replace(__RLTrainer_doc__, "", 1)

    RLTrainer_source = re.sub(r"[\n]{3,}", "\n", RLTrainer_source)

    # The generated module has no package, so function-level relative imports must be absolute.
    _source_package = getattr(inspect.getmodule(RLTrainer), "__package__", None)
    if _source_package:
        RLTrainer_source = re.sub(
            r"^([ \t]*from[ \t]+)(\.+[\w.]*)([ \t]+import[ \t])",
            lambda m: m.group(1)
            + importlib.util.resolve_name(m.group(2), _source_package)
            + m.group(3),
            RLTrainer_source,
            flags = re.MULTILINE,
        )

    _resolved_module = _trainer_resolved_module or _config_resolved_module
    _model_location = (
        _resolved_module.__name__ if _resolved_module is not None else trainer.__name__
    )
    created_module = create_new_function(
        f"Unsloth{RLTrainer_name}",
        RLTrainer_source,
        _model_location,
        imports,
        overwrite = False,
    )
    patched_trainer = getattr(created_module, f"Unsloth{RLTrainer_name}")
    if trainer_file == "grpo_trainer":
        _patch_resume_from_checkpoint_memory(patched_trainer)
    elif RLTrainer_name in ("DPOTrainer", "KTOTrainer"):
        _patch_base_reference_resume(patched_trainer)
    if RLTrainer_name in ("DPOTrainer", "KTOTrainer", "GRPOTrainer", "RLOOTrainer"):
        from .lora_init import guard_copied_adapter_init

        # Also for adapters PEFT or TRL made without Unsloth's get_peft_model.
        guard_copied_adapter_init()

    exec(
        f"trl.{RLTrainer_name} = created_module.Unsloth{RLTrainer_name}",
        locals(),
        globals(),
    )
    exec(
        f"trl.trainer.{RLTrainer_name} = created_module.Unsloth{RLTrainer_name}",
        locals(),
        globals(),
    )
    exec(
        f"trl.trainer.{trainer_file}.{RLTrainer_name} = created_module.Unsloth{RLTrainer_name}",
        locals(),
        globals(),
    )

    exec(
        f"trl.{RLConfig_name} = created_module.Unsloth{RLConfig_name}",
        locals(),
        globals(),
    )
    exec(
        f"trl.trainer.{RLConfig_name} = created_module.Unsloth{RLConfig_name}",
        locals(),
        globals(),
    )
    exec(
        f"trl.trainer.{trainer_file}.{RLConfig_name} = created_module.Unsloth{RLConfig_name}",
        locals(),
        globals(),
    )
    _displaced_config = None
    # On exit, TRL 1.0.0+'s disable_gradient_checkpointing overwrites Unsloth's checkpointing wrapper.
    try:
        config_module_name = trainer_file.replace("_trainer", "_config")
        config_module = importlib.import_module(f"trl.trainer.{config_module_name}")
        if hasattr(config_module, RLConfig_name):
            # Some TRL releases put a thin wrapper class here; its instances need the pristine class's pickling fallback.
            _displaced_config = getattr(config_module, RLConfig_name)
            setattr(
                config_module,
                RLConfig_name,
                getattr(created_module, f"Unsloth{RLConfig_name}"),
            )
    except Exception:
        pass
    _patched_config = getattr(created_module, f"Unsloth{RLConfig_name}", None)
    _patch_config_pickle_identity(RLConfig, _patched_config)
    if _patched_config is not None:
        try:
            from ._gc_config_default import track_explicit_gradient_checkpointing
            track_explicit_gradient_checkpointing(_patched_config)
        except Exception as e:
            logger.info(
                f"Unsloth: Could not track explicit gradient_checkpointing on {RLConfig_name}: {e}"
            )
        if trainer_file in _KEEPS_CHOSEN_EVAL_BATCH:
            from .rl_config_compat import track_chosen_eval_batch
            track_chosen_eval_batch(_patched_config)
    if _patched_config is not None:
        _register_config_pickle_fallback(_displaced_config, _patched_config)

    # Every patched trainer, not only SFT, takes LoRA+ and embedding learning rates.
    try:
        _wrap_lr_groups_optimizer(getattr(created_module, f"Unsloth{RLTrainer_name}"))
    except Exception as e:
        logger.info(
            f"Unsloth: Could not route LoRA+ / embedding learning rates for {RLTrainer_name}: {e}"
        )
    if trainer_file == "sft_trainer":
        try:
            for _config_base in getattr(created_module, f"Unsloth{RLConfig_name}").__mro__[1:]:
                if not _is_unsloth_patched_config(_config_base):
                    _pin_pristine_sft_loss_type(_config_base)
                    break
        except Exception as e:
            logger.info(f"Unsloth: Could not pin the {RLConfig_name} loss_type: {e}")
        try:
            _widen_sft_config_instance_check(_patched_config)
        except Exception as e:
            logger.info(f"Unsloth: Could not widen the {RLConfig_name} isinstance check: {e}")
        try:
            # Called here, not at import, so TRL's trainer modules exist and are rebound in one pass.
            _guard_kbit_prep_against_peft_models()
        except Exception as e:
            logger.info(f"Unsloth: Could not guard the kbit prep against PEFT models: {e}")
        try:
            _wrap_sft_evaluate_cap(getattr(created_module, f"Unsloth{RLTrainer_name}"))
        except Exception as e:
            logger.info(f"Unsloth: Could not wrap evaluate for {RLTrainer_name}: {e}")
        # The sft_trainer_prediction_step edit only sees SFTTrainer's own source, so check what actually runs.
        _skipper = _sft_prediction_step_skips_unsloth(patched_trainer)
        if _skipper is not None:
            logger.warning_once(
                f"Unsloth: {_skipper}.prediction_step does not call super(), so evaluate() and predict() "
                f"skip Unsloth's prediction_step: compute_metrics and predict() can get empty logits. "
                f"Please report this TRL version ({trl.__version__}) to Unsloth."
            )

    try:
        _wrap_full_eval_keeps_trainable_dtype(getattr(created_module, f"Unsloth{RLTrainer_name}"))
    except Exception as e:
        logger.info(f"Unsloth: Could not wrap the full-eval cast for {RLTrainer_name}: {e}")

    if trainer_file in ("dpo_trainer", "kto_trainer"):
        # TRL's hash_module fails on DTensors.
        if callable(getattr(created_module, "hash_module", None)):
            created_module.hash_module = functools.partial(
                _sharded_reference_hash, created_module.hash_module
            )
        try:
            _wrap_fsdp2_precompute_reshard(getattr(created_module, f"Unsloth{RLTrainer_name}"))
        except Exception as e:
            logger.info(f"Unsloth: Could not reshard {RLTrainer_name}'s reference precompute: {e}")

    if trainer_file in ("dpo_trainer", "kto_trainer"):
        try:
            _wrap_dpo_precompute_cache_key(getattr(created_module, f"Unsloth{RLTrainer_name}"))
        except Exception as e:
            logger.info(
                f"Unsloth: Could not key {RLTrainer_name}'s reference cache on ld_alpha / RoPE: {e}"
            )

    try:
        _wrap_precompute_attention_dropout(getattr(created_module, f"Unsloth{RLTrainer_name}"))
    except Exception as e:
        logger.info(f"Unsloth: Could not wrap {RLTrainer_name}'s reference scoring: {e}")

    if trainer_file in ("grpo_trainer", "rloo_trainer", "dpo_trainer"):
        try:
            from ._repeated_images import install_repeated_images
            install_repeated_images(getattr(created_module, f"Unsloth{RLTrainer_name}"))
        except Exception as e:
            logger.info(f"Unsloth: Could not reuse {RLTrainer_name}'s processed images: {e}")

    if trainer_file in ("rloo_trainer", "online_dpo_trainer"):
        # Both can score vLLM samples with the trainer, as GRPO does.
        try:
            _wrap_grpo_vllm_lora_rounding(getattr(created_module, f"Unsloth{RLTrainer_name}"))
        except Exception as e:
            logger.info(f"Unsloth: Could not wrap the vLLM LoRA rounding for {RLTrainer_name}: {e}")

    if trainer_file in ("grpo_trainer", "rloo_trainer"):
        from ._neftune import wrap_rollout_scoring
        wrap_rollout_scoring(getattr(created_module, f"Unsloth{RLTrainer_name}"))

    if trainer_file == "rloo_trainer":
        # Restore eval mode after generation's for_training(), or RLOO eval batches fill the training buffer.
        try:
            _wrap_grpo_generate_and_score(getattr(created_module, f"Unsloth{RLTrainer_name}"))
        except Exception as e:
            logger.info(
                f"Unsloth: Could not wrap _generate_and_score_completions for {RLTrainer_name}: {e}"
            )

    if trainer_file == "grpo_trainer":
        # Inside the optimizer-parking wrapper below, so a parked optimizer also covers the partial rollout.
        try:
            from ._partial_rollout import wrap_grpo_partial_rollout
            wrap_grpo_partial_rollout(getattr(created_module, f"Unsloth{RLTrainer_name}"))
        except Exception as e:
            logger.info(f"Unsloth: Could not wrap GRPO partial rollout for {RLTrainer_name}: {e}")
        try:
            _wrap_grpo_vllm_lora_rounding(getattr(created_module, f"Unsloth{RLTrainer_name}"))
        except Exception as e:
            logger.info(f"Unsloth: Could not wrap the vLLM LoRA rounding for {RLTrainer_name}: {e}")
        try:
            _wrap_grpo_generate_and_score(getattr(created_module, f"Unsloth{RLTrainer_name}"))
        except Exception as e:
            logger.info(
                f"Unsloth: Could not wrap _generate_and_score_completions for {RLTrainer_name}: {e}"
            )
        try:
            _wrap_grpo_hidden_states_fallback(getattr(created_module, f"Unsloth{RLTrainer_name}"))
        except Exception as e:
            logger.info(
                f"Unsloth: Could not wrap GRPO hidden-state fallback for {RLTrainer_name}: {e}"
            )
        try:
            _wrap_grpo_ddp_gradient_sync(getattr(created_module, f"Unsloth{RLTrainer_name}"))
        except Exception as e:
            logger.info(f"Unsloth: Could not wrap GRPO DDP gradient sync for {RLTrainer_name}: {e}")
    from ._rl_scoring_length import wrap_rl_scoring_overlength

    if trainer_file == "grpo_trainer":
        # Before context parallelism, which wraps the scoring methods it finds on the class.
        wrap_rl_scoring_overlength(
            getattr(created_module, f"Unsloth{RLTrainer_name}"), trainer_file
        )
    if trainer_file in ("dpo_trainer", "grpo_trainer"):
        try:
            trainer_cls = getattr(created_module, f"Unsloth{RLTrainer_name}")
            cp_module = sys.modules.get(__name__.rsplit(".", 2)[0] + ".context_parallel")
            if cp_module is not None and not hasattr(cp_module, "patch_rl_trainer"):
                # context_parallel is mid-import (its unsloth.utils import loaded us); it patches these at its end.
                cp_module.__dict__.setdefault("_DEFERRED_RL_TRAINERS", []).append(
                    (trainer_cls, trainer_file)
                )
            else:
                from ..context_parallel import patch_rl_trainer
                patch_rl_trainer(trainer_cls, trainer_file)
        except Exception as e:
            logger.warning(f"Unsloth: Could not add context parallelism to {RLTrainer_name}: {e}")
            try:
                from ._utils import guard_config_cp_after_patch_failure
                guard_config_cp_after_patch_failure(
                    getattr(created_module, f"Unsloth{RLTrainer_name}"), e
                )
            except Exception:
                pass
    if trainer_file == "ppo_trainer":
        try:
            ppo_trainer = getattr(created_module, f"Unsloth{RLTrainer_name}")
            _wrap_ppo_train(ppo_trainer)
            if not getattr(ppo_trainer.train, "_unsloth_marks_models", False):
                # PPO has its own train(), which never calls Trainer.train.
                from ._utils import _trainer_marking_wrapper
                ppo_trainer.train = _trainer_marking_wrapper(ppo_trainer.train, "before")
        except Exception as e:
            logger.info(f"Unsloth: Could not wrap PPO rollouts for {RLTrainer_name}: {e}")
    if trainer_file in ("distillation_trainer", "server_distillation_trainer"):
        _wrap_distillation_padding_mask(getattr(created_module, f"Unsloth{RLTrainer_name}"))
    if trainer_file == "server_distillation_trainer":
        try:
            from ._server_distillation import wrap_server_distillation
            trainer_cls = getattr(created_module, f"Unsloth{RLTrainer_name}")
            if wrap_server_distillation(trainer_cls):
                _wrap_grpo_hidden_states_fallback(trainer_cls, attributes = ("model",))
        except Exception as e:
            logger.info(f"Unsloth: Could not route {RLTrainer_name} through hidden states: {e}")
    if trainer_file == "grpo_trainer":
        try:
            from ._on_policy_distillation import wrap_grpo_on_policy_distillation
            wrap_grpo_on_policy_distillation(getattr(created_module, f"Unsloth{RLTrainer_name}"))
        except Exception as e:
            logger.info(
                f"Unsloth: Could not wrap GRPO on-policy distillation for {RLTrainer_name}: {e}"
            )
    if trainer_file == "gkd_trainer" and "_unsloth_trl_compute_loss" in RLTrainer_source:
        try:
            _wrap_grpo_hidden_states_fallback(
                getattr(created_module, f"Unsloth{RLTrainer_name}"),
                attributes = ("model", "teacher_model"),
            )
        except Exception as e:
            logger.info(
                f"Unsloth: Could not wrap GKD hidden-state fallback for {RLTrainer_name}: {e}"
            )
    if trainer_file in _HIDDEN_STATES_FALLBACK_TRAINERS:
        try:
            _wrap_grpo_hidden_states_fallback(getattr(created_module, f"Unsloth{RLTrainer_name}"))
        except Exception as e:
            logger.info(f"Unsloth: Could not wrap hidden-state fallback for {RLTrainer_name}: {e}")
    try:
        _wrap_nonfinite_loss_log(getattr(created_module, f"Unsloth{RLTrainer_name}"))
    except Exception as e:
        logger.info(f"Unsloth: Could not wrap the loss log of {RLTrainer_name}: {e}")
    if trainer_file == "dpo_trainer":
        try:
            from .dpo import wrap_dpo_label_smoothing_warning
            wrap_dpo_label_smoothing_warning(getattr(created_module, f"Unsloth{RLTrainer_name}"))
        except Exception as e:
            logger.info(
                f"Unsloth: Could not add the label_smoothing check to {RLTrainer_name}: {e}"
            )
    if trainer_file in ("grpo_trainer", "rloo_trainer"):
        try:
            from .ref_offload import wrap_reference_offload
            wrap_reference_offload(getattr(created_module, f"Unsloth{RLTrainer_name}"))
        except Exception as e:
            logger.info(f"Unsloth: Could not add the reference offload to {RLTrainer_name}: {e}")
    if trainer_file in (
        "dpo_trainer",
        "kto_trainer",
        "grpo_trainer",
        "rloo_trainer",
        "gkd_trainer",
        "distillation_trainer",
    ):
        # Must follow the reference offload wrapper: sharding declines an offloaded reference.
        try:
            from .fsdp2_native import wrap_native_fsdp2_shard_reference
            wrap_native_fsdp2_shard_reference(getattr(created_module, f"Unsloth{RLTrainer_name}"))
        except Exception as e:
            logger.info(
                f"Unsloth: Could not add the FSDP2 reference sharding to {RLTrainer_name}: {e}"
            )
    if trainer_file in ("dpo_trainer", "orpo_trainer", "cpo_trainer"):
        try:
            from .dpo_prefix_share import wrap_preference_trainer
            wrap_preference_trainer(getattr(created_module, f"Unsloth{RLTrainer_name}"))
        except Exception as e:
            logger.info(
                f"Unsloth: Could not add the shared-prefix forward to {RLTrainer_name}: {e}"
            )
    if trainer_file == "kto_trainer":
        try:
            from .dpo_prefix_share import wrap_varlen_trainer
            wrap_varlen_trainer(getattr(created_module, f"Unsloth{RLTrainer_name}"))
        except Exception as e:
            logger.info(f"Unsloth: Could not add the padding-free forward to {RLTrainer_name}: {e}")
    if trainer_file == "reward_trainer":
        try:
            from .dpo_prefix_share import wrap_reward_trainer
            wrap_reward_trainer(getattr(created_module, f"Unsloth{RLTrainer_name}"))
        except Exception as e:
            logger.info(
                f"Unsloth: Could not add the shared-prefix forward to {RLTrainer_name}: {e}"
            )
    wrap_rl_scoring_overlength(getattr(created_module, f"Unsloth{RLTrainer_name}"), trainer_file)


# The AST fused-head forward ignores UNSLOTH_RETURN_HIDDEN_STATES, so these trainers need the fallback.
_HIDDEN_STATES_FALLBACK_TRAINERS = frozenset(
    (
        "dpo_trainer",
        "kto_trainer",
        "orpo_trainer",
        "cpo_trainer",
        "bco_trainer",
        "online_dpo_trainer",
        "xpo_trainer",
        "nash_md_trainer",
        "rloo_trainer",
    )
)


# TRL 1.10+ rejects list train_dataset; only list or tuple, since IterableDataset skips TRL streaming
_LIST_TRAIN_DATASET_TRAINERS = frozenset(("sft_trainer", "grpo_trainer", "rloo_trainer"))
_TRL_TRAIN_DATASET_TYPE_CHECK = re.compile(
    r"(elif\s+not\s+isinstance\(\s*train_dataset\s*,\s*)\(?\s*(Dataset(?:\s*,\s*IterableDataset)?)\s*\)?(\s*\)\s*:)"
)


def _allow_list_train_dataset(function, source, trainer_file):
    if trainer_file not in _LIST_TRAIN_DATASET_TRAINERS:
        return source
    if function == "__init__":
        return _TRL_TRAIN_DATASET_TYPE_CHECK.sub(r"\1(\2, list, tuple)\3", source)
    if function == "_reject_skip_prepare_without_labels":
        return source.replace(
            "cols = get_dataset_column_names(dataset)",
            "cols = _unsloth_dataset_column_names(dataset)",
        )
    return source


# TRL >= 1.0 DPOTrainer / >= 1.10 KTOTrainer copy the default adapter into a "ref" adapter.
_DPO_REF_ADAPTER_BLOCK = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?:ref_config[ \t]*=[ \t]*default_config[ \t]*\n"
    r"(?:(?P=indent)(?!model\.add_adapter\b)[^\n]*\n)*"
    r"(?P=indent))?"
    r"model\.add_adapter\(\s*[\"']ref[\"']\s*,\s*"
    r"(?:ref_config|default_config|model\.peft_config\[\s*[\"']default[\"']\s*\])\s*\)[ \t]*\n"
    r"(?P<body>(?:(?:(?P=indent)[^\n]*|[ \t]*)\n)*?"
    r"(?P=indent)[ \t]*ref_param\.data\.copy_\(param\.data\)[ \t]*)$",
    flags = re.MULTILINE,
)


# Owner of TRL 0.27+ add_adapter("ref") in GRPO (beta != 0) / RLOO: `if is_peft_available() and ...` to 1.3, `elif` after.
_RL_REF_ADAPTER_HEADER = re.compile(
    r"^(?P<head>[ \t]*(?:el)?if\s+)(?:is_peft_available\(\)\s+and\s+)?is_peft_model\(model\)"
    r"(?:\s+and\s+args\.beta\s*!=\s*0(?:\.0)?)?\s*:(?P<tail>[ \t]*(?:#.*)?)$"
)


# TRL main (#8945) spells the GRPO / RLOO owner condition over several lines.
_RL_REF_ADAPTER_MULTILINE_HEADER = re.compile(
    r"^(?:el)?if\s*\((?:is_peft_available\(\)\s+and\s+)?is_peft_model\(model\)(?:\s+and\s+.*)?\)\s*:$"
)


def _is_rl_ref_adapter_multiline_header(lines, close, indent):
    """True if lines[close] is the `):` ending a multi-line `if (` / `elif (` that owns the "ref" adapter code."""
    if not re.match(r"^\)\s*:\s*(?:#.*)?$", lines[close].strip()):
        return False
    for k in range(close - 1, -1, -1):
        line = lines[k]
        if (
            line.strip()
            and not line.lstrip().startswith("#")
            and len(line) - len(line.lstrip()) <= indent
        ):
            if len(line) - len(line.lstrip()) < indent or not re.match(
                r"^(?:el)?if\s*\(\s*(?:#.*)?$", line.strip()
            ):
                return False
            condition = " ".join(
                x.split("#")[0].strip() for x in lines[k : close + 1] if x.split("#")[0].strip()
            )
            condition = re.sub(r"\(\s+", "(", re.sub(r"\s+\)", ")", condition))
            return "ref_model" not in condition and bool(
                _RL_REF_ADAPTER_MULTILINE_HEADER.match(condition)
            )
    return False


def _skip_rl_ref_adapter(init):
    """vLLM's LoRA sync rejects the "ref" adapter's weights; disable_adapter() is the reference."""
    # The header stays and its body goes under `if False:`, so an elif / else chain keeps its meaning.
    lines = init.split("\n")
    for i, line in enumerate(lines):
        if line.lstrip().startswith("#") or not re.search(r"\.add_adapter\(\s*[\"']ref[\"']", line):
            continue
        depth = len(line) - len(line.lstrip())
        for j in range(i - 1, -1, -1):
            above = lines[j]
            if not above.strip() or above.lstrip().startswith("#"):
                continue
            indent = len(above) - len(above.lstrip())
            if indent >= depth:
                continue
            depth = indent
            if _RL_REF_ADAPTER_HEADER.match(above) or _is_rl_ref_adapter_multiline_header(
                lines, j, indent
            ):
                end = j + 1
                while end < len(lines) and (
                    not lines[end].strip() or len(lines[end]) - len(lines[end].lstrip()) > indent
                ):
                    end += 1
                while end > j + 1 and not lines[end - 1].strip():
                    end -= 1
                body = lines[j + 1 : end]
                inner = min(len(x) - len(x.lstrip()) for x in body if x.strip())
                lines[j + 1 : end] = [
                    " " * inner
                    + "if False:  # Unsloth: no frozen ref adapter, the base model is the reference"
                ] + [("    " + x) if x.strip() else x for x in body]
                break
            if (
                above.lstrip().startswith(("if ", "elif ", "def "))
                or re.match(r"^\)\s*(?:->.*)?:\s*(?:#.*)?$", above.strip())
                or indent == 0
            ):
                break  # another condition owns it (DPO's ref_model is None, ...): leave it
        else:
            continue
        break
    return "\n".join(lines)


def _guard_ref_adapter_for_tp(init, trainer = "DPOTrainer"):
    def _guard(match):
        indent = match.group("indent")
        lines = match.group(0).split("\n")
        body = "\n".join("    " + line if line.strip() else line for line in lines)
        return (
            f"{indent}self._unsloth_base_reference = _unsloth_tp_skip_ref_adapter(model, {trainer!r})\n"
            f"{indent}if not self._unsloth_base_reference:\n{body}"
        )

    # TRL 1.21 counts an unchanged modules_to_save as trained; Unsloth's check does not.
    init = init.replace(
        "not is_adapter_zero_initialized(model)",
        'not self.__dict__.setdefault("_unsloth_base_reference", '
        f"_unsloth_tp_skip_ref_adapter(model, {trainer!r}))",
    )
    guarded, found = _DPO_REF_ADAPTER_BLOCK.subn(_guard, init, count = 1)
    if (
        not found
        and re.search(r"\.add_adapter\(\s*[\"']ref[\"']", init)
        or "is_adapter_zero_initialized(" in guarded
    ):
        logger.warning(
            f"Unsloth: this TRL version builds the reference of {trainer} in a new way. A run resumed from a "
            "checkpoint may score against another reference model. Use the TRL version that Unsloth installs."
        )
    return guarded


def _patch_base_reference_resume(cls):
    """Resuming a fresh-LoRA checkpoint loaded as the model must keep the base as reference, not its trained copy."""
    save = method_to_wrap(cls, "_save")
    load = method_to_wrap(cls, "_load_from_checkpoint")
    if save is None or load is None or getattr(load, "_unsloth_base_resume", False):
        return
    from .fsdp2_native import is_native_fsdp2

    @functools.wraps(save)
    def _save(
        self,
        output_dir = None,
        *args,
        **kwargs,
    ):
        result = save(self, output_dir, *args, **kwargs)
        folder = str(output_dir or self.args.output_dir)
        if os.path.basename(os.path.normpath(folder)).startswith("checkpoint-"):
            mark_base_reference(self, folder)
            if (
                getattr(self, "_unsloth_base_reference", False)
                and getattr(self.args, "should_save", True)
                and is_native_fsdp2(self.model)
                and "ref" in self.model.peft_config
                and os.path.dirname(os.path.realpath(folder))
                == os.path.realpath(self.args.output_dir)
            ):
                shutil.rmtree(os.path.join(folder, "ref"), ignore_errors = True)
        return result

    @functools.wraps(load)
    def _load_from_checkpoint(
        self,
        resume_from_checkpoint,
        model = None,
        **kwargs,
    ):
        if model is not None:
            refuse_other_reference(self, resume_from_checkpoint)
        was_base = getattr(self, "_unsloth_base_reference", None)
        configs = getattr(self.model, "peft_config", None)
        if (
            model is not None
            or was_base is None
            or not configs
            or getattr(self, "ref_model", None) is not None
        ):
            return load(self, resume_from_checkpoint, model = model, **kwargs)
        native = is_native_fsdp2(self.model)
        folder = os.path.join(resume_from_checkpoint, "ref")
        saved = os.path.isfile(os.path.join(folder, "adapter_config.json"))
        # With the marker, "ref/" is left from an older run in the same output_dir.
        base = os.path.isfile(os.path.join(resume_from_checkpoint, BASE_REFERENCE_MARKER)) or (
            was_base and not saved
        )
        had_ref = "ref" in configs
        trainer_ref = getattr(self.model, "_unsloth_trainer_ref", False)
        added = saved and not had_ref and not base
        if added:
            # Add first: load fills only known adapters; transformers 4 would skip the policy beside an unknown one.
            _add_frozen_adapter(self.model, "ref", folder)
        before = None
        if saved and not base and (added or getattr(self.args, "precompute_ref_log_probs", False)):
            before = _reference_digest(self.model)
        # The old ref's token tables would overwrite the model's, and another LoRA rank would stop the load.
        self._unsloth_skip_old_ref = saved and base
        try:
            result = load(self, resume_from_checkpoint, model = model, **kwargs)
        finally:
            del self._unsloth_skip_old_ref
        if added or trainer_ref:
            self.model._unsloth_trainer_ref = True
        if base:
            self._unsloth_base_reference = True
            if "ref" in self.model.peft_config and not native:
                self.model.delete_adapter("ref")
            if had_ref:
                _rescore_base_reference(self)
                logger.info(
                    "Unsloth: this checkpoint was trained against the base model, so the base stays the reference."
                )
        elif saved:
            self._unsloth_base_reference = False
            after = before and _reference_digest(self.model)
            if added and after == before:
                raise RuntimeError(
                    f"Unsloth: could not load the reference adapter this run was trained against from {folder}. "
                    "Start from the adapter the first run started from, then resume."
                )
            if after != before:
                _rescore_base_reference(self, "-unsloth-saved-ref-" + after)
        return result

    _load_from_checkpoint._unsloth_base_resume = True
    cls._save = _save
    cls._load_from_checkpoint = _load_from_checkpoint


def _add_frozen_adapter(model, name, folder):
    from peft import LoraConfig, PeftConfig

    config = PeftConfig.from_pretrained(folder, local_files_only = True)
    if isinstance(config, LoraConfig):
        config.init_lora_weights = True  # PiSSA and friends would split the base weights again
    config.inference_mode = True
    trainable = [p for p in model.parameters() if p.requires_grad]
    model.add_adapter(name, config)
    for p in trainable:
        p.requires_grad_(True)


def _reference_digest(model):
    import hashlib

    from accelerate.utils import gather_object

    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        if ".ref." in name or name.endswith(".ref"):
            digest.update(name.encode())
            _hash_in_pieces(digest, param.to_local() if hasattr(param, "to_local") else param)
    ranks = gather_object([digest.hexdigest()])
    return hashlib.sha256("".join(ranks).encode()).hexdigest()


def _rescore_base_reference(trainer, reference = "-unsloth-base"):
    args = trainer.args
    if not getattr(args, "precompute_ref_log_probs", False):
        return
    if getattr(trainer, "_precompute_model_hash", None) is not None:
        trainer._precompute_model_hash += reference

    def rescore(dataset, name, batch_size):
        columns = [c for c in dataset.column_names if re.fullmatch(r"ref(erence)?_(\w+_)?logps", c)]
        if not columns:
            return dataset
        return trainer._precompute_ref_logps(dataset.remove_columns(columns), name, batch_size)

    size = getattr(args, "precompute_ref_batch_size", None)
    if trainer.train_dataset is not None:
        trainer.train_dataset = rescore(
            trainer.train_dataset, "train", size or args.per_device_train_batch_size
        )
    size = size or args.per_device_eval_batch_size
    if isinstance(trainer.eval_dataset, dict):
        trainer.eval_dataset = {k: rescore(d, k, size) for k, d in trainer.eval_dataset.items()}
    elif trainer.eval_dataset is not None:
        trainer.eval_dataset = rescore(trainer.eval_dataset, "eval", size)


def _flat_pieces(tensor, size = 1 << 22):
    """tensor.reshape(-1).split(size), without reshape's whole copy of a transposed or expanded tensor."""
    if tensor.is_contiguous():
        yield from tensor.reshape(-1).split(size)
        return
    rows = size // tensor[0].numel()
    for part in tensor.split(rows) if rows else tensor:
        yield from _flat_pieces(part, size) if part.numel() > size else (part.reshape(-1),)


def _hash_in_pieces(digest, tensor):
    """The bytes of TRL's hash_module, 16 MB at a time: TRL holds two whole 32-bit copies of each table in RAM."""
    digest.update(str(tensor.dtype).encode())
    widen = tensor.dtype in (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2)
    for piece in _flat_pieces(tensor.detach()):
        piece = (piece.cpu().float() if widen else piece.cpu()).contiguous()
        if piece.numel():
            digest.update(piece.numpy())


def _state_dict_by_layer(module):
    """state_dict() and its reader, which brings layers kept on disk back to RAM one at a time."""
    swap = getattr(module, "_unsloth_block_swap", None)
    if swap is None or os.environ.get("UNSLOTH_STREAM_REF_HASH", "1") == "0":
        state = module.state_dict()
        return state, state.__getitem__
    from .gguf_packed import _deferred_swapped_reads

    with _deferred_swapped_reads():
        state = module.state_dict()
    roots = {id(block.modules[0]) for block in swap.blocks if getattr(block, "modules", None)}
    layers = {
        name + ".": layer
        for name, layer in module.named_modules(remove_duplicate = False)
        if id(layer) in roots
    }
    held = {}

    def read(name):
        if not state[name].is_meta:
            return state[name]
        if name not in held:
            held.clear()
            prefix = next((p for p in layers if name.startswith(p)), None)
            held.update(layers[prefix].state_dict(prefix = prefix))
        if hasattr(held[name], "__tensor_flatten__"):
            raise KeyError(name)
        return held[name]

    return state, read


def _sharded_reference_hash(original, module):
    import hashlib

    from ._utils import _is_unsloth_tensor_parallel
    from .fsdp2_native import is_native_fsdp2

    if not (_is_unsloth_tensor_parallel(module) or is_native_fsdp2(module)):
        state, read = _state_dict_by_layer(module)
        digest = hashlib.sha256()
        try:
            # torchao's tensors have no single buffer to cut.
            if any(hasattr(tensor, "__tensor_flatten__") for tensor in state.values()):
                raise KeyError
            for name in sorted(state):
                _hash_in_pieces(digest, read(name))
            return digest.hexdigest()
        except KeyError:  # also a layer whose names a hook of the model changed
            del state, read
        return original(module)

    import torch.distributed as dist
    from .tp_native import _flag_device, _is_dtensor

    digest = hashlib.sha256(b"unsloth-sharded-reference-v2")
    for name, tensor in sorted(module.state_dict().items()):
        layout = None
        if _is_dtensor(tensor):
            layout = (tensor.device_mesh.get_coordinate(), tensor.placements, tuple(tensor.shape))
            tensor = tensor.to_local()
        digest.update(repr((name, layout)).encode())
        _hash_local_tensor(digest, tensor)

    # TRL broadcasts rank 0's key, so every rank's digest has to be folded in.
    local = torch.tensor(list(digest.digest()), dtype = torch.uint8, device = _flag_device())
    hashes = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(hashes, local)
    return hashlib.sha256(torch.stack(hashes).cpu().numpy().tobytes()).hexdigest()


def _hash_local_tensor(digest, tensor):
    # Wrapper subclasses (torchao Float8Tensor) reject view(uint8): hash their inner tensors.
    if type(tensor) not in (torch.Tensor, torch.nn.Parameter) and hasattr(
        tensor, "__tensor_flatten__"
    ):
        attrs, _ = tensor.__tensor_flatten__()
        digest.update(repr((type(tensor).__name__, tuple(attrs))).encode())
        for attr in attrs:
            _hash_local_tensor(digest, getattr(tensor, attr))
        return
    digest.update(repr((tensor.dtype, tuple(tensor.shape))).encode())
    digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())


def _wrap_fsdp2_precompute_reshard(trainer_class):
    """No backward follows the ref precompute: reshard FSDP2 units and restore the requires_grad PEFT flipped."""
    original = getattr(trainer_class, "_precompute_ref_logps", None)
    if not callable(original) or getattr(original, "_unsloth_fsdp2_reshard", False):
        return

    @functools.wraps(original)
    def _precompute_ref_logps(self, *args, **kwargs):
        model = getattr(self, "ref_model", None) or getattr(self, "model", None)
        from .fsdp2_native import is_native_fsdp2

        if not is_native_fsdp2(model):
            return original(self, *args, **kwargs)
        saved = [(p, p.requires_grad) for p in model.parameters()]
        try:
            return original(self, *args, **kwargs)
        finally:
            from .fsdp2_save import _reshard_units, fsdp2_units
            _reshard_units(fsdp2_units(model))
            for p, enabled in saved:
                if p.requires_grad != enabled:
                    p.requires_grad_(enabled)

    _precompute_ref_logps._unsloth_fsdp2_reshard = True
    trainer_class._precompute_ref_logps = _precompute_ref_logps


def _wrap_precompute_attention_dropout(trainer_class):
    """TRL precomputes the reference before train(), on a model in evaluation mode; Unsloth's is in training mode."""
    from ._on_policy_distillation import _draws_attention_dropout, _dropout_off

    def wrap(original):
        @functools.wraps(original)
        def score(self, *args, **kwargs):
            if not getattr(self.args, "precompute_ref_log_probs", False):
                return original(self, *args, **kwargs)
            with _dropout_off([m for m in self.model.modules() if _draws_attention_dropout(m)]):
                return original(self, *args, **kwargs)

        score._unsloth_no_attention_dropout = True
        return score

    for name in ("compute_ref_log_probs", "compute_reference_log_probs"):
        original = getattr(trainer_class, name, None)
        if callable(original) and not hasattr(original, "_unsloth_no_attention_dropout"):
            setattr(trainer_class, name, wrap(original))


def _rope_cache_key(model):
    """The config fields that set the rotary frequencies, or None for a model without RoPE."""
    while hasattr(model, "_orig_mod"):
        model = model._orig_mod
    config = getattr(model, "config", None)
    config = getattr(config, "text_config", None) or config
    fields = ("rope_parameters", "rope_scaling", "rope_theta", "max_position_embeddings")
    key = tuple((name, repr(getattr(config, name, None))) for name in fields)
    return (
        key
        if any(name != "max_position_embeddings" and value != "None" for name, value in key)
        else None
    )


def _wrap_dpo_precompute_cache_key(trainer_class):
    """TRL's cache key misses ld_alpha and the RoPE settings (inv_freq is a non-persistent buffer)."""
    original = getattr(trainer_class, "_precompute_ref_logps", None)
    if not callable(original) or getattr(original, "_unsloth_ld_alpha_key", False):
        return

    @functools.wraps(original)
    def _precompute_ref_logps(self, dataset, *args, **kwargs):
        ld_alpha = getattr(getattr(self, "args", None), "ld_alpha", None)
        fingerprint = getattr(dataset, "_fingerprint", None)
        if not isinstance(fingerprint, str):
            return original(self, dataset, *args, **kwargs)
        ref_model = getattr(self, "ref_model", None)
        rope = _rope_cache_key(self.model if ref_model is None else ref_model)
        if ld_alpha is None and rope is None:
            return original(self, dataset, *args, **kwargs)
        from datasets.fingerprint import Hasher

        key = fingerprint
        if ld_alpha is not None:
            key = Hasher.hash((key, "unsloth_ld_alpha", float(ld_alpha)))
        if rope is not None:
            key = Hasher.hash((key, "unsloth_rope", rope))
        dataset._fingerprint = key
        try:
            return original(self, dataset, *args, **kwargs)
        finally:
            dataset._fingerprint = fingerprint

    _precompute_ref_logps._unsloth_ld_alpha_key = True
    trainer_class._precompute_ref_logps = _precompute_ref_logps


_ONLINE_DPO_REF_COPY = re.compile(
    r"(?P<head>^[ \t]*if\s+)peft_config\s+is\s+None\s*:(?P<body>[ \t]*(?:#[^\n]*)?\n[ \t]*self\.ref_model\s*=\s*create_reference_model\(\s*model\s*\))",
    flags = re.MULTILINE,
)


_HASH_IN_STRING = "\x00"


def _mask_hash_in_strings(source):
    """Hide each `#` inside a string literal so patch_functions' comment regexes ignore it."""
    import io
    import tokenize

    string_types = {tokenize.STRING}
    for name in ("FSTRING_MIDDLE", "TSTRING_MIDDLE"):
        if hasattr(tokenize, name):
            string_types.add(getattr(tokenize, name))
    # Split like tokenize's readline: str.splitlines also breaks on \x0c and \u2028.
    offsets = [0]
    for line in io.StringIO(source).readlines():
        offsets.append(offsets[-1] + len(line))
    spans = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type in string_types and "#" in token.string:
                spans.append(
                    (
                        offsets[token.start[0] - 1] + token.start[1],
                        offsets[token.end[0] - 1] + token.end[1],
                    )
                )
    except (tokenize.TokenError, SyntaxError):
        return source
    for start, end in reversed(spans):
        source = source[:start] + source[start:end].replace("#", _HASH_IN_STRING) + source[end:]
    return source


def _stop_rollouts_on_every_eos(source):
    if "self.eos_token_ids =" in source:
        return source
    owner = r"(self\._tokenizer|tokenizer|self)\.eos_token_id"
    generated, given = re.subn(
        rf'"eos_token_id": {owner},',
        r'"eos_token_id": _unsloth_rollout_stop_ids(self, \1, model),',
        source,
    )
    trimmed, cut = re.subn(
        rf"is_eos = completion_ids == {owner}",
        r"is_eos = torch.isin(completion_ids, completion_ids.new_tensor(_unsloth_rollout_stop_ids(self, \1)))",
        generated,
    )
    if (given, cut) != (1, 1):
        return source
    trimmed = re.sub(
        rf"eos_and_pad = \[{owner},",
        r"eos_and_pad = [*_unsloth_rollout_stop_ids(self, \1),",
        trimmed,
    )
    return (
        "from unsloth.models.rl_replacements import rollout_stop_ids as _unsloth_rollout_stop_ids\n"
        + trimmed
    )


def _refuse_unused_peft_config(model, peft_config, trainer):
    """Unsloth's trainers do not build a LoRA from peft_config, so without one the run would train nothing."""
    if peft_config is None or getattr(model, "peft_config", None):
        return
    # The adapter can sit on a submodule only.
    if any(getattr(m, "peft_config", None) for m in getattr(model, "modules", tuple)()):
        return
    start = f"Unsloth: {trainer} got a peft_config, but the model has no "
    if getattr(peft_config, "lora_alpha", None) is None:
        raise ValueError(
            f"{start}adapter, and Unsloth's trainers do not add one. Add it with "
            "model = peft.get_peft_model(model, peft_config) and leave out peft_config."
        )
    settings = "".join(
        f", {name} = {sorted(value) if isinstance(value, set) else value!r}"
        for name in ("r", "lora_alpha", "lora_dropout", "target_modules")
        for value in (getattr(peft_config, name, None),)
        if value is not None
    )
    raise ValueError(
        f"{start}LoRA, and Unsloth's trainers do not add one. "
        "Load the model with FastLanguageModel.from_pretrained, add the LoRA with "
        f"model = FastLanguageModel.get_peft_model(model{settings}) and leave out peft_config. "
        "FastVisionModel and FastModel have the same two functions."
    )


def _passes_peft_config_on(init):
    """TRL code is left that builds the LoRA (PPO, XPO, Nash, older DPO, GKD through TRL's SFTTrainer)."""

    def live(node):
        yield node
        dead = (
            isinstance(node, ast.If) and isinstance(node.test, ast.Constant) and not node.test.value
        )
        for child in node.orelse if dead else ast.iter_child_nodes(node):
            yield from live(child)

    try:
        tree = ast.parse("class _:\n" + init)
    except SyntaxError:
        return True
    return any(
        isinstance(value, ast.Name) and value.id == "peft_config"
        for call in live(tree)
        if isinstance(call, ast.Call)
        and getattr(call.func, "id", "") not in ("isinstance", "getattr", "hasattr", "type")
        for value in (*call.args, *(k.value for k in call.keywords))
    )


def _check_peft_config(init, trainer_name):
    header = re.search(r"def __init__\(.*?\).*?:\n", init, flags = re.DOTALL)
    if header is None or not re.search(r"\bpeft_config\b", header.group(0)):
        return init
    if _passes_peft_config_on(init):
        return init
    check = (
        " " * 8
        + "from unsloth.models.rl import _refuse_unused_peft_config\n"
        + " " * 8
        + f"_refuse_unused_peft_config(model, peft_config, '{trainer_name}')\n"
    )
    if "model = model.merge_and_unload()" in init:
        # TRL merges the LoRA to build a new one, but that part is cut: keep the LoRA the model has.
        check += " " * 8 + "peft_config = None\n"
    return init[: header.end()] + check + init[header.end() :]


def patch_functions(
    RLTrainer,
    trainer_file,
    RLTrainer_name,
    all_imports,
    imports,
    RLTrainer_source = None,
):
    init = inspect.getsource(RLTrainer.__init__)
    old_init = init

    # Parentheses inside comments interfere with the regexes below.
    init = _mask_hash_in_strings(init)
    comments = re.findall(r"\#[^\n]{1,}\n", init)
    bracketed_comments = [x for x in comments if "(" in x or ")" in x]
    for bracketed_comment in bracketed_comments:
        init = init.replace(
            bracketed_comment,
            bracketed_comment.replace("(", "[").replace(")", "]"),
        )
    init = init.replace(_HASH_IN_STRING, "#")

    # Without this, `if False:` below leaves an OnlineDPO full fine-tune with no reference model.
    init = _ONLINE_DPO_REF_COPY.sub(r"\g<head>not hasattr(model, 'disable_adapter'):\g<body>", init)
    init = init.replace("elif peft_config is None:", "elif False:")
    init = init.replace("elif peft_config is not None:", "elif False:")
    init = init.replace("if peft_config is None:", "if False:")
    init = init.replace("if peft_config is not None:", "if False:")
    init = init.replace("get_peft_model(model, peft_config)", "model")
    init = init.replace(
        "if peft_config is not None or (is_peft_available() and isinstance(model, PeftModel)):",
        "if False:",
    )
    init = init.replace("model = self._prepare_peft_model(model, peft_config, args)\n", "pass\n")
    init = init.replace("model = prepare_peft_model(model, peft_config, args)", "pass")
    init = _check_peft_config(init, RLTrainer_name)

    # Skip add_adapter("ref"): PEFT forbids multiple adapters under target_parameters (MoE).
    add_adapter_block_pattern = (
        r"([ \t]*)"
        r"if\s+is_peft_available\(\)\s+and\s+is_peft_model\(model\)\s+and\s+args\.beta\s*!=\s*0\.0\s*:"
        r"(.*?)"
        r"ref_param\.data\.copy_\(param\.data\)"
    )

    def comment_out_block(match):
        full_match = match.group(0)
        indent = match.group(1)
        lines = full_match.split("\n")
        commented_lines = []
        commented_lines.append(
            f"{indent}# Unsloth: Commented out - use base model as reference, not SFT/LoRA model"
        )
        for line in lines:
            if line.strip():
                stripped = line.lstrip()
                leading_ws = line[: len(line) - len(stripped)]
                commented_lines.append(f"{leading_ws}# {stripped}")
            else:
                commented_lines.append(line)
        return "\n".join(commented_lines)

    init = re.sub(add_adapter_block_pattern, comment_out_block, init, flags = re.DOTALL)
    if trainer_file in ("grpo_trainer", "rloo_trainer"):
        init = _skip_rl_ref_adapter(init)
        from ._reward_model_placement import add_reward_model_placement
        init = add_reward_model_placement(init)

    if trainer_file in ("dpo_trainer", "kto_trainer"):
        init = _guard_ref_adapter_for_tp(init, RLTrainer_name)

    if "args.use_vllm" in init and "model" in init and "args" in init:
        replacer = re.findall(
            r"def __init__\(.*?\).*?\:\n",
            init,
            flags = re.MULTILINE | re.DOTALL,
        )
        if len(replacer) != 0:
            replacer = replacer[0]
            vllm_setter = (
                "\n"
                + " " * 8
                + "if hasattr(model, 'vllm_engine') and hasattr(args, 'use_vllm'):\n"
                # With fsdp_config version 2 under torchrun, nothing at load time said FSDP2 (unsloth#3551).
                + " " * 12
                + "_unsloth_fsdp_cfg = getattr(args, 'fsdp_config', None)\n"
                + " " * 12
                + f"if getattr(args, 'fsdp', None) and isinstance(_unsloth_fsdp_cfg, dict) and str(_unsloth_fsdp_cfg.get('version', _unsloth_fsdp_cfg.get('fsdp_version', {_FSDP_DEFAULT_VERSION}))) == '2':\n"
                + " " * 16
                + "raise NotImplementedError('Unsloth: `fast_inference = True` (vLLM) is not supported with FSDP2.\\nLoad the model with `fast_inference = False` to train with FSDP2, or launch without FSDP2 to use vLLM.')\n"
                + " " * 12
                + "if (getattr(args, 'use_vllm', False) == False):\n"
                + " " * 16
                + "args.use_vllm = True\n"
                # TRL 0.27+ passes top_k to vLLM unchanged and vLLM rejects None.
                + " " * 12
                + "if getattr(args, 'top_k', -1) is None or getattr(args, 'top_k', -1) == 0:\n"
                + " " * 16
                + "args.top_k = -1\n"
            )

            # The shared engine is local: a vllm_server would never get the trained weights.
            if trainer_file == "online_dpo_trainer":
                vllm_setter += " " * 12 + "args.vllm_mode='colocate'\n"
            if "grpo" in trainer_file and trl_version >= Version("0.18.0"):
                vllm_setter += " " * 12 + "args.vllm_mode='colocate'\n"
            # Any trainer that reads vllm_enable_sleep_mode needs this, or its standby engine never sleeps.
            if trl_version >= Version("0.23.0") and (
                "grpo" in trainer_file
                or trainer_file in ("rloo_trainer", "online_dpo_trainer")
                or "vllm_enable_sleep_mode" in (RLTrainer_source or init)
            ):
                # The vision standby gate may have disabled the engine's sleep mode, so the env var is only a fallback.
                vllm_setter += (
                    " " * 12
                    + "_unsloth_esm = getattr(getattr(getattr(getattr(model.vllm_engine, 'llm_engine', None), 'vllm_config', None), 'model_config', None), 'enable_sleep_mode', None)\n"
                    + " " * 12
                    + "if (_unsloth_esm if _unsloth_esm is not None else os.environ.get('UNSLOTH_VLLM_STANDBY', '0') != '0'):\n"
                    + " " * 16
                    + "args.vllm_enable_sleep_mode=True\n"
                )

            init = init.replace(replacer, replacer + vllm_setter)

    vllm_part = re.findall(
        r"(\n[\s]{8}" r"if (self|args)\.use_vllm\:.*?" r"\n[\s]{8}" "else:\n)",
        init,
        flags = re.MULTILINE | re.DOTALL,
    )

    if len(vllm_part) == 1:
        vllm_part, args = vllm_part[0][0], vllm_part[0][1]
        new_vllm_part = re.sub(
            r"^\s*\#[^\n]*\n?", "", _mask_hash_in_strings(vllm_part), flags = re.MULTILINE
        )
        new_vllm_part = re.sub(r"\s*\#.*$", "", new_vllm_part, flags = re.MULTILINE)
        new_vllm_part = new_vllm_part.replace(_HASH_IN_STRING, "#")

        sampling_params = re.findall(
            r"\n[\s]{4,}(self\.[^\s]{1,}[\s]{0,}\=[\s]{0,}SamplingParams\(.+?\))",
            new_vllm_part,
            flags = re.MULTILINE | re.DOTALL,
        )

        if len(sampling_params) == 1:
            sampling_params = original_sampling_params = sampling_params[0]
            sampling_params = sampling_params.replace(
                "guided_decoding=guided_decoding,",
                "guided_decoding="
                'GuidedDecodingParams(backend="outlines", regex=args.vllm_guided_decoding_regex) '
                'if getattr(args, "vllm_guided_decoding_regex", None) is not None else None,',
            )
            sampling_params = (
                " " * 12
                + "if getattr(getattr(model, 'vllm_engine', None), 'shared_weights', False): "
                + "self.llm = model.vllm_engine; self._last_loaded_step = 0\n"
                + " " * 12
                + sampling_params
            )

            splitted_sampling_params = sampling_params.split("\n")
            if len(splitted_sampling_params) >= 2:
                last_line = splitted_sampling_params[-1]
                last_prev_line = splitted_sampling_params[-2]
                last_prev_indentation = len(last_prev_line) - len(last_prev_line.lstrip())
                last_indentation = len(last_line) - len(last_line.lstrip())

                extra = "**getattr(getattr(args, 'vllm_sampling_params', vLLMSamplingParams()), '_set_kwargs', {})"
                # Merge, not two ** splats: a vllm_sampling_params key TRL also sets (top_p) is a TypeError.
                to_replace = (
                    ",\n"
                    + " " * last_prev_indentation
                    + "), "
                    + extra
                    + "},\n"
                    + " " * last_indentation
                    + ")"
                )
                sampling_params = sampling_params.replace(
                    "SamplingParams(", "SamplingParams(**{**dict(", 1
                )
                sampling_params = to_replace.join(sampling_params.rsplit(")", 1))
                sampling_params = re.sub(r"[\,][\s]{0,}\,", ",", sampling_params)

                new_vllm_part = new_vllm_part.replace(
                    " " * 12 + original_sampling_params, sampling_params, 1
                )

        if trl_version >= Version("0.18.0"):
            # Without shared weights, TRL's own LLM() creation stays for the sync/reload path.
            vllm_llm_init_pattern = r"(?P<indent>[ \t]*)self\.llm\s*=\s*LLM\(.*?\)*\)\s*?\n(?!,)"

            def guard_llm_init(match):
                indent = match.group("indent")
                original = match.group(0)
                return (
                    f"{indent}if getattr(getattr(model, 'vllm_engine', None), 'shared_weights', False):\n"
                    f"{indent}    self.llm = model.vllm_engine\n"
                    f"{indent}else:\n"
                    f"{indent}    {original.lstrip()}"
                )

            new_vllm_part = re.sub(
                vllm_llm_init_pattern,
                guard_llm_init,
                new_vllm_part,
                flags = re.DOTALL,
            )

        init = init.replace(vllm_part, new_vllm_part)

    functions = dir(RLTrainer)
    if RLTrainer_source is None:
        RLTrainer_source = _class_source(RLTrainer)
    functions = [x for x in functions if f"def {x}" in RLTrainer_source]

    changed = {
        "__init__": (
            old_init,
            init,
        )
    }
    edit_functions = RL_FUNCTIONS.get(trainer_file, [])

    for function in functions:
        if not hasattr(RLTrainer, function):
            continue
        if function in changed:
            original_source, source = changed[function]
        else:
            fx = getattr(RLTrainer, function)
            try:
                source = inspect.getsource(fx)
            except:
                continue
            original_source = source

        for edit_function in edit_functions:
            source = edit_function(function, source)
        source = _allow_list_train_dataset(function, source, trainer_file)

        """
        import torch
        X = torch.ones((2, 2048, 201088), dtype = torch.bfloat16, device = "cuda")
        X[torch.randperm(2, dtype = torch.int64, device = X.device)]

        will error out in torch 2.8 AcceleratorError: CUDA error: invalid configuration argument
        """
        source = re.sub(
            r"(\n[\s]{4,})generation_batch = shuffle_sequence_dict\(generation_batch\)\n",
            r"\n\1try: generation_batch = shuffle_sequence_dict(generation_batch)\n\1except: pass\n",
            source,
        )

        source = _strip_vllm_weight_loads(function, source, trainer_file)

        if "CUDA_VISIBLE_DEVICES" in os.environ:
            lora_name = (
                trainer_file
                + "_lora_model_' + "
                + "(os.environ.get('CUDA_VISIBLE_DEVICES', '0').replace(',',''))"
            )
        else:
            lora_name = trainer_file + "_lora_model'"
        source = re.sub(
            r"(self\.llm\.(?:generate|chat)\([^\)]{1,})\)",
            r"\1, lora_request = self.model.load_lora('"
            + lora_name
            + r", load_tensors = True)"
            + r" if getattr(self.llm, 'shared_weights', False)"
            + r" else None)",
            source,
        )
        # The original call may end with ",)", which leaves multiple commas before lora_request.
        source = re.sub(r"\,[\s]{1,}\,[\s]{0,}lora_request", ", lora_request", source)
        source = re.sub(r"[\s]{1,}\,[\s]{0,}lora_request", ", lora_request", source)
        source = re.sub(r"[\,]{1,}[\s]{0,}lora_request", ", lora_request", source)
        source = source.replace(
            "sampling_params = SamplingParams(**generation_kwargs)",
            "sampling_params = SamplingParams("
            "**grpo_update_SamplingParams("
            "SamplingParams, generation_kwargs, "
            "getattr(self.args, 'vllm_sampling_params', None)"
            ")"
            ")",
        )

        if source == original_source:
            continue

        imports += [x for x in all_imports if not x.startswith("_") and x in source]

        changed[function] = (
            original_source,
            source,
        )

    imports = list(set(imports))

    for function in changed:
        old, new = changed[function]
        RLTrainer_source = RLTrainer_source.replace(old, new)

    RLTrainer_source = RLTrainer_source.replace(
        f"class {RLTrainer_name}", f"class _Unsloth{RLTrainer_name}", 1
    )
    if trainer_file in ("grpo_trainer", "rloo_trainer"):
        RLTrainer_source = _stop_rollouts_on_every_eos(RLTrainer_source)
    if (
        trainer_file == "grpo_trainer"
        and "self.rollout_func" in RLTrainer_source
        and "_unsloth_call_rollout_func(" not in RLTrainer_source
    ):
        logger.warning(
            "Unsloth: this TRL calls rollout_func in a way Unsloth does not know. With fast_inference, a "
            "rollout_func that calls vLLM itself must pass lora_request = model.load_lora(...), or it "
            "samples from the base model."
        )
    return RLTrainer_source


# TRL 0.29+ keeps these only in trl.experimental; async_distillation does not fit the generated trainer.
_TRL_EXPERIMENTAL_TRAINERS = (
    "bco",
    "cpo",
    "gkd",
    "gold",
    "nash_md",
    "online_dpo",
    "orpo",
    "ppo",
    "prm",
    "sdft",
    "server_distillation",
    "xpo",
)


def _import_trl_experimental_trainers():
    import trl.trainer

    modules = {}
    if importlib.util.find_spec("trl.experimental") is None:
        return modules
    available = set(dir(trl.trainer))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in _TRL_EXPERIMENTAL_TRAINERS:
            # Still under trl.trainer (a real module, or a 0.26-0.28 shim the walk resolves itself).
            if f"{name}_trainer" in available:
                continue
            try:
                if importlib.util.find_spec(f"trl.experimental.{name}") is None:
                    continue
                modules[name] = importlib.import_module(f"trl.experimental.{name}.{name}_trainer")
            except Exception as e:
                logger.info(f"Unsloth: Could not import trl.experimental.{name}: {e}")
    return modules


def _patch_trl_experimental_trainer(name, module):
    # The trl.trainer aliases are temporary, so trl's public surface stays unchanged.
    import trl
    import trl.trainer

    trainer_file = f"{name}_trainer"
    prefix = name.split("_")[0]
    names = [
        x
        for x in dir(module)
        if (x.endswith("Trainer") or x.endswith("Config"))
        and x not in ("Trainer", "Config")
        and not x.startswith("_")
        and prefix in x.lower()
    ]
    _missing = object()
    aliased = {(trl.trainer, trainer_file): getattr(trl.trainer, trainer_file, _missing)}
    for x in names:
        aliased[(trl.trainer, x)] = trl.trainer.__dict__.get(x, _missing)
        aliased[(trl, x)] = trl.__dict__.get(x, _missing)
    try:
        setattr(trl.trainer, trainer_file, module)
        for x in names:
            setattr(trl.trainer, x, getattr(module, x))
        _patch_trl_rl_trainers(trainer_file)
        patched = {
            x: getattr(module, x) for x in names if _is_unsloth_patched_config(getattr(module, x))
        }
    finally:
        for (owner, attr), value in aliased.items():
            if value is _missing:
                owner.__dict__.pop(attr, None)
            else:
                setattr(owner, attr, value)
    package = sys.modules.get(f"trl.experimental.{name}")
    config_module = sys.modules.get(f"trl.experimental.{name}.{name}_config")
    for owner in (package, config_module):
        for x, cls in patched.items():
            if owner is not None and hasattr(owner, x):
                setattr(owner, x, cls)


def _build_trl_trainer_when_asked(
    trainer_file,
    experimental_name = None,
    module = None,
):
    import trl
    import trl.trainer
    from ._lazy_trainers import config_module_of, watch_trainer

    # Loaded before Unsloth: the script may hold TRL's class itself and never ask again.
    files = (trainer_file, trainer_file.replace("_trainer", "_config"))
    loaded = getattr(sys.modules.get("unsloth"), "_trl_modules_loaded_before", ())
    if any(x.rpartition(".")[2] in files for x in loaded):
        return False
    if experimental_name is None:
        module = getattr(trl.trainer, trainer_file)
        owners = (trl, trl.trainer, config_module_of(module, trainer_file))

        def build():
            _patch_trl_rl_trainers(trainer_file)
    else:
        owners = (
            sys.modules.get(f"trl.experimental.{experimental_name}"),
            config_module_of(module, trainer_file),
        )

        def build():
            try:
                _patch_trl_experimental_trainer(experimental_name, module)
            except Exception as e:
                logger.warning_once(
                    f"Unsloth: Could not patch trl.experimental.{experimental_name}: {e}"
                )

    return watch_trainer(trainer_file, module, _compile_versions_scope(build), owners)


@_compile_versions_scope
def patch_trl_rl_trainers(when_asked = False):
    import trl.trainer

    all_trainers = dir(trl.trainer)
    # patch_trl_async_grpo patches async_grpo_trainer in place, as it needs TRL's own globals.
    all_trainers = [
        x
        for x in all_trainers
        if x.islower()
        and x.endswith("_trainer")
        and x not in ("base_trainer", "async_grpo_trainer")
    ]
    # Import before the walk rebinds SFTTrainer, so GKDTrainer(SFTTrainer) keeps TRL's own base.
    experimental = _import_trl_experimental_trainers()
    from .._row_tools import patch_trl_row_tools

    patch_trl_row_tools()
    from .._kto_row_order import shuffle_rows_of_trl_kto

    shuffle_rows_of_trl_kto()  # used when Unsloth's trainer cannot be built, and through trl.experimental
    from ._lazy_trainers import build_all, lazy_trainers_enabled

    lazy = when_asked and lazy_trainers_enabled()
    if not lazy:
        build_all()
    for trainer in all_trainers:
        try:
            if lazy and trainer != "sft_trainer" and _build_trl_trainer_when_asked(trainer):
                continue
            _patch_trl_rl_trainers(trainer)
        except Exception as e:
            logger.warning_once(f"Unsloth: Could not patch trl.trainer.{trainer}: {e}")
    for name, module in experimental.items():
        try:
            if lazy and _build_trl_trainer_when_asked(f"{name}_trainer", name, module):
                continue
            _patch_trl_experimental_trainer(name, module)
        except Exception as e:
            logger.warning_once(f"Unsloth: Could not patch trl.experimental.{name}: {e}")
    return


def patch_trl_disable_gradient_checkpointing():
    # TRL 1.0.0+'s disable_gradient_checkpointing() re-enables it on exit, overwriting Unsloth's wrapper.
    try:
        import trl.models.utils as _tmu
    except ImportError:
        return
    if not hasattr(_tmu, "disable_gradient_checkpointing"):
        return
    if getattr(
        _tmu.disable_gradient_checkpointing,
        "_unsloth_noop_patched",
        False,
    ):
        return

    @contextmanager
    def _noop_disable_gradient_checkpointing(model, gradient_checkpointing_kwargs = None):
        yield

    _noop_disable_gradient_checkpointing._unsloth_noop_patched = True

    _tmu.disable_gradient_checkpointing = _noop_disable_gradient_checkpointing

    # Modules that imported the symbol by reference need rebinding too.
    for _mod_name, _mod in list(sys.modules.items()):
        if _mod is None or not _mod_name.startswith("trl."):
            continue
        try:
            _bound = getattr(_mod, "disable_gradient_checkpointing", None)
        except (AttributeError, ImportError):
            continue
        if _bound is None:
            continue
        try:
            setattr(
                _mod,
                "disable_gradient_checkpointing",
                _noop_disable_gradient_checkpointing,
            )
        except (AttributeError, TypeError):
            pass

    if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
        logger.warning_once(
            "Unsloth: Patched trl.models.utils.disable_gradient_checkpointing with "
            "a no-op to preserve Unsloth gradient checkpointing across TRL "
            "generation passes."
        )
    return


def _spans_several_devices(model):
    device_map = getattr(model, "hf_device_map", None)
    return isinstance(device_map, dict) and len({str(d) for d in device_map.values()}) > 1


def _first_tensor_device(args, kwargs):
    for key in ("input_ids", "inputs_embeds", "attention_mask", "labels"):
        value = kwargs.get(key)
        if isinstance(value, torch.Tensor):
            return value.device
    for value in list(args) + list(kwargs.values()):
        if isinstance(value, torch.Tensor):
            return value.device
    return None


_ROUTER_LOSS = threading.local()


def _router_loss_on_head_device():
    """TRL adds the router loss, computed on the first router's GPU, to a loss on the head's GPU."""
    from transformers.models.mixtral import modeling_mixtral as mixtral

    router_loss = mixtral.load_balancing_loss_func
    if getattr(router_loss, "_unsloth_on_head_device", False):
        return

    @functools.wraps(router_loss)
    def load_balancing_loss_func(*args, **kwargs):
        loss = router_loss(*args, **kwargs)
        device = getattr(_ROUTER_LOSS, "device", None)
        return loss.to(device) if device is not None and isinstance(loss, torch.Tensor) else loss

    load_balancing_loss_func._unsloth_on_head_device = True
    mixtral.load_balancing_loss_func = load_balancing_loss_func


def _router_loss_device(model, kwargs):
    try:
        text_config = model.config.get_text_config()
        wanted = getattr(text_config, "output_router_logits", False)
        if not kwargs.get("output_router_logits", wanted):
            return None
        head = model.get_output_embeddings()
        meta = getattr(head, "unsloth_weight_meta", None)  # a packed head would unpack for .weight
        device = (meta() if callable(meta) else head.weight).device
        if device.type == "meta" and getattr(head, "_hf_hook", None) is not None:
            device = head._hf_hook.execution_device
        _router_loss_on_head_device()
    except (ImportError, AttributeError):
        return None
    return device


class _ApplyOnInputDevice:
    # Triton launches on the current device, not the tensors': off it, TRL's log-prob kernel returns inf.
    _unsloth_device_patched = True

    def __init__(self, function):
        self.function = function

    def __getattr__(self, name):
        # The wrapped kernel's sentinels and ``forward`` stay visible: the fused head adapter reads them.
        if name == "function":
            raise AttributeError(name)
        return getattr(self.function, name)

    def apply(self, hidden, *args):
        device = hidden.device
        backend = getattr(torch, device.type, None) if device.type in ("cuda", "xpu") else None
        if backend is None or device.index is None or device.index == backend.current_device():
            return self.function.apply(hidden, *args)
        with backend.device(device):
            return self.function.apply(hidden, *args)


def _bf16_autocast_fused_forward(model, fused_forward, *args, **kwargs):
    # Re-preparing the model in float32 removes the autocast subclass but keeps this instance forward.
    compute_dtype = getattr(type(model), "_unsloth_autocast_dtype", None)
    if compute_dtype is None or not getattr(model, "_unsloth_bf16_autocast_wrapped", False):
        return fused_forward(*args, **kwargs)
    from unsloth_zoo.training_utils import _call_forward_with_bf16_autocast

    return _call_forward_with_bf16_autocast(fused_forward, model, args, kwargs, compute_dtype)


def _keep_bf16_autocast_on_fused_forward(model):
    # TRL's fused head skips bf16 autocast; a per-install partial survives deepcopy, __wrapped__ keeps signature.
    if getattr(type(model), "_unsloth_autocast_dtype", None) is None:
        return
    if not getattr(model, "_unsloth_bf16_autocast_wrapped", False):
        return
    fused_forward = model.__dict__.get("forward")
    if fused_forward is None or (
        isinstance(fused_forward, functools.partial)
        and fused_forward.func is _bf16_autocast_fused_forward
    ):
        return
    try:
        from unsloth_zoo.training_utils import _call_forward_with_bf16_autocast  # noqa: F401
    except ImportError:
        return
    forward = functools.update_wrapper(
        functools.partial(_bf16_autocast_fused_forward, model, fused_forward),
        fused_forward,
        updated = (),
    )
    # It calls fused_forward unchanged (_unsloth_forward_returns_hidden_states).
    forward._unsloth_forward_delegate = (forward, fused_forward)
    model.forward = forward


def patch_trl_fused_lm_head_devices():
    # TRL >= 1.15's fused head drops accelerate's io_same_device hook on a split model (#4030).
    try:
        import trl.trainer.utils as _tu
    except ImportError:
        return
    original = getattr(_tu, "add_fused_lm_head", None)
    if original is None or getattr(original, "_unsloth_device_patched", False):
        return

    @functools.wraps(original)
    def add_fused_lm_head(model, *args, **kwargs):
        result = original(model, *args, **kwargs)
        _keep_bf16_autocast_on_fused_forward(model)
        if not _spans_several_devices(model):
            return result
        kernel = getattr(_tu, "_ChunkedLogProbFunction", None)
        if kernel is not None and not getattr(kernel, "_unsloth_device_patched", False):
            _tu._ChunkedLogProbFunction = _ApplyOnInputDevice(kernel)
        fused_forward = model.forward

        @functools.wraps(fused_forward)
        def forward(*f_args, **f_kwargs):
            if not f_kwargs.get("fused_lm_head", False):
                return fused_forward(*f_args, **f_kwargs)
            outer = getattr(_ROUTER_LOSS, "device", None)
            _ROUTER_LOSS.device = _router_loss_device(model, f_kwargs)
            try:
                outputs = fused_forward(*f_args, **f_kwargs)
            finally:
                _ROUTER_LOSS.device = outer
            device = _first_tensor_device(f_args, f_kwargs)
            if device is None:
                return outputs
            for key, value in outputs.items():
                if isinstance(value, torch.Tensor) and value.device != device:
                    outputs[key] = value.to(device)
            return outputs

        # Without fused_lm_head, forward returns fused_forward's output untouched.
        forward._unsloth_forward_delegate = (forward, fused_forward)
        model.forward = forward
        return result

    add_fused_lm_head._unsloth_device_patched = True
    _tu.add_fused_lm_head = add_fused_lm_head
    for _mod_name, _mod in list(sys.modules.items()):
        if _mod is None or not _mod_name.startswith("trl."):
            continue
        if getattr(_mod, "add_fused_lm_head", None) is original:
            setattr(_mod, "add_fused_lm_head", add_fused_lm_head)


class _UnslothFusedLinearHead:
    """Fills TRL >= 1.15's _ChunkedLogProbFunction slot; what it cannot reproduce exactly goes to TRL's kernel."""

    _unsloth_fused_linear = True

    def __init__(self, function):
        self.function = function
        # TRL 1.14's kernel takes no ``outputs`` and returns ``(log_probs, entropy)``.
        try:
            forward = getattr(function, "forward", None)
            params = inspect.signature(forward).parameters if forward is not None else {}
            self._legacy = forward is not None and "outputs" not in params
            self._score_ids = "score_ids" in params
        except (TypeError, ValueError):
            self._legacy = False
            self._score_ids = False
        module = sys.modules.get(getattr(function, "__module__", None) or "")
        # TRL tiles the projection as [min(N, TOKEN_CHUNK_SIZE), chunk_size]: chunk_size counts vocab columns.
        self._token_rows = int(getattr(module, "TOKEN_CHUNK_SIZE", 4096))
        self._default_chunk = int(
            getattr(sys.modules.get("trl.trainer.utils"), "_CHUNKED_LOGPROB_CHUNK_SIZE", 32768)
        )
        # zoo op v4+ reads entropy_requires_grad=None as "gradient only if one arrives"; older zoos as "none".
        try:
            from unsloth_zoo.fused_losses import fused_linear as _fl
            self._lazy_entropy = int(str(getattr(_fl, "_LP_OP", "")).rsplit("_v", 1)[-1]) >= 4
        except Exception:
            self._lazy_entropy = False

    def __getattr__(self, name):
        if name == "function":
            raise AttributeError(name)
        return getattr(self.function, name)

    def _row_cap(self, hidden, weight, bias, chunk_size, outputs):
        """Zoo row cap that fits TRL's logits tile: 0 = no cap, None = TRL serves the call."""
        # TRL's default tile keeps the zoo budget; only an explicitly smaller chunk_size is honoured.
        if int(chunk_size) >= self._default_chunk:
            return 0
        from unsloth_zoo.fused_losses import fused_linear as fl

        N, H = hidden.shape[0], hidden.shape[-1]
        V = weight.shape[0]
        device_type = hidden.device.type
        if torch.is_autocast_enabled(device_type):
            compute_dtype = torch.get_autocast_dtype(device_type)
        else:
            compute_dtype = hidden.dtype
        budget = min(N, self._token_rows) * int(chunk_size) * compute_dtype.itemsize
        split_cols = int(getattr(fl, "_SPLIT_COLS", 16384))
        cols = -(-V // 8) * 8
        tiled_vocab = device_type == "cuda" and split_cols > 0 and V > 2 * split_cols
        # Decided from shapes alone, so a batch's no-grad and gradient passes pick the same kernel.
        padded = -(-V // split_cols) * split_cols if tiled_vocab else cols
        tile_bytes = getattr(fl, "_BWD_TILE_BYTES", 256 * 1024**2)
        if min(tile_bytes, N * padded * 4) > budget:
            return None
        # Chunked forward (no grad, or frozen head without entropy grad): [rows, V] fp32 logits.
        grad = torch.is_grad_enabled() and (
            hidden.requires_grad
            or weight.requires_grad
            or (bias is not None and bias.requires_grad)
        )
        # A lazy entropy leaves a frozen head on the chunked forward gradient even when it is returned.
        head_grad = weight.requires_grad or (bias is not None and bias.requires_grad)
        tiled = (
            tiled_vocab
            and grad
            and (head_grad or ("entropy" in outputs and not self._lazy_entropy))
        )
        if tiled or fl.fused_linear_rows(N, H, V, 4, hidden.device) * cols * 4 <= budget:
            return 0
        cap = budget // (cols * 4)
        return cap if cap >= 1 else None

    def apply(
        self,
        hidden,
        weight,
        bias,
        targets,
        temperature,
        chunk_size,
        final_logit_softcapping = None,
        logit_scale = 1.0,
        outputs = ("entropy", "log_sum_sq_probs", "mean_logits", "is_top1"),
        support_ids = None,
        score_ids = None,
        vocab_size = None,
    ):
        if self._legacy:
            args = (
                hidden,
                weight,
                bias,
                targets,
                temperature,
                chunk_size,
                final_logit_softcapping,
                logit_scale,
            )
            outputs = ("log_probs", "entropy")
        else:
            args = (
                hidden,
                weight,
                bias,
                targets,
                temperature,
                chunk_size,
                final_logit_softcapping,
                logit_scale,
                outputs,
            )
        if vocab_size is not None:
            # Only TRL's kernel takes the vocab_size bound; the zoo kernel does not.
            return self.function.apply(*args, support_ids, score_ids, vocab_size)
        if self._score_ids:
            if support_ids is not None or score_ids is not None:
                return self.function.apply(*args, support_ids, score_ids)
        elif support_ids is not None:
            return self.function.apply(*args, support_ids)
        if os.environ.get("UNSLOTH_FUSED_LINEAR", "1") == "0":
            return self.function.apply(*args)
        try:
            from unsloth_zoo.fused_losses.fused_linear import fused_linear_logprobs
        except Exception:
            return self.function.apply(*args)
        device_type = hidden.device.type
        if (
            # 0.0 means "off" to the zoo kernel, a real multiplier to TRL.
            logit_scale == 0.0
            # TRL casts the head to the hidden dtype outside autocast; the zoo kernel does the reverse.
            or (not torch.is_autocast_enabled(device_type) and hidden.dtype != weight.dtype)
            # DeepSpeed ZeRO-3 partitions the head again once TRL's gather context exits.
            or hasattr(weight, "ds_id")
            or any(
                name not in ("log_probs", "entropy", "log_sum_sq_probs", "mean_logits", "is_top1")
                for name in outputs
            )
        ):
            return self.function.apply(*args)
        row_cap = self._row_cap(hidden, weight, bias, chunk_size, outputs)
        if row_cap is None:
            return self.function.apply(*args)
        want = {
            name: name in outputs
            for name in ("entropy", "mean_logits", "log_sum_sq_probs", "is_top1")
        }
        result = fused_linear_logprobs(
            hidden,
            weight,
            targets,
            bias = bias,
            temperature = temperature,
            logit_scale_multiply = 0.0 if logit_scale == 1.0 else float(logit_scale),
            logit_softcapping = float(final_logit_softcapping or 0.0),
            return_entropy = want["entropy"],
            # TRL's kernel skips the entropy gradient when none arrives (DPO / KTO log it); None does the same.
            **({"entropy_requires_grad": None} if self._lazy_entropy else {}),
            return_mean_logits = want["mean_logits"],
            return_log_sum_sq_probs = want["log_sum_sq_probs"],
            return_is_top1 = want["is_top1"],
            max_rows_per_chunk = row_cap or None,
        )
        result = iter(result if isinstance(result, tuple) else (result,))
        log_probs = next(result)
        extra = {name: next(result) if flag else None for name, flag in want.items()}
        if extra["mean_logits"] is not None and temperature != 1.0:
            # TRL averages the logits after the temperature, the zoo kernel (like logits.mean()) before it.
            extra["mean_logits"] = extra["mean_logits"] / temperature
        if self._legacy:
            return log_probs, extra["entropy"]
        return (
            log_probs,
            extra["entropy"],
            extra["log_sum_sq_probs"],
            extra["mean_logits"],
            extra["is_top1"],
        ) + ((None,) if self._score_ids else ())


def patch_trl_fused_lm_head_kernel():
    if os.environ.get("UNSLOTH_FUSED_LINEAR", "1") == "0":
        return
    try:
        import trl.trainer.utils as _tu
    except ImportError:
        return
    kernel = getattr(_tu, "_ChunkedLogProbFunction", None)
    if kernel is None or getattr(kernel, "_unsloth_fused_linear", False):
        return
    # TRL 1.1 - 1.13's kernel takes no ``bias``: the adapter would shift every argument after ``weight``.
    forward = getattr(kernel, "forward", None)
    try:
        if forward is None or "bias" not in inspect.signature(forward).parameters:
            return
    except (TypeError, ValueError):
        return
    try:
        import unsloth_zoo.fused_losses.fused_linear  # noqa: F401
    except Exception:
        return
    _tu._ChunkedLogProbFunction = _UnslothFusedLinearHead(kernel)


def patch_trl_openenv():
    for function in RL_ADDITIONAL_FUNCTIONS["openenv"]:
        logger.info(f"Unsloth: Patching trl openenv with function: {function.__name__}")
        function()
    return


def patch_trl_vllm_generation():
    # Keeps trl's vllm_generation from building a second vLLM instance when fast_inference has one.
    for function in RL_ADDITIONAL_FUNCTIONS["vllm_generation"]:
        logger.info(f"Unsloth: Patching trl VLLMGeneration with function: {function.__name__}")
        function()
    return


def _packed_seq_lengths_from_position_ids(position_ids):
    # One padding-free row whose position_ids restart at 0 per sequence -> int32 lengths, else None.
    if position_ids is None or position_ids.dim() != 2 or position_ids.shape[0] != 1:
        return None
    pos = position_ids[0]
    starts = torch.nonzero(pos == 0, as_tuple = False).flatten()
    if starts.numel() == 0 or int(starts[0]) != 0:
        return None
    ends = torch.cat([starts[1:], starts.new_tensor([pos.numel()])])
    return (ends - starts).to(torch.int32)


def _without_instance_bound_methods(obj):
    # Per-instance save_pretrained / push_to_hub wrappers cannot be unpickled in a spawned process.
    if obj is None or not hasattr(obj, "__dict__"):
        return obj
    bound = [
        k for k, v in vars(obj).items() if isinstance(v, types.MethodType) and v.__self__ is obj
    ]
    inner = getattr(obj, "tokenizer", None)
    clean_inner = (
        _without_instance_bound_methods(inner) if inner is not None and inner is not obj else inner
    )
    if not bound and clean_inner is inner:
        return obj
    clone = copy.copy(obj)
    for k in bound:
        clone.__dict__.pop(k, None)
    if clean_inner is not inner:
        clone.__dict__["tokenizer"] = clean_inner
    return clone


def _is_unsloth_fast_backbone(backbone):
    from .llama import LlamaModel_fast_forward, runs_fast_forward
    return backbone is not None and runs_fast_forward(backbone, LlamaModel_fast_forward)


def _text_prepended_position_ids(position_ids):
    # Multimodal-RoPE text models build the packed mask only from [4, B, T] ids, text positions first.
    if position_ids is None or position_ids.dim() != 2:
        return position_ids
    return position_ids[None].expand(4, *position_ids.shape)


class _CompiledBlockCheck:
    """Hooks run each block inside the model's forward, where hybrid mixers still know the document borders."""

    def __init__(self, blocks, length, compiled):
        self.length, self.compiled, self.honored = length, compiled, True
        self.row, self.packed, self.moved = None, {}, {}
        self.hooks = [
            block.register_forward_hook(self, with_kwargs = True, prepend = True) for block in blocks
        ]

    def second(self, out):
        out = out[0] if isinstance(out, (tuple, list)) else out
        return out[..., -self.length :, :].float()

    def run(self, block, hidden_states, args, kwargs):
        shared = kwargs.get("shared_kv_states")
        if shared is not None:
            # Gemma 4 blocks write the keys and values of later blocks here.
            kwargs = {**kwargs, "shared_kv_states": copy.copy(shared)}
        if args:
            args = (hidden_states, *args[1:])
        else:
            kwargs = {**kwargs, "hidden_states": hidden_states}
        return self.second(block.forward(*args, **kwargs))

    def __call__(self, block, args, kwargs, out):
        hidden_states = args[0] if args else kwargs["hidden_states"]
        if self.row == "packed":
            self.packed[block] = hidden_states, self.second(out)
        elif self.row == "crossed" and block in self.packed:
            # The packed row's hidden states with the mask and positions of a row without a border.
            hidden_states, packed = self.packed[block]
            self.moved[block] = self.run(block, hidden_states, args, kwargs) - packed
        elif self.row == "compiled" and block in self.moved:
            with self.compiled():
                leak = self.run(block, hidden_states, args, kwargs) - self.second(out)
            control = self.moved.pop(block).abs().mean()
            self.honored &= bool(leak.abs().mean() <= 0.2 * control)


class _LayerCheck(_CompiledBlockCheck):
    """The same question for every decoder layer by itself, on the input it had in the packed row."""

    def __init__(self, backbone, length):
        lists = [getattr(module, "layers", None) for module in backbone.modules()]
        layers = [x for layers in lists if isinstance(layers, torch.nn.ModuleList) for x in layers]
        super().__init__(dict.fromkeys(layers), length, None)
        self.leaks, self.same_inputs = {}, True

    def __call__(self, block, args, kwargs, out):
        if self.row != "alone":
            return super().__call__(block, args, kwargs, out)
        hidden_states, packed = self.packed[block]
        hidden_states = hidden_states[..., -self.length :, :]
        start = (args[0] if args else kwargs["hidden_states"]).float()
        gap = (hidden_states.float() - start).abs().mean()
        self.same_inputs &= bool(gap <= 1e-3 * start.abs().mean())
        self.leaks[block] = self.run(block, hidden_states, args, kwargs) - packed
        # Go on from the packed row's values: a mix outside the layers then shows in the next input or the output.
        if isinstance(out, (tuple, list)):
            return type(out)([packed.to(out[0].dtype, copy = True), *out[1:]])
        return packed.to(out.dtype, copy = True)

    def apart(self):
        return bool(
            self.same_inputs and self.leaks and self.leaks.keys() == self.moved.keys()
        ) and all(
            bool(leak.abs().mean() <= 0.2 * self.moved[block].abs().mean())
            for block, leak in self.leaks.items()
        )


def _same_on_every_rank(backbone):
    """Each forward of a split model is a collective, so a step of the check holds only if it holds on every rank: rounding differs per rank under expert parallel."""
    dist = torch.distributed
    if not (dist.is_available() and dist.is_initialized()):
        return bool
    from . import ep_native, tp_native

    if not (
        tp_native.is_tensor_parallel(backbone)
        or ep_native.is_expert_parallel(backbone)
        or ep_native._ep_params(backbone)
    ):
        return bool
    from ..context_parallel import _all_processes_agree

    return lambda flag: _all_processes_agree(bool(flag), compute_device(backbone))


@torch.no_grad()
def _packing_honored(
    backbone,
    position_transform = None,
    packed_lengths = False,
    compiled_blocks = True,
    autocast = True,
):
    # A second packed sequence must match itself run alone far more closely than when it sees the first.
    params = next(backbone.parameters(), None)
    if params is None:
        return False
    device = compute_device(backbone)
    config = getattr(backbone, "config", None)
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    vocab = int(getattr(text_config, "vocab_size", 0) or 0)
    if vocab < 20:
        return False
    agreed = _same_on_every_rank(backbone)
    generator = torch.Generator().manual_seed(3407)
    first, second = 24, 20
    ids = torch.randint(10, min(vocab, 32000), (1, first + second), generator = generator).to(device)
    transform = position_transform or (lambda p: p)
    dtype = getattr(config, "torch_dtype", None) or params.dtype
    if dtype not in (torch.float16, torch.bfloat16):
        dtype = params.dtype
        if dtype == torch.float32:
            # Autocast refuses bfloat16 on cards without it (T4), which read as mixed documents.
            bf16 = device.type != "cuda" or torch.cuda.is_bf16_supported()
            dtype = torch.bfloat16 if bf16 else torch.float16
    training = [(module, module.training) for module in backbone.modules()]
    # Train mode as in the trainer (gpt-oss differs), dropout off for a deterministic compare.
    backbone.train()
    rates = []
    for module in backbone.modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            module.training = False
            # GPT-2's attention takes only the rate from its Dropout module.
            rates.append((module, "p", module.p))
            module.p = 0.0
        # Functional dropout (`p = self.attention_dropout if self.training`, Seed-OSS's residual_dropout).
        for attr, value in list(vars(module).items()):
            if "dropout" in attr and type(value) is float and value > 0:
                rates.append((module, attr, value))
                setattr(module, attr, 0.0)

    def hidden(input_ids, position_ids, lengths):
        extra = {}
        if packed_lengths:
            extra["packed_seq_lengths"] = torch.tensor(lengths, dtype = torch.int32, device = device)
        on = autocast and device.type in ("cuda", "xpu")
        with torch.autocast(device.type, dtype = dtype, enabled = on):
            out = backbone(
                input_ids = input_ids,
                position_ids = transform(position_ids),
                use_cache = False,
                **extra,
            )
        # A backbone output, a causal LM output (remote code probed whole) or a bare tensor.
        for name in ("last_hidden_state", "logits"):
            value = getattr(out, name, None)
            if isinstance(value, torch.Tensor):
                return value.float()
        return (out[0] if isinstance(out, (tuple, list)) else out).float()

    # Its packed rows fit no CUDA graph bucket: they must not decide block graphs for training.
    import contextlib
    import sys

    block_compile = sys.modules.get("unsloth.models._block_compile")
    quiet = getattr(block_compile, "graphs_quiet", contextlib.nullcontext)
    # Compiling every block for these short rows is slow: one block per kind compiles.
    blocks = getattr(block_compile, "compiled_block_kinds", lambda model: [])(backbone)
    stock = functools.partial(quiet, stock = True) if blocks else quiet
    check = _CompiledBlockCheck(blocks, second, quiet) if blocks and compiled_blocks else None
    try:
        arange = lambda n: torch.arange(n, device = device)[None]
        positions = torch.cat([arange(first), arange(second)], dim = 1)

        def run(row, *inputs):
            if check is not None:
                check.row = row
            with stock():
                return hidden(*inputs)[0]

        def three_rows():
            packed = run("packed", ids, positions, [first, second])[first:]
            alone = run("alone", ids[:, first:], arange(second), [second])
            return (
                packed,
                alone,
                run("crossed", ids, arange(first + second), [first + second])[first:],
            )

        def first_text_stays_out():
            # `control` below also moves the second text; with learned positions that hides even a full leak.
            other = ids.clone()
            other[:, :first] = 10 + (ids[:, :first] - 10 + 7) % (min(vocab, 32000) - 10)
            moved = run(None, other, positions, [first, second])[first:] - packed
            if agreed(not moved.any()):
                return True
            free = run(None, other, arange(first + second), [first + second])[first:] - crossed
            return agreed(moved.abs().mean() <= 0.2 * free.abs().mean())

        packed, alone, crossed = three_rows()
        leak = (packed - alone).abs().mean()
        control = (crossed - alone).abs().mean()
        measured = agreed(bool(torch.isfinite(leak)) and bool(control > 0))
        honored = measured and agreed(leak <= 0.2 * control) and first_text_stays_out()
        if measured and not honored:
            # Rounding can send tokens to other experts, more with every layer; layer by layer it cannot add up.
            compiled_check = check
            if check is not None:
                check.row = None  # its hooks stay on the layers for the compiled row below
            try:
                check = _LayerCheck(backbone, second)
                packed, alone, _ = three_rows()
                gap = (packed - alone).abs().mean()
                honored = check.apart() and bool(gap <= 0.01 * packed.abs().mean())
            except Exception as error:
                honored = False
                logger.info(
                    f"Unsloth: packed-row check of single layers failed ({type(error).__name__}: {error})."
                )
            finally:
                for hook in check.hooks if check is not compiled_check else ():
                    hook.remove()
                check = compiled_check
            honored = agreed(honored)
        if honored and check is not None:
            run("compiled", ids, positions, [first, second])
            honored = agreed(check.honored)
    finally:
        for hook in check.hooks if check is not None else ():
            hook.remove()
        # Restore via train() (Int4PackedLinear syncs quant_state there), parent-first; flags then cover shared ones.
        for module, mode in training:
            module.train(mode)
        for module, mode in training:
            module.training = mode
        for module, attr, value in rates:
            setattr(module, attr, value)
    return honored


_ASYNC_GRPO_TREE_COUNTS = {
    "tree_attention": 0,
    "unrolled": 0,
    "unrolled_tokens": 0,
    "unique_tokens": 0,
}
_ASYNC_GRPO_TREE_WARNED = []


def _prefix_grouper_kernel():
    from ..utils import prefix_grouper_kernel
    return prefix_grouper_kernel


def _tree_attention_eligible(model, device):
    # Needs every decoder layer to apply prefix_seg_info, plain causal softmax attention and per-token MLPs.
    if os.environ.get("UNSLOTH_ASYNC_GRPO_TREE_ATTENTION", "1").lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    if device is None or device.type != "cuda":
        return False
    cached = getattr(model, "_unsloth_tree_attention_eligible", None)
    if cached is None:
        cached = False
        try:
            from ..utils.prefix_grouper import prefix_seg_info_applied
            from ..utils.prefix_grouper_kernel import TORCH_SUPPORTS_PREFIX_GROUPER
            from .dpo_prefix_share import _SSM_MOE_ATTRS, _length_dependent_rope

            config = model.config
            cached = bool(
                TORCH_SUPPORTS_PREFIX_GROUPER
                and config.get_text_config() is config
                and not getattr(config, "attn_logit_softcapping", None)
                and not getattr(config, "attention_dropout", 0)
                and not any(getattr(config, a, None) is not None for a in _SSM_MOE_ATTRS)
                and not _length_dependent_rope(config)
                and not any(type(p).__name__ == "DTensor" for p in model.parameters())
                and prefix_seg_info_applied(model)
            )
        except Exception:
            cached = False
        try:
            model._unsloth_tree_attention_eligible = cached
        except Exception:
            pass
    if not cached:
        return False
    try:
        from ..context_parallel import get_cp_manager
        from ..utils.prefix_grouper_kernel import compile_check_failed
        return compile_check_failed() is None and get_cp_manager() is None
    except Exception:
        return False


def _async_grpo_tree_paths(tree):
    """Whole-path boundaries in the row and in tree_kv_index: per segment, or per chain on TRL >= 1.21."""
    if "tree_cu_chains_k" in tree:
        return tree["tree_cu_chains_q"].long(), tree["tree_cu_chains_k"].long()
    if "tree_cu_seqlens_k" in tree:
        return tree["tree_cu_seqlens_q"].long(), tree["tree_cu_seqlens_k"].long()
    raise RuntimeError(
        "Unsloth: this TRL's AsyncGRPOTrainer packs prefix-trie rows in a layout Unsloth does not know "
        f"({sorted(key for key in tree if key.startswith('tree_'))}). Install trl<=1.21.0."
    )


def _async_grpo_tree_segment_parents(tree):
    # TRL 1.16 sends no tree_segment_parents: the parent holds the path's last token before the segment's own.
    parents = tree.get("tree_segment_parents")
    if parents is not None:
        return parents
    cu_q = tree["tree_cu_seqlens_q"].long()
    cu_k = tree["tree_cu_seqlens_k"].long()
    kv_index = tree["tree_kv_index"].long()
    own = cu_q[1:] - cu_q[:-1]
    has_parent = (cu_k[1:] - cu_k[:-1]) > own
    before = kv_index[(cu_k[1:] - own - 1).clamp(min = 0).to(kv_index.device)]
    parents = torch.searchsorted(cu_q.to(before.device), before, right = True) - 1
    parents = torch.where(has_parent.to(parents.device), parents, torch.full_like(parents, -1))
    return parents.to(torch.int32)


def _async_grpo_tree_seg_info(model, f_kwargs):
    parents = f_kwargs.get("tree_segment_parents")
    if parents is None and "tree_kv_index" in f_kwargs:
        try:
            parents = _async_grpo_tree_segment_parents(f_kwargs)
        except Exception:
            parents = None
    position_ids = f_kwargs.get("position_ids")
    if (
        parents is None
        or position_ids is None
        or position_ids.dim() != 2
        or position_ids.shape[0] != 1
    ):
        return None
    if not _tree_attention_eligible(model, position_ids.device):
        return None
    parents = parents.cpu()
    if bool((parents < 0).all()):
        return None  # nothing shared: plain packing, which the varlen kernels run faster
    config = model.config
    window = getattr(config, "sliding_window", None)
    if (
        isinstance(window, int)
        and window > 0
        and getattr(config, "use_sliding_window", True) is not False
        and int(f_kwargs.get("tree_max_seqlen_k") or 0) > window
    ):
        return None
    try:
        offsets = f_kwargs["tree_cu_seqlens_q"].cpu().long()
        seg = _prefix_grouper_kernel().build_tree_seg_info(offsets, parents, position_ids.device)
        # Each segment's K/V path is its parent's plus its own tokens, as in TRL's tree attention.
        lengths = (offsets[1:] - offsets[:-1]).tolist()
        path = []
        for length, parent in zip(lengths, parents.tolist()):
            path.append(length + (path[parent] if parent >= 0 else 0))
        cu_q, cu_k = _async_grpo_tree_paths(f_kwargs)
        # A chain's path is that of its last segment.
        ends = (torch.searchsorted(offsets, cu_q[1:].cpu()) - 1).tolist()
        if (cu_k[1:] - cu_k[:-1]).tolist() != [
            path[end] for end in ends
        ] or seg.T != position_ids.shape[1]:
            return None
    except Exception:
        return None
    return seg


def _forward_tree_attention(head_forward, f_args, f_kwargs, seg):
    # The FlexAttention mask shows each segment its root-to-segment path.
    compile_error = _prefix_grouper_kernel().PrefixGrouperCompileError
    tree = {key: f_kwargs.pop(key) for key in list(f_kwargs) if key.startswith("tree_")}
    f_kwargs["prefix_seg_info"] = seg
    try:
        outputs = head_forward(*f_args, **f_kwargs)
    except compile_error:
        f_kwargs.pop("prefix_seg_info", None)
        f_kwargs.update(tree)
        return _forward_tree_unrolled(head_forward, f_args, f_kwargs)
    _ASYNC_GRPO_TREE_COUNTS["tree_attention"] += 1
    return outputs


def _forward_tree_unrolled(head_forward, f_args, f_kwargs):
    # Unroll each root-to-leaf path into its own packed sequence; read each trie position back from one copy.
    tree = {key: f_kwargs.pop(key) for key in list(f_kwargs) if key.startswith("tree_")}
    position_ids = f_kwargs.get("position_ids")
    cu_q, cu_k = _async_grpo_tree_paths(tree)
    parents = _async_grpo_tree_segment_parents(tree)
    path_lengths = cu_k[1:] - cu_k[:-1]
    if bool((parents < 0).all()):
        f_kwargs["packed_seq_lengths"] = path_lengths.to(torch.int32)
        return head_forward(*f_args, **f_kwargs)
    length = position_ids.shape[1]
    device = position_ids.device
    leaf = torch.ones(parents.numel(), dtype = torch.bool, device = parents.device)
    leaf[parents[parents >= 0].long()] = False
    # The segment each path ends in: its own, or a chain's last one.
    ends = torch.searchsorted(tree["tree_cu_seqlens_q"].long(), cu_q[1:]) - 1
    leaf = leaf[ends.to(leaf.device)]
    kv_index = tree["tree_kv_index"].to(device)
    path_of = torch.repeat_interleave(
        torch.arange(path_lengths.numel(), device = device), path_lengths.to(device)
    )
    index = kv_index[leaf.to(device)[path_of]]
    _ASYNC_GRPO_TREE_COUNTS["unrolled"] += 1
    _ASYNC_GRPO_TREE_COUNTS["unrolled_tokens"] += index.numel()
    _ASYNC_GRPO_TREE_COUNTS["unique_tokens"] += length
    if not _ASYNC_GRPO_TREE_WARNED and index.numel() >= 2 * length:
        _ASYNC_GRPO_TREE_WARNED.append(True)
        print(
            f"Unsloth: AsyncGRPOTrainer unrolled a prefix-trie row of {length} unique tokens into "
            f"{index.numel()} tokens ({index.numel() / length:.2f}x): this model cannot run tree attention, "
            "so peak memory follows the unrolled length. Lower the token budget if training runs out of memory.",
            flush = True,
        )
    # Every trie node lies on a sample's path and every sample ends on a leaf, so each position gets a copy.
    source = torch.empty(length, dtype = torch.long, device = device)
    source[index] = torch.arange(index.numel(), device = device)
    chosen = torch.zeros(index.numel(), dtype = torch.bool, device = device)
    chosen[source] = True

    for key, value in list(f_kwargs.items()):
        if torch.is_tensor(value) and value.dim() >= 2 and value.shape[:2] == (1, length):
            value = value.index_select(1, index.to(value.device))
            if key in ("shift_labels", "labels"):
                value = value.masked_fill(~chosen.to(value.device)[None], -100)
            f_kwargs[key] = value
    f_kwargs["packed_seq_lengths"] = path_lengths[leaf.to(path_lengths.device)].to(torch.int32)
    outputs = head_forward(*f_args, **f_kwargs)
    for key, value in list(outputs.items()) if hasattr(outputs, "items") else ():
        if torch.is_tensor(value) and value.dim() >= 2 and value.shape[:2] == (1, index.numel()):
            outputs[key] = value.index_select(1, source.to(value.device))
    return outputs


_ASYNC_GRPO_TREE_GDN_COUNTS = {"conv": 0, "chunk": 0}
_TREE_GDN_NAMES = ("causal_conv1d_fn", "torch_chunk_gated_delta_rule")

_TREE_NAMESPACE_PATCHES = []
_TREE_NAMESPACE_EPOCH = [0]
# TRL skips a (modeling, layer_type) in its _PATCHED set, so a release must drop the key.
_TREE_STOCK_PATCHED_KEYS = []


def record_tree_namespace_patch(space, name, replaced, wrapper):
    if replaced is not wrapper:
        _TREE_NAMESPACE_PATCHES.append([space, name, replaced, wrapper])


def _wraps_tree_wrapper(fn, wrapper):
    for _ in range(8):
        if fn is wrapper:
            return True
        fn = getattr(fn, "__wrapped__", None)
        if fn is None:
            return False
    return False


def release_tree_namespace_patches():
    """Restores replaced functions, also under a functools.wraps adapter, else zoo's rebind drops `activation`."""
    restored = 0
    # Newest first, so a wrapper of a wrapper unwinds to the first function.
    for space, name, replaced, wrapper in reversed(_TREE_NAMESPACE_PATCHES):
        if _wraps_tree_wrapper(space.get(name), wrapper):
            space[name] = replaced
            restored += 1
    for cache, key in _TREE_STOCK_PATCHED_KEYS:
        cache.discard(key)
    if _TREE_NAMESPACE_PATCHES or _TREE_STOCK_PATCHED_KEYS:
        _TREE_NAMESPACE_PATCHES.clear()
        _TREE_STOCK_PATCHED_KEYS.clear()
        _TREE_NAMESPACE_EPOCH[0] += 1
    return restored


_TREE_REPATCH = weakref.WeakKeyDictionary()


@torch.compiler.disable
def _tree_repatch_hook(module, args):
    state = _TREE_REPATCH.get(module)
    if state is not None and state[0] != _TREE_NAMESPACE_EPOCH[0]:
        state[0] = _TREE_NAMESPACE_EPOCH[0]
        for patch_args, patch in list(state[1].items()):
            patch(module, *patch_args)


def _keep_tree_patched(model, patch, *args):
    if not isinstance(model, torch.nn.Module):
        return
    state = _TREE_REPATCH.get(model)
    if state is None:
        state = _TREE_REPATCH[model] = [_TREE_NAMESPACE_EPOCH[0], {}]
        model.register_forward_pre_hook(_tree_repatch_hook)
    state[1][args] = patch


def _stock_patch_tree(original, model, *args):
    # TRL patches the forward's module (transformers' for a compiled model): record what it replaced.
    module = sys.modules.get(
        getattr(getattr(type(model), "forward", None), "__module__", None) or ""
    )
    space = getattr(module, "__dict__", None)
    before = dict(space) if isinstance(space, dict) else None
    try:
        return bool(original(model, *args))
    except Exception:
        return False
    finally:
        if before is not None:
            for name, value in list(space.items()):
                if name in before and before[name] is not value and callable(before[name]):
                    record_tree_namespace_patch(space, name, before[name], value)
        cache = getattr(
            sys.modules.get(getattr(original, "__module__", None) or ""), "_PATCHED", None
        )
        key = (module, args[0]) if args else None
        if isinstance(cache, set) and key is not None and key in cache:
            _TREE_STOCK_PATCHED_KEYS.append((cache, key))


def _tree_global_names(fn, names):
    # co_names also holds attribute names and import bindings: only LOAD_GLOBAL/LOAD_NAME read globals.
    code = fn.__code__
    names = tuple(name for name in names if name in code.co_names)
    if not names:
        return names
    import dis

    loaded = {
        ins.argval
        for ins in dis.get_instructions(code)
        if ins.opname in ("LOAD_GLOBAL", "LOAD_NAME")
    }
    return tuple(name for name in names if name in loaded)


def _tree_gdn_callers(
    model,
    names = _TREE_GDN_NAMES,
    grouped = False,
):
    # Unsloth's compiled files keep transformers' __name__, so forward.__module__ names the wrong module.
    groups, seen_types = [], set()
    for module in model.modules():
        if type(module) in seen_types:
            continue
        seen_types.add(type(module))
        callers, seen = [], set()
        # Wrappers of the class forward start at depth 0, or they use up the depth cap.
        todo, fn = [], getattr(type(module), "forward", None)
        while fn is not None and len(todo) < 8:
            fn = getattr(fn, "__func__", fn)
            todo.append((fn, 0))
            fn = getattr(fn, "__wrapped__", None)
        while todo:
            fn, depth = todo.pop()
            fn = getattr(fn, "__func__", fn)
            if not isinstance(fn, types.FunctionType) or id(fn) in seen:
                continue
            seen.add(id(fn))
            if _tree_global_names(fn, names):
                callers.append(fn)
            if depth >= 6:
                continue
            for attr in ("__wrapped__", "_unsloth_undisabled", "_torchdynamo_orig_callable"):
                todo.append((getattr(fn, attr, None), depth + 1))
            for cell in fn.__closure__ or ():
                try:
                    todo.append((cell.cell_contents, depth + 1))
                except ValueError:
                    pass
            for name in fn.__code__.co_names:
                value = fn.__globals__.get(name)
                if isinstance(value, types.FunctionType):
                    todo.append((value, depth + 1))
                elif isinstance(value, torch.nn.Module):
                    # With `kernels` installed, transformers >= 5.25 makes helpers nn.Modules: follow their forward.
                    todo.append((getattr(type(value), "forward", None), depth + 1))
        if callers:
            groups.append(callers)
    if grouped:
        return groups
    flat, ids = [], set()
    for fn in (fn for callers in groups for fn in callers):
        if id(fn) not in ids:
            ids.add(id(fn))
            flat.append(fn)
    return flat


def _tree_gdn_plan(model, families):
    # [(globals, names)]; [] = no layer reaches a name; None = some layer reaches no complete family (refuse).
    names = tuple(dict.fromkeys(name for family in families for name in family))
    # transformers < 5.16 binds the kernels on each layer: no namespace patch reaches them.
    if any(
        name in vars(module)
        for module in model.modules()
        for name in _TREE_GDN_NAMES + ("chunk_gated_delta_rule",)
    ):
        return None
    plan = []
    for callers in _tree_gdn_callers(model, names, grouped = True):
        reached = {name for fn in callers for name in _tree_global_names(fn, names)}
        family = next((f for f in families if all(name in reached for name in f)), None)
        if family is None:
            return None
        for fn in callers:
            wanted = _tree_global_names(fn, family)
            if not wanted:
                continue
            for i, (space, chosen) in enumerate(plan):
                if space is fn.__globals__:
                    plan[i] = (space, tuple(dict.fromkeys(chosen + wanted)))
                    break
            else:
                plan.append((fn.__globals__, wanted))
    return plan


def _patch_tree_gdn_namespace(space, tree_conv, tree_chunk):
    # No functools.wraps: block-compile adapters read keywords through __wrapped__, and those drop the tree.
    conv, chunk = (space.get(name) for name in _TREE_GDN_NAMES)
    if not callable(conv) or not callable(chunk):
        return False
    if getattr(conv, "_unsloth_tree_gdn", False) and getattr(chunk, "_unsloth_tree_gdn", False):
        return True

    @torch.compiler.disable
    def causal_conv1d_fn(
        hidden_states,
        weight,
        bias = None,
        activation = None,
        **kwargs,
    ):
        if "tree_segment_parents" not in kwargs:
            return conv(hidden_states, weight, bias, activation = activation, **kwargs)
        _ASYNC_GRPO_TREE_GDN_COUNTS["conv"] += 1
        return tree_conv(hidden_states, weight, bias, activation, kwargs, conv)

    @torch.compiler.disable
    def torch_chunk_gated_delta_rule(
        query,
        key,
        value,
        g,
        beta,
        use_qk_l2norm_in_kernel = False,
        **kwargs,
    ):
        if "tree_segment_parents" not in kwargs:
            return chunk(
                query,
                key,
                value,
                g = g,
                beta = beta,
                use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel,
                **kwargs,
            )
        _ASYNC_GRPO_TREE_GDN_COUNTS["chunk"] += 1
        out = tree_chunk(query, key, value, g, beta, kwargs, use_qk_l2norm_in_kernel)
        return out, None

    for fn in (causal_conv1d_fn, torch_chunk_gated_delta_rule):
        fn._unsloth_tree_gdn = True
        record_tree_namespace_patch(space, fn.__name__, space[fn.__name__], fn)
        space[fn.__name__] = fn
    return True


def _unsloth_patch_tree_gdn(original):
    # TRL patches forward.__module__, wrong for PEFT and compiled models: patch the namespace each layer reads.
    def patch_tree_gdn(model):
        _keep_tree_patched(model, patch_tree_gdn)
        target = model.get_base_model() if hasattr(model, "get_base_model") else model
        stock = _stock_patch_tree(original, target)
        plan = _tree_gdn_plan(target, (_TREE_GDN_NAMES,))
        if plan is None:
            # A mixer with the conv but another scan (Mamba2, KDA) would still run across samples.
            return False
        if not plan:
            return stock
        from ..utils.prefix_grouper_hf import use_fla_autotuner

        # TRL >= 1.18 trl.kernels; TRL 1.17 next to its packing module.
        errors = []
        for name in (
            "trl.kernels.tree_gated_delta_rule",
            original.__module__.rsplit(".", 1)[0] + ".tree_gated_delta_rule",
        ):
            try:
                kernels = use_fla_autotuner(importlib.import_module(name))
                tree_conv = kernels.tree_causal_conv1d
                tree_chunk = kernels.tree_chunk_gated_delta_rule
                break
            except Exception as error:
                errors.append(f"{name}: {error}")
        else:
            logger.info(
                f"Unsloth: TRL's tree gated DeltaNet kernels are unavailable: {'; '.join(errors)}"
            )
            return False
        return all(_patch_tree_gdn_namespace(space, tree_conv, tree_chunk) for space, _ in plan)

    patch_tree_gdn._unsloth_async_grpo_patched = True
    patch_tree_gdn._unsloth_original = original
    return patch_tree_gdn


# Module-level functions each recurrent family runs through, tried in TRL's order.
_TREE_RECURRENT_FAMILIES = {
    "conv": (("causal_conv1d_fn",),),
    "linear_attention": (
        ("causal_conv1d_fn", "torch_chunk_gated_delta_rule"),
        ("causal_conv1d_fn", "mamba2_chunk_scan", "mamba2_split_conv1d_scan_combined"),
    ),
}
_TREE_RECURRENT_OPS = {
    "causal_conv1d_fn": ("tree_gated_delta_rule", "tree_causal_conv1d"),
    "torch_chunk_gated_delta_rule": ("tree_gated_delta_rule", "tree_chunk_gated_delta_rule"),
    "mamba2_chunk_scan": ("tree_mamba2", "tree_mamba2_chunk_scan"),
    "mamba2_split_conv1d_scan_combined": ("tree_mamba2", "tree_mamba2_split_conv1d_scan_combined"),
}
_ASYNC_GRPO_TREE_RECURRENT_COUNTS = {
    "causal_conv1d_fn": 0,
    "torch_chunk_gated_delta_rule": 0,
    "mamba2_chunk_scan": 0,
    "mamba2_split_conv1d_scan_combined": 0,
}


def _patch_tree_recurrent_namespace(space, tree_ops):
    # No functools.wraps: Unsloth's block-compile adapters read forwarded keywords through __wrapped__.
    if not all(callable(space.get(name)) for name in tree_ops):
        return False

    def follow_tree(name, op, tree_op):
        @torch.compiler.disable
        def tree_call(*args, **kwargs):
            _ASYNC_GRPO_TREE_RECURRENT_COUNTS[name] += 1
            return tree_op(op, *args, **kwargs)

        def wrapper(*args, **kwargs):
            if "tree_segment_parents" not in kwargs:
                return op(*args, **kwargs)
            return tree_call(*args, **kwargs)

        wrapper._unsloth_tree_recurrent = True
        wrapper.__name__ = wrapper.__qualname__ = name
        return wrapper

    for name, tree_op in tree_ops.items():
        if not getattr(space[name], "_unsloth_tree_recurrent", False):
            wrapper = follow_tree(name, space[name], tree_op)
            record_tree_namespace_patch(space, name, space[name], wrapper)
            space[name] = wrapper
    return True


def _unsloth_patch_tree_recurrent(original):
    # TRL patches forward.__module__, wrong for PEFT and compiled models: patch the namespace each layer reads.
    def patch_tree_recurrent(model, layer_type):
        _keep_tree_patched(model, patch_tree_recurrent, layer_type)
        target = model.get_base_model() if hasattr(model, "get_base_model") else model
        stock = _stock_patch_tree(original, target, layer_type)
        families = _TREE_RECURRENT_FAMILIES.get(layer_type)
        if families is None:
            return stock
        plan = _tree_gdn_plan(target, families)
        if plan is None:
            return False
        if not plan:
            return stock
        from ..utils.prefix_grouper_hf import use_fla_autotuner

        package = original.__module__.rsplit(".", 1)[0]
        errors, tree_ops = [], {}
        for name in dict.fromkeys(name for _, family in plan for name in family):
            module_name, attr = _TREE_RECURRENT_OPS[name]
            for prefix in ("trl.kernels", package):
                try:
                    kernels = importlib.import_module(f"{prefix}.{module_name}")
                    if module_name == "tree_gated_delta_rule":
                        use_fla_autotuner(kernels)
                    tree_ops[name] = getattr(kernels, attr)
                    break
                except Exception as error:
                    errors.append(f"{prefix}.{module_name}.{attr}: {error}")
            else:
                logger.info(
                    f"Unsloth: TRL's tree recurrent kernels are unavailable: {'; '.join(errors)}"
                )
                return False
        return all(
            _patch_tree_recurrent_namespace(space, {name: tree_ops[name] for name in family})
            for space, family in plan
        )

    patch_tree_recurrent._unsloth_async_grpo_patched = True
    patch_tree_recurrent._unsloth_original = original
    return patch_tree_recurrent


# Flag: whether TRL's routing also holds on an Unsloth-loaded model (Qwen4 leaks under FastModel).
_ASYNC_GRPO_TRL_TREE_ROUTERS = (
    ("trl.kernels.tree_qwen4_exp", "patch_tree_qwen4_exp", False),
    ("trl.kernels.tree_inkling2", "patch_tree_inkling2", True),
)


def _async_grpo_unsloth_loaded(model):
    # The config stamp also survives a save and stock reload, so such models count as Unsloth-loaded.
    return (
        getattr(model, "_unsloth_owned_model", False) is True
        or hasattr(model, "_unsloth_user_float32")
        or getattr(getattr(model, "config", None), "unsloth_version", None) is not None
    )


def _async_grpo_mark_tree_routed(original, unsloth_loaded_ok = False):
    @functools.wraps(original)
    def router(model, *args, **kwargs):
        routed = original(model, *args, **kwargs)
        candidates = [model, getattr(model, "get_base_model", lambda: None)()]
        candidates = [c for c in candidates if c is not None]
        if routed and (unsloth_loaded_ok or not any(map(_async_grpo_unsloth_loaded, candidates))):
            for candidate in candidates:
                candidate._unsloth_trl_tree_routed = True
        return routed

    router._unsloth_tree_routed = True
    return router


def _unsloth_async_grpo_lm_head(
    original,
    flag,
    tree_attention = None,
):
    # tree_attention: the attention TRL >= 1.17 sets on the model for prefix-trie rows.
    def patch_lm_head(model, *args, **kwargs):
        # The head replaces the CausalLM forward and calls its backbone, so it must sit under any PEFT wrapper.
        target = model.get_base_model() if hasattr(model, "get_base_model") else model
        original(target, *args, **kwargs)
        head_forward = target.forward
        unroll_tree = False
        if _is_unsloth_fast_backbone(getattr(target, "base_model", None)):
            # Unsloth attention ignores TRL's tree attention and position_ids resets.
            unroll_tree = True

            def packed_kwargs(f_kwargs):
                if f_kwargs.get("packed_seq_lengths") is None:
                    lengths = _packed_seq_lengths_from_position_ids(f_kwargs.get("position_ids"))
                    if lengths is not None:
                        f_kwargs["packed_seq_lengths"] = lengths
        else:
            # Transformers builds the packed mask from position_ids resets: use the first form this backbone honors.
            config = target.config
            is_vlm = getattr(config, "get_text_config", lambda: config)() is not config
            # Same backbone TRL's fused head calls.
            backbone = (
                getattr(target, "model", None)
                if (is_vlm and Version(importlib_version("transformers")) < Version("5.0.0"))
                else getattr(target, "base_model", None)
            )
            transforms = [None, _text_prepended_position_ids] if is_vlm else [None]
            attn = str(getattr(config, "_attn_implementation", None) or "")
            if tree_attention is not None and attn == tree_attention:
                # TRL's own tree attention routes every segment along its path; it runs only on its GPU kernel.
                return
            if getattr(model, "_unsloth_trl_tree_routed", False) or getattr(
                target, "_unsloth_trl_tree_routed", False
            ):
                # TRL routed this model's layers along each sample's path: no position_ids resets to test.
                return
            if "flash" in attn and not is_vlm:
                # TRL builds these models on CPU, where the flash attention kernel cannot run the self-test.
                return
            try:
                transform = next(
                    (
                        t
                        for t in transforms
                        if backbone is not None and _packing_honored(backbone, t)
                    ),
                    False,
                )
            except Exception as error:
                raise ValueError(
                    "Unsloth: AsyncGRPOTrainer packs several sequences into one row, and checking that "
                    f"`{type(backbone).__name__}` keeps them apart failed ({type(error).__name__}: {error}). Load "
                    "the model with a flash attention implementation, or train it with GRPOTrainer instead."
                ) from error
            if transform is False:
                raise ValueError(
                    "Unsloth: AsyncGRPOTrainer packs several sequences into one row, separated only by "
                    f"position_ids resets, and `{type(backbone).__name__}` lets them attend to each other. Load "
                    "the model with a flash attention implementation, or train it with GRPOTrainer instead."
                )
            if transform is None:
                return

            def packed_kwargs(f_kwargs):
                f_kwargs["position_ids"] = transform(f_kwargs.get("position_ids"))

        @functools.wraps(head_forward)
        def forward(*f_args, **f_kwargs):
            if flag is None or f_kwargs.get(flag):
                if unroll_tree and "tree_kv_index" in f_kwargs:
                    seg = _async_grpo_tree_seg_info(target, f_kwargs)
                    if seg is not None:
                        return _forward_tree_attention(head_forward, f_args, f_kwargs, seg)
                    return _forward_tree_unrolled(head_forward, f_args, f_kwargs)
                packed_kwargs(f_kwargs)
            return head_forward(*f_args, **f_kwargs)

        target.forward = forward

    patch_lm_head._unsloth_async_grpo_patched = True
    return patch_lm_head


def _fast_inference_engine(model):
    for candidate in (model, getattr(model, "get_base_model", lambda: None)()):
        engine = getattr(candidate, "vllm_engine", None)
        if engine is not None:
            return engine
    return None


def _async_grpo_gguf_merged_sync(
    trainer,
    model,
    trainer_name = "AsyncGRPOTrainer",
):
    """Stream dequantized, LoRA-merged weights; TRL's async walk would send uint8 packed blocks and expert stacks."""
    if getattr(trainer, "_lora_sync", False):
        return
    from .rl_replacements import (
        _unsloth_vllm_checkpoint_reverter,
        _unsloth_vllm_gguf_experts,
        _unsloth_vllm_gguf_modules,
        _unsloth_vllm_has_dtensors,
        _unsloth_vllm_iter_peft_merged,
        _unsloth_vllm_offloaded,
        _unsloth_vllm_persistent_buffers,
        _unsloth_vllm_quantized,
    )

    packed = bool(_unsloth_vllm_gguf_modules(model) or _unsloth_vllm_gguf_experts(model))
    # Under FSDP, cpu_ram_efficient_loading keeps non-rank-0 weights on meta until prepare() syncs them.
    offloaded = _unsloth_vllm_offloaded(
        model, meta = packed or not getattr(trainer, "is_fsdp_enabled", False)
    )
    if offloaded is not None:
        raise RuntimeError(
            f"Unsloth: {trainer_name} cannot sync {'a packed GGUF base' if packed else 'merged weights'} "
            f"with {offloaded} into vLLM: those weights are not on the device between forwards. Keep every "
            "layer on the GPU, or train a LoRA adapter with a LoRA-enabled vLLM server."
        )
    state = getattr(getattr(trainer, "accelerator", None), "state", None)
    deepspeed_plugin = getattr(state, "deepspeed_plugin", None)
    # Native FSDP2 leaves is_fsdp_enabled False; the manifest below would gather on rank 0 alone.
    sharded = (
        getattr(trainer, "is_fsdp_enabled", False)
        or (deepspeed_plugin is not None and getattr(deepspeed_plugin, "zero_stage", 0) == 3)
        or _unsloth_vllm_has_dtensors(model)
    )
    if not packed:
        # vLLM rejects transformers 5 names, so send checkpoint names; TRL's walk also skips persistent weight buffers.
        if sharded:
            from ._async_sharded_sync import install_sharded_stream
            install_sharded_stream(trainer)
            return
        # PEFT's bitsandbytes merge swaps in a new live weight, so quantized models keep TRL's own path.
        if _unsloth_vllm_quantized(model):
            return
        if (
            _unsloth_vllm_checkpoint_reverter(model) is None
            and next(_unsloth_vllm_persistent_buffers(model), None) is None
        ):
            return
    elif sharded:
        raise RuntimeError(
            f"Unsloth: {trainer_name} cannot sync a packed GGUF base into vLLM under FSDP or "
            "DeepSpeed ZeRO-3. Train on one process, or serve the adapter with a LoRA-enabled server."
        )

    device = getattr(getattr(trainer, "accelerator", None), "device", None)

    def _streaming_iter():
        # A host-offloaded embedding must reach the NCCL producer on the GPU.
        for name, tensor, _ in _unsloth_vllm_iter_peft_merged(model):
            if device is not None and tensor.device != device:
                tensor = tensor.to(device)
            yield name, tensor

    transfer = getattr(trainer, "weight_transfer", None)
    info = getattr(transfer, "_weight_update_info", None)
    if transfer is not None and not isinstance(info, dict):
        if not packed:
            return
        raise RuntimeError(
            f"Unsloth: this TRL's {trainer_name} weight manifest is not recognised, so a packed GGUF "
            "base cannot be synced into vLLM. Serve the adapter with a LoRA-enabled vLLM server."
        )
    if isinstance(info, dict):
        # The server sizes its receive buffers from this manifest, so it must match the stream.
        names, dtypes, shapes = [], [], []
        for name, tensor in _streaming_iter():
            names.append(name)
            dtypes.append(str(tensor.dtype).split(".")[-1])
            shapes.append(list(tensor.shape))
        transfer._weight_update_info = {
            **info,
            "names": names,
            "dtype_names": dtypes,
            "shapes": shapes,
        }
    trainer._streaming_iter = _streaming_iter
    trainer._unsloth_gguf_merged_sync = True


def _async_grpo_uses_fast_inference(model, config, kwargs):
    if isinstance(model, str) or _fast_inference_engine(model) is None:
        return False
    if kwargs.get("weight_transfer") is not None or kwargs.get("rollout_worker") is not None:
        return False
    url = getattr(config, "vllm_server_base_url", None)
    if url not in (None, "http://localhost:8000"):
        logger.info(
            f"Unsloth: AsyncGRPOTrainer uses the vLLM server at {url}, not the model's fast_inference engine."
        )
        return False
    return True


def _dataset_has_images(dataset):
    # Index, never iterate: a stateful iterable dataset would lose its first row.
    try:
        row = dataset[0] if hasattr(dataset, "__getitem__") and len(dataset) > 0 else None
    except Exception:
        return False
    if not isinstance(row, dict):
        return False
    if any(row.get(key) is not None for key in ("image", "images")):
        return True
    prompt = row.get("prompt")
    if isinstance(prompt, list):
        for message in prompt:
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, list) and any(
                isinstance(part, dict) and part.get("type") in ("image", "image_url")
                for part in content
            ):
                return True
    return False


_ASYNC_GRPO_SERVER_URLS = set()


# Scoped to one `_sync_weight_lora` call, so any other save of the adapter still writes the files.
_ASYNC_GRPO_SYNC_SERVER = contextvars.ContextVar("_ASYNC_GRPO_SYNC_SERVER", default = None)


def _async_grpo_tensor_save(save_lora_adapter):
    # The in-process engine takes a host snapshot of the tensors; other servers and multi-process runs save files.
    @functools.wraps(save_lora_adapter)
    def wrapper(model, accelerator, adapter_name, dest_dir, *args, **kwargs):
        server = _ASYNC_GRPO_SYNC_SERVER.get()
        if server is not None:
            if (
                not args
                and not kwargs
                and getattr(accelerator, "num_processes", 1) == 1
                and server.stage_adapter(model, adapter_name, dest_dir)
            ):
                return None
            # These files are newer than any snapshot still pending on the server.
            server.discard_staged(model)
        return save_lora_adapter(model, accelerator, adapter_name, dest_dir, *args, **kwargs)

    wrapper._unsloth_tensor_sync = True
    return wrapper


def _async_grpo_tensor_sync_scope(sync_weight_lora):
    # Hands over the in-process server only while this trainer's client talks to it.
    @functools.wraps(sync_weight_lora)
    def wrapper(self, *args, **kwargs):
        server = getattr(self, "_unsloth_vllm_server", None)
        url = getattr(getattr(self, "vllm_client", None), "server_url", None)
        if server is not None and (
            not isinstance(url, str) or url.rstrip("/") != str(server.url).rstrip("/")
        ):
            server = None
        token = _ASYNC_GRPO_SYNC_SERVER.set(server)
        try:
            return sync_weight_lora(self, *args, **kwargs)
        finally:
            _ASYNC_GRPO_SYNC_SERVER.reset(token)

    wrapper._unsloth_tensor_sync = True
    return wrapper


def _start_async_grpo_vllm_server(model):
    from ._async_grpo_vllm import UnslothAsyncVLLMServer
    return UnslothAsyncVLLMServer(model)


def _async_grpo_end_of_turn_stop(async_module, model, train_dataset, processing_class):
    """Add the chat template's end-of-turn id to generation_config.eos_token_id, as TRL >= 1.20 does."""
    if os.environ.get("UNSLOTH_RL_END_OF_TURN_STOP", "1") == "0":
        return None
    if hasattr(async_module, "get_chat_template_end_of_turn_token_id"):
        return None
    generation_config = getattr(model, "generation_config", None)
    if generation_config is None or processing_class is None or train_dataset is None:
        return None
    try:
        from trl.data_utils import is_conversational
        if not is_conversational(next(iter(train_dataset))):
            return None
    except Exception:
        return None
    end_of_turn_id = _unsloth_chat_template_end_of_turn_id(processing_class)
    if end_of_turn_id is None:
        return None
    eos_token_ids = generation_config.eos_token_id
    if eos_token_ids is None:
        eos_token_ids = []
    elif isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]
    if end_of_turn_id in eos_token_ids:
        return None
    generation_config.eos_token_id = [*eos_token_ids, end_of_turn_id]
    tokenizer = getattr(processing_class, "tokenizer", processing_class)
    print(
        f"Unsloth: AsyncGRPOTrainer also stops rollouts on the chat template's end-of-turn token "
        f"{tokenizer.decode([end_of_turn_id])!r} (id {end_of_turn_id})."
    )
    return end_of_turn_id


def _async_grpo_stop_token_ids(trainer):
    ids = getattr(trainer, "eos_token_ids", None)
    if ids is None:
        return []
    if isinstance(ids, int):
        ids = [ids]
    return [int(x) for x in ids if x is not None]


def _pin_async_grpo_server_url(args, kwargs):
    # TRL >= 1.18 pickles the config at train start, after the URL is restored and later edits: copy it.
    positional = len(args) > 0 and hasattr(args[0], "vllm_server_base_url")
    config = args[0] if positional else kwargs.get("config")
    if config is None:
        return args, kwargs
    config = copy.copy(config)
    if positional:
        return (config, *args[1:]), kwargs
    return args, {**kwargs, "config": config}


def _async_grpo_replays_sampling_masks(async_module):
    # The replay check is on public `AsyncRolloutLoop` in TRL 1.18, the worker's private `_loop_cls` in 1.17.
    worker = getattr(async_module, "AsyncRolloutWorker", None)
    loops = (
        getattr(async_module, "AsyncRolloutLoop", None),
        worker,
        getattr(worker, "_loop_cls", None),
    )
    return any(callable(getattr(loop, "_check_sampling_replay", None)) for loop in loops)


def _async_grpo_engine_spans_ranks(model):
    llm = _fast_inference_engine(model)
    ep = getattr(llm, "_unsloth_expert_parallel", None)
    if isinstance(ep, int) and ep > 1:
        return f"expert parallel over {ep} ranks"
    parallel = getattr(
        getattr(getattr(llm, "llm_engine", None), "vllm_config", None), "parallel_config", None
    )
    for key, what in (
        ("tensor_parallel_size", "tensor parallel"),
        ("pipeline_parallel_size", "pipeline parallel"),
    ):
        size = getattr(parallel, key, 1)
        if isinstance(size, int) and size > 1:
            return f"{what} over {size} ranks"
    return None


def _check_async_grpo_fast_inference(
    async_module,
    model,
    train_dataset,
    config = None,
):
    spans = _async_grpo_engine_spans_ranks(model)
    if spans is not None:
        raise ValueError(
            f"Unsloth: AsyncGRPOTrainer generates on the main process only, but this fast_inference vLLM engine is "
            f"{spans}: every generate step needs all of those ranks, so training would hang. Use GRPOTrainer, "
            "which generates on every rank, or load with fast_inference=False and run a separate vLLM server."
        )
    if not hasattr(async_module, "select_adapter_sync"):
        raise ValueError(
            "Unsloth: AsyncGRPOTrainer with fast_inference=True syncs a LoRA adapter, which needs TRL >= 1.14. "
            "Upgrade TRL, or load with fast_inference=False and run a separate vLLM server."
        )
    if not hasattr(model, "peft_config") or getattr(model, "load_lora", None) is None:
        raise ValueError(
            "Unsloth: with fast_inference=True, vLLM generates from the same base weights the trainer holds, so "
            "AsyncGRPOTrainer can only train a LoRA adapter on top of them. Call FastLanguageModel.get_peft_model "
            "(or FastVisionModel.get_peft_model) first; for full fine-tuning load with fast_inference=False and "
            "run a separate vLLM server."
        )
    if _dataset_has_images(train_dataset):
        raise ValueError(
            "Unsloth: TRL's AsyncGRPOTrainer sends token ids only to vLLM, so image prompts are not supported. "
            "Use GRPOTrainer for image prompts."
        )
    top_k = getattr(config, "top_k", None) or 0
    top_p = getattr(config, "top_p", None)
    truncated = top_k > 0 or (top_p is not None and top_p < 1.0)
    if truncated and _async_grpo_replays_sampling_masks(async_module):
        raise ValueError(
            "Unsloth: with top_k / top_p, TRL's AsyncGRPOTrainer needs the candidate set of every sampled token "
            "(a vLLM server started with --return-sampling-mask --enable-scale-out), which the in-process "
            "fast_inference engine does not return. Set top_k = 0 and top_p = 1.0, or load with "
            "fast_inference=False and run a separate vLLM server."
        )


def _align_vlm_text_config(model):
    # TRL finds a VLM's text model by config identity, but Unsloth's loaders keep separate copies per level.
    from transformers import PreTrainedModel

    config = getattr(model, "config", None)
    if config is None or not hasattr(config, "get_text_config"):
        return lambda: None
    text_config = config.get_text_config()
    if text_config is config:
        return lambda: None
    modules = [
        m
        for m in model.modules()
        if isinstance(m, PreTrainedModel) and getattr(m, "config", None) is not config
    ]
    if any(m.config is text_config for m in modules):
        return lambda: None
    matches = {id(m.config): m.config for m in modules if isinstance(m.config, type(text_config))}
    if len(matches) != 1:
        return lambda: None
    (target,) = matches.values()
    had = "get_text_config" in vars(config)
    previous = vars(config).get("get_text_config")
    config.get_text_config = lambda *args, **kwargs: target

    def restore():
        if had:
            config.get_text_config = previous
        else:
            vars(config).pop("get_text_config", None)

    return restore


def _hold_peft_requires_grad(model):
    # TRL's VLM branch calls requires_grad_, which under LoRA would train the base and raises on 4-bit weights.
    from transformers import PreTrainedModel

    if not hasattr(model, "peft_config"):
        return lambda: None
    targets = {id(model): model}
    for module in model.modules():
        if isinstance(module, PreTrainedModel):
            targets[id(module)] = module
    try:
        head = model.get_output_embeddings()
        if isinstance(head, torch.nn.Module):
            targets[id(head)] = head
    except Exception:
        pass
    held = [m for m in targets.values() if "requires_grad_" not in vars(m)]
    for module in held:
        module.requires_grad_ = functools.partial(lambda m, *args, **kwargs: m, module)

    def restore():
        for module in held:
            vars(module).pop("requires_grad_", None)

    return restore


def _allow_moe_parameter_lora(async_module, model):
    # TRL refuses target_parameters for stock vLLM; the in-process server's load_lora handles MoE LoRA itself.
    original = getattr(async_module, "validate_lora_for_vllm_sync", None)
    peft_configs = getattr(model, "peft_config", None)
    if original is None or not isinstance(peft_configs, dict):
        return lambda: None

    @functools.wraps(original)
    def validate_lora_for_vllm_sync(peft_model):
        saved = {
            name: config.target_parameters
            for name, config in peft_configs.items()
            if getattr(config, "target_parameters", None)
        }
        for name in saved:
            peft_configs[name].target_parameters = None
        try:
            return original(peft_model)
        finally:
            for name, value in saved.items():
                peft_configs[name].target_parameters = value

    async_module.validate_lora_for_vllm_sync = validate_lora_for_vllm_sync

    def restore():
        async_module.validate_lora_for_vllm_sync = original

    return restore


def _check_async_grpo_adapter_servable(model):
    # Raise vLLM's refusals at construction, before the first weight sync.
    import os
    import tempfile

    # load_lora reads the "default" adapter; TRL syncs the active one, so other layouts are left to the sync.
    if set(getattr(model, "peft_config", None) or ()) != {"default"}:
        return
    with tempfile.TemporaryDirectory() as directory:
        # Older load_lora writes the adapter config only into a new directory.
        model.load_lora(os.path.join(directory, "adapter"), load_tensors = True)


_ASYNC_GRPO_PPO_LOSS = "per_token_loss = -torch.min(per_token_loss1, per_token_loss2)"
# Direct double-sided IS (SAO, arXiv 2607.07508 Eq. 3): tokens with a ratio outside the band get no gradient.
_ASYNC_GRPO_MASKED_LOSS = (
    "per_token_loss = torch.where("
    "(coef_1 > 1 - self.epsilon_low) & (coef_1 < 1 + self.epsilon_high), -per_token_loss1, 0.0)"
)
_ASYNC_GRPO_MASK_METRICS = (
    (
        "is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages < 0)",
        "is_low_clipped = coef_1 <= 1 - self.epsilon_low",
    ),
    (
        "is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (advantages > 0)",
        "is_high_clipped = coef_1 >= 1 + self.epsilon_high",
    ),
)


@functools.lru_cache(maxsize = None)
def _async_grpo_masked_compute_loss(compute_loss):
    source = textwrap.dedent(inspect.getsource(compute_loss))
    if source.count(_ASYNC_GRPO_PPO_LOSS) != 1:
        raise ValueError(
            "Unsloth: importance_sampling_mask = True could not find the PPO loss in "
            f"{compute_loss.__qualname__}, so it cannot be masked. Drop importance_sampling_mask for this trainer."
        )
    source = source.replace(_ASYNC_GRPO_PPO_LOSS, _ASYNC_GRPO_MASKED_LOSS)
    # The clip_ratio metrics then count masked tokens (either advantage sign) instead of PPO-clipped ones.
    for old, new in _ASYNC_GRPO_MASK_METRICS:
        source = source.replace(old, new)
    namespace = {}
    exec(
        compile(source, f"<unsloth masked {compute_loss.__qualname__}>", "exec"),
        compute_loss.__globals__,
        namespace,
    )
    return functools.wraps(compute_loss)(namespace[compute_loss.__name__])


# StableReinforce (Tinker) KL(sampler || policy), r = p / q: k1 = -log r, k3 = r - 1 - log r; deliberately not masked.
_ASYNC_GRPO_SAMPLER_KL = (
    "{i}_unsloth_kl_log_ratio = torch.clamp(torch.nan_to_num(log_probs - old_log_probs, nan = 0.0), min = -20.0, max = 20.0)\n"
    "{i}per_token_loss = per_token_loss + self._unsloth_sampler_kl_coef * ("
    "torch.expm1(_unsloth_kl_log_ratio) - _unsloth_kl_log_ratio "
    "if self._unsloth_sampler_kl_estimator == 'k3' else -_unsloth_kl_log_ratio)\n"
)


@functools.lru_cache(maxsize = None)
def _async_grpo_sampler_kl_compute_loss(compute_loss, masked = False):
    source = textwrap.dedent(inspect.getsource(compute_loss))
    if masked:
        if source.count(_ASYNC_GRPO_PPO_LOSS) != 1:
            raise ValueError(
                "Unsloth: importance_sampling_mask = True could not find the PPO loss in "
                f"{compute_loss.__qualname__}, so it cannot be masked. Drop importance_sampling_mask for this trainer."
            )
        source = source.replace(_ASYNC_GRPO_PPO_LOSS, _ASYNC_GRPO_MASKED_LOSS)
        for old, new in _ASYNC_GRPO_MASK_METRICS:
            source = source.replace(old, new)
    # TRL >= 1.16 reduces with `per_token_loss.sum()`, 1.13-1.15 with `(per_token_loss * completion_mask).sum()`.
    lines = source.splitlines(keepends = True)
    hits = [
        n
        for n, line in enumerate(lines)
        if line.lstrip().startswith(("loss = per_token_loss", "loss = (per_token_loss"))
    ]
    if len(hits) != 1 or "old_log_probs" not in source or "log_probs" not in source:
        raise ValueError(
            "Unsloth: unsloth_sampler_kl_coef could not find where "
            f"{compute_loss.__qualname__} reduces its per-token loss, so the sampler KL cannot be added."
        )
    line = lines[hits[0]]
    indent = line[: len(line) - len(line.lstrip())]
    lines.insert(hits[0], _ASYNC_GRPO_SAMPLER_KL.format(i = indent))
    namespace = {}
    exec(
        compile("".join(lines), f"<unsloth sampler kl {compute_loss.__qualname__}>", "exec"),
        compute_loss.__globals__,
        namespace,
    )
    return functools.wraps(compute_loss)(namespace[compute_loss.__name__])


# TOPR (arXiv 2503.14286 Eq. 6): weight 1 if A >= 0, else min(1, sequence pi_theta / pi_rollout).
_ASYNC_GRPO_TOPR = (
    "{i}with torch.no_grad():\n"
    "{i}    _unsloth_seq_log_ratio = torch.zeros("
    "int(segment_id.max()) + 1 if segment_id.numel() else 0,"
    " dtype = torch.promote_types(log_ratio.dtype, torch.float32), device = log_probs.device)"
    ".index_add_(0, segment_id, torch.nan_to_num(log_ratio.detach(), nan = 0.0).to("
    "torch.promote_types(log_ratio.dtype, torch.float32)))\n"
    "{i}    _unsloth_topr_weight = torch.where("
    "advantages >= 0, 1.0, torch.exp(_unsloth_seq_log_ratio.clamp(max = 0.0))[segment_id])\n"
    "{i}per_token_loss = -advantages * _unsloth_topr_weight.to(log_probs.dtype) * log_probs\n"
)


@functools.lru_cache(maxsize = None)
def _async_grpo_topr_compute_loss(compute_loss):
    source = textwrap.dedent(inspect.getsource(compute_loss))
    lines = source.splitlines(keepends = True)
    hits = [
        n for n, line in enumerate(lines) if line.lstrip().startswith("loss = per_token_loss.sum()")
    ]
    if len(hits) != 1 or not all(
        name in source for name in ("segment_id", "log_ratio", "advantages", "log_probs")
    ):
        raise ValueError(
            "Unsloth: unsloth_topr = True could not find where "
            f"{compute_loss.__qualname__} reduces its per-token loss (TRL >= 1.16), so TOPR cannot be applied."
        )
    line = lines[hits[0]]
    indent = line[: len(line) - len(line.lstrip())]
    lines.insert(hits[0], _ASYNC_GRPO_TOPR.format(i = indent))
    namespace = {}
    exec(
        compile("".join(lines), f"<unsloth topr {compute_loss.__qualname__}>", "exec"),
        compute_loss.__globals__,
        namespace,
    )
    return functools.wraps(compute_loss)(namespace[compute_loss.__name__])


def _async_grpo_trl_normalizes_by_window(get_batch_samples):
    """True when TRL's own get_batch_samples sums global_n_tokens over the window (TRL >= 1.20)."""
    if get_batch_samples is None:
        return False
    if hasattr(get_batch_samples, "_unsloth_trl_window_mean"):
        return get_batch_samples._unsloth_trl_window_mean
    try:
        return "global_n_tokens" in inspect.getsource(get_batch_samples)
    except (OSError, TypeError):
        return False


def _async_grpo_ga_window_tokens(batch_samples):
    # TRL divides each micro-batch by its own token count; the window mean weighs every token equally.
    if len(batch_samples) < 2:
        return batch_samples
    counts = []
    for batch in batch_samples:
        count = batch.get("global_n_tokens", None) if hasattr(batch, "get") else None
        if not torch.is_tensor(count) or count.numel() == 0:
            return batch_samples
        counts.append(count)
    mean = sum(float(count.reshape(-1)[0]) for count in counts) / len(counts)
    for batch, count in zip(batch_samples, counts):
        batch["global_n_tokens"] = torch.full_like(count, mean)
    return batch_samples


_ASYNC_DISTILL_MM_FAILED = []


def _async_distill_mm_fp32(a, b):
    if (
        not _ASYNC_DISTILL_MM_FAILED
        and a.is_cuda
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
    ):
        try:
            return torch.mm(a, b, out_dtype = torch.float32)
        except out_of_memory_errors():
            raise
        except RuntimeError as e:
            # The reason only: the exception's traceback would keep the failed call's tensors alive.
            _ASYNC_DISTILL_MM_FAILED.append(f"{type(e).__name__}: {e}")
            logger.info(
                f"Unsloth: bf16 -> fp32 lm_head matmul failed, using TRL's fp32 matmul: {e}"
            )
    return torch.mm(a.float(), b.float())


class _AsyncDistillHeadLogits(torch.autograd.Function):
    # Matches TRL's fp32 matmul up to summation order (bf16 products are exact); backward rounds grad to bf16.
    @staticmethod
    def forward(ctx, hidden, weight):
        ctx.save_for_backward(hidden, weight)
        return _async_distill_mm_fp32(hidden, weight.t())

    @staticmethod
    def backward(ctx, grad):
        hidden, weight = ctx.saved_tensors
        grad = grad.to(hidden.dtype)
        grad_hidden = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_hidden = _async_distill_mm_fp32(grad, weight).to(hidden.dtype)
        if ctx.needs_input_grad[1]:
            grad_weight = _async_distill_mm_fp32(grad.t(), hidden).to(weight.dtype)
        return grad_hidden, grad_weight


_ASYNC_DISTILL_MM_OUT_DTYPE = Version(torch.__version__) >= Version("2.8.0")


@functools.lru_cache(maxsize = None)
def _async_distill_bf16_fp32_gemm(device_index):
    # torch raises on bf16 -> fp32 gemm below sm80 and on ROCm.
    return torch.version.hip is None and torch.cuda.get_device_capability(device_index)[0] >= 8


def _async_distill_fast_head(hidden, weight):
    return (
        _ASYNC_DISTILL_MM_OUT_DTYPE
        and not _ASYNC_DISTILL_MM_FAILED
        and hidden.is_cuda
        and hidden.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and os.environ.get("UNSLOTH_ASYNC_DISTILL_FP32_HEAD", "0") != "1"
        and _async_distill_bf16_fp32_gemm(hidden.device.index)
    )


def _async_distill_autocast_available(device_type):
    available = getattr(getattr(torch.amp, "autocast_mode", None), "is_autocast_available", None)
    if available is None:
        return True
    try:
        return bool(available(device_type))
    except Exception:
        return False


# Read outside compile: torch < 2.12 Dynamo cannot trace torch._C._is_autocast_available.
_ASYNC_DISTILL_AUTOCAST_AVAILABLE = {
    device_type: _async_distill_autocast_available(device_type)
    for device_type in ("cpu", "cuda", "xpu", "mps", "hpu", "meta")
}


def _async_distill_autocast_off(device_type):
    # meta and other devices without autocast refuse an autocast context, even a disabled one.
    available = _ASYNC_DISTILL_AUTOCAST_AVAILABLE.get(device_type)
    if available is None:
        available = _async_distill_autocast_available(device_type)
    if not available:
        return contextlib.nullcontext()
    return torch.autocast(device_type = device_type, enabled = False)


def _async_distill_head_logits(hidden_chunk, lm_head_weight):
    if not _async_distill_fast_head(hidden_chunk, lm_head_weight):
        # Keep fp32 also under an enclosing autocast.
        with _async_distill_autocast_off(hidden_chunk.device.type):
            return hidden_chunk.float() @ lm_head_weight.float().t()
    with _async_distill_autocast_off(hidden_chunk.device.type):
        return _AsyncDistillHeadLogits.apply(hidden_chunk, lm_head_weight)


_ASYNC_DISTILL_FP32_HEAD = "logits = hidden_chunk.float() @ lm_head_weight.float().t()"


def _patch_async_distill_head_matmul(module):
    chunk = getattr(module, "_jsd_loss_chunk", None)
    if not callable(chunk) or getattr(chunk, "_unsloth_head_matmul", False):
        return
    source = textwrap.dedent(inspect.getsource(chunk))
    if source.count(_ASYNC_DISTILL_FP32_HEAD) != 1:
        logger.info(
            "Unsloth: TRL's AsyncDistillation _jsd_loss_chunk changed; kept its fp32 lm_head matmul."
        )
        return
    source = source.replace(
        _ASYNC_DISTILL_FP32_HEAD,
        "logits = _unsloth_async_distill_head_logits(hidden_chunk, lm_head_weight)",
    )
    space = chunk.__globals__
    space["_unsloth_async_distill_head_logits"] = _async_distill_head_logits
    namespace = {}
    exec(compile(source, f"<unsloth {chunk.__qualname__}>", "exec"), space, namespace)
    patched = functools.wraps(chunk)(namespace[chunk.__name__])
    patched._unsloth_head_matmul = True
    module._jsd_loss_chunk = patched


# TRL >= 1.19 multi-teacher: a rank with no teacher-scored token has bf16 stats, so all_reduce mixes dtypes.
_ASYNC_DISTILL_EMPTY_TEACHER_STATS = re.compile(
    r"local_per_teacher_stats = (hidden_valid|hidden_states)\.new_zeros\(3 \* num_teachers\)"
)
# `(sum) * 0.0` is NaN once an fp16 sum overflows; an empty slice's sum is 0 and stays connected.
_ASYNC_DISTILL_EMPTY_TEACHER_LOSS = (
    (
        "loss = (hidden_states.sum() + lm_head_weight.sum()) * 0.0",
        "loss = hidden_states[:0].sum() + lm_head_weight[:0].sum()",
    ),
    ("loss = loss + lm_head_bias.sum() * 0.0", "loss = loss + lm_head_bias[:0].sum()"),
)


def _patch_async_distill_teacher_stats(trainer_class):
    compute_loss = trainer_class.__dict__.get("_compute_loss", None)
    if not callable(compute_loss) or getattr(compute_loss, "_unsloth_teacher_stats_fp32", False):
        return
    source = textwrap.dedent(inspect.getsource(compute_loss))
    if len(_ASYNC_DISTILL_EMPTY_TEACHER_STATS.findall(source)) != 1 or "super()" in source:
        logger.info(
            "Unsloth: TRL's AsyncDistillation _compute_loss changed; kept its per-teacher stats."
        )
        return
    source = _ASYNC_DISTILL_EMPTY_TEACHER_STATS.sub(
        r"local_per_teacher_stats = \1.new_zeros(3 * num_teachers, dtype = torch.float32)", source
    )
    for old, new in _ASYNC_DISTILL_EMPTY_TEACHER_LOSS:
        if source.count(old) == 1:
            source = source.replace(old, new)
    namespace = {}
    exec(
        compile(source, f"<unsloth {compute_loss.__qualname__}>", "exec"),
        compute_loss.__globals__,
        namespace,
    )
    patched = functools.wraps(compute_loss)(namespace[compute_loss.__name__])
    patched._unsloth_teacher_stats_fp32 = True
    trainer_class._compute_loss = patched


def _warn_async_distill_zero_loss(args):
    # beta = 1 keeps only the sampled token; renormalized without the tail bucket, divergence and grad are 0.
    if getattr(args, "beta", None) == 1.0 and not getattr(args, "add_tail_bucket", True):
        logger.warning(
            "Unsloth: AsyncDistillationConfig(beta = 1.0, add_tail_bucket = False) trains nothing: reverse KL "
            "scores only the sampled token, and one renormalized token has divergence 0. Set "
            "add_tail_bucket = True, or use beta < 1."
        )


def _import_trl_async_grpo_module():
    # TRL >= 1.18 has the stable module (experimental is a subclassing shim); 1.13-1.17 only experimental.
    errors = []
    for package, name in (
        ("trl.trainer", "trl.trainer.async_grpo_trainer"),
        ("trl.experimental.async_grpo", "trl.experimental.async_grpo.async_grpo_trainer"),
    ):
        try:
            if importlib.util.find_spec(package) is None or importlib.util.find_spec(name) is None:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                module = importlib.import_module(name)
        except Exception as e:
            errors.append(f"{name}: {e}")
            continue
        if hasattr(module, "AsyncGRPOTrainer"):
            return module
    if errors:
        logger.info(f"Unsloth: Could not import TRL's async GRPO trainer: {'; '.join(errors)}")
    return None


def patch_trl_async_grpo():
    async_module = _import_trl_async_grpo_module()
    if async_module is None:
        return
    heads = [
        (name, flag)
        for name, flag in (("add_fused_lm_head", "fused_lm_head"), ("patch_chunked_lm_head", None))
        if hasattr(async_module, name)
    ]
    if not heads or not all(
        hasattr(async_module, x) for x in ("create_model_from_path", "AsyncGRPOTrainer")
    ):
        return
    if getattr(getattr(async_module, heads[0][0]), "_unsloth_async_grpo_patched", False):
        return

    original_create = async_module.create_model_from_path

    @functools.wraps(original_create)
    def create_model_from_path(model_id, *args, **kwargs):
        if isinstance(model_id, torch.nn.Module):
            return model_id
        return original_create(model_id, *args, **kwargs)

    async_module.create_model_from_path = create_model_from_path
    if callable(getattr(async_module, "patch_tree_ops", None)):
        # TRL >= 1.20 renamed patch_tree_recurrent to patch_tree_ops (same arguments).
        async_module.patch_tree_ops = _unsloth_patch_tree_recurrent(async_module.patch_tree_ops)
    elif callable(getattr(async_module, "patch_tree_recurrent", None)):
        async_module.patch_tree_recurrent = _unsloth_patch_tree_recurrent(
            async_module.patch_tree_recurrent
        )
    elif callable(getattr(async_module, "patch_tree_gdn", None)):
        async_module.patch_tree_gdn = _unsloth_patch_tree_gdn(async_module.patch_tree_gdn)
    for module_name, function_name, unsloth_loaded_ok in _ASYNC_GRPO_TRL_TREE_ROUTERS:
        try:
            kernel_module = importlib.import_module(module_name)
        except Exception:
            continue
        router = getattr(kernel_module, function_name, None)
        if callable(router) and not getattr(router, "_unsloth_tree_routed", False):
            setattr(
                kernel_module,
                function_name,
                _async_grpo_mark_tree_routed(router, unsloth_loaded_ok),
            )
    tree_attention = getattr(async_module, "TREE_ATTENTION", None)
    for name, flag in heads:
        setattr(
            async_module,
            name,
            _unsloth_async_grpo_lm_head(getattr(async_module, name), flag, tree_attention),
        )

    save_lora_adapter = getattr(async_module, "save_lora_adapter", None)
    if callable(save_lora_adapter) and not getattr(
        save_lora_adapter, "_unsloth_tensor_sync", False
    ):
        async_module.save_lora_adapter = _async_grpo_tensor_save(save_lora_adapter)

    trainer_class = async_module.AsyncGRPOTrainer
    from ._rl_scoring_length import wrap_rl_scoring_overlength

    wrap_rl_scoring_overlength(trainer_class, "async_grpo_trainer")
    original_sync = getattr(trainer_class, "_sync_weight_lora", None)
    if callable(original_sync) and not getattr(original_sync, "_unsloth_tensor_sync", False):
        trainer_class._sync_weight_lora = _async_grpo_tensor_sync_scope(original_sync)
    original_init = trainer_class.__init__
    original_train = method_to_wrap(trainer_class, "train")

    @functools.wraps(original_init)
    def __init__(
        self,
        model,
        *args,
        importance_sampling_mask = False,
        unsloth_sampler_kl_coef = 0.0,
        unsloth_sampler_kl_estimator = "k1",
        unsloth_topr = False,
        unsloth_ga_token_mean = True,
        **kwargs,
    ):
        from ._routing_replay import warn_routing_replay_inert

        warn_routing_replay_inert("AsyncGRPOTrainer")
        sampler_kl_coef = float(unsloth_sampler_kl_coef or 0.0)
        if not (0.0 <= sampler_kl_coef < float("inf")):
            raise ValueError(
                f"Unsloth: unsloth_sampler_kl_coef must be a finite float >= 0, not {unsloth_sampler_kl_coef!r}."
            )
        if unsloth_sampler_kl_estimator not in ("k1", "k3"):
            raise ValueError(
                f"Unsloth: unsloth_sampler_kl_estimator must be 'k1' or 'k3', not {unsloth_sampler_kl_estimator!r}."
            )
        if importance_sampling_mask and not unsloth_topr:
            # Score centering (TRL >= 1.18) skips the clipped PPO branch, so the mask would be ignored.
            mask_config = args[1] if len(args) >= 2 else kwargs.get("args")
            if getattr(
                mask_config if mask_config is not None else async_module.AsyncGRPOConfig,
                "score_centering",
                False,
            ):
                raise ValueError(
                    "Unsloth: importance_sampling_mask = True masks the clipped PPO loss, which AsyncGRPO does "
                    "not use under score centering; set score_centering = False in AsyncGRPOConfig."
                )
        if unsloth_topr:
            if importance_sampling_mask or sampler_kl_coef != 0.0:
                raise ValueError(
                    "Unsloth: unsloth_topr = True replaces the policy loss, so it cannot be combined with "
                    "importance_sampling_mask or unsloth_sampler_kl_coef."
                )
            topr_config = args[1] if len(args) >= 2 else kwargs.get("args")
            if topr_config is None or getattr(topr_config, "score_centering", False):
                raise ValueError(
                    "Unsloth: unsloth_topr = True replaces the policy loss; set score_centering = False in "
                    "AsyncGRPOConfig so the forward does not compute the unused centering terms."
                )
            masked_loss = _async_grpo_topr_compute_loss(type(self).compute_loss)
        elif sampler_kl_coef != 0.0:
            masked_loss = _async_grpo_sampler_kl_compute_loss(
                type(self).compute_loss, bool(importance_sampling_mask)
            )
        else:
            masked_loss = (
                _async_grpo_masked_compute_loss(type(self).compute_loss)
                if importance_sampling_mask
                else None
            )
        config = args[1] if len(args) >= 2 else kwargs.get("args")
        if not isinstance(model, str) and config is None:
            name = getattr(getattr(model, "config", None), "_name_or_path", "") or "model"
            config = async_module.AsyncGRPOConfig(f"{name.split('/')[-1]}-AsyncGRPO")
            if len(args) >= 2:
                args = (args[0], config, *args[2:])
            else:
                kwargs["args"] = config
        server = added_eos = None
        if _async_grpo_uses_fast_inference(model, config, kwargs):
            train_dataset = args[2] if len(args) >= 3 else kwargs.get("train_dataset")
            _check_async_grpo_fast_inference(async_module, model, train_dataset, config)
            _check_async_grpo_adapter_servable(model)
            processing_class = args[3] if len(args) >= 4 else kwargs.get("processing_class")
            saved_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
            added_eos = _async_grpo_end_of_turn_stop(
                async_module, model, train_dataset, processing_class
            )
            server = _start_async_grpo_vllm_server(model)
            _ASYNC_GRPO_SERVER_URLS.add(server.url)
            # TRL 1.14-1.17 `max_inflight_tasks`; 1.18 `max_concurrent_rollouts` (sized by TRL).
            inflight = getattr(config, "max_inflight_tasks", None)
            saved_config = (config.vllm_server_base_url, inflight)
            config.vllm_server_base_url = server.url
            if inflight is not None and inflight < 0:
                # TRL's default counts rows, not rollouts, so token-budget packing would leave the engine nearly idle.
                config.max_inflight_tasks = server.max_num_seqs
        # Match by name: native FSDP2 replaces every parameter with a new DTensor one inside Trainer.__init__.
        trainable = (
            {name for name, p in model.named_parameters() if p.requires_grad}
            if isinstance(model, torch.nn.Module) and hasattr(model, "peft_config")
            else None
        )
        is_module = isinstance(model, torch.nn.Module)
        restore_text_config = _align_vlm_text_config(model) if is_module else (lambda: None)
        restore_requires_grad = _hold_peft_requires_grad(model) if is_module else (lambda: None)
        restore_validate = (
            _allow_moe_parameter_lora(async_module, model) if server is not None else (lambda: None)
        )
        try:
            try:
                original_init(self, model, *args, **kwargs)
            finally:
                if server is not None:
                    # TRL read the URL during init; a reused config must not point at this trainer's server.
                    config.vllm_server_base_url = saved_config[0]
                restore_validate()
                restore_requires_grad()
                restore_text_config()
            if trainable is not None:
                for name, p in model.named_parameters():
                    if p.requires_grad and name not in trainable:
                        p.requires_grad_(False)
            if server is None and is_module:
                _async_grpo_gguf_merged_sync(self, model)
            if server is not None:
                if not getattr(self, "_lora_sync", False):
                    raise ValueError(
                        "Unsloth: with fast_inference=True, vLLM and the trainer share the base weights, so "
                        "AsyncGRPOTrainer can only sync a plain LoRA adapter. Drop modules_to_save, DoRA and "
                        "bias training, or load with fast_inference=False and run a separate vLLM server."
                    )
        except BaseException:
            if server is not None:
                if added_eos is not None:
                    model.generation_config.eos_token_id = saved_eos
                server.stop()
                if saved_config[1] is not None:
                    config.max_inflight_tasks = saved_config[1]
            raise
        if server is not None:
            server.stop_token_ids = _async_grpo_stop_token_ids(self)
            if added_eos is not None and not server.stop_token_ids:
                # TRL 1.14 would neither mask nor count the added id: keep the checkpoint's EOS set.
                model.generation_config.eos_token_id = saved_eos
            self._unsloth_vllm_server = server
            weakref.finalize(self, server.stop)
        self._unsloth_sampler_kl_coef = sampler_kl_coef
        self._unsloth_sampler_kl_estimator = unsloth_sampler_kl_estimator
        # False keeps TRL's per micro-batch token mean.
        self._unsloth_ga_token_mean = bool(unsloth_ga_token_mean)
        if masked_loss is not None:
            self.compute_loss = types.MethodType(masked_loss, self)

    trainer_class.__init__ = __init__
    own_get_batch_samples = trainer_class.__dict__.get("get_batch_samples", None)
    # TRL >= 1.20 normalizes by the window's trained tokens itself.
    trl_window_mean = _async_grpo_trl_normalizes_by_window(own_get_batch_samples)

    def get_batch_samples(self, *args, **kwargs):
        if own_get_batch_samples is not None:
            batch_samples, num_items_in_batch = own_get_batch_samples(self, *args, **kwargs)
        else:
            batch_samples, num_items_in_batch = super(trainer_class, self).get_batch_samples(
                *args, **kwargs
            )
        if getattr(self, "_unsloth_ga_token_mean", False) and not trl_window_mean:
            batch_samples = _async_grpo_ga_window_tokens(batch_samples)
        return batch_samples, num_items_in_batch

    get_batch_samples._unsloth_trl_window_mean = trl_window_mean
    trainer_class.get_batch_samples = get_batch_samples
    if original_train is not None:

        @functools.wraps(original_train)
        def train(self, *args, **kwargs):
            # Reset a stray compile cache, and exit inference mode if for_inference() was called before train().
            model = getattr(self, "model", None)
            was_training = getattr(model, "training", None)
            use_gc = getattr(model, "_unsloth_gradient_checkpointing", None)
            if not hasattr(model, "_unsloth_gradient_checkpointing"):
                use_gc = getattr(getattr(self, "args", None), "gradient_checkpointing", True)
            self._unsloth_run_checkpointing = use_gc
            try:
                from ._utils import _unsloth_reset_stray_compile_cache
                _unsloth_reset_stray_compile_cache(self)
            except Exception:
                pass
            try:
                if hasattr(model, "for_training"):
                    model.for_training(use_gradient_checkpointing = use_gc)
                return original_train(self, *args, **kwargs)
            finally:
                try:
                    server = getattr(self, "_unsloth_vllm_server", None)
                    if server is not None:
                        # The rollout process is gone; drop the requests it left in flight.
                        server.abort_all()
                finally:
                    if was_training is False and getattr(self, "_unsloth_tensor_parallel", False):
                        model.eval()
                    elif was_training is False and hasattr(model, "for_inference"):
                        model.for_inference()

        trainer_class.train = train
    try:
        from ._async_grpo_resume import patch_async_grpo_resume
        patch_async_grpo_resume(trainer_class)
    except Exception as e:
        logger.info(f"Unsloth: Could not patch the AsyncGRPOTrainer resume cursor: {e}")
    try:
        # Every rollout comes from vLLM, so score the LoRA term in its rounding order.
        _wrap_grpo_vllm_lora_rounding(trainer_class, always = True)
    except Exception as e:
        logger.info(f"Unsloth: Could not wrap the vLLM LoRA rounding for AsyncGRPOTrainer: {e}")

    if hasattr(async_module, "AsyncRolloutWorker"):

        class AsyncRolloutWorker(async_module.AsyncRolloutWorker):
            # Its arguments are pickled into a spawned process, which only needs the tokenizer to tokenize.
            def __init__(self, *args, **kwargs):
                if "processing_class" in kwargs:
                    processing_class = _without_instance_bound_methods(kwargs["processing_class"])
                    # That process imports TRL without Unsloth, so it matches chat templates by exact string.
                    try:
                        from ._trl_tool_templates import (
                            with_response_parser,
                            with_trl_known_chat_template,
                        )
                        processing_class = with_trl_known_chat_template(processing_class)
                        processing_class = with_response_parser(
                            processing_class,
                            bool(kwargs.get("tools") or kwargs.get("environment_factory")),
                        )
                    except Exception as e:
                        logger.info(
                            f"Unsloth: Could not map the chat template for the rollout process: {e}"
                        )
                    kwargs["processing_class"] = processing_class
                args, kwargs = _pin_async_grpo_server_url(args, kwargs)
                super().__init__(*args, **kwargs)
                # The spawned process grades environment rewards serially; Unsloth's entry point grades them concurrently.
                try:
                    from ._async_grpo_rollout import load_rollout_module
                    load_rollout_module().install(self, async_module)
                except Exception as e:
                    logger.info(
                        f"Unsloth: Could not patch the AsyncGRPO rollout process entry: {e}"
                    )

        async_module.AsyncRolloutWorker = AsyncRolloutWorker
    return


_ASYNC_DISTILL_PACKED_POSITIONS = contextvars.ContextVar(
    "_ASYNC_DISTILL_PACKED_POSITIONS", default = None
)


def _async_distill_vlm_packing(trainer, model):
    # Multimodal-RoPE backbones keep packed sequences apart only given [4, B, T] ids.
    if not getattr(trainer, "_is_vlm", False) or not callable(
        getattr(type(trainer), "_compute_loss", None)
    ):
        return
    causal_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = (
        getattr(causal_lm, "model", None)
        if Version(importlib_version("transformers")) < Version("5.0.0")
        else getattr(causal_lm, "base_model", None)
    )
    if not isinstance(backbone, torch.nn.Module):
        return
    if getattr(backbone, "_unsloth_async_distill_packed", None) is not None:
        trainer._unsloth_packed_positions = backbone._unsloth_async_distill_packed
        return
    try:
        transform = next(
            (t for t in (None, _text_prepended_position_ids) if _packing_honored(backbone, t)),
            False,
        )
    except Exception as error:
        unchecked = (
            f"Unsloth: AsyncDistillationTrainer packs several sequences into one row, and checking that "
            f"`{type(backbone).__name__}` keeps them apart failed ({type(error).__name__}: {error})."
        )
        if os.environ.get("UNSLOTH_PACK_UNCHECKED_ROWS", "0") != "1":
            raise ValueError(
                f"{unchecked} UNSLOTH_PACK_UNCHECKED_ROWS=1 trains on them unchecked."
            ) from error
        logger.warning(unchecked)
        return
    if transform is False:
        raise ValueError(
            "Unsloth: AsyncDistillationTrainer packs several sequences into one row, separated only by "
            f"position_ids resets, and `{type(backbone).__name__}` lets them attend to each other."
        )
    if transform is None:
        return
    forward = backbone.forward

    @functools.wraps(forward)
    def packed_forward(*args, **kwargs):
        transform = _ASYNC_DISTILL_PACKED_POSITIONS.get()
        if transform is not None and kwargs.get("attention_mask") is None:
            kwargs["position_ids"] = transform(kwargs.get("position_ids"))
        return forward(*args, **kwargs)

    backbone.forward = packed_forward
    backbone._unsloth_async_distill_packed = transform
    trainer._unsloth_packed_positions = transform


def patch_trl_async_distillation():
    # TRL >= 1.19 unfreezes a VLM student's text model and lm_head, which breaks LoRA runs and 4-bit bases.
    name = "trl.experimental.async_distillation.async_distillation_trainer"
    try:
        if (
            importlib.util.find_spec("trl.experimental") is None
            or importlib.util.find_spec("trl.experimental.async_distillation") is None
        ):
            return
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            module = importlib.import_module(name)
    except Exception as e:
        logger.info(f"Unsloth: Could not import {name}: {e}")
        return
    try:
        from ._async_distill_fused_jsd import patch_async_distill_fused_jsd
        patch_async_distill_fused_jsd(module, logger.info)
    except Exception as e:
        logger.info(f"Unsloth: Could not fuse AsyncDistillation's JSD loss: {e}")
    try:
        _patch_async_distill_head_matmul(module)
    except Exception as e:
        logger.info(f"Unsloth: Could not patch AsyncDistillation's lm_head matmul: {e}")
    trainer_class = getattr(module, "AsyncDistillationTrainer", None)
    if trainer_class is None:
        return
    from ._rl_scoring_length import wrap_rl_scoring_overlength

    wrap_rl_scoring_overlength(trainer_class, "async_distillation_trainer")
    try:
        _patch_async_distill_teacher_stats(trainer_class)
    except Exception as e:
        logger.info(f"Unsloth: Could not patch AsyncDistillation's per-teacher stats: {e}")
    original_init = trainer_class.__init__
    if getattr(original_init, "_unsloth_peft_trainability", False):
        return

    def _frozen_requires_grad(module, skipped):
        def requires_grad_(requires_grad = True):
            if requires_grad:
                skipped.add(type(module).__name__)
            return module

        return requires_grad_

    def _init_keeping_peft_trainability(self, model, *args, **kwargs):
        if not (isinstance(model, torch.nn.Module) and hasattr(model, "peft_config")):
            return original_init(self, model, *args, **kwargs)
        snapshot = [(p, p.requires_grad) for p in model.parameters()]
        skipped = set()
        modules = list(model.modules())
        for submodule in modules:
            submodule.__dict__["requires_grad_"] = _frozen_requires_grad(submodule, skipped)
        try:
            original_init(self, model, *args, **kwargs)
        finally:
            for submodule in modules:
                submodule.__dict__.pop("requires_grad_", None)
            refrozen = 0
            for p, requires_grad in snapshot:
                if p.requires_grad != requires_grad:
                    refrozen += 1
                    p.requires_grad_(requires_grad)
        if skipped or refrozen:
            logger.warning_once(
                "Unsloth: AsyncDistillationTrainer unfreezes the VLM text model and lm_head; kept them frozen so only "
                f"the PEFT adapters train (skipped requires_grad_ on {', '.join(sorted(skipped)) or 'none'}, "
                f"restored {refrozen} tensors)."
            )

    @functools.wraps(original_init)
    def __init__(
        self,
        model,
        *args,
        unsloth_ga_token_mean = True,
        **kwargs,
    ):
        is_module = isinstance(model, torch.nn.Module)
        # TRL finds a VLM's text model by config identity; Unsloth's loaders keep a copy per level.
        restore_text_config = _align_vlm_text_config(model) if is_module else (lambda: None)
        try:
            _init_keeping_peft_trainability(self, model, *args, **kwargs)
        finally:
            restore_text_config()
        self._unsloth_ga_token_mean = bool(unsloth_ga_token_mean)
        _warn_async_distill_zero_loss(getattr(self, "args", None))
        if is_module:
            student = getattr(self, "model", None)
            student = student if isinstance(student, torch.nn.Module) else model
            _async_grpo_gguf_merged_sync(self, student, "AsyncDistillationTrainer")
            _async_distill_vlm_packing(self, student)

    __init__._unsloth_peft_trainability = True
    trainer_class.__init__ = __init__
    original_compute_loss = getattr(trainer_class, "_compute_loss", None)
    if callable(original_compute_loss):

        @functools.wraps(original_compute_loss)
        def _compute_loss(self, *args, **kwargs):
            transform = getattr(self, "_unsloth_packed_positions", None)
            token = _ASYNC_DISTILL_PACKED_POSITIONS.set(transform)
            try:
                return original_compute_loss(self, *args, **kwargs)
            finally:
                _ASYNC_DISTILL_PACKED_POSITIONS.reset(token)

        trainer_class._compute_loss = _compute_loss
    own_get_batch_samples = trainer_class.__dict__.get("get_batch_samples", None)
    trl_window_mean = _async_grpo_trl_normalizes_by_window(own_get_batch_samples)

    def get_batch_samples(self, *args, **kwargs):
        # TRL <= 1.19 divides each micro-batch by its own token count.
        if own_get_batch_samples is not None:
            batch_samples, num_items_in_batch = own_get_batch_samples(self, *args, **kwargs)
        else:
            batch_samples, num_items_in_batch = super(trainer_class, self).get_batch_samples(
                *args, **kwargs
            )
        if getattr(self, "_unsloth_ga_token_mean", False) and not trl_window_mean:
            batch_samples = _async_grpo_ga_window_tokens(batch_samples)
        return batch_samples, num_items_in_batch

    get_batch_samples._unsloth_trl_window_mean = trl_window_mean
    trainer_class.get_batch_samples = get_batch_samples


def PatchFastRL(
    algorithm = None,
    FastLanguageModel = None,
    trainers_when_asked = False,
):
    if FastLanguageModel is not None:
        PatchRL(FastLanguageModel)
    # Under UNSLOTH_ALLOW_CPU=1, inspect.getsource drift detectors must see the pristine TRL classes.
    if os.environ.get("UNSLOTH_ALLOW_CPU", "0") == "1":
        return
    # Must run before patch_trl_rl_trainers: trl modules imported after the sys.modules walk keep the old binding.
    patch_trl_disable_gradient_checkpointing()
    from ._neftune import patch_trl_use_adapter

    patch_trl_use_adapter()
    try:
        import trl.trainer.utils  # noqa: F401
        from ..import_fixes import fix_trl_fused_lm_head_backbone
        fix_trl_fused_lm_head_backbone()
    except Exception as e:
        logger.info(f"Unsloth: Could not patch trl add_fused_lm_head's backbone lookup: {e}")
    from ..import_fixes import fix_transformers_trainer_removed_attributes

    fix_transformers_trainer_removed_attributes()
    try:
        patch_trl_fused_lm_head_devices()
    except Exception as e:
        logger.info(f"Unsloth: Could not patch trl add_fused_lm_head for split models: {e}")
    try:
        patch_trl_fused_lm_head_kernel()
    except Exception as e:
        logger.info(f"Unsloth: Could not route trl's fused lm_head to unsloth_zoo's kernel: {e}")
    # Also before patch_trl_rl_trainers, so the generated trainers import the wrapped helpers.
    try:
        from ._trl_tool_templates import patch_trl_tool_chat_templates
        patch_trl_tool_chat_templates()
    except Exception as e:
        logger.info(f"Unsloth: Could not patch TRL tool-call chat template matching: {e}")
    patch_trl_rl_trainers(when_asked = trainers_when_asked)
    patch_trl_openenv()
    patch_trl_vllm_generation()
    try:
        patch_trl_async_grpo()
    except Exception as e:
        logger.info(f"Unsloth: Could not patch TRL's AsyncGRPOTrainer: {e}")
    try:
        patch_trl_async_distillation()
    except Exception as e:
        logger.info(f"Unsloth: Could not patch TRL's AsyncDistillationTrainer: {e}")
    if type(algorithm) is str and algorithm.islower():
        PatchRLStatistics(algorithm)
