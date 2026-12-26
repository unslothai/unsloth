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

from .._lora_init_seed import seed_default_lora_init
import torch
from transformers import (
    BitsAndBytesConfig,
    AutoProcessor,
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSpeechSeq2Seq,
)

try:
    from transformers import AutoModelForImageTextToText
    AutoModelForVision2Seq = AutoModelForImageTextToText
except:
    from transformers import AutoModelForVision2Seq


def _apply_user_rope_scaling(config, rope_scaling):
    """Put the caller's rope_scaling (e.g. YaRN) on the text config before the model is built.
    Returns the dict applied (flat), or None for a per-layer-type layout."""
    from ..import_fixes import assign_rope_scaling
    from ._rope_scaling import _caller_rope_parameters

    target = config.get_text_config() if hasattr(config, "get_text_config") else config
    applied, per_layer_type = _caller_rope_parameters(target, rope_scaling)
    if per_layer_type:
        target.rope_parameters = applied
        return None
    assign_rope_scaling(target, applied)
    return dict(applied)


def _vllm_rope_scaling(
    rope_scaling,
    load_vllm_takes_it,
    is_vlm = False,
):
    """The caller's RoPE override for load_vllm (flat dicts on text models only)."""
    from .llama import _rope_scaling_as_dict

    scaling = _rope_scaling_as_dict(rope_scaling)
    reason = None
    if not load_vllm_takes_it:
        reason = "this unsloth_zoo's load_vllm has no rope_scaling argument; upgrade unsloth_zoo"
    elif scaling and all(isinstance(v, dict) for v in scaling.values()):
        reason = "one RoPE setting per layer type"
    elif is_vlm:
        # vLLM applies hf_overrides to the top-level config, not the text config a VLM reads RoPE from.
        reason = "vLLM would apply it to the vision-language config, not its text model"
    if reason is not None:
        raise NotImplementedError(
            f"Unsloth: fast_inference = True cannot pass this rope_scaling to vLLM ({reason}), "
            "so generation would not match training. Load with fast_inference = False."
        )
    return dict(scaling)


def _embeddings_or_none(model, getter):
    """Call `model.<getter>()`, or None when the model cannot answer.

    `hasattr` is not the question: transformers 5 defines the method on every
    PreTrainedModel with a base impl that raises, so a composite checkpoint
    passes the hasattr check and then raises. Ask by calling.
    """
    fn = getattr(model, getter, None)
    if fn is None:
        return None
    try:
        return fn()
    except Exception:
        return None


def _multimodal_auto_classes():
    """Auto classes whose models need a processor rather than a tokenizer.

    Processor SELECTION only, never `is_vlm`: `is_vlm` also arms the
    image-processor repair path, and a Whisper processor legitimately has no
    `image_processor`, so widening `is_vlm` made loading Whisper try to build an
    image processor for an audio model.
    """
    import transformers

    # Looked up: which names exist varies (5.5.0 dropped AutoModelForVision2Seq).
    classes = [AutoModelForVision2Seq]
    # AutoModelForSpeechSeq2Seq is deliberately absent: it would move Granite Speech in
    # _is_text_seq2seq_config on transformers 4.57; from_pretrained adds its processor itself.
    for name in (
        "AutoModelForImageTextToText",
        "AutoModelForTextToWaveform",
        "AutoModelForMultimodalLM",
    ):
        extra = getattr(transformers, name, None)
        if extra is not None and extra not in classes:
            classes.append(extra)
    return classes


def _audio_lm_class(
    auto_model,
    config,
    trust_remote_code = None,
    **hub_kwargs,
):
    """The full audio model a causal / seq2seq LM auto class builds for `config`, else None.
    AudioFlamingo3 and MusicFlamingo register only there, yet need the processor like any audio model."""
    import transformers

    lm_classes = (
        getattr(transformers, "AutoModelForCausalLM", None),
        getattr(transformers, "AutoModelForSeq2SeqLM", None),
    )
    if auto_model is None or auto_model not in lm_classes:
        return None
    if _config_get(config, "audio_config", None) is None:
        return None
    model_class = resolve_model_class(
        auto_model, config, trust_remote_code = trust_remote_code, **hub_kwargs
    )
    if model_class is None or getattr(model_class, "config_class", None) is not type(config):
        return None
    return model_class


def _is_text_seq2seq_config(config):
    """T5 / BART / Marian: Seq2SeqLM-mapped, no multimodal class or sub-config (Voxtral, T5Gemma2 are Seq2SeqLM too)."""
    import transformers

    if config is None or any(
        hasattr(config, key)
        for key in ("vision_config", "audio_config", "text_config", "encoder_config")
    ):
        return False

    def mapped(auto_class):
        try:
            return auto_class is not None and type(config) in auto_class._model_mapping
        except Exception:
            return False

    if not mapped(getattr(transformers, "AutoModelForSeq2SeqLM", None)):
        return False
    return not any(mapped(auto_class) for auto_class in _multimodal_auto_classes())


_AUDIO_AUTO_CLASS_NAMES = (
    "AutoModelForSpeechSeq2Seq",
    "AutoModelForCTC",
    "AutoModelForTDT",
    "AutoModelForAudioClassification",
    "AutoModelForAudioFrameClassification",
    "AutoModelForAudioXVector",
    "AutoModelForTextToSpectrogram",
    "AutoModelForTextToWaveform",
)


def _config_maps_audio_auto_class(config):
    import transformers
    for name in _AUDIO_AUTO_CLASS_NAMES:
        try:
            if type(config) in getattr(transformers, name)._model_mapping:
                return True
        except Exception:
            continue
    return False


def _is_bare_feature_extractor(processor):
    try:
        from transformers.feature_extraction_utils import FeatureExtractionMixin
    except Exception:
        return False
    return isinstance(processor, FeatureExtractionMixin)


def _keep_classifier_padding_side(model, tokenizer, tokenizer_name, **hub_kwargs):
    """Left padding is for generate(). A BERT classifier reads the first token and counts positions from the left, so
    a model that cannot generate keeps the side its tokenizer was published with, in training and in what is saved."""
    from ..save import _never_generates

    if _is_bare_feature_extractor(tokenizer) or not _never_generates(model):
        return
    from .sentence_transformer import _checkpoint_padding_side

    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    side = _checkpoint_padding_side(text_tokenizer, tokenizer_name, **hub_kwargs)
    if side in ("left", "right"):
        tokenizer.padding_side = text_tokenizer.padding_side = side
        text_tokenizer._unsloth_keep_padding_side = True


def _set_padding_side(tokenizer, side):
    if not getattr(getattr(tokenizer, "tokenizer", tokenizer), "_unsloth_keep_padding_side", False):
        tokenizer.padding_side = side


def _generation_padding_side(config):
    # BART / Marian encoder positions are absolute, so left padding would shift every real token.
    # Any encoder-decoder (Whisper, SeamlessM4T): left-padded labels put pads before the decoder's target.
    if getattr(config, "is_encoder_decoder", False):
        return "right"
    return "right" if _is_text_seq2seq_config(config) else "left"


from ..kernels import (
    post_patch_loss_function,
)
from ..kernels.bnb_override import install_bnb_nf4_override as _install_bnb_nf4_override
from ..kernels.rocm_patch_conv import install_patch_conv_matmul
from ..kernels.rope_embedding import register_split_model
from ._compute_device import compute_device
from ._cache_kwarg import get_cache_kwarg
from ..utils.per_layer_config import kv_heads_and_head_dim
from .nf4_embedding import quantize_frozen_embeddings_nf4, is_nf4_embedding
from ._lora_scale_warning import warn_low_rank_lora_alpha
from ._utils import (
    __version__,
    importlib_version,
    _offload_embedding_for_room,
    _prepare_model_for_qat,
    load_layers_to_host,
    resolve_model_class,
    resolve_remote_code_model_class,
    attention_class_for_load,
    _REMOTE_CLASS_HUB_OPTIONS,
    resolve_attention_implementation,
    requests_flex_attention,
    _EXPLICIT_FLEX_ATTR,
    _is_sdpa_excluded,
    _config_prefers_flex_attention,
    _config_set,
    _iter_attention_configs,
    _text_attention_configs,
    _get_text_only_config,
    _is_family_text_decoder,
    _config_get,
    _is_flash_attention_requested,
    _apply_text_only_key_mapping,
    _get_remote_composite_text_only,
    _merge_key_mapping,
    _rebase_user_quantization_config,
    _drop_text_only_key_mapping,
    _trusted_remote_code_commit,
    _cast_text_only_prequantized_params,
    _select_moe_detection_targets,
    set_task_config_attr,
    _unsloth_freeze_norm_running_stats,
    arm_gradient_checkpointing,
    resolve_training_gradient_checkpointing,
    set_module_gradient_checkpointing,
    switch_training_mode,
    _is_seq2seq_lm_config,
    _set_generate_param,
)
from ._utils import *
from ._utils import _ignore_block_swap_params_for_ddp
from .._gc_kwargs import _gc_keep_layers_env
from ._utils import generation_checkpointing_mode
from ._utils import eval_generate_state, restore_eval_generate_state
from ._generation_blas import with_generation_blas
from ._decode_promote import generate_with_decode_promote, demote_for_training
from ._frozen_prefix import install_frozen_prefix_skip
from .float8_training import (
    enable_fp8_lora,
    fp8_lora_attached,
    reattach_fp8_lora_on_train,
    fp8_checkpoint_before_peft,
    restore_fp8_lora_for_inference,
)
from ._utils import _tensor_parallel_for_inference, _tensor_parallel_for_training
from ._uma_safetensors import is_integrated_unified_memory_gpu
from ._lora_fold_generate import lora_fold_generate as _lora_fold_generate
from ._utils import estimate_training_reserve_bytes as _zoo_reserve_estimate
from ._remote_code_buffers import restore_remote_code_non_persistent_buffers
from ._custom_dtype import cast_mixed_linear_inputs, resolve_dtype, trusted_custom_dtype
from ._mamba_lora import patch_mamba_fused_lora
from .remote_code_shims import apply_remote_code_shims
from .grouped_linear_lora import register_grouped_linear_lora
from . import (
    _decode_graphs,
    _generic_decode_graphs,
    _flex_decode,
    _decode_row_compaction,
    _prompt_compile,
)
from .inkling2 import inkling2_owns_modelopt_quantization
from .inkling2_default_load import inkling2_nf4_experts_only
from .inkling2_packed import convert_inkling2_packed_experts_to_nf4
from .gguf_packed import (
    GGUF_EMBEDDING_HOME,
    _remember_gguf_load,
    gguf_input_embedding_on_host,
    gguf_packed_auto_offload_plan,
    gguf_packed_planner_inputs,
    gguf_packed_offload_disk,
    gguf_offload_placement_message,
    keep_gguf_int8_codes,
)
from ._utils import (
    EXPERT_LORA_NOTE_ATTR,
    EXPERT_LORA_RANK_ATTR,
    cap_expert_lora_rank,
    make_room_for_expert_lora,
    raise_if_expert_lora_shortfall,
)
from ._fp8_experts_sm80 import keep_fp8_experts_below_sm89
from .loader_utils import (
    _bnb_bits_requested,
    explain_weight_conversion_error,
    _kwargs_with_resolved_revision,
    _resolved_revision,
    vlm_gradient_checkpointing_reentrant,
    set_deepspeed_moe_leaf_modules,
    fsdp2_requested,
    DEFAULT_DEVICE_MAP,
    OFFLOAD_EMBEDDING_AUTO,
    planner_config_overrides,
    compressed_tensors_planner_quantization,
    compressed_tensors_prepared_config,
    planner_hub_kwargs,
    planner_kwargs_with_max_memory,
    _exclude_rope_inv_freq_from_ddp,
    _get_fp8_mode_and_check_settings,
    _dequantize_leftover_fp8_params,
    _load_fp8_weight_map,
    _drop_fp8_dequantize_conversions,
    _restore_dropped_fp8_scales,
    _dequantize_multihead_attention_out_proj,
    _prepare_compressed_tensors_model,
    quantize_moe_experts_if_requested,
    _dequantize_bitsandbytes_for_full_finetuning,
    planner_class_mismatch_reason,
    planner_model_class,
    planner_takes_config,
    planner_text_config,
    exclude_no_placement_params,
    backfill_fp8_modules_to_convert,
    planner_quantization_kwargs,
    raise_if_bnb_cpu_spill,
    note_all_cpu_bnb_load,
    refuse_training_all_cpu_load,
    requested_device_map,
    load_may_need_host_tables,
    load_needs_host_tables,
    resolve_auto_block_swap,
    auto_block_swap_last_depth,
    auto_block_swap_last_plan,
    auto_block_swap_spans_gpus,
    auto_plan_expert_lora_note,
    auto_plan_expert_lora_rank,
    ddp_auto_block_swap_launch,
    auto_offload_for_launch,
    resolve_unsloth_device_map,
    sync_load_when_quantizing,
    warn_if_bitsandbytes_quantized_nothing,
)
from .fsdp2_qlora import packed_4bit_as_uint8, prepare_fsdp2_qlora, set_fsdp2_quant_storage
# `unsloth.save` imports `.models.loader_utils`, so binding a name out of it here at module
# scope closes a cycle and a cold `import unsloth.save` fails on the half-built module.
# `_gpu_init` hid that by importing `.models` first; the MLX branch never reaches it. So the
# hand-off is deferred to first call, and save.py replaces this shim with the real function on
# the last line of its own body. Pinned by tests/test_cold_import_order.py.


def patch_saving_functions(*args, **kwargs):
    """Hand off to ``unsloth.save.patch_saving_functions``, imported on first call."""
    from ..save import patch_saving_functions as _impl
    return _impl(*args, **kwargs)


# How unsloth/save.py tells its own shim from a function someone else put here.
patch_saving_functions._unsloth_deferred_shim = True


from ..models.loader_utils import is_distributed
from unsloth_zoo.gradient_checkpointing import (
    unpatch_unsloth_gradient_checkpointing,
    unpatch_unsloth_smart_gradient_checkpointing,
)

try:
    from unsloth_zoo.gradient_checkpointing import non_reentrant_offload_hooks
except ImportError:  # older unsloth_zoo
    non_reentrant_offload_hooks = None
try:
    from unsloth_zoo.gradient_checkpointing import activation_offloader_for
except ImportError:  # its non_reentrant_offload_hooks takes no owner
    activation_offloader_for = None
import torch.utils.checkpoint as torch_checkpoint
import transformers.modeling_utils as hf_modeling_utils
from peft import LoraConfig, TaskType, get_peft_model as _get_peft_model
from peft import PeftModel
from transformers import set_seed as transformers_set_seed
from unsloth_zoo.peft_utils import (
    get_peft_regex,
    SKIP_QUANTIZATION_MODULES,
    requires_grad_for_gradient_checkpointing,
)
from transformers.models.llama.modeling_llama import logger
from transformers import __version__ as transformers_version

try:
    from triton import __version__ as triton_version
except ImportError:  # AMD Windows wheels ship no Triton
    triton_version = None
from unsloth_zoo.utils import _get_dtype
from unsloth_zoo.hf_utils import (
    dtype_from_config,
    add_dtype_kwargs,
    fix_lora_auto_mapping,
    get_auto_processor,
)
from unsloth_zoo.patching_utils import patch_model_and_tokenizer
from unsloth_zoo.training_utils import prepare_model_for_training

from unsloth_zoo.utils import Version

import types
import functools
import weakref
import importlib.util
import os
import copy
import gc
import math
import warnings
from typing import Optional, Tuple, List, Union
import re, inspect, sys
import contextlib
import threading

try:
    from huggingface_hub.utils import get_token
except:
    from huggingface_hub.utils._token import get_token
from .._gc_passes import collect_garbage
from .fp8_to_nf4 import UNSLOTH_FP8_TO_NF4_ATTR
from .nf4_hybrid import (
    nf4_hybrid_auto_offload_decision,
    nf4_hybrid_auto_resident_fits,
    nf4_hybrid_experts_only_fits,
    nf4_hybrid_experts_only_mode,
    nf4_hybrid_load_skip_modules,
    nf4_hybrid_prefetch_sizes,
)
from ..device_type import (
    xpu_keeps_explicit_bf16,
    xpu_vllm_refuses_bf16,
    get_device_stats,
    clean_gpu_cache,
    is_hip,
    get_device_type,
    DEVICE_TYPE,
    DEVICE_TYPE_TORCH,
    DEVICE_COUNT,
    ALLOW_PREQUANTIZED_MODELS,
)

# torch.nn.RMSNorm only exists on torch >= 2.4.
_NORM_MODULE_TYPES = tuple(
    t
    for t in (getattr(torch.nn, "LayerNorm", None), getattr(torch.nn, "RMSNorm", None))
    if t is not None
)

__all__ = [
    "FastBaseModel",
]


def _infer_device_map_from_loaded_model(model, skip = ()):
    """Build a compact device_map from actual parameter placements, leaving `skip` names off."""
    device_map = {}

    def _assign(module, prefix):
        params = [
            (n, p)
            for n, p in module.named_parameters(remove_duplicate = False)
            if (f"{prefix}.{n}" if prefix else n) not in skip
        ]
        if (
            not params
            and skip
            and any(
                (f"{prefix}.{n}" if prefix else n) in skip
                for n, _ in module.named_parameters(remove_duplicate = False)
            )
        ):
            return
        if not params:
            bufs = list(module.named_buffers())
            if bufs:
                device_map[prefix] = bufs[0][1].device
            return
        devices = {p.device for _, p in params}
        # A key covering a skipped tensor would make dispatch_model move it too: recurse instead.
        holds_skipped = bool(skip) and any(not prefix or s.startswith(prefix + ".") for s in skip)
        if len(devices) == 1 and not holds_skipped:
            device_map[prefix] = next(iter(devices))
        else:
            for child_name, child in module.named_children():
                child_prefix = f"{prefix}.{child_name}" if prefix else child_name
                _assign(child, child_prefix)
            for pname, param in module.named_parameters(remove_duplicate = False):
                if "." not in pname:
                    full = f"{prefix}.{pname}" if prefix else pname
                    if full in skip:
                        continue
                    if not any(full == k or full.startswith(k + ".") for k in device_map):
                        device_map[full] = param.device

    _assign(model, "")
    if "" in device_map and len(device_map) > 1:
        device_map.pop("")
    return device_map


def _repair_dispatch_hooks(model):
    """Give a dispatched module its hook back after the load replaced it. `dispatch_model` hooks every map entry; what drops the hook is our own `post_patch` -> `patch_model_and_tokenizer`, which installs a NEW Embedding and Linear over the same weights, so `_hf_hook` dies with the old module. Not tied-specific: `tie_word_embeddings = False` fails identically. Unrepaired, a split model raises `index is on cuda:0, different from other tensors on cuda:1` at the first embedding lookup."""
    register_split_model(model)
    device_map = getattr(model, "hf_device_map", None)
    if not device_map or len(set(device_map.values())) < 2:
        return 0
    try:
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module
    except ImportError:
        return 0

    # dispatch sets io_same_device on the ROOT only; setting it on a submodule copies every result back and forth.
    skip_keys = getattr(model, "_skip_keys_device_placement", None)
    io_same_device = not hasattr(model, "_hf_hook")

    targets = {name: device for name, device in device_map.items() if name}

    # A coarse map covers an endpoint through an ANCESTOR and dispatch hooks it anyway, so iterating keys alone misses the rebuilt one. Endpoints only: repairing every covered descendant would hook thousands that never lost one.
    for get in ("get_input_embeddings", "get_output_embeddings"):
        try:
            replaced = getattr(model, get, lambda: None)()
        except Exception:
            continue  # a model that cannot answer is not one to guess about
        if replaced is None or hasattr(replaced, "_hf_hook"):
            continue
        name = next(
            (n for n, m in model.named_modules() if m is replaced and n),
            None,
        )
        if name is None or name in targets:
            continue
        covering = [
            key for key in device_map if not key or name == key or name.startswith(key + ".")
        ]
        if covering:
            targets[name] = device_map[max(covering, key = len)]

    repaired = 0
    for name, device in targets.items():
        try:
            module = model.get_submodule(name)
        except AttributeError:
            continue  # a name this build does not have; not ours to invent
        if hasattr(module, "_hf_hook"):
            continue
        execution_device = (
            f"{DEVICE_TYPE_TORCH}:{device}"
            if isinstance(device, int) and not isinstance(device, bool)
            else device
        )
        # .type, not ==: a map may carry torch.device("cpu", 0).
        device_kind = (
            execution_device.type
            if isinstance(execution_device, torch.device)
            else str(execution_device)
        )
        if device_kind in ("cpu", "disk"):
            continue  # offload is a different mechanism, and has its own hooks
        try:
            add_hook_to_module(
                module,
                AlignDevicesHook(
                    execution_device = execution_device,
                    io_same_device = io_same_device,
                    skip_keys = skip_keys,
                ),
            )
        except Exception as exc:
            warnings.warn(
                f"Unsloth: could not re-attach a dispatch hook to {name!r} on "
                f"{execution_device} ({type(exc).__name__}: {exc}). Training a "
                "model split across devices may fail at the first tensor that "
                "crosses one.",
                RuntimeWarning,
                stacklevel = 2,
            )
            continue
        repaired += 1
    return repaired


def _lift_endpoint_hooks_onto_adapters(model):
    """After PEFT wraps a repaired endpoint, lift its hook onto the wrapper. The hook wraps the module's OWN forward, so it moves the input inside `base_layer(x)`; `lora.Linear.forward` then feeds the CALLER's `x` to `lora_A` (casting dtype, not device), whose weights PEFT placed on the base layer's device, so split across cards the adapter branch raises where the base call did not. peft 0.20.0."""
    try:
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module
    except ImportError:
        return 0

    lifted = 0
    for get in ("get_input_embeddings", "get_output_embeddings"):
        try:
            wrapper = getattr(model, get, lambda: None)()
        except Exception:
            continue  # a model that cannot answer is not one to guess about
        if wrapper is None:
            continue

        if hasattr(wrapper, "_hf_hook"):
            continue
        base = getattr(wrapper, "base_layer", None)
        hook = getattr(base, "_hf_hook", None) if base is not None else None
        if hook is None or getattr(hook, "execution_device", None) is None:
            continue  # not a wrapped endpoint, or one dispatch never placed
        try:
            add_hook_to_module(
                wrapper,
                AlignDevicesHook(
                    execution_device = hook.execution_device,
                    io_same_device = False,
                    skip_keys = getattr(hook, "skip_keys", None),
                ),
            )
        except Exception as exc:
            warnings.warn(
                f"Unsloth: could not lift the dispatch hook onto the adapter "
                f"wrapping {get}() on {hook.execution_device} "
                f"({type(exc).__name__}: {exc}). Training an adapter that "
                "targets the embeddings on a split model may fail at the first "
                "tensor that crosses a device.",
                RuntimeWarning,
                stacklevel = 2,
            )
            continue
        lifted += 1
    return lifted


_MODALITY_SUB_CONFIGS = (
    "vision_config",
    "audio_config",
    "speech_config",
    "sound_config",
    "vision_encoder_config",
    "audio_encoder_config",
    "encoder_config",
)


def _align_root_hook_with_input_embeddings(model):
    """Point the root dispatch hook at the input embedding's device (remote text models only).
    accelerate picks the first mapped device, so remote code building its mask there mismatches;
    vision/audio towers are skipped since the hook moves every input to the text card."""
    if "transformers_modules" not in (getattr(type(model), "__module__", "") or ""):
        return None
    config = getattr(model, "config", None)
    # Omni configs nest the towers one level down (thinker_config.vision_config).
    nested = [config] + [getattr(config, name, None) for name in ("thinker_config",)]
    if any(
        getattr(sub, name, None) is not None
        for sub in nested
        if sub is not None
        for name in _MODALITY_SUB_CONFIGS
    ):
        return None
    device_map = getattr(model, "hf_device_map", None)
    if not device_map or len(set(device_map.values())) < 2:
        return None
    hook = getattr(model, "_hf_hook", None)
    current = getattr(hook, "execution_device", None)
    if current is None:
        return None
    try:
        embedding = model.get_input_embeddings()
    except Exception:
        return None
    weight = getattr(embedding, "weight", None)
    target = getattr(weight, "device", None)
    if target is None or target.type in ("cpu", "meta") or target.index is None:
        return None
    if isinstance(current, int):
        current = torch.device(target.type, current)
    else:
        try:
            current = torch.device(current)
        except (TypeError, RuntimeError):
            return None
    if current == target:
        return None
    hook.execution_device = target
    return target


def _move_gemma4_token_types_to_input_embeddings(model):
    inner = getattr(model, "model", None)
    device_map = getattr(model, "hf_device_map", None)
    if (
        getattr(getattr(inner, "config", None), "model_type", None) != "gemma4"
        or not device_map
        or len(set(device_map.values())) < 2
    ):
        return
    target = inner.get_input_embeddings().weight.device
    if target.type in ("cpu", "meta"):
        return

    # transformers 5.5-5.8 build Gemma 4's vision mask groups on mm_token_type_ids' device (the root hook's) but index them from the embedding's; 5.9 moves them itself.
    def to_input_embeddings(module, args, kwargs):
        if kwargs.get("mm_token_type_ids") is not None:
            kwargs["mm_token_type_ids"] = kwargs["mm_token_type_ids"].to(target)
        return args, kwargs

    inner.register_forward_pre_hook(to_input_embeddings, with_kwargs = True)


def _hook_no_placement_ancestors(model):
    """Input-align hooks on single-card ancestors of a CPU-kept no-placement table (split model)."""
    from .loader_utils import no_placement_tensor_names

    unplaced = no_placement_tensor_names(model)
    if not unplaced:
        return 0
    try:
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module
    except ImportError:
        return 0
    placed_devices = {
        p.device
        for n, p in model.named_parameters()
        if n not in unplaced and p.device.type not in ("cpu", "meta")
    }
    if len(placed_devices) < 2:
        return 0
    from .loader_utils import no_placement_matcher

    match = no_placement_matcher(model)
    owners = {n.rsplit(".", 1)[0] for n in unplaced if match(n)}
    skip_keys = getattr(model, "_skip_keys_device_placement", None)
    hooked = 0
    for owner in owners:
        parts = owner.split(".")
        for depth in range(1, len(parts)):
            path = ".".join(parts[:depth])
            module = model.get_submodule(path)
            if hasattr(module, "_hf_hook"):
                continue
            devices = {
                t.device
                for n, t in list(module.named_parameters(prefix = path))
                + list(module.named_buffers(prefix = path))
                if n not in unplaced
            }
            if len(devices) != 1:
                continue
            device = next(iter(devices))
            if device.type in ("cpu", "meta"):  # meta = disk-offloaded, has its own hook
                continue
            add_hook_to_module(
                module,
                AlignDevicesHook(
                    execution_device = device, io_same_device = False, skip_keys = skip_keys
                ),
            )
            hooked += 1
    return hooked


def _host_read_tensor_names(model):
    """Names of CPU input embedding tensors TP sharded loading read into host (tp_native._mark_host_loaded)."""
    names = set()
    try:
        marked_model = bool(model.__dict__.get("_unsloth_tp_host_load_model", False))
        embed = model.get_input_embeddings() if marked_model else None
        for name, p in model.named_parameters(remove_duplicate = False):
            if p.device.type == "cpu" and (
                p.__dict__.get("_unsloth_tp_host_loaded", False)
                or (embed is not None and any(p is q for q in embed.parameters()))
            ):
                names.add(name)
    except Exception:
        return set()
    return names


def _attach_bnb_multidevice_hooks(
    model, load_in_4bit, load_in_8bit, offload_embedding, fast_inference
):
    """Attach accelerate AlignDevicesHook on a bnb model loaded across multiple devices (or a non-default device). No-op for single-GPU cuda:0, a distributed rank on its own device, non-bnb, vLLM, or already-dispatched models."""
    if fast_inference:
        return
    # Before the bnb gate: the rebuild happens whatever the quantization. Not under offload, where _embedding_dispatch_device READS this hook to place the ids.
    if not offload_embedding:
        repaired = _repair_dispatch_hooks(model)
        if repaired:
            logger.info(
                f"Unsloth: re-attached dispatch hooks to {repaired} module(s) "
                "the load left unhooked, so a split model runs and trains."
            )
    is_bnb = (
        load_in_4bit
        or load_in_8bit
        or getattr(model, "is_loaded_in_4bit", False)
        or getattr(model, "is_loaded_in_8bit", False)
        or getattr(model, "quantization_method", None) == "bitsandbytes"
    )
    if not is_bnb:
        return
    if offload_embedding:
        return
    if getattr(model, "hf_device_map", None) is not None:
        return  # already dispatched

    # Unplaceable tables stay on CPU unhooked; hooking copies ~102 GB to the GPU every forward.
    try:
        from .loader_utils import no_placement_tensor_names
        _unplaced = no_placement_tensor_names(model)
    except Exception:
        _unplaced = set()
    # Host-read TP embeddings are served from host: dispatch would meta-offload them.
    _unplaced = set(_unplaced) | _host_read_tensor_names(model)
    try:
        all_devs = {p.device for n, p in model.named_parameters() if n not in _unplaced}
    except Exception as exc:
        warnings.warn(
            "Unsloth: Failed to determine device placement from model parameters, "
            f"so multi-GPU hooks cannot be attached. ({type(exc).__name__}: {exc})",
            RuntimeWarning,
            stacklevel = 2,
        )
        return

    cuda_devs = {d for d in all_devs if d.type == "cuda"}
    if not cuda_devs:
        return

    default_cuda = torch.device("cuda", 0)
    if all_devs == {default_cuda}:
        return
    # A distributed rank holds its whole model on its own card, and the trainer already moves batches there. The hooks would only graph-break the compiled forward on ranks >= 1, so the non-reentrant checkpoint recompute stops matching the forward (#3459).
    if len(all_devs) == 1 and is_distributed():
        return

    try:
        from accelerate import dispatch_model
    except ImportError:
        return  # accelerate not available

    try:
        inferred_map = _infer_device_map_from_loaded_model(model, skip = _unplaced)
        if not inferred_map:
            return

        # bnb constructors reject _is_hf_initialized; strip before dispatch.
        _extra_keys = ("_is_hf_initialized",)
        _stripped = []
        for _, param in model.named_parameters():
            for key in _extra_keys:
                if key in param.__dict__:
                    _stripped.append((param, key, param.__dict__.pop(key)))

        try:
            # CUDA gets an int index, non-CUDA a type string ("cpu", "meta").
            device_map_int = {
                k: (v.index if v.type == "cuda" else v.type) if isinstance(v, torch.device) else v
                for k, v in inferred_map.items()
            }

            # force_hooks=True: install hooks even for single-device maps.
            main_device = device_map_int.get("")
            if main_device in (None, "cpu", "disk"):
                main_device = next(
                    (d for d in device_map_int.values() if d not in ("cpu", "disk")),
                    None,
                )
            _skip_check = contextlib.nullcontext()
            if _unplaced:
                try:
                    from transformers.integrations.accelerate import skip_device_map_check
                    _skip_check = skip_device_map_check()
                except Exception:
                    pass
            with _skip_check:
                dispatch_model(
                    model,
                    device_map = device_map_int,
                    main_device = main_device,
                    skip_keys = getattr(model, "_skip_keys_device_placement", None),
                    force_hooks = True,
                )
            desc = f"{len(inferred_map)} block(s) across {len(cuda_devs)} device(s)"
        finally:
            for param, key, val in _stripped:
                param.__dict__[key] = val

        logger.info(
            f"Unsloth: Attached accelerate AlignDevicesHook ({desc}) for bnb multi-GPU inference."
        )
    except Exception as exc:
        warnings.warn(
            f"Unsloth: Could not attach multi-device dispatch hooks automatically "
            f"({type(exc).__name__}: {exc}). "
            "Cross-device inference may fail. Consider using a single GPU or "
            "calling accelerate.dispatch_model() manually.",
            RuntimeWarning,
            stacklevel = 2,
        )


global NUM_LOGITS_TO_KEEP
NUM_LOGITS_TO_KEEP = dict()


def _unsloth_generate_accepts_kwarg(model, key):
    # True if the top level accepts this generate kwarg; some models expose it on an inner forward only.
    try:
        model_args = set(inspect.signature(model.prepare_inputs_for_generation).parameters)
    except (TypeError, ValueError, AttributeError):
        model_args = set()
    if "kwargs" in model_args or "model_kwargs" in model_args:
        try:
            model_args |= set(inspect.signature(model.forward).parameters)
        except (TypeError, ValueError, AttributeError):
            pass
    return key in model_args


def _router_logits_off_for_generate(model, kwargs):
    """generate never needs the MoE aux loss; TRL < 1.18 leaves config.output_router_logits on after SFT, and a hybrid
    model then feeds generate's per-layer-type attention_mask dict to load_balancing_loss_func. Explicit kwarg kept."""
    if "output_router_logits" in kwargs:
        return
    config = getattr(model, "config", None)
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    if not (
        getattr(text, "output_router_logits", False)
        or getattr(config, "output_router_logits", False)
    ):
        return
    if _unsloth_generate_accepts_kwarg(
        model, "output_router_logits"
    ) or _forward_takes_transformers_kwarg(model, "output_router_logits"):
        kwargs["output_router_logits"] = False


def _forward_takes_transformers_kwarg(model, key):
    """Qwen4-MoE reads output_router_logits only from forward's **kwargs, so no signature names it."""
    try:
        from transformers.utils.generic import TransformersKwargs
        params = inspect.signature(model.forward).parameters.values()
    except (ImportError, TypeError, ValueError, AttributeError):
        return False
    return key in getattr(TransformersKwargs, "__optional_keys__", ()) and any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params
    )


def _is_scaled_word_embedding_forward(cls, forward):
    """Exactly transformers' `*ScaledWordEmbedding.forward` over nn.Embedding.forward: the op
    reproduces only that product (Unsloth's float32 Gemma patch, or any extra work, is declined)."""
    import ast
    import inspect
    import textwrap

    owner = next((c for c in cls.__mro__ if c.__dict__.get("forward") is forward), None)
    if (
        owner is None
        or getattr(super(owner, cls), "forward", None) is not torch.nn.Embedding.forward
    ):
        return False
    if hasattr(forward, "__wrapped__"):
        return False
    fn = ast.parse(textwrap.dedent(inspect.getsource(forward))).body[0]
    body = [
        n
        for n in fn.body
        if not (isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant))
    ]
    expected = ast.parse(
        "super().forward(input_ids) * self.embed_scale.to(self.weight.dtype)", mode = "eval"
    ).body
    return (
        isinstance(fn, ast.FunctionDef)
        and not fn.decorator_list
        and [a.arg for a in fn.args.args] == ["self", "input_ids"]
        and not (fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs or fn.args.defaults)
        and len(body) == 1
        and isinstance(body[0], ast.Return)
        and ast.dump(body[0].value) == ast.dump(expected)
    )


def _install_offload_embedding_hooks(embed_tokens, output_embeddings, return_device):
    # Lookup runs on the weight's current device (CPU when offloaded); the output returns to the decoder device read live from output_embeddings, so it tracks model.to() moves. A meta or missing lm_head falls back to return_device.
    if embed_tokens is None:
        return False
    if getattr(embed_tokens, "_unsloth_offload_hooks_installed", False):
        return True

    def _decoder_device():
        # Runs on every lookup: `.weight` on a packed head would decode the whole vocabulary matrix each time.
        weight = _head_weight_no_decode(output_embeddings)
        if weight is not None and weight.device.type != "meta":
            return weight.device
        return return_device

    def _row_dtype(module):
        # A table memory-mapped in its saved dtype (_keep_mapped_dtype) hands out rows in the model's dtype.
        if not getattr(module, "_unsloth_mapped_table", False):
            return None
        weight = _head_weight_no_decode(output_embeddings)
        dtype = getattr(weight, "dtype", None)
        return dtype if dtype in (torch.float16, torch.bfloat16, torch.float32) else None

    def _unsloth_offload_pre_hook(module, args):
        if not args:
            return args
        inp = args[0]
        if not hasattr(inp, "device"):
            return args
        weight = getattr(module, "weight", None)
        target = weight.device if weight is not None else _decoder_device()
        if target is None or inp.device == target:
            return args
        return (inp.to(target),) + tuple(args[1:])

    def _unsloth_offload_post_hook(module, args, output):
        target = _decoder_device()
        if target is not None and hasattr(output, "device") and output.device != target:
            output = output.to(target)
        dtype = _row_dtype(module)
        if dtype is not None and output.dtype != dtype:
            output = output.to(dtype)
        return output

    # Host lookups and cross-device copies cannot be traced: a compiled caller breaks around them.
    disable = getattr(getattr(torch, "compiler", None), "disable", None)
    if disable is not None:
        _unsloth_offload_pre_hook = disable(_unsloth_offload_pre_hook)
        _unsloth_offload_post_hook = disable(_unsloth_offload_post_hook)

    # Compiled inference uses unsloth_zoo's opaque op (no graph break) only where it is exact.
    op = None
    cls_forward = type(embed_tokens).forward
    scaled = False
    if cls_forward is not torch.nn.Embedding.forward and isinstance(
        embed_tokens, torch.nn.Embedding
    ):
        try:
            scaled = isinstance(
                getattr(embed_tokens, "embed_scale", None), torch.Tensor
            ) and _is_scaled_word_embedding_forward(type(embed_tokens), cls_forward)
        except Exception:
            scaled = False
    base_forward = torch.nn.Embedding.forward
    if (
        disable is not None
        and isinstance(embed_tokens, torch.nn.Embedding)
        # Not patched globally before install.
        and getattr(base_forward, "__module__", None) == "torch.nn.modules.sparse"
        and getattr(base_forward, "__qualname__", None) == "Embedding.forward"
        and not hasattr(base_forward, "__wrapped__")
        and (cls_forward is base_forward or scaled)
        and embed_tokens.max_norm is None
        and not embed_tokens.sparse
        and "forward" not in embed_tokens.__dict__
    ):
        try:
            from unsloth_zoo.offloaded_embedding import offloaded_embedding as op
        except Exception:
            op = None

    def _compact_host_embedding(module, ids, target):
        """Host table lookup that copies each distinct row to the GPU once and expands it there (None: not worth it)."""
        weight = module.weight
        if (
            target is None
            or torch.device(target).type != "cuda"
            or not isinstance(ids, torch.Tensor)
            or ids.device.type != "cpu"
            or ids.dtype not in (torch.int32, torch.int64)
            or ids.numel() < 1024
            or weight.device.type != "cpu"
            or weight.requires_grad
            or not weight.is_floating_point()
        ):
            return None
        if ids.numel() * weight.shape[1] * weight.element_size() < (4 << 20):
            return None
        flat = ids.reshape(-1)
        # A diverse batch is turned away on a 1,024 id sample before paying for the full sort.
        if torch.unique(flat[:1024]).numel() > 768:
            return None
        unique, inverse = torch.unique(flat, return_inverse = True)
        # Same 3/4 bar as the sample, so a batch that passed it is rarely sorted only to be declined.
        if unique.numel() * 4 > ids.numel() * 3:
            return None
        rows = torch.nn.Embedding.forward(module, unique).to(target)
        out = rows.index_select(0, inverse.to(target))
        return out.view(*ids.shape, rows.shape[-1])

    if op is not None:
        slow_pre_hook, slow_post_hook = _unsloth_offload_pre_hook, _unsloth_offload_post_hook

        def _use_op(module, input_ids):
            # No grad only: the op skips forward hooks (enable_input_require_grads) checkpointing needs.
            weight = module.weight
            return (
                torch.compiler.is_compiling()
                and not torch.is_grad_enabled()
                and not weight.requires_grad
                and module.max_norm is None
                # Other pre-hooks expect ids already on the table's device.
                and len(module._forward_pre_hooks) == 1
                and isinstance(input_ids, torch.Tensor)
                and weight.device != input_ids.device
                and type(module).forward is cls_forward
            )

        def _unsloth_offload_pre_hook(module, args):
            if len(args) == 1 and _use_op(module, args[0]):
                return args
            return slow_pre_hook(module, args)

        def _unsloth_offload_post_hook(module, args, output):
            if (
                torch.compiler.is_compiling()
                and not torch.is_grad_enabled()
                and isinstance(output, torch.Tensor)
                and output.device == _decoder_device()
            ):
                return output
            return slow_post_hook(module, args, output)

        def _unsloth_offload_forward(self, *args, **kwargs):
            if len(args) == 1 and not kwargs and _use_op(self, args[0]):
                out = op(
                    args[0], self.weight, self.padding_idx, self.embed_scale if scaled else None
                )
                dtype = _row_dtype(self)
                return out if dtype is None or out.dtype == dtype else out.to(dtype)
            if (
                len(args) == 1
                and not kwargs
                and cls_forward is base_forward
                and type(self).forward is cls_forward
                and type(self.weight) is torch.nn.Parameter
                and len(self._forward_pre_hooks) == 1
                and not torch.compiler.is_compiling()
            ):
                out = _compact_host_embedding(self, args[0], _decoder_device())
                if out is not None:
                    return out
            return type(self).forward(self, *args, **kwargs)

        import types

        embed_tokens.forward = types.MethodType(_unsloth_offload_forward, embed_tokens)
        embed_tokens._unsloth_offload_op_forward = True

    embed_tokens.register_forward_pre_hook(_unsloth_offload_pre_hook, prepend = True)
    embed_tokens.register_forward_hook(_unsloth_offload_post_hook, prepend = True)
    embed_tokens._unsloth_offload_hooks_installed = True
    return True


def _host_offloaded_embeddings(model):
    return [
        module
        for module in model.modules()
        if module.__dict__.get("_unsloth_media_tower_in_ram")  # media_towers.py
        or getattr(module, "_unsloth_offload_hooks_installed", False)
        and getattr(getattr(module, "weight", None), "device", None) is not None
        and module.weight.device.type == "cpu"
    ]


def _wrap_move_keeps_host_embeddings(owner, name):
    original = getattr(owner, name, None)
    if original is None or getattr(original, "_unsloth_keeps_host_embeddings", False):
        return

    @functools.wraps(original)
    def wrapped(self, model, *args, **kwargs):
        pinned = _host_offloaded_embeddings(model) if isinstance(model, torch.nn.Module) else []
        for module in pinned:
            # nn.Module._apply recurses through module._apply, so an instance attribute skips just this subtree.
            module._apply = lambda fn, recurse = True, _module = module: _module
        try:
            return original(self, model, *args, **kwargs)
        finally:
            for module in pinned:
                module.__dict__.pop("_apply", None)

    wrapped._unsloth_keeps_host_embeddings = True
    setattr(owner, name, wrapped)


def _patch_trainer_move_keeps_host_embeddings():
    # Trainer.train() (under bf16/fp16 full eval, Unsloth's default) and Accelerator.prepare_model both call
    # model.to(device) when no hf_device_map is set, as on a block swap load; that pulled offloaded tables back onto
    # the card at the first step (the 4.4 GB Gemma 4 E2B per-layer table, unslothai/unsloth#7055).
    try:
        from transformers.trainer import Trainer
        _wrap_move_keeps_host_embeddings(Trainer, "_move_model_to_device")
    except Exception:
        pass
    try:
        from accelerate import Accelerator
        _wrap_move_keeps_host_embeddings(Accelerator, "prepare_model")
    except Exception:
        pass


def _pin_device_to_decoder(model, flag = "_unsloth_embedding_offloaded"):
    # `model.device` is the offloaded embedding's (CPU), so `inputs.to(model.device)` would leave
    # position_ids on CPU. Report the first parameter on an accelerator instead, read live.
    cls = type(model)
    if not cls.__dict__.get("_unsloth_device_skips_offload", False):
        original = getattr(cls, "device", None)
        if not isinstance(original, property):
            return False

        import weakref

        last = weakref.WeakKeyDictionary()

        def _unsloth_device(self):
            media = getattr(self, "_unsloth_media_in_ram", False)
            if (
                media
                or getattr(self, "_unsloth_embedding_offloaded", False)
                or getattr(self, "_unsloth_embedding_on_cpu", False)
            ):
                # The walk passes every tower weight (about 0.6 ms) and generate asks twice per token.
                media = media and not torch.compiler.is_compiling()
                param = last[self]() if media and self in last else None
                if param is not None and param.device.type not in ("cpu", "meta"):
                    return param.device
                for param in self.parameters():
                    if param.device.type not in ("cpu", "meta"):
                        if media:
                            last[self] = weakref.ref(param)
                        return param.device
            return original.fget(self)

        cls.device = property(_unsloth_device)
        cls._unsloth_device_skips_offload = True
    # A plain bool, so nn.Module.__setattr__ leaves it off the parameter and module registries.
    setattr(model, flag, True)
    return True


def _embeddings_are_tied(input_embeddings, output_embeddings):
    # A tied lm_head reuses this weight, so offloading to CPU would strand the output projection.
    if input_embeddings is None or output_embeddings is None:
        return False
    if getattr(output_embeddings, "_unsloth_packed_lm_head", False) or getattr(
        output_embeddings, "_unsloth_gguf_packed_linear", False
    ):
        return False  # packed heads (also a GGUF-packed lm_head) are untied by construction; .weight would decode them
    w_in = getattr(input_embeddings, "weight", None)
    w_out = getattr(output_embeddings, "weight", None)
    if w_in is None or w_out is None:
        return False
    return w_in is w_out or w_in.data_ptr() == w_out.data_ptr()


def _embedding_dispatch_device(input_embeddings):
    # accelerate's hook re-sends the ids to the device it recorded, after our offload pre-hook already sent them to the CPU weight. Returns that device, or None.
    hook = getattr(input_embeddings, "_hf_hook", None)
    return None if hook is None else getattr(hook, "execution_device", None)


# Big in absolute terms and big on this card, since every lookup then crosses PCIe: 2.5 GiB is 16% of a 16 GB T4 and worth moving, 3% of an 80 GB card and not.
_OFFLOAD_EMBEDDING_MIN_BYTES = 2**30
_OFFLOAD_EMBEDDING_MIN_FRACTION = 0.05


def _embedding_is_worth_offloading(input_embeddings):
    """Whether `"auto"` should offload, judged from the embedding against its own card. False on anything unmeasurable, which is what every release before this one did."""
    try:
        weight = getattr(input_embeddings, "weight", None)
        if weight is None:
            return False
        size = weight.numel() * weight.element_size()
        device = weight.device
        if device.type != "cuda":
            return False
        total = torch.cuda.get_device_properties(device.index or 0).total_memory
    except Exception:
        return False
    if not total:
        return False
    return size >= _OFFLOAD_EMBEDDING_MIN_BYTES and size / total >= _OFFLOAD_EMBEDDING_MIN_FRACTION


def _resolve_offload_embedding(
    model,
    offload_embedding,
    needed = False,
):
    """Report `offload_embedding` as True only when the offload will really run. It is a VRAM optimisation, not a correctness switch, so turn it off where it cannot help instead of failing the load. It also gates `_attach_bnb_multidevice_hooks`, which must still run whenever no offload happens, so every "no offload" case has to answer False. `"auto"` (the default) decides from the size of the embedding, and the declines below stay silent for it: they explain why something a caller asked for is not happening, and nobody asked for a default."""
    automatic = offload_embedding == OFFLOAD_EMBEDDING_AUTO
    # `needed`: a memory plan wants the room, so "auto" skips the size rule.

    def _decline(reason):
        if not automatic:
            print(f"Unsloth: Not offloading embeddings; {reason}")
        return False

    if not automatic and not offload_embedding:
        return False
    try:
        in_embed = model.get_input_embeddings()
        out_embed = (
            model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        )
    except Exception:
        # Not honoured even if explicit: the caller calls get_input_embeddings() unguarded next.
        return _decline("its embeddings cannot be inspected.")
    if _embeddings_are_tied(in_embed, out_embed):
        return _decline("this model ties embed_tokens to lm_head, so offloading saves no VRAM.")
    if _embedding_dispatch_device(in_embed) is not None:
        return _decline("this model is dispatched across devices, which overrides the offload.")
    if is_distributed():
        # The offload leaves embed_tokens on the CPU while the rest of the rank stays on CUDA; under full finetuning it is trainable, and DDP with device_ids refuses a module whose trainable parameters span both.
        return _decline("a distributed launch cannot wrap a model split across CPU and GPU.")
    if automatic and (
        getattr(in_embed, "weight", None) is None or in_embed.weight.device.type in ("cpu", "meta")
    ):
        return False
    if not automatic:
        return True
    # "auto" follows free VRAM; an unsloth_zoo without the reserve estimate keeps the size rule.
    return needed or (_zoo_reserve_estimate is None and _embedding_is_worth_offloading(in_embed))


# Other large token tables (Gemma 3n / 4 per-layer embeddings) move too; small position tables stay.
_EXTRA_EMBEDDING_MIN_BYTES = 256 * 2**20


def _head_weight_no_decode(out_embed):
    """lm_head's weight for identity and device checks. A packed head (GGUF blocks, packed lm_head) gives its stored
    tensor instead: its `.weight` decodes the whole vocabulary matrix (2.37 GiB for Qwen3.8's 248k x 5120 head), which
    ran out of memory while the load was deciding whether the input embedding should leave the GPU. A packed head is
    never tied to the input embedding, so its stored tensor answers the identity checks as the decode would."""
    if out_embed is None:
        return None
    if getattr(out_embed, "_unsloth_packed_lm_head", False) or getattr(
        out_embed, "_unsloth_gguf_packed_linear", False
    ):
        home = out_embed.__dict__.get("_unsloth_gguf_packed_home")
        if home is not None:
            # Blocks in host RAM: reads decode a copy on `home`, so that is the head's device.
            return torch.empty(0, device = home)
        stored = out_embed._parameters.get("weight_packed")
        if stored is None:
            stored = next(out_embed.parameters(), None)
        return stored
    return getattr(out_embed, "weight", None)


def _input_side_embeddings(model):
    """The input embedding plus every other large nn.Embedding not shared with the output head."""
    main = model.get_input_embeddings()
    out_embed = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    head = _head_weight_no_decode(out_embed)
    found = [main]
    # trainable_token_indices reads its table past the offload hooks, so it stays on the card.
    trained_tables = [
        module.token_adapter.base_layer
        for module in model.modules()
        if "token_adapter" in module._modules
    ]
    for module in model.modules():
        # Embeddings only: `weight` on a packed Linear decodes it.
        if (
            module is main
            or not isinstance(module, torch.nn.Embedding)
            or any(module is table for table in trained_tables)
        ):
            continue
        weight = getattr(module, "weight", None)
        if (
            weight is None
            or weight is head
            or weight.numel() * weight.element_size() < _EXTRA_EMBEDDING_MIN_BYTES
        ):
            continue
        found.append(module)
    return found, out_embed


def _accelerator_device(model):
    # Headless backbones (AutoModel) have no head to say where the decoder runs.
    device = compute_device(model)
    return None if device is None or device.type in ("cpu", "meta") else device


def _keep_mapped_dtype(embedding):
    """A table the load read straight into host RAM is a memory map of the checkpoint: the system can drop its pages
    when it needs RAM. Casting it (fp16 on a card without bf16) would make a full private copy, 5.25 GiB for Gemma 4
    E4B, so pin its dtype for the loader's cast; the lookup hook casts the rows instead."""
    if embedding.weight.is_floating_point() and not hasattr(embedding, "_pre_set_compute_dtype"):
        embedding._pre_set_compute_dtype = embedding.weight.dtype
        embedding._unsloth_mapped_table = True


def refuse_training_host_tables(
    model,
    modules_to_save,
    target_modules,
    trainable_token_indices = None,
):
    """A per-layer embedding table kept in host RAM is frozen: training it would copy it whole, optimizer state too."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    try:
        main = base.get_input_embeddings()
    except Exception:
        return
    tables = [
        name
        for name, module in base.named_modules()
        if module is not main
        and isinstance(module, torch.nn.Embedding)
        and getattr(module, "_unsloth_offload_hooks_installed", False)
        and module.weight.device.type == "cpu"
    ]
    if not tables:
        return
    asked = []
    for names in (modules_to_save, target_modules, trainable_token_indices):
        if isinstance(names, str) and names != "all-linear":
            names = [names]
        if isinstance(names, (list, tuple, set, dict)):
            asked += [str(name) for name in names]
    # PEFT matches a string target_modules against the whole module name as a regex.
    pattern = target_modules if isinstance(target_modules, str) else None
    for table in tables:
        if pattern not in (None, "all-linear") and re.fullmatch(pattern, table):
            asked.append(table)
        for name in asked:
            if table == name or table.endswith("." + name):
                raise ValueError(
                    f"Unsloth: `{name}` cannot be trained: it is kept in host RAM because the model does not fit this "
                    "GPU with it. Leave it out of modules_to_save / target_modules / trainable_token_indices, or load "
                    "with offload_embedding = False on a GPU with room for it."
                )


def offload_input_embedding(model, embeddings = None):
    """Move the input embeddings to host RAM: lookups run there and only the looked-up rows go back
    to the decoder's card. Returns the bytes moved."""
    found, out_embed = _input_side_embeddings(model)
    head = _head_weight_no_decode(out_embed)
    nbytes = 0
    for embedding in found if embeddings is None else embeddings:
        if is_nf4_embedding(embedding):
            continue  # already NF4 on the card; the CPU lookup path cannot read its packed rows
        weight = embedding.weight
        if weight.device.type == "cpu":
            # Streamed to host by the block swap load: hook it (home = head's card) and move its buffers (embed_scale).
            if getattr(embedding, "_unsloth_offload_hooks_installed", False):
                continue
            _embed_device = head.device if head is not None else _accelerator_device(model)
            if _embed_device is None:
                _embed_device = torch.device("cpu")
            _keep_mapped_dtype(embedding)
            embedding.to("cpu")
        else:
            _embed_device = weight.device  # decoder device, before offload
            embedding.to("cpu")
        nbytes += weight.numel() * weight.element_size()
        _install_offload_embedding_hooks(embedding, out_embed, _embed_device)
    _patch_trainer_move_keeps_host_embeddings()
    print(f"Unsloth: Offloading embeddings to RAM to save {round(nbytes / 1024**3, 2)} GB.")
    # The transformers model, not a PEFT wrapper: its `device` property is the one callers read.
    _pin_device_to_decoder(model.get_base_model() if hasattr(model, "get_base_model") else model)
    # GPU memory must be freed explicitly or it will not be freed.
    clean_gpu_cache()
    gc.collect()
    return nbytes


def settle_gguf_host_embedding(
    model,
    mode,
    seq_len = None,
    needed = None,
):
    """Hook a host-decoded input embedding (with main's extra tables) if the offload applies, else move it to its card.
    `needed`: block swap plan (True: needs room, False: does not, None: reserve rule for "auto")."""
    try:
        embedding = model.get_input_embeddings()
    except Exception:
        return False
    home = None
    for owner in (embedding, model):
        home = owner.__dict__.pop(GGUF_EMBEDDING_HOME, None) or home
    if home is None:
        return False
    weight = getattr(embedding, "weight", None)
    if weight is None or weight.device.type != "cpu":
        return False
    out_embed = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    keep = (
        bool(mode)
        and not is_distributed()
        and not _embeddings_are_tied(embedding, out_embed)
        and _embedding_dispatch_device(embedding) is None
    )
    if keep and mode == OFFLOAD_EMBEDDING_AUTO and not needed:
        keep = needed is None and bool(
            embedding_tight_at_load(model, weight.numel() * weight.element_size(), home, seq_len)
        )
    if not keep:
        embedding.to(home)
        return False
    if mode == OFFLOAD_EMBEDDING_AUTO:
        _offload_embedding_for_room(model, require_frozen = False)
    else:
        offload_input_embedding(model)
    return True


def offload_spare_embeddings(model, require_frozen = True):
    """offload_embedding = "auto" under memory pressure: move every input-side embedding that
    lm_head does not share (and, after get_peft_model, that is frozen) to host RAM. A tied input
    embedding stays, but Gemma 3n / 4 per-layer tables still go. Returns the bytes moved."""
    if is_distributed():
        return 0
    try:
        found, out_embed = _input_side_embeddings(model)
    except Exception:
        return 0
    # Already on the host only via the block swap load (unhooked, decoder on an accelerator); CPU models have nothing to offload.
    head = _head_weight_no_decode(out_embed)
    if head is not None:
        accelerated = head.device.type not in ("cpu", "meta")
    else:
        accelerated = _accelerator_device(model) is not None
    candidates = []
    for embedding in found:
        weight = getattr(embedding, "weight", None)
        if (
            weight is None
            or is_nf4_embedding(embedding)
            or weight.device.type == "meta"
            or (
                weight.device.type == "cpu"
                and (
                    not accelerated or getattr(embedding, "_unsloth_offload_hooks_installed", False)
                )
            )
            or _embeddings_are_tied(embedding, out_embed)
            or _embedding_dispatch_device(embedding) is not None
            or (require_frozen and any(p.requires_grad for p in embedding.parameters()))
        ):
            continue
        candidates.append(embedding)
    return offload_input_embedding(model, candidates) if candidates else 0


def restore_embedding_for_trained_tokens(model):
    """PEFT's trainable_token_indices looks rows up in the table itself, past the offload hooks: it must be on the card.
    Call it once PEFT has wrapped the model: the wrapper tells whether it is the input embedding that has trained rows."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if not getattr(base, "_unsloth_embedding_offloaded", False):
        return
    if "token_adapter" in model.get_input_embeddings()._modules and restore_input_embedding(model):
        print("Unsloth: Moved the offloaded input embedding back to the GPU to train its tokens.")


def restore_input_embedding(model):
    """Undo `offload_input_embedding` for the input embedding (training it needs it on the card).
    Frozen extra tables stay on the host. The hooks stay and become no-ops."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if not getattr(base, "_unsloth_embedding_offloaded", False):
        return False
    embedding = model.get_input_embeddings()
    out_embed = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    weight = _head_weight_no_decode(out_embed)
    device = _accelerator_device(base) if weight is None else weight.device
    if device is None or device.type == "cpu":
        return False
    if embedding.weight.device.type != "cpu":
        return False
    embedding.to(device)
    base._unsloth_embedding_offloaded = any(
        e.weight.device.type == "cpu" for e in _input_side_embeddings(model)[0]
    )
    return True


VLLM_SUPPORTED_VLM = [
    "qwen2_5_vl",
    "gemma3",
    "mistral3",
    "qwen3_vl",
    "qwen3_vl_moe",
    # Qwen3.5 text-only checkpoints still have a vision_config, so they reach this gate
    "qwen3_5",
    "idefics3",
    # Exact-membership gate: "qwen3_5" does not match qwen3_5_moe.
    "qwen3_5_moe",
    "gemma4",
    "gemma4_text",
    "gemma4_unified",
    "gemma4_unified_text",
    "muse_glimmer",
    "muse_glimmer_text",
    # Qwen3.8-Flash-Next: GDN + QSA + hyper-connections + PLE; the zoo shares it via vllm_qwen4_exp
    "qwen4_exp",
    # Same network as qwen4_exp; vLLM without a qwen4_moe architecture runs it as Qwen4Exp
    "qwen4_moe",
    # Inkling 2 rollouts are text only.
    "inkling2",
    "inkling2_loop",
]


def _zoo_supports_idefics3_fast_inference():
    # unsloth_zoo ships separately; older releases crash converting Idefics3's model.text_model layout.
    try:
        from unsloth_zoo.empty_model import get_model_layer_config
        return (
            "model.text_model.layers.{kk}.self_attn.q_proj"
            in get_model_layer_config()["standard_layers"]
        )
    except Exception:
        return False


def _zoo_supports_new_vlm_fast_inference(model_types):
    """Only Gemma-4 Unified / Muse Glimmer loads probe the zoo; every other model passes."""
    unified = any(t in ("gemma4_unified", "gemma4_unified_text") for t in model_types)
    muse = any(t in ("muse_glimmer", "muse_glimmer_text") for t in model_types)
    if not (unified or muse):
        return True
    try:
        from types import SimpleNamespace
        from unsloth_zoo.empty_model import _is_gemma4_config, get_model_layer_config

        if unified and not _is_gemma4_config(SimpleNamespace(model_type = "gemma4_unified")):
            return False
        if muse and (
            "model.vision_tower.layers.{kk}.attn.proj"
            not in get_model_layer_config()["vision_layers"]
        ):
            return False
        return True
    except Exception:
        return False


# Need an unsloth_zoo that rebuilds MoE blocks from vLLM.
VLLM_ZOO_MOE_VLM = ("qwen3_5_moe", "gemma4", "gemma4_text")
# Dense Gemma-4 (E2B / E4B) needs a zoo that turns vLLM's audio profiling off (audio limit 0).
VLLM_DENSE_NEEDS_ZOO_VLM = ("gemma4", "gemma4_text")


def _zoo_supports_dense_gemma4_fast_inference():
    # Older unsloth_zoo leaves the clipped vision linears of dense Gemma-4 clamping at +-inf.
    try:
        from unsloth_zoo.empty_model import get_model_layer_config
        return (
            "model.vision_tower.encoder.layers.{kk}.self_attn.q_proj.input_min"
            in get_model_layer_config()["vision_layers"]
        )
    except Exception:
        return False


def _deepseek_v41_fast_inference_check(
    config,
    load_in_4bit = False,
    load_in_8bit = False,
):
    """Raise before vLLM allocates when fast_inference cannot share this DeepSeek-V4.1 load with vLLM."""
    try:
        from unsloth_zoo.vllm_deepseek_v41 import deepseek_v41_fast_inference_refusal
    except Exception:
        raise NotImplementedError(
            "Unsloth: DeepSeek-V4.1 fast_inference needs a newer unsloth_zoo "
            "(`pip install --upgrade unsloth_zoo`), or set fast_inference = False."
        )
    reason = deepseek_v41_fast_inference_refusal(
        config, load_in_4bit = load_in_4bit, load_in_8bit = load_in_8bit
    )
    if reason is not None:
        raise NotImplementedError(
            f"Unsloth: fast_inference = True cannot share DeepSeek-V4.1 with vLLM: {reason}.\n"
            "Load a 16-bit (BF16) copy with load_in_4bit = False and fast_inference = True, "
            "or set fast_inference = False."
        )


def _is_sparse_moe_config(config):
    text_config = getattr(config, "text_config", None) or config
    return bool(
        getattr(text_config, "num_experts", None)
        or getattr(text_config, "num_local_experts", None)
        or getattr(text_config, "n_routed_experts", None)
        or getattr(text_config, "enable_moe_block", False)
    )


def _fp8_moe_fast_inference_refusal(config):
    """Refusal reason for FP8 sparse MoE + fast_inference, else None (old zoo shares no FP8 experts)."""
    try:
        from unsloth_zoo.empty_model import fp8_moe_checkpoint_scheme
    except Exception:
        fp8_moe_checkpoint_scheme = None
    if fp8_moe_checkpoint_scheme is not None:
        scheme = fp8_moe_checkpoint_scheme(config)
        if scheme is None or scheme[0]:
            return None
        return scheme[1]
    text_config = getattr(config, "text_config", None) or config
    if not (
        _is_sparse_moe_config(config)
        or getattr(text_config, "num_local_experts", None)
        or getattr(text_config, "n_routed_experts", None)
    ):
        return None
    quant = getattr(config, "quantization_config", None) or getattr(
        text_config, "quantization_config", None
    )
    if not quant:
        return None
    if not isinstance(quant, dict):
        quant = quant.to_dict() if hasattr(quant, "to_dict") else dict(vars(quant))
    method = str(quant.get("quant_method", "")).lower()
    if "fp8" not in method or method.startswith("mx"):
        return None
    # Experts left unquantized by the checkpoint stay 16-bit in vLLM and are shared as before.
    skipped = [
        entry
        for key in ("modules_to_not_convert", "ignore", "ignored_layers", "exclude_modules")
        for entry in (quant.get(key, None) or ())
    ]
    if any(
        isinstance(entry, str) and re.search(r"(^|[.:*])experts($|[.$*])", entry)
        for entry in skipped
    ):
        return None
    return "this unsloth_zoo cannot share FP8 MoE experts with vLLM (upgrade unsloth_zoo)"


def _zoo_supports_qwen4_exp_fast_inference():
    # Older unsloth_zoo cannot map vLLM's hyper-connection, PLE and QSA weights onto the training model.
    try:
        from unsloth_zoo.vllm_qwen4_exp import is_qwen4_exp_config  # noqa: F401
        return True
    except Exception:
        return False


def _zoo_supports_qwen4_moe_fast_inference():
    try:
        from unsloth_zoo.vllm_qwen4_exp import qwen4_moe_vllm_engine_args  # noqa: F401
        return True
    except Exception:
        return False


def _zoo_supports_moe_fast_inference():
    # Older unsloth_zoo releases leave every expert a 1-wide placeholder in the training model.
    try:
        from unsloth_zoo.empty_model import extract_moe_layers  # noqa: F401
        return True
    except Exception:
        return False


VLLM_NON_LORA_VLM = [
    "mllama",
]
PRE_COMPILE_INFERENCE = [
    "gpt_oss",
]

from transformers import GenerationConfig, CompileConfig, AutoConfig

try:
    from transformers import PreTrainedConfig
    PretrainedConfig = PreTrainedConfig
except:
    from transformers import PretrainedConfig

HAS_TORCH_DTYPE = "torch_dtype" in PretrainedConfig.__doc__

_compile_config = CompileConfig(
    fullgraph = False,
    dynamic = None,
    mode = "reduce-overhead",
)
_compile_config.disable = True  # Must set manually

# Eager decode skips compiled regions (UNSLOTH_EAGER_DECODE=0 opts out); UNSLOTH_COMPILE_DECODE=1 opts
# into CUDA graphs. Off by default: each new shape compiles for 35-130 s.
COMPILE_DECODE_MODELS = ("qwen3_5", "qwen3_5_moe", "gpt_oss")
# gpt-oss decode only traces as one CUDA graph with unsloth_zoo's routed experts patch.
_COMPILE_DECODE_NEEDS_ZOO = {"gpt_oss": "unsloth_zoo.temporary_patches.gpt_oss_routed"}
_decode_compile_config = CompileConfig(
    fullgraph = False,
    dynamic = None,
    mode = "reduce-overhead",
)
try:
    from unsloth_zoo.temporary_patches.utils import unsloth_decode_compile
except ImportError:
    unsloth_decode_compile = None
try:
    from unsloth_zoo.temporary_patches.utils import unsloth_eager_decode
except ImportError:
    unsloth_eager_decode = None


def _is_decode_compile_model(model):
    config = model.config
    model_types = (
        getattr(config, "model_type", None),
        getattr(getattr(config, "text_config", None), "model_type", None),
    )
    for mt in model_types:
        if not isinstance(mt, str) or mt.removesuffix("_text") not in COMPILE_DECODE_MODELS:
            continue
        needs = _COMPILE_DECODE_NEEDS_ZOO.get(mt.removesuffix("_text"))
        return needs is None or _zoo_module_available(needs)
    return False


@functools.lru_cache(maxsize = None)
def _zoo_module_available(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _eager_decodes(model):
    # Eager decode steps skip Unsloth's compiled regions (zoo `unsloth_eager_decode`).
    if unsloth_eager_decode is None or os.environ.get("UNSLOTH_EAGER_DECODE", "1") == "0":
        return False
    return _is_decode_compile_model(model) and "forward" not in model.__dict__


_NO_FORWARD = object()


class _EagerDecodeSteps:
    """One generate() call. Each eager decode step (one new token per row) runs inside zoo's
    `unsloth_eager_decode()`, so compiled regions call their eager originals; prefill and
    a compiled decode step are unchanged."""

    def __init__(self, model):
        self.model = model
        self.forward = model.forward

    def _forward(self, *args, **kwargs):
        if not torch.compiler.is_compiling():
            ids = kwargs.get("input_ids")
            if ids is None:
                ids = kwargs.get("inputs_embeds")
            if ids is not None and ids.dim() >= 2 and ids.shape[1] == 1:
                with unsloth_eager_decode():
                    return self.forward(*args, **kwargs)
        return self.forward(*args, **kwargs)

    def __enter__(self):
        # transformers reads signature(self.forward), so the stand-in must present the real one.
        step = self._forward

        @functools.wraps(self.forward)
        def forward(*args, **kwargs):
            return step(*args, **kwargs)

        self._previous = self.model.__dict__.get("forward", _NO_FORWARD)
        self.model.forward = forward
        return self

    def __exit__(self, *exc):
        if self._previous is _NO_FORWARD:
            del self.model.forward
        else:
            self.model.forward = self._previous
        return False


try:
    from unsloth_zoo.decode_graph_state import (
        graph_generate as _zoo_graph_generate,
        graph_decode_step as _zoo_graph_decode_step,
    )
except ImportError:
    _zoo_graph_generate = _zoo_graph_decode_step = None


def _one_token_step(kwargs):
    ids = kwargs.get("input_ids")
    if ids is None:
        ids = kwargs.get("inputs_embeds")
    return isinstance(ids, torch.Tensor) and ids.dim() >= 2 and ids.shape[1] == 1


class _GraphDecodeSteps(_EagerDecodeSteps):
    """One generate() call over a static cache with decode CUDA graphs on: each one-token decode
    step replays a captured graph of the step the eager path runs (_generic_decode_graphs), else
    runs as before (inside `unsloth_eager_decode()` for the models that compile their decode)."""

    rows = None
    caller_mask = None
    attentions = False

    def __init__(
        self,
        model,
        generate_kwargs = None,
    ):
        super().__init__(model)
        self.eager_decodes = _eager_decodes(model)
        # Finished rows leave the decode batch (multiples of 8 rows); only for plain generate() calls.
        self.rows = (
            _decode_row_compaction.RowCompactor(model, generate_kwargs)
            if generate_kwargs is not None
            else None
        )
        # Diagnostic: =1 graphs the eager originals of compiled regions (not what eager decode runs).
        self.eager_regions = self.eager_decodes or (
            os.environ.get("UNSLOTH_DECODE_GENERIC_GRAPHS_EAGER_REGIONS", "0") == "1"
        )
        # Set by generate() after the call: keep the graphs and their cache for the next call.
        self.keep = False
        self.caches = _generic_decode_graphs.reuse_kept_cache(model)
        self.caller_mask = (generate_kwargs or {}).get("attention_mask")
        self.attentions = _wants_attentions(model, generate_kwargs or {})

    def _forward(self, *args, **kwargs):
        # zoo picks its graph-safe decode kernels (gpt-oss dense sink attention, routed MoE below sm80) for
        # one-token steps in this scope: the eager warm-up, the capture and every eager step agree.
        if _zoo_graph_decode_step is not None and _one_token_step(kwargs):
            with _zoo_graph_decode_step():
                return self._graph_forward(*args, **kwargs)
        return self._graph_forward(*args, **kwargs)

    def _graph_forward(self, *args, **kwargs):
        if self.rows is not None and not args and not torch.compiler.is_compiling():
            live = self.rows.step(kwargs)
            if live is not None:
                return self.rows.expand(self._graph_step(**live))
        return self._graph_step(*args, **kwargs)

    def _graph_step(self, *args, **kwargs):
        if not args and not torch.compiler.is_compiling():
            # Compiled regions stay compiled unless this model's eager decode leaves them: a
            # different kernel mix rounds differently and greedy tokens drift after a few dozen steps.
            out = _generic_decode_graphs.decode_step(
                self.model,
                self.forward,
                kwargs,
                unsloth_eager_decode if self.eager_regions else None,
            )
            if out is not None:
                return out
        if self.eager_decodes:
            return super()._forward(*args, **kwargs)
        return self.forward(*args, **kwargs)

    def __enter__(self):
        _generic_decode_graphs.begin(self.model, self.caller_mask, self.attentions)
        try:
            if self.rows is not None:
                self.rows.install()
            self.caches.__enter__()
        except BaseException:
            _generic_decode_graphs.end(self.model)
            raise
        # Masks are built in prepare_inputs_for_generation, outside the forward: the call-wide scope covers them.
        self._zoo_scope = _zoo_graph_generate() if _zoo_graph_generate is not None else None
        if self._zoo_scope is not None:
            self._zoo_scope.__enter__()
        try:
            return super().__enter__()
        except BaseException:
            if self._zoo_scope is not None:
                self._zoo_scope.__exit__(None, None, None)
            self.caches.__exit__(None, None, None)
            if self.rows is not None:
                self.rows.finish()
            # Undoes begin(): its ring scope patches the sliding cache classes until a matching end().
            _generic_decode_graphs.end(self.model)
            raise

    def __exit__(self, *exc):
        try:
            return super().__exit__(*exc)
        finally:
            if self._zoo_scope is not None:
                self._zoo_scope.__exit__(None, None, None)
            wanted = self.keep and exc[0] is None
            # Not kept unless row compaction hands every layer its full-batch tensors back.
            keep = wanted if self.rows is None else False
            try:
                if self.rows is not None:
                    self.rows.finish(keep = wanted)
                    keep = wanted and self.rows.restorable
            finally:
                self.caches.__exit__(*exc)
                _generic_decode_graphs.end(self.model, keep = keep)


# One-token decode on stock flex is slower than SDPA, but a long prompt must stay on flex (its block mask skips tiles
# a dense mask computes). StaticCache decode steps use _flex_decode where supported, else the non-flex path.
_FLEX_GENERATE_ENV_VAR = "UNSLOTH_FLEX_ATTENTION_GENERATE"
_FLEX_GENERATE_LOCK = threading.Lock()


# Kept outside the model: an RLock in __dict__ breaks deepcopy / pickle.
class _ModelMap:
    def __init__(self):
        self.weak, self.strong = weakref.WeakKeyDictionary(), {}

    def _where(self, model):
        try:
            weakref.ref(model)
            return self.weak, model
        except TypeError:
            return self.strong, id(model)

    def get(
        self,
        model,
        default = None,
    ):
        table, key = self._where(model)
        return table.get(key, default)

    def set(self, model, value):
        table, key = self._where(model)
        table[key] = value

    def pop(self, model):
        table, key = self._where(model)
        table.pop(key, None)


_FLEX_GENERATE_SERIAL = _ModelMap()
_FLEX_GENERATE_ROUTING = _ModelMap()
_NON_FLEX_DECODE = "eager"
# Prompt tokens of a batch x attention heads that run on the decode path: flex would first compile for seconds, again
# per prompt size. RTX 3060 / 5060 Ti: Gemma 3 1B (4 heads) reads up to 1024 tokens faster this way, 4B (8 heads) 512.
# Past that flex wins: 4B took 6% longer at 4 x 250 tokens, 7% at 1500.
_SHORT_PROMPT = 4096


def _flex_generate_configs(model):
    if os.environ.get(_FLEX_GENERATE_ENV_VAR, "0") == "1":
        return []
    config = getattr(model, "config", None)
    if config is None or not _config_prefers_flex_attention(config):
        return []
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if getattr(base, _EXPLICIT_FLEX_ATTR, False) or getattr(model, _EXPLICIT_FLEX_ATTR, False):
        return []
    return [
        c
        for c in _text_attention_configs(config)
        if _config_get(c, "_attn_implementation", None) == "flex_attention"
    ]


def _model_device(model):
    device = getattr(model, "device", None)
    if isinstance(device, torch.device):
        return device
    try:
        return next(model.parameters()).device
    except Exception:
        return None


def _wants_attentions(model, kwargs):
    if kwargs.get("output_attentions") is not None:
        return bool(kwargs["output_attentions"])
    config = kwargs.get("generation_config") or getattr(model, "generation_config", None)
    return bool(getattr(config, "output_attentions", False))


def _generate_routes(model, flex_decode = True):
    """(config, prefill attention, decode attention) per text attention config the generate call switches.
    Flex-preferred configs prefill on flex and decode on flex decode or the non-flex path; other configs of a
    flex-decode model keep their attention for prefill and decode on flex decode. flex_decode=False (attention
    weights requested: flex decode returns none) keeps every decode on its non-flex attention."""
    routes = [(c, "flex_attention", _NON_FLEX_DECODE) for c in _flex_generate_configs(model)]
    config = getattr(model, "config", None)
    if config is None or not flex_decode or not _flex_decode.wanted(_model_device(model)):
        return routes
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if getattr(base, _EXPLICIT_FLEX_ATTR, False) or getattr(model, _EXPLICIT_FLEX_ATTR, False):
        return routes
    seen = {id(c) for c, _, _ in routes}
    out = []
    for c, prefill, decode in routes:
        if _flex_decode.routable(base, c):
            decode = _flex_decode.ATTN_KEY
        out.append((c, prefill, decode))
    for c in _text_attention_configs(config):
        if id(c) in seen:
            continue
        impl = _config_get(c, "_attn_implementation", None)
        if impl in ("sdpa", "eager") and _flex_decode.routable(base, c):
            out.append((c, impl, _flex_decode.ATTN_KEY))
    return out


def _static_cache(cache):
    return cache is not None and bool(getattr(cache, "is_compileable", False))


def _step_query_length(model_inputs):
    if not isinstance(model_inputs, dict):
        return None
    for key in ("inputs_embeds", "input_ids", "decoder_input_ids"):
        x = model_inputs.get(key)
        if isinstance(x, torch.Tensor) and x.dim() >= 2:
            return int(x.shape[1])
    return None


def _prompt_length(*tensors):
    return max(
        (x.shape[1] for x in tensors if isinstance(x, torch.Tensor) and x.dim() >= 2), default = None
    )


class _NonFlexGenerate:
    """Threads are serialised per model: they share one config, switched between mask build and forward."""

    def __init__(
        self,
        model,
        flex_decode = True,
        prompt = None,
    ):
        self.model = model
        self.flex_decode = flex_decode
        # Whole prompt: chunked prefill and continued caches hand prepare_inputs_for_generation only a part of it.
        self.prompt = prompt
        self.active = False
        self.serial = None
        self.base = model.get_base_model() if hasattr(model, "get_base_model") else model

    def _set(
        self,
        decode,
        static = False,
        batch = None,
        prompt = None,
    ):
        state = self.model.__dict__
        if state.get("_unsloth_non_flex_generate_pinned", False):
            decode = True
        for c, prefill, decode_impl in state.get("_unsloth_non_flex_generate_configs", ()):
            value = decode_impl if decode else prefill
            if (
                value == "flex_attention"
                and prompt is not None
                and prompt
                * (batch or 1)
                * (_config_get(c, "num_attention_heads", None) or math.inf)
                <= _SHORT_PROMPT
            ):
                value = _NON_FLEX_DECODE
            # Needs fixed shapes (StaticCache); pays off only under CUDA graphs.
            if value == _flex_decode.ATTN_KEY and not (
                static
                and _flex_decode.batch_ok(batch)
                and (_flex_decode.forced() or _decode_graphs.call_plan() == "graph")
            ):
                value = _NON_FLEX_DECODE if prefill == "flex_attention" else prefill
            if _config_get(c, "_attn_implementation", None) != value:
                _config_set(c, "_attn_implementation", value)

    def _wrap_prepare(self, prepare):
        scope = self

        @functools.wraps(prepare)
        def prepare_inputs_for_generation(*args, **kwargs):
            cache_position = kwargs.get("cache_position")
            if isinstance(cache_position, torch.Tensor) and cache_position.dim() == 1:
                decode = cache_position.shape[0] == 1
            else:
                decode = scope.steps > 0
            scope.steps += 1
            static = _static_cache(get_cache_kwarg(kwargs))
            ids = args[0] if args else kwargs.get("input_ids")
            batch = ids.shape[0] if isinstance(ids, torch.Tensor) and ids.dim() >= 1 else None
            prompt = _prompt_length(ids, kwargs.get("inputs_embeds"), kwargs.get("attention_mask"))
            if scope.prompt is not None:
                prompt = max(prompt or 0, scope.prompt)
            scope._set(decode, static, batch, prompt)
            model_inputs = prepare(*args, **kwargs)
            q_len = _step_query_length(model_inputs)
            if q_len is not None and (q_len == 1) != decode:
                scope._set(q_len == 1, static, batch, prompt)
                model_inputs = prepare(*args, **kwargs)
            return model_inputs

        return prepare_inputs_for_generation

    def __enter__(self):
        state = self.model.__dict__
        with _FLEX_GENERATE_LOCK:
            routed = _FLEX_GENERATE_ROUTING.get(self.base, 0) > 0 or bool(
                _generate_routes(self.model, self.flex_decode)
            )
            serial = None
            if routed:
                serial = _FLEX_GENERATE_SERIAL.get(self.base)
                if serial is None:
                    serial = threading.RLock()
                    _FLEX_GENERATE_SERIAL.set(self.base, serial)
        if serial is not None:
            serial.acquire()
            self.serial = serial
        with _FLEX_GENERATE_LOCK:
            depth = state.get("_unsloth_non_flex_generate", 0)
            if depth == 0:
                configs = _generate_routes(self.model, self.flex_decode)
                if not configs:
                    self._release()
                    return self
                # Parents first: the transformers setter also writes sub-configs.
                saved = [
                    (c, field, _config_get(c, field, None))
                    for c in _iter_attention_configs(self.model.config)
                    for field in ("_attn_implementation", "attn_implementation")
                    if _config_get(c, field, None) is not None
                ]
                state["_unsloth_non_flex_generate_saved"] = saved
                state["_unsloth_non_flex_generate_configs"] = configs
                _FLEX_GENERATE_ROUTING.set(self.base, _FLEX_GENERATE_ROUTING.get(self.base, 0) + 1)
                self.steps = 0
                # PeftModelForCausalLM.generate calls the base model's prepare_inputs_for_generation: wrap both.
                targets = [self.model]
                base = (
                    self.model.get_base_model() if hasattr(self.model, "get_base_model") else None
                )
                if base is not None and base is not self.model:
                    targets.append(base)
                wrapped = []
                for target in targets:
                    prepare = getattr(target, "prepare_inputs_for_generation", None)
                    if prepare is None:
                        continue
                    wrapped.append(
                        (
                            target,
                            "prepare_inputs_for_generation" in target.__dict__,
                            target.__dict__.get("prepare_inputs_for_generation"),
                        )
                    )
                    target.prepare_inputs_for_generation = self._wrap_prepare(prepare)
                if wrapped:
                    state["_unsloth_non_flex_generate_prepare"] = wrapped
                else:
                    state["_unsloth_non_flex_generate_pinned"] = True
                    self._set(True)
            state["_unsloth_non_flex_generate"] = depth + 1
            self.active = True
        return self

    def _release(self):
        if self.serial is not None:
            self.serial.release()
            self.serial = None

    def __exit__(self, *exc):
        if not self.active:
            return False
        try:
            self._restore()
        finally:
            self._release()
        return False

    def _restore(self):
        state = self.model.__dict__
        with _FLEX_GENERATE_LOCK:
            depth = state.get("_unsloth_non_flex_generate", 1) - 1
            state["_unsloth_non_flex_generate"] = depth
            if depth == 0:
                state.pop("_unsloth_non_flex_generate", None)
                if state.pop("_unsloth_non_flex_generate_configs", None) is not None:
                    left = _FLEX_GENERATE_ROUTING.get(self.base, 1) - 1
                    if left > 0:
                        _FLEX_GENERATE_ROUTING.set(self.base, left)
                    else:
                        _FLEX_GENERATE_ROUTING.pop(self.base)
                state.pop("_unsloth_non_flex_generate_pinned", None)
                for target, had, previous in state.pop("_unsloth_non_flex_generate_prepare", ()):
                    if had:
                        target.__dict__["prepare_inputs_for_generation"] = previous
                    else:
                        target.__dict__.pop("prepare_inputs_for_generation", None)
                for c, field, value in state.pop("_unsloth_non_flex_generate_saved", ()):
                    _config_set(c, field, value)


# Flash attention builds no mask for static-cache empty slots: with "1", these models decode on a growing cache, no CUDA graphs.
_FLASH_GENERATE_ENV_VAR = "UNSLOTH_FLASH_ATTENTION_GENERATE"
_FLASH_GENERATE_TURNS = {}


class _FlashGenerateTurn:
    """One thread at a time per config: a switch under another thread's call would break its cache or mask."""

    def __init__(self, config):
        self.config = config

    def __enter__(self):
        with _FLEX_GENERATE_LOCK:
            self.turn = _FLASH_GENERATE_TURNS.setdefault(
                id(self.config), types.SimpleNamespace(lock = threading.Lock(), calls = 0, owner = None)
            )
            self.turn.calls += 1
        try:
            self.turn.lock.acquire()
        except BaseException:
            self._leave()
            raise
        self.turn.owner = threading.get_ident()
        return self

    def _leave(self):
        with _FLEX_GENERATE_LOCK:
            self.turn.calls -= 1
            if self.turn.calls == 0:
                _FLASH_GENERATE_TURNS.pop(id(self.config), None)

    def __exit__(self, *exc):
        self.turn.owner = None
        self.turn.lock.release()
        self._leave()
        return False


def _flash_generate_turn(model):
    config = getattr(model, "config", None)
    with _FLEX_GENERATE_LOCK:
        # Under the lock: a config is only switched while its turn is listed, so an unlisted one reads true.
        turn = _FLASH_GENERATE_TURNS.get(id(config))
        if turn is not None:
            return None if turn.owner == threading.get_ident() else _FlashGenerateTurn(config)
        if config is None or not _uses_flash_attention_for_generation(config):
            return None
    if os.environ.get(_FLASH_GENERATE_ENV_VAR, "0") == "1":
        return None
    with _decode_graphs.generate_scope():
        return _FlashGenerateTurn(config) if _decode_graphs.enabled() else None


class _SdpaGenerate:
    def __init__(self, model, configs):
        self.model, self.configs, self.saved = model, configs, None

    def __enter__(self):
        self.saved = [
            (c, field, _config_get(c, field, None))
            for c in _iter_attention_configs(self.model.config)
            for field in ("_attn_implementation", "attn_implementation")
            if _config_get(c, field, None) is not None
        ]
        text = {id(c) for c in self.configs}
        try:
            # A parent's setter writes its children, so the text configs come last.
            for c, field, value in self.saved:
                if id(c) not in text:
                    _config_set(c, field, value)
            for c in self.configs:
                _config_set(c, "_attn_implementation", "sdpa")
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc):
        for c, field, value in self.saved:
            _config_set(c, field, value)
        return False


def _sdpa_prefill_mask_does_not_fit(model, args, kwargs, input_ids):
    """Over a static cache SDPA prefills with a dense [rows, 1, prompt, keys] mask, which flash attention never builds."""
    try:
        device = model.device
        if device.type != "cuda":
            return False
        rows = _decode_graphs.decode_batch(
            int(input_ids.shape[0]), kwargs, getattr(model, "generation_config", None)
        )
        keys = max(
            _generic_decode_graphs._plan_len(model, args, kwargs),
            getattr(model, "_previous_max_cache_length", -1),
        )
        # The mask, its construction copies and SDPA's float copy, as fsdp2_native._generate_request_bytes counts them.
        need = rows * int(input_ids.shape[1]) * keys * (3 * model.dtype.itemsize + 2)
        # mem_get_info is a slow driver call.
        if need * 16 <= torch.cuda.get_device_properties(device).total_memory:
            return False
        free = torch.cuda.mem_get_info(device)[0]
        free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        # The static cache may take half.
        return need > free // 4
    except Exception:
        return False


def _sdpa_generate_for_graphs(model, args, kwargs, input_ids):
    if os.environ.get(_FLASH_GENERATE_ENV_VAR, "0") == "1":
        return None
    if os.environ.get("UNSLOTH_DISABLE_STATIC_GENERATION", "0") != "0":
        return None
    generation_config = kwargs.get("generation_config") or getattr(model, "generation_config", None)
    if any(
        (kwargs[k] if k in kwargs else getattr(generation_config, k, None)) is not None
        for k in ("assistant_model", "prompt_lookup_num_tokens", "assistant_early_exit")
    ):
        return None
    if (
        kwargs.get("cache") is not None
        or kwargs.get("past_key_values") is not None
        or kwargs.get("cache_implementation") is not None
        or kwargs.get("synced_gpus")
        or _wants_attentions(model, kwargs)
        or getattr(model, "_unsloth_bfloat16_mixed_precision", False)
    ):
        return None
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    cls = type(base)
    # Transformers' own classes read the attention from the config in every call; remote code may fix it at load.
    if not any(
        c.__module__.startswith("transformers.models.") and c.__name__ == cls.__name__
        for c in cls.__mro__
    ):
        return None
    config = getattr(base, "config", None)
    if (
        not getattr(cls, "_supports_sdpa", False)
        or not getattr(cls, "_supports_static_cache", getattr(cls, "_can_compile_fullgraph", False))
        or _is_sdpa_excluded(str(getattr(config, "model_type", None) or ""))
    ):
        return None
    configs = [
        c
        for c in _text_attention_configs(config)
        if _config_get(c, "_attn_implementation", None) == "flash_attention_2"
    ]
    if not configs:
        return None
    with _decode_graphs.generate_scope():
        if not _generic_decode_graphs.would_replay(model, args, kwargs, input_ids):
            return None
    if (
        _needs_bidirectional_multimodal_mask(model, kwargs)
        or _sdpa_prefill_mask_does_not_fit(model, args, kwargs, input_ids)
        or _static_cache_does_not_fit(model, input_ids, kwargs)
    ):
        return None
    scope = _SdpaGenerate(model, configs)
    with scope:
        # A sub-config this scope does not cover still names flash attention.
        return None if _uses_flash_attention_for_generation(model.config) else scope


def _compiles_decode(model):
    if unsloth_decode_compile is None:
        return False
    if os.environ.get("UNSLOTH_COMPILE_DECODE", "0") != "1":
        return False
    if os.environ.get("UNSLOTH_COMPILE_DISABLE", "0") in ("1", "partial"):
        return False
    # Mirror transformers' own auto-compile exceptions.
    quantizer = getattr(model, "hf_quantizer", None)
    if quantizer is not None and not getattr(quantizer, "is_compileable", False):
        return False
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict) and ({"cpu", "disk"} & set(map(str, device_map.values()))):
        return False
    return _is_decode_compile_model(model)


def _match_compiled_call(model, compile_decode):
    # CompileConfig equality ignores `disable`, so drop the cached callable when the mode changes.
    if model.__dict__.get("_unsloth_compile_decode", compile_decode) != compile_decode:
        model.__dict__.pop("_compiled_call", None)
        model.__dict__.pop("_last_compile_config", None)
    model._unsloth_compile_decode = compile_decode


def _decode_cache_bucket(length):
    # Round the static cache length up to a power of two (>= 1024) to reuse compiled steps.
    if type(length) is not int or length <= 0:
        return length
    return max(1024, 1 << (length - 1).bit_length())


class _CompileDecodeOnRepeat:
    """One generate() call. Buckets the static cache, and compiles the decode step only for a
    (batch, cache length) this model has decoded before: compiling costs ~30-45 s per new shape,
    more than a whole eager call, so a one-off shape stays on the eager path exactly as before.
    Both hooks sit where transformers decides, so its own batch and length are used."""

    def __init__(self, model):
        self.model = model
        self.compile = False
        self.eager = False
        self.scopes = contextlib.ExitStack()
        self.prepare_static_cache = model._prepare_static_cache
        self.valid_auto_compile_criteria = model._valid_auto_compile_criteria

    def _prepare(self, *args, **kwargs):
        # `max_cache_len` is the third argument on every 5.x release, by keyword since 5.2.
        if "max_cache_len" in kwargs:
            kwargs["max_cache_len"] = _decode_cache_bucket(kwargs["max_cache_len"])
        elif len(args) >= 3:
            args = (*args[:2], _decode_cache_bucket(args[2]), *args[3:])
        cache = self.prepare_static_cache(*args, **kwargs)
        batch_size = kwargs.get("batch_size", args[1] if len(args) > 1 else None)
        key = (batch_size, getattr(cache, "max_cache_len", None))
        seen = getattr(self.model, "_unsloth_decoded_shapes", None)
        if seen is None:
            seen = self.model._unsloth_decoded_shapes = set()
            self.model._unsloth_compiled_batches = {}
        compiled = self.model._unsloth_compiled_batches.setdefault(key[1], set())
        # After two batch sizes compile at a length, Dynamo marks batch dynamic for sizes >= 2; skip warm-up
        self.compile = key in seen or (
            type(batch_size) is int and batch_size >= 2 and len(compiled) >= 2
        )
        seen.add(key)
        self.compiled, self.batch_size = compiled, batch_size
        return cache

    def _criteria(self, *args, **kwargs):
        if self.eager or not self.compile or not self.valid_auto_compile_criteria(*args, **kwargs):
            return False
        self.compiled.add(self.batch_size)
        self.scopes.enter_context(unsloth_decode_compile())
        return True

    def __enter__(self):
        self.model._prepare_static_cache = self._prepare
        self.model._valid_auto_compile_criteria = self._criteria
        return self

    def __exit__(self, *exc):
        del self.model._prepare_static_cache
        del self.model._valid_auto_compile_criteria
        self.scopes.close()
        return False


try:
    torch_compiler_set_stance = torch.compiler.set_stance
except:
    torch_compiler_set_stance = None

try:
    from unsloth_zoo.temporary_patches.utils import unsloth_reset_inference_runs
except ImportError:
    # Older unsloth_zoo: each compiled module counts its own inference forwards.
    def unsloth_reset_inference_runs():
        for name, module in list(sys.modules.items()):
            if (
                name.startswith("unsloth_compiled_module_")
                and type(getattr(module, "INFERENCE_RUNS", None)) is int
            ):
                module.INFERENCE_RUNS = 0


# Image and video only: get_block_sequence_ids_for_mask blocks token types 1 and 2.
_MEDIA_GENERATE_KWARGS = ("pixel_values", "pixel_values_videos")
_MEDIA_TOKEN_TYPES = (1, 2)
# Either name marks the overlay: the first from transformers 5.10, the second 5.17.
_BIDIRECTIONAL_MASK_BUILDERS = (
    "get_block_sequence_ids_for_mask",
    "create_masks_for_vision_model",
)
# Gemma 3 names it token_type_ids, Gemma 4 mm_token_type_ids.
_TOKEN_TYPE_KWARGS = ("mm_token_type_ids", "token_type_ids")
# Only these preallocate; offloaded and quantized caches still grow per step.
try:
    from transformers.generation.configuration_utils import (
        ALL_STATIC_CACHE_IMPLEMENTATIONS as _STATIC_CACHE_IMPLEMENTATIONS,
    )
except ImportError:
    _STATIC_CACHE_IMPLEMENTATIONS = (
        "static",
        "offloaded_static",
        "sliding_window",
        "hybrid",
        "hybrid_chunked",
        "offloaded_hybrid",
        "offloaded_hybrid_chunked",
    )


def _overlay_is_configured(model):
    """Mirror upstream: Gemma 4 overlays only when the text config says "vision"
    (E2B and E4B leave it None), while Gemma 3 sets it False and overlays anyway.
    The token-type argument of create_masks_for_generate tells them apart.
    """
    builder = getattr(type(model), "create_masks_for_generate", None)
    if builder is None:
        return True
    try:
        params = inspect.signature(builder).parameters
    except (TypeError, ValueError):
        return True
    if "mm_token_type_ids" not in params:
        return True
    config = getattr(model, "config", None)
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    return getattr(text_config, "use_bidirectional_attention", None) == "vision"


def _has_media_token_types(kwargs):
    """Media markers in the token-type ids: the signal upstream keys on, and the
    only one an `inputs_embeds` request carries. Text-only prompts emit the ids
    too, so the values decide, not the presence."""
    for name in _TOKEN_TYPE_KWARGS:
        ids = kwargs.get(name)
        if ids is None:
            continue
        try:
            if bool(sum((ids == v).any() for v in _MEDIA_TOKEN_TYPES)):
                return True
        except (AttributeError, TypeError, RuntimeError):
            continue
    return False


def _needs_bidirectional_multimodal_mask(model, kwargs):
    """True when the request carries media and the model overlays a bidirectional
    block on the causal mask (Gemma 3 / 4), which a static cache drops. Qwen2-VL,
    Llava and PaliGemma have no overlay and stay on the static path."""
    module = sys.modules.get(type(model).__module__, None)
    if module is None:
        return False
    if not any(hasattr(module, name) for name in _BIDIRECTIONAL_MASK_BUILDERS):
        return False
    if not _overlay_is_configured(model):
        return False
    if any(kwargs.get(name) is not None for name in _MEDIA_GENERATE_KWARGS):
        return True
    return _has_media_token_types(kwargs)


def _dynamic_cache_choice(kwargs):
    """Cache to force for a media request. Only a static one drops the mask, so a
    growing cache the caller named, like offloaded, is kept along with its budget."""
    requested = kwargs.get("cache_implementation")
    if requested is None and "generation_config" in kwargs:
        requested = getattr(kwargs["generation_config"], "cache_implementation", None)
    if requested is None or requested in _STATIC_CACHE_IMPLEMENTATIONS:
        return "dynamic"
    return requested


@functools.lru_cache(maxsize = None)
def _default_generation_config():
    return GenerationConfig()


@functools.lru_cache(maxsize = None)
def _static_cache_preallocates():
    from transformers import StaticCache
    return "max_batch_size" in inspect.signature(StaticCache.__init__).parameters


def _static_cache_bytes(
    model,
    input_ids,
    kwargs,
    exact = True,
):
    """Bytes the static KV cache transformers preallocates for this call, or None when it cannot
    be sized. Worst case length (prompt + max_new_tokens), whatever length the reply turns out.
    exact = False skips the layer plan and counts every layer full length: an upper bound."""
    from transformers import StaticCache

    config = model.config
    if getattr(config, "is_encoder_decoder", False) or get_cache_kwarg(kwargs) is not None:
        return None
    text_config = config.get_text_config(decoder = True)
    # transformers fills a caller config's unset fields from the model's before its defaults.
    configs = (kwargs.get("generation_config"), getattr(model, "generation_config", None))

    def option(name, default = None):
        if kwargs.get(name) is not None:
            return kwargs[name]
        caller, own = configs
        value = getattr(caller, name, None)
        # transformers 4.x fills unset caller fields with the global default, not None.
        if value is not None and value != getattr(_default_generation_config(), name, None):
            return value
        if getattr(own, name, None) is not None:
            return getattr(own, name)
        return default if value is None else value

    prompt = input_ids.shape[1]
    max_new_tokens = option("max_new_tokens")
    if max_new_tokens is not None:
        length = prompt + max_new_tokens
    elif kwargs.get("max_length") is not None:
        length = kwargs["max_length"]
    else:
        # Upper bound of _prepare_generated_length: a default max_length counts new tokens.
        max_length = option("max_length", 20)
        length = max_length + prompt
        max_positions = getattr(text_config, "max_position_embeddings", None)
        if type(max_positions) is int and max_length <= max_positions:
            length = min(length, max_positions)
    if type(length) is not int:
        return None
    # transformers sizes the cache max_length - 1: the last token is never cached.
    length = max(length - 1, getattr(model, "_previous_max_cache_length", -1))
    if _compiles_decode(model):
        length = _decode_cache_bucket(length)
    copies = max(option("num_beams", 1), option("num_return_sequences", 1))
    if not exact or _static_cache_preallocates():
        # Before transformers 4.56 constructing one allocates it, so count every layer as full.
        tokens = text_config.num_hidden_layers * length
    else:
        # transformers' own layer plan: sliding / chunked windows, shared-KV and linear layers.
        layers = StaticCache(config = text_config, max_cache_len = length).layers
        tokens = sum(
            layer.max_cache_len
            for layer in layers
            if type(getattr(layer, "max_cache_len", None)) is int
        )
    n_heads = text_config.num_attention_heads
    # Heterogeneous configs (Gemma 4, transformers >= 5.15) raise on a global head_dim: take the widest K / V row.
    kv_heads, head_dim = kv_heads_and_head_dim(text_config, n_heads, text_config.hidden_size)
    # MLA (DeepSeek) caches keys of nope + rope dims and values of v_head_dim.
    nope = getattr(text_config, "qk_nope_head_dim", None)
    rope = getattr(text_config, "qk_rope_head_dim", None)
    key_dim = nope + rope if type(nope) is int and type(rope) is int else head_dim
    value_dim = getattr(text_config, "v_head_dim", None) or head_dim
    itemsize = torch.empty((), dtype = model.dtype).element_size()
    return input_ids.shape[0] * copies * kv_heads * (key_dim + value_dim) * itemsize * tokens


def _static_cache_does_not_fit(model, input_ids, kwargs):
    """True when the preallocated static cache would take over half the memory this device has
    left; the rest is for prefill activations and logits. Fails open: unknown keeps static."""
    try:
        device = model.device
        backend = {"cuda": torch.cuda, "xpu": getattr(torch, "xpu", None)}.get(device.type)
        if backend is None:
            return False
        device_map = getattr(model, "hf_device_map", None)
        if isinstance(device_map, dict) and len(set(map(str, device_map.values()))) > 1:
            return False
        # The upper bound settles the common case without building the layer plan (~0.3 ms).
        need = _static_cache_bytes(model, input_ids, kwargs, exact = False)
        if need is None:
            return False
        # mem_get_info is a slow driver call, so caches under 1/16 of the card skip it.
        if need * 16 <= backend.get_device_properties(device).total_memory:
            return False
        free = backend.mem_get_info(device)[0]
        if need <= free // 2:
            return False
        need = _static_cache_bytes(model, input_ids, kwargs)
        if need <= free // 2:
            return False
        # memory_stats is slow, so allocator-held free blocks are read only when needed.
        free += backend.memory_reserved(device) - backend.memory_allocated(device)
    except Exception:
        return False
    if need <= free // 2:
        return False
    logger.warning_once(
        f"Unsloth: A static KV cache for this generate call needs {need / 1024**3:.1f} GB, "
        f"but only {free / 1024**3:.1f} GB is free. Using a dynamic cache instead; "
        "lower max_new_tokens to keep the static cache."
    )
    return True


def _uses_flash_attention_for_generation(config):
    language_config_names = (
        "text_config",
        "llm_config",
        "decoder_config",
        "language_config",
        "thinker_config",
        "talker_config",
        "decoder",
        "generator",
    )
    non_language_config_names = (
        "vision_config",
        "audio_config",
        "vision_encoder_config",
        "audio_encoder_config",
        "encoder_config",
        "text_encoder",
    )

    def _mapping_uses_flash_attention(attn_implementation):
        if not isinstance(attn_implementation, dict):
            return _is_flash_attention_requested(attn_implementation)
        language_implementations = [
            implementation
            for config_name, implementation in attn_implementation.items()
            if config_name not in ("", *non_language_config_names) and implementation is not None
        ]
        if language_implementations:
            return any(map(_is_flash_attention_requested, language_implementations))
        return _is_flash_attention_requested(attn_implementation.get(""))

    def _get_text_config(current_config):
        get_text_config = _config_get(current_config, "get_text_config", None)
        if not callable(get_text_config):
            return None
        try:
            return get_text_config()
        except Exception:
            return None

    language_configs = []
    pending_configs = [config]
    visited_config_ids = set()
    while pending_configs:
        current_config = pending_configs.pop()
        if id(current_config) in visited_config_ids:
            continue
        visited_config_ids.add(id(current_config))

        text_config = _get_text_config(current_config)
        if (
            text_config is not None
            and text_config is not current_config
            and all(text_config is not item for item in language_configs)
        ):
            language_configs.append(text_config)

        nested_config_names = list(language_config_names)
        declared_sub_configs = _config_get(current_config, "sub_configs", None)
        if isinstance(declared_sub_configs, dict):
            nested_config_names.extend(
                config_name
                for config_name in declared_sub_configs
                if config_name not in nested_config_names
            )
        for config_name in nested_config_names:
            nested_config = _config_get(current_config, config_name, None)
            if nested_config is None or nested_config is current_config:
                continue
            pending_configs.append(nested_config)
            nested_text_config = _get_text_config(nested_config)
            if (
                config_name in language_config_names
                and (nested_text_config is None or nested_text_config is nested_config)
                and all(nested_config is not item for item in language_configs)
            ):
                language_configs.append(nested_config)

    language_implementations = [
        _config_get(language_config, config_field, None)
        for language_config in language_configs
        for config_field in ("_attn_implementation", "attn_implementation")
    ]
    language_implementations = [
        implementation for implementation in language_implementations if implementation is not None
    ]
    if language_implementations:
        return any(map(_mapping_uses_flash_attention, language_implementations))

    return any(
        _mapping_uses_flash_attention(_config_get(config, config_field, None))
        for config_field in ("_attn_implementation", "attn_implementation")
    )


def _clear_generation_caches(model):
    # The StaticCache decode graphs keep for the next call stays. Guarded: tests exec this function alone.
    graphs = globals().get("_generic_decode_graphs")
    kept = graphs.kept_cache(model) if graphs is not None else None
    for name, module in model.named_modules():
        if hasattr(module, "_flex_attention_cache"):
            try:
                del module._flex_attention_cache
            except:
                pass
        # Solves AttributeError: 'SlidingWindowLayer' object has no attribute 'max_batch_size'.
        if kept is not None and module.__dict__.get("_cache") is kept:
            continue
        if hasattr(module, "_cache") and "cache_utils" in str(module._cache.__class__):
            try:
                del module._cache
            except:
                pass


def unsloth_base_fast_generate(self, *args, **kwargs):
    # Guarded: tests exec this function alone.
    _turn = globals().get("_flash_generate_turn")
    _turn = _turn and _turn(self)
    if _turn:
        with _turn:
            return unsloth_base_fast_generate(self, *args, **kwargs)

    if len(args) != 0:
        input_ids = args[0]
    elif "input_ids" in kwargs:
        input_ids = kwargs["input_ids"]
    elif "input" in kwargs:
        input_ids = kwargs["input"]
    elif "input_features" in kwargs:
        input_ids = kwargs["input_features"]
    elif "inputs_embeds" in kwargs:
        # Canonical HF name for embedding inputs (e.g. multimodal generate).
        input_ids = kwargs["inputs_embeds"]
    elif "input_embeds" in kwargs:
        input_ids = kwargs["input_embeds"]
    elif "inputs" in kwargs:
        input_ids = kwargs["inputs"]
    else:
        key = next(iter(kwargs.keys()))
        if type(kwargs[key]) is not torch.Tensor:
            raise TypeError("Unsloth: You need to pass in input_ids to .generate!")
        input_ids = kwargs[key]
    assert type(input_ids) is torch.Tensor
    bsz = input_ids.shape[0]

    FastBaseModel.for_inference(self)
    _router_logits_off_for_generate(self, kwargs)
    dtype = _get_dtype(dtype_from_config(self.config))
    # Stamped by from_pretrained: the env var stays "1" after one float32 mixed precision load, so it only answers for unstamped models.
    do_bfloat16_mixed_precision = getattr(self, "_unsloth_bfloat16_mixed_precision", None)
    if do_bfloat16_mixed_precision is None:
        do_bfloat16_mixed_precision = os.environ.get("UNSLOTH_BFLOAT16_MIXED_PRECISION", "0") == "1"
    if do_bfloat16_mixed_precision:
        dtype = torch.bfloat16

    # A core built from a sub-config (Qwen3-Omni's thinker) carries no architectures.
    architectures = getattr(self.config, "architectures", None) or [type(self).__name__]
    is_vlm = any(
        x.endswith(("ForConditionalGeneration", "ForVisionText2Text")) for x in architectures
    )
    is_vlm = is_vlm or hasattr(self.config, "vision_config")
    arch = architectures[0]

    # Removing token_type_ids is WRONG for Gemma 3, which uses bidirectional attention.
    if hasattr(self, "generate") and hasattr(self, "forward"):
        keys = inspect.signature(self.forward).parameters.keys()
        if "token_type_ids" not in keys:
            kwargs.pop("token_type_ids", None)

    # Vision processors emit mm_token_type_ids that generate() rejects (Qwen3-VL); unlike logits_to_keep it is an incoming kwarg, so drop it when generate does not accept it.
    if "mm_token_type_ids" in kwargs and not _unsloth_generate_accepts_kwarg(
        self, "mm_token_type_ids"
    ):
        kwargs.pop("mm_token_type_ids", None)

    # VLMs do not allow logits_to_keep, and transformers >= 5.0 sets it itself in generate(), so pre-injecting there is redundant and the arch walk below can pick a key the top-level model rejects. The sentinel is the plain release: this Version() keeps only the leading numeric run and appends ".1" for a suffix, so a "5.0.0.dev0" sentinel would normalize to 5.0.0.1 and send 5.0.0 FINAL down the legacy branch. Prereleases still gate correctly.
    if Version(transformers_version) < Version("5.0.0"):
        global NUM_LOGITS_TO_KEEP
        if arch not in NUM_LOGITS_TO_KEEP:
            m = self
            while hasattr(m, "model"):
                if hasattr(m, "forward"):
                    keys = inspect.signature(m.forward).parameters.keys()
                    if "num_logits_to_keep" in keys:
                        NUM_LOGITS_TO_KEEP[arch] = "num_logits_to_keep"
                        break
                    elif "logits_to_keep" in keys:
                        NUM_LOGITS_TO_KEEP[arch] = "logits_to_keep"
                        break
                m = m.model
            if arch not in NUM_LOGITS_TO_KEEP:
                NUM_LOGITS_TO_KEEP[arch] = None
        key = NUM_LOGITS_TO_KEEP[arch]
        if key is not None and key not in kwargs and _unsloth_generate_accepts_kwarg(self, key):
            kwargs[key] = 1
    else:
        # v5's own injection is guarded by `"logits_to_keep" not in model_kwargs`, so it is a DEFAULT: an explicit caller value survives, and popping unconditionally would rewrite logits_to_keep=0 (full sequence) into 1. Strip only what the strict validator raises on: num_logits_to_keep everywhere (renamed away in v5), and logits_to_keep on the VLMs whose top-level forward does not take it.
        for _logits_kwarg in ("logits_to_keep", "num_logits_to_keep"):
            if _logits_kwarg in kwargs and not _unsloth_generate_accepts_kwarg(self, _logits_kwarg):
                kwargs.pop(_logits_kwarg, None)

    model_eos_token_id = getattr(self.config, "eos_token_id", None)
    if model_eos_token_id is not None and hasattr(model_eos_token_id, "__iter__"):
        model_eos_token_id = model_eos_token_id[0]

    # Encoder-decoders keep their own pad (T5: pad 0, EOS 1), used to infer the encoder mask and pad finished rows.
    default_pad_token_id = model_eos_token_id
    config_pad_token_id = getattr(self.config, "pad_token_id", None)
    is_dia = getattr(self.config, "model_type", None) == "dia"
    if is_dia:
        # Dia's audio pad fills its delay pattern; EOS there breaks the DAC decode (#2560). transformers 5 moved it to decoder_config.
        decoder_pad_token_id = getattr(
            getattr(self.config, "decoder_config", None), "pad_token_id", None
        )
        if decoder_pad_token_id is not None:
            config_pad_token_id = decoder_pad_token_id
    if (is_dia or _is_text_seq2seq_config(self.config)) and config_pad_token_id is not None:
        default_pad_token_id = config_pad_token_id
    _set_generate_param(
        kwargs, "pad_token_id", kwargs.get("pad_token_id", default_pad_token_id), overwrite = False
    )

    try:
        kwargs["pixel_values"] = kwargs["pixel_values"].to(dtype)
    except:
        pass
    try:
        kwargs["pixel_values_videos"] = kwargs["pixel_values_videos"].to(dtype)
    except:
        pass

    # Mixed precision autocast. Stamped by from_pretrained: UNSLOTH_FORCE_FLOAT32 is process wide, so a later load would otherwise decide this model's rollouts.
    forced_float32 = getattr(self, "_unsloth_forced_float32", None)
    if forced_float32 is None:
        forced_float32 = os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1"
    if forced_float32:
        autocaster = torch.autocast(device_type = DEVICE_TYPE_TORCH, dtype = torch.float16)
        dtype = torch.float16
    else:
        # CUDA autocast does not validate its dtype like the CPU/XPU/MPS paths, so autocast(dtype=torch.float32) enters ENABLED instead of becoming a no-op and the compiled graph returns inf/NaN logits. A float32 model has nothing to autocast to, so disable.
        autocaster = torch.autocast(
            device_type = DEVICE_TYPE_TORCH,
            dtype = dtype,
            enabled = dtype in (torch.float16, torch.bfloat16),
        )
    # Prepare LoRA

    # FlashAttention breaks on the forced static cache below (unfilled slots stay unmasked while decoding), so delegate after normalization but before it.
    _clear_generation_caches(self)
    # The caller's cache: transformers 5.24 spells it cache=, past_key_values= is its deprecated alias.
    # Inline, not a helper: tests exec this function's source with a hand-built namespace.
    _caller_cache = kwargs.get("cache")
    if _caller_cache is None:
        _caller_cache = kwargs.get("past_key_values")
    # Custom-code generate (LFM3) raises on any cache field it lists as unsupported; leave them unset.
    # Inline, not a helper: tests exec this function's source with a hand-built namespace.
    unsupported_fields = getattr(self, "_generation_fields_unsupported", None)
    rejects_cache_fields = (
        isinstance(unsupported_fields, dict) and "cache_implementation" in unsupported_fields
    )
    if _uses_flash_attention_for_generation(self.config):
        _on_sdpa = globals().get("_sdpa_generate_for_graphs")
        _on_sdpa = _on_sdpa and _on_sdpa(self, args, kwargs, input_ids)
        if _on_sdpa:
            with _on_sdpa:
                return unsloth_base_fast_generate(self, *args, **kwargs)
        # Pin the literal "dynamic": None is merged back to the model default, and a static cache still arrives via kwargs or the caller's generation_config (TRL); skip it when the caller passed a cache.
        if _caller_cache is None and not rejects_cache_fields:
            _set_generate_param(kwargs, "cache_implementation", "dynamic", force = True)
        prompt_pass = _prompt_compile.PromptPass(self, input_ids, kwargs)
        try:
            with (
                _get_inference_mode_context_manager(self),
                autocaster,
                _lora_fold_generate(self, args, kwargs),
                prompt_pass,
            ):
                return self._old_generate(*args, **kwargs)
        except torch.cuda.OutOfMemoryError:
            if not _generic_decode_graphs.redoable(self, kwargs, graphed = False):
                raise
        finally:
            _clear_generation_caches(self)
        # Outside the handler: its traceback would keep the failed frames allocated.
        _generic_decode_graphs.redo_eagerly(self, graphed = False)
        try:
            with (
                _get_inference_mode_context_manager(self),
                autocaster,
                _lora_fold_generate(self, args, kwargs, retry = True),
                prompt_pass,
            ):
                return self._old_generate(*args, **kwargs)
        finally:
            _clear_generation_caches(self)

    torch._dynamo.mark_static(input_ids, 0)
    torch._dynamo.mark_dynamic(input_ids, 1)
    if "attention_mask" in kwargs:
        torch._dynamo.mark_static(kwargs["attention_mask"], 0)
        torch._dynamo.mark_dynamic(kwargs["attention_mask"], 1)
    if "token_type_ids" in kwargs:
        torch._dynamo.mark_static(kwargs["token_type_ids"], 0)
        torch._dynamo.mark_dynamic(kwargs["token_type_ids"], 1)

    # Fix generation_config: use hybrid if a sliding window was seen, otherwise try static.
    cache_implementation = getattr(self.config, "cache_implementation", None)
    if getattr(self, "_supports_static_cache", getattr(self, "_can_compile_fullgraph", True)):
        if os.environ.get("UNSLOTH_DISABLE_STATIC_GENERATION", "0") == "0":
            cache_implementation = "static"
        elif Version(transformers_version) < Version("4.56.0.dev0"):
            cache_implementation = None
        else:
            cache_implementation = "static"
    else:
        cache_implementation = None
    if cache_implementation is not None:
        swa = getattr(getattr(self.config, "text_config", self.config), "sliding_window", None)
        if (swa == 0 or type(swa) is not int) and (
            getattr(self, "_can_compile_fullgraph", True) is True
        ):
            cache_implementation = "static"
        else:
            if Version(transformers_version) < Version("4.56.0.dev0"):
                cache_implementation = "hybrid"
            else:
                cache_implementation = "static"
    if do_bfloat16_mixed_precision:
        cache_implementation = None
    # transformers refuses a static cache beside the caller's cache or assisted decoding (kwarg or generation config) (#4232).
    generation_config = kwargs.get("generation_config") or getattr(self, "generation_config", None)
    if _caller_cache is not None or any(
        (kwargs[k] if k in kwargs else getattr(generation_config, k, None)) is not None
        for k in ("assistant_model", "prompt_lookup_num_tokens", "assistant_early_exit")
    ):
        cache_implementation = None
    # A static cache drops the media block mask at prefill (#6028); None would be refilled from default.
    force_dynamic_cache = _caller_cache is None and _needs_bidirectional_multimodal_mask(
        self, kwargs
    )
    # A static cache is sized for the longest reply up front, so on a tight or unified memory
    # device it can OOM where a growing cache would not (#2590).
    if not force_dynamic_cache and cache_implementation is not None:
        force_dynamic_cache = _static_cache_does_not_fit(self, input_ids, kwargs)
    # synced_gpus (expert parallel sets it; ZeRO-3 callers too): a rank that finishes first keeps running forwards
    # until every rank is done, past the static cache sized for its own prompt + max_new_tokens (the mask and the
    # keys then disagree by one slot). A growing cache takes those extra steps.
    if not force_dynamic_cache and cache_implementation is not None and kwargs.get("synced_gpus"):
        force_dynamic_cache = True
    if force_dynamic_cache:
        cache_implementation = None
        dynamic_implementation = _dynamic_cache_choice(kwargs)
    if rejects_cache_fields:
        cache_implementation = None
        force_dynamic_cache = False

    compile_decode = (
        cache_implementation == "static"
        and not force_dynamic_cache
        and _compiles_decode(self)
        # transformers compiles only on these devices; elsewhere a bucketed cache only costs memory.
        and getattr(getattr(self, "device", None), "type", None) == "cuda"
        and not kwargs.get("disable_compile", getattr(generation_config, "disable_compile", False))
        and hasattr(self, "_prepare_static_cache")
        and hasattr(self, "_valid_auto_compile_criteria")
        and "_prepare_static_cache" not in self.__dict__
    )
    compile_config = _decode_compile_config if compile_decode else _compile_config
    if _is_decode_compile_model(self):
        _match_compiled_call(self, compile_decode)
    _set_generate_param(
        kwargs,
        "cache_implementation",
        dynamic_implementation if force_dynamic_cache else cache_implementation,
        force = force_dynamic_cache,
    )
    if cache_implementation is not None:
        _set_generate_param(kwargs, "compile_config", compile_config)

    decode_scope = _CompileDecodeOnRepeat(self) if compile_decode else contextlib.nullcontext()
    prompt_pass = _prompt_compile.PromptPass(self, input_ids, kwargs)

    def _eager_scope():
        return _EagerDecodeSteps(self) if _eager_decodes(self) else contextlib.nullcontext()

    def _run(
        scope,
        plan,
        retry = False,
    ):
        with (
            _NonFlexGenerate(
                self,
                flex_decode = not _wants_attentions(self, kwargs),
                prompt = _prompt_length(
                    input_ids, kwargs.get("inputs_embeds"), kwargs.get("attention_mask")
                ),
            ),
            decode_scope,
            scope,
            _decode_graphs.plan_scope(plan),
            _get_inference_mode_context_manager(self),
            autocaster,
            # retry: the eager redo after an OOM runs unfolded.
            _lora_fold_generate(self, args, kwargs, retry = retry),
            prompt_pass,
        ):
            out = self._old_generate(*args, **kwargs)
            if isinstance(scope, _GraphDecodeSteps):
                scope.keep = _generic_decode_graphs.keepable(self, kwargs, out)
            return out

    try:
        with _decode_graphs.generate_scope():
            if cache_implementation == "static" and not force_dynamic_cache and not compile_decode:
                plan = _generic_decode_graphs.plan(self, args, kwargs, input_ids)
            else:
                plan = _generic_decode_graphs.ineligible(self)
            rng = _generic_decode_graphs.rng_state(input_ids.device)
            out_of_memory = False
            try:
                if plan != "graph":
                    output = _run(_eager_scope(), "eager")
                else:
                    output = _run(_GraphDecodeSteps(self, kwargs), "graph")
            except torch.cuda.OutOfMemoryError:
                if not _generic_decode_graphs.redoable(self, kwargs, graphed = plan == "graph"):
                    raise
                out_of_memory = True
            if out_of_memory:
                # Outside the handler: its traceback holds the failed call's frames (cache, graph
                # buffers), which would stay allocated through the redo.
                _generic_decode_graphs.redo_eagerly(self, graphed = plan == "graph")
                _clear_generation_caches(self)
                _generic_decode_graphs.set_rng_state(rng)
                if compile_decode:
                    decode_scope.eager = True
                with _decode_graphs.eager_scope():
                    output = _run(_eager_scope(), "eager", retry = True)
    finally:
        _clear_generation_caches(self)

    return output


_RELEASE_DECODE_ON_TRAIN = "_unsloth_release_decode_on_train"


def _release_decode_graphs_on_train(model):
    """The next model.train() (a trainer resuming) frees the decode graphs and buffers for training, as for_training
    would: an eval loop's generates keep them in between. A flag on the model plus a check in its class's train()
    (installed once per class); eval-mode train(False) calls and other models pass through."""
    cls = type(model)
    if not getattr(cls.train, "_unsloth_release_decode", False):
        original = cls.train

        @functools.wraps(original)
        def train(self, mode = True):
            if mode and self.__dict__.pop(_RELEASE_DECODE_ON_TRAIN, False):
                _decode_graphs.release_for_training(self)
            return original(self, mode)

        train._unsloth_release_decode = True
        cls.train = train
    model.__dict__[_RELEASE_DECODE_ON_TRAIN] = True


def _generate_restoring_training_mode(generate):
    @functools.wraps(generate)
    def restoring(self, *args, **kwargs):
        # Read before generate(): for_inference clears it.
        training = getattr(self, "training", False) is True
        use_gradient_checkpointing = generation_checkpointing_mode(self)
        if training and not use_gradient_checkpointing:
            # Restoring the wrong mode would turn checkpointing off for training: confirm on every module.
            use_gradient_checkpointing = generation_checkpointing_mode(self, refresh = True)
        if not training and not use_gradient_checkpointing:
            attached = fp8_lora_attached(self)
            try:
                return generate(self, *args, **kwargs)
            finally:
                if attached and not fp8_lora_attached(self):
                    reattach_fp8_lora_on_train(self)
        # An eval callback calls model.eval() before generate(): the trainer's next model.train() flips .training back
        # but not checkpointing or use_cache, so those come back here while each module keeps its eval / train mode.
        # Only what for_inference changed and training needs is put back (a full for_training costs a generate loop
        # in an eval callback about 25 ms a call); the GGUF int8 codes are kept through the generate instead.
        state = None if training else eval_generate_state(self)
        if state is not None:
            try:
                with keep_gguf_int8_codes(True):
                    return generate(self, *args, **kwargs)
            finally:
                restore_eval_generate_state(self, state, release_decode = False)
                if _generic_decode_graphs._ATTR in self.__dict__:
                    # Kept decode graphs speed up the next generate of an eval loop; they make way for training
                    # only when it resumes (the trainer's model.train()), not after every generate.
                    _release_decode_graphs_on_train(self)
        modes = None if training else [(m, m.training) for m in self.modules()]
        try:
            return generate(self, *args, **kwargs)
        finally:
            FastBaseModel.for_training(self, use_gradient_checkpointing = use_gradient_checkpointing)
            if modes is not None:
                for m, mode in modes:
                    m.training = mode

    return restoring


def unsloth_nested_fast_generate(self, *args, **kwargs):
    """Per-step sub-model generate() (CSM depth decoder): replays a decode graph kept across frames.
    Relies on the parent's inference mode/autocast; outside a parent call (or with a caller cache) it is stock."""
    if (
        not torch.is_inference_mode_enabled()
        or get_cache_kwarg(kwargs) is not None
        or "cache_implementation" in kwargs
        or kwargs.get("generation_config") is not None
        # FlashAttention builds no mask for unpadded rows, so a static cache's empty slots would be attended.
        or _uses_flash_attention_for_generation(self.config)
    ):
        return self._old_generate(*args, **kwargs)
    input_ids = args[0] if args else kwargs.get("input_ids")
    if not isinstance(input_ids, torch.Tensor):
        return self._old_generate(*args, **kwargs)
    static = dict(kwargs, cache_implementation = "static")
    # As the parent: a static cache would otherwise auto-compile the forward (transformers' compile_config).
    static.setdefault("compile_config", _compile_config)
    with _decode_graphs.generate_scope():
        if _generic_decode_graphs.plan(self, args, static, input_ids) != "graph":
            # Graphs off (kill switch, ROCm, short call): stock call; static eager is 13% slower (T4, csm-1b).
            with _decode_graphs.plan_scope("eager"):
                return self._old_generate(*args, **kwargs)
        scope = _GraphDecodeSteps(self)
        scope.caller_mask = kwargs.get("attention_mask")
        scope.attentions = _wants_attentions(self, kwargs)
        with scope, _decode_graphs.plan_scope("graph"):
            out = self._old_generate(*args, **static)
            scope.keep = _generic_decode_graphs.keepable(self, static, out)
        return out


def _patch_nested_generate(model):
    """CSM: the depth decoder's per-frame generate() through unsloth_nested_fast_generate."""
    depth = getattr(model, "depth_decoder", None)
    if (
        depth is None
        or not hasattr(depth, "generate")
        or not hasattr(depth, "_prepare_static_cache")
    ):
        return
    if getattr(depth.generate, "__name__", "") == "unsloth_nested_fast_generate":
        return
    depth._old_generate = depth.generate
    depth.generate = types.MethodType(unsloth_nested_fast_generate, depth)


# Offline helpers live in loader_utils.py, the shared canonical source.
from .loader_utils import (
    _get_effective_local_files_only,
    _hub_repo_or_local_path,
    _is_offline_related_error,
    _load_pretrained_tokenizer_fast,
    _mark_loaded_revision,
    _offline_aware_load,
)


def _missing_torchvision_error(error = None):
    """True if a VLM processor failed to load due to missing torchvision (#4202). Checks availability directly first, then only the specific torchvision-required error text, not any incidental "torchvision" substring like a model path."""
    import importlib.util

    if importlib.util.find_spec("torchvision") is None:
        return True
    if error is not None:
        error_str = str(error).lower()
        return (
            "requires the torchvision" in error_str or "no module named 'torchvision'" in error_str
        )
    return False


_AUDIO_HEAD_SUFFIXES = (
    "ForCTC",
    "ForTDT",
    "ForAudioClassification",
    "ForSequenceClassification",
    "ForAudioFrameClassification",
    "ForXVector",
)


def _is_audio_head_model(model):
    """A CTC / TDT / audio classification task model, whose head is usually freshly initialized."""
    return type(model).__name__.endswith(_AUDIO_HEAD_SUFFIXES)


def _trainable_head_modules(model):
    """Top-level heads beside the backbone (CTC lm_head / ctc_head, audio classifier / projector) that hold
    unquantized weights. PEFT suffix-matches modules_to_save, so a name the backbone also uses is left out."""
    prefix = getattr(model, "base_model_prefix", None)
    backbone = getattr(model, prefix, None) if prefix else None
    children = [(n, c) for n, c in model.named_children() if next(c.parameters(), None) is not None]
    if backbone is None:
        if not _is_audio_head_model(
            model
        ):  # a bare encoder (WavLMModel) is its own backbone: LoRA only
            return []
        # WhisperForAudioClassification keeps its backbone (a PreTrainedModel) under `encoder`, not base_model_prefix.
        from transformers import PreTrainedModel

        backbone = next((c for _, c in children if isinstance(c, PreTrainedModel)), None)
        if backbone is None:
            return []
    backbone_names = {n.rsplit(".", 1)[-1] for n, _ in backbone.named_modules() if n}
    heads = []
    for name, child in children:
        if child is backbone or name in backbone_names:
            continue
        if any(type(m).__name__ in ("Linear4bit", "Linear8bitLt") for m in child.modules()):
            continue
        heads.append(name)
    return heads


def _is_speech_forward(model):
    """forward reads audio features and no input_ids (Whisper, Canary, Moonshine, wav2vec2, AST)."""
    try:
        params = inspect.signature(type(model).forward).parameters
    except (TypeError, ValueError):
        return False
    return "input_ids" not in params and ("input_features" in params or "input_values" in params)


def _from_pretrained_left_padded(loader, name, **kwargs):
    """`loader.from_pretrained(name, padding_side = "left", ...)`, retried without padding_side when the
    processor forwards it into a sub-model's __init__ (Dia's DacModel, Higgs Audio's tokenizer model).
    The inner tokenizer is set to left padding after loading either way."""
    try:
        return loader.from_pretrained(name, padding_side = "left", **kwargs)
    except TypeError as error:
        if "padding_side" not in str(error):
            raise
        return loader.from_pretrained(name, **kwargs)


def _missing_audio_backend(error):
    """The library an audio processor needed but could not import (Granite Speech and Fun-ASR-Nano
    feature extractors require torchaudio), else None."""
    if not isinstance(error, ImportError):
        return None
    match = re.search(r"requires the (\w+) library", str(error))
    return match.group(1) if match else None


# Only where class defaults are the checkpoint's settings (Step-3.7 hardcodes them remotely).
_NATIVE_DEFAULT_IMAGE_PROCESSOR_TYPES = frozenset({"step3p7"})


def _preprocessor_config_exists(
    load_path,
    token = None,
    cache_dir = None,
    local_files_only = False,
    revision = None,
):
    from transformers.utils import cached_file
    return (
        cached_file(
            load_path,
            "preprocessor_config.json",
            token = token,
            cache_dir = cache_dir,
            local_files_only = local_files_only,
            revision = revision,
            _raise_exceptions_for_missing_entries = False,
        )
        is not None
    )


def _compat_chat_template(
    tokenizer_name,
    token = None,
    cache_dir = None,
    local_files_only = False,
    revision = None,
):
    try:
        from transformers.utils import cached_file

        path = cached_file(
            tokenizer_name,
            "tokenizer-compat/chat_template.jinja",
            token = token,
            cache_dir = cache_dir,
            local_files_only = local_files_only,
            revision = revision,
            _raise_exceptions_for_missing_entries = False,
            _raise_exceptions_for_connection_errors = False,
        )
        if path is None:
            return None
        with open(path, "r", encoding = "utf-8") as f:
            return f.read() or None
    except Exception:
        return None


def _compat_tokenizer_dir(
    tokenizer_name,
    token = None,
    cache_dir = None,
    local_files_only = False,
    revision = None,
):
    """Local folder of a repo's tokenizer-compat/ (a conventional tokenizer.json + Jinja template), else None. Qwen4's
    root tokenizer is tiktoken remote code: without trust_remote_code transformers converts it only from a local
    folder, so a Hub id finds no tokenizer at the root."""
    try:
        from transformers.utils import cached_file

        found = None
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            path = cached_file(
                tokenizer_name,
                f"tokenizer-compat/{name}",
                token = token,
                cache_dir = cache_dir,
                local_files_only = local_files_only,
                revision = revision,
                _raise_exceptions_for_missing_entries = False,
                _raise_exceptions_for_connection_errors = False,
            )
            if name == "tokenizer.json":
                if path is None:
                    return None
                found = os.path.dirname(path)
        return found
    except Exception:
        return None


_REMOTE_TOKENIZER_AUTO_MAP = (
    ("tokenizer_config.json", "AutoTokenizer"),
    ("processor_config.json", "AutoProcessor"),
    ("preprocessor_config.json", "AutoProcessor"),
)


def _remote_tokenizer_import_error(
    tokenizer_name,
    token = None,
    cache_dir = None,
    local_files_only = False,
    revision = None,
):
    try:
        import json

        from transformers.dynamic_module_utils import check_imports, get_relative_imports
        from transformers.utils import cached_file

        kwargs = dict(
            token = token,
            cache_dir = cache_dir,
            local_files_only = local_files_only,
            revision = revision,
            _raise_exceptions_for_missing_entries = False,
            _raise_exceptions_for_connection_errors = False,
        )
        for config_name, key in _REMOTE_TOKENIZER_AUTO_MAP:
            path = cached_file(tokenizer_name, config_name, **kwargs)
            if path is None:
                continue
            with open(path, "r", encoding = "utf-8") as f:
                refs = (json.load(f).get("auto_map") or {}).get(key)
            # AutoTokenizer maps to a [slow, fast] pair whose classes may live in different modules.
            if not isinstance(refs, (list, tuple)):
                refs = [refs]
            # "other/repo--module.Class" lives in another repo; only this repo's code is checked.
            pending = [
                r.rsplit(".", 1)[0]
                for r in refs
                if isinstance(r, str) and "--" not in r and "." in r
            ]
            # transformers checks every relatively imported sibling module, so follow them too.
            seen = set()
            while pending:
                module = pending.pop()
                if module in seen:
                    continue
                seen.add(module)
                module_file = cached_file(
                    tokenizer_name, module.replace(".", "/") + ".py", **kwargs
                )
                if module_file is None:
                    continue
                try:
                    check_imports(module_file)
                except ImportError as error:
                    return error
                pending.extend(get_relative_imports(module_file))
    except Exception:
        return None
    return None


def _usable_compat_tokenizer_dir(
    tokenizer_name,
    trust_remote_code,
    token = None,
    cache_dir = None,
    local_files_only = False,
    revision = None,
):
    kwargs = dict(
        token = token, cache_dir = cache_dir, local_files_only = local_files_only, revision = revision
    )
    if trust_remote_code:
        import_error = _remote_tokenizer_import_error(tokenizer_name, **kwargs)
        if import_error is None:
            return None
    compat_dir = _compat_tokenizer_dir(tokenizer_name, **kwargs)
    if trust_remote_code and compat_dir is not None:
        print(
            f"Unsloth: {tokenizer_name}'s own tokenizer code cannot be imported ({import_error}). "
            "Using its tokenizer-compat/ tokenizer instead: the repo's remote tokenizer and chat "
            "encoding code are not in use."
        )
    return compat_dir


def _native_default_image_processor(
    load_path,
    model_type,
    token = None,
    cache_dir = None,
    local_files_only = False,
    revision = None,
):
    """Image processor transformers registers for the checkpoint's model_type, at class defaults; else None."""
    import transformers
    from transformers import AutoConfig

    try:
        from transformers.models.auto.image_processing_auto import IMAGE_PROCESSOR_MAPPING_NAMES
    except Exception:
        return None
    model_types = [model_type]
    try:
        config = AutoConfig.from_pretrained(
            load_path,
            token = token,
            trust_remote_code = False,
            cache_dir = cache_dir,
            local_files_only = local_files_only,
            revision = revision,
        )
        model_types.insert(0, config.model_type)
    except Exception:
        pass
    for mt in model_types:
        if mt not in _NATIVE_DEFAULT_IMAGE_PROCESSOR_TYPES:
            continue
        names = IMAGE_PROCESSOR_MAPPING_NAMES.get(mt)
        if not names:
            continue
        if isinstance(names, dict):  # transformers 5: {"torchvision": ..., "pil": ...}
            names = [names.get("torchvision"), names.get("pil"), *names.values()]
        elif isinstance(names, str):
            names = [names]
        else:  # transformers 4: (slow, fast)
            names = list(reversed(names))
        for name in names:
            cls = getattr(transformers, name, None) if name else None
            if cls is None:
                continue
            try:
                return cls()
            except Exception:
                continue
    return None


def _construct_vlm_processor_fallback(
    tokenizer_name,
    model_type,
    token,
    trust_remote_code,
    cache_dir = None,
    local_files_only = False,
    revision = None,
):
    """Build a VLM processor manually when AutoProcessor.from_pretrained fails (some VLMs have unresolvable tokenizer_class entries): load the image processor and tokenizer separately and combine. Returns (processor_or_None, error_or_None) so the caller can tell an offline failure (retry from cache) from a genuine one."""
    _fb_err = None
    try:
        from transformers import AutoImageProcessor, AutoConfig
        from transformers.models.auto.processing_auto import PROCESSOR_MAPPING_NAMES
        import json

        load_path = _hub_repo_or_local_path(
            tokenizer_name,
            token = token,
            cache_dir = cache_dir,
            local_files_only = local_files_only,
            revision = revision,
        )
        try:
            image_processor = AutoImageProcessor.from_pretrained(
                load_path,
                token = token,
                trust_remote_code = trust_remote_code,
                cache_dir = cache_dir,
                local_files_only = local_files_only,
                revision = revision,
            )
        except Exception as _ip_err:
            # Only a missing preprocessor_config.json (local or Hub); a present-but-broken one keeps its error.
            if (
                _is_offline_related_error(_ip_err)
                or _missing_torchvision_error(_ip_err)
                or _preprocessor_config_exists(
                    load_path,
                    token = token,
                    cache_dir = cache_dir,
                    local_files_only = local_files_only,
                    revision = revision,
                )
            ):
                raise
            image_processor = _native_default_image_processor(
                load_path,
                model_type,
                token = token,
                cache_dir = cache_dir,
                local_files_only = local_files_only,
                revision = revision,
            )
            if image_processor is None:
                raise
        # Load the tokenizer via PreTrainedTokenizerFast, bypassing the tokenizer_class check and resolving the cached snapshot first so transformers does not call model_info (#7481).
        try:
            tok = _load_pretrained_tokenizer_fast(
                tokenizer_name,
                padding_side = "left",
                token = token,
                trust_remote_code = trust_remote_code,
                cache_dir = cache_dir,
                local_files_only = local_files_only,
                revision = revision,
            )
        except Exception:
            _compat_dir = _usable_compat_tokenizer_dir(
                tokenizer_name,
                trust_remote_code,
                token = token,
                cache_dir = cache_dir,
                local_files_only = local_files_only,
                revision = revision,
            )
            if _compat_dir is None:
                raise
            tok = _load_pretrained_tokenizer_fast(_compat_dir, padding_side = "left")
        # Read tokenizer_config.json for special tokens: prefer the local file (offline / local checkpoint dir), else hf_hub_download with local_files_only forwarded.
        try:
            import json as _json

            tok_config = None
            _local_cfg = os.path.join(tokenizer_name, "tokenizer_config.json")
            if os.path.isdir(tokenizer_name):
                # Local dir: read directly, so a missing file raises a clear FileNotFoundError rather than letting hf_hub_download treat the path as a repo id.
                if os.path.exists(_local_cfg):
                    with open(_local_cfg, "r", encoding = "utf-8") as f:
                        tok_config = _json.load(f)
                else:
                    raise FileNotFoundError(
                        f"tokenizer_config.json not found in local directory: {tokenizer_name}"
                    )
            else:
                from huggingface_hub import hf_hub_download
                config_path = hf_hub_download(
                    tokenizer_name,
                    "tokenizer_config.json",
                    token = token,
                    cache_dir = cache_dir,
                    revision = revision,
                    local_files_only = local_files_only,
                )
                with open(config_path, "r", encoding = "utf-8") as f:
                    tok_config = _json.load(f)
            for key in (
                "image_token",
                "image_start_token",
                "image_end_token",
                "image_thumbnail",
                "video_token",
            ):
                if key in tok_config and not hasattr(tok, key):
                    setattr(tok, key, tok_config[key])
                    id_key = key + "_id" if not key.endswith("_id") else key
                    token_id = tok.convert_tokens_to_ids(tok_config[key])
                    if not hasattr(tok, id_key):
                        setattr(tok, id_key, token_id)
        except Exception as _e:
            _fb_err = _e  # remember (non-fatal here); surfaced only if no processor is built

        # Find the processor class by model_type first: it may be a sub-model type ("lfm2" not "lfm2_vl"), so fall back to the top-level config.model_type, which often has the mapping.
        proc_class_name = PROCESSOR_MAPPING_NAMES.get(model_type)
        if proc_class_name is None:
            try:
                config = AutoConfig.from_pretrained(
                    load_path,
                    token = token,
                    trust_remote_code = trust_remote_code,
                    cache_dir = cache_dir,
                    local_files_only = local_files_only,
                    revision = revision,
                )
                proc_class_name = PROCESSOR_MAPPING_NAMES.get(config.model_type)
            except Exception as _e:
                _fb_err = _e  # surface a network/cache miss so the offline retry can fire

        if proc_class_name is not None:
            import transformers
            proc_class = getattr(transformers, proc_class_name, None)
            if proc_class is not None:
                proc_kwargs = {"image_processor": image_processor, "tokenizer": tok}
                # Qwen3-VL-style processors (Qwen4 MoE) refuse a missing video_processor.
                _get_attributes = getattr(proc_class, "get_attributes", None)
                _attributes = (
                    _get_attributes()
                    if callable(_get_attributes)
                    else getattr(proc_class, "attributes", ())
                )
                if "video_processor" in _attributes:
                    from transformers import AutoVideoProcessor
                    proc_kwargs["video_processor"] = AutoVideoProcessor.from_pretrained(
                        load_path,
                        token = token,
                        cache_dir = cache_dir,
                        local_files_only = local_files_only,
                        revision = revision,
                    )
                processor = proc_class(**proc_kwargs)
                if not getattr(processor, "chat_template", None) and getattr(
                    tok, "chat_template", None
                ):
                    processor.chat_template = tok.chat_template
                return processor, None
    except Exception as _e:
        _fb_err = _e
    return None, _fb_err


def _mxfp4_lora_keeps_experts_packed(
    quant_method,
    full_finetuning = False,
    device_map = None,
    model_name = None,
    max_memory = None,
    revision = None,
    variant = None,
    cache_dir = None,
    subfolder = None,
    local_files_only = False,
    token = None,
    use_safetensors = None,
    num_layers = None,
):
    """Use unsloth_zoo's packed MXFP4 experts for LoRA: native matmul_ogs has no backward.

    Off for full finetuning, UNSLOTH_MXFP4_KEEP_PACKED=0, or CPU / disk offload (zoo would
    dequantize every expert to 16 bit); "auto" maps offload if the checkpoint exceeds free memory."""
    # In-memory configs carry the QuantizationMethod enum; str() is "QuantizationMethod.MXFP4".
    quant_method = getattr(quant_method, "value", quant_method)
    if full_finetuning or str(quant_method).lower() != "mxfp4":
        return False
    if device_map is not None and not isinstance(device_map, (dict, str)):
        device_map = str(device_map)
    if device_map is None:
        try:
            import torch
            device_map = str(getattr(torch, "get_default_device", lambda: "cpu")())
        except Exception:
            device_map = "cpu"
    # zoo sees offload only after config build, so check maps here; any cpu or disk entry unpacks experts
    if isinstance(device_map, dict) and any(
        str(value).split(":")[0] in ("cpu", "disk") for value in device_map.values()
    ):
        return False
    if isinstance(device_map, str) and device_map.split(":")[0] in ("cpu", "disk"):
        return False
    try:
        import sys
        from unsloth_zoo.temporary_patches.mxfp4 import keep_mxfp4_experts_packed
        zoo_mxfp4 = sys.modules["unsloth_zoo.temporary_patches.mxfp4"]
    except Exception:
        return False
    # Reset the zoo offload flag: it belongs to the previous load, and this load is judged above and below
    offloads = getattr(zoo_mxfp4, "_LOAD_OFFLOADS", None)
    if isinstance(offloads, list) and offloads:
        offloads[0] = False
    try:
        if not keep_mxfp4_experts_packed():
            return False
    except Exception:
        return False
    if isinstance(device_map, str) and device_map in (
        "auto",
        "balanced",
        "balanced_low_0",
        "sequential",
    ):
        # infer_auto_device_map spills to CPU / disk when full; unknown sizes stay packed.
        try:
            import json
            import os
            import torch

            prefix = subfolder.strip("/") + "/" if subfolder else ""

            def with_variant(name):
                # Mirrors transformers' _add_variant.
                if not variant:
                    return name
                parts = name.split(".")
                return ".".join(parts[:-1] + [variant, parts[-1]])

            def weight_bytes(
                files,
                read_index,
                size_of = None,
            ):
                # Only files from_pretrained reads, in its order (not stale shards / original/).
                files = {name.replace(os.sep, "/"): size or 0 for name, size in files}
                formats = [
                    ("model.safetensors", "model.safetensors.index.json"),
                    ("pytorch_model.bin", "pytorch_model.bin.index.json"),
                ]
                for single, index in formats[1:] if use_safetensors is False else formats:
                    single, index = prefix + with_variant(single), prefix + with_variant(index)
                    if single in files:
                        return files[single]
                    if index in files:
                        shards = set(json.loads(read_index(index))["weight_map"].values())
                        # Shards may sit in nested folders a listing does not reach.
                        return sum(
                            files.get(prefix + shard) or (size_of(prefix + shard) if size_of else 0)
                            for shard in shards
                        )
                return 0

            def folder_files(folder):
                root = os.path.join(folder, prefix) if prefix else folder
                if not os.path.isdir(root):
                    return []
                return [
                    (prefix + name, os.path.getsize(os.path.join(root, name)))
                    for name in os.listdir(root)
                    if os.path.isfile(os.path.join(root, name))
                ]

            def folder_size(folder):
                def size(name):
                    path = os.path.join(folder, name)
                    return os.path.getsize(path) if os.path.isfile(path) else 0

                return size

            def folder_index(folder):
                def read(name):
                    with open(os.path.join(folder, name), encoding = "utf-8") as file:
                        return file.read()

                return read

            if os.path.isdir(str(model_name)):
                folder = str(model_name)
                checkpoint_bytes = weight_bytes(
                    folder_files(folder), folder_index(folder), folder_size(folder)
                )
            else:
                try:
                    from huggingface_hub import HfApi, hf_hub_download

                    if local_files_only:
                        raise OSError("local_files_only: no Hub lookup")
                    info = HfApi().model_info(
                        str(model_name), revision = revision, files_metadata = True, token = token
                    )

                    def hub_index(name):
                        path = hf_hub_download(
                            str(model_name),
                            name,
                            revision = revision,
                            cache_dir = cache_dir,
                            token = token,
                        )
                        with open(path, encoding = "utf-8") as file:
                            return file.read()

                    checkpoint_bytes = weight_bytes(
                        [(sibling.rfilename, sibling.size) for sibling in (info.siblings or ())],
                        hub_index,
                    )
                except Exception:
                    # Offline: size the cache; not snapshot_download (fails on unfetched metal/, original/).
                    from huggingface_hub import try_to_load_from_cache

                    folder = None
                    for name in (
                        "model.safetensors",
                        "model.safetensors.index.json",
                        "pytorch_model.bin",
                        "pytorch_model.bin.index.json",
                    ):
                        name = prefix + with_variant(name)
                        path = try_to_load_from_cache(
                            str(model_name), name, cache_dir = cache_dir, revision = revision
                        )
                        if isinstance(path, str):
                            folder = path[: -len(name)]
                            break
                    if folder is None:
                        raise OSError("checkpoint not in the local cache")
                    checkpoint_bytes = weight_bytes(
                        folder_files(folder), folder_index(folder), folder_size(folder)
                    )
            backend = torch.cuda
            if not torch.cuda.is_available() and getattr(torch, "xpu", None) is not None:
                if torch.xpu.is_available():
                    backend = torch.xpu
            probed = backend.is_available() and backend.device_count() > 0
            if max_memory:
                devices = (
                    sorted(
                        {
                            int(key)
                            for key in max_memory
                            if str(key).isdigit() and int(key) < backend.device_count()
                        }
                    )
                    if probed
                    else []
                )
            else:
                devices = list(range(backend.device_count())) if probed else []
            frees = []
            for index in devices:
                try:
                    free = backend.mem_get_info(index)[0]
                except Exception:
                    continue
                budget = max_memory.get(index, max_memory.get(str(index))) if max_memory else None
                if isinstance(budget, str):
                    from accelerate.utils import convert_file_size_to_int
                    budget = convert_file_size_to_int(budget)
                if isinstance(budget, int):
                    free = min(free, budget)
                frees.append(free if max_memory else 0.9 * free)
            # Measured free memory keeps an activation margin; an explicit max_memory is taken as given.
            if device_map != "sequential" and len(frees) > 1 and checkpoint_bytes:
                # get_balanced_memory caps every card but the last at size / n (its buffer left out).
                low_zero = device_map == "balanced_low_0"
                per_card = checkpoint_bytes / (len(frees) - 1 if low_zero else len(frees))
                frees = [
                    free if low_zero and i == 0 else min(free, per_card)
                    for i, free in enumerate(frees[:-1])
                ] + frees[-1:]
            if len(frees) > 1 and checkpoint_bytes and num_layers:
                # Decoder layers are placed whole, so each card but the last can strand up to one layer.
                layer = checkpoint_bytes / num_layers
                frees = [max(0, free - layer) for free in frees[:-1]] + frees[-1:]
            limit = sum(frees)
            if checkpoint_bytes and probed and checkpoint_bytes > limit:
                return False
        except Exception:
            pass
    return True


def _get_total_transformer_layers(model):
    """Best-effort total transformer block count across HF model shapes; None if not determinable, in which case the caller skips the conversion."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    for name in (
        "num_hidden_layers",
        "n_layer",
        "n_layers",
        "num_layers",
    ):
        v = getattr(cfg, name, None)
        if isinstance(v, int) and v > 0:
            return v
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None:
        for name in (
            "num_hidden_layers",
            "n_layer",
            "n_layers",
            "num_layers",
        ):
            v = getattr(text_cfg, name, None)
            if isinstance(v, int) and v > 0:
                return v
    return None


def _in_layers(
    name,
    layers_to_transform,
    layers_pattern = None,
):
    # Lazy, so the first numbered segment wins (the layer, not the expert in "layers.31.mlp.experts.0"); PEFT < 0.20 matched greedily.
    patterns = [layers_pattern] if isinstance(layers_pattern, str) else list(layers_pattern or [])
    match = None
    for pattern in [p for p in patterns if p] or [None]:
        regex = r".*?\.[^.]*\.(\d+)\." if pattern is None else rf"(?:^|.*?\.){pattern}\.(\d+)\."
        match = re.match(regex, name)
        if match is not None:
            break
    if match is None:
        return False
    index = int(match.group(1))
    if isinstance(layers_to_transform, int):
        return index == layers_to_transform
    return index in layers_to_transform


def _outer_layer_stacks(model):
    names = [name.split(".") for name, _ in model.named_modules()]
    numbered = [(name, [i for i in range(2, len(name) - 1) if name[i].isdigit()]) for name in names]
    if not any(len(at) > 1 for _, at in numbered):
        return None
    return sorted({name[at[0] - 1] for name, at in numbered if at})


def _outer_layers_pattern(
    model,
    layers_to_transform,
    layers_pattern = None,
):
    """PEFT < 0.20 reads the last number in a name as the layer, so name the outer stacks ("layers") instead."""
    if not layers_to_transform or layers_pattern:  # PEFT < 0.20 rejects a pattern with []
        return layers_pattern
    from peft import LoraConfig
    from peft.tuners.tuners_utils import check_target_module_exists

    probe = LoraConfig(target_modules = ["proj"], layers_to_transform = [1])
    if check_target_module_exists(probe, "model.layers.1.experts.0.proj"):
        return layers_pattern
    return _outer_layer_stacks(model) or layers_pattern


def _regex_targets_as_names(
    model,
    target_modules,
    layers_to_transform,
    layers_pattern = None,
):
    """PEFT rejects layers_to_transform with a str target_modules, so a regex or "all-linear" becomes the module names it matches in those layers."""
    if layers_to_transform is None or not isinstance(target_modules, str):
        return target_modules
    modules = [name for name, _ in model.named_modules() if name]
    if target_modules.lower() == "all-linear":
        from peft import LoraConfig
        from peft.tuners.tuners_utils import _maybe_include_all_linear_layers

        # Older PEFT expands to leaf names, newer to full names; heads carry no layer index and drop below.
        linear = _maybe_include_all_linear_layers(
            LoraConfig(target_modules = "all-linear"), model
        ).target_modules
        names = [name for name in modules if name in linear or name.rsplit(".", 1)[-1] in linear]
    else:
        names = [name for name in modules if re.fullmatch(target_modules, name)]
    return [name for name in names if _in_layers(name, layers_to_transform, layers_pattern)]


def _target_parameters_in_layers(
    model,
    target_parameters,
    layers_to_transform,
    layers_pattern = None,
):
    """PEFT applies layers_to_transform to target_modules only, so name each targeted parameter inside those layers."""
    if layers_to_transform is None or not target_parameters:
        return target_parameters
    targets = set(target_parameters)
    # On a wrapped model the tensor sits under PEFT's base_layer; name it as PEFT stored it.
    keys = [
        f"{module_name}.{param_name}".replace(".base_layer", "")
        for module_name, module in model.named_modules()
        if module_name
        for param_name, _ in module.named_parameters(recurse = False)
    ]
    keys = [key for key in keys if key in targets or any(key.endswith("." + t) for t in targets)]
    return [key for key in keys if _in_layers(key, layers_to_transform, layers_pattern)] or None


from ._quantization_skip import _architecture_skip_modules, _mamba_ssm_importable  # noqa: F401


def _with_architecture_skip_modules(quantization_config, model_types):
    """Copy of a caller's bitsandbytes config with the architecture skip list merged in; anything else unchanged."""
    extra = _architecture_skip_modules(model_types)
    if quantization_config is None or not extra:
        return quantization_config
    if _bnb_bits_requested(quantization_config) is None:
        return quantization_config
    is_dict = isinstance(quantization_config, dict)
    if is_dict:
        current = quantization_config.get("llm_int8_skip_modules", None)
    else:
        current = getattr(quantization_config, "llm_int8_skip_modules", None)
    # None = transformers' defaults, which an explicit list replaces: start from Unsloth's own list.
    merged = list(SKIP_QUANTIZATION_MODULES) if current is None else list(current)
    missing = [m for m in extra if m not in merged]
    if current is not None and not missing:
        return quantization_config
    merged += missing
    # A pre-quantized bnb checkpoint's own config still wins in transformers.
    if is_dict:
        return {**quantization_config, "llm_int8_skip_modules": merged}
    runtime_config = copy.deepcopy(quantization_config)
    runtime_config.llm_int8_skip_modules = merged
    return runtime_config


def _cast_unquantized_floats(model, dtype):
    """Cast every floating parameter and buffer that is not a quantized weight."""
    for tensor in list(model.parameters()) + list(model.buffers()):
        if not tensor.is_floating_point() or tensor.dtype == dtype:
            continue
        # bitsandbytes packed weights (Params4bit / Int8Params) must not move.
        if (
            hasattr(tensor, "quant_state")
            or hasattr(tensor, "SCB")
            or type(tensor).__name__ in ("Params4bit", "Int8Params")
        ):
            continue
        tensor.data = tensor.data.to(dtype)
    return model


def _inherit_gradient_checkpointing_support(model):
    """Remote-code wrappers (Nemotron-3-Nano-Omni) keep the default False; inherit from submodels."""
    if getattr(model, "supports_gradient_checkpointing", False):
        return False
    if not hasattr(model, "gradient_checkpointing_enable"):
        return False
    try:
        from transformers.modeling_layers import GradientCheckpointingLayer
    except Exception:
        GradientCheckpointingLayer = ()
    for name, module in model.named_modules():
        if module is model or not name:
            continue
        if (
            getattr(module, "supports_gradient_checkpointing", False)
            and hasattr(module, "gradient_checkpointing_enable")
        ) or (GradientCheckpointingLayer and isinstance(module, GradientCheckpointingLayer)):
            model.supports_gradient_checkpointing = True
            logger.info(
                f"Unsloth: {type(model).__name__} inherits gradient checkpointing support from {name}."
            )
            return True
    return False


_TEXT_BATCH_KEYS = frozenset(
    (
        "input_ids",
        "inputs_embeds",
        "attention_mask",
        "token_type_ids",
        "labels",
        "position_ids",
        "past_key_values",
        "cache",
        "use_cache",
        "output_attentions",
        "output_hidden_states",
        "return_dict",
        "cache_position",
        "logits_to_keep",
        "num_logits_to_keep",
    )
)


# What a text collator puts in a batch; required control arguments (cache_position, ...) are not.
_COLLATOR_SUPPLIED_KEYS = frozenset(
    ("input_ids", "attention_mask", "labels", "token_type_ids", "position_ids")
)


def _required_non_text_inputs(forward):
    try:
        parameters = inspect.signature(forward).parameters
    except (TypeError, ValueError):
        return []
    return [
        name
        for name, p in parameters.items()
        if name != "self"
        and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        and p.default is inspect.Parameter.empty
        and name not in _COLLATOR_SUPPLIED_KEYS
    ]


def _output_embeddings_of(module):
    # transformers 4.x returns None unless overridden; Qwen3-Omni's thinker does not override.
    try:
        output_embeddings = module.get_output_embeddings()
    except Exception:
        output_embeddings = None
    if output_embeddings is None:
        output_embeddings = getattr(module, "lm_head", None)
        if not isinstance(output_embeddings, torch.nn.Module):
            output_embeddings = None
    return output_embeddings


def _find_text_core(model):
    """(name, child) of the one direct child a text batch can run through, else None."""
    try:
        from transformers import PreTrainedModel
    except Exception:
        return None
    cores = []
    for name, child in model.named_children():
        if not isinstance(child, PreTrainedModel):
            continue
        child_forward = getattr(type(child), "forward", None)
        if child_forward is None or child_forward is torch.nn.Module.forward:
            continue
        if _required_non_text_inputs(child_forward):
            continue
        try:
            has_embeddings = (
                child.get_input_embeddings() is not None
                and _output_embeddings_of(child) is not None
            )
        except Exception:
            has_embeddings = False
        if has_embeddings:
            cores.append((name, child))
    preferred = [core for core in cores if core[0] in ("language_model", "thinker")]
    if len(preferred) == 1:
        cores = preferred
    if len(cores) != 1:
        return None
    return cores[0]


def _text_core_output_embeddings(model):
    return _output_embeddings_of(getattr(model, model._unsloth_text_core))


def _delegate_text_forward(model, name, core):
    """Instance-only (class and generate untouched): forward + embeddings from the core."""
    if "_old_forward" in vars(model):
        # accelerate's hook calls _old_forward.
        model._old_forward = core.forward
    else:
        model.forward = core.forward
    try:
        wrapper_output = model.get_output_embeddings()
    except Exception:
        wrapper_output = None
    if wrapper_output is None:
        # Bound method, not a closure, so deepcopy and pickle follow it.
        model.get_output_embeddings = types.MethodType(_text_core_output_embeddings, model)
    # Gradient checkpointing needs this, else transformers 5 raises and LoRA gets no gradient.
    try:
        wrapper_input = model.get_input_embeddings()
    except Exception:
        wrapper_input = None
    if wrapper_input is None:
        model.get_input_embeddings = core.get_input_embeddings
        # resize_token_embeddings pairs the getters with these setters.
        model.set_input_embeddings = core.set_input_embeddings
    if wrapper_output is None:
        model.set_output_embeddings = core.set_output_embeddings
    model._unsloth_text_core = name
    _freeze_unused_siblings(model)
    return model


def _freeze_unused_siblings(model):
    """Siblings never reach the loss: freeze them, else DDP full finetuning fails on unused parameters."""
    name = getattr(model, "_unsloth_text_core", None)
    core = getattr(model, name, None) if isinstance(name, str) else None
    if core is None:
        return
    core_parameters = {id(parameter) for parameter in core.parameters()}
    for child in model.children():
        if child is core:
            continue
        for parameter in child.parameters():
            if id(parameter) not in core_parameters:
                parameter.requires_grad_(False)


def _scope_parameter_targets_to_core(model, target_parameters):
    """PEFT suffix-matches target_parameters too: on a kept wrapper "mlp.experts.gate_up_proj"
    also hits the talker's experts, which never train."""
    name = getattr(model, "_unsloth_text_core", None)
    core = getattr(model, name, None) if isinstance(name, str) else None
    if core is None or not target_parameters or isinstance(target_parameters, str):
        return target_parameters
    scoped = []
    for entry in target_parameters:
        if entry.startswith(name + "."):
            scoped.append(entry)
            continue
        paths = [
            f"{name}.{path}"
            for path, _ in core.named_parameters()
            if path == entry or path.endswith("." + entry)
        ]
        scoped.extend(paths or [entry])
    return scoped


def _scope_modules_to_save_to_core(model, modules_to_save):
    """PEFT suffix-matches modules_to_save over the whole model: on a kept wrapper an unqualified
    "lm_head" also hits the talker's code_predictor.lm_head, a ModuleList PEFT refuses."""
    name = getattr(model, "_unsloth_text_core", None)
    core = getattr(model, name, None) if isinstance(name, str) else None
    if core is None or not modules_to_save:
        return modules_to_save
    scoped = []
    for entry in modules_to_save:
        paths = [
            f"{name}.{child}"
            for child, _ in core.named_modules()
            if child and (child == entry or child.endswith("." + entry))
        ]
        scoped.extend(paths or [entry])
    return scoped


def _text_core_decoder_prefix(model):
    name = getattr(model, "_unsloth_text_core", None)
    core = getattr(model, name, None) if isinstance(name, str) else None
    if core is None:
        return None
    try:
        decoder = core.get_decoder()
    except Exception:
        decoder = None
    if isinstance(decoder, torch.nn.Module) and decoder is not core:
        for child_name, module in core.named_modules():
            if module is decoder and child_name:
                return f"{name}.{child_name}"
    # transformers 5.4's thinker returns itself from get_decoder: use the embeddings' owner.
    try:
        embeddings = core.get_input_embeddings()
    except Exception:
        embeddings = None
    if embeddings is not None:
        for child_name, child in core.named_children():
            try:
                # A vision tower raises here on transformers 5.
                if child.get_input_embeddings() is embeddings:
                    return f"{name}.{child_name}"
            except Exception:
                continue
    return name


def _text_trainable_core(model, text_intent = True):
    """With text_intent, the text child to train when the wrapper's forward needs non-text
    inputs (Nemotron-3-Nano-Omni) or has none (Qwen3-Omni); else a hint, and a forward-less
    wrapper gets its core's forward on the instance."""
    if os.environ.get("UNSLOTH_KEEP_COMPOSED_WRAPPER", "0") == "1":
        return model
    forward = getattr(type(model), "forward", None)
    has_no_forward = forward is None or forward is torch.nn.Module.forward
    required = [] if has_no_forward else _required_non_text_inputs(forward)
    if not has_no_forward and not required:
        return model
    if not text_intent:
        if has_no_forward:
            found = _find_text_core(model)
            if found is not None:
                _delegate_text_forward(model, *found)
                print(
                    f"Unsloth: `{type(model).__name__}` has no forward of its own, so a text "
                    f"forward runs through its `{found[0]}` and the rest is kept for generation. "
                    "Pass `text_only = True` to from_pretrained to train the "
                    f"`{found[0]}` alone and free the rest."
                )
            else:
                print(
                    f"Unsloth: `{type(model).__name__}` has no forward of its own, so it cannot be "
                    "trained as loaded. Pass `text_only = True` to from_pretrained to train its "
                    "thinker on text batches instead."
                )
        else:
            print(
                f"Unsloth: `{type(model).__name__}.forward` requires {', '.join(required)}, so it "
                "trains on multimodal batches only. Pass `text_only = True` to from_pretrained to "
                "train its language model on text batches instead."
            )
        return model
    found = _find_text_core(model)
    if found is None:
        return model
    name, core = found
    dropped = [child_name for child_name, _ in model.named_children() if child_name != name]
    for child_name in dropped:
        delattr(model, child_name)
    gc.collect()
    clean_gpu_cache()
    if has_no_forward:
        reason = f"`{type(model).__name__}` has no forward of its own"
    else:
        reason = (
            f"`{type(model).__name__}.forward` requires {', '.join(required)}, which a text "
            "batch does not carry"
        )
    print(
        f"Unsloth: {reason}, so training uses its `{name}` (`{type(core).__name__}`)."
        + (f" Dropped {', '.join(dropped)}: not used by text training." if dropped else "")
        + " Saving writes a checkpoint of that module."
    )
    core._unsloth_composed_parent = type(model).__name__
    _carry_loader_state_to_core(model, core, name)
    return core


_LOADER_STATE_ATTRIBUTES = (
    "is_loaded_in_4bit",
    "is_loaded_in_8bit",
    "is_4bit_serializable",
    "is_8bit_serializable",
    "is_quantized",
    "quantization_method",
    "hf_quantizer",
    "_is_quantized_training_enabled",
    "_unsloth_fp8_source",
)


def _carry_loader_state_to_core(model, core, name):
    """PEFT reads `is_loaded_in_4bit` to choose `lora.bnb.Linear4bit` over `lora.Linear`."""
    for attribute in _LOADER_STATE_ATTRIBUTES:
        if attribute in vars(core):
            continue
        if attribute in vars(model):
            try:
                setattr(core, attribute, vars(model)[attribute])
            except Exception:
                pass
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict) and getattr(core, "hf_device_map", None) is None:
        prefix = name + "."
        carried = {}
        for key, device in device_map.items():
            if key == "" or key == name:
                carried[""] = device
            elif key.startswith(prefix):
                carried[key[len(prefix) :]] = device
        if carried:
            core.hf_device_map = carried
    # PEFT writes name_or_path into base_model_name_or_path; sub-config children lack one.
    wrapper_name = getattr(model, "name_or_path", None) or getattr(
        getattr(model, "config", None), "_name_or_path", None
    )
    if wrapper_name:
        if not getattr(core, "name_or_path", None):
            try:
                core.name_or_path = wrapper_name
            except Exception:
                pass
        _core_cfg = getattr(core, "config", None)
        if _core_cfg is not None and not getattr(_core_cfg, "_name_or_path", None):
            try:
                _core_cfg._name_or_path = wrapper_name
            except Exception:
                pass
    wrapper_config = getattr(model, "config", None)
    core_config = getattr(core, "config", None)
    # A sub-config without its own dtype leaves correct_dtype None, so bnb quant_state.dtype becomes None.
    wrapper_dtype = getattr(wrapper_config, "dtype", None)
    if (
        core_config is not None
        and wrapper_dtype is not None
        and getattr(core_config, "dtype", None) is None
    ):
        try:
            core_config.dtype = wrapper_dtype
        except Exception:
            pass
    # A sub-config names no architecture; generate and save read it off the core.
    if core_config is not None and not getattr(core_config, "architectures", None):
        try:
            core_config.architectures = [type(core).__name__]
        except Exception:
            pass
    # generation_config.json is loaded onto the wrapper only; the child has config defaults (EOS etc).
    wrapper_generation_config = getattr(model, "generation_config", None)
    if wrapper_generation_config is not None:
        try:
            core.generation_config = copy.deepcopy(wrapper_generation_config)
        except Exception:
            pass
    quantization_config = getattr(wrapper_config, "quantization_config", None)
    if (
        quantization_config is not None
        and core_config is not None
        and getattr(core_config, "quantization_config", None) is None
    ):
        try:
            core_config.quantization_config = quantization_config
        except Exception:
            pass


@contextlib.contextmanager
def _tolerate_dtype_cast_on_quantized_model(enabled):
    """Phi-4-reasoning-vision calls `model.to(dtype)`, which transformers refuses on bitsandbytes models."""
    if not enabled:
        yield
        return
    from transformers.modeling_utils import PreTrainedModel

    original_to = PreTrainedModel.to

    def to(self, *args, **kwargs):
        # bitsandbytes only: GPTQ / HQQ / Quark keep their own dtype handling.
        quantized = getattr(self, "quantization_method", None) == "bitsandbytes"
        dtype = kwargs.get("dtype", None)
        rest = []
        for arg in args:
            if isinstance(arg, torch.dtype) and dtype is None:
                dtype = arg
            else:
                rest.append(arg)
        if not quantized or dtype is None:
            # Pass through unchanged; `dtype` is read with .get, not popped, so the cast is kept.
            return original_to(self, *args, **kwargs)
        kwargs.pop("dtype", None)
        _cast_unquantized_floats(self, dtype)
        if rest or kwargs:
            return original_to(self, *rest, **kwargs)
        return self

    PreTrainedModel.to = to
    try:
        yield
    finally:
        PreTrainedModel.to = original_to


def _offload_activation_pack(x):
    # Only activations (they require grad); masks and rotary tables are shared across layers.
    if x.requires_grad and x.device.type != "cpu":
        return x.device, x.to("cpu", non_blocking = True)
    return None, x


def _offload_activation_unpack(packed):
    device, x = packed
    return x if device is None else x.to(device, non_blocking = True)


# hf_modeling_utils.checkpoint is shared by every model, so the owner is resolved per call from the layer.
_GC_CONTAINERS = (torch.nn.ModuleList, torch.nn.ModuleDict)
_GC_OFFLOAD_ROOTS = weakref.WeakSet()
# Weak values: a strong one would keep its own key alive.
_GC_MODULE_PARENTS = weakref.WeakKeyDictionary()
_GC_UNRESOLVED = weakref.WeakSet()
_GC_OWNER_DEPTH = weakref.WeakKeyDictionary()


def _gc_is_compiling():
    try:
        return torch.compiler.is_compiling()
    except Exception:
        return False


def _gc_owner_pre_hook(module, args):
    if _gc_is_compiling():
        return
    _GC_OWNER_DEPTH[module] = _GC_OWNER_DEPTH.get(module, 0) + 1


def _gc_owner_post_hook(module, args, output):
    if _gc_is_compiling():
        return
    depth = _GC_OWNER_DEPTH.get(module, 0)
    if depth > 0:
        _GC_OWNER_DEPTH[module] = depth - 1


def _gc_track_owner(owner):
    # Module-level hooks looked up per call: the model stays picklable and a copy tracks only itself.
    if _gc_owner_pre_hook not in owner._forward_pre_hooks.values():
        owner.register_forward_pre_hook(_gc_owner_pre_hook)
        owner.register_forward_hook(_gc_owner_post_hook, always_call = True)


def _gc_index_parents(root, track = False):
    try:
        from transformers.modeling_layers import GradientCheckpointingLayer
    except ImportError:
        GradientCheckpointingLayer = ()
    for parent in root.modules():
        if isinstance(parent, _GC_CONTAINERS):
            continue
        children = list(parent.children())
        layered = stacked = False
        while children:
            child = children.pop()
            if isinstance(child, _GC_CONTAINERS):
                stacked = True
                layered = layered or any(
                    isinstance(m, GradientCheckpointingLayer) for m in child.children()
                )
                children.extend(child.children())
                continue
            if child not in _GC_MODULE_PARENTS:
                _GC_MODULE_PARENTS[child] = weakref.ref(parent)
        # Decoder / encoder stacks (old style: the stack carries .gradient_checkpointing) are watched from
        # the first forward; any other owner from the forward after its first checkpoint.
        if track and (layered or (stacked and hasattr(parent, "gradient_checkpointing"))):
            _gc_track_owner(parent)


def _register_gc_offload_root(model, offload = True):
    if not offload:
        return
    _GC_OFFLOAD_ROOTS.add(model)
    _GC_UNRESOLVED.clear()
    _gc_index_parents(model, track = True)


def _gc_checkpointed_module(function):
    # GradientCheckpointingLayer passes partial(super().__call__, ...); older stacks a bound __call__ or closure.
    # Later transformers (5.27) checkpoint the unbound forward instead: partial(forward, layer, ...).
    for _ in range(8):
        # unsloth_zoo wraps a layer called with grad-requiring keyword tensors in _KeywordArgumentCall.
        if type(function).__name__ == "_KeywordArgumentCall":
            function = getattr(function, "function", None)
            continue
        if isinstance(function, torch.nn.Module):
            return function
        if not isinstance(function, functools.partial):
            break
        if (
            function.args
            and isinstance(function.args[0], torch.nn.Module)
            and not isinstance(function.func, torch.nn.Module)
            and getattr(function.func, "__self__", None) is None
        ):
            return function.args[0]
        function = function.func
    module = getattr(function, "__self__", None)
    if isinstance(module, torch.nn.Module):
        return module
    found = []
    for cell in getattr(function, "__closure__", None) or ():
        try:
            value = cell.cell_contents
        except ValueError:
            continue
        if isinstance(value, torch.nn.Module):
            found.append(value)
    return found[0] if len(found) == 1 else None


def _gc_checkpoint_owner(function):
    """The module owning this checkpoint's offloader, or None for the shared one."""
    if activation_offloader_for is None:
        return None
    try:
        layer = _gc_checkpointed_module(function)
        if layer is None:
            return None
        ref = _GC_MODULE_PARENTS.get(layer)
        if ref is None and layer not in _GC_UNRESOLVED:
            for root in list(_GC_OFFLOAD_ROOTS):
                _gc_index_parents(root)
            ref = _GC_MODULE_PARENTS.get(layer)
            if ref is None:
                _GC_UNRESOLVED.add(layer)
        owner = None if ref is None else ref()
        if owner is None:
            return None
        # An owner whose hooks never fire (bypassed) would pile up records across discarded forwards: share.
        if _GC_OWNER_DEPTH.get(owner, 0) > 0:
            return owner
        _gc_track_owner(owner)
    except TypeError:  # an unhashable / non-weakrefable module
        pass
    return None


def _offload_activation_hooks(owner = None):
    # The zoo hooks copy on a side stream; the fallback queues the copy on the compute stream.
    if non_reentrant_offload_hooks is not None:
        if owner is not None and activation_offloader_for is not None:
            return non_reentrant_offload_hooks(owner)
        return non_reentrant_offload_hooks()
    return torch.autograd.graph.saved_tensors_hooks(
        _offload_activation_pack, _offload_activation_unpack
    )


_NON_REENTRANT_GC_MODEL_TYPES = ("deepseek_v41",)


def _router_aux_text_config(model):
    config = getattr(model, "config", None)
    return config.get_text_config() if hasattr(config, "get_text_config") else config


def _router_aux_loss_on(model):
    """MoE aux loss on for every forward: reentrant GC's no_grad pass would leave it without a gradient.
    transformers adds it only when output_router_logits is set (config, or the forward's own kwarg, which
    the hooks of _arm_router_aux_switch see); router_aux_loss_coef alone only weighs it."""
    text = _router_aux_text_config(model)
    if text is None or not hasattr(text, "output_router_logits"):
        return False
    return bool(getattr(text, "output_router_logits", False))


def _router_aux_capable(model):
    text = _router_aux_text_config(model)
    return text is not None and hasattr(text, "output_router_logits")


def _install_non_reentrant_checkpoint(model, _offload):
    """Replace the process-wide checkpoint with torch's, forced non-reentrant and offloading through
    saved-tensor hooks when `_offload`. Returns the installed checkpoint."""
    unpatch_unsloth_gradient_checkpointing()
    unpatch_unsloth_smart_gradient_checkpointing()
    _orig_checkpoint = getattr(
        torch_checkpoint.checkpoint,
        "_unsloth_original",
        torch_checkpoint.checkpoint,
    )
    _register_gc_offload_root(model, _offload)
    from .non_reentrant_checkpoint import non_reentrant_checkpoint

    _nonre_checkpoint = non_reentrant_checkpoint(
        _orig_checkpoint,
        (lambda function: _offload_activation_hooks(_gc_checkpoint_owner(function)))
        if _offload
        else None,
    )
    torch_checkpoint.checkpoint = _nonre_checkpoint
    hf_modeling_utils.checkpoint = _nonre_checkpoint
    return _nonre_checkpoint


def _bind_torch_checkpoint_funcs(model, _nonre_checkpoint):
    # _set_gradient_checkpointing() binds torch's checkpoint as a default argument, bypassing the global.
    for module in model.modules():
        func = getattr(module, "_gradient_checkpointing_func", None)
        if getattr(func, "__module__", None) == "torch.utils.checkpoint":
            module._gradient_checkpointing_func = _nonre_checkpoint


def _wrap_gc_enable_non_reentrant(model, _nonre_checkpoint):
    # Wrap the unpatched method so a second post_patch_model (get_peft_model) replaces the wrapper instead of nesting it.
    _original_gc_enable_nr = getattr(
        model.gradient_checkpointing_enable,
        "_unsloth_gc_original",
        model.gradient_checkpointing_enable,
    )

    def _gc_enable_non_reentrant(
        gradient_checkpointing_kwargs = None,
        *args,
        **kwargs,
    ):
        gc_kwargs = dict(gradient_checkpointing_kwargs or {})
        gc_kwargs["use_reentrant"] = False
        # Bind this model's wrapper (and its offloading) even if a later load restored the global.
        _prev_checkpoint = hf_modeling_utils.checkpoint
        hf_modeling_utils.checkpoint = _nonre_checkpoint
        try:
            return _original_gc_enable_nr(gc_kwargs, *args, **kwargs)
        finally:
            hf_modeling_utils.checkpoint = _prev_checkpoint

    _gc_enable_non_reentrant._unsloth_gc_original = _original_gc_enable_nr
    model.gradient_checkpointing_enable = _gc_enable_non_reentrant


# What a layer's checkpoint resolves to when it is Unsloth's reentrant shim or torch's own.
_REENTRANT_CHECKPOINT_NAMES = frozenset(
    {"unsloth_checkpoint", "unsloth_gradient_checkpoint", "unsloth_offloaded_gradient_checkpoint"}
)


def _non_reentrant_wrapper(func):
    return getattr(func, "_unsloth_original", None) is not None


def _reentrant_checkpoint(func):
    return getattr(func, "__module__", None) == "torch.utils.checkpoint" or (
        getattr(func, "__name__", None) in _REENTRANT_CHECKPOINT_NAMES
        and str(getattr(func, "__module__", "")).startswith("unsloth_zoo")
    )


def _rebind_checkpoint_chain(
    func,
    _nonre_checkpoint,
    depth = 0,
):
    """`func` (a layer's _gradient_checkpointing_func) with its reentrant checkpoint replaced by
    `_nonre_checkpoint`, or None when it is not one this can see through."""
    if depth > 8 or func is None:
        return None
    if isinstance(func, functools.partial):
        if _non_reentrant_wrapper(func.func):
            return func
        if _reentrant_checkpoint(func.func):
            return functools.partial(
                _nonre_checkpoint, *func.args, **dict(func.keywords, use_reentrant = False)
            )
        return None
    if _non_reentrant_wrapper(func):
        return func
    if _reentrant_checkpoint(func):
        return _nonre_checkpoint
    if getattr(func, "_unsloth_block_swap_wrapper", None) is func:
        # Block swap wraps the layer's checkpoint lazily in each layer's pre-hook: drop its wrapper (as its
        # own teardown does) so the next layer call wraps the non-reentrant checkpoint instead.
        return _rebind_checkpoint_chain(
            getattr(func, "__wrapped__", None), _nonre_checkpoint, depth + 1
        )
    inner = getattr(func, "_unsloth_replay_checkpoint", None)
    if inner is not None:  # routing replay's _RecordingCheckpoint: an attribute, rebound in place
        new = _rebind_checkpoint_chain(inner, _nonre_checkpoint, depth + 1)
        if new is None:
            return None
        if new is not inner:
            func._unsloth_replay_checkpoint = new
        return func
    return None


def _router_aux_requested(module, kwargs, stack):
    value = kwargs.get("output_router_logits")
    if value is not None:
        return bool(value)
    if stack:
        return stack[-1]
    text = _router_aux_text_config(module)
    return bool(getattr(text, "output_router_logits", False))


def _arm_router_aux_switch(model, offload):
    """Reentrant "unsloth" checkpointing stays on until a forward asks for the router logits (the aux loss):
    that forward, or trainer init (ensure_router_aux_non_reentrant), switches the model to the non-reentrant
    checkpoint a config with output_router_logits = True gets at load."""
    _disarm_router_aux_switch(model)
    stack = []
    handles = []

    def switch():
        if switch.done:
            return
        switch.done = True
        switch.disarm()
        _nonre_checkpoint = _install_non_reentrant_checkpoint(model, offload)
        unknown = set()
        for module in model.modules():
            func = module.__dict__.get("_gradient_checkpointing_func")
            if func is None:
                continue
            new = _rebind_checkpoint_chain(func, _nonre_checkpoint)
            if new is None:
                if getattr(module, "gradient_checkpointing", False):
                    unknown.add(type(module).__name__)
            elif new is not func:
                module._gradient_checkpointing_func = new
        _wrap_gc_enable_non_reentrant(model, _nonre_checkpoint)
        if unknown:
            print(
                "Unsloth: the MoE router aux loss is on, but the gradient checkpoint of "
                f"{', '.join(sorted(unknown))} is wrapped by code Unsloth cannot rebind to non-reentrant "
                "checkpointing, so the aux loss may get no gradient there. Load with "
                "config.output_router_logits = True to checkpoint non-reentrantly from the start."
            )

    def disarm():
        for handle in handles:
            handle.remove()
        handles.clear()
        stack.clear()

    def pre_hook(module, args, kwargs):
        on = _router_aux_requested(module, kwargs, stack)
        stack.append(on)
        if on and not switch.done:
            # Under torch.compile(model) this graph-breaks and runs eagerly, before the layers are traced.
            switch_eager()

    def post_hook(module, args, kwargs, output):
        if stack:
            stack.pop()

    switch.done = False
    switch.disarm = disarm
    switch_eager = torch.compiler.disable(switch)
    from transformers import PreTrainedModel

    for module in model.modules():
        if isinstance(module, PreTrainedModel) and _router_aux_capable(module):
            handles.append(module.register_forward_pre_hook(pre_hook, with_kwargs = True))
            handles.append(
                module.register_forward_hook(post_hook, with_kwargs = True, always_call = True)
            )
    model._unsloth_router_aux_gc_switch = switch
    return switch


def _disarm_router_aux_switch(model):
    # A second post_patch_model (get_peft_model) may get the PeftModel: an earlier switch sits on a submodule.
    for module in model.modules():
        switch = module.__dict__.pop("_unsloth_router_aux_gc_switch", None)
        if switch is not None:
            switch.disarm()


def keep_router_aux_reentrant(model):
    """Disarm the switch: the trainer keeps reentrant checkpointing on purpose (DeepSpeed ZeRO-3 below 0.19.3)."""
    if hasattr(model, "modules"):
        _disarm_router_aux_switch(model)


def ensure_router_aux_non_reentrant(model):
    """Switch a model armed by _arm_router_aux_switch to non-reentrant checkpointing (the aux loss is on).
    Returns True when the model was armed."""
    if not hasattr(model, "modules"):
        return False
    for module in model.modules():
        switch = module.__dict__.get("_unsloth_router_aux_gc_switch")
        if switch is not None:
            switch()
            return True
    return False


_VISION_TOWER_NAMES = frozenset(("visual", "vision_tower", "vision_model", "vision_encoder"))
VISION_TOWER_GC_STATS = {"modules": 0}
_KEEP_ACTIVATIONS_CLASSES = {}


def _vision_tower_keeps_activations():
    return os.environ.get("UNSLOTH_VISION_GRADIENT_CHECKPOINTING", "1").strip() == "0"


def _new_keep_activations(base):
    keep = _keep_activations_class(base)
    return keep.__new__(keep)


def _reduce_keep_activations(self, protocol):
    # Pickle looks the class up by qualname (the base's), so rebuild through the factory instead.
    rv = list(object.__reduce_ex__(self, max(protocol, 2)))
    rv[0], rv[1] = _new_keep_activations, (type(self).__mro__[1],)
    return tuple(rv)


def _keep_activations_class(cls):
    """Same-named subclass that pins gradient_checkpointing to False, so re-arming can't restore recompute."""
    keep = _KEEP_ACTIVATIONS_CLASSES.get(cls)
    if keep is None:
        keep = type(
            cls.__name__,
            (cls,),
            {
                "__module__": cls.__module__,
                "__qualname__": cls.__qualname__,
                "gradient_checkpointing": property(lambda self: False, lambda self, value: None),
                "_unsloth_keeps_activations": True,
                "__reduce_ex__": _reduce_keep_activations,
            },
        )
        _KEEP_ACTIVATIONS_CLASSES[cls] = keep
    return keep


def apply_vision_tower_checkpoint_policy(model):
    if model is None or not _vision_tower_keeps_activations():
        return 0
    switched = 0
    for name, module in model.named_modules():
        if _VISION_TOWER_NAMES.isdisjoint(name.split(".")):
            continue
        if getattr(type(module), "_unsloth_keeps_activations", False):
            continue
        # Class-level flag on GradientCheckpointingLayer; older towers set it per instance.
        if not hasattr(module, "gradient_checkpointing"):
            continue
        module.__dict__.pop("gradient_checkpointing", None)
        module.__class__ = _keep_activations_class(type(module))
        switched += 1
    VISION_TOWER_GC_STATS["modules"] += switched
    return switched


def _patch_large_head_attention(model):
    """head_dim 512 layers (Gemma-4 globals) otherwise fall to SDPA's efficient / math kernels."""
    # Lazy: the kernel module defines Triton autotuners, which need a driver at import.
    try:
        from ..kernels.large_head_attention import patch_large_head_attention
    except ModuleNotFoundError as error:
        if (error.name or "").split(".")[0] != "triton":
            raise
        return False  # no Triton here: SDPA stays
    return patch_large_head_attention(model)


def _give_loading_attributes(config_class):
    """BitsAndBytesConfig lacks a method transformers may ask for. On the class, not on the config: what a config
    holds is written to config.json, and a function there makes every save of the model fail."""
    if not hasattr(config_class, "get_loading_attributes"):
        config_class.get_loading_attributes = lambda self: {}


class FastBaseModel:
    @staticmethod
    @_offline_aware_load
    def from_pretrained(
        model_name = "unsloth/Llama-3.2-1B-Instruct",
        max_seq_length = 2048,
        dtype = None,
        load_in_4bit = True,
        load_in_8bit = False,
        load_in_16bit = False,
        full_finetuning = False,
        token = None,
        device_map = DEFAULT_DEVICE_MAP,
        # planner options apply only when device_map = "unsloth".
        device_map_planner_kwargs = None,
        trust_remote_code = False,
        model_types = None,
        tokenizer_name = None,
        auto_model = AutoModelForVision2Seq,
        use_gradient_checkpointing = "unsloth",
        supports_sdpa = True,
        whisper_language = None,
        whisper_task = None,
        auto_config = None,
        offload_embedding = OFFLOAD_EMBEDDING_AUTO,
        float32_mixed_precision = None,  # Forces float32 mixed precision
        fast_inference = False,
        gpu_memory_utilization = 0.5,
        float8_kv_cache = False,
        random_state = 3407,
        max_lora_rank = 64,
        disable_log_stats = False,
        unsloth_vllm_standby = False,
        load_in_fp8 = False,  # fp8 LoRA (True, False, 'block')
        text_only = False,
        # True when the caller already swapped a multimodal config for its text sub-config, so auto_config no longer describes the repo. Set by loader.py and by the block below.
        text_only_decoder = False,
        # True when auto_config came from the caller. It cannot be inferred here: FastModel pops config out of kwargs before this sees them, so it looks exactly like one we resolved ourselves.
        auto_config_from_caller = False,
        fix_tokenizer = True,
        # The caller's text_only before loader.py normalised it; None means same as text_only.
        text_intent = None,
        **kwargs,
    ):
        from ._utils import _unsloth_load_begins

        _unsloth_load_begins()
        user_config = kwargs.pop("config", None)
        user_rope_scaling = kwargs.pop("rope_scaling", None)
        if auto_config is None and user_config is not None:
            auto_config = user_config
        _offload_layers = legacy_offload_layers(kwargs, kwargs.pop("offload_layers", None))
        _offload_layers_requested = _offload_layers
        _quantization_config_requested = kwargs.get("quantization_config")
        if _offload_layers and load_layers_to_host is None:
            _offload_layers = refuse_block_swap_load(
                _offload_layers,
                "needs a newer unsloth_zoo (`pip install --upgrade unsloth_zoo`); "
                "get_peft_model(offload_layers = ...) still swaps once the model is on the card.",
            )
        if _offload_layers and (fast_inference or full_finetuning):
            _offload_layers = refuse_block_swap_load(
                _offload_layers,
                "streams frozen LoRA base weights, so it cannot be combined with "
                "fast_inference or full_finetuning.",
            )
        if _offload_layers and (
            not torch.cuda.is_available() or is_integrated_unified_memory_gpu()
        ):
            _offload_layers = refuse_block_swap_load(
                _offload_layers,
                "needs a discrete CUDA or ROCm GPU; unified memory has no separate RAM to load into.",
            )
        # The same load modes FastLanguageModel refuses: the host tail is rebuilt as dense or bnb 4-bit layers.
        if _offload_layers and load_in_8bit:
            _offload_layers = refuse_block_swap_load(
                _offload_layers, "supports 16-bit and 4-bit loads, not load_in_8bit."
            )
        if _offload_layers and _quantization_config_requested is not None:
            _offload_layers = refuse_block_swap_load(
                _offload_layers,
                "does not take a quantization_config; pass load_in_4bit = True instead.",
            )
        if _offload_layers and kwargs.get("state_dict") is not None:
            _offload_layers = refuse_block_swap_load(
                _offload_layers,
                "does not take a state_dict; save it as a safetensors checkpoint and load that.",
            )
        # Packed layers load to host from the GGUF itself, so the safetensors refusal below does not apply.
        _gguf_packed_load = bool(kwargs.get("gguf_file") and kwargs.get("gguf_packed"))
        _gguf_packed_offload = bool(_offload_layers and _gguf_packed_load)
        if _gguf_packed_offload:
            pass
        elif _offload_layers and (
            kwargs.get("gguf_file") or kwargs.get("use_safetensors") is False
        ):
            _offload_layers = refuse_block_swap_load(
                _offload_layers,
                "needs a safetensors checkpoint (or a gguf_file with gguf_packed = True); "
                "it does not support gguf_file or use_safetensors = False.",
            )

        # Offline snapshot for the loads below; not popped, so the weight load still reads local_files_only from **kwargs. See _get_effective_local_files_only.
        local_files_only = _get_effective_local_files_only(kwargs)

        if unsloth_vllm_standby and os.environ.get("UNSLOTH_VLLM_STANDBY", "0") != "1":
            raise RuntimeError(
                "Unsloth: `unsloth_vllm_standby` is True, but environment variable `UNSLOTH_VLLM_STANDBY` is not set to 1!"
            )

        if model_types is None:
            raise RuntimeError(
                "Unsloth: Please use FastModel or FastVisionModel and not use FastBaseModel directly!"
            )
        if os.environ.get("UNSLOTH_MODEL_NAME", "") == "":
            os.environ["UNSLOTH_MODEL_NAME"] = model_name.lower()

        # Read from kwargs, not the signature: the weight load below forwards **kwargs, so binding it would drop it there.
        _revision = kwargs.get("revision")
        _tokenizer_revision_arg = kwargs.pop("tokenizer_revision", None)
        if _revision is not None and fast_inference and is_vLLM_available():
            # vLLM fetches the default branch, so pinning only the config and tokenizer would mix two refs in one model.
            logger.warning_once(
                f"Unsloth: Ignoring revision = `{_revision}` since vLLM loads weights from "
                "the default branch. Use `fast_inference = False` to load a pinned revision."
            )
            _revision = None
            _tokenizer_revision_arg = None
            kwargs.pop("revision", None)
        _revision_repo = model_name  # The repo the pin names, captured before any remap.
        _trusted_code_commit = None  # The commit whose repo code a trusted text_only load ran.

        # Resolve text-only before the is_vlm / vLLM checks so is_vlm stays consistent; skip the vision tower only for families with their own text decoder (Gemma 3) (#5816).
        if text_only and auto_config is None:
            auto_config = AutoConfig.from_pretrained(
                model_name,
                token = token,
                trust_remote_code = trust_remote_code,
                local_files_only = local_files_only,
                revision = _resolved_revision(model_name, _revision, token, local_files_only),
            )
        _text_key_mapping = None
        if text_only and hasattr(auto_config, "vision_config"):
            parent_config = auto_config
            _trusted_code_commit = getattr(parent_config, "_commit_hash", None)
            text_config = _get_text_only_config(parent_config, model_name)
            text_class = resolve_model_class(
                AutoModelForCausalLM,
                text_config,
                revision = _revision,
                code_revision = kwargs.get("code_revision"),
                token = token,
                cache_dir = kwargs.get("cache_dir"),
                proxies = kwargs.get("proxies"),
                local_files_only = local_files_only,
                force_download = kwargs.get("force_download", None),
                trust_remote_code = trust_remote_code,
            )
            family_decoder = text_class is not None and _is_family_text_decoder(
                getattr(parent_config, "model_type", ""),
                getattr(text_config, "model_type", ""),
            )
            remote_text_only = None
            # InternVL: get_text_config() is the wrapper itself, so the family check always passes.
            if not family_decoder or type(text_config) is type(parent_config):
                remote_text_only = _get_remote_composite_text_only(
                    parent_config,
                    model_name,
                    trust_remote_code = trust_remote_code,
                    token = token,
                    revision = _revision,
                    local_files_only = local_files_only,
                    fast_inference = fast_inference,
                    subfolder = kwargs.get("subfolder"),
                    device_map = device_map,
                    variant = kwargs.get("variant"),
                    cache_dir = kwargs.get("cache_dir"),
                    code_revision = kwargs.get("code_revision"),
                )
            if remote_text_only is not None:
                auto_config, _text_key_mapping = remote_text_only[:2]
                auto_model = AutoModelForCausalLM
                _merge_key_mapping(kwargs, _text_key_mapping)
                _rebase_user_quantization_config(kwargs, _text_key_mapping)
                text_only_decoder = True
            elif family_decoder:
                auto_config = text_config
                auto_model = AutoModelForCausalLM
                _text_key_mapping = _apply_text_only_key_mapping(kwargs, parent_config, text_config)
                text_only_decoder = True
        elif text_only and auto_model in [
            AutoModelForVision2Seq,
            AutoModelForImageTextToText,
        ]:
            auto_model = AutoModelForCausalLM
        is_vlm = auto_model in [AutoModelForVision2Seq, AutoModelForImageTextToText]
        is_whisper = whisper_language is not None and whisper_task is not None
        # Audio and omni classes need a processor but must not widen is_vlm (image-processor repair).
        needs_processor = is_vlm or auto_model in _multimodal_auto_classes()
        # FastModel routes Whisper here without auto_model (#2726); audio features need the processor.
        needs_processor = needs_processor or auto_model is AutoModelForSpeechSeq2Seq
        needs_processor = needs_processor or (
            not text_only
            and _audio_lm_class(
                auto_model,
                auto_config,
                trust_remote_code = trust_remote_code,
                token = token,
                revision = _revision,
                local_files_only = local_files_only,
            )
            is not None
        )
        # Speech / CTC / audio-classification models (Moonshine, Parakeet, wav2vec2, AST) read audio
        # features too; Seq2SeqLM keeps its tokenizer (SeamlessM4T's text-to-text route).
        needs_processor = needs_processor or (
            getattr(auto_model, "__name__", "") != "AutoModelForSeq2SeqLM"
            and _config_maps_audio_auto_class(auto_config)
        )
        # A repo-code VLM may register only AutoModel / AutoModelForCausalLM (DeepSeek-OCR, Nemotron-VL), so auto_model is not a VLM class though the config is a vision model. Keep is_vlm for processor selection, but treat it as a VLM on the vLLM path so a vision_config model is never silently loaded as text-only.
        is_vlm_config = (
            is_vlm
            # Omni checkpoints nest vision_config in thinker_config, so hasattr misses it: is_vision_model False
            or needs_processor
            or (not text_only and hasattr(auto_config, "vision_config"))
        )
        auto_processor = AutoProcessor if (needs_processor or is_whisper) else AutoTokenizer
        # Such repos may still ship an AutoProcessor (Nemotron-3-Nano-Omni); DeepSeek-OCR has none. Only the generic classes: Gemma 3 with num_labels must keep its tokenizer.
        try_repo_processor = (
            is_vlm_config
            and auto_processor is AutoTokenizer
            and getattr(auto_model, "__name__", "") in ("AutoModel", "AutoModelForCausalLM")
        )

        model_type_arch = model_types[0]
        if model_type_arch == "siglip":
            for model_type_arch in model_types:
                if model_type_arch != "siglip":
                    break

        vllm_enable_lora = True

        if fast_inference and any(mt.startswith("deepseek_v41") for mt in model_types):
            # Unsloth's native DeepSeek-V4.1 is a text model: vLLM serves it text-only, sharing every weight.
            _deepseek_v41_fast_inference_check(
                auto_config,
                load_in_4bit = load_in_4bit,
                load_in_8bit = load_in_8bit,
            )
            is_vlm_config = False

        if is_vlm_config and fast_inference:
            if not any(arch in VLLM_SUPPORTED_VLM for arch in model_types):
                raise RuntimeError(
                    f"Unsloth: Fast inference is only supported for Language models and these vision model types: {', '.join(VLLM_SUPPORTED_VLM)}. "
                    f"Found architectures: {', '.join(model_types)}!"
                )
            if "idefics3" in model_types and not _zoo_supports_idefics3_fast_inference():
                raise RuntimeError(
                    "Unsloth: Idefics3 fast_inference needs a newer unsloth_zoo. "
                    "Please run `pip install --upgrade unsloth_zoo`."
                )
        # Outside the VLM block: text_only = True has is_vlm_config False.
        if fast_inference and not _zoo_supports_new_vlm_fast_inference(model_types):
            raise RuntimeError(
                f"Unsloth: {model_type_arch} fast_inference needs a newer unsloth_zoo. "
                "Please run `pip install --upgrade unsloth_zoo`."
            )
        if (
            fast_inference
            and any(arch in VLLM_DENSE_NEEDS_ZOO_VLM for arch in model_types)
            and not _is_sparse_moe_config(auto_config)
            and not _zoo_supports_dense_gemma4_fast_inference()
        ):
            raise RuntimeError(
                f"Unsloth: dense {model_type_arch} fast_inference needs a newer unsloth_zoo. "
                "Please run `pip install --upgrade unsloth_zoo`, or set fast_inference = False."
            )
        if (
            fast_inference
            and any(arch in VLLM_ZOO_MOE_VLM for arch in model_types)
            and _is_sparse_moe_config(auto_config)
            and not _zoo_supports_moe_fast_inference()
        ):
            raise RuntimeError(
                f"Unsloth: {model_type_arch} fast_inference needs a newer unsloth_zoo. "
                "Please run `pip install --upgrade unsloth_zoo`."
            )

        if (
            fast_inference
            and "qwen4_exp" in model_types
            and not _zoo_supports_qwen4_exp_fast_inference()
        ):
            raise RuntimeError(
                "Unsloth: qwen4_exp fast_inference needs a newer unsloth_zoo. "
                "Please run `pip install --upgrade unsloth_zoo`, or set fast_inference = False."
            )
        if (
            fast_inference
            and "qwen4_moe" in model_types
            and not _zoo_supports_qwen4_moe_fast_inference()
        ):
            raise RuntimeError(
                "Unsloth: qwen4_moe fast_inference needs a newer unsloth_zoo. "
                "Please run `pip install --upgrade unsloth_zoo`, or set fast_inference = False."
            )

        if any(arch in VLLM_NON_LORA_VLM for arch in model_types):
            # mllama is still only in vllm v0, and vLLM V0 does not support LoRA on multimodal models. TODO: revisit once vLLM V1 supports Llama 3.2 (mllama).
            vllm_enable_lora = False

        os.environ["UNSLOTH_USE_NEW_MODEL"] = "1"
        if trust_remote_code:
            print(
                "Unsloth: WARNING `trust_remote_code` is True.\n"
                "Are you certain you want to do remote code execution?"
            )
        token = hf_login(token)
        SUPPORTS_BFLOAT16 = is_bfloat16_supported()

        gpu_stats_name, gpu_stats_snippet, max_memory = get_device_stats()
        if DEVICE_TYPE == "xpu":
            vllm_version = ""
        else:
            try:
                vllm_version = f" vLLM: {importlib_version('vllm')}."
            except:
                vllm_version = ""

        arch_name = model_type_arch.title()
        arch_name = arch_name.replace("_Vl_", "_VL_").replace("_Moe", "_MoE")
        statistics = (
            f"==((====))==  Unsloth {__version__}: Fast {arch_name} patching. Transformers: {transformers_version}.{vllm_version}\n"
            f"   {chr(92)}{chr(92)}   /|    {gpu_stats_name}Num GPUs = {DEVICE_COUNT}. Max memory: {max_memory} GB. Platform: {platform_system}.\n"
            f"O^O/ {chr(92)}_/ {chr(92)}    Torch: {torch.__version__}. {gpu_stats_snippet} Triton: {triton_version}\n"
            f"{chr(92)}        /    Bfloat16 = {str(SUPPORTS_BFLOAT16).upper()}. FA [Xformers = {xformers_version}. FA2 = {HAS_FLASH_ATTENTION}]\n"
            f' "-____-"     Free license: http://github.com/unslothai/unsloth'
        )

        print(statistics)

        if "HF_HUB_ENABLE_HF_TRANSFER" in os.environ:
            old_hf_transfer = os.environ["HF_HUB_ENABLE_HF_TRANSFER"]
            if old_hf_transfer in ("False", "false"):
                old_hf_transfer = "0"
            if old_hf_transfer in ("True", "true"):
                old_hf_transfer = "1"
        else:
            old_hf_transfer = "0"
        if old_hf_transfer == "1":
            print(
                "Unsloth: Fast downloading is enabled - ignore downloading bars which are red colored!"
            )
        if old_hf_transfer != "0":
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

        # A download counter, to see whether environments are breaking or HF is down.
        get_statistics(kwargs.get("local_files_only", False))

        # The base plus tokenizer prefetch runs AFTER the load-mode validation below, so an invalid load_in_* combination fails without first downloading a snapshot.

        # Whether float32 was asked for rather than arrived at by upcasting: only an explicit request may suppress the V100/T4 float16 autocast (#4082).
        user_float32 = _requested_float32(dtype)
        if dtype is None:
            dtype = torch.float16 if not SUPPORTS_BFLOAT16 else torch.bfloat16
        elif os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1":
            if dtype == torch.float16:
                dtype = torch.bfloat16
        # XPU runs an explicit bf16 request (emulated if need be), as before the native-bf16 probe.
        elif dtype == torch.bfloat16 and not SUPPORTS_BFLOAT16 and not xpu_keeps_explicit_bf16():
            logger.warning_once("Device does not support bfloat16. Will change to float16.")
            dtype = torch.float16
        if (
            dtype == torch.bfloat16
            and DEVICE_TYPE == "xpu"
            and fast_inference
            and is_vLLM_available()
            and xpu_vllm_refuses_bf16()
        ):
            if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1":
                # This model needs bf16 or float32 (float16 gives NaN gradients): fail before loading.
                raise RuntimeError(
                    "Unsloth: vLLM does not accept bfloat16 on this Intel GPU, and this model cannot "
                    "run in float16. Load it with fast_inference = False."
                )
            logger.warning_once(
                "Unsloth: vLLM does not accept bfloat16 on this Intel GPU. Will change to float16."
            )
            dtype = torch.float16
        assert dtype in (torch.float16, torch.bfloat16, torch.float32)

        bnb_compute_dtype = dtype
        do_forced_float32 = False
        if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1":
            print(
                f"Unsloth: Using float16 precision for {model_type_arch} won't work! Using float32."
            )
            bnb_compute_dtype = torch.float16
            do_forced_float32 = True

        custom_datatype = None
        correct_dtype = None
        # custom_datatype has to stay None when unset: the consumer below tests `is not None` and would walk every module of every model to exec("").
        _raw_custom_dtype, _code_is_trusted = trusted_custom_dtype()
        if _raw_custom_dtype != "":
            assert _raw_custom_dtype.count(";") >= 4
            checker, _dtype, _bnb_compute_dtype, _custom_datatype, execute_code = (
                _raw_custom_dtype.split(";", 4)
            )
            allow_all_runs = checker == "all"
            allow_float16_runs = (checker == "float16" or checker == "torch.float16") and (
                dtype == torch.float16 or os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1"
            )
            if allow_all_runs or allow_float16_runs:
                # A table lookup, not eval: these fields NAME a dtype.
                _resolved_dtype = resolve_dtype(_dtype)
                if _resolved_dtype is not None:
                    dtype = _resolved_dtype
                _resolved_bnb_compute_dtype = resolve_dtype(_bnb_compute_dtype)
                if _resolved_bnb_compute_dtype is not None:
                    bnb_compute_dtype = _resolved_bnb_compute_dtype
                correct_dtype = bnb_compute_dtype
                # The last two fields are code, run only when this process set the variable; an inherited environment picks dtypes but injects nothing.
                if _code_is_trusted:
                    custom_datatype = _custom_datatype
                    if len(execute_code.strip()) != 0:
                        exec(execute_code)
                else:
                    logger.warning(
                        "Unsloth: Ignoring the code in `UNSLOTH_FORCE_CUSTOM_DTYPE` "
                        "because it was not set by Unsloth."
                    )
                    custom_datatype = None
            else:
                custom_datatype = None
                correct_dtype = None

        if auto_config is None:
            auto_config = AutoConfig.from_pretrained(
                model_name,
                token = token,
                trust_remote_code = trust_remote_code,
                local_files_only = local_files_only,
                revision = _resolved_revision(model_name, _revision, token, local_files_only),
            )
        backfill_fp8_modules_to_convert(
            auto_config,
            model_name,
            token,
            _revision,
            local_files_only = local_files_only,
            subfolder = kwargs.get("subfolder"),
            cache_dir = kwargs.get("cache_dir"),
            variant = kwargs.get("variant"),
        )
        # Remote classes shadowing a native name can differ in attention flags.
        _builds_remote_class, _remote_class = resolve_remote_code_model_class(
            auto_model,
            auto_config,
            model_name,
            trust_remote_code = trust_remote_code,
            token = token,
            revision = _revision,
            local_files_only = local_files_only,
            **{k: kwargs.get(k, None) for k in _REMOTE_CLASS_HUB_OPTIONS},
        )
        model_class = _remote_class or resolve_model_class(
            auto_model,
            auto_config,
            revision = _revision,
            code_revision = kwargs.get("code_revision"),
            token = token,
            cache_dir = kwargs.get("cache_dir"),
            proxies = kwargs.get("proxies"),
            local_files_only = local_files_only,
            force_download = kwargs.get("force_download", None),
            trust_remote_code = trust_remote_code,
        )
        # Forced float32 loads in bfloat16 then casts to float16. Resolved here, not at the load, because attention resolution and the device-map planner both size the same dtype.
        torch_dtype = dtype
        if do_forced_float32:
            torch_dtype = torch.bfloat16
        # What attention actually runs in, not the load dtype: the UNSLOTH_FORCE_CUSTOM_DTYPE families (csm, falcon_h1, nemotron_h) load float32 for Mamba precision then cast projections back to correct_dtype, so flash stays.
        attn_dtype = correct_dtype if correct_dtype is not None else torch_dtype
        _attn_class, _attn_supports_sdpa = attention_class_for_load(
            model_class, _builds_remote_class, _remote_class, supports_sdpa
        )
        attn_impl = resolve_attention_implementation(
            _attn_class,
            auto_config,
            requested_attn_implementation = kwargs.get("attn_implementation", None),
            supports_sdpa = _attn_supports_sdpa,
            dtype = attn_dtype,
        )
        _explicit_flex = requests_flex_attention(kwargs.get("attn_implementation", None))

        # FP8 models: get_model_name already redirected to the BF16 sibling if the model ships FP8 weights, so just update it here for sanity.
        auto_config.model_name = model_name
        kwargs["attn_implementation"] = attn_impl

        bnb_config = None
        user_quantization_config = _with_architecture_skip_modules(
            kwargs.get("quantization_config", None), model_types
        )
        if user_quantization_config is not None:
            kwargs["quantization_config"] = user_quantization_config

        from .loader_utils import (
            check_and_disable_bitsandbytes_loading,
            gptq_trainable_quantization_config,
            quantization_config_selects_bnb_4bit,
            sync_unsloth_model_name_bnb_flags,
            gpt_oss_keeps_checkpoint_quantization,
        )
        from .fp8_to_nf4 import fp8_to_nf4_planner_quantization_config

        # The loader passes load_in_4bit=False with an explicit config, so a bnb 4-bit config is the request.
        _explicit_bnb_4bit = user_quantization_config is not None and (
            quantization_config_selects_bnb_4bit(user_quantization_config)
        )
        # Read before the call below drops the marker; merged exports never had it and plan from the repo as before.
        _inkling2_modelopt = inkling2_owns_modelopt_quantization(auto_config)
        _checked_4bit, _checked_8bit, _ = check_and_disable_bitsandbytes_loading(
            auto_config,
            load_in_4bit = load_in_4bit or _explicit_bnb_4bit,
            load_in_8bit = load_in_8bit,
            # Re-quantize needs the transformers 4-bit load: not vLLM, not full finetuning; explicit config must be bnb 4-bit.
            requantize_packed = not fast_inference
            and not full_finetuning
            and quantization_config_selects_bnb_4bit(user_quantization_config),
            rewrite_modelopt = not (fast_inference and is_vLLM_available()),
            token = token,
            model_name = model_name,
            revision = _revision,
            # vLLM reads the checkpoint itself, so it cannot take the in-process fp8 -> 4bit route.
            allow_fp8_to_nf4 = not (fast_inference and is_vLLM_available()),
            hub_kwargs = {
                "cache_dir": kwargs.get("cache_dir"),
                "subfolder": kwargs.get("subfolder"),
                "local_files_only": local_files_only,
            },
        )
        # A pre-quantized checkpoint left unarmed must not reach vLLM as a bitsandbytes load.
        if not (_explicit_bnb_4bit and _checked_4bit):
            load_in_4bit, load_in_8bit = _checked_4bit, _checked_8bit
        from .modelopt_fp8 import (
            keep_fp8_scale_names_on_save,
            keep_task_heads_out_of_bnb,
            keep_task_heads_unquantized,
            modelopt_planner_quantization_config,
            modelopt_rewritten,
            pop_modelopt_key_mapping,
        )

        _modelopt_rewritten = modelopt_rewritten(auto_config)
        if _modelopt_rewritten:
            keep_task_heads_unquantized(auto_config, auto_model, model_class)
        keep_task_heads_out_of_bnb(auto_config, auto_model, model_class)
        pop_modelopt_key_mapping(auto_config, kwargs, model_class)
        # Correct UNSLOTH_MODEL_NAME's bnb tokens now the effective bnb state is known (the per-load env was built before remap/disable). gpt-oss only.
        sync_unsloth_model_name_bnb_flags(
            load_in_4bit,
            load_in_8bit,
            config = auto_config,
            model_name = model_name,
            token = token,
            revision = _revision,
            subfolder = kwargs.get("subfolder"),
            cache_dir = kwargs.get("cache_dir"),
            local_files_only = local_files_only,
            variant = kwargs.get("variant"),
            use_safetensors = kwargs.get("use_safetensors"),
        )

        if full_finetuning and (load_in_4bit or load_in_8bit):
            print(
                "Unsloth: You selected full finetuning support, but 4bit / 8bit is enabled - disabling LoRA / QLoRA."
            )
            load_in_4bit = False
            load_in_8bit = False
            load_in_16bit = False
        from .fp8_to_nf4 import disarm_fp8_to_nf4, requests_bnb_4bit

        if not load_in_4bit or (
            user_quantization_config is not None and not requests_bnb_4bit(user_quantization_config)
        ):
            # An fp8 -> 4bit load parked the checkpoint's fp8 config; give it back.
            disarm_fp8_to_nf4(auto_config)

        # text_only builds the bare decoder; from model_name the planner would plan the whole VLM.
        _planner_skip_reason = None
        _planner_config = auto_config if text_only_decoder else None
        _planner_config_reason = "text_only loads a decoder the repo config does not describe"
        # Inkling 2: the planner refuses config.json's "modelopt" quantization; auto_config has that marker dropped.
        if _planner_config is None and _inkling2_modelopt:
            _planner_config = auto_config
            _planner_config_reason = (
                "this unsloth_zoo cannot plan from the resolved Inkling 2 config"
            )
        # Re-quantized packed checkpoint: config.json would size it as compressed-tensors and refuse bnb flags.
        if _planner_config is None and compressed_tensors_prepared_config(auto_config) is not None:
            _planner_config = auto_config
            _planner_config_reason = (
                "this unsloth_zoo cannot plan from the prepared config of a re-quantized checkpoint"
            )
        # Same failure from the other direction: num_labels (or an explicit auto_model) loads a task head whose `score` replaces the planned lm_head, and dispatch refuses a map with no score.weight.
        if _planner_skip_reason is None:
            _planner_skip_reason = planner_class_mismatch_reason(
                model_class,
                planner_model_class(auto_config, trust_remote_code = trust_remote_code),
            )
        # The comparison above returns None for a concrete PreTrainedModel subclass, since resolve_model_class reads auto_model._model_mapping, which only Auto classes have. Unknown is not compatible, so decline.
        if (
            _planner_skip_reason is None
            and model_class is None
            and getattr(auto_model, "_model_mapping", None) is None
        ):
            _planner_skip_reason = (
                "an explicit model class has no auto mapping, so the plan cannot be "
                "checked against the class the load builds"
            )
        # The weights load against the caller's config while the planner rebuilds the repo's from a name, so the same class with another num_hidden_layers or vocab_size gives a map that omits blocks or under-budgets weights.
        if _planner_skip_reason is None and (user_config is not None or auto_config_from_caller):
            _planner_skip_reason = (
                "a caller-supplied config may not describe the repo the planner rebuilds"
            )

        _gguf_hub_kwargs = dict(
            subfolder = kwargs.get("subfolder"),
            revision = _revision,
            token = token,
            cache_dir = kwargs.get("cache_dir"),
            local_files_only = local_files_only or None,
        )
        _nf4_hybrid_skip = nf4_hybrid_load_skip_modules(
            model_types,
            load_in_4bit,
            user_quantization_config = user_quantization_config,
            user_skip_modules = kwargs.get("llm_int8_skip_modules"),
            # An armed FP8 -> NF4 load parked the checkpoint's FP8 config: its converter owns the 16-bit list.
            checkpoint_quantization_config = getattr(auto_config, "quantization_config", None)
            or getattr(auto_config, UNSLOTH_FP8_TO_NF4_ATTR, None),
            gguf_packed = _gguf_packed_load,
            load_in_16bit = load_in_16bit,
            full_finetuning = full_finetuning,
        )
        _nf4_hybrid_extra = None
        _nf4_hybrid_dtype_bytes = (
            torch_dtype.itemsize if isinstance(torch_dtype, torch.dtype) else 2
        )
        if _nf4_hybrid_skip and nf4_hybrid_experts_only_mode() != "force":
            nf4_hybrid_prefetch_sizes(
                model_name,
                SKIP_QUANTIZATION_MODULES + _architecture_skip_modules(model_types),
                _nf4_hybrid_skip,
                token = token,
                revision = _revision,
                subfolder = kwargs.get("subfolder"),
                cache_dir = kwargs.get("cache_dir"),
                local_files_only = local_files_only,
                variant = kwargs.get("variant"),
                dtype_bytes = _nf4_hybrid_dtype_bytes,
            )

        def _nf4_hybrid_fits(hybrid = None):
            return nf4_hybrid_experts_only_fits(
                model_name,
                SKIP_QUANTIZATION_MODULES + _architecture_skip_modules(model_types),
                _nf4_hybrid_skip if hybrid is None else hybrid,
                requested_device_map(device_map),
                token = token,
                revision = _revision,
                subfolder = kwargs.get("subfolder"),
                cache_dir = kwargs.get("cache_dir"),
                local_files_only = local_files_only,
                variant = kwargs.get("variant"),
                dtype_bytes = _nf4_hybrid_dtype_bytes,
                max_memory = (
                    planner_kwargs_with_max_memory(device_map_planner_kwargs, kwargs) or {}
                ).get("max_memory"),
            )

        def _nf4_hybrid_not_kept(reason):
            extra = f" (+{_nf4_hybrid_extra / 1024**3:.1f} GB)" if _nf4_hybrid_extra else ""
            print(
                "Unsloth: NF4 on every linear of this hybrid MoE, as before: keeping attention, linear attention "
                f"and the shared expert in 16 bit{extra} was skipped because {reason}. "
                "UNSLOTH_NF4_HYBRID_EXPERTS_ONLY=1 keeps them anyway."
            )
            return []

        def _nf4_hybrid_kept():
            extra = f" (+{_nf4_hybrid_extra / 1024**3:.1f} GB)" if _nf4_hybrid_extra else ""
            print(
                "Unsloth: NF4 quantizes only the routed experts of this hybrid MoE; attention, linear "
                f"attention and the shared expert stay in 16 bit{extra}. "
                "UNSLOTH_NF4_HYBRID_EXPERTS_ONLY=0 quantizes them too."
            )

        def _nf4_hybrid_before_auto_plan():
            # (the list wanted, the list the planner sizes): the old NF4 list unless forced.
            check = bool(_nf4_hybrid_skip) and nf4_hybrid_experts_only_mode() != "force"
            return _nf4_hybrid_skip, ([] if check else _nf4_hybrid_skip)

        def _nf4_hybrid_after_auto_plan(wanted, layers, planned_map, embedding):
            # The 16-bit modules join only if the old NF4 plan offloads nothing and their headers fit its budgets.
            nonlocal _nf4_hybrid_extra
            if not wanted or _nf4_hybrid_skip:
                if _nf4_hybrid_skip:
                    _nf4_hybrid_kept()
                return _nf4_hybrid_skip
            keep, reason = nf4_hybrid_auto_offload_decision((layers, planned_map, embedding))
            plan = auto_block_swap_last_plan()
            if keep and plan is None:
                # The planner declined (every layer loads onto the GPU): size it as a plain load.
                keep, _nf4_hybrid_extra, reason = _nf4_hybrid_fits(wanted)
            elif keep:
                keep, _nf4_hybrid_extra, reason = nf4_hybrid_auto_resident_fits(
                    model_name,
                    SKIP_QUANTIZATION_MODULES + _architecture_skip_modules(model_types),
                    wanted,
                    getattr(plan, "budgets", None),
                    getattr(plan, "reserve_bytes", 0),
                    token = token,
                    revision = _revision,
                    subfolder = kwargs.get("subfolder"),
                    cache_dir = kwargs.get("cache_dir"),
                    local_files_only = local_files_only,
                    variant = kwargs.get("variant"),
                    dtype_bytes = _nf4_hybrid_dtype_bytes,
                )
            if not keep:
                return _nf4_hybrid_not_kept(reason)
            _nf4_hybrid_kept()
            return wanted

        # offload_layers = "auto" decides from its own plan below.
        if _nf4_hybrid_skip and _offload_layers != "auto":
            _nf4_hybrid_keep, _nf4_hybrid_extra, _nf4_hybrid_reason = _nf4_hybrid_fits()
            if _nf4_hybrid_keep:
                _nf4_hybrid_kept()
            else:
                _nf4_hybrid_skip = _nf4_hybrid_not_kept(_nf4_hybrid_reason)

        _auto_offload_multi_gpu = _offload_layers == "auto" and auto_block_swap_spans_gpus(
            requested_device_map(device_map),
            planner_kwargs_with_max_memory(device_map_planner_kwargs, kwargs),
        )

        def _resolve_device_map(device_map):
            return resolve_unsloth_device_map(
                requested_device_map(device_map),
                model_name,
                fast_inference = fast_inference,
                full_finetuning = full_finetuning,
                planner_kwargs = planner_kwargs_with_max_memory(device_map_planner_kwargs, kwargs),
                skip_reason = _planner_skip_reason,
                planner_config = _planner_config,
                planner_config_reason = _planner_config_reason,
                # Packed GGUF layers stay GGUF blocks; a model rebuilt from the config would size them dense.
                planner_inputs = (
                    lambda: gguf_packed_planner_inputs(
                        model_name,
                        kwargs.get("gguf_file"),
                        auto_config,
                        torch_dtype if isinstance(torch_dtype, torch.dtype) else None,
                        _gguf_hub_kwargs,
                    )
                )
                if _gguf_packed_load
                else None,
                **planner_config_overrides(kwargs),
                token = token,
                trust_remote_code = trust_remote_code,
                **planner_hub_kwargs(kwargs),
                # Pin the revision the load uses; unpinned, the planner sizes a different checkpoint.
                revision = _revision,
                **add_dtype_kwargs(torch_dtype),
                # Flags alone would plan 4bit at full precision: loader.py clears them when a caller config is forwarded.
                **planner_quantization_kwargs(
                    **compressed_tensors_planner_quantization(
                        auto_config, load_in_4bit, load_in_8bit, user_quantization_config
                    ),
                    rewritten_quantization_config = modelopt_planner_quantization_config(
                        auto_config, dequantize = load_in_16bit
                    )
                    if _modelopt_rewritten
                    else fp8_to_nf4_planner_quantization_config(
                        auto_config,
                        SKIP_QUANTIZATION_MODULES + _architecture_skip_modules(model_types),
                    ),
                    extra_skip_modules = (_architecture_skip_modules(model_types) + _nf4_hybrid_skip)
                    or None,
                ),
            )

        # Before the default map loses its marker: a Gemma 3n / 4 E model may fit only with its per-layer table in RAM.
        _host_tables = (
            not (_offload_layers or fast_inference or full_finetuning or _gguf_packed_load)
            and user_quantization_config is None
            and load_may_need_host_tables(auto_config, torch_dtype, device_map, offload_embedding)
        )
        if not _auto_offload_multi_gpu:
            device_map = _resolve_device_map(device_map)

        if int(load_in_4bit) + int(load_in_8bit) + int(load_in_16bit) >= 2:
            raise RuntimeError(
                "Unsloth: Can only load in 4bit or 8bit or 16bit, not a combination!"
            )
        if (
            _offload_layers
            and not _auto_offload_multi_gpu
            and block_swap_load_device(device_map) is None
        ):
            _offload_layers = refuse_block_swap_load(
                _offload_layers,
                "needs every layer on one GPU; pass offload_layers to get_peft_model instead.",
            )

        # text_only: the planner sizes the decoder that loads from its resolved config.
        _plan_text_decoder = text_only_decoder and planner_takes_config()

        def _auto_plan_kwargs(hybrid_skip, gguf_kwargs, gguf_skip):
            return dict(
                max_seq_length = max_seq_length,
                offload_embedding = bool(offload_embedding),
                planner_kwargs = planner_kwargs_with_max_memory(device_map_planner_kwargs, kwargs),
                placement = "spread",
                skip_reason = gguf_skip
                or _planner_skip_reason
                or (
                    "the planner cannot rebuild this checkpoint's prepared config"
                    if _planner_config is not None and not gguf_kwargs and not _plan_text_decoder
                    else None
                ),
                **(
                    {"config": planner_text_config(_planner_config, model_name)}
                    if _plan_text_decoder and not gguf_kwargs
                    else {}
                ),
                **planner_config_overrides(kwargs),
                token = token,
                trust_remote_code = trust_remote_code,
                **planner_hub_kwargs(kwargs),
                revision = _revision,
                **add_dtype_kwargs(torch_dtype),
                **planner_quantization_kwargs(
                    **compressed_tensors_planner_quantization(
                        auto_config, load_in_4bit, load_in_8bit, user_quantization_config
                    ),
                    rewritten_quantization_config = modelopt_planner_quantization_config(
                        auto_config, dequantize = load_in_16bit
                    )
                    if _modelopt_rewritten
                    else fp8_to_nf4_planner_quantization_config(
                        auto_config,
                        SKIP_QUANTIZATION_MODULES + _architecture_skip_modules(model_types),
                    ),
                    extra_skip_modules = (_architecture_skip_modules(model_types) + hybrid_skip)
                    or None,
                ),
                **gguf_kwargs,
            )

        _embedding_needed = None
        _ddp_auto_swap = False
        _expert_lora_note = None
        _expert_lora_rank = None
        _auto_depth = None
        _offload_layers_auto = _offload_layers == "auto"
        if _offload_layers == "auto":
            _gguf_plan_kwargs, _gguf_plan_skip = (
                gguf_packed_auto_offload_plan(
                    model_name,
                    kwargs.get("gguf_file"),
                    auto_config,
                    torch_dtype,
                    **_gguf_hub_kwargs,
                )
                if _gguf_packed_load
                else ({}, None)
            )
            _nf4_hybrid_wanted, _nf4_hybrid_skip = _nf4_hybrid_before_auto_plan()
            _ddp_auto_swap = ddp_auto_block_swap_launch(requested_device_map(device_map))
            _offload_layers, device_map, _embedding_needed = resolve_auto_block_swap(
                requested_device_map(device_map),
                model_name,
                **_auto_plan_kwargs(_nf4_hybrid_skip, _gguf_plan_kwargs, _gguf_plan_skip),
            )
            _nf4_hybrid_skip = _nf4_hybrid_after_auto_plan(
                _nf4_hybrid_wanted, _offload_layers, device_map, _embedding_needed
            )
            _gguf_packed_offload = bool(_offload_layers and _gguf_packed_load)
            if _auto_offload_multi_gpu and not _offload_layers:
                # Nothing goes to host RAM: the map planner places the whole model.
                device_map = _resolve_device_map(device_map)
            _ddp_auto_swap = _ddp_auto_swap and _embedding_needed is not None
            _expert_lora_note = auto_plan_expert_lora_note()
            _expert_lora_rank = auto_plan_expert_lora_rank() or 0
            _auto_depth = auto_block_swap_last_depth()
            if _ddp_auto_swap:
                # DDP refuses a CPU parameter.
                offload_embedding = False
        if _host_tables:
            _embedding_needed = load_needs_host_tables(
                device_map, model_name, **_auto_plan_kwargs(_nf4_hybrid_skip, {}, None)
            )
        _block_swap_device = block_swap_load_device(device_map)
        if (_offload_layers or _embedding_needed) and _block_swap_device is not None:
            # A placement strategy would spill the host-bound weights to the CPU, which 4-bit loads refuse.
            device_map = {"": _block_swap_device}
        # After the Block Swap decisions: Auto plans only `{"": N}`, and the collapse above would re-cover the CPU-kept table.
        device_map = exclude_no_placement_params(device_map, model_class, auto_config)
        _block_swap_state = None
        # A block swap over a multi-GPU map is still a split model: its dispatch hooks need the same repair.
        _swap_spans_gpus = (
            bool(_offload_layers)
            and _auto_offload_multi_gpu
            and block_swap_load_device(device_map) is None
        )

        # Prefetch the repo (killable child) so the in-process load is a cache hit. vLLM owns the download only when actually available; if it was requested but is missing, the load falls through in-process, so warm the weights here.
        _vllm_owns_weights = fast_inference and is_vLLM_available()
        _prefetched = maybe_prefetch_hf_snapshot(
            model_name,
            token = token,
            revision = kwargs.get("revision"),
            cache_dir = kwargs.get("cache_dir"),
            local_files_only = kwargs.get("local_files_only", False),
            fast_inference = _vllm_owns_weights,
            subfolder = kwargs.get("subfolder"),
            force_download = kwargs.get("force_download", False),
            use_safetensors = kwargs.get("use_safetensors"),
            from_tf = kwargs.get("from_tf", False),
            from_flax = kwargs.get("from_flax", False),
            # A bare load reads only ROOT weights, so skip subdir weights; ignored when a subfolder is set.
            weights_at_root = True,
            variant = kwargs.get("variant"),  # forward so the warm keeps the variant .bin
            gguf_file = kwargs.get(
                "gguf_file"
            ),  # forward so the warm fetches the GGUF (else ignored)
        )
        # The child did the forced download; clear the flag so the load reuses the warm cache.
        if _prefetched and kwargs.get("force_download", False):
            kwargs["force_download"] = False

        # Warm a SEPARATE tokenizer repo only. Not model_name: this runs before fast_inference_setup may remap the repo, so it would warm the wrong one.
        _tokenizer_repo = (
            tokenizer_name if (isinstance(tokenizer_name, str) and tokenizer_name) else model_name
        )
        _warm_tokenizer_repo = (
            isinstance(_tokenizer_repo, str)
            and bool(_tokenizer_repo)
            and _tokenizer_repo != model_name
        )
        if _warm_tokenizer_repo:
            # No revision: this only runs when the repo differs from the pinned one.
            maybe_prefetch_hf_snapshot(
                _tokenizer_repo,
                token = token,
                cache_dir = kwargs.get("cache_dir"),
                local_files_only = kwargs.get("local_files_only", False),
                tokenizer_only = True,
            )

        _skip_modules = SKIP_QUANTIZATION_MODULES.copy() + _architecture_skip_modules(model_types)

        if load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit = True,
                bnb_4bit_use_double_quant = True,
                bnb_4bit_quant_type = "nf4",
                bnb_4bit_compute_dtype = bnb_compute_dtype,
                llm_int8_skip_modules = _skip_modules
                + [m for m in _nf4_hybrid_skip if m not in _skip_modules],
            )
            if fsdp2_requested():
                # FSDP2 shards packed 4-bit bytes only in a float storage dtype; the compute dtype makes its
                # mixed precision cast of them a no-op.
                set_fsdp2_quant_storage(bnb_config, bnb_compute_dtype)
        elif load_in_8bit:
            bnb_config = BitsAndBytesConfig(
                load_in_8bit = True,
                llm_int8_skip_modules = _skip_modules,
            )
        elif load_in_16bit:
            bnb_config = None
        elif not load_in_4bit and not load_in_8bit and not full_finetuning:
            # FastModel passes load_in_4bit = False with a quantization_config, which still quantizes.
            # A packed GGUF base keeps its own quantization.
            if user_quantization_config is None and not kwargs.get("gguf_packed"):
                print(
                    "Unsloth: QLoRA and full finetuning all not selected. Switching to 16bit LoRA."
                )

        bfloat16_mixed_precision = False
        if full_finetuning:
            os.environ["UNSLOTH_ENABLE_FULL_FINETUNING"] = "1"
            if do_forced_float32 and not SUPPORTS_BFLOAT16:
                # Forced float32 loads bf16 then casts, but without bf16 the trainer keeps float32 (no autocast).
                print(
                    f"Unsloth: {model_type_arch} cannot train in float16 and this GPU has no bfloat16, "
                    "so full finetuning runs in float32."
                )
            elif dtype == torch.bfloat16:
                if float32_mixed_precision != True:
                    print(
                        f"Unsloth: Using bfloat16 full finetuning which cuts memory usage by 50%.\n"
                        f"To enable float32 training, use `float32_mixed_precision = True` during FastLanguageModel.from_pretrained"
                    )
                else:
                    print(
                        f"Unsloth: Using full float32 full finetuning. "
                        f"To enable bfloat16 training to reduce VRAM usage by 50% albeit with a slightly higher loss, do:\n"
                        "use `float32_mixed_precision = False` during FastLanguageModel.from_pretrained"
                    )
                    os.environ["UNSLOTH_BFLOAT16_MIXED_PRECISION"] = "1"
                    bfloat16_mixed_precision = True
            elif dtype == torch.float32:
                print("Unsloth: Using float32 full finetuning.")
            else:
                print(
                    "Unsloth: Float16 full finetuning uses more memory since we upcast weights to float32."
                )
        else:
            os.environ["UNSLOTH_ENABLE_FULL_FINETUNING"] = "0"

        # Fix AttributeError: 'BitsAndBytesConfig' object has no attribute 'get_loading_attributes'.
        if bnb_config is not None:
            _give_loading_attributes(type(bnb_config))

        # Cannot be None, since HF now checks for the config.
        if load_in_4bit or load_in_8bit:
            # Ignore load_in_4bit / load_in_8bit for MXFP4; better to get the config file.
            if gpt_oss_keeps_checkpoint_quantization(model_name, auto_config, load_in_4bit):
                pass
            else:
                if user_quantization_config is None:
                    kwargs["quantization_config"] = bnb_config
        else:
            if auto_config is None:
                auto_config = AutoConfig.from_pretrained(
                    model_name,
                    token = token,
                    trust_remote_code = trust_remote_code,
                    local_files_only = local_files_only,
                    revision = _resolved_revision(model_name, _revision, token, local_files_only),
                )
            if hasattr(auto_config, "quantization_config"):
                from transformers.quantizers.auto import (
                    AUTO_QUANTIZATION_CONFIG_MAPPING,
                )

                quantization_config = auto_config.quantization_config
                quant_method = quantization_config["quant_method"]
                if (
                    quant_method == "bitsandbytes"
                    and "bitsandbytes" not in AUTO_QUANTIZATION_CONFIG_MAPPING
                ):
                    if "bitsandbytes_4bit" not in AUTO_QUANTIZATION_CONFIG_MAPPING:
                        raise KeyError(
                            "Unsloth: AUTO_QUANTIZATION_CONFIG_MAPPING does not have `bitsandbytes_4bit`"
                        )
                    quantizer = AUTO_QUANTIZATION_CONFIG_MAPPING["bitsandbytes_4bit"]
                else:
                    quantizer = AUTO_QUANTIZATION_CONFIG_MAPPING.get(quant_method)
                # In process, an unknown method would load quantized tensors unscaled; only vLLM may.
                if quantizer is None and not (fast_inference and is_vLLM_available()):
                    raise KeyError(
                        f"Unsloth: transformers cannot load this `{quant_method}` checkpoint in process."
                    )
                quantizer_kwargs = {}
                # Full finetuning must dequantize fp8 on load, else training casts fp8 storage without its scales.
                _fp8_full_finetune = full_finetuning and str(quant_method).lower() == "fp8"
                if (
                    _fp8_full_finetune
                    and user_quantization_config is None
                    and quantizer is not None
                    and "dequantize" not in inspect.signature(quantizer).parameters
                ):
                    raise RuntimeError(
                        "Unsloth: full finetuning an FP8 checkpoint needs it dequantized on load, which this "
                        "transformers version cannot do (its FineGrainedFP8Config has no `dequantize`). "
                        "Upgrade transformers, use the BF16 version of the model, or train LoRA instead."
                    )
                if quant_method == "compressed-tensors" or quantizer is None:
                    pass
                else:
                    # Cannot dequantize (MXFP4 would become BF16), except LoRA with zoo's packed experts.
                    if (
                        load_in_16bit
                        or _fp8_full_finetune
                        or _mxfp4_lora_keeps_experts_packed(
                            quant_method,
                            full_finetuning,
                            device_map,
                            model_name,
                            kwargs.get("max_memory", None),
                            _revision,
                            kwargs.get("variant", None),
                            kwargs.get("cache_dir", None),
                            kwargs.get("subfolder", None),
                            kwargs.get("local_files_only", False),
                            token,
                            kwargs.get("use_safetensors", None),
                            getattr(auto_config, "num_hidden_layers", None),
                        )
                    ) and "dequantize" in inspect.signature(quantizer).parameters:
                        quantizer_kwargs["dequantize"] = True
                    try:
                        quantization_config = quantizer.from_dict(
                            quantization_config, **quantizer_kwargs
                        )
                    except:
                        pass
                    if user_quantization_config is None:
                        kwargs["quantization_config"] = quantization_config

        # Replaces the checkpoint's own GPTQ config built above; vLLM reads the checkpoint itself and picks its own kernel.
        if not (fast_inference and is_vLLM_available()):
            _gptq_config = gptq_trainable_quantization_config(auto_config, user_quantization_config)
            if _gptq_config is not None:
                kwargs["quantization_config"] = _gptq_config

        # torch_dtype is resolved above, where the device-map planner also needs it.
        kwargs = add_dtype_kwargs(torch_dtype, kwargs)
        kwargs = gguf_dequantize_kwargs(kwargs)

        config_attn_impl = kwargs.get("attn_implementation", None)
        if config_attn_impl is None:
            config_attn_impl = "sdpa" if supports_sdpa else "eager"
        if auto_config is None:
            auto_config = AutoConfig.from_pretrained(
                model_name,
                token = token,
                trust_remote_code = trust_remote_code,
                local_files_only = local_files_only,
                revision = _resolved_revision(model_name, _revision, token, local_files_only),
            )
        _set_attn_impl(auto_config, config_attn_impl)
        model_config = auto_config
        if user_rope_scaling is not None:
            if fast_inference and is_vLLM_available():
                import inspect as _inspect
                from unsloth_zoo.vllm_utils import load_vllm as _load_vllm
                _vllm_rope_scaling(
                    user_rope_scaling,
                    "rope_scaling" in _inspect.getfullargspec(_load_vllm).args,
                    is_vlm = getattr(model_config, "get_text_config", lambda: model_config)()
                    is not model_config,
                )
            # vLLM gets what the model got (theta, original window, layout keys filled in).
            user_rope_scaling = (
                _apply_user_rope_scaling(model_config, user_rope_scaling) or user_rope_scaling
            )

        # sm80 / sm86: an experts-only block-FP8 checkpoint keeps its experts FP8 (fused W8A16 software decode).
        _keep_fp8_experts = False
        from unsloth_zoo.utils import get_quant_type as _get_quant_type

        if _get_quant_type(model_config) == "fp8":
            from ._fp8_experts_sm80 import fp8_experts_stay_fp8_below_sm89
            def _fp8_weight_map():
                return _load_fp8_weight_map(
                    model_name,
                    kwargs.get("local_files_only", False),
                    token,
                    revision = kwargs.get("revision"),
                    subfolder = kwargs.get("subfolder"),
                    cache_dir = kwargs.get("cache_dir"),
                    variant = kwargs.get("variant"),
                    index_only = True,
                )

            _keep_fp8_experts = fp8_experts_stay_fp8_below_sm89(
                model_config,
                _fp8_weight_map,
                dtype = dtype,
                load_in_4bit = load_in_4bit,
                load_in_8bit = load_in_8bit,
                full_finetuning = full_finetuning,
                fast_inference = bool(fast_inference),
                load_in_16bit = load_in_16bit,
                # The checkpoint's own config rebuilt above is fine; a caller's config or a dequantizing one is not.
                quantization_config = user_quantization_config,
                dequantize = bool(getattr(kwargs.get("quantization_config"), "dequantize", False)),
            )
        verify_fp8_support_if_applicable(
            model_config,
            fast_inference = bool(fast_inference and is_vLLM_available()),
            keep_fp8_experts = _keep_fp8_experts,
        )

        raise_handler = RaiseUninitialized()
        try:
            # get_peft_model(offload_layers = "auto") may move it later, unless the caller said no.
            _offload_embedding_mode = False if fast_inference else offload_embedding
            if offload_embedding and fast_inference:
                if offload_embedding != OFFLOAD_EMBEDDING_AUTO:
                    print(
                        "Unsloth: Not offloading embeddings; incompatible with fast_inference (vLLM)."
                    )
                offload_embedding = False
            if not fast_inference:
                # Prevent load_in_fp8 from being forwarded into HF internal model loading.
                load_in_fp8 = kwargs.pop("load_in_fp8", load_in_fp8)
                # Transformers 5.x @strict config classes reject unexpected kwargs, so move config-level attributes onto the config object directly.
                _num_labels = kwargs.pop("num_labels", None)
                if _num_labels is not None:
                    set_task_config_attr(model_config, "num_labels", _num_labels)
                for _cfg_key in ("id2label", "label2id", "problem_type"):
                    _cfg_val = kwargs.pop(_cfg_key, None)
                    if _cfg_val is not None:
                        set_task_config_attr(model_config, _cfg_key, _cfg_val)
                _cfg_val = kwargs.pop("max_position_embeddings", None)
                if _cfg_val is not None:
                    setattr(model_config, "max_position_embeddings", _cfg_val)
                if "bailing_hybrid" in (model_types or ()):
                    from ..import_fixes import fix_transformers_bailing_hybrid_low_rank_query
                    fix_transformers_bailing_hybrid_low_rank_query()
                with _tolerate_dtype_cast_on_quantized_model(
                    bool(trust_remote_code)
                    and (
                        load_in_4bit
                        or load_in_8bit
                        or kwargs.get("quantization_config") is not None
                    )
                ):
                    try:
                        with (
                            gguf_packed_offload_disk(_gguf_packed_offload),
                            gguf_input_embedding_on_host(
                                bool(_offload_embedding_mode) and not is_distributed()
                            ),
                            begin_block_swap_load(
                                _offload_layers, device_map, embeddings = bool(_embedding_needed)
                            ) as (_block_swap_state),
                            sync_load_when_quantizing(
                                kwargs.get("quantization_config"), model_config
                            ),
                            keep_fp8_experts_below_sm89(_keep_fp8_experts),
                        ):
                            try:
                                model = auto_model.from_pretrained(
                                    model_name,
                                    config = model_config,
                                    device_map = device_map,
                                    token = token,
                                    trust_remote_code = trust_remote_code,
                                    **_kwargs_with_resolved_revision(model_name, kwargs, token),
                                )
                            except RuntimeError as error:
                                explained = explain_weight_conversion_error(error)
                                if explained is None:
                                    raise
                                raise explained from error
                    finally:
                        # The load deep-copied the config; give the caller's object its fp8 block back.
                        disarm_fp8_to_nf4(model_config)
                # Before extracting the text core, which does not carry hf_device_map over.
                fall_back_from_flash_attention_on_pre_ampere(model)
                model = _text_trainable_core(
                    model, text_intent = bool(text_only) if text_intent is None else bool(text_intent)
                )
                # After extraction, so a discarded vision / audio tower on an older card does not count.
                # Forced float32 loads bf16 only to cast to float16 later, so pass no dtype here.
                check_mixed_gpu_placement(model, None if do_forced_float32 else dtype)
                # Save the standalone decoder under its own names, not the composite prefix it was read from.
                _drop_text_only_key_mapping(model, _text_key_mapping)
                _inherit_gradient_checkpointing_support(model)
                warn_if_bitsandbytes_quantized_nothing(
                    model, kwargs.get("quantization_config", None), model_name
                )
                if text_only_decoder:
                    # Must run before offload / hooks capture the weights.
                    _cast_text_only_prequantized_params(model, torch_dtype)
                # transformers 5 leaves remote code's non-persistent buffers (RoPE inv_freq, decay slopes) uninitialised.
                restore_remote_code_non_persistent_buffers(model)
                # Before _attach_bnb_multidevice_hooks (it returns early while offload_embedding is True), and after
                # remote code repair so the offload reads the real input embeddings.
                apply_remote_code_shims(model)
                _gguf_embedding_on_host = settle_gguf_host_embedding(
                    model,
                    _offload_embedding_mode,
                    max_seq_length,
                    needed = True if _embedding_needed else None,
                )
                offload_embedding = _resolve_offload_embedding(
                    model,
                    True if _gguf_embedding_on_host else offload_embedding,
                )

                if _block_swap_state is None or _swap_spans_gpus:
                    _attach_bnb_multidevice_hooks(
                        model,
                        load_in_4bit = load_in_4bit,
                        load_in_8bit = load_in_8bit,
                        offload_embedding = offload_embedding,
                        fast_inference = fast_inference,
                    )
                _no_placement_hooked = _hook_no_placement_ancestors(model)
                if _no_placement_hooked:
                    logger.info(
                        f"Unsloth: hooked {_no_placement_hooked} module(s) above the CPU-kept "
                        "no-placement table so their inputs follow the map."
                    )
                _aligned_root_device = _align_root_hook_with_input_embeddings(model)
                if _aligned_root_device is not None:
                    logger.info(
                        f"Unsloth: inputs now go straight to {_aligned_root_device}, where the input "
                        "embedding lives, instead of through the first device in the map."
                    )
                _move_gemma4_token_types_to_input_embeddings(model)
                # Re-apply block-fp8 weight_scale_inv tensors transformers dropped on load (#6200).
                _restore_dropped_fp8_scales(
                    model,
                    model_name,
                    local_files_only = local_files_only,
                    token = token,
                    revision = kwargs.get("revision"),
                    subfolder = kwargs.get("subfolder"),
                    cache_dir = kwargs.get("cache_dir"),
                    variant = kwargs.get("variant"),
                    dtype = torch_dtype,
                )
                if _dequantize_multihead_attention_out_proj(model):
                    logger.info(
                        "Unsloth: dequantized 4-bit nn.MultiheadAttention out_proj weights."
                    )
                _prepare_compressed_tensors_model(model, full_finetuning = full_finetuning)
                quantize_moe_experts_if_requested(
                    model, full_finetuning = full_finetuning, load_in_fp8 = load_in_fp8
                )
                if inkling2_nf4_experts_only():
                    convert_inkling2_packed_experts_to_nf4(model, dtype = torch_dtype)
                if full_finetuning:
                    _dequantize_bitsandbytes_for_full_finetuning(model, torch_dtype, model_name)
                elif fsdp2_requested():
                    prepare_fsdp2_qlora(model, bnb_compute_dtype)
                # Any dequantizing fp8 load (explicit config, pre-sm89 / CPU fallback); else a no-op.
                _drop_fp8_dequantize_conversions(model)
                if (load_in_16bit or full_finetuning) and not load_in_4bit and not load_in_8bit:
                    _dequantize_leftover_fp8_params(
                        model,
                        model_name,
                        torch_dtype,
                        local_files_only = local_files_only,
                        token = token,
                        revision = kwargs.get("revision"),
                        subfolder = kwargs.get("subfolder"),
                        cache_dir = kwargs.get("cache_dir"),
                        variant = kwargs.get("variant"),
                    )
                if hasattr(model, "generate"):
                    model.fast_generate = make_fast_generate_wrapper(model.generate)
                    model.fast_generate_batches = error_out_no_vllm
                # "auto" moves it only when memory is tight, here and again in get_peft_model.
                model._unsloth_offload_embedding_mode = _offload_embedding_mode
                if _gguf_embedding_on_host:
                    pass
                elif offload_embedding:
                    offload_input_embedding(model)
                elif _offload_embedding_mode == OFFLOAD_EMBEDDING_AUTO and _embedding_needed:
                    _offload_embedding_for_room(model, require_frozen = False)
                elif _offload_embedding_mode == OFFLOAD_EMBEDDING_AUTO:
                    offload_embedding_if_tight(model, max_seq_length, at_load = True)
                elif _offload_embedding_mode:
                    # A tied input embedding stays; untied per-layer tables still move.
                    offload_spare_embeddings(model, require_frozen = False)
            else:
                from .loader_utils import refuse_fast_inference_use_async

                refuse_fast_inference_use_async(kwargs.get("use_async", False))
                from unsloth_zoo.vllm_utils import (
                    load_vllm,
                    get_vllm_state_dict,
                    convert_vllm_to_huggingface,
                    generate_batches,
                    get_lora_supported_ranks,
                )

                if full_finetuning:
                    max_lora_rank = max(get_lora_supported_ranks())
                    raise NotImplementedError(
                        "Unsloth: `fast_inference=True` cannot be used together with `full_finetuning=True`.\n"
                        "Reason: fast_inference is optimized for inference-only workflows and "
                        "does not currently support full fine-tuning.\n"
                        "Workaround: disable fast_inference, or use parameter-efficient fine-tuning "
                        f"(e.g. LoRA with rank r={max_lora_rank})."
                    )

                model_config.model_name = model_name

                if fast_inference:
                    fast_inference, model_name = fast_inference_setup(model_name, model_config)

                fp8_mode = None
                if load_in_fp8 != False:
                    fp8_mode = _get_fp8_mode_and_check_settings(
                        load_in_fp8,
                        fast_inference,
                        full_finetuning,
                        load_in_4bit,
                        load_in_8bit,
                        load_in_16bit,
                    )

                from unsloth_zoo.utils import get_quant_type
                from .loader_utils import refuse_fast_inference_load_in_8bit

                refuse_fast_inference_load_in_8bit(
                    load_in_8bit,
                    model_config,
                    kwargs.get("quantization_config", None),
                )

                # Mirrors load_vllm's bnb loader test, so prequantized bnb-4bit is refused too.
                # Every sparse MoE, text ones too: vLLM's MoE LoRA layer rejects the bnb MoE
                # method ("Old-style modular kernel not supported", vLLM 0.31 lora/layers/fused_moe.py).
                if (
                    load_in_4bit
                    or load_in_8bit
                    or str(model_name).lower().endswith("-bnb-4bit")
                    or get_quant_type(model_config) == "bitsandbytes"
                ) and _is_sparse_moe_config(model_config):
                    raise NotImplementedError(
                        f"Unsloth: fast_inference = True does not support bitsandbytes weights (load_in_4bit / load_in_8bit = True "
                        "or a prequantized bnb-4bit checkpoint) for the sparse MoE "
                        f"model {model_type_arch}: vLLM's bitsandbytes MoE experts cannot be shared with the "
                        "training model, and vLLM does not serve LoRA on bitsandbytes MoE experts.\n"
                        "Load in 16-bit (load_in_4bit = False, load_in_8bit = False), or set fast_inference = False."
                    )

                # Refuse unsupported FP8 MoE before vLLM allocates the engine.
                fp8_moe_refusal = _fp8_moe_fast_inference_refusal(model_config)
                if fp8_moe_refusal is not None:
                    raise NotImplementedError(
                        f"Unsloth: fast_inference = True cannot share the FP8 MoE experts of {model_type_arch} "
                        f"with training: {fp8_moe_refusal}.\n"
                        "Supported: block FP8 checkpoints (quant_method = 'fp8', weight_block_size = [128, 128], "
                        "dynamic activations). Load the 16-bit (BF16) checkpoint with fast_inference = True, "
                        "or set fast_inference = False."
                    )

                allowed_args = inspect.getfullargspec(load_vllm).args
                _vllm_model_name = resolve_vllm_model_path(
                    model_name,
                    token,
                    revision = _revision,
                    cache_dir = kwargs.get("cache_dir"),
                    local_files_only = local_files_only,
                    force_download = kwargs.get("force_download", False),
                    use_safetensors = kwargs.get("use_safetensors"),
                    from_tf = kwargs.get("from_tf", False),
                    from_flax = kwargs.get("from_flax", False),
                    subfolder = kwargs.get("subfolder"),
                    weights_at_root = True,
                    variant = kwargs.get("variant"),
                    gguf_file = kwargs.get("gguf_file"),
                )
                load_vllm_kwargs = dict(
                    model_name = _vllm_model_name,
                    config = model_config,
                    gpu_memory_utilization = gpu_memory_utilization,
                    max_seq_length = max_seq_length,
                    dtype = dtype,
                    float8_kv_cache = float8_kv_cache,
                    enable_lora = vllm_enable_lora,
                    max_lora_rank = max_lora_rank,
                    disable_log_stats = disable_log_stats,
                    use_bitsandbytes = load_in_4bit,
                    unsloth_vllm_standby = unsloth_vllm_standby,
                    is_vision_model = is_vlm_config,
                    fp8_mode = fp8_mode,
                )
                for allowed_arg in allowed_args:
                    if allowed_arg not in load_vllm_kwargs and allowed_arg in kwargs:
                        load_vllm_kwargs[allowed_arg] = kwargs[allowed_arg]
                # vLLM reads config.json itself: the RoPE override must reach it too, else rollouts
                # run the checkpoint's RoPE while training runs the caller's.
                if user_rope_scaling is not None:
                    load_vllm_kwargs["rope_scaling"] = _vllm_rope_scaling(
                        user_rope_scaling,
                        "rope_scaling" in allowed_args,
                        is_vlm = getattr(model_config, "get_text_config", lambda: model_config)()
                        is not model_config,
                    )

                from .ep_native import ep_env_size as _ep_env_size

                _ep_vllm = _ep_env_size() > 1
                if _ep_vllm:
                    from .ep_native import ep_vllm_family_problem, _ep_vllm_refusal

                    _ep_why = ep_vllm_family_problem(
                        getattr(
                            getattr(model_config, "get_text_config", lambda: model_config)(),
                            "model_type",
                            None,
                        )
                    )
                    if _ep_why is None and "expert_parallel" not in allowed_args:
                        _ep_why = "this unsloth_zoo has no expert parallel vLLM engine; upgrade unsloth_zoo"
                    if _ep_why is None and is_vlm_config:
                        from .ep_native import ep_vllm_vision_problem
                        _ep_why = ep_vllm_vision_problem(
                            getattr(
                                getattr(model_config, "get_text_config", lambda: model_config)(),
                                "model_type",
                                None,
                            )
                        )
                    if _ep_why is not None:
                        raise NotImplementedError(_ep_vllm_refusal(_ep_why))
                    load_vllm_kwargs["expert_parallel"] = True
                from .tp_vllm import vllm_tensor_parallel_kwargs

                load_vllm_kwargs.update(vllm_tensor_parallel_kwargs(allowed_args))
                llm = load_vllm(**load_vllm_kwargs)
                if os.environ.get("UNSLOTH_MEMORY_REPORT", "0") != "0":
                    from unsloth.utils.run_report import report_memory
                    report_memory("vLLM init", llm)

                _, quant_state_dict = get_vllm_state_dict(
                    llm,
                    config = model_config,
                    is_vision_model = is_vlm_config,
                    load_in_fp8 = load_in_fp8,
                )
                from .inkling2_packed import inkling2_vllm_training_copy_packed

                # Inkling 2: keep the training copy's experts packed like vLLM's, not dequantized to 16 bit.
                with inkling2_vllm_training_copy_packed(model_config):
                    model = convert_vllm_to_huggingface(
                        quant_state_dict,
                        model_config,
                        dtype,
                        bnb_config,
                        is_vision_model = is_vlm_config,
                    )
                if getattr(model, "_unsloth_vllm_nvfp4_layers", 0):
                    # NVFP4 layers hold vLLM's kept compressed-tensors tensors: run them W4A16 like a plain load.
                    _prepare_compressed_tensors_model(model)
                if _ep_vllm:
                    from .ep_native import ep_mark_vllm_local_experts
                    ep_mark_vllm_local_experts(model, llm)
                model.vllm_engine = llm
                llm.shared_weights = True
                model.fast_generate = model.vllm_engine.generate
                model.fast_generate_batches = functools.partial(generate_batches, model.vllm_engine)

        except ValueError as error:
            raise_if_bnb_cpu_spill(
                error,
                model_name,
                _offload_layers_requested,
                device_map = device_map,
                load_in_8bit = load_in_8bit,
                quantization_config = _quantization_config_requested,
                max_memory = kwargs.get("max_memory"),
            )
            raise
        finally:
            raise_handler.remove()
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = old_hf_transfer
        note_all_cpu_bnb_load(
            model,
            model_name,
            _offload_layers_requested,
            device_map = device_map,
            load_in_8bit = load_in_8bit,
            quantization_config = _quantization_config_requested,
            max_memory = kwargs.get("max_memory"),
        )
        if _modelopt_rewritten:
            keep_fp8_scale_names_on_save(model)

        # Qwen4Exp under fast_inference: its norms are views of vLLM's bf16 weights and already compute in float32
        # ((1 + weight.float())); a float32 copy would stop sharing them with the rollout engine. DeepSeek-V4.1
        # (weight.float() * x) marks its vLLM-shared model the same way.
        if os.environ.get("UNSLOTH_HIGH_PRECISION_LAYERNORM", "0") == "1" and not (
            (fast_inference and ("qwen4_exp" in model_types or "qwen4_moe" in model_types))
            or getattr(model, "_unsloth_vllm_shared_norms", False)
        ):
            for jj, (name, module) in enumerate(model.named_modules()):
                if (
                    name.endswith(("norm", "norm1", "norm2", "norm3", "norm4"))
                    or "layernorm" in name
                    or "layer_norm" in name
                    # Name alone splits a block: pos_norm matches, patch_ln1 does not.
                    or isinstance(module, _NORM_MODULE_TYPES)
                ) and hasattr(module, "weight"):
                    module._pre_set_compute_dtype = torch.float32
        if custom_datatype is not None:
            with torch.no_grad():
                for jj, (name, module) in enumerate(model.named_modules()):
                    exec(custom_datatype)
                cast_mixed_linear_inputs(model, torch_dtype)
        collect_garbage(after = clean_gpu_cache)

        tokenizer_name = model_name if tokenizer_name is None else tokenizer_name
        # The loader resolves this (caller's adapter repo vs resolved base model); the fallback below covers a direct call.
        _tokenizer_revision = _tokenizer_revision_arg
        if _tokenizer_revision is None and tokenizer_name == _revision_repo:
            _tokenizer_revision = _revision

        # On the vLLM path the tokenizer warm was deferred, since fast_inference_setup may remap model_name, so warm the now-final tokenizer repo (cached or local is a no-op).
        if _vllm_owns_weights and isinstance(tokenizer_name, str) and tokenizer_name:
            maybe_prefetch_hf_snapshot(
                tokenizer_name,
                token = token,
                # Match the tokenizer load below, which only pins its own repo.
                revision = _tokenizer_revision,
                cache_dir = kwargs.get("cache_dir"),
                local_files_only = kwargs.get("local_files_only", False),
                tokenizer_only = True,
            )

        # Fix the _Unsloth_Patched_ prefix in local config files from old saves (#4085).
        if os.path.isdir(tokenizer_name):
            import json as _json
            for _cfg_name in (
                "processor_config.json",
                "preprocessor_config.json",
                "tokenizer_config.json",
            ):
                _cfg_path = os.path.join(tokenizer_name, _cfg_name)
                if os.path.exists(_cfg_path):
                    try:
                        with open(_cfg_path, "r", encoding = "utf-8") as _f:
                            _cfg = _json.load(_f)
                        if _cfg.get("processor_class", "").startswith("_Unsloth_Patched_"):
                            _cfg["processor_class"] = _cfg["processor_class"][
                                len("_Unsloth_Patched_") :
                            ]
                            with open(_cfg_path, "w", encoding = "utf-8") as _f:
                                _json.dump(_cfg, _f, indent = 2, ensure_ascii = False)
                    except Exception:
                        pass

        # Functional load chain (AutoProcessor -> get_auto_processor -> manual VLM fallback); offline is already forced upstream, and the error is surfaced for the retry.
        def _acquire_processor(lfo):
            _err = None  # underlying load failure (used by the entry-point retry)
            # For the transformers loads only; get_auto_processor and the fallback keep the plain ref.
            _tok_rev = _resolved_revision(
                tokenizer_name, _tokenizer_revision, token, lfo, kwargs.get("cache_dir")
            )
            if (whisper_language and whisper_task) or auto_model.__name__.endswith(
                "ForConditionalGeneration"
            ):
                try:
                    _tok = _from_pretrained_left_padded(
                        auto_processor,
                        tokenizer_name,
                        token = token,
                        language = whisper_language,
                        task = whisper_task,
                        trust_remote_code = trust_remote_code,
                        cache_dir = kwargs.get("cache_dir"),
                        local_files_only = lfo,
                        revision = _tok_rev,
                    )
                except Exception as _e:
                    _tok = None
                    _err = _e
            else:
                _tok = None
                if try_repo_processor:
                    try:
                        _tok = AutoProcessor.from_pretrained(
                            tokenizer_name,
                            padding_side = "left",
                            token = token,
                            trust_remote_code = trust_remote_code,
                            cache_dir = kwargs.get("cache_dir"),
                            local_files_only = lfo,
                            revision = _tok_rev,
                        )
                    except Exception:
                        _tok = None
                    if not (hasattr(_tok, "image_processor") and hasattr(_tok, "tokenizer")):
                        _tok = None
                try:
                    if _tok is None:
                        _tok = _from_pretrained_left_padded(
                            auto_processor,
                            tokenizer_name,
                            token = token,
                            trust_remote_code = trust_remote_code,
                            cache_dir = kwargs.get("cache_dir"),
                            local_files_only = lfo,
                            revision = _tok_rev,
                        )
                except Exception as _e:
                    _err = _e
                    try:
                        _tok = get_auto_processor(
                            tokenizer_name,
                            padding_side = "left",
                            token = token,
                            trust_remote_code = trust_remote_code,
                            cache_dir = kwargs.get("cache_dir"),
                            local_files_only = lfo,
                            revision = _tokenizer_revision,
                        )
                    except Exception:
                        _tok = None

            # Build the processor manually if it failed to load or silently degraded to a text-only tokenizer (no image_processor) for a VLM (#4085).
            _processor_is_degraded = (
                is_vlm and _tok is not None and not hasattr(_tok, "image_processor")
            )
            if (_tok is None or _processor_is_degraded) and is_vlm:
                try:
                    _fallback, _fb_err = _construct_vlm_processor_fallback(
                        tokenizer_name,
                        model_type_arch,
                        token,
                        trust_remote_code,
                        cache_dir = kwargs.get("cache_dir"),
                        local_files_only = lfo,
                        revision = _tokenizer_revision,
                    )
                except Exception as _fe:
                    _fallback, _fb_err = None, _fe
                if _fallback is not None:
                    _tok = _fallback
                elif _err is None or (_fb_err is not None and _is_offline_related_error(_fb_err)):
                    # Prefer a network fallback error over a permanent primary one so the offline retry still fires.
                    _err = _fb_err
            return _tok, _err

        def _is_degraded_vlm(_t):
            return is_vlm and _t is not None and not hasattr(_t, "image_processor")

        # A GGUF repo with no tokenizer files: the tokenizer lives in the GGUF's metadata (text only).
        from .._gguf_load import load_gguf_tokenizer_if_missing

        tokenizer = load_gguf_tokenizer_if_missing(
            tokenizer_name,
            kwargs.get("gguf_file") if tokenizer_name == model_name else None,
            revision = _tokenizer_revision,
            token = token,
            cache_dir = kwargs.get("cache_dir"),
            local_files_only = local_files_only,
            trust_remote_code = trust_remote_code,
            padding_side = "left",
        )
        _primary_err = None
        if tokenizer is None:
            tokenizer, _primary_err = _acquire_processor(local_files_only)
        # Online network failure or degrade: raise so @_offline_aware_load retries from cache. Permanent / missing-file errors propagate, and when already offline keep what we got.
        if (
            (tokenizer is None or _is_degraded_vlm(tokenizer))
            and not local_files_only
            and _is_offline_related_error(_primary_err)
        ):
            raise _primary_err
        # Missing torchvision silently degrades a VLM processor to text-only; surface the real cause instead of a later collator error (#4202).
        if is_vlm and (tokenizer is None or not hasattr(tokenizer, "image_processor")):
            if _missing_torchvision_error(_primary_err):
                raise ImportError(
                    f"Unsloth: Could not load the vision processor for `{tokenizer_name}` "
                    "because torchvision is not installed. transformers requires torchvision "
                    "for this model's vision (image/video) processors. Please install it, "
                    "e.g. `pip install torchvision`."
                )
            import sys
            print(
                f"Unsloth: Warning - VLM processor fallback returned None for model_type={model_type_arch}",
                file = sys.stderr,
            )
        _audio_backend = _missing_audio_backend(_primary_err)
        if (
            needs_processor
            and _audio_backend
            and not any(hasattr(tokenizer, k) for k in ("feature_extractor", "audio_processor"))
        ):
            import sys
            print(
                f"Unsloth: Warning - the audio processor for `{tokenizer_name}` needs {_audio_backend}, "
                f"which is not installed, so only its text tokenizer was loaded. Audio training "
                f"needs the processor: `pip install {_audio_backend}`, then load again.",
                file = sys.stderr,
            )
        # Remote-code tokenizer without trust_remote_code has no Jinja template: use the repo's compat one.
        if (
            tokenizer is not None
            and not trust_remote_code
            and getattr(tokenizer, "chat_template", None) is None
            and getattr(getattr(tokenizer, "tokenizer", tokenizer), "chat_template", None) is None
        ):
            _compat_template = _compat_chat_template(
                tokenizer_name,
                token = token,
                cache_dir = kwargs.get("cache_dir"),
                local_files_only = local_files_only,
                revision = _tokenizer_revision,
            )
            if _compat_template is not None:
                tokenizer.chat_template = _compat_template
                if hasattr(tokenizer, "tokenizer"):
                    tokenizer.tokenizer.chat_template = _compat_template
        # Backwards compat: if the processor has no chat_template (old saves without chat_template.jinja) but the inner tokenizer does, copy it to the processor.
        if (
            hasattr(tokenizer, "tokenizer")
            and getattr(tokenizer, "chat_template", None) is None
            and getattr(tokenizer.tokenizer, "chat_template", None) is not None
        ):
            tokenizer.chat_template = tokenizer.tokenizer.chat_template

        if hasattr(tokenizer, "tokenizer"):
            __tokenizer = tokenizer.tokenizer
            __tokenizer.padding_side = "left"
            if hasattr(__tokenizer, "bos_token"):
                tokenizer.bos_token = __tokenizer.bos_token
                tokenizer.bos_token_id = __tokenizer.bos_token_id
            if hasattr(__tokenizer, "eos_token"):
                tokenizer.eos_token = __tokenizer.eos_token
                tokenizer.eos_token_id = __tokenizer.eos_token_id
            if hasattr(__tokenizer, "pad_token"):
                tokenizer.pad_token = __tokenizer.pad_token
                tokenizer.pad_token_id = __tokenizer.pad_token_id
        # Kimi K2.5 / K2.7 processors only take medias=; let processor(text=..., images=...) work too.
        if hasattr(tokenizer, "image_processor"):
            try:
                from unsloth_zoo.vision_utils import patch_medias_processor
            except ImportError:
                patch_medias_processor = None
            if patch_medias_processor is not None:
                patch_medias_processor(tokenizer)
        # FSDP2 packs 4-bit weights in a float dtype, which the dtype passes in here would cast.
        try:
            from .tp_native import cast_host_read_tables
            cast_host_read_tables(model, do_forced_float32, correct_dtype)
        except Exception:
            pass
        with packed_4bit_as_uint8(model, enabled = fsdp2_requested()):
            model, tokenizer = patch_model_and_tokenizer(
                model,
                tokenizer,
                downcast_rope = False,
                fix_embeddings = False,
                do_forced_float32 = do_forced_float32,
                correct_dtype = correct_dtype,
            )

        try:
            model, tokenizer = patch_tokenizer(model, tokenizer)
        except Exception as _patch_err:
            # Some VLM processors (ERNIE VL) fail patching; fall back to AutoTokenizer.
            try:
                from transformers import AutoTokenizer as _AutoTokenizer

                _fallback_tok = _AutoTokenizer.from_pretrained(
                    tokenizer_name,
                    padding_side = "left",
                    token = token,
                    trust_remote_code = trust_remote_code,
                    cache_dir = kwargs.get("cache_dir"),
                    local_files_only = local_files_only,
                    revision = _tokenizer_revision,
                )
                model, _fallback_tok = patch_tokenizer(model, _fallback_tok)
                from ..tokenizer_utils import _sync_pad_token_id

                model = _sync_pad_token_id(model, _fallback_tok)
                # Re-attach as a processor wrapper if the original was a processor (audio ones included).
                if any(
                    hasattr(tokenizer, k)
                    for k in ("image_processor", "feature_extractor", "audio_processor")
                ):
                    tokenizer.tokenizer = _fallback_tok
                else:
                    tokenizer = _fallback_tok
            except Exception as _fb_err:
                # Online network failure: propagate for the offline retry, else raise the patch error.
                if not local_files_only and _is_offline_related_error(_fb_err):
                    raise
                raise _patch_err
        model = post_patch_loss_function(model)

        # Inkling 2 wraps its attention Linears: map the usual LoRA names onto them.
        from .inkling2 import patch_inkling2_model

        if patch_inkling2_model(model):
            # Its language attention is eager only upstream; route it through flex (UNSLOTH_INKLING2_FLEX=0 keeps eager).
            from .inkling2_flex import enable_inkling2_flex
            enable_inkling2_flex(model)

        if hasattr(model, "config"):
            model.config.update({"unsloth_version": __version__})
        patch_saving_functions(model, vision = True)
        if tokenizer is None:
            # Last resort: AutoTokenizer, then PreTrainedTokenizerFast, raising on network failure to retry.
            def _last_resort_tokenizer(lfo):
                from transformers import AutoTokenizer as _AutoTokenizer
                load_path = _hub_repo_or_local_path(
                    tokenizer_name,
                    token = token,
                    cache_dir = kwargs.get("cache_dir"),
                    local_files_only = lfo,
                    revision = _tokenizer_revision,
                )
                try:
                    return _AutoTokenizer.from_pretrained(
                        load_path,
                        padding_side = "left",
                        token = token,
                        trust_remote_code = trust_remote_code,
                        cache_dir = kwargs.get("cache_dir"),
                        local_files_only = lfo,
                        revision = _tokenizer_revision,
                    )
                except Exception:
                    try:
                        return _load_pretrained_tokenizer_fast(
                            tokenizer_name,
                            padding_side = "left",
                            token = token,
                            trust_remote_code = trust_remote_code,
                            cache_dir = kwargs.get("cache_dir"),
                            local_files_only = lfo,
                            revision = _tokenizer_revision,
                        )
                    except Exception:
                        _compat_dir = _usable_compat_tokenizer_dir(
                            tokenizer_name,
                            trust_remote_code,
                            token = token,
                            cache_dir = kwargs.get("cache_dir"),
                            local_files_only = lfo,
                            revision = _tokenizer_revision,
                        )
                        if _compat_dir is None:
                            raise
                        return _AutoTokenizer.from_pretrained(_compat_dir, padding_side = "left")

            _last_resort_err = None
            try:
                tokenizer = _last_resort_tokenizer(local_files_only)
            except Exception as _e:
                _last_resort_err = _e
                if not local_files_only and _is_offline_related_error(_e):
                    raise
            if tokenizer is None:
                # Encoder-only audio checkpoints (AST, WavLM, wav2vec2 bases) ship only a feature extractor.
                try:
                    from transformers import AutoFeatureExtractor
                    tokenizer = AutoFeatureExtractor.from_pretrained(
                        tokenizer_name,
                        token = token,
                        trust_remote_code = trust_remote_code,
                        cache_dir = kwargs.get("cache_dir"),
                        local_files_only = local_files_only,
                        revision = _tokenizer_revision,
                    )
                except Exception:
                    tokenizer = None
            if tokenizer is None:
                del model
                raise RuntimeError(
                    "Unsloth: Could not load the tokenizer/processor. If you are "
                    "offline, make sure the tokenizer files exist in the checkpoint "
                    "folder or were previously downloaded to the Hugging Face cache, "
                    "or set HF_HUB_OFFLINE=1 to force local loading. "
                    "Otherwise please check that the model has a tokenizer."
                ) from _last_resort_err
        # FastModel never calls load_correct_tokenizer; heal Gemma 4 base BOS here (#7903).
        from ..tokenizer_utils import _apply_post_load_tokenizer_fixes

        tokenizer = _apply_post_load_tokenizer_fixes(
            tokenizer,
            fix_tokenizer = fix_tokenizer,
            config = auto_config if auto_config is not None else getattr(model, "config", None),
            cache_dir = kwargs.get("cache_dir"),
            revision = _tokenizer_revision,
        )
        patch_saving_functions(tokenizer, vision = True)

        # Fix gradient accumulation; see #4982.
        from transformers.trainer import Trainer

        apply_accepts_loss_kwargs_fix(model)
        patch_gradient_accumulation_fix(Trainer)

        _padding_side = _generation_padding_side(getattr(model, "config", None))
        # A bare audio feature extractor pads waveforms, which must stay right padded (AutoProcessor's
        # fallback to it keeps the padding_side = "left" we passed).
        tokenizer.padding_side = "right" if _is_bare_feature_extractor(tokenizer) else _padding_side
        if hasattr(tokenizer, "tokenizer"):
            tokenizer.tokenizer.padding_side = _padding_side
        _keep_classifier_padding_side(
            model,
            tokenizer,
            tokenizer_name,
            subfolder = kwargs.get("subfolder") or "",
            cache_dir = kwargs.get("cache_dir"),
            token = token,
            revision = _tokenizer_revision,
        )
        # Audio feature extractors must stay right padded: left (a text setting, forwarded by from_pretrained) shifts Whisper mels and desyncs Gemma 4 audio token counts, crashing on transformers < 5.10.
        # Granite Speech names its frontend audio_processor.
        for _audio_attr in ("feature_extractor", "audio_processor"):
            feature_extractor = getattr(tokenizer, _audio_attr, None)
            if (
                feature_extractor is not None
                and getattr(feature_extractor, "padding_side", None) == "left"
            ):
                feature_extractor.padding_side = "right"
        m = model
        while hasattr(m, "model"):
            m.max_seq_length = max_seq_length
            m._saved_temp_tokenizer = tokenizer
            m = m.model
        m.max_seq_length = max_seq_length
        for module in model.modules():
            module.max_seq_length = max_seq_length
        m._saved_temp_tokenizer = tokenizer
        # Prevent Transformers Trainer from auto-wrapping Unsloth LoRA models in DP.
        _mark_unsloth_disable_data_parallel(model, disable = not full_finetuning)

        if os.environ.get("UNSLOTH_DISABLE_FAST_GENERATION", "0") == "0" and hasattr(
            model, "generate"
        ):
            if model.generate.__name__ != "unsloth_base_fast_generate":
                model._old_generate = model.generate
                unsloth_base_fast_generate.__doc__ = model._old_generate.__doc__
                model.generate = types.MethodType(
                    _generate_restoring_training_mode(
                        with_generation_blas(
                            generate_with_decode_promote(unsloth_base_fast_generate)
                        )
                    ),
                    model,
                )
                generation_checkpointing_mode(
                    model
                )  # finds the flag holders now, not in the first generate()
            _patch_nested_generate(model)
        model._unsloth_trust_remote_code = trust_remote_code
        # Export's trusted config re-read pins to this commit, not a moved branch head.
        model._unsloth_trust_remote_code_commit = (
            _trusted_remote_code_commit(
                model_name,
                _trusted_code_commit or getattr(model.config, "_commit_hash", None),
                code_revision = kwargs.get("code_revision"),
                token = token,
                cache_dir = kwargs.get("cache_dir"),
                local_files_only = local_files_only,
            )
            if trust_remote_code
            else None
        )
        # Restore before post_patch_model, which would upcast the norms a 16-bit load already rounded.
        # The helper reads only the default safetensors: skip loads that selected other weight files.
        if (
            full_finetuning
            and not fast_inference
            and not kwargs.get("variant")
            and not kwargs.get("gguf_file")
            and not kwargs.get("transformers_weights")
            and kwargs.get("use_safetensors") is not False
        ):
            from ._fp32_checkpoint_restore import restore_float32_checkpoint_weights
            restore_float32_checkpoint_weights(
                model,
                model_name,
                full_finetuning,
                float32_mixed_precision = float32_mixed_precision,
                revision = kwargs.get("revision"),
                subfolder = kwargs.get("subfolder"),
                cache_dir = kwargs.get("cache_dir"),
                token = token,
            )
        model = FastBaseModel.post_patch_model(
            model,
            use_gradient_checkpointing = use_gradient_checkpointing,
            trust_remote_code = trust_remote_code,
            model_type = model_type_arch,
            tokenizer = tokenizer,
            float32_mixed_precision = float32_mixed_precision,
        )
        collect_garbage(after = clean_gpu_cache)
        # Saving restores sentencepiece assets from the repo name alone, which carries no branch. Stamped here, not per processor branch, so a fallback cannot lose it.
        _mark_loaded_revision(tokenizer, _tokenizer_revision)
        model = _mark_forced_float32(model, do_forced_float32)
        model = _mark_new_model_path(model, True)
        model = _mark_full_finetuning(model, full_finetuning)
        model = _mark_bfloat16_mixed_precision(model, bfloat16_mixed_precision)
        if _explicit_flex:
            setattr(model, _EXPLICIT_FLEX_ATTR, True)
        if _gguf_packed_offload:
            # The swap's disk tier reads packed blocks in place from the GGUF this record names.
            _remember_gguf_load(model, kwargs.get("gguf_file"), kwargs.get("subfolder"))
            _placement = gguf_offload_placement_message(_block_swap_state)
            if _placement is not None:
                print(_placement)
        # Last, so the host copies carry the fp32 recasts the passes above make.
        finish_block_swap_load(
            model,
            _block_swap_state,
            planned_prefetch_depth(device_map_planner_kwargs, _auto_depth),
            auto = _offload_layers_auto,
        )
        mark_auto_offload_for_ddp(model, _ddp_auto_swap)
        remember_offload_max_memory(
            model, planner_kwargs_with_max_memory(device_map_planner_kwargs, kwargs)
        )
        if _expert_lora_note:
            setattr(model, EXPERT_LORA_NOTE_ATTR, _expert_lora_note)
        if _expert_lora_rank is not None:
            setattr(model, EXPERT_LORA_RANK_ATTR, _expert_lora_rank)
        if (
            _offload_layers_auto
            and _embedding_needed is not None
            and not _ddp_auto_swap
            and not is_distributed()
            and getattr(model, "_unsloth_block_swap", None) is None
            and use_gradient_checkpointing
        ):
            # "auto" planned no layer; the trainer still re-plans for its real batch.
            model._unsloth_offload_layers_auto = planned_prefetch_depth(
                device_map_planner_kwargs, _auto_depth
            )

        # Run last: patch_model_and_tokenizer drops embedding _hf_hook; split models hit cross-device lookups
        _base = model.get_base_model() if hasattr(model, "get_base_model") else model
        if (
            not fast_inference
            and not offload_embedding
            and not getattr(_base, "_unsloth_embedding_offloaded", False)
            and (_block_swap_state is None or _swap_spans_gpus)
        ):
            try:
                _repaired = _repair_dispatch_hooks(model)
                if _repaired:
                    logger.info(
                        f"Unsloth: re-attached dispatch hooks to {_repaired} module(s) "
                        "the patching pass left unhooked, so the model trains."
                    )
            except Exception as _exc:
                logger.warning(
                    f"Unsloth: could not check the dispatch hooks "
                    f"({type(_exc).__name__}: {_exc})."
                )
        _install_bnb_nf4_override()
        _patch_large_head_attention(model)
        return _mark_requested_float32(model, user_float32), tokenizer

    @staticmethod
    @seed_default_lora_init
    def get_peft_model(
        model,
        r = 16,
        target_modules = None,
        lora_alpha = 16,
        lora_dropout = 0.0,
        bias = "none",
        finetune_vision_layers = True,
        finetune_language_layers = True,
        finetune_attention_modules = True,
        finetune_mlp_modules = True,
        finetune_last_n_layers = None,
        layers_to_transform = None,
        layers_pattern = None,
        use_gradient_checkpointing = "unsloth",
        # None keeps the caller's RNG (#14327); pass an int for a fixed LoRA init.
        random_state = None,
        max_seq_length = 2048,  # not used anymore
        use_rslora = False,
        modules_to_save = None,
        init_lora_weights = True,
        loftq_config = {},
        task_type = TaskType.CAUSAL_LM,
        temporary_location = "_unsloth_temporary_saved_buffers",
        qat_scheme = None,
        target_parameters = None,  # For MoE expert layers (nn.Parameter)
        ensure_weight_tying = None,  # None = auto (tie when we redirect a tied pair)
        finetune_audio_layers = False,  # placed last to preserve existing positional argument order
        offload_layers = None,
        checkpoint_skip_layers = 0,
        **kwargs,
    ):
        refuse_training_all_cpu_load(model)
        offload_layers = legacy_offload_layers(kwargs, offload_layers)
        prefetch_depth = prefetch_depth_arg(kwargs)
        # QAT distillation (models/_qat_distill.py); Unsloth's own option, never a LoraConfig field.
        qat_distill = kwargs.pop("qat_distill", None)
        # QAT + LoRA mode (models/_qat_lora_merged.py): "merged" / "base" / "auto"; None reads
        # UNSLOTH_QAT_LORA_MODE, else "auto" (merged). Not a LoraConfig field.
        qat_lora_mode = kwargs.pop("qat_lora_mode", None)
        if "qat_lora_merged" in kwargs:  # the earlier opt-in spelling
            from ._qat_lora_merged import qat_lora_mode_from_legacy
            qat_lora_mode = qat_lora_mode_from_legacy(qat_lora_mode, kwargs.pop("qat_lora_merged"))
        reject_alora(model, kwargs.get("alora_invocation_tokens"))
        # PEFT < 0.21 drops a scalar layer 0 with layers_pattern.
        if isinstance(layers_to_transform, int) and not isinstance(layers_to_transform, bool):
            layers_to_transform = [layers_to_transform]
        if _is_full_finetuning(model):
            print("Unsloth: Full finetuning is enabled, so .get_peft_model has no effect")
            # Full finetuning still compiles, so a stray pre-train forward can poison the cache; install the detector here too (idempotent).
            _unsloth_install_pretrain_detector(model)
            install_frozen_prefix_skip(model)
            # checkpoint_skip_layers / UNSLOTH_GC_KEEP_LAYERS apply to full finetuning too.
            skip_checkpointing(model, checkpoint_skip_layers)
            return model
        if random_state is not None:
            transformers_set_seed(random_state)
        warn_low_rank_lora_alpha(r, lora_alpha, use_rslora)

        # Remember whether the CALLER explicitly opted into audio: "all-linear" turns the flag on implicitly below, but an old unsloth_zoo without audio must not fail a plain all-linear run.
        _audio_explicitly_requested = bool(finetune_audio_layers)

        from .inkling2 import inkling2_fast_inference_lora_targets

        target_modules, finetune_vision_layers = inkling2_fast_inference_lora_targets(
            model,
            target_modules,
            target_parameters = target_parameters,
            finetune_language_layers = finetune_language_layers,
            finetune_attention_modules = finetune_attention_modules,
            finetune_mlp_modules = finetune_mlp_modules,
            finetune_vision_layers = finetune_vision_layers,
        )
        # Models with their own projection names (native DeepSeek-V4.1) map the standard aliases to real Linears.
        _remap_targets = getattr(model, "unsloth_lora_target_modules", None)
        # Multimodal models with their own projection names (Inkling 2) also map the vision tower's leaves.
        try:
            _remap_takes_vision = (
                callable(_remap_targets)
                and "vision" in inspect.signature(_remap_targets).parameters
            )
        except (TypeError, ValueError):
            _remap_takes_vision = False
        # "all-linear" means every family, and a multimodal remap reads these flags, so set them before it runs. Every
        # other model keeps the caller's flags until the all-linear block below (T5 / BART turn all-linear into leaf names
        # first; forcing finetune_audio_layers here sent those through get_peft_regex, which knows neither).
        if target_modules == "all-linear" and _remap_takes_vision:
            finetune_vision_layers = True
            finetune_language_layers = True
            finetune_attention_modules = True
            finetune_mlp_modules = True
            finetune_audio_layers = True
        _targets_remapped = False
        _remapped_moe_targets = None
        # A multimodal remap also serves vision-only requests (the vision tower has its own leaf names).
        if callable(_remap_targets) and (
            finetune_language_layers or (_remap_takes_vision and finetune_vision_layers)
        ):
            _requested_targets = target_modules
            _remap_kwargs = dict(
                attention = finetune_attention_modules,
                mlp = finetune_mlp_modules,
            )
            if _remap_takes_vision:
                _remap_kwargs["vision"] = finetune_vision_layers
                try:
                    if "language" in inspect.signature(_remap_targets).parameters:
                        _remap_kwargs["language"] = finetune_language_layers
                except (TypeError, ValueError):
                    pass
            _remapped = _remap_targets(target_modules, **_remap_kwargs)
            if _remapped is not target_modules:
                # Routed-expert intent comes from the caller's bare aliases; remapped MLP names are shared-expert only.
                if _requested_targets is None or _requested_targets == "all-linear":
                    _requested_targets = ["gate_proj", "up_proj", "down_proj"]
                _remapped_moe_targets = [
                    name
                    for name in _requested_targets
                    if finetune_mlp_modules
                    and finetune_language_layers
                    and name in ("gate_proj", "up_proj", "down_proj", "gate_up_proj")
                ]
                _frozen_experts_note = getattr(model, "unsloth_frozen_experts_note", None)
                if callable(_frozen_experts_note) and _remapped_moe_targets:
                    # Too many expert stacks for a default LoRA: only target_parameters trains them.
                    _remapped_moe_targets = []
                    if target_parameters is None and type(r) is int:
                        print(_frozen_experts_note(r))
                target_modules = _remapped
                # Final module-name suffixes: get_peft_regex would read the qualified ones as leaves.
                _targets_remapped = True

        if type(r) is not int:
            raise TypeError(f"Unsloth: Rank of {str(r)} must be an integer.")
        if r <= 0:
            raise TypeError(f"Unsloth: Rank of {str(r)} must be larger than 0.")

        if isinstance(model, PeftModel):
            raise RuntimeError("Unsloth: You already added LoRA adapters to your model!")
        if task_type == TaskType.CAUSAL_LM and _is_seq2seq_lm_config(
            getattr(model, "config", None)
        ):
            # Also multimodal encoder-decoders (T5Gemma2), which load through the VLM path.
            task_type = TaskType.SEQ_2_SEQ_LM
        _cannot_generate = task_type == TaskType.CAUSAL_LM and not hasattr(
            model, "prepare_inputs_for_generation"
        )
        if task_type in (TaskType.CAUSAL_LM, TaskType.SEQ_2_SEQ_LM) and (
            _is_speech_forward(model) or _cannot_generate
        ):
            # Speech / CTC / audio classification models: the task wrappers pass input_ids = None (it reaches
            # Whisper's decoder twice), and PeftModelForCausalLM reads prepare_inputs_for_generation in __init__.
            task_type = None
            if (_cannot_generate or _is_audio_head_model(model)) and modules_to_save is None:
                # The generic PeftModel neither trains nor saves the (often freshly initialized) head.
                modules_to_save = _trainable_head_modules(model) or None
        if _is_text_seq2seq_config(getattr(model, "config", None)):
            # No vision tower: FastLanguageModel's finetune_vision_layers=False must not filter the encoder out.
            finetune_vision_layers = True
            # get_peft_regex misses T5's q/k/v/o/wi/wo and BART's fc1/fc2, so list the Linear leaves (minus the LM head) ourselves.
            if (
                target_modules is None or target_modules == "all-linear"
            ) and finetune_language_layers:
                _output = model.get_output_embeddings()
                _linears = [
                    name
                    for name, module in model.named_modules()
                    if isinstance(module, torch.nn.Linear) and module is not _output
                ]
                if finetune_attention_modules and finetune_mlp_modules:
                    target_modules = sorted({name.rsplit(".", 1)[-1] for name in _linears})
                elif finetune_attention_modules or finetune_mlp_modules:
                    target_modules = [
                        name
                        for name in _linears
                        if bool(re.search(r"attention|attn", name.lower()))
                        == finetune_attention_modules
                    ]
                    # Full paths carry the family choice; get_peft_regex would reject them.
                    finetune_attention_modules = finetune_mlp_modules = True

        if target_modules == "all-linear":
            finetune_vision_layers = True
            finetune_language_layers = True
            finetune_attention_modules = True
            finetune_mlp_modules = True
            finetune_audio_layers = True
        # Older unsloth_zoo (before get_peft_regex gained finetune_audio_layers) rejects the kwarg, so pass it only when supported; an EXPLICIT audio request fails loudly rather than silently training a language-only adapter, while all-linear's implicit opt-in degrades gracefully.
        if "finetune_audio_layers" in inspect.signature(get_peft_regex).parameters:
            _audio_kwargs = {"finetune_audio_layers": finetune_audio_layers}
        elif _audio_explicitly_requested:
            raise RuntimeError(
                "Unsloth: finetune_audio_layers=True requires a newer unsloth_zoo. "
                "Please upgrade with `pip install --upgrade --no-deps unsloth_zoo`."
            )
        else:
            _audio_kwargs = {}
        # No language tag matches `thinker.model`; without this LoRA hits only the vision tower.
        _core_prefix = _text_core_decoder_prefix(model)
        if _core_prefix and "language_tags" in inspect.signature(get_peft_regex).parameters:
            _language_tag_default = (
                inspect.signature(get_peft_regex).parameters["language_tags"].default
            )
            if isinstance(_language_tag_default, (list, tuple)):
                _audio_kwargs["language_tags"] = list(_language_tag_default) + [
                    re.escape(_core_prefix)
                ]
        # Remember the caller's ORIGINAL explicit leaf list for MoE expert detection: routing it through get_peft_regex adds the full "mlp|feed_forward|ffn|dense" block even for attention-only leaves, so keying on that regex would train the experts. Only the auto path relies on the regex.
        _moe_detect_target = target_modules if type(target_modules) in (list, tuple) else None
        if _targets_remapped:
            _moe_detect_target = _remapped_moe_targets
        # Auto regex is built after MXFP4 expert stacking, so it no longer names per-expert Linears.
        _auto_targets = target_modules is None or target_modules == "all-linear"
        if _auto_targets:
            # Not the regex: its leaves are the model's Linears, where an attention or router one can be the only
            # gate_proj / down_proj (MuseSpark, Zaya) and would leave the other expert stack frozen.
            _moe_detect_target = ["gate_proj", "up_proj", "down_proj"]

        # get_peft_regex drops these (no attention/MLP ancestor) and LoRA on them never trains, so redirect before scoping, matching FastLanguageModel.
        target_modules, modules_to_save, _moved = _redirect_embedding_targets(
            target_modules,
            modules_to_save,
            allow_redirect = finetune_language_layers,
            skip = _vllm_unmovable_embedding_modules(model, target_modules),
        )
        _raise_if_no_lora_targets_left(target_modules, _moved, target_parameters)
        # add_new_tokens rows stay frozen at their mean init otherwise, and on a padded vocab PEFT saves neither matrix, so reload drops them (#1343). Matches FastLanguageModel; skipped under vLLM, which cannot train them; trainable_token_indices trains only the rows it names instead.
        if (
            getattr(model, "_need_to_train_embeddings", False)
            and finetune_language_layers
            and getattr(model, "vllm_engine", None) is None
            and kwargs.get("trainable_token_indices")
        ):
            kwargs["trainable_token_indices"] = _cover_untied_new_token_rows(
                model, kwargs["trainable_token_indices"], modules_to_save, target_modules
            )
        elif (
            getattr(model, "_need_to_train_embeddings", False)
            and finetune_language_layers
            and getattr(model, "vllm_engine", None) is None
        ):
            if modules_to_save is None:
                modules_to_save = []
            elif isinstance(modules_to_save, str):
                modules_to_save = [modules_to_save]
            else:
                modules_to_save = list(modules_to_save)
            _missing = [
                m
                for m in ("embed_tokens", "lm_head")
                if m not in _embedding_leaves(modules_to_save)
            ]
            if _missing:
                print(
                    "Unsloth: You added new tokens but did not specify if you wanted to "
                    "train the lm_head and embed_tokens.\nWe must turn it on for you."
                )
                modules_to_save.extend(_missing)
        ensure_weight_tying = _effective_weight_tying(
            model,
            modules_to_save,
            ensure_weight_tying,
        )
        modules_to_save = _drop_tied_output_module(
            model,
            modules_to_save,
            ensure_weight_tying,
        )
        if _moved:
            logger.warning_once(
                f"Unsloth: Moved {', '.join(_moved)} from `target_modules` to "
                f"`modules_to_save`, so they are trained as full weight matrices.\n"
                f"This uses more VRAM than LoRA. Please list them in `modules_to_save` directly."
            )
        modules_to_save = _scope_modules_to_save_to_core(model, modules_to_save)
        _raise_if_fast_inference_modules_to_save(model, modules_to_save)
        refuse_training_host_tables(
            model, modules_to_save, target_modules, kwargs.get("trainable_token_indices")
        )
        if any(str(m).split(".")[-1] == "embed_tokens" for m in (modules_to_save or ())):
            if restore_input_embedding(model):
                print("Unsloth: Moved the offloaded input embedding back to the GPU to train it.")

        # Only a regex generated here may be widened to expert submodules below.
        _target_modules_auto_regex = False
        _target_modules_from_explicit_list = False
        if target_modules is None or target_modules == "all-linear":
            target_modules = get_peft_regex(
                model,
                finetune_vision_layers = finetune_vision_layers,
                finetune_language_layers = finetune_language_layers,
                finetune_attention_modules = finetune_attention_modules,
                finetune_mlp_modules = finetune_mlp_modules,
                **_audio_kwargs,
            )
            _target_modules_auto_regex = True
        else:
            assert type(target_modules) in (list, tuple, str)
            # Route an explicit list through get_peft_regex when the caller scoped a layer family or opted into audio, so the new audio/embedder branches are considered. finetune_audio_layers is a POSITIVE term: negating it would force every explicit list through the filter.
            _scoping = (
                not finetune_vision_layers
                or not finetune_language_layers
                or not finetune_attention_modules
                or not finetune_mlp_modules
            )
            # A kept wrapper (Qwen3-Omni) also holds a talker the forward never reaches: scope leaves to the text core.
            _leaf_list = type(target_modules) in (list, tuple) and all(
                "." not in str(name) for name in target_modules
            )
            # Qualified paths already name their module; get_peft_regex treats every entry as a leaf.
            if (
                type(target_modules) in (list, tuple)
                and not _targets_remapped
                and (_scoping or finetune_audio_layers or (_core_prefix and _leaf_list))
            ):
                if _scoping:
                    print(
                        "Unsloth: Explicit target_modules are constrained by the "
                        "finetune_(vision|language|attention|mlp) filters; adapters "
                        "attach only where both select."
                    )
                try:
                    target_modules = get_peft_regex(
                        model,
                        finetune_vision_layers = finetune_vision_layers,
                        finetune_language_layers = finetune_language_layers,
                        finetune_attention_modules = finetune_attention_modules,
                        finetune_mlp_modules = finetune_mlp_modules,
                        target_modules = list(target_modules),
                        **_audio_kwargs,
                    )
                except RuntimeError:
                    # Mixtral's [w1, w2, w3]: block_sparse_moe has no MLP tag, so Zoo matches nothing.
                    expert_regex = None
                    if finetune_language_layers and finetune_mlp_modules:
                        expert_regex = native_expert_only_regex(model, target_modules)
                    if expert_regex is None:
                        raise
                    target_modules = expert_regex
                _target_modules_auto_regex = True
                _target_modules_from_explicit_list = True
            else:
                try:
                    from unsloth_zoo.peft_utils import exclude_token_selectors
                except ImportError:  # older unsloth_zoo
                    pass
                else:
                    kwargs["exclude_modules"] = exclude_token_selectors(
                        model, target_modules, target_modules, kwargs.get("exclude_modules")
                    )

        if hasattr(model, "vllm_engine"):
            if (
                hasattr(model.vllm_engine, "llm_engine")
                and hasattr(model.vllm_engine.llm_engine, "vllm_config")
                and getattr(model.vllm_engine.llm_engine.vllm_config, "lora_config", None) is None
            ):
                # If vLLM is used but lora is not enabled, throw an error; see vllm v1/engine/processor.py#L148-L151.
                raise RuntimeError("Unsloth: LoRA is not enabled for this model!")
            if finetune_vision_layers:
                # vLLM does not support LoRA on vision layers; see vllm lora/models.py#L471-L477.
                raise RuntimeError(
                    "Unsloth: Finetuning vision layers is not supported for fast_inference. Only text layers are supported!"
                )
            if model.config.model_type in VLLM_NON_LORA_VLM:
                # mllama is still only in vllm v0, and vLLM V0 does not support LoRA on multimodal models. TODO: revisit once vLLM V1 supports Llama 3.2 (mllama).
                raise RuntimeError(
                    "Unsloth: LoRA finetuning for Llama 3.2 aka mllama models is not supported with fast_inference!"
                )

        from ._utils import _pre_ampere_frozen_tower_keeps_eager

        if _pre_ampere_frozen_tower_keeps_eager(model, finetune_vision_layers):
            print(
                "Unsloth: vision layers are frozen on a card without flex attention, so the vision tower stays on eager "
                "attention (lower peak memory). UNSLOTH_VISION_TOWER_SDPA=1 runs it on SDPA (faster, more memory)."
            )
        collect_garbage(after = clean_gpu_cache)
        max_seq_length = model.max_seq_length
        # Passing loftq_config = None gives an error.
        loftq_config = validate_loftq_config(
            loftq_config, lora_dropout, bias, init_lora_weights, model, r
        )

        # Original leaf list only while MLP and language are both in scope; else a generated regex is not read for experts.
        _moe_module_detect = _select_moe_detection_targets(
            _moe_detect_target,
            target_modules,
            finetune_mlp_modules = finetune_mlp_modules,
            finetune_language_layers = finetune_language_layers,
            auto_regex = _target_modules_auto_regex,
        )

        # Widen to per-expert submodules before expert detection; never for vision-only.
        target_modules, _moe_module_detect, _expert_submodule_leaves = (
            widen_target_regex_to_expert_submodules(
                model,
                target_modules,
                _moe_module_detect,
                auto_regex = _target_modules_auto_regex and bool(finetune_language_layers),
                explicit_leaves = _target_modules_from_explicit_list and bool(finetune_mlp_modules),
            )
        )
        if _expert_submodule_leaves:
            print(
                f"Unsloth: Detected MoE model with per-expert submodules. "
                f"Enabling LoRA on expert projections {_expert_submodule_leaves}."
            )

        # Per-expert Linear layouts (gpt-oss bnb-4bit) target experts via target_modules, not fused Parameters. Extend either form PEFT accepts: a leaf list, or a regex string.
        _moe_module_targets = get_moe_target_modules(model, _moe_module_detect)

        # Auto-detect MoE models and populate target_parameters for expert layers.
        _user_target_parameters = target_parameters is not None
        if target_parameters is not None:
            target_parameters = _scope_parameter_targets_to_core(model, target_parameters)
        else:
            target_parameters = get_moe_target_parameters(
                model,
                _moe_module_detect,
                moe_module_targets = _moe_module_targets,
                module_targets = target_modules if _auto_targets else None,
            )
            # Resolve on the core: wrapper config hides thinker experts; full paths stop PEFT hitting talker
            _core_name = getattr(model, "_unsloth_text_core", None)
            _core = getattr(model, _core_name, None) if isinstance(_core_name, str) else None
            if target_parameters is None and _core is not None:
                _core_parameters = get_moe_target_parameters(
                    _core,
                    _moe_module_detect,
                    path_prefix = f"{_core_name}.",
                    module_targets = target_modules if _auto_targets else None,
                )
                if _core_parameters:
                    target_parameters = [
                        f"{_core_name}.{name}"
                        for name, _ in _core.named_parameters()
                        if any(name == t or name.endswith("." + t) for t in _core_parameters)
                    ] or None
            from .remote_moe_shims import packed_expert_target_parameters

            if _auto_targets and finetune_mlp_modules and finetune_language_layers:
                _packed_leaves = ("w1", "w2", "w3")
            elif isinstance(_moe_module_detect, (list, tuple, str)):
                _packed_leaves = _moe_module_detect
            else:
                _packed_leaves = None
            target_parameters = packed_expert_target_parameters(
                model, target_parameters, _packed_leaves
            )
            # vLLM serves Nemotron-H's relu2 experts only via the 2D FusedMoEWithLoRA; load_lora refuses a stacked adapter.
            if (
                target_parameters
                and getattr(model, "vllm_engine", None) is not None
                and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h"
            ):
                print(
                    "Unsloth: fast_inference (vLLM) cannot serve LoRA on Nemotron-H's MoE experts, so they stay frozen "
                    f"({target_parameters} not trained). Use fast_inference = False to train them."
                )
                target_parameters = None

        if _moe_module_targets:
            target_modules = add_moe_target_modules(target_modules, _moe_module_targets)
            print(
                f"Unsloth: Detected MoE model with per-expert Linear experts. "
                f"Enabling LoRA on {len(_moe_module_targets)} expert projection modules."
            )
            warn_if_zoo_cannot_merge_moe_experts()

        if finetune_last_n_layers is not None and layers_to_transform is None:
            _total_layers = _get_total_transformer_layers(model)
            _core_name = getattr(model, "_unsloth_text_core", None)
            if _total_layers is None and isinstance(_core_name, str):
                # A kept wrapper's config nests the count (Qwen3-Omni: thinker.config.text_config).
                _total_layers = _get_total_transformer_layers(getattr(model, _core_name, None))
            if _total_layers is not None and _total_layers > 0:
                n = max(1, min(int(finetune_last_n_layers), _total_layers))
                layers_to_transform = list(range(_total_layers - n, _total_layers))
        _expanded = isinstance(target_modules, str) and layers_to_transform is not None
        target_modules = _regex_targets_as_names(
            model, target_modules, layers_to_transform, layers_pattern
        )
        target_parameters = _target_parameters_in_layers(
            model, target_parameters, layers_to_transform, layers_pattern
        )
        if _expanded:
            # The names pin the layers; PEFT < 0.20 would re-filter them (or its compacted suffixes) by the expert index.
            layers_to_transform = layers_pattern = None
        else:
            layers_pattern = _outer_layers_pattern(model, layers_to_transform, layers_pattern)

        from ._moe_lora_dropout import drop_blocked_expert_targets, lora_config_dropout

        target_modules, target_parameters = drop_blocked_expert_targets(
            model, target_modules, target_parameters, kwargs, user_given = _user_target_parameters
        )
        validate_init_target_parameters(init_lora_weights, target_parameters)

        lora_dropout = lora_config_dropout(lora_dropout, target_parameters)
        _rank_pattern, _alpha_pattern = cap_expert_lora_rank(
            model,
            r,
            lora_alpha,
            target_parameters,
            kwargs.get("rank_pattern"),
            kwargs.get("alpha_pattern"),
            use_rslora,
        )
        if _rank_pattern:
            kwargs["rank_pattern"] = _rank_pattern
        if _alpha_pattern:
            kwargs["alpha_pattern"] = _alpha_pattern

        local_variables = {
            **locals(),
            **kwargs,
        }
        del local_variables["kwargs"]
        allowed_parameters = inspect.signature(LoraConfig).parameters.keys()
        lora_config = LoraConfig(
            **{k: v for k, v in local_variables.items() if k in allowed_parameters},
        )
        from .loader_utils import enable_composite_gradient_checkpointing
        from .remote_moe_shims import prepare_remote_moe_for_training

        enable_composite_gradient_checkpointing(model)
        prepare_remote_moe_for_training(model)
        # Block-diagonal grouped linears (DeepSeek-V4's o_a_proj) need a LoRA forward that is grouped too.
        _grouped_classes = register_grouped_linear_lora(lora_config, model)
        if _grouped_classes:
            print(
                "Unsloth: Using a grouped LoRA forward on "
                + ", ".join(cls.__name__ for cls in _grouped_classes)
                + " (block-diagonal linears)."
            )
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing = use_gradient_checkpointing,
        )
        # Gemma4 ClippableLinear wraps nn.Linear and PEFT cannot inject LoRA on it directly, so patch PEFT to target the inner .linear child.
        _clippable_linear_cls = None
        try:
            from transformers.models.gemma4.modeling_gemma4 import (
                Gemma4ClippableLinear as _clippable_linear_cls,
            )
        except ImportError:
            pass
        if _clippable_linear_cls is not None:
            from peft.tuners.lora.model import LoraModel as _LoraModel

            _original_car = _LoraModel._create_and_replace

            def _patched_car(
                self,
                peft_config,
                adapter_name,
                target,
                target_name,
                parent,
                current_key = None,
                **kwargs,
            ):
                if isinstance(target, _clippable_linear_cls):
                    return _original_car(
                        self,
                        peft_config,
                        adapter_name,
                        target.linear,
                        "linear",
                        target,
                        current_key = current_key,
                        **kwargs,
                    )
                return _original_car(
                    self,
                    peft_config,
                    adapter_name,
                    target,
                    target_name,
                    parent,
                    current_key = current_key,
                    **kwargs,
                )

            _LoraModel._create_and_replace = _patched_car

        from .lora_init import fast_lora_init, record_fast_pissa
        from ._utils import LORA_CALL, block_swap_shaped
        from .loader_utils import _patch_peft_for_native_fp8
        from ._accelerate_onload import adapters_on_execution_device
        from ..optimizers.bf16_stochastic_rounding import resolve_lora_dtype

        # Before the adapters exist, so it is readable above an out-of-memory error.
        _expert_lora_cost_note = getattr(model, "unsloth_expert_lora_cost_note", None)
        if callable(_expert_lora_cost_note):
            # cast_lora_adapters_ leaves the adapters of a float16 model in float32.
            _bf16 = resolve_lora_dtype((LORA_CALL.get() or {}).get("dtype")) is not None and all(
                p.dtype != torch.float16 for p in model.parameters()
            )
            if _note := _expert_lora_cost_note(lora_config, bf16 = _bf16):
                print(_note)
        fp8_checkpoint_before_peft(model, lora_config, qat_scheme)
        _patch_peft_for_native_fp8(model)  # DoRA on native fp8 linears reads the dense weight
        make_room_for_expert_lora(model, lora_config)
        with (
            fast_lora_init() as fast,
            block_swap_shaped(
                model,
                init_lora_weights,
                lora_config = lora_config,
            ),
            adapters_on_execution_device(model),
        ):
            try:
                model = _get_peft_model(model, lora_config)
            except torch.OutOfMemoryError as error:
                raise_if_expert_lora_shortfall(model, error)
                raise
        restore_embedding_for_trained_tokens(model)
        from ._utils import record_added_rows

        record_added_rows(model, getattr(lora_config, "trainable_token_indices", None))
        if fast["pissa"]:
            record_fast_pissa(model)
        snapshot_residual_lora_init(model, init_lora_weights)

        # PEFT may have wrapped an endpoint this load repaired; the hook stays on base_layer and the adapter branch reads the caller's tensor.
        try:
            _lifted = _lift_endpoint_hooks_onto_adapters(model)
            if _lifted:
                logger.info(
                    f"Unsloth: lifted dispatch hooks onto {_lifted} adapter-wrapped "
                    "embedding module(s), so a split model trains them."
                )
        except Exception as _exc:
            logger.warning_once(f"Unsloth: could not lift adapter hooks: {_exc}")

        if _clippable_linear_cls is not None:
            _LoraModel._create_and_replace = _original_car
        if qat_scheme is not None:
            print("Unsloth: Applying QAT to mitigate quantization degradation")
            from ._qat_distill import set_qat_distill

            set_qat_distill(model, qat_distill)
            from ._qat_lora_merged_experts import offload_planned

            with offload_planned(offload_layers):
                model = _prepare_model_for_qat(
                    model, qat_scheme, lora_mode = qat_lora_mode, lora_default = "auto"
                )
        elif qat_distill not in (None, False):
            raise ValueError(
                "Unsloth: qat_distill distills a QAT model from its 16-bit base; pass qat_scheme too."
            )
        elif qat_lora_mode is not None:
            raise ValueError("Unsloth: qat_lora_mode needs a qat_scheme.")
        fix_lora_auto_mapping(model)
        requires_grad_for_gradient_checkpointing(model)
        trust_remote_code = getattr(model, "_unsloth_trust_remote_code", False)
        model = FastBaseModel.post_patch_model(
            model,
            use_gradient_checkpointing = use_gradient_checkpointing,
            trust_remote_code = trust_remote_code,
        )
        model.max_seq_length = max_seq_length
        for module in model.modules():
            module.max_seq_length = max_seq_length
        # UNSLOTH_NF4_EMBEDDING=1: frozen untied token tables in NF4 (before the auto offload looks at them).
        quantize_frozen_embeddings_nf4(model)
        offload_embedding_if_tight(model)
        install_block_swap(
            model,
            auto_offload_for_launch(offload_layers),
            prefetch_depth = prefetch_depth,
            use_gradient_checkpointing = use_gradient_checkpointing,
        )
        skip_checkpointing(model, checkpoint_skip_layers)
        collect_garbage(after = clean_gpu_cache)
        patch_saving_functions(model, vision = True)
        patch_peft_fast_inference(model)

        model.for_training = functools.partial(FastBaseModel.for_training, model)
        model.for_inference = functools.partial(FastBaseModel.for_inference, model)
        m = model
        while hasattr(m, "model"):
            m.for_training = functools.partial(FastBaseModel.for_training, m)
            m.for_inference = functools.partial(FastBaseModel.for_inference, m)
            m = m.model
        enable_fp8_lora(model)
        # Detect a stray pre-train forward so train() can drop the torch.compile graph cache it would otherwise poison (see prepare_for_training_mode).
        _unsloth_install_pretrain_detector(model)
        install_frozen_prefix_skip(model)
        model = _exclude_rope_inv_freq_from_ddp(model)
        # Not at load: the frozen set matches across ranks only after PEFT; custom loops skip Trainer.
        _ignore_block_swap_params_for_ddp(model)
        return model

    @staticmethod
    def post_patch_model(
        model,
        use_gradient_checkpointing = True,
        trust_remote_code = False,
        model_type = None,
        tokenizer = None,
        float32_mixed_precision = None,
    ):
        reject_alora(model)
        set_deepspeed_moe_leaf_modules(model)
        # Mamba fused kernels read x_proj / dt_proj / out_proj .weight raw, skipping adapters on them.
        patch_mamba_fused_lora(model)
        install_patch_conv_matmul(model)
        from ..import_fixes import fix_transformers_voxtral_realtime_inplace_audio_add

        fix_transformers_voxtral_realtime_inplace_audio_add()
        full_finetuning = _is_full_finetuning(model)

        if type(float32_mixed_precision) is bool:
            pass
        else:
            float32_mixed_precision = True
            if _get_dtype(dtype_from_config(model.config)) == torch.bfloat16 and full_finetuning:
                float32_mixed_precision = False

        # VLMs can hit DDP "marked ready twice" with re-entrant checkpointing (#3713), so under DDP skip the offloaded/re-entrant checkpoint patch and default native checkpoint to non-reentrant, offloading via saved-tensor hooks instead.
        # FSDP2 has no DDP reducer to mark twice: each unit reduce-scatters in its own post-backward hook,
        # recompute included, so it keeps Unsloth's offloaded checkpointing (and unsloth_stream) as 1 GPU does.
        use_reentrant = vlm_gradient_checkpointing_reentrant()
        # DeepSeek-V4.1 layers consume tensors from earlier layers; reentrant GC's no_grad pass drops those grads.
        _gc_model_type = (getattr(getattr(model, "config", None), "model_type", "") or "").lower()
        _force_non_reentrant = _gc_model_type.startswith(_NON_REENTRANT_GC_MODEL_TYPES) or (
            # Gemma 3n / 4 keep reentrant checkpointing (AOT backward strides, below).
            _router_aux_loss_on(model) and not _gc_model_type.startswith(("gemma3n", "gemma4"))
        )
        if _force_non_reentrant:
            use_reentrant = False
        model._unsloth_vlm_gc_non_reentrant = bool(
            use_gradient_checkpointing and not use_reentrant and not _force_non_reentrant
        )
        # A MoE whose aux loss can still be requested at forward time (output_router_logits kwarg, TRL's
        # router_aux_loss_coef) keeps reentrant "unsloth" checkpointing until then: _arm_router_aux_switch below.
        # Armed with checkpointing off too: a later gradient_checkpointing_enable / for_training turns it on.
        _arm_router_aux = (
            use_reentrant
            and _router_aux_capable(model)
            and not _gc_model_type.startswith(("gemma3n", "gemma4"))
        )
        if not use_reentrant:
            _offload = use_gradient_checkpointing == "unsloth"
            _nonre_checkpoint = _install_non_reentrant_checkpoint(model, _offload)
        else:
            # Drop the wrapper an earlier deepseek_v41 load in this process installed.
            for _mod, _name in (
                (torch_checkpoint, "checkpoint"),
                (torch_checkpoint, "_old_checkpoint"),
                (hf_modeling_utils, "checkpoint"),
            ):
                _orig = getattr(getattr(_mod, _name, None), "_unsloth_original", None)
                if _orig is not None:
                    setattr(_mod, _name, _orig)

        from .loader_utils import enable_composite_gradient_checkpointing
        from .remote_moe_shims import prepare_remote_moe_for_training

        enable_composite_gradient_checkpointing(model)
        prepare_remote_moe_for_training(model)
        model = prepare_model_for_training(
            model,
            use_gradient_checkpointing = use_gradient_checkpointing,
            use_reentrant = use_reentrant,
            full_finetuning = full_finetuning,
            train_layernorms = full_finetuning,
            train_embedding = full_finetuning,
            train_lm_head = full_finetuning,
            float32_mixed_precision = float32_mixed_precision,
            patch_modules_to_save = True,
        )
        from .llama import _match_promoted_copies

        _match_promoted_copies(model)
        freeze_peft_variant_weights(model)
        if full_finetuning:
            # prepare_model_for_training re-enabled every parameter, a kept wrapper's siblings too.
            _freeze_unused_siblings(model)
        _unsloth_freeze_norm_running_stats(model)
        _model_type = getattr(getattr(model, "config", None), "model_type", "") or ""
        if not use_reentrant and not any(x in _model_type.lower() for x in ("gemma3n", "gemma4")):
            _bind_torch_checkpoint_funcs(model, _nonre_checkpoint)
        # Persist the configured GC mode so the trainer restores it verbatim: for_inference() clears the module flags every GRPO generation step, and TrainingArguments defaults gradient_checkpointing=False, which would silently disable it at train time (#4735).
        model._unsloth_gradient_checkpointing = use_gradient_checkpointing
        # Full finetuning never reaches get_peft_model, where UNSLOTH_GC_KEEP_LAYERS is applied for LoRA; apply it here.
        if full_finetuning and use_gradient_checkpointing and _gc_keep_layers_env() is not None:
            skip_checkpointing(model, 0)

        # The Gemma3N audio conformer's variable-length tensors cause stride mismatches in the AOT autograd compiled backward under non-reentrant checkpointing, and TRL may override gradient_checkpointing_kwargs later, so intercept the enable and force use_reentrant=True.
        if "gemma3n" in _model_type.lower() or "gemma4" in _model_type.lower():
            _original_gc_enable = model.gradient_checkpointing_enable

            # TRL's unwrap_model_for_generation re-enables with gradient_checkpointing_enable(kwargs) positionally.
            def _gc_enable_reentrant(
                gradient_checkpointing_kwargs = None,
                *args,
                **kwargs,
            ):
                gc_kwargs = dict(gradient_checkpointing_kwargs or {})
                gc_kwargs["use_reentrant"] = True
                return _original_gc_enable(gc_kwargs, *args, **kwargs)

            model.gradient_checkpointing_enable = _gc_enable_reentrant

        if _force_non_reentrant:
            _wrap_gc_enable_non_reentrant(model, _nonre_checkpoint)
        elif _arm_router_aux:
            _arm_router_aux_switch(model, use_gradient_checkpointing == "unsloth")
        else:
            _disarm_router_aux_switch(model)

        from transformers.trainer import Trainer

        if (
            Trainer._inner_training_loop.__name__ != "_fast_inner_training_loop"
            and trust_remote_code == False
        ):
            raise RuntimeError("Unsloth: Unsuccessfully patched inner_training_loop")
        patch_saving_functions(model, vision = True)

        _padding_side = _generation_padding_side(getattr(model, "config", None))
        m = model
        while hasattr(m, "model"):
            if hasattr(m, "_saved_temp_tokenizer"):
                if hasattr(m._saved_temp_tokenizer, "tokenizer"):
                    _set_padding_side(m._saved_temp_tokenizer.tokenizer, _padding_side)
            m = m.model
        if hasattr(m, "_saved_temp_tokenizer"):
            if hasattr(m._saved_temp_tokenizer, "tokenizer"):
                _set_padding_side(m._saved_temp_tokenizer.tokenizer, _padding_side)
        # Prevent Transformers Trainer from auto-wrapping Unsloth LoRA models in DP.
        _mark_unsloth_disable_data_parallel(model, disable = not full_finetuning)

        collect_garbage(after = clean_gpu_cache)
        model.for_training = functools.partial(FastBaseModel.for_training, model)
        model.for_inference = functools.partial(FastBaseModel.for_inference, model)
        m = model
        while hasattr(m, "model"):
            m.for_training = functools.partial(FastBaseModel.for_training, m)
            m.for_inference = functools.partial(FastBaseModel.for_inference, m)
            m = m.model
        from ..tokenizer_utils import zero_pad_embedding_rows

        zero_pad_embedding_rows(model, tokenizer)
        apply_vision_tower_checkpoint_policy(model)
        from ..utils.packing import install_packed_forward_boundaries

        install_packed_forward_boundaries(model)
        # One compiled region per decoder layer (_block_compile.py).
        try:
            from ._block_compile import patch_block_compile
            patch_block_compile(model)
        except Exception as e:
            logger.warning(f"Unsloth: per-block compile not installed: {e}")
        return model

    @staticmethod
    def for_inference(model):
        if not hasattr(model, "parameters"):
            raise TypeError(
                "Unsloth: I think you're passing a tokenizer, not the model to for_inference!"
            )
        _tensor_parallel_for_inference(model)
        restore_fp8_lora_for_inference(model, keep_if_short = True)
        # Training's NF4 dequant cache (kernels/dequant_cache.py) would hold memory generation may need.
        from ..kernels.dequant_cache import clear_dequant_cache

        clear_dequant_cache()
        from ..kernels.nf4_generic_decode import install_lora_decode
        from ..kernels.radeon_generic_decode import install_radeon_lora_decode

        install_lora_decode()
        install_radeon_lora_decode()

        def _for_inference(m):
            if hasattr(m, "gradient_checkpointing"):
                m.gradient_checkpointing = False
            if hasattr(m, "training"):
                m.training = False
            if hasattr(m, "_saved_temp_tokenizer"):
                _set_padding_side(
                    m._saved_temp_tokenizer, _generation_padding_side(getattr(m, "config", None))
                )
            m._flag_for_generation = True

        m = model
        while hasattr(m, "model"):
            _for_inference(m)
            m = m.model
        _for_inference(m)
        # Since transformers 4.53, checkpointing must be turned off explicitly.
        for module in switch_training_mode(model, False):
            module.gradient_checkpointing = False

        for _getter in ("get_input_embeddings", "get_output_embeddings"):
            embeddings = _embeddings_or_none(model, _getter)
            if hasattr(embeddings, "training"):
                embeddings.training = False
        # Restore use_cache values that prepare_model_for_training disabled for gradient checkpointing (older unsloth_zoo has no restore helper).
        try:
            from unsloth_zoo.training_utils import restore_use_cache
            restore_use_cache(model)
        except ImportError:
            pass

        # Returning hidden states must be disabled for GRPO. UNSLOTH_RETURN_LOGITS is left alone: label-free forwards
        # return logits anyway, and a "1" forced here is indistinguishable from a user's later "1" (#3071).
        os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "0"
        if torch_compiler_set_stance is not None:
            torch_compiler_set_stance(stance = "default", skip_guard_eval_unsafe = False)
        # A count left at 1 by a 1-token generate would go eager right after the next prefill.
        if unsloth_reset_inference_runs is not None:
            unsloth_reset_inference_runs()
        return model

    @staticmethod
    def for_training(model, use_gradient_checkpointing = None):
        if not hasattr(model, "parameters"):
            raise TypeError(
                "Unsloth: I think you're passing a tokenizer, not the model to for_training!"
            )
        _tensor_parallel_for_training(model)
        demote_for_training(model)
        _decode_graphs.release_for_training(model)
        # Mode last, as model.train() was: a custom train() keeps the final say over the chain below.
        checkpointing, apply_training_mode = switch_training_mode(model, True, defer = True)
        use_gradient_checkpointing = resolve_training_gradient_checkpointing(
            model, use_gradient_checkpointing, checkpointing
        )
        if use_gradient_checkpointing and arm_gradient_checkpointing(model, checkpointing):
            # Arming runs the model's enabler once (remote code can flag layers the walk did not see).
            checkpointing = [m for m in model.modules() if hasattr(m, "gradient_checkpointing")]

        def _for_training(m):
            if hasattr(m, "gradient_checkpointing"):
                set_module_gradient_checkpointing(m, use_gradient_checkpointing)
            if hasattr(m, "training"):
                m.training = True
            if hasattr(m, "_saved_temp_tokenizer"):
                _set_padding_side(m._saved_temp_tokenizer, "right")
            if hasattr(m, "_flag_for_generation"):
                try:
                    # A PEFT wrapper delegates the read but owns nothing to delete.
                    del m._flag_for_generation
                except AttributeError:
                    pass

        m = model
        while hasattr(m, "model"):
            _for_training(m)
            m = m.model
        _for_training(m)
        apply_training_mode()
        enable_fp8_lora(model)
        # Since transformers 4.53, this must be turned on explicitly.
        for module in checkpointing:
            set_module_gradient_checkpointing(module, use_gradient_checkpointing)

        for _getter in ("get_input_embeddings", "get_output_embeddings"):
            embeddings = _embeddings_or_none(model, _getter)
            if hasattr(embeddings, "training"):
                embeddings.training = True
        # Not only under GC: with a KV cache transformers drops the packed-sequence mask (padding-free rows leak).
        try:
            from unsloth_zoo.training_utils import disable_use_cache
            disable_use_cache(model)
        except ImportError:
            pass

        # Never force "0": that wiped a user's UNSLOTH_RETURN_LOGITS=1 (#3071).
        os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "0")
        if torch_compiler_set_stance is not None:
            torch_compiler_set_stance(stance = "default", skip_guard_eval_unsafe = False)
        apply_vision_tower_checkpoint_policy(model)
        return model


def _looks_like_message_list(value):
    return isinstance(value, list) and (len(value) == 0 or isinstance(value[0], dict))


def _iter_message_lists(example, column):
    if _looks_like_message_list(example):
        yield example
        return
    if not isinstance(example, dict):
        return
    seen_keys = set()
    for key in (column, "messages", "conversations", "prompt", "completion"):
        if key in seen_keys:
            continue
        seen_keys.add(key)
        value = example.get(key)
        if _looks_like_message_list(value):
            yield value


def _local_path_from_video_value(video_path):
    # data: URIs are inline payloads, not files, and contain no "://".
    if video_path.startswith("data:"):
        return None
    if "://" not in video_path:
        return video_path
    if not video_path.startswith("file://"):
        return None
    from urllib.parse import urlparse
    from urllib.request import url2pathname

    parsed = urlparse(video_path)
    # RFC 8089: only an empty authority or "localhost" is the local machine.
    if parsed.netloc and parsed.netloc != "localhost":
        return None
    path = url2pathname(parsed.path)
    return path or None


def check_dataset_for_missing_videos(
    dataset,
    column = "messages",
    raise_error = True,
    checked = None,
):
    """Validate that local video paths referenced in a dataset exist, catching missing files before training (torchvision otherwise returns an empty tensor and the model silently receives no video signal).

    Args:
        dataset:     Map-style Dataset, list of dicts, or iterable of examples (not a streaming IterableDataset, since iterating consumes it).
        column:      Chat-messages column, default "messages"; "conversations", "prompt" and "completion" are also scanned.
        raise_error: True (default) raises FileNotFoundError listing missing files; False warns and returns them.
        checked:     Optional set of known-good paths for cross-call dedup.

    Returns:
        List[str]: Missing file paths (empty when all exist).
    """
    try:
        from datasets import IterableDataset as _IterableDataset
        if isinstance(dataset, _IterableDataset):
            warnings.warn(
                "Unsloth: check_dataset_for_missing_videos received a streaming "
                "IterableDataset; iterating would exhaust it and training would "
                "see zero samples. Skipping validation - pass a map-style Dataset "
                "or rely on the UnslothVisionDataCollator's per-batch check.",
                stacklevel = 2,
            )
            return []
    except ImportError:
        pass

    missing = []
    # Report each missing path once; only confirmed-existing paths enter `checked`, so retries after an error re-check previously missing files.
    seen_missing = set()
    if checked is None:
        checked = set()

    for example in dataset:
        for messages in _iter_message_lists(example, column):
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                content = msg.get("content", [])
                if not isinstance(content, (list, tuple)):
                    continue
                for item in content:
                    if not isinstance(item, dict) or item.get("type") != "video":
                        continue
                    video_path = item.get("video", "")
                    if not isinstance(video_path, str) or not video_path:
                        continue
                    path = _local_path_from_video_value(video_path)
                    if path is None or path in checked or path in seen_missing:
                        continue
                    if not os.path.isfile(path):
                        seen_missing.add(path)
                        missing.append(path)
                    else:
                        checked.add(path)

    if missing:
        missing_list = "\n".join(f"  - {p}" for p in missing)
        error_msg = (
            f"Unsloth: {len(missing)} video file(s) referenced in your dataset could not be found.\n"
            "Training would silently continue with empty video tensors - the model would receive\n"
            "no actual video signal while loss still appears to decrease.\n\n"
            f"Missing files:\n{missing_list}\n\n"
            "Fix: verify the video file paths in your dataset before calling the trainer."
        )
        if raise_error:
            raise FileNotFoundError(error_msg)
        warnings.warn(error_msg, stacklevel = 2)

    return missing


try:
    from unsloth_zoo.temporary_patches.moe_grouped_modulelist import wrap_loader_for_grouped_moe
    FastBaseModel.from_pretrained = staticmethod(
        wrap_loader_for_grouped_moe(FastBaseModel.from_pretrained)
    )
    FastBaseModel.get_peft_model = staticmethod(
        wrap_loader_for_grouped_moe(FastBaseModel.get_peft_model)
    )
except Exception:
    pass
