# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from .._lora_init_seed import seed_default_lora_init
import torch
import contextlib
import math
import functools
import weakref
from typing import Optional, Tuple, List, Union

from ._accelerate_onload import (
    install_accelerate_onload,
    onload_offloaded,
    release_offloaded,
)
from ._utils import *
from ._utils import apply_unsloth_gradient_checkpointing
from ..import_fixes import assign_rope_scaling
from ._utils import _ignore_block_swap_params_for_ddp, _set_generate_param
from ._frozen_prefix import install_frozen_prefix_skip
from .nf4_embedding import quantize_frozen_embeddings_nf4
from ._cache_kwarg import CACHE_KWARG_NAMES, get_cache_kwarg, output_cache, pop_cache_kwarg
from ._host_inputs import _inputs_to_model_card
from .fused_label_smoothing import output_head_not_fusable
from ._utils import _tensor_parallel_for_inference, _tensor_parallel_for_training
from ._utils import generation_checkpointing_mode
from ._utils import eval_generate_state, restore_eval_generate_state
from ._utils import trainer_source_namespace
from ._generation_blas import with_generation_blas
from ._decode_promote import (
    generate_with_decode_promote,
    demote_for_training,
    before_cache_growth,
    layers_lifted,
)
from ._utils import __version__, importlib_version
from ._utils import move_to_device
from ._utils import per_layer_device, refresh_moved_layer_devices
from ._utils import embedding_applies_scale
from ._lora_scale_warning import warn_low_rank_lora_alpha
from ._utils import (
    _get_inference_mode_context_manager,
    _offload_embedding_for_room,
    _prepare_model_for_qat,
    is_bfloat16_supported,
    get_quant_type,
    resolve_model_class,
    arm_gradient_checkpointing,
    resolve_training_gradient_checkpointing,
    set_module_gradient_checkpointing,
    switch_training_mode,
)

try:
    from unsloth_zoo.fused_losses.cross_entropy_loss import unsloth_fsdp_unshard
except ImportError:  # unsloth_zoo predating the helper (unsloth-zoo#1751)

    @torch.compiler.disable
    def _fsdp_unshard(module):
        module.unshard()

    def unsloth_fsdp_unshard(module):
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return
        FSDPModule = getattr(sys.modules.get("torch.distributed.fsdp"), "FSDPModule", None)
        if FSDPModule is None:
            return
        for submodule in module.modules():
            if isinstance(submodule, FSDPModule):
                _fsdp_unshard(submodule)


from ._utils import (
    EXPERT_LORA_NOTE_ATTR,
    EXPERT_LORA_RANK_ATTR,
    cap_expert_lora_rank,
    make_room_for_expert_lora,
    raise_if_expert_lora_shortfall,
)
from .loader_utils import (
    _resolved_revision,
    DEFAULT_DEVICE_MAP,
    set_deepspeed_fused_lora_leaf_modules,
    set_deepspeed_moe_leaf_modules,
    OFFLOAD_EMBEDDING_AUTO,
    _exclude_rope_inv_freq_from_ddp,
    _get_fp8_mode_and_check_settings,
    _restore_dropped_fp8_scales,
    backfill_fp8_modules_to_convert,
    _prepare_compressed_tensors_model,
    quantize_moe_experts_if_requested,
    fsdp_will_wrap,
    fsdp2_keeps_fused_lora,
    fsdp2_requested,
    planner_class_mismatch_reason,
    planner_model_class,
    planner_config_overrides,
    compressed_tensors_planner_quantization,
    compressed_tensors_prepared_config,
    planner_hub_kwargs,
    planner_kwargs_with_max_memory,
    planner_quantization_kwargs,
    raise_if_bnb_cpu_spill,
    note_all_cpu_bnb_load,
    refuse_training_all_cpu_load,
    requested_device_map,
    resolve_unsloth_device_map,
    resolve_auto_block_swap,
    auto_block_swap_last_depth,
    auto_plan_expert_lora_note,
    auto_plan_expert_lora_rank,
    ddp_auto_block_swap_launch,
    auto_offload_for_launch,
    sync_load_when_quantizing,
    warn_if_bitsandbytes_quantized_nothing,
)
from .fsdp2_qlora import prepare_fsdp2_qlora, set_fsdp2_quant_storage
from .float8_training import (
    enable_fp8_lora,
    fp8_checkpoint_before_peft,
    fp8_lora_attached,
    reattach_fp8_lora_on_train,
    restore_fp8_lora_for_inference,
)
from ..utils.packing import (
    get_packed_info_from_kwargs,
    mask_packed_boundary_labels,
    mask_packed_sequence_boundaries,
)
from ..utils.attention_dispatch import (
    AttentionConfig,
    AttentionContext,
    HAS_XFORMERS,
    context_parallel_attention,
    run_attention,
    SDPA,
    select_attention_backend,
    resolve_prefix_seg_info,
    applies_prefix_seg_info,
)
from torch.nn.functional import scaled_dot_product_attention as _torch_sdpa
from transformers import __version__ as transformers_version
from unsloth_zoo.utils import Version, _get_dtype
from unsloth_zoo.hf_utils import (
    dtype_from_config,
    add_dtype_kwargs,
    fix_lora_auto_mapping,
)
from unsloth_zoo.peft_utils import SKIP_QUANTIZATION_MODULES

try:
    from unsloth_zoo.device_map_planner import detect_logit_transforms
except ImportError:
    # Older unsloth_zoo: fall back to reading the config fields directly.
    detect_logit_transforms = None
from .._gc_passes import collect_garbage
from ..device_type import (
    xpu_keeps_explicit_bf16,
    xpu_vllm_refuses_bf16,
    is_hip,
    get_device_type,
    DEVICE_TYPE,
    DEVICE_TYPE_TORCH,
    DEVICE_COUNT,
    ALLOW_PREQUANTIZED_MODELS,
    get_device_stats,
    clean_gpu_cache,
    get_current_device,
)

transformers_version = Version(transformers_version)
# Transformers moved rotary embeddings out of all attention layers.
IS_ATTENTION_REFACTOR = transformers_version > Version("4.47.1")
try:
    from transformers.modeling_layers import GradientCheckpointingLayer
except:
    GradientCheckpointingLayer = type(None)

from transformers.models.llama.modeling_llama import (
    logger,
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from unsloth.models._attn_mask_compat import (
    AttentionMaskConverter,
    _prepare_4d_causal_attention_mask_for_sdpa,
)
from transformers.cache_utils import DynamicCache, Cache
from ..kernels import *
from ..kernels.utils import has_mxfp4_base, is_llm_int8_linear
from ..kernels.rope_embedding import decode_rope_inplace
from ..kernels.fused_add_rms_layernorm import (
    fast_add_rms_layernorm_inference,
    fast_add_rms_layernorm_inference_ok,
)
from ..kernels import fast_lora as _fast_lora
from ..kernels.fast_lora import arm_mlp_output_unread, disarm_mlp_output_unread
from . import _decode_graphs
from ._lora_fold_generate import lora_fold_generate as _lora_fold_generate
from ..kernels.bnb_override import install_bnb_nf4_override as _install_bnb_nf4_override
from ..tokenizer_utils import *
from ..context_parallel import get_cp_manager
from .vision import FastBaseModel, _is_text_seq2seq_config
from .vision import (
    _pin_device_to_decoder,
    _resolve_offload_embedding,
    gguf_input_embedding_on_host,
    offload_input_embedding,
    restore_embedding_for_trained_tokens,
    restore_input_embedding,
    settle_gguf_host_embedding,
)
from .gguf_packed import gguf_packed_planner_inputs as _gguf_packed_planner_inputs
from .loader_utils import is_distributed as _is_distributed

from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaModel,
    LlamaForCausalLM,
)

# For Pytorch 2.1.1
try:
    from transformers.models.llama.modeling_llama import (
        LlamaSdpaAttention,
        LlamaFlashAttention2,
    )
except:
    LlamaSdpaAttention = LlamaAttention
    LlamaFlashAttention2 = LlamaAttention

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig,
    AutoConfig,
)
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING
from transformers import set_seed as transformers_set_seed
from peft import LoraConfig, TaskType, get_peft_model as _get_peft_model
from peft import PeftModel, PeftModelForCausalLM, PeftModelForSequenceClassification
# Deferred to first call: a module-scope bind out of `unsloth.save` closes an import cycle.


def patch_saving_functions(*args, **kwargs):
    """Hand off to ``unsloth.save.patch_saving_functions``, imported on first call."""
    from ..save import patch_saving_functions as _impl
    return _impl(*args, **kwargs)


# How unsloth/save.py tells its own shim from a function someone else put here.
patch_saving_functions._unsloth_deferred_shim = True


import re, os, inspect, sys
import types

try:
    from huggingface_hub.utils import get_token
except:
    # Old HF Hub versions <= 0.0.25.
    from huggingface_hub.utils._token import get_token
try:
    from triton import __version__ as triton_version
except ImportError:  # AMD Windows wheels ship no Triton
    triton_version = None

# Not xformers is not None: HAS_XFORMERS is off when no kernel runs here, and then Mistral skips its sliding-window mask
BlockDiagonalCausalMask = xformers.attn_bias.BlockDiagonalCausalMask if HAS_XFORMERS else None


def original_apply_qkv(self, X):
    Q = self.q_proj(X)
    K = self.k_proj(X)
    V = self.v_proj(X)
    return Q, K, V


try:
    from unsloth_zoo.fused_losses.cross_entropy_loss import (
        trainable_tokens_head_parts as _zoo_trainable_tokens_head_parts,
    )
except Exception:
    _zoo_trainable_tokens_head_parts = None


def trainable_tokens_head_chunked(lm_head_module):
    """True when unsloth_zoo scores this trainable_token_indices head chunk by chunk from its frozen base weight
    and delta rows: no merged [V, H] weight, full logits or dense merged-weight gradient."""
    return (
        _zoo_trainable_tokens_head_parts is not None
        and type(lm_head_module).__name__ == "TrainableTokensWrapper"
        and _zoo_trainable_tokens_head_parts(lm_head_module) is not None
    )


def output_head_ce_not_fusable(lm_head_module):
    """output_head_not_fusable, except a trainable_token_indices head the fused loss scores itself."""
    return output_head_not_fusable(lm_head_module) and not trainable_tokens_head_chunked(
        lm_head_module
    )


def fake_quantize_lm_head_inputs(lm_head_module, hidden_states, weight):
    if weight is None and trainable_tokens_head_chunked(lm_head_module):
        # A plain Linear base without quantizers; the loss reads the base weight and delta rows itself.
        return hidden_states, None
    if weight is None and _trainable_tokens_weight_meta(lm_head_module) is not None:
        weight = lm_head_module.weight
    # Fused CE bypasses lm_head.forward(), where TorchAO QAT fake-quantizes both the input and the weight.
    activation_fake_quantizer = getattr(lm_head_module, "activation_fake_quantizer", None)
    if activation_fake_quantizer is not None:
        # The unfused path feeds lm_head hidden_states.to(weight dtype): a trained fp32 head on fp16 differs.
        hidden_states = activation_fake_quantizer(hidden_states.to(weight.dtype))
    weight_fake_quantizer = getattr(lm_head_module, "weight_fake_quantizer", None)
    if weight_fake_quantizer is not None:
        weight = weight_fake_quantizer(weight)
    return hidden_states, weight


def _trainable_tokens_weight_meta(lm_head_module):
    if type(lm_head_module).__name__ != "TrainableTokensWrapper":
        return None
    adapter = lm_head_module._modules.get("token_adapter")
    deltas = getattr(adapter, "trainable_tokens_delta", None)
    weight = getattr(getattr(adapter, "base_layer", None), "weight", None)
    if not isinstance(weight, torch.Tensor) or not callable(getattr(deltas, "keys", None)):
        return None
    if getattr(lm_head_module, "disable_adapters", False) or not lm_head_module.active_adapters:
        return None
    active = [name for name in adapter.active_adapters if name in deltas]
    if not active:
        return None
    requires_grad = (
        torch.is_grad_enabled()
        and weight.is_floating_point()
        and (weight.requires_grad or any(deltas[name].requires_grad for name in active))
    )
    return weight.detach().requires_grad_(requires_grad)


def output_head_weight(lm_head_module):
    """Packed GGUF and active trainable-tokens heads return (None, meta): reading `.weight` would decode or merge them.
    So does a head accelerate keeps in RAM or on disk: its weight is empty outside the head's own call."""
    if getattr(lm_head_module, "_unsloth_packed_lm_head", False):
        return None, lm_head_module.unsloth_weight_meta()
    meta = _trainable_tokens_weight_meta(lm_head_module)
    if meta is not None:
        return None, meta
    weight = lm_head_module.weight
    if weight.device.type == "meta":
        return None, weight
    return weight, weight


@functools.lru_cache(maxsize = None)
def _head_as_gemm(device):
    """The Radeon 8060S (gfx1151): rocBLAS multiplies the output head with one vector 2 to 7 times slower than with a
    one-row matrix, on Linux and Windows. Other cards are not measured. UNSLOTH_ROCM_HEAD_GEMM=0 keeps the vector."""
    if device.type != "cuda" or torch.version.hip is None:
        return False
    if os.environ.get("UNSLOTH_ROCM_HEAD_GEMM", "1") == "0":
        return False
    try:
        from ..kernels.hip_runtime import arch
        index = torch.cuda.current_device() if device.index is None else device.index
        return arch(index) == "gfx1151"
    except Exception:
        return False


def one_token_logits(lm_head, hidden_states):
    """[1, 1, vocab] logits of one hidden state through a plain output head weight."""
    x = hidden_states.ravel()
    if _head_as_gemm(lm_head.device):
        return torch.mm(x.unsqueeze(0), lm_head.t()).unsqueeze(0)
    return torch.mv(lm_head, x).unsqueeze(0).unsqueeze(0)


def output_head_device(lm_head_meta, hidden_states):
    """Where the head runs; accelerate moves the inputs of an offloaded head itself."""
    device = lm_head_meta.device
    return hidden_states.device if device.type == "meta" else device


def lm_head_needs_forward(lm_head_module):
    # NVFP4 / MX QAT linears fake-quantize inside forward() with no quantizer children: fused CE cannot mirror them.
    # modules() also reaches the copy inside a PEFT modules_to_save wrapper, which isinstance alone misses.
    forward_fake_quant_linears = _fast_lora._forward_fake_quant_linears()
    return bool(forward_fake_quant_linears) and any(
        isinstance(module, forward_fake_quant_linears) for module in lm_head_module.modules()
    )


def original_apply_o(self, X):
    # run_attention downcasts fp32 Q/K/V to bf16 / fp16 for kernels without fp32 support (FlashAttention,
    # xformers on sm_100+), so an fp32 model outside autocast hands a half-precision X to an fp32 o_proj.
    if X.dtype in (torch.float16, torch.bfloat16) and not torch.is_autocast_enabled():
        o_weight = getattr(getattr(self.o_proj, "base_layer", self.o_proj), "weight", None)
        if o_weight is not None and o_weight.dtype == torch.float32:
            X = X.to(torch.float32)
    O = self.o_proj(X)
    return O


from math import sqrt as math_sqrt

KV_CACHE_INCREMENT = _decode_graphs.KV_CACHE_INCREMENT
torch_nn_functional_softmax = torch.nn.functional.softmax
SDPA_HAS_GQA = "enable_gqa" in (_torch_sdpa.__doc__ or "")
# Decode paths here and in models importing this name avoid cuDNN on sm90 / sm100.
from ..utils.attention_dispatch import (
    decode_scaled_dot_product_attention as scaled_dot_product_attention,
)

from peft.utils.other import ModulesToSaveWrapper


def _offload_frozen_module_for_training(
    module: ModulesToSaveWrapper,
    device_type: str,
    offload_device: Optional[str] = "cpu",
    original_device = None,
) -> None:
    """Move the trainable copy to ``device_type`` and offload the frozen original.

    float16 is promoted to float32 for GPU compatibility (e.g. Tesla T4).
    ``offload_device`` currently only supports "cpu"; None leaves the frozen
    module in place. ``original_device`` is the placement recorded before any
    disk offload rebuilt the module, used when the copy no longer carries one.
    Modifies ``module`` in-place.
    See https://github.com/unslothai/unsloth/pull/1200 (Tesla T4 float32).
    """
    if not hasattr(module, "modules_to_save"):
        return None

    new_dtype = module.modules_to_save.default.weight.dtype
    if new_dtype == torch.float16:
        # Tesla T4 must use float32 and not float16; see #1200.
        new_dtype = torch.float32

    # Bare .to("cuda") resolves to the current device and moves a split model's copy off its card,
    # so prefer the copy's own index, then the placement recorded before GC rebuilt it on CPU.
    wanted_type = torch.device(device_type).type
    target_device = device_type
    for candidate in (module.modules_to_save.default.weight.device, original_device):
        if candidate is not None and torch.device(candidate).type == wanted_type:
            target_device = candidate
            break

    module.modules_to_save.default.to(device = target_device, dtype = new_dtype, non_blocking = True)
    module.modules_to_save.default.requires_grad_(True)

    if offload_device is not None:
        module.original_module.to(device = offload_device, non_blocking = True)
    module.original_module.requires_grad_(False)


def _cast_inputs_to_weight_dtype(module, args):
    module.__dict__["_unsloth_input_dtype"] = None
    if not args or torch.is_autocast_enabled():
        return None
    x, weight = args[0], next(module.parameters(), None)
    if (
        weight is None
        or not isinstance(x, torch.Tensor)
        or not x.is_floating_point()
        or not weight.is_floating_point()
        or x.dtype == weight.dtype
    ):
        return None
    module.__dict__["_unsloth_input_dtype"] = x.dtype
    return (x.to(weight.dtype), *args[1:])


def _cast_output_to_input_dtype(module, args, output):
    dtype = module.__dict__.get("_unsloth_input_dtype")
    return output.to(dtype) if dtype is not None and isinstance(output, torch.Tensor) else None


def _keep_input_dtype(module) -> None:
    if _cast_inputs_to_weight_dtype not in module._forward_pre_hooks.values():
        module.register_forward_pre_hook(_cast_inputs_to_weight_dtype)
    if _cast_output_to_input_dtype not in module._forward_hooks.values():
        module.register_forward_hook(_cast_output_to_input_dtype)


def _match_promoted_copies(model) -> None:
    """Promoted float32 copies need an input cast that autocast hides; the fused losses decline a hooked lm_head."""
    get_output_head = getattr(model, "get_output_embeddings", None)
    output_head = get_output_head() if callable(get_output_head) else None
    for module in model.modules():
        if not isinstance(module, ModulesToSaveWrapper) or module is output_head:
            continue
        if not any(p.dtype == torch.float16 for p in module.original_module.parameters()):
            continue
        for copy in module.modules_to_save.values():
            if (
                not isinstance(copy, torch.nn.Embedding)
                and any(p.dtype == torch.float32 for p in copy.parameters())
                and _cast_inputs_to_weight_dtype not in copy._forward_pre_hooks.values()
            ):
                copy.register_forward_pre_hook(_cast_inputs_to_weight_dtype)


def _unfreeze_modules_to_save(model) -> None:
    """Re-train each ModulesToSaveWrapper's active copy, as PEFT and FastModel do: kbit prep
    froze it, so a reloaded adapter dropped embed_tokens / lm_head and resume_from_checkpoint
    failed (#3108). Dtype only, never device."""
    for module in model.modules():
        if not isinstance(module, ModulesToSaveWrapper) or getattr(
            module, "disable_adapters", False
        ):
            continue
        active = getattr(module, "active_adapters", None)
        if active is None:
            active = [getattr(module, "active_adapter", "default")]
        elif isinstance(active, str):
            active = [active]
        for adapter_name in active:
            if adapter_name not in module.modules_to_save:
                continue
            trainable = module.modules_to_save[adapter_name]
            # Any param, not .weight (a saved block has none); fp16 must train in fp32 (#1200).
            if any(p.dtype == torch.float16 for p in trainable.parameters()):
                trainable.to(dtype = torch.float32)
            trainable.requires_grad_(True)
        module.original_module.requires_grad_(False)
    _match_promoted_copies(model)


def _norm_modules_to_save(model, name) -> bool:
    """Every module PEFT's endswith rule wraps for this entry is a norm (fast kernel has dW, #13594)."""
    if type(name) is not str or not name:
        return False
    matched = [
        type(module).__name__
        for key, module in model.named_modules(remove_duplicate = False)
        if key.endswith(name)
    ]
    return bool(matched) and all("Norm" in cls for cls in matched)


def _ensure_cache_is_dynamic(past_key_values):
    # transformers 5 rejects legacy tuple caches in generate().
    if past_key_values is None:
        return None
    if isinstance(past_key_values, Cache):
        return past_key_values
    if isinstance(past_key_values, (tuple, list)) and len(past_key_values) > 0:
        cache = DynamicCache()
        for layer_idx, layer_kv in enumerate(past_key_values):
            cache.update(layer_kv[0], layer_kv[1], layer_idx)
        return cache
    return past_key_values


def _cache_as_legacy_tuple(past_key_values):
    # Unsloth's forwards index past_key_values[layer][0|1]; transformers 5 caches are not subscriptable.
    # A pipeline's cache holds no keys here: every stage keeps those of its own layers (pp_driver.py).
    if not isinstance(past_key_values, Cache) or getattr(past_key_values, "_unsloth_pp", False):
        return past_key_values
    past_len = past_key_values.get_seq_length()
    if past_len == 0:
        return None
    layers = getattr(past_key_values, "layers", None)
    if layers is None:
        return past_key_values.to_legacy_cache()
    # Static layers allocate max_cache_len; quantized / sliding layers hold fewer than past_len.
    for layer in layers:
        if layer.keys is None or layer.keys.shape[-2] < past_len:
            raise ValueError(
                f"Unsloth: {type(layer).__name__} does not keep every cached position, so it cannot be "
                "used as past_key_values. Pass a DynamicCache or the model's own past_key_values."
            )
    return tuple(
        (layer.keys[..., :past_len, :], layer.values[..., :past_len, :]) for layer in layers
    )


def _cached_prefill_defaults(
    past_key_values, input_ids, inputs_embeds, position_ids, attention_mask
):
    # Continue after the cache as transformers does; else RoPE restarts at 0 and xFormers runs unmasked.
    past_len = past_key_values[0][0].shape[-2]
    ref = input_ids if input_ids is not None else inputs_embeds
    bsz, q_len = ref.shape[:2]
    if position_ids is None:
        position_ids = torch.arange(past_len, past_len + q_len, device = ref.device)
        position_ids = position_ids.unsqueeze(0).expand(bsz, -1)
    if attention_mask is None:
        attention_mask = torch.ones((bsz, past_len + q_len), dtype = torch.long, device = ref.device)
    return position_ids, attention_mask


def _cached_decode_position_ids(past_key_values, input_ids, position_ids):
    # Decode reads position_ids.max(); with none passed, continue after the cache as transformers does.
    if position_ids is None:
        past_len = past_key_values[0][0].shape[-2]
        position_ids = torch.full(
            (input_ids.shape[0], 1), past_len, dtype = torch.long, device = input_ids.device
        )
    return position_ids


def _slice_position_ids(position_ids, seq_length):
    if position_ids is not None and 0 < seq_length < position_ids.shape[-1]:
        position_ids = position_ids[..., -seq_length:]
    return position_ids


def _fast_prepare_inputs_for_generation(
    self,
    input_ids,
    attention_mask = None,
    inputs_embeds = None,
    cache = None,
    **kwargs,
):
    # transformers 5.24 generate passes the cache as `cache` and rejects it unless a signature names it.
    # Named here, not in the forwards: Trainer would keep a dataset column called `cache`.
    past_key_values = pop_cache_kwarg(kwargs)
    if cache is not None:
        past_key_values = cache
    if past_key_values is not None:
        kwargs["past_key_values"] = past_key_values
    input_ids, attention_mask, inputs_embeds = _inputs_to_model_card(
        self, input_ids, attention_mask, inputs_embeds
    )
    for name in ("position_ids", "cache_position"):
        if kwargs.get(name) is not None:
            (kwargs[name],) = _inputs_to_model_card(self, kwargs[name])
    original_attention_mask = attention_mask

    # Only use inputs_embeds on the first step (no cache); fixes #3798.
    use_inputs_embeds = inputs_embeds is not None and past_key_values is None

    if input_ids is not None and input_ids.numel() > 0:
        bs, seq_length = input_ids.shape
        device = input_ids.device
    elif inputs_embeds is not None:
        bs, seq_length, _ = inputs_embeds.shape
        device = inputs_embeds.device
    else:
        bs, seq_length = 1, 0
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if past_key_values is not None:
        if len(past_key_values) == 0:
            past_key_values = None
            kwargs["past_key_values"] = None
            use_inputs_embeds = inputs_embeds is not None
        elif hasattr(past_key_values, "get_seq_length") and past_key_values.get_seq_length() == 0:
            past_key_values = None
            kwargs["past_key_values"] = None
            use_inputs_embeds = inputs_embeds is not None
        else:
            if hasattr(past_key_values, "get_seq_length"):
                past_len = int(past_key_values.get_seq_length())
            else:
                # Legacy tuple cache: (layer, (K, V)).
                past_len = int(past_key_values[0][0].shape[-2])
            kwargs["past_key_values"] = _cache_as_legacy_tuple(past_key_values)

            if input_ids is not None and input_ids.numel() > 0:
                bs = input_ids.shape[0]
                device = input_ids.device
                # The 2D mask spans cache + new tokens, so it also counts a suffix-only turn (transformers 5).
                n_new = 0
                if original_attention_mask is not None and original_attention_mask.dim() == 2:
                    n_new = original_attention_mask.shape[-1] - past_len
                if not 0 < n_new <= input_ids.shape[1]:
                    n_new = max(input_ids.shape[1] - past_len, 1)
                input_ids = input_ids[:, -n_new:]
                seq_length = input_ids.shape[1]
            elif inputs_embeds is not None:
                bs, seq_length, _ = inputs_embeds.shape
                device = inputs_embeds.device
            else:
                bs, seq_length = 1, 0
                device = "cuda" if torch.cuda.is_available() else "cpu"

            # A flattened cache holds exactly past_len positions, whatever the Cache allocated.
            max_cache_len = None
            if kwargs["past_key_values"] is not past_key_values:
                pass
            elif hasattr(past_key_values, "get_max_cache_shape"):
                m = past_key_values.get_max_cache_shape()
                max_cache_len = int(m) if m is not None and m > 0 else None
            elif hasattr(past_key_values, "get_max_length"):
                m = past_key_values.get_max_length()
                max_cache_len = int(m) if m is not None else None

            cache_position = kwargs.get("cache_position", None)
            if cache_position is None:
                kwargs["cache_position"] = torch.arange(
                    past_len,
                    past_len + seq_length,
                    device = device,
                    dtype = torch.long,
                )
            else:
                if hasattr(cache_position, "device") and cache_position.device != device:
                    kwargs["cache_position"] = cache_position.to(device)

            base_model = self
            if hasattr(base_model, "base_model_prefix"):
                base_model = getattr(base_model, base_model.base_model_prefix)

            if hasattr(base_model, "_prepare_4d_causal_attention_mask_with_cache_position"):
                if not hasattr(base_model, "_unsloth_mask_needs_device"):

                    def _check_needs_device(fn) -> bool:
                        try:
                            sig = inspect.signature(inspect.unwrap(fn))
                            return "device" in sig.parameters
                        except:
                            # transformers <= 4.51.3 includes the device arg; later versions do not.
                            return transformers_version < Version("4.52.0")

                    base_model._unsloth_mask_needs_device = _check_needs_device(
                        base_model._prepare_4d_causal_attention_mask_with_cache_position
                    )

                if max_cache_len is not None:
                    target_length = max_cache_len
                elif original_attention_mask is not None and original_attention_mask.dim() == 2:
                    target_length = original_attention_mask.shape[-1]
                else:
                    target_length = past_len + seq_length

                mask_kwargs = {
                    "sequence_length": seq_length,
                    "target_length": target_length,
                    "dtype": self.dtype,
                    "cache_position": kwargs["cache_position"],
                    "batch_size": bs,
                    "config": self.config,
                    "past_key_values": past_key_values,
                }
                if base_model._unsloth_mask_needs_device:
                    mask_kwargs["device"] = device

                attention_mask = base_model._prepare_4d_causal_attention_mask_with_cache_position(
                    attention_mask,
                    **mask_kwargs,
                )
            else:
                if transformers_version <= Version("4.52.4"):
                    logger.warning_once(
                        f"{self.__class__.__name__} has no `_prepare_4d_causal_attention_mask_with_cache_position` method "
                        "defined in its base modeling class. Compiled forward passes will be sub-optimal. If you're "
                        "writing code, see Llama for an example implementation. If you're a user, please report this "
                        "issue on GitHub."
                    )

    if kwargs.get("position_ids", None) is None:
        if original_attention_mask is not None and original_attention_mask.dim() == 2:
            position_ids = original_attention_mask.long().cumsum(-1) - 1
            # Before the fill: after right padding the next token continues the count, not the 1.
            end = _decode_graphs.position_bound(self, position_ids, seq_length == 1)
            position_ids.masked_fill_(original_attention_mask == 0, 1)
            position_ids = position_ids[:, -seq_length:]
            if end is not None:
                position_ids._unsloth_position_end = end
            elif _decode_graphs.enabled():
                # Positions from the mask stay below its length: graphed decode skips a host read.
                position_ids._unsloth_position_bound = original_attention_mask.shape[-1]
            kwargs["position_ids"] = position_ids
        elif kwargs.get("cache_position", None) is not None:
            cp = kwargs["cache_position"]
            if cp.dim() == 1:
                cp = cp.unsqueeze(0).expand(bs, -1)
            kwargs["position_ids"] = cp
    else:
        # transformers 5.2+: generate() makes the positions and appends one per token.
        position_ids = kwargs["position_ids"]
        kwargs["position_ids"] = _slice_position_ids(position_ids, seq_length)
        if position_ids.numel():
            end = _decode_graphs.position_bound(self, position_ids, seq_length == 1)
            if end is not None:
                kwargs["position_ids"]._unsloth_position_end = end

    if attention_mask is original_attention_mask and getattr(attention_mask, "ndim", 0) == 2:
        full = _decode_graphs.full_mask(self, attention_mask, seq_length == 1)
        if full is not None:
            attention_mask._unsloth_full = full

    result = {
        "attention_mask": attention_mask,
        **kwargs,
    }
    if use_inputs_embeds:
        result["inputs_embeds"] = inputs_embeds
        result["input_ids"] = None
    else:
        result["input_ids"] = input_ids
    return result


def _fast_reorder_cache(self, past_key_values, beam_idx):
    # Beam search (#1099): decode reads the paged buffer, so reorder it in place or beams mix.
    if isinstance(past_key_values, Cache):
        past_key_values.reorder_cache(beam_idx)
        return past_key_values
    layers = getattr(getattr(self, "model", None), "layers", None) or ()
    attentions = [getattr(layer, "self_attn", None) for layer in layers]
    reordered = []
    for idx, (K, V) in enumerate(past_key_values):
        attn = attentions[idx] if idx < len(attentions) else None
        buffer = getattr(attn, "paged_attention", None)
        if (
            buffer is not None
            and K.untyped_storage().data_ptr() == buffer.untyped_storage().data_ptr()
        ):
            n = K.shape[-2]
            buffer[:n] = buffer[:n].index_select(2, beam_idx.to(buffer.device))
            reordered.append((K, V))
        else:
            reordered.append(
                (K.index_select(0, beam_idx.to(K.device)), V.index_select(0, beam_idx.to(V.device)))
            )
    return reordered


def fix_prepare_inputs_for_generation(module):
    if hasattr(module, "prepare_inputs_for_generation"):
        module.prepare_inputs_for_generation = _fast_prepare_inputs_for_generation
    module._reorder_cache = _fast_reorder_cache


torch_matmul = torch.matmul


def _gqa_decode_scores(Qn, Kn, out):
    """Q @ K^T for one decode token without repeating K per query head. Q (bsz, n_heads, 1, hd)
    is viewed as (bsz, n_kv_heads, n_groups, hd) so each KV head is read in place; the scores
    land in out's (bsz, n_heads, 1, cached_len) layout."""
    bsz, n_heads, _, head_dim = Qn.shape
    _, n_kv_heads, cached_len, _ = Kn.shape
    n_groups = n_heads // n_kv_heads
    Qg = Qn.view(bsz, n_kv_heads, n_groups, head_dim)
    out_g = out.view(bsz, n_kv_heads, n_groups, cached_len)
    if torch.compiler.is_compiling():
        # Dynamo graph-breaks on out=; autocast stays off since fp16 over bf16 Q/K overflows.
        with torch.autocast(Qn.device.type, enabled = False):
            out_g.copy_(torch_matmul(Qg, Kn.transpose(2, 3)))
    else:
        torch_matmul(Qg, Kn.transpose(2, 3), out = out_g)
    return out


def _gqa_decode_values(A, Vn, out):
    """softmax(QK^T) @ V for one decode token, grouped like _gqa_decode_scores; writes out.
    cuBLAS drops to a slow kernel when the reduction over the cache is not a multiple of 8, so
    the aligned prefix is one bmm and the last few positions are accumulated on top."""
    bsz, n_heads, _, cached_len = A.shape
    _, n_kv_heads, _, head_dim = Vn.shape
    n_groups = n_heads // n_kv_heads
    A = A.view(bsz * n_kv_heads, n_groups, cached_len)
    V = Vn.reshape(bsz * n_kv_heads, cached_len, head_dim)
    O = out.view(bsz * n_kv_heads, n_groups, head_dim)
    aligned = cached_len - cached_len % 8
    if torch.compiler.is_compiling():
        # Autocast off for the same reason as _gqa_decode_scores: match the eager out= dtype.
        with torch.autocast(A.device.type, enabled = False):
            O.copy_(torch.bmm(A, V))
    elif aligned == 0 or aligned == cached_len:
        torch.bmm(A, V, out = O)
    else:
        torch.bmm(A[:, :, :aligned], V[:, :aligned], out = O)
        O.baddbmm_(A[:, :, aligned:], V[:, aligned:])
    return out


# Batched decode (bsz > 1) also reads the KV heads in place (the bsz == 1 route) once the batch's KV
# cache is large enough to beat SDPA on this card. UNSLOTH_GROUPED_DECODE: "auto" (default) = the
# measured per-card crossover below, "1" = every batch, "0" = batch 1 only (the old behaviour).
GROUPED_DECODE = os.environ.get("UNSLOTH_GROUPED_DECODE", "auto")
# Grouped-route decode calls, counted in eager only; a captured CUDA graph counts once.
GROUPED_DECODE_CALLS = [0]
# Per card: the smallest bsz * cached_len that takes the grouped route in place of (SDPA GQA without
# a mask, SDPA GQA with a padding mask, K / V expanded per query head); None = never. Measured end to
# end (HF generate, LoRA attached, CUDA-graph decode) on Qwen3-0.6B / Qwen3-4B / Llama-3.2-1B, batch
# 2-16, prompts 128-2048: below these some model ran slower. Other cards keep SDPA. Unmasked SDPA GQA
# (equal-length rows, e.g. one GRPO prompt per batch) is faster than the grouped route on L4 / A100;
# on an A100 short caches lose too (the grouped route's extra launches are not hidden). On a T4 grouped
# won every cell measured (unmasked by 1.1x - 4x), so it starts at the smallest cache measured.
_GROUPED_DECODE_MIN_TOKENS = {
    "T4": (256, 256, 256),
    "L4": (None, 2048, 1024),
    "A100": (None, 16384, 8192),
}
_grouped_decode_rules = {}


def _grouped_decode_rule(device):
    rule = _grouped_decode_rules.get(device)
    if rule is None:
        rule = (None, None, None)
        try:
            if device.type == "cuda" and torch.version.hip is None:
                name = torch.cuda.get_device_name(device)
                for key, value in _GROUPED_DECODE_MIN_TOKENS.items():
                    # Whole words: "L4" must not match an L40S.
                    if re.search(rf"\b{key}\b", name):
                        rule = value
                        break
        except Exception:
            pass
        _grouped_decode_rules[device] = rule
    return rule


def _grouped_decode_batched(bsz, cached_len, expand, masked, device):
    """Whether a bsz > 1 one-token decode step takes the in-place grouped route instead of the route
    it would take: K / V expanded per query head (expand: no SDPA GQA, or Qwen3's batched mask), else
    SDPA GQA with or without a padding mask."""
    mode = GROUPED_DECODE
    if mode == "0":
        return False
    if mode != "1":
        threshold = _grouped_decode_rule(device)[2 if expand else int(masked)]
        if threshold is None or bsz * cached_len < threshold:
            return False
    # Count only in eager: a traced += on a module-level int is a Dynamo guard that recompiles.
    if not torch.compiler.is_compiling():
        GROUPED_DECODE_CALLS[0] += 1
    return True


class _LazyDeviceScratch(list):
    __slots__ = ("_make", "_layers")

    def __init__(self, device_count, make, layers):
        super().__init__((None,) * device_count)
        self._make = make
        self._layers = layers

    def __getitem__(self, index):
        buffer = list.__getitem__(self, index)
        if buffer is None:
            on_host = per_layer_device(self._layers[0])[0].type == "cpu"
            buffer = self._make(torch.device("cpu" if on_host else DEVICE_TYPE_TORCH, index))
            list.__setitem__(self, index, buffer)
        return buffer


def LlamaAttention_fast_forward_inference(
    self,
    hidden_states: torch.Tensor,
    past_key_value: Optional[Tuple[torch.Tensor]],
    position_ids,
    do_prefill = False,
    attention_mask = None,
    rotary_seq_len = None,
):
    """
    https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py#L406
    Fast inference using KV cache.
    QK^T can be computed in 4 chunks

    [Q, q] @ [K, k].T where q, k are the new tokens.
    [QK^T, Qk^T]
    [qK^T, qk^T]

    Since the attention mask wipes Qk^T, we just get
    [QK^T,    0]
    [qK^T, qk^T]

    Since softmax is row-wise, we get
    softmax([QK^T,    0])
    softmax([qK^T, qk^T])

    We then multiply by   [V]
                          [v]
    softmax([QK^T,    0]) [softmax(QK^T)V] *
    softmax([qK^T, qk^T]) [softmax([qK^T, qk^T]) @ [V, v]]

    But notice * [softmax(QK^T)V] is just the last attention.
    We just need to compute the last final row.

    This means we can pass in a row of Q, but we need to
    remember K and V, which are called the KV cache.
    """
    Xn = hidden_states
    bsz, _, hd = hidden_states.size()
    K1, V1 = past_key_value
    dtype = Xn.dtype

    n_heads = self.config.num_attention_heads
    n_groups = self.num_key_value_groups
    n_kv_heads = self.config.num_key_value_heads
    head_dim = self.head_dim

    hidden_size = self.config.hidden_size
    attention_size = n_heads * head_dim
    # Graph mode (a captured decode step): no host lengths, the cache slot is on the device.
    static = _decode_graphs.static()
    seq_len = K1.shape[-2]
    kv_seq_len = seq_len + 1

    device = hidden_states.device
    if do_prefill:
        _decode_graphs.alloc_decode_buffers(
            self, K1, V1, bsz, n_heads, n_kv_heads, head_dim, hidden_size, dtype, device,
            KV_CACHE_INCREMENT,
        )  # fmt: skip
    elif static is None and kv_seq_len >= self.paged_attention.shape[0]:
        _decode_graphs.resize_decode_buffers(
            self, KV_CACHE_INCREMENT, bsz, n_heads, n_kv_heads, head_dim
        )

    Qn = fast_linear_forward(self.q_proj, Xn, out = self.temp_QA[0])
    # K / V land straight in this step's cache slot (contiguous [bsz, n_kv_heads, head_dim]) and K
    # is rotated there in place; graph mode writes scratch, copied into the slot after RoPE.
    if static is None:
        K_slot = self.paged_attention_K[seq_len].view(bsz, 1, n_kv_heads * head_dim)
        V_slot = self.paged_attention_V[seq_len].view(bsz, 1, n_kv_heads * head_dim)
    else:
        K_slot, V_slot = self.temp_KV[0], self.temp_KV[1]
    Kn = fast_linear_forward(self.k_proj, Xn, out = K_slot)
    if Kn.data_ptr() != K_slot.data_ptr():
        Kn = K_slot.copy_(Kn)
    Vn = fast_linear_forward(self.v_proj, Xn, out = V_slot)
    if Vn.data_ptr() != V_slot.data_ptr():
        Vn = V_slot.copy_(Vn)
    Qn = Qn.view(bsz, 1, n_heads, head_dim).transpose(1, 2)
    Kn = Kn.view(bsz, 1, n_kv_heads, head_dim).transpose(1, 2)
    Vn = Vn.view(bsz, 1, n_kv_heads, head_dim).transpose(1, 2)

    # Must be done 2 steps before hitting full on a short KV cache, or it errors.
    if position_ids.dim() == 1:
        position_ids = position_ids[:, None]
    # Transformers 5.x accumulates position_ids as [batch, full_seq_len] across decode steps, so keep only the last position.
    if position_ids.shape[-1] > 1:
        position_ids = position_ids[:, -1:]
    position_ids = position_ids.to(Qn.device)

    if rotary_seq_len is None:
        rotary_seq_len = max(kv_seq_len, int(position_ids.max().item()) + 1)
    self.rotary_emb.extend_rope_embedding(Vn, rotary_seq_len + 1)  # +1 slack
    cos, sin = self.rotary_emb.get_cached(rotary_seq_len, Qn.device.index)

    # One in-place launch for both rotations; False (nothing written) where it does not apply.
    if not decode_rope_inplace(Qn, Kn, cos, sin, position_ids):
        cos = cos[position_ids].unsqueeze(1).to(device = Qn.device, dtype = Qn.dtype)
        sin = sin[position_ids].unsqueeze(1).to(device = Qn.device, dtype = Qn.dtype)

        h = self.half_head_dim

        RH_Q = self.RH_Q
        RH_Q[:, :, :, :h] = Qn[:, :, :, h:]
        RH_Q[:, :, :, h:] = Qn[:, :, :, :h]
        RH_Q[:, :, :, :h].neg_()
        Qn *= cos
        Qn.addcmul_(RH_Q, sin)

        RH_K = RH_Q[:, :n_kv_heads, :, :]
        RH_K[:, :, :, :h] = Kn[:, :, :, h:]
        RH_K[:, :, :, h:] = Kn[:, :, :, :h]
        RH_K[:, :, :, :h].neg_()
        Kn *= cos
        Kn.addcmul_(RH_K, sin)

    if static is not None:
        # Captured step: the slot is on device and attention runs eagerly between two captured
        # segments over the true length; K/V scratch [2, bsz, 1, n_kv_heads * head_dim] and cache
        # rows [rows, 2, bsz, n_kv_heads, head_dim] are adjacent, so one index_copy_ writes both.
        self.paged_attention.index_copy_(
            0, static.slot, self.temp_KV.view(1, 2, bsz, n_kv_heads, head_dim)
        )
        if static.span is not None:
            A = _decode_attention_span(self, Qn, static, bsz, True)
        else:
            A = static.attention(
                lambda: _decode_attention_core(self, Qn, static.kv_len, static.mask, bsz, True)[0]
            )
        A = A.transpose(1, 2).reshape(bsz, 1, attention_size)
        return fast_linear_forward(self.o_proj, A, out = self.temp_O), (None, None)

    Kn = self.paged_attention_K[:kv_seq_len].permute(1, 2, 0, 3)
    Vn = self.paged_attention_V[:kv_seq_len].permute(1, 2, 0, 3)

    # Handle sliding windows, from transformers models/mistral/modeling_mistral.py#L193
    sliding_window = getattr(self.config, "sliding_window", None)
    if sliding_window is not None and kv_seq_len > sliding_window:
        start = kv_seq_len - sliding_window
        Knn = Kn[:, :, start:, :]
        Vnn = Vn[:, :, start:, :]
        if attention_mask is not None:
            attention_mask = attention_mask[..., start:]
    else:
        Knn, Vnn = Kn, Vn

    if attention_mask is not None and attention_mask.dim() == 2:
        attention_mask = attention_mask[:, None, None, :].to(torch.bool)
    elif (
        attention_mask is not None
        and attention_mask.dim() == 4
        and attention_mask.dtype != torch.bool
    ):
        # Decode is more stable with boolean keep masks than additive bf16 masks.
        attention_mask = attention_mask.eq(0)

    # Grouped query attention at bsz == 1 or past the card's crossover: KV heads read in place.
    _, _, cached_len, _ = Knn.shape
    grouped = bsz == 1 or (
        n_groups != 1
        and _grouped_decode_batched(
            bsz, cached_len, not SDPA_HAS_GQA, attention_mask is not None, Qn.device
        )
    )
    if not grouped and (not SDPA_HAS_GQA) and n_groups != 1:
        Knn = Knn[:, :, None, :, :].expand(bsz, n_kv_heads, n_groups, cached_len, head_dim)
        Vnn = Vnn[:, :, None, :, :].expand(bsz, n_kv_heads, n_groups, cached_len, head_dim)
        Knn = Knn.reshape(bsz, n_heads, cached_len, head_dim)
        Vnn = Vnn.reshape(bsz, n_heads, cached_len, head_dim)

    Q_len = Qn.shape[-2]
    K_len = Knn.shape[-2]
    if attention_mask is None and Q_len == K_len:
        is_causal = True
    else:
        is_causal = False
    if grouped:
        Qn *= self.scalar
        # (Q * scalar) @ K beats (Q @ K) * scalar for stopping overflows; see ggerganov/llama.cpp#7805.
        A = _gqa_decode_scores(Qn, Knn, self.attention[:, :, :, :cached_len])
        if attention_mask is not None:
            A.masked_fill_(~attention_mask, float("-inf"))
        A[:] = torch_nn_functional_softmax(A, dim = -1, dtype = torch.float32)
        A = _gqa_decode_values(A, Vnn, Qn)
    else:
        if SDPA_HAS_GQA:
            A = scaled_dot_product_attention(
                Qn,
                Knn,
                Vnn,
                attn_mask = attention_mask,
                is_causal = is_causal,
                enable_gqa = True,
            )
        else:
            A = scaled_dot_product_attention(
                Qn, Knn, Vnn, attn_mask = attention_mask, is_causal = is_causal
            )
    A = A.transpose(1, 2)
    A = A.reshape(bsz, 1, attention_size)
    A = fast_linear_forward(self.o_proj, A, out = self.temp_O)
    return A, (Kn, Vn)


def _decode_attention_core(self, Qn, kv_seq_len, attention_mask, bsz, sdpa_gqa_with_batch_mask):
    """softmax(Q K^T) V of one decode token over the first kv_seq_len cache rows; returns
    (A [bsz, n_heads, 1, head_dim], K, V). The captured step calls it between its graph segments.
    It is op for op the attention inlined in the Llama / Qwen3 decode functions (kept inline there
    so the eager step pays no extra call), so both compute bit for bit the same.
    sdpa_gqa_with_batch_mask=False (Qwen3) expands K / V instead of SDPA GQA for a masked batch."""
    n_heads = self.__dict__.get("_unsloth_tp_heads", self.config.num_attention_heads)
    n_groups = self.num_key_value_groups
    n_kv_heads = self.__dict__.get("_unsloth_tp_kv_heads", self.config.num_key_value_heads)
    head_dim = self.head_dim
    Kn = self.paged_attention_K[:kv_seq_len].permute(1, 2, 0, 3)
    Vn = self.paged_attention_V[:kv_seq_len].permute(1, 2, 0, 3)

    # Handle sliding windows, from transformers models/mistral/modeling_mistral.py#L193
    sliding_window = getattr(self.config, "sliding_window", None)
    if sliding_window is not None and kv_seq_len > sliding_window:
        start = kv_seq_len - sliding_window
        Knn = Kn[:, :, start:, :]
        Vnn = Vn[:, :, start:, :]
        if attention_mask is not None:
            attention_mask = attention_mask[..., start:]
    else:
        Knn, Vnn = Kn, Vn

    if attention_mask is not None and attention_mask.dim() == 2:
        attention_mask = attention_mask[:, None, None, :].to(torch.bool)
    elif (
        attention_mask is not None
        and attention_mask.dim() == 4
        and attention_mask.dtype != torch.bool
    ):
        # Decode is more stable with boolean keep masks than additive bf16 masks.
        attention_mask = attention_mask.eq(0)

    use_sdpa_gqa = SDPA_HAS_GQA
    if (
        use_sdpa_gqa
        and not sdpa_gqa_with_batch_mask
        and isinstance(attention_mask, torch.Tensor)
        and attention_mask.dim() >= 3
        and attention_mask.shape[0] > 1
    ):
        # Avoid SDPA GQA drift for batched masked decode.
        use_sdpa_gqa = False

    # Grouped query attention at bsz == 1 or past the card's crossover: KV heads read in place.
    _, _, cached_len, _ = Knn.shape
    grouped = bsz == 1 or (
        n_groups != 1
        and _grouped_decode_batched(
            bsz, cached_len, not use_sdpa_gqa, attention_mask is not None, Qn.device
        )
    )
    if not grouped and (not use_sdpa_gqa) and n_groups != 1:
        Knn = Knn[:, :, None, :, :].expand(bsz, n_kv_heads, n_groups, cached_len, head_dim)
        Vnn = Vnn[:, :, None, :, :].expand(bsz, n_kv_heads, n_groups, cached_len, head_dim)
        Knn = Knn.reshape(bsz, n_heads, cached_len, head_dim)
        Vnn = Vnn.reshape(bsz, n_heads, cached_len, head_dim)

    Q_len = Qn.shape[-2]
    K_len = Knn.shape[-2]
    if attention_mask is None and Q_len == K_len:
        is_causal = True
    else:
        is_causal = False
    if grouped:
        Qn *= self.scalar
        # (Q * scalar) @ K beats (Q @ K) * scalar for stopping overflows; see ggerganov/llama.cpp#7805.
        A = _gqa_decode_scores(Qn, Knn, self.attention[:, :, :, :cached_len])
        if attention_mask is not None:
            A.masked_fill_(~attention_mask, float("-inf"))
        A[:] = torch_nn_functional_softmax(A, dim = -1, dtype = torch.float32)
        A = _gqa_decode_values(A, Vnn, Qn)
    else:
        if use_sdpa_gqa:
            A = scaled_dot_product_attention(
                Qn,
                Knn,
                Vnn,
                attn_mask = attention_mask,
                is_causal = is_causal,
                enable_gqa = True,
            )
        else:
            A = scaled_dot_product_attention(
                Qn, Knn, Vnn, attn_mask = attention_mask, is_causal = is_causal
            )
    return A, Kn, Vn


def _decode_attention_span(self, Qn, static, bsz, sdpa_gqa_with_batch_mask):
    """softmax(Q K^T) V of one decode token inside a whole-step graph: over the first static.span
    cache rows, rows past the true length masked by the device-side static.keep. The same ops as
    _decode_attention_core on a longer (masked) row, so only the reduction order differs."""
    if static.drop is None:
        # A padded batch: the kernel reads the length and the padding on the GPU, one graph for every length.
        from ..kernels.decode_attention import decode_attention
        return decode_attention(Qn, self.paged_attention, static.keep, static.slot, self.scalar)
    span = static.span
    keep = static.keep[..., :span]
    drop = static.drop[..., :span]
    n_heads = self.__dict__.get("_unsloth_tp_heads", self.config.num_attention_heads)
    n_groups = self.num_key_value_groups
    n_kv_heads = self.__dict__.get("_unsloth_tp_kv_heads", self.config.num_key_value_heads)
    head_dim = self.head_dim
    Knn = self.paged_attention_K[:span].permute(1, 2, 0, 3)
    Vnn = self.paged_attention_V[:span].permute(1, 2, 0, 3)
    # The mask is always batched here: as the eager core, Qwen3 expands K / V instead of SDPA GQA.
    expand = not (SDPA_HAS_GQA and sdpa_gqa_with_batch_mask)
    if bsz == 1 or (n_groups != 1 and _grouped_decode_batched(bsz, span, expand, True, Qn.device)):
        Qn *= self.scalar
        A = _gqa_decode_scores(Qn, Knn, self.attention[:, :, :, :span])
        A.masked_fill_(drop, float("-inf"))
        A[:] = torch_nn_functional_softmax(A, dim = -1, dtype = torch.float32)
        return _gqa_decode_values(A, Vnn, Qn)
    if not expand:
        return scaled_dot_product_attention(Qn, Knn, Vnn, attn_mask = keep, enable_gqa = True)
    if n_groups != 1:
        Knn = Knn[:, :, None, :, :].expand(bsz, n_kv_heads, n_groups, span, head_dim)
        Vnn = Vnn[:, :, None, :, :].expand(bsz, n_kv_heads, n_groups, span, head_dim)
        Knn = Knn.reshape(bsz, n_heads, span, head_dim)
        Vnn = Vnn.reshape(bsz, n_heads, span, head_dim)
    return scaled_dot_product_attention(Qn, Knn, Vnn, attn_mask = keep)


_decode_graphs.register_attention(LlamaAttention_fast_forward_inference)

torch_nn_functional_silu = torch.nn.functional.silu


def fast_swiglu_inference(
    self,
    X,
    temp_gate = None,
    temp_up = None,
    gate_multiplier = None,
    down_multiplier = None,
):
    bsz, _, hd = X.shape

    gate = fast_linear_forward(self.gate_proj, X, out = temp_gate)

    if gate_multiplier is not None:
        gate *= gate_multiplier

    up = fast_linear_forward(self.up_proj, X, out = temp_up)

    gate = torch_nn_functional_silu(gate, inplace = True)
    gate *= up

    # up holds the result only when intermediate_size >= hidden_size (width-pruned MLPs are narrower).
    down = fast_linear_forward(
        self.down_proj, gate, out = up[:, :, :hd] if up.shape[-1] >= hd else None
    )

    if down_multiplier is not None:
        down *= down_multiplier

    return down


torch_square = torch.square
torch_mean = torch.mean


def fast_rms_layernorm_inference(
    self,
    X,
    XX = None,
    XX2 = None,
    variance = None,
):
    old_dtype = X.dtype
    if XX is None:
        XX = X.to(torch.float32)
        variance = XX.square().mean(-1, keepdim = True)
    else:
        XX.copy_(X)
        torch_mean(torch_square(XX, out = XX2), -1, keepdim = True, out = variance)
    variance += self.variance_epsilon
    XX *= variance.rsqrt_()

    if XX is None:
        X = XX.to(old_dtype)
    else:
        X.copy_(XX)

    X *= self.weight
    return X


def add_rms_layernorm_inference(
    self,
    X,
    residual,
    XX = None,
    XX2 = None,
    variance = None,
    add = True,
):
    # Decode stream step: residual = X + residual (X's dtype), returns self(residual) in X.
    if fast_add_rms_layernorm_inference_ok(X, residual, self.weight):
        return fast_add_rms_layernorm_inference(
            X, residual, self.weight, self.variance_epsilon, add = add
        )
    if add:
        X += residual
    residual.copy_(X)
    return fast_rms_layernorm_inference(self, X, XX = XX, XX2 = XX2, variance = variance)


def fast_rms_layernorm_inference_gemma(
    self,
    X,
    out_weight = None,
):
    # copy: for a float32 X, .to() returns X itself, and the decode loops keep X as the residual.
    XX = X.to(torch.float32, copy = True)
    variance = XX.square().mean(-1, keepdim = True)
    variance += self.variance_epsilon
    XX *= variance.rsqrt_()

    if out_weight is None:
        out_weight = self.weight.to(torch.float32) + 1.0
    else:
        out_weight[:] = self.weight
        out_weight += 1.0

    XX *= out_weight
    return XX.to(X.dtype)


# Normal layernorm with mean removal.
@torch.compile(fullgraph = False, dynamic = True, options = torch_compile_options)
def fast_layernorm_compiled(layernorm, X):
    old_dtype = X.dtype
    X = X.float()
    mean = X.mean(-1, keepdim = True)
    Xbar = X - mean
    X = (
        Xbar
        * torch.rsqrt(Xbar.square().mean(-1, keepdim = True) + layernorm.variance_epsilon)
        * layernorm.weight.float()
    )
    return X.to(old_dtype)


# Ported from transformers models/llama/modeling_llama.py#L320
@applies_prefix_seg_info
@context_parallel_attention(rl = True)
def LlamaAttention_fast_forward(
    self,
    hidden_states: torch.Tensor,
    causal_mask: Optional[BlockDiagonalCausalMask] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Tuple[torch.Tensor]] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    padding_mask: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    *args,
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    if hasattr(self, "paged_attention"):
        del self.paged_attention_K
        del self.paged_attention_V
        del self.paged_attention
        del self.temp_QA
        del self.temp_KV
        del self.RH_Q
        del self.attention
    bsz, q_len, _ = hidden_states.size()

    n_heads = self.__dict__.get("_unsloth_tp_heads", self.config.num_attention_heads)
    n_groups = self.num_key_value_groups
    n_kv_heads = self.__dict__.get("_unsloth_tp_kv_heads", self.config.num_key_value_heads)
    head_dim = self.head_dim
    assert n_kv_heads * n_groups == n_heads

    Q, K, V = getattr(self, "apply_qkv", original_apply_qkv)(self, hidden_states)
    Q = Q.view(bsz, q_len, n_heads, head_dim).transpose(1, 2)
    K = K.view(bsz, q_len, n_kv_heads, head_dim).transpose(1, 2)
    V = V.view(bsz, q_len, n_kv_heads, head_dim).transpose(1, 2)
    seq_info = get_packed_info_from_kwargs(kwargs, Q.device)

    kv_seq_len = K.shape[-2]
    if past_key_value is not None:
        kv_seq_len += past_key_value[0].shape[-2]

    cp_manager = get_cp_manager()
    rope_seq_len = kv_seq_len * cp_manager.size if cp_manager is not None else kv_seq_len

    if position_embeddings and rope_seq_len <= position_embeddings[0].shape[0]:
        cos, sin = position_embeddings
    else:
        rotary_emb = self.rotary_emb
        rotary_emb.extend_rope_embedding(V, seq_len = rope_seq_len)
        cos, sin = rotary_emb.get_cached(rope_seq_len, Q.device.index)
        cos = cos.to(device = Q.device, dtype = Q.dtype)
        sin = sin.to(device = Q.device, dtype = Q.dtype)

    rope_position_ids = position_ids
    if rope_position_ids is None and seq_info is not None:
        rope_position_ids = kwargs.get("position_ids")

    Q, K = fast_rope_embedding(Q, K, cos, sin, rope_position_ids)

    if past_key_value is not None:
        K = torch.cat([past_key_value[0], K], dim = 2)
        V = torch.cat([past_key_value[1], V], dim = 2)
    # Incoming cache; past_key_value is reassigned below (eval keeps use_cache on).
    had_cache = past_key_value is not None
    past_key_value = (K, V) if use_cache else None

    use_varlen = seq_info is not None and not had_cache
    backend = (
        SDPA if attention_mask is not None or Q.is_cpu else select_attention_backend(use_varlen)
    )

    # Should dropout be hardcoded to 0.0?
    config = AttentionConfig(
        backend = backend,
        n_kv_heads = n_kv_heads,
        n_groups = n_groups,
        flash_dense_kwargs = {"causal": True},
        flash_varlen_kwargs = {"dropout_p": 0.0, "causal": True},
    )
    # PrefixGrouper seg table rides in kwargs; None is the default path, and KV cache or padding mask misuse raises
    _pg_seg = resolve_prefix_seg_info(kwargs, past_key_value, attention_mask)
    context = AttentionContext(
        bsz = bsz,
        q_len = q_len,
        kv_seq_len = kv_seq_len,
        n_heads = n_heads,
        head_dim = head_dim,
        requires_grad = hidden_states.requires_grad,
        seq_info = seq_info,
        training = self.training,
        attention_mask = attention_mask,
        causal_mask = causal_mask,
        prefix_seg_info = _pg_seg,
    )

    A = run_attention(config = config, context = context, Q = Q, K = K, V = V)
    attn_output = A.reshape(bsz, q_len, n_heads * head_dim)
    attn_output = getattr(self, "apply_o", original_apply_o)(self, attn_output)
    attn_weights = None
    return attn_output, attn_weights, past_key_value


# Ported from transformers models/llama/modeling_llama.py#L590
def LlamaDecoderLayer_fast_forward(
    self,
    hidden_states: torch.Tensor,
    causal_mask = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Tuple[torch.Tensor]] = None,
    output_attentions: Optional[bool] = False,
    use_cache: Optional[bool] = False,
    padding_mask: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    *args,
    _unsloth_skip_down = False,
    **kwargs,
) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
    """
    Args:
        hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
        attention_mask (`torch.FloatTensor`, *optional*): attention mask of size
            `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
        output_attentions (`bool`, *optional*):
            Whether or not to return the attentions tensors of all attention layers. See `attentions` under
            returned tensors for more detail.
        use_cache (`bool`, *optional*):
            If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
            (see `past_key_values`).
        past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states
    """
    if use_cache and hasattr(self, "_flag_for_generation"):
        residual = hidden_states
        hidden_states = fast_rms_layernorm_inference(self.input_layernorm, hidden_states)
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states = hidden_states,
            causal_mask = causal_mask,
            attention_mask = attention_mask,
            position_ids = position_ids,
            past_key_value = past_key_value,
            output_attentions = output_attentions,
            use_cache = use_cache,
            padding_mask = padding_mask,
            position_embeddings = position_embeddings,
            **kwargs,
        )
        hidden_states += residual

        residual = hidden_states
        hidden_states = fast_rms_layernorm_inference(self.post_attention_layernorm, hidden_states)
        hidden_states = fast_swiglu_inference(self.mlp, hidden_states)
        hidden_states += residual
    else:
        residual = hidden_states
        hidden_states = fast_rms_layernorm(
            self.input_layernorm, hidden_states, save_output = True, reuse_grad = True
        )
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states = hidden_states,
            causal_mask = causal_mask,
            attention_mask = attention_mask,
            position_ids = position_ids,
            past_key_value = past_key_value,
            output_attentions = output_attentions,
            use_cache = use_cache,
            padding_mask = padding_mask,
            position_embeddings = position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = fast_rms_layernorm(
            self.post_attention_layernorm, hidden_states, save_output = True, reuse_grad = True
        )
        # residual + mlp(x) is this layer's output, so a checkpoint replay of it can skip the down projection.
        # A compiled block replay of exactly this layer passes _unsloth_skip_down (block_skip_down_eligible).
        if _unsloth_skip_down:
            hidden_states = self.mlp(hidden_states, _unsloth_skip_down = True)
        else:
            armed = arm_mlp_output_unread(self, self.mlp)
            try:
                hidden_states = self.mlp(hidden_states)
            finally:
                if armed:
                    disarm_mlp_output_unread()
        hidden_states = residual + hidden_states

    outputs = (hidden_states,)
    if output_attentions:
        outputs += (self_attn_weights,)
    if use_cache:
        outputs += (present_key_value,)
    return outputs


# Its training MLP output only feeds residual + mlp(x): block compile may skip the down projection in a replay.
LlamaDecoderLayer_fast_forward._unsloth_mlp_output_unread = True


# See unslothai/unsloth#404 (comment 2323473452).
__DTYPE_MAP = {
    "float32": torch.float32,
    torch.float32: torch.float32,
    "float16": torch.float16,
    torch.float16: torch.float16,
    "bfloat16": torch.bfloat16,
    torch.bfloat16: torch.bfloat16,
}


def _has_padding_before_tokens(attention_mask):
    # Drop the mask only if no pad precedes a real token: else causal attention attends pads (#3705).
    if attention_mask.dim() != 2 or attention_mask.shape[-1] < 2:
        return False
    real = attention_mask != 0
    return bool((real[:, 1:] & ~real[:, :-1]).any())


def _pad_queries_attend_self(mask_4d, mask_2d):
    # A fully masked pad query is unmasked to every key (transformers' _unmask_unattended, and the SDPA
    # dispatch), so the label it predicts (the first real token, kept by DataCollatorForSeq2Seq) would
    # see later tokens. In training, pad queries attend only themselves: causal and never fully masked.
    if mask_4d is None or mask_4d.dim() != 4 or mask_2d.dim() != 2:
        return mask_4d
    q_len = mask_2d.shape[-1]
    if mask_4d.shape[-2] != q_len or mask_4d.shape[-1] != q_len:
        return mask_4d
    pad_q = (mask_2d == 0)[:, None, :, None]
    diag = torch.eye(q_len, dtype = torch.bool, device = mask_4d.device)
    # One [B, 1, T, T] result; the per-query choice broadcasts a [T, T] row set, never a batch-sized one.
    if mask_4d.dtype == torch.bool:
        return torch.where(pad_q, diag, mask_4d)
    blocked = torch.finfo(mask_4d.dtype).min
    self_only = torch.zeros(q_len, q_len, dtype = mask_4d.dtype, device = mask_4d.device)
    self_only.masked_fill_(~diag, blocked)
    return torch.where(pad_q, self_only, mask_4d)


class Gemma2AttentionMaskConverter(AttentionMaskConverter):
    """Gemma2's window counts the current key as well as the preceding keys."""

    @staticmethod
    def _make_causal_mask(
        input_ids_shape,
        dtype,
        device,
        past_key_values_length = 0,
        sliding_window = None,
    ):
        # The legacy converter counts preceding keys; its static helper also accepts zero for a one-key window.
        return AttentionMaskConverter._make_causal_mask(
            input_ids_shape,
            dtype,
            device,
            past_key_values_length = past_key_values_length,
            sliding_window = sliding_window - 1 if sliding_window is not None else None,
        )


def _scale_inputs_embeds(inputs_embeds, factor, from_caller):
    # A caller's or non-leaf tensor may carry a trainable graph: keep it, never write into it.
    if from_caller or not inputs_embeds.is_leaf:
        return inputs_embeds * factor
    # Our own leaf has nothing upstream; detaching lets backward free it instead of holding it.
    return (inputs_embeds.detach() * factor).requires_grad_(inputs_embeds.requires_grad)


def _split_layer_rope_tables(model, device, position_embeddings, rope_len, rows):
    """Per-layer cos / sin under device_map, or None on one card: each layer reads its own card's
    (bit-identical) table instead of accelerate copying the first card's on every call."""
    layers = model.layers
    if len(layers) < 2 or getattr(layers, "_unsloth_block_swap", None) is not None:
        return None

    def device_of(layer):
        # A layer with no published device would be answered with cuda:0, the wrong card for every rank but the first.
        if (
            "_per_layer_device" not in layer.__dict__
            and "_per_layer_device_index" not in layer.__dict__
        ):
            return device
        return per_layer_device(layer)[0]

    try:
        if device_of(layers[0]) == device and device_of(layers[-1]) == device:
            return None
        devices = [device_of(layer) for layer in layers]
    except Exception:
        return None
    tables = {device: position_embeddings}
    out = []
    for layer_device in devices:
        if layer_device not in tables:
            if layer_device.type != device.type or layer_device.index is None:
                tables[layer_device] = position_embeddings
            else:
                # get_cached's fast path checks only rope_len: catch up with a grown first card.
                ensure = getattr(model.rotary_emb, "_ensure_rope_cache", None)
                if ensure is not None:
                    ensure(layer_device.index)
                cos_sin = model.rotary_emb.get_cached(rope_len, layer_device.index)
                if rope_len < rows and cos_sin[0].shape[0] < rows:
                    cos_sin = tuple(
                        torch.nn.functional.pad(x, (0, 0, 0, rows - x.shape[0])) for x in cos_sin
                    )
                tables[layer_device] = cos_sin
        out.append(tables[layer_device])
    return out


# Ported from transformers models/llama/modeling_llama.py#L825
def LlamaModel_fast_forward(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    causal_mask: Optional[BlockDiagonalCausalMask] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[List[torch.FloatTensor]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    *args,
    **kwargs,
) -> Union[Tuple, BaseModelOutputWithPast]:
    output_attentions = (
        output_attentions if output_attentions is not None else self.config.output_attentions
    )
    assert output_attentions is False
    output_hidden_states = (
        output_hidden_states
        if output_hidden_states is not None
        else self.config.output_hidden_states
    )
    use_cache = use_cache if use_cache is not None else self.config.use_cache

    return_dict = return_dict if return_dict is not None else config_return_dict(self.config)

    if input_ids is not None and inputs_embeds is not None:
        raise ValueError(
            "Unsloth: You cannot specify both decoder_input_ids and decoder_inputs_embeds at the same time"
        )
    elif input_ids is not None:
        batch_size, seq_length = input_ids.shape
    elif inputs_embeds is not None:
        batch_size, seq_length, _ = inputs_embeds.shape
    else:
        raise ValueError(
            "Unsloth: You have to specify either decoder_input_ids or decoder_inputs_embeds"
        )

    seq_length_with_past = seq_length

    # TRL padding-free DPO sends reset position_ids only: infer lengths before the overlength cut.
    if (
        kwargs.get("packed_seq_lengths") is None
        and batch_size == 1
        and attention_mask is None
        and past_key_values is None
        and position_ids is not None
        # Context-parallel shards see shard-local positions; boundaries from them are wrong.
        and get_cp_manager() is None
    ):
        seq_info = get_packed_info_from_kwargs(kwargs, position_ids.device, position_ids)
        if seq_info is not None:
            kwargs["packed_seq_lengths"] = seq_info[0]

    # Fix out of bounds tokenization unless we were given packed metadata
    allow_overlength = (
        getattr(self, "_unsloth_allow_packed_overlength", False)
        or ("packed_seq_lengths" in kwargs)
        or ("prefix_seg_info" in kwargs and kwargs["prefix_seg_info"] is not None)
    )
    if hasattr(self, "max_seq_length") and not allow_overlength:
        if seq_length > self.max_seq_length:
            shape = input_ids.shape if input_ids is not None else inputs_embeds.shape
            logger.warning_once(
                f"Unsloth: Input IDs of shape {shape} with length {seq_length} > the model's max sequence length of {self.max_seq_length}.\n"
                "We shall truncate it ourselves. It's imperative if you correct this issue first."
            )
        if input_ids is not None:
            input_ids = input_ids[:, : self.max_seq_length]
        elif inputs_embeds is not None:
            inputs_embeds = inputs_embeds[:, : self.max_seq_length, :]
        if attention_mask is not None and attention_mask.shape[-1] > self.max_seq_length:
            attention_mask = attention_mask[:, : self.max_seq_length]

    past_key_values_length = 0

    if past_key_values is not None:
        past_key_values_length = past_key_values[0][0].shape[2]
        seq_length_with_past = seq_length_with_past + past_key_values_length

    # KV cache position_ids are handled here already.
    if False:
        position_ids = torch.arange(
            past_key_values_length,
            seq_length + past_key_values_length,
            dtype = torch.int32,
            device = f"{DEVICE_TYPE_TORCH}:0",
        )
        position_ids = position_ids.unsqueeze(0).view(-1, seq_length)
    elif position_ids is not None:
        position_ids = position_ids.view(-1, seq_length).to(torch.int32)
    else:
        position_ids = None

    if position_ids is not None:
        if position_ids.shape[0] != batch_size:
            position_ids = position_ids.repeat((batch_size, 1))

    embeds_from_caller = inputs_embeds is not None
    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    inputs_embeds = inputs_embeds.to(_get_dtype(dtype_from_config(self.config)))

    # Match Gemma exactly by casting the normalizer: 3072**0.5 is 55.5 in bf16 vs 55.4256 in fp32.
    IS_GEMMA = self.config.model_type.startswith("gemma")
    IS_GEMMA2 = self.config.model_type.startswith("gemma2")
    IS_COHERE = self.config.model_type.startswith("cohere")
    IS_GRANITE = self.config.model_type.startswith("granite")
    IS_FALCON_H1 = self.config.model_type.startswith("falcon_h1")

    train_embed_tokens = self.embed_tokens.weight.requires_grad

    if IS_GEMMA and not embedding_applies_scale(self.embed_tokens):
        normalizer = torch.tensor(math_sqrt(self.config.hidden_size), dtype = inputs_embeds.dtype)
        inputs_embeds = _scale_inputs_embeds(inputs_embeds, normalizer, embeds_from_caller)

    # Fix up the attention mask by setting elements to 0, specifically for DPO.
    if (
        getattr(self, "_has_no_labels", False) is True
        and (attention_mask is not None)
        and attention_mask.ndim == 2
        and (past_key_values is None)
        and (not train_embed_tokens)
        and self.training
    ):
        # Careful: for inference the attention_mask is size (1, kv_seq_len) while input_embeds is (1, 1, 4096).
        attention_mask = attention_mask[:, : self.max_seq_length]  # Must resize!
        # Cast so a float mask cannot promote bf16 embeddings to fp32.
        embeds_mask = attention_mask.unsqueeze(-1).to(inputs_embeds.dtype)
        inputs_embeds = _scale_inputs_embeds(inputs_embeds, embeds_mask, embeds_from_caller)

    if attention_mask is None:
        padding_mask = None
    elif (
        self.training
        and not getattr(self, "_unsloth_keep_padding_mask", False)
        and not _has_padding_before_tokens(attention_mask)
    ):
        attention_mask = None
        padding_mask = None
    else:
        padding_mask = None

        # Gemma2 builds its own masks below; a 4D sliding mask here would also window the global layers.
        if IS_GEMMA2:
            # No padding: keep the flash path, which windows each layer itself.
            if (
                HAS_FLASH_ATTENTION_SOFTCAPPING
                and not inputs_embeds.is_cpu
                and attention_mask.dim() == 2
                and bool(attention_mask.all())
            ):
                attention_mask = None
        else:
            sliding_window = getattr(self.config, "sliding_window", None)
            # transformers keeps k > q - sliding_window; the converter's window excludes the current key.
            band = sliding_window
            if isinstance(sliding_window, int) and sliding_window > 1:
                band = sliding_window - 1
            # Elide the mask against the real window, else a window - 1 long prompt builds a dense 4D mask.
            if band != sliding_window and AttentionMaskConverter._ignore_causal_mask_sdpa(
                attention_mask,
                inputs_embeds,
                past_key_values_length,
                sliding_window = sliding_window,
            ):
                attention_mask = None
            else:
                mask_2d = attention_mask
                attention_mask = _prepare_4d_causal_attention_mask_for_sdpa(
                    attention_mask,
                    (batch_size, seq_length),
                    inputs_embeds,
                    past_key_values_length,
                    sliding_window = band,
                )
                if self.training and past_key_values_length == 0:
                    attention_mask = _pad_queries_attend_self(attention_mask, mask_2d)
        # Must NOT convert to bool; that weirdly causes errors.

    hidden_states = inputs_embeds
    if IS_GRANITE or IS_FALCON_H1:  # granite has embedding multiplier
        hidden_states = self.config.embedding_multiplier * hidden_states

    if past_key_values is None and self.training:
        use_cache = False

    all_hidden_states = () if output_hidden_states else None
    all_self_attns = () if output_attentions else None
    next_decoder_cache = () if use_cache else None
    stage_prefill = (
        use_cache
        and past_key_values is None
        and not self.training
        and not torch.is_grad_enabled()
        and _decode_graphs.call_plan() == "graph"
        and _decode_graphs.graphable(self)
    )

    # Gradient checkpointing methods (ie sqrt).
    if hasattr(self, "_gradient_checkpointing_boundaries"):
        boundaries = self._gradient_checkpointing_boundaries
    else:
        boundaries = None

    gradient_checkpointing = False

    if self.gradient_checkpointing and self.training and not use_cache:
        gradient_checkpointing = True

    # Gemma2 has alternating SWA and global attn.
    use_static_mask = True
    dynamic_SWA_mask = None
    dynamic_GA_mask = None
    if IS_GEMMA2:
        # An unpadded prefill shares the static [n, n] masks instead of two [bsz, 1, q, q] copies.
        unpadded_prefill = (
            attention_mask is not None
            and past_key_values_length == 0
            and attention_mask.dim() == 2
            and bool(attention_mask.all())
        )
        if HAS_FLASH_ATTENTION_SOFTCAPPING and attention_mask is None and not inputs_embeds.is_cpu:
            self.SWA_mask = True
            self.GA_mask = False
        elif attention_mask is not None and not unpadded_prefill:
            # Unsloth needs a 2D mask converted to float, not bool (pytorch/pytorch#103749).

            if attention_mask.dim() == 2:
                # The SDPA helper returns None for an all-ones mask; the softcapping kernels need a tensor.
                key_value_length = past_key_values_length + seq_length
                dynamic_SWA_mask = Gemma2AttentionMaskConverter(
                    is_causal = True, sliding_window = self.config.sliding_window
                ).to_4d(attention_mask, seq_length, inputs_embeds.dtype, key_value_length)
                dynamic_GA_mask = AttentionMaskConverter(is_causal = True).to_4d(
                    attention_mask, seq_length, inputs_embeds.dtype, key_value_length
                )
                # Softcapping adds the mask: a fully masked pad row softmaxes over all keys.
                if self.training and past_key_values_length == 0:
                    dynamic_SWA_mask = _pad_queries_attend_self(dynamic_SWA_mask, attention_mask)
                    dynamic_GA_mask = _pad_queries_attend_self(dynamic_GA_mask, attention_mask)
            else:
                dynamic_SWA_mask = attention_mask
                dynamic_GA_mask = attention_mask
            use_static_mask = False

        elif not hasattr(self, "SWA_mask"):
            if HAS_FLEX_ATTENTION:
                self.SWA_mask = create_flex_attention_sliding_window_mask(
                    self.max_seq_length, self.config.sliding_window
                )
                self.GA_mask = create_flex_attention_causal_mask(self.max_seq_length)
            else:
                n = self.max_seq_length
                # On the embeddings' card: the current device is cuda:0 for a model placed on cuda:1.
                # masked_fill makes things slower.
                self.SWA_mask = (
                    Gemma2AttentionMaskConverter(
                        is_causal = True,
                        sliding_window = self.config.sliding_window,
                    )
                    .to_causal_4d(
                        1,
                        n,
                        n,
                        dtype = inputs_embeds.dtype,
                        device = inputs_embeds.device,
                    )
                    .squeeze(0)
                    .squeeze(0)
                )

                self.GA_mask = (
                    AttentionMaskConverter(
                        is_causal = True,
                    )
                    .to_causal_4d(
                        1,
                        n,
                        n,
                        dtype = inputs_embeds.dtype,
                        device = inputs_embeds.device,
                    )
                    .squeeze(0)
                    .squeeze(0)
                )
            pass

    if (
        IS_ATTENTION_REFACTOR
        and (hasattr(self, "rotary_emb") or not hasattr(self.layers[0].self_attn, "rotary_emb"))
    ) or IS_GRANITE:
        # position_embeddings is mandatory on main (huggingface/transformers#34858), and granite always
        # had the attention refactor, so it always takes this path.
        # max_position_embeddings still sets the cache size and dtype as before, but only the rows
        # this batch (or the declared max_seq_length) can index are built, on this device only.
        rope_len = max(seq_length_with_past, getattr(self, "max_seq_length", None) or 0)
        rope_rows = rope_len
        if position_ids is not None:
            # Explicit positions (offsets, generate, packing) can index any row below
            # max_position_embeddings; bounding them needs a host sync, so build them all as before.
            rope_rows = max(rope_rows, self.config.max_position_embeddings)
        self.rotary_emb.extend_rope_embedding(
            hidden_states,
            self.config.max_position_embeddings,
            materialize_len = rope_rows,
        )
        device_index = hidden_states.device.index
        rows = seq_length_with_past
        if isinstance(self.rotary_emb, LongRopeRotaryEmbedding):
            # transformers' longrope_frequency_update: max(position_ids) + 1 of the caller's sequence.
            bound = position_ids
            cp_manager = get_cp_manager()
            if cp_manager is not None:
                rows *= cp_manager.size
                bound = getattr(cp_manager, "position_bound", None)
            rope_len = rows if bound is None else int(bound.max()) + 1
        # rope_rows only sizes the build; LongRoPE picks its short or long factors from rope_len.
        position_embeddings = self.rotary_emb.get_cached(rope_len, device_index)
        if rope_len < rows and position_embeddings[0].shape[0] < rows:
            # Packed positions restart: pad so the layers' (CP-global) row check keeps the short table.
            position_embeddings = tuple(
                torch.nn.functional.pad(x, (0, 0, 0, rows - x.shape[0]))
                for x in position_embeddings
            )
    else:
        position_embeddings = None
    layer_rope_tables = (
        None
        if position_embeddings is None
        else _split_layer_rope_tables(
            self, hidden_states.device, position_embeddings, rope_len, rows
        )
    )

    for idx, decoder_layer in enumerate(self.layers):
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        past_key_value = past_key_values[idx] if past_key_values is not None else None
        layer_position_embeddings = (
            position_embeddings if layer_rope_tables is None else layer_rope_tables[idx]
        )

        mask = causal_mask
        if IS_GEMMA2:
            use_sliding_window = idx % 2 == 0
            if use_sliding_window:
                mask = self.SWA_mask if use_static_mask else dynamic_SWA_mask
            else:
                mask = self.GA_mask if use_static_mask else dynamic_GA_mask
            kwargs["use_sliding_window"] = use_sliding_window

        if gradient_checkpointing and not isinstance(decoder_layer, GradientCheckpointingLayer):
            # Bind this layer's values: the reentrant replay runs after the loop, when kwargs
            # (Gemma2 use_sliding_window) and past_key_value hold the last layer's.
            def create_custom_forward(
                module, past_key_value, layer_kwargs, layer_position_embeddings
            ):
                def custom_forward(*inputs):
                    return module(
                        *inputs,
                        past_key_value,
                        output_attentions,
                        padding_mask = padding_mask,
                        position_embeddings = layer_position_embeddings,
                        **layer_kwargs,
                    )

                custom_forward._unsloth_checkpoint_module = module
                return custom_forward

            layer_outputs = torch.utils.checkpoint.checkpoint(
                create_custom_forward(
                    decoder_layer, past_key_value, dict(kwargs), layer_position_embeddings
                ),
                hidden_states,
                mask,
                attention_mask,
                position_ids,
                use_reentrant = True,
                preserve_rng_state = False,
            )
            hidden_states = layer_outputs[0]

        else:
            layer_outputs = decoder_layer(
                hidden_states,
                causal_mask = mask,
                attention_mask = attention_mask,
                position_ids = position_ids,
                past_key_value = past_key_value,
                output_attentions = output_attentions,
                use_cache = use_cache,
                padding_mask = padding_mask,
                position_embeddings = layer_position_embeddings,
                **kwargs,
            )
            hidden_states = layer_outputs[0]

        if use_cache:
            kv = layer_outputs[2 if output_attentions else 1]
            if stage_prefill:
                kv = _decode_graphs._stage_prefill_kv(getattr(decoder_layer, "self_attn", None), kv)
            next_decoder_cache += (kv,)
        if output_attentions:
            all_self_attns += (layer_outputs[1],)
        del layer_outputs

    # The fused norms skip the norm's accelerate hook, so a split map's last layer and norm can sit on different cards.
    _final_norm = self.final_layernorm if IS_FALCON_H1 else self.norm
    _final_norm_weight = getattr(_final_norm, "weight", None)
    if (
        isinstance(_final_norm_weight, torch.Tensor)
        and _final_norm_weight.device != hidden_states.device
        and _final_norm_weight.device.type != "meta"
    ):
        hidden_states = hidden_states.to(_final_norm_weight.device)
    # The inference norms write in place, which breaks a later backward (#895).
    if use_cache and not hidden_states.requires_grad:
        if IS_FALCON_H1:
            hidden_states = fast_rms_layernorm_inference(self.final_layernorm, hidden_states)
        else:
            hidden_states = (
                fast_rms_layernorm_inference_gemma if IS_GEMMA else fast_rms_layernorm_inference
            )(self.norm, hidden_states)
    elif IS_COHERE:
        hidden_states = self.norm(hidden_states)
    else:
        # Only CausalLM lets the norm overwrite its grad; base-model callers need it intact.
        reuse_grad = getattr(self, "_unsloth_head_reads_final_norm", False)
        hidden_states = fast_rms_layernorm(
            self.final_layernorm if IS_FALCON_H1 else self.norm,
            hidden_states,
            gemma = IS_GEMMA,
            reuse_grad = reuse_grad,
        )

    if output_hidden_states:
        all_hidden_states += (hidden_states,)
    next_cache = next_decoder_cache if use_cache else None

    if not return_dict:
        return tuple(
            v
            for v in [hidden_states, next_cache, all_hidden_states, all_self_attns]
            if v is not None
        )
    return BaseModelOutputWithPast(
        last_hidden_state = hidden_states,
        past_key_values = next_cache,
        hidden_states = all_hidden_states,
        attentions = all_self_attns,
    )


# Ported from transformers models/llama/modeling_llama.py#L825
def _decode_step_mask(self, attention_mask, bsz, q_len, X, seq_len):
    """The decode step's attention mask: None, or a bool keep mask for every layer."""
    if attention_mask is None:
        return None
    attention_mask = _decode_graphs.step_sdpa_mask(
        attention_mask,
        (bsz, q_len),
        X,
        seq_len,
        sliding_window = getattr(self.config, "sliding_window", None),
    )
    # Pre-convert to bool once for all layers, avoiding a per-layer .eq(0).
    if attention_mask is not None and attention_mask.dtype != torch.bool:
        attention_mask = attention_mask.eq(0)
    return attention_mask


def _LlamaModel_fast_forward_inference(
    attention_fast_forward_inference = LlamaAttention_fast_forward_inference,
    mlp_fast_forward_inference = fast_swiglu_inference,
):
    # Makes attention and MLP customisable for models like qwen3/cohere.
    def LlamaModel_fast_forward_inference_custom(
        self,
        input_ids,
        past_key_values,
        position_ids,
        attention_mask = None,
        **kwargs,
    ):
        input_ids = input_ids[:, : self.max_seq_length]
        bsz, q_len = input_ids.shape
        hd = self.config.hidden_size
        mlp_size = self.config.intermediate_size

        static = _decode_graphs.static()
        dtype = _get_dtype(dtype_from_config(self.config))
        if static is not None and static.embeds is not None:
            # Copy: X is the step's scratch and must not alias static.embeds.
            X = static.embeds.to(dtype, copy = True)
        else:
            X = self.model.embed_tokens(input_ids).to(dtype)
        bsz, q_len, hd = X.shape
        assert q_len == 1
        # Not device 0: a cross-device copy per step cannot be graph captured.
        scratch_device = X.device
        residual = torch.empty((bsz, q_len, hd), dtype = torch.float32, device = scratch_device)
        _XX = torch.empty((2, bsz, q_len, hd), dtype = torch.float32, device = scratch_device)
        XX, XX2 = _XX[0], _XX[1]
        variance = torch.empty((bsz, q_len, 1), dtype = torch.float32, device = scratch_device)
        temp_mlp = torch.empty((2, bsz, 1, mlp_size), dtype = X.dtype, device = scratch_device)
        temp_gates = _LazyDeviceScratch(DEVICE_COUNT, temp_mlp[0].to, self.model.layers)
        temp_ups = _LazyDeviceScratch(DEVICE_COUNT, temp_mlp[1].to, self.model.layers)

        seq_len = past_key_values[0][0].shape[-2]
        kv_seq_len = seq_len + 1
        if static is not None:
            # Captured step: the runner builds this mask per step (_decode_step_mask), outside the graph.
            attention_mask = None
        elif attention_mask is not None:
            attention_mask = _decode_graphs.step_sdpa_mask(
                attention_mask,
                (bsz, q_len),
                X,
                seq_len,
                sliding_window = getattr(self.config, "sliding_window", None),
            )
            # Pre-convert to bool once for all layers, avoiding a per-layer .eq(0).
            if attention_mask is not None and attention_mask.dtype != torch.bool:
                attention_mask = attention_mask.eq(0)
        else:
            attention_mask = None

        # Compute rotary_seq_len once to avoid a per-layer GPU-CPU sync from .item().
        if static is not None:
            rotary_seq_len = static.rope_len
        else:
            rotary_seq_len = _decode_graphs.step_positions(position_ids)
            # LongRoPE picks factors from positions, as prefill does, not the (padded) KV length.
            if not isinstance(getattr(self.model, "rotary_emb", None), LongRopeRotaryEmbedding):
                rotary_seq_len = max(kv_seq_len, rotary_seq_len)

        next_decoder_cache = []
        block_swap = getattr(self.model.layers, "_unsloth_block_swap", None)
        if block_swap is not None and static is None:
            before_cache_growth(self, self.model.layers, block_swap, kv_seq_len, past_key_values)
        refresh_moved_layer_devices(self.model.layers, block_swap)

        for idx, decoder_layer in enumerate(self.model.layers):
            if block_swap is not None:
                block_swap.enter(idx)
            onloaded = onload_offloaded(decoder_layer)
            layer_device, device_index = per_layer_device(decoder_layer)
            X, residual, position_ids = move_to_device(layer_device, X, residual, position_ids)
            # self_attn is called directly, so no accelerate hook moves the mask to a split layer's device.
            if attention_mask is not None:
                attention_mask = move_to_device(layer_device, attention_mask)
            # From layer 1 on, X is the previous MLP's output, added here after the move.
            X = add_rms_layernorm_inference(
                decoder_layer.input_layernorm,
                X,
                residual,
                XX = XX,
                XX2 = XX2,
                variance = variance,
                add = idx > 0,
            )
            X, present_key_value = attention_fast_forward_inference(
                decoder_layer.self_attn,
                hidden_states = X,
                past_key_value = past_key_values[idx],
                position_ids = position_ids,
                attention_mask = attention_mask,
                do_prefill = not hasattr(decoder_layer.self_attn, "paged_attention"),
                rotary_seq_len = rotary_seq_len,
            )
            X = add_rms_layernorm_inference(
                decoder_layer.post_attention_layernorm,
                X,
                residual,
                XX = XX,
                XX2 = XX2,
                variance = variance,
            )
            X = mlp_fast_forward_inference(
                decoder_layer.mlp,
                X,
                temp_gate = temp_gates[device_index],
                temp_up = temp_ups[device_index],
            )
            release_offloaded(onloaded)
            if block_swap is not None:
                block_swap.leave(idx)

            next_decoder_cache.append(present_key_value)
        if self.model.norm is None:
            # A pipeline stage before the last (pp_driver): the residual stream goes on to the next stage.
            return BaseModelOutputWithPast(
                last_hidden_state = X.add_(residual), past_key_values = next_decoder_cache
            )
        # A split map can put the final norm on another card than the last layer.
        _norm_weight = getattr(self.model.norm, "weight", None)
        if isinstance(_norm_weight, torch.Tensor) and _norm_weight.device.type != "meta":
            X, residual = move_to_device(_norm_weight.device, X, residual)
        X = add_rms_layernorm_inference(
            self.model.norm,
            X,
            residual,
            XX = XX,
            XX2 = XX2,
            variance = variance,
            add = len(next_decoder_cache) > 0,
        )

        return BaseModelOutputWithPast(
            last_hidden_state = X,
            past_key_values = next_decoder_cache,
            hidden_states = [],
            attentions = [],
        )

    if mlp_fast_forward_inference is fast_swiglu_inference:
        # The attention function decides whether a captured (graph-mode) step is possible.
        LlamaModel_fast_forward_inference_custom._unsloth_graph_attention = (
            attention_fast_forward_inference
        )
    return LlamaModel_fast_forward_inference_custom


# LlamaModel_fast_forward_inference exists for backwards compatibility and is consumed by other models.
LlamaModel_fast_forward_inference = _LlamaModel_fast_forward_inference()


# Copy of unsloth_zoo.device_map_planner's tables, for zoos predating detect_logit_transforms.
_FALLBACK_TRANSFORM_FIELDS = (
    ("logit_softcapping", ("final_logit_softcapping", "logits_soft_cap", "output_logit_soft_cap")),
    ("logit_scale_multiply", ("logit_scale", "lm_head_multiplier", "output_multiplier")),
    ("logit_scale_divide", ("logits_scaling",)),
)
_FALLBACK_TRANSFORM_BUCKETS = tuple(bucket for bucket, _ in _FALLBACK_TRANSFORM_FIELDS)
# `logits_scaling` differs per model: Granite divides, HyperCLOVA X multiplies, and MiniCPM3
# scales hidden states before the head, so it is not a logit transform there.
_FALLBACK_BUCKET_OVERRIDES = {
    ("logits_scaling", "hyperclovax"): "logit_scale_multiply",
    ("logits_scaling", "minicpm3"): None,
}


def resolve_logit_transforms(config):
    """What the loss must do to the logits, as (softcapping, multiply, divide).

    Every loss branch reads it from here so they cannot drift apart. 0 means off, so an
    absent field must read as 0 and not as 1.
    """
    if detect_logit_transforms is not None:
        transforms = detect_logit_transforms(config)
        return (
            transforms["logit_softcapping"],
            transforms["logit_scale_multiply"],
            transforms["logit_scale_divide"],
        )
    # Same table as detect_logit_transforms: the zoo version must not pick the loss.
    found = dict.fromkeys(_FALLBACK_TRANSFORM_BUCKETS, 0)
    model_type = getattr(config, "model_type", "") or ""
    for bucket, names in _FALLBACK_TRANSFORM_FIELDS:
        for name in names:
            target = _FALLBACK_BUCKET_OVERRIDES.get((name, model_type), bucket)
            if target is None or found[target]:
                continue
            # Nullable: a None reaches the kernel and raises instead of reading as "off".
            value = getattr(config, name, 0) or 0
            if value:
                found[target] = value
                break
    return (
        found["logit_softcapping"],
        found["logit_scale_multiply"],
        found["logit_scale_divide"],
    )


def resolve_logit_scaling(config):
    """The single factor fast_cross_entropy_loss takes, with the divisor folded in."""
    logit_softcapping, logit_scale_multiply, logit_scale_divide = resolve_logit_transforms(config)
    logit_scaling = logit_scale_multiply
    if logit_scale_divide:
        logit_scaling = (logit_scaling or 1.0) / logit_scale_divide
    return logit_softcapping, logit_scaling


def apply_logit_transforms(logits, logit_softcapping, logit_scaling):
    """Scale, then soft cap, the order the kernels and the reference both use. Only for
    branches that return the logits; the loss paths let the kernel apply them."""
    if logit_scaling != 0:
        if logits.requires_grad:
            logits = logit_scaling * logits
        else:
            logits *= logit_scaling
    if logit_softcapping != 0:
        if logits.requires_grad:
            logits = (1.0 / logit_softcapping) * logits
            logits = torch.tanh(logits)
            logits = logit_softcapping * logits
        else:
            logits *= 1.0 / logit_softcapping
            logits.tanh_()
            logits *= logit_softcapping
    return logits


def logits_to_keep_tensor(num_logits_to_keep, logits_to_keep):
    """Tensor logits_to_keep (positions or bool mask), else None."""
    for keep in (logits_to_keep, num_logits_to_keep):
        if isinstance(keep, torch.Tensor):
            return keep
    return None


def slice_hidden_to_keep(hidden_states, keep):
    # Mirrors transformers' slice_logits_to_keep; a (B, T) bool mask flattens to (N, H).
    keep = keep.to(hidden_states.device)
    if keep.ndim == 2:
        if keep.dtype == torch.bool:
            return hidden_states[keep]
        return torch.take_along_dim(hidden_states, keep[..., None], dim = 1)
    return hidden_states[:, keep, :]


def _scoring_output_hidden_states(config):
    """The decoder's output_hidden_states when the caller passed none. Scoring (UNSLOTH_RETURN_HIDDEN_STATES=1) reads
    only the head input, so config.output_hidden_states must not keep every layer's state alive until the forward
    returns; an explicit request (GRPO's fallback wrapper, when it wraps this forward) is honoured as is."""
    if os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1":
        return False
    return config.output_hidden_states


def _run_backbone(self, **kwargs):
    # The CausalLM forward feeds the final norm's output to lm_head or the fused CE loss, which
    # return a fresh grad, so the norm may write dX over it. Hidden states handed back to the
    # caller (output_hidden_states, or as .logits under UNSLOTH_RETURN_HIDDEN_STATES) let the
    # caller own or share that grad, so they keep the norm's own buffer.
    model = self.model
    returns_hidden_states = os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1"
    model._unsloth_head_reads_final_norm = (
        not kwargs.get("output_hidden_states") and not returns_hidden_states
    )
    try:
        return model(**kwargs)
    finally:
        model._unsloth_head_reads_final_norm = False


def _decode_logits(self, hidden_states):
    """The decode branch of CausalLM_fast_forward's head (q_len == 1, no labels), for captured steps."""
    lm_head, lm_head_meta = output_head_weight(self.lm_head)
    dtype = lm_head_meta.dtype
    if (
        hidden_states.shape[0] == 1
        and lm_head is not None
        and type(self.lm_head) is torch.nn.Linear
        and self.lm_head.bias is None
    ):
        logits = one_token_logits(lm_head, hidden_states.to(dtype))
    else:
        logits = self.lm_head(hidden_states.to(dtype))
    logits = logits.to(_get_dtype(dtype_from_config(self.config)))
    logit_softcapping, logit_scaling = resolve_logit_scaling(self.config)
    return apply_logit_transforms(logits, logit_softcapping, logit_scaling)


def _vocab_parallel_active(head):
    from .tp_native import vocab_parallel_active
    return vocab_parallel_active(head)


def CausalLM_fast_forward(fast_forward_inference):
    def _CausalLM_fast_forward(
        self,
        input_ids: torch.LongTensor = None,
        causal_mask: Optional[BlockDiagonalCausalMask] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        num_logits_to_keep: Optional[int] = 0,
        logits_to_keep: Optional[int] = 0,
        *args,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        # Not a named parameter: HF's find_labels would make it a required eval label.
        shift_labels = kwargs.pop("shift_labels", None)
        # transformers 5.24 callers pass the cache as `cache`, which would otherwise ride along in kwargs.
        if "cache" in kwargs:
            past_key_values = pop_cache_kwarg(kwargs, past_key_values)
        # Training may resume without for_training() (trainer callback sampling): free kept graphs here.
        if _decode_graphs.HELD in self.__dict__ and self.training and torch.is_grad_enabled():
            _decode_graphs.release_if_training(self)
        past_key_values = _cache_as_legacy_tuple(past_key_values)
        if past_key_values is not None and len(past_key_values) == 0:
            past_key_values = None
        if past_key_values is not None and input_ids is not None and input_ids.shape[1] == 1:
            position_ids = _cached_decode_position_ids(past_key_values, input_ids, position_ids)
            # As in the prefill branch below: else a decode step without return_dict returns a tuple.
            if return_dict is None:
                return_dict = config_return_dict(self.config)
            if labels is None and shift_labels is None and _decode_graphs.enabled():
                graphed = _decode_graphs.decode_step(
                    self, fast_forward_inference, _decode_logits, _decode_step_mask, input_ids,
                    past_key_values, position_ids, attention_mask,
                )  # fmt: skip
                if graphed is not None:
                    # The same output the eager decode branch below returns.
                    if not return_dict:
                        return (graphed[0], graphed[1], [], [])
                    return CausalLMOutputWithPast(
                        loss = None, logits = graphed[0], past_key_values = graphed[1],
                        hidden_states = [], attentions = [],
                    )  # fmt: skip
            outputs = fast_forward_inference(
                self,
                input_ids,
                past_key_values,
                position_ids = position_ids,
                attention_mask = attention_mask,
                **kwargs,
            )
        else:
            causal_mask = None
            if past_key_values is not None:
                position_ids, attention_mask = _cached_prefill_defaults(
                    past_key_values, input_ids, inputs_embeds, position_ids, attention_mask
                )
            elif HAS_XFORMERS:
                causal_mask = xformers.attn_bias.LowerTriangularMask()

            output_attentions = (
                output_attentions
                if output_attentions is not None
                else self.config.output_attentions
            )
            output_hidden_states = (
                output_hidden_states
                if output_hidden_states is not None
                else _scoring_output_hidden_states(self.config)
            )
            return_dict = (
                return_dict if return_dict is not None else config_return_dict(self.config)
            )
            self.model._has_no_labels = labels is None and shift_labels is None
            outputs = _run_backbone(
                self,
                input_ids = input_ids,
                causal_mask = causal_mask,
                attention_mask = attention_mask,
                position_ids = position_ids,
                past_key_values = past_key_values,
                inputs_embeds = inputs_embeds,
                use_cache = use_cache,
                output_attentions = output_attentions,
                output_hidden_states = output_hidden_states,
                return_dict = return_dict,
                **kwargs,
            )
        hidden_states = outputs[0]

        bsz, q_len, hd = hidden_states.shape
        # FSDP2 shards an untied lm_head in its own group, gathered only when lm_head is called.
        unsloth_fsdp_unshard(self.lm_head)
        # Packed GGUF head: lm_head is None here; the fused loss takes the module instead.
        lm_head, lm_head_meta = output_head_weight(self.lm_head)
        lm_head_device = output_head_device(lm_head_meta, hidden_states)

        dtype = lm_head_meta.dtype
        keep = logits_to_keep_tensor(num_logits_to_keep, logits_to_keep)
        if keep is not None and (labels is not None or shift_labels is not None):
            keep = None
        if (
            isinstance(num_logits_to_keep, torch.Tensor)
            or isinstance(logits_to_keep, torch.Tensor)
            or labels is not None
            or shift_labels is not None
        ):
            # Labels span the whole sequence, so a suffix slice would misalign the loss.
            num_logits_to_keep = 0
        else:
            num_logits_to_keep = max(num_logits_to_keep or 0, logits_to_keep or 0)

        hidden_states = hidden_states.to(lm_head_device)
        if labels is not None:
            labels = labels.to(lm_head_device)
        if shift_labels is not None:
            shift_labels = shift_labels.to(lm_head_device)

        if os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1":
            if keep is not None:
                hidden_states = slice_hidden_to_keep(hidden_states, keep)
            elif num_logits_to_keep != 0:
                hidden_states = hidden_states[:, -num_logits_to_keep:, :]
            return CausalLMOutputWithPast(
                loss = None,
                logits = hidden_states,
                # return_dict = False hands back a tuple: the logits slot is all this branch promises.
                past_key_values = getattr(outputs, "past_key_values", None),
                hidden_states = getattr(outputs, "hidden_states", None),
                attentions = getattr(outputs, "attentions", None),
            )

        if keep is not None:
            logits = self.lm_head(slice_hidden_to_keep(hidden_states, keep).to(dtype))
        elif (
            bsz == 1
            and q_len == 1
            and lm_head is not None
            and type(self.lm_head) is torch.nn.Linear
            and self.lm_head.bias is None
            and not getattr(self.lm_head, "_unsloth_vocab_parallel", False)
        ):
            logits = one_token_logits(lm_head, hidden_states.to(dtype))
        elif num_logits_to_keep != 0:
            logits = self.lm_head(hidden_states[:, -num_logits_to_keep:, :].to(dtype))
        else:
            RETURN_LOGITS = os.environ.get("UNSLOTH_RETURN_LOGITS", "0") == "1" or (
                lm_head_needs_forward(self.lm_head)
            )
            # Below 1024 normal Unsloth uses less VRAM.
            if bsz * q_len <= 1024 and not RETURN_LOGITS:
                # unsloth_fused_ce_loss calculates the best chunk size to reduce VRAM usage.
                RETURN_LOGITS = False

            # A head bias or a live adapter on the head (the fused CE reads lm_head.weight alone) takes the
            # logits branch. Checked only with labels, so inference never pays for it.
            if (
                not RETURN_LOGITS
                and (labels is not None or shift_labels is not None)
                and not output_head_ce_not_fusable(self.lm_head)
            ):
                n_items = kwargs.get("num_items_in_batch", None)
                if n_items is None:
                    n_items = kwargs.get("n_items", None)

                # Without these the fused branch optimizes a different loss than the branch below.
                logit_softcapping, logit_scale_multiply, logit_scale_divide = (
                    resolve_logit_transforms(self.config)
                )

                hidden_states, lm_head = fake_quantize_lm_head_inputs(
                    self.lm_head, hidden_states, lm_head
                )

                if self.config.model_type == "falcon_h1" and logit_scale_multiply:
                    # Via the resolver, so a nullable lm_head_multiplier reads as "off".
                    hidden_states = hidden_states * logit_scale_multiply
                    # Now folded into the hidden states, so the kernel must not scale again.
                    logit_scale_multiply = 0

                # Raw-label boundary guard; this return leaves mask_packed_sequence_boundaries() dead on packed paths (needs UNSLOTH_RETURN_LOGITS=1)
                if shift_labels is None:
                    labels = mask_packed_boundary_labels(
                        labels,
                        kwargs.get("packed_seq_lengths"),
                    )

                if getattr(
                    self.lm_head, "_unsloth_vocab_parallel", False
                ) and _vocab_parallel_active(self.lm_head):
                    # Tensor parallel lm_head sharded by vocab rows (tp_native): never the whole logits.
                    from .tp_native import vocab_parallel_cross_entropy
                    loss = vocab_parallel_cross_entropy(
                        self.lm_head,
                        hidden_states,
                        labels if shift_labels is None else shift_labels,
                        n_items = n_items,
                        logit_softcapping = logit_softcapping,
                        logit_scale_multiply = logit_scale_multiply,
                        logit_scale_divide = logit_scale_divide,
                        shift = shift_labels is None,
                    )
                else:
                    # fused_linear_cross_entropy is disabled: T4 raises OutOfResources (needs 98304 shared memory).
                    loss = unsloth_fused_ce_loss(
                        trainer = None,
                        hidden_states = hidden_states,
                        lm_head_weight = lm_head,
                        lm_head_bias = None,
                        labels = labels if shift_labels is None else shift_labels,
                        mask = None,
                        n_items = n_items,
                        scaling = getattr(self, "accelerator_scaler", None),
                        target_gb = None,
                        torch_compile = True,
                        logit_softcapping = logit_softcapping,
                        logit_scale_multiply = logit_scale_multiply,
                        logit_scale_divide = logit_scale_divide,
                        shift_labels = shift_labels is None,
                        **({"lm_head_module": self.lm_head} if lm_head is None else {}),
                    )
                if not return_dict:
                    # Fused CE never materializes logits; use EMPTY_LOGITS like the return_dict branch below (#2068).
                    output = (EMPTY_LOGITS,) + outputs[1:]
                    return (loss,) + output if loss is not None else output

                output = CausalLMOutputWithPast(
                    loss = loss,
                    logits = EMPTY_LOGITS,
                    past_key_values = outputs.past_key_values,
                    hidden_states = outputs.hidden_states,
                    attentions = outputs.attentions,
                )
                return output
            pass
            logits = self.lm_head(hidden_states.to(dtype))

        logits = logits.to(_get_dtype(dtype_from_config(self.config)))
        loss = None
        # Same answer the fused branch above reads, so the two branches cannot drift apart.
        logit_softcapping, logit_scaling = resolve_logit_scaling(self.config)

        if labels is not None or shift_labels is not None:
            shift_logits = logits
            if shift_labels is None:
                shift_labels = torch.empty_like(labels)
                shift_labels[..., :-1] = labels[..., 1:]
                shift_labels[..., -1] = -100
                mask_packed_sequence_boundaries(
                    shift_labels,
                    kwargs.get("packed_seq_lengths"),
                )
            n_items = kwargs.get("num_items_in_batch", None)
            if n_items is None:
                n_items = kwargs.get("n_items", None)
            loss = fast_cross_entropy_loss(
                logits = shift_logits,
                labels = shift_labels,
                logit_softcapping = logit_softcapping,
                logit_scaling = logit_scaling,
                n_items = n_items,
            )
        # After the loss: the kernel reads the raw logits, and this is in place without grad.
        logits = apply_logit_transforms(logits, logit_softcapping, logit_scaling)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output
        return CausalLMOutputWithPast(
            loss = loss,
            logits = logits,
            past_key_values = outputs.past_key_values,
            hidden_states = outputs.hidden_states,
            attentions = outputs.attentions,
        )

    # Audited: reads only outputs[0] and hands outputs.hidden_states on untouched, so under context
    # parallelism GRPO's hidden-state forward may gather the decoder's last state alone.
    _CausalLM_fast_forward._unsloth_cp_hidden_states_passthrough = True
    # The UNSLOTH_RETURN_HIDDEN_STATES branch above hands back the head's own input, so GRPO's
    # hidden-state fallback wrapper (unsloth/models/rl.py) must not wrap this forward. The marker is the
    # function itself: a replacement that copied it with functools.wraps does not inherit the capability.
    _CausalLM_fast_forward.__UNSLOTH_SUPPORTS_RETURN_HIDDEN_STATES__ = _CausalLM_fast_forward
    _CausalLM_fast_forward._unsloth_decode_step = fast_forward_inference
    return _CausalLM_fast_forward


@torch._disable_dynamo
def PeftModel_fast_forward(
    self,
    input_ids = None,
    causal_mask = None,
    attention_mask = None,
    inputs_embeds = None,
    labels = None,
    output_attentions = None,
    output_hidden_states = None,
    return_dict = None,
    task_ids = None,
    num_logits_to_keep = 0,
    logits_to_keep = 0,
    **kwargs,
):
    is_classification = "Classification" in str(type(self.base_model.model))
    if is_classification:
        return self.base_model(
            input_ids = input_ids,
            attention_mask = attention_mask,
            inputs_embeds = inputs_embeds,
            labels = labels,
            output_attentions = output_attentions,
            output_hidden_states = output_hidden_states,
            return_dict = return_dict,
            **kwargs,
        )
    else:
        return self.base_model(
            input_ids = input_ids,
            causal_mask = causal_mask,
            attention_mask = attention_mask,
            inputs_embeds = inputs_embeds,
            labels = labels,
            output_attentions = output_attentions,
            output_hidden_states = output_hidden_states,
            return_dict = return_dict,
            num_logits_to_keep = num_logits_to_keep,
            logits_to_keep = logits_to_keep,
            **kwargs,
        )


from ._rope_scaling import (
    _get_rope_theta,
    _rope_scaling_as_dict,
    _user_rope_scaling,
    _extended_rope_scaling,
)


def _llama3_inv_freq_from_config(
    config,
    rope_scaling,
    device = "cpu",
):
    """llama3 inv_freq with factors from config; fallback when modeling_rope_utils is missing."""
    base = _get_rope_theta(config, default = 10000.0)
    dim = getattr(config, "head_dim", None)
    if dim is None:
        dim = int(config.hidden_size // config.num_attention_heads)
    inv_freq = 1.0 / (
        base ** (torch.arange(0, dim, 2, dtype = torch.int64, device = device).float() / dim)
    )

    scale_factor = rope_scaling.get("factor", 8.0)
    low_freq_factor = rope_scaling.get("low_freq_factor", 1.0)
    high_freq_factor = rope_scaling.get("high_freq_factor", 4.0)
    old_context_len = rope_scaling.get("original_max_position_embeddings", 8192)

    low_freq_wavelen = old_context_len / low_freq_factor
    high_freq_wavelen = old_context_len / high_freq_factor
    assert low_freq_wavelen != high_freq_wavelen

    # Vectorized meta-llama bands: high freqs kept, low divided by factor, medium blended.
    wavelen = 2 * math.pi / inv_freq
    scaled = torch.where(wavelen > low_freq_wavelen, inv_freq / scale_factor, inv_freq)
    smooth = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    smoothed = (1 - smooth) * inv_freq / scale_factor + smooth * inv_freq
    is_medium = (wavelen >= high_freq_wavelen) & (wavelen <= low_freq_wavelen)
    return torch.where(is_medium, smoothed, scaled)


def _vanilla_inv_freq_from_config(config, device = "cpu"):
    """Unscaled RoPE inv_freq (rope_type 'default'/None), matching the constructor's fallback."""
    base = _get_rope_theta(config, default = 10000.0)
    dim = getattr(config, "head_dim", None)
    if dim is None:
        dim = int(config.hidden_size // config.num_attention_heads)
    return 1.0 / (base ** (torch.arange(0, dim, 2, dtype = torch.int64, device = device).float() / dim))


def _compute_config_rope_inv_freq(config, rope_scaling):
    """(inv_freq, attention_scaling) per config.rope_scaling via transformers'
    ROPE_INIT_FUNCTIONS, with an inline llama3 fallback; (None, 1.0) on failure."""
    original_rope_scaling = rope_scaling
    rope_scaling = _rope_scaling_as_dict(rope_scaling)
    rope_type = rope_scaling.get("rope_type", None) or rope_scaling.get("type", None)
    # transformers >= 5 reports rope_type="default" for plain configs and dropped it from
    # ROPE_INIT_FUNCTIONS, so compute unscaled RoPE directly.
    if rope_type in (None, "default"):
        return _vanilla_inv_freq_from_config(config).to(dtype = torch.float32, device = "cpu"), 1.0
    try:
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

        rope_init_fn = ROPE_INIT_FUNCTIONS[rope_type]
        # Under the meta-device load context yarn's inner aranges land on meta and the copy to CPU fails;
        # the device mode is only entered then, as it slows every op inside it.
        with (
            torch.device("cpu")
            if torch.get_default_device().type != "cpu"
            else contextlib.nullcontext()
        ):
            try:
                inv_freq, attention_scaling = rope_init_fn(config, torch.device("cpu"))
            except Exception:
                # Object-style rope_scaling: retry with a config copy carrying the plain dict.
                if isinstance(original_rope_scaling, dict):
                    raise
                import copy as _copy

                config_copy = _copy.copy(config)
                assign_rope_scaling(config_copy, rope_scaling)
                inv_freq, attention_scaling = rope_init_fn(config_copy, torch.device("cpu"))
        return inv_freq.to(dtype = torch.float32, device = "cpu"), float(attention_scaling)
    except Exception as exception:
        if rope_type == "llama3":
            try:
                return _llama3_inv_freq_from_config(config, rope_scaling), 1.0
            except Exception:
                pass
        logger.warning_once(
            f"Unsloth: Could not apply RoPE scaling '{rope_type}' from config "
            f"({type(exception).__name__}: {exception}); falling back to unscaled RoPE. "
            "Long-context generation may degrade."
        )
        return None, 1.0


def _round_rope_size(seq_len):
    return ((seq_len // 8192) + ((seq_len % 8192) != 0)) * 8192


def _decode_rotary_seq_len(rotary_emb, kv_seq_len, position_ids):
    """RoPE rows one decode step reads, for decode loops that pass it to every layer.

    Explicit positions can run past the KV length, and the lazy cache only builds the rows asked
    for. Costs one host sync per step (as LlamaModel_fast_forward_inference), skipped when the
    cache always holds every position the model supports."""
    if position_ids is None:
        return kv_seq_len
    max_position_embeddings = getattr(rotary_emb, "max_position_embeddings", None)
    floor = getattr(rotary_emb, "_rope_cache_floor", None)
    if (
        max_position_embeddings is not None
        and floor is not None
        and floor >= max_position_embeddings
    ):
        return kv_seq_len
    return max(kv_seq_len, _decode_graphs.step_positions(position_ids))


class _PerDeviceRopeCache:
    """cos/sin per device, built to the rows asked for (a row depends only on its position); index -1 is the CPU's."""

    _rope_rows_pick_factors = False
    _ROPE_HOST_SLOT = -1

    def _rope_slot(self, device):
        return self._ROPE_HOST_SLOT if device.index is None else device.index

    def _rope_device(self, slot):
        if slot == self._ROPE_HOST_SLOT:
            return torch.device("cpu")
        return torch.device(DEVICE_TYPE_TORCH, slot)

    def _init_rope_cache_state(self, dtype):
        self._rope_cache_dtype = dtype
        if not hasattr(self, "inv_freq") and not self._rope_rows_pick_factors:
            # Keep Gemma's CPU FP32 constants before widening the compiled arithmetic.
            exponents = (2.0 / self.dim) * torch.arange(
                self.dim // 2, dtype = torch.int64, device = "cpu"
            ).float()
            self._rope_timescale_cpu = self.base**exponents
            self._rope_reciprocal_cpu = self._rope_timescale_cpu.double().reciprocal()
            self._rope_scaling_factor = float(
                torch.tensor(
                    getattr(self, "scaling_factor", 1.0), dtype = torch.float32, device = "cpu"
                )
            )
        # Bumped whenever the eager code rebuilt every device (growth), so stale devices rebuild.
        self._rope_cache_version = 0
        self._rope_cache_versions = [None] * (DEVICE_COUNT + 1)
        # Rows each device can serve without bookkeeping; reset on growth. Read per layer per decode step.
        self._rope_rows_ready = [0] * (DEVICE_COUNT + 1)
        # A compiled grad-off build may hold inference tensors (AOTAutograd drops
        # inference_mode(False)); rebuilt on the next grad-enabled read, off the fast path.
        self._rope_rebuild_for_grad = [False] * (DEVICE_COUNT + 1)
        # Never fewer rows than the eager cache started with, so those positions stay valid.
        self._rope_cache_floor = self.current_rope_size
        self._rope_cache_needed = self.current_rope_size

    def _rope_cache_rows(self):
        rows = max(self._rope_cache_floor, _round_rope_size(self._rope_cache_needed))
        return min(self.current_rope_size, rows)

    @staticmethod
    def _rope_build_mode():
        # The first build often runs inside generate's inference_mode; inference tensors cannot be
        # saved for backward, so the compiled training block failed and fell back to eager.
        import contextlib

        # Dynamo cannot trace is_inference_mode_enabled; _mark_rope_build covers compiled builds.
        if torch.compiler.is_compiling() or not torch.is_inference_mode_enabled():
            return contextlib.nullcontext()
        stack = contextlib.ExitStack()
        stack.enter_context(torch.inference_mode(False))
        stack.enter_context(torch.no_grad())
        return stack

    def _mark_rope_build(self, device_index):
        self._rope_rebuild_for_grad[device_index] = (
            torch.compiler.is_compiling() and not torch.is_grad_enabled()
        )

    def _needs_grad_rebuild(self, device_index):
        return self._rope_rebuild_for_grad[device_index] and torch.is_grad_enabled()

    def _build_rope_cache(self, device_index):
        # _set_cos_sin_cache records its length as current_rope_size; a lazy build may be shorter.
        current_rope_size = self.current_rope_size
        with self._rope_build_mode():
            self._set_cos_sin_cache(
                seq_len = self._rope_cache_rows(),
                device = self._rope_device(device_index),
                dtype = self._rope_cache_dtype,
            )
        self.current_rope_size = current_rope_size
        self._rope_cache_versions[device_index] = self._rope_cache_version
        self._mark_rope_build(device_index)

    def _rope_cache_stale(self, cached, device_index):
        return (
            cached is None
            or cached.shape[0] < self._rope_cache_rows()
            or self._rope_cache_versions[device_index] != self._rope_cache_version
            or self._needs_grad_rebuild(device_index)
        )

    def _ensure_rope_cache(self, device_index):
        if device_index is None:
            device_index = self._ROPE_HOST_SLOT
        if self._rope_cache_stale(self.multi_gpu_cos_cached[device_index], device_index):
            self._build_rope_cache(device_index)
            self._rope_rows_ready[device_index] = (
                0
                if self._rope_rebuild_for_grad[device_index]
                else self.multi_gpu_cos_cached[device_index].shape[0]
            )
        return device_index

    def _grow_rope_cache(self, seq_len, dtype):
        self.current_rope_size = seq_len
        self._rope_cache_dtype = dtype
        self._rope_cache_version += 1
        self._rope_rows_ready = [0] * (DEVICE_COUNT + 1)

    def _need_rope_rows(self, seq_len):
        if seq_len > self._rope_cache_needed:
            self._rope_cache_needed = seq_len

    def forward(
        self,
        x,
        position_ids = None,
        seq_len = None,
    ):
        if position_ids is not None and seq_len is None:
            # Stock transformers call (a plain model built after the patch): per-position cos/sin.
            if torch.compiler.is_compiling() and not self._rope_rows_pick_factors:
                return self._compiled_position_embeddings(x, position_ids)
            rows = int(position_ids.max()) + 1
            if rows > self.current_rope_size:
                self._grow_rope_cache(rows, x.dtype)
            self._need_rope_rows(rows)
            device_index = self._ensure_rope_cache(x.device.index)
            cos, sin = self._slice_rope_cache(device_index, rows)
            position_ids = position_ids.to(cos.device)
            return cos[position_ids].to(x.dtype), sin[position_ids].to(x.dtype)
        if seq_len is not None and seq_len > self.current_rope_size:
            self._grow_rope_cache(seq_len, x.dtype)
        self._need_rope_rows(self.current_rope_size if seq_len is None else seq_len)
        device_index = self._ensure_rope_cache(x.device.index)
        return self._slice_rope_cache(device_index, seq_len)

    def _compiled_position_embeddings(self, x, position_ids):
        positions = position_ids.to(x.device).float()
        # Arc and Metal do not support FP64 tensors.
        compute_dtype = torch.float64 if x.device.type in ("cpu", "cuda") else torch.float32
        positions = (positions.to(compute_dtype) / self._rope_scaling_factor).float()
        if compute_dtype == torch.float64:
            # FP64 reciprocals preserve FP32 division rounding without slow GPU divides.
            reciprocal = self._rope_reciprocal_cpu.to(x.device)
            freqs = (positions[..., None].double() * reciprocal).float()
        else:
            freqs = positions[..., None] / self._rope_timescale_cpu.to(x.device)
        emb = torch.cat((freqs, freqs), dim = -1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)

    def _slice_rope_cache(self, device_index, seq_len):
        return (
            self.multi_gpu_cos_cached[device_index][:seq_len],
            self.multi_gpu_sin_cached[device_index][:seq_len],
        )

    def get_cached(
        self,
        seq_len = None,
        device_index = None,
    ):
        if seq_len is not None:
            if device_index is not None and seq_len <= self._rope_rows_ready[device_index]:
                return self.multi_gpu_cos_cached[device_index], self.multi_gpu_sin_cached[
                    device_index
                ]
            self._need_rope_rows(seq_len)
        device_index = self._ensure_rope_cache(device_index)
        return self.multi_gpu_cos_cached[device_index], self.multi_gpu_sin_cached[device_index]

    def extend_rope_embedding(
        self,
        x,
        seq_len,
        materialize_len = None,
    ):
        # seq_len moves current_rope_size and the dtype as before; materialize_len (default seq_len)
        # is how many rows x's device needs now.
        rows = seq_len if materialize_len is None else materialize_len
        if seq_len <= self.current_rope_size:
            device_index = x.device.index
            if device_index is not None and rows <= self._rope_rows_ready[device_index]:
                return
        self._need_rope_rows(rows)
        if seq_len > self.current_rope_size:
            self._grow_rope_cache(_round_rope_size(seq_len), x.dtype)
        self._ensure_rope_cache(x.device.index)


# Static KV Cache landed in 4.38.0 and made training much slower (#168,
# huggingface/transformers#27931), so the old rotary embeddings are retained.
class LlamaRotaryEmbedding(_PerDeviceRopeCache, torch.nn.Module):
    # RoPE buffer precision is wrong, so cast to int64; see huggingface/transformers#28837 and microsoft/DeepSpeed#4932.
    def __init__(
        self,
        dim = None,
        max_position_embeddings = 2048,
        base = 10000,
        device = None,
        config = None,
    ):
        super().__init__()
        # cos/sin multiplier (1.0 except yarn / longrope); set before any cache build.
        self.attention_scaling = 1.0
        # Config inv_freq keeps rope_scaling; scaled subclasses are skipped (double-scaling).
        if config is not None:
            base = _get_rope_theta(config, default = base)
            partial_rotary_factor = (
                config.partial_rotary_factor if hasattr(config, "partial_rotary_factor") else 1.0
            )
            dim = getattr(config, "head_dim", None)
            if dim is None:
                dim = int((config.hidden_size // config.num_attention_heads))
            device = DEVICE_TYPE_TORCH
            max_position_embeddings = config.max_position_embeddings

        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        # Kept so the v5 rope repair can rebuild the scaled inv_freq (#2405).
        self._unsloth_rope_config = config
        # Dynamic RoPE starts at a max of 4 * 8192 tokens and grows iteratively in increments of 8192.
        self.current_rope_size = min(4 * 8192, self.max_position_embeddings)
        self.multi_gpu_cos_cached = [None] * (DEVICE_COUNT + 1)
        self.multi_gpu_sin_cached = [None] * (DEVICE_COUNT + 1)

        inv_freq = self._unsloth_recompute_inv_freq()
        # Transformers may replace nonpersistent buffers while loading a stock model.
        self._unsloth_inv_freq_cpu = inv_freq.detach().clone()
        self.register_buffer("inv_freq", inv_freq, persistent = False)

        # Built per device on first use, not for every visible GPU here.
        self._init_rope_cache_state(torch.get_default_dtype())

        self.cos_cached = torch.empty(
            1, device = get_current_device(), dtype = torch.get_default_dtype()
        )
        self.sin_cached = torch.empty(
            1, device = get_current_device(), dtype = torch.get_default_dtype()
        )

    def _compiled_position_embeddings(self, x, position_ids):
        inv_freq = self._unsloth_inv_freq_cpu.to(device = x.device)
        positions = self._apply_time_scaling(position_ids.to(x.device).float())
        freqs = positions[..., None] * inv_freq
        emb = torch.cat((freqs, freqs), dim = -1)
        cos = (emb.cos() * self.attention_scaling).to(self._rope_cache_dtype)
        sin = (emb.sin() * self.attention_scaling).to(self._rope_cache_dtype)
        return cos.to(x.dtype), sin.to(x.dtype)

    def _apply_inv_freq_scaling(self, inv_freq):
        """Override to apply custom inv_freq scaling (e.g., extended RoPE)."""
        return inv_freq

    def _unsloth_recompute_inv_freq(self):
        # Config scaling (llama3/yarn) first, else vanilla plus subclass scaling; shared with the v5 rope repair
        config = getattr(self, "_unsloth_rope_config", None)
        config_inv_freq = None
        rope_scaling = getattr(config, "rope_scaling", None) if config is not None else None
        # Scaling subclasses here would apply their factor twice.
        if rope_scaling is not None and type(self) is LlamaRotaryEmbedding:
            config_inv_freq, self.attention_scaling = _compute_config_rope_inv_freq(
                config,
                rope_scaling,
            )
        if config_inv_freq is not None:
            return config_inv_freq
        inv_freq = 1.0 / (
            self.base
            ** (torch.arange(0, self.dim, 2, dtype = torch.int64, device = "cpu").float() / self.dim)
        )
        return self._apply_inv_freq_scaling(inv_freq)

    def _apply_time_scaling(self, t):
        """Override to apply custom time scaling (e.g., linear scaling)."""
        return t

    _rope_build_chunk_rows = 32768

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        # Rebuild inv_freq instead of reading the buffer: transformers v5 refills it with uninitialized
        # memory on models _fix_rope_inv_freq never sees, e.g. a PPO value / reward model loaded after
        # Unsloth patched the classes, so extend_rope_embedding built NaN or garbage cos/sin (#884).
        inv_freq = self._unsloth_recompute_inv_freq()
        self.inv_freq = inv_freq.to(self.inv_freq.device)
        # Same device as before lazy building: the starting size (every device's copy) is computed on
        # CPU like the eager __init__ build, any grown size on inv_freq's device like the eager
        # extend_rope_embedding. Computing a grown cache (e.g. 131072 rows when max_position_embeddings
        # exceeds 4 * 8192) on CPU instead takes 100s of ms to seconds and changes cos/sin rounding.
        if getattr(self, "_rope_cache_version", 0) != 0:
            inv_freq = self.inv_freq
        # The original Llama codebase creates these on the target device in FP32 and multiplies in FP32.
        self.current_rope_size = seq_len
        t = torch.arange(self.current_rope_size, device = inv_freq.device, dtype = torch.int64).float()
        t = self._apply_time_scaling(t)

        # Rows are independent: 32768-row chunks keep fp32 temporaries bounded (bit-identical).
        rows = self._rope_build_chunk_rows
        cos = sin = None
        for start in range(0, max(seq_len, 1), rows):
            freqs = torch.outer(t[start : start + rows], inv_freq)
            # Different from the paper, but it uses a different permutation to obtain the same calculation.
            emb = torch.cat((freqs, freqs), dim = -1)
            # Applied so attention_scaling survives extend_rope_embedding; 1.0 is a no-op.
            cos_rows = (emb.cos() * self.attention_scaling).to(
                dtype = dtype, device = device, non_blocking = True
            )
            sin_rows = (emb.sin() * self.attention_scaling).to(
                dtype = dtype, device = device, non_blocking = True
            )
            if rows >= seq_len:
                cos, sin = cos_rows, sin_rows
                break
            if cos is None:
                cos = torch.empty((seq_len, emb.shape[-1]), dtype = dtype, device = device)
                sin = torch.empty_like(cos)
            cos[start : start + rows] = cos_rows
            sin[start : start + rows] = sin_rows
        self.multi_gpu_cos_cached[self._rope_slot(device)] = cos
        self.multi_gpu_sin_cached[self._rope_slot(device)] = sin
        return cos, sin


class LlamaLinearScalingRotaryEmbedding(LlamaRotaryEmbedding):
    """LlamaRotaryEmbedding extended with linear scaling. Credits to the Reddit user /u/kaiokendev"""

    # RoPE buffer precision is wrong, so cast to int64; see huggingface/transformers#28837 and microsoft/DeepSpeed#4932.
    def __init__(
        self,
        dim = None,
        max_position_embeddings = 2048,
        base = 10000,
        device = None,
        scaling_factor = 1.0,
        config = None,
    ):
        self.scaling_factor = scaling_factor
        super().__init__(
            dim = dim,
            max_position_embeddings = max_position_embeddings,
            base = base,
            device = device,
            config = config,
        )

    def _apply_time_scaling(self, t):
        """Apply linear scaling to time indices."""
        return t / self.scaling_factor


# For Llama 3.1; see vllm model_executor/layers/rotary_embedding.py#L736
class LlamaExtendedRotaryEmbedding(LlamaRotaryEmbedding):
    def __init__(
        self,
        dim = None,
        max_position_embeddings = 2048,
        base = 10000,
        device = None,
        config = None,
    ):
        super().__init__(
            dim = dim,
            max_position_embeddings = max_position_embeddings,
            base = base,
            device = device,
            config = config,
        )

    # From meta-llama/llama-models llama3_1/api/model.py#L41
    def _apply_inv_freq_scaling(self, freqs: torch.Tensor):
        # llama3 factors come from the config (Llama-3.2 uses 32, not 8); v5 renames rope_scaling to rope_parameters.
        config = getattr(self, "_unsloth_rope_config", None)
        rope_scaling = _rope_scaling_as_dict(
            getattr(config, "rope_scaling", None) or getattr(config, "rope_parameters", None) or {}
        )
        scale_factor = rope_scaling.get("factor", 8)
        low_freq_factor = rope_scaling.get("low_freq_factor", 1)
        high_freq_factor = rope_scaling.get("high_freq_factor", 4)
        old_context_len = rope_scaling.get("original_max_position_embeddings", 8192)

        low_freq_wavelen = old_context_len / low_freq_factor
        high_freq_wavelen = old_context_len / high_freq_factor
        new_freqs = []
        for freq in freqs:
            wavelen = 2 * math.pi / freq
            if wavelen < high_freq_wavelen:
                new_freqs.append(freq)
            elif wavelen > low_freq_wavelen:
                new_freqs.append(freq / scale_factor)
            else:
                assert low_freq_wavelen != high_freq_wavelen
                smooth = (old_context_len / wavelen - low_freq_factor) / (
                    high_freq_factor - low_freq_factor
                )
                new_freqs.append((1 - smooth) * freq / scale_factor + smooth * freq)
        return torch.tensor(new_freqs, dtype = freqs.dtype, device = freqs.device)


class LongRopeRotaryEmbedding(_PerDeviceRopeCache, torch.nn.Module):
    # For Phi 3.5 128K; see microsoft/Phi-3.5-mini-instruct modeling_phi3.py
    _rope_rows_pick_factors = True

    def __init__(
        self,
        dim = None,
        max_position_embeddings = 131072,
        original_max_position_embeddings = 4096,
        base = 10000,
        short_factor = None,
        long_factor = None,
        device = None,
        config = None,
        attention_scaling = None,
    ):
        super().__init__()
        assert short_factor is not None
        assert long_factor is not None
        assert type(original_max_position_embeddings) is int

        if config is not None:
            base = _get_rope_theta(config, default = base)
            partial_rotary_factor = (
                config.partial_rotary_factor if hasattr(config, "partial_rotary_factor") else 1.0
            )
            dim = (
                getattr(config, "head_dim", None)
                or config.hidden_size // config.num_attention_heads
            )
            device = DEVICE_TYPE_TORCH
            max_position_embeddings = config.max_position_embeddings

        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.original_max_position_embeddings = original_max_position_embeddings
        self.base = base
        # Dynamic RoPE starts at a max of 4 * 8192 tokens and grows iteratively.
        self.current_rope_size = min(original_max_position_embeddings, self.max_position_embeddings)
        self.multi_gpu_short_cos_cached = [None] * (DEVICE_COUNT + 1)
        self.multi_gpu_short_sin_cached = [None] * (DEVICE_COUNT + 1)
        self.multi_gpu_long_cos_cached = [None] * (DEVICE_COUNT + 1)
        self.multi_gpu_long_sin_cached = [None] * (DEVICE_COUNT + 1)

        # Long RoPE is like RoPE except short sequences have one cos/sin and long sequences another.
        inv_freq_shape = (
            torch.arange(0, self.dim, 2, dtype = torch.int64, device = "cpu").float() / self.dim
        )
        short_factor = torch.tensor(short_factor, device = "cpu", dtype = torch.float32)
        long_factor = torch.tensor(long_factor, device = "cpu", dtype = torch.float32)
        short_inv_freq = 1.0 / (short_factor * self.base**inv_freq_shape)
        long_inv_freq = 1.0 / (long_factor * self.base**inv_freq_shape)

        # Phi-3 ratio, unless transformers' own scaling is given.
        scale = self.max_position_embeddings / self.original_max_position_embeddings
        if attention_scaling is not None:
            scaling_factor = float(attention_scaling)
        elif scale <= 1.0:
            scaling_factor = 1.0
        else:
            scaling_factor = math.sqrt(
                1 + math.log(scale) / math.log(self.original_max_position_embeddings)
            )
        self.scaling_factor = scaling_factor

        self.register_buffer("short_inv_freq", short_inv_freq, persistent = False)
        self.register_buffer("long_inv_freq", long_inv_freq, persistent = False)

        # The short-sequence cache is computed here, on CPU, and copied to a device on first use. Kept
        # off the buffers so a later load refilling short_inv_freq cannot reach it (#884).
        dtype = torch.bfloat16 if is_bfloat16_supported() else torch.float16
        t = torch.arange(
            original_max_position_embeddings,
            device = self.short_inv_freq.device,
            dtype = torch.int64,
        ).float()
        freqs = torch.outer(t, self.short_inv_freq)
        emb = torch.cat((freqs, freqs), dim = -1)
        self._unsloth_short_cos_cpu = (emb.cos() * self.scaling_factor).to(dtype = dtype)
        self._unsloth_short_sin_cpu = (emb.sin() * self.scaling_factor).to(dtype = dtype)
        # The long cache only exists once something asks for more than original_max_position_embeddings.
        self._init_rope_cache_state(dtype)
        # Own mark for the short cache: a long rebuild must not clear it.
        self._short_rope_rebuild_for_grad = [False] * (DEVICE_COUNT + 1)

        self.short_cos_cached = torch.empty(
            1, device = get_current_device(), dtype = torch.get_default_dtype()
        )
        self.short_sin_cached = torch.empty(
            1, device = get_current_device(), dtype = torch.get_default_dtype()
        )
        self.long_cos_cached = torch.empty(
            1, device = get_current_device(), dtype = torch.get_default_dtype()
        )
        self.long_sin_cached = torch.empty(
            1, device = get_current_device(), dtype = torch.get_default_dtype()
        )

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        # The original Llama codebase creates these on the target device in FP32 and multiplies in FP32.
        self.current_rope_size = seq_len

        t = torch.arange(
            self.current_rope_size, device = self.long_inv_freq.device, dtype = torch.int64
        ).float()
        freqs = torch.outer(t, self.long_inv_freq)
        emb = torch.cat((freqs, freqs), dim = -1)
        cos_cached = (emb.cos() * self.scaling_factor).to(
            dtype = dtype, device = device, non_blocking = True
        )
        sin_cached = (emb.sin() * self.scaling_factor).to(
            dtype = dtype, device = device, non_blocking = True
        )
        self.multi_gpu_long_cos_cached[self._rope_slot(device)] = cos_cached
        self.multi_gpu_long_sin_cached[self._rope_slot(device)] = sin_cached
        return cos_cached, sin_cached

    def _ensure_rope_cache(self, device_index):
        if device_index is None:
            device_index = self._ROPE_HOST_SLOT
        short_rebuild_for_grad = (
            self._short_rope_rebuild_for_grad[device_index] and torch.is_grad_enabled()
        )
        if self.multi_gpu_short_cos_cached[device_index] is None or short_rebuild_for_grad:
            device = self._rope_device(device_index)
            with self._rope_build_mode():
                self.multi_gpu_short_cos_cached[device_index] = self._unsloth_short_cos_cpu.to(
                    device = device, non_blocking = True
                )
                self.multi_gpu_short_sin_cached[device_index] = self._unsloth_short_sin_cpu.to(
                    device = device, non_blocking = True
                )
            self._short_rope_rebuild_for_grad[device_index] = (
                torch.compiler.is_compiling() and not torch.is_grad_enabled()
            )
        if self._rope_cache_version > 0 and self._rope_cache_stale(
            self.multi_gpu_long_cos_cached[device_index], device_index
        ):
            self._build_rope_cache(device_index)
        return device_index

    def _slice_rope_cache(self, device_index, seq_len):
        # transformers' _compute_longrope_parameters takes the long factor only on
        # `seq_len and seq_len > original_max_position_embeddings`, so an unknown length is
        # short too. Long stays None until something asks for a longer sequence, so routing
        # None here would read it.
        if seq_len is None or seq_len <= self.original_max_position_embeddings:
            return (
                self.multi_gpu_short_cos_cached[device_index][:seq_len],
                self.multi_gpu_short_sin_cached[device_index][:seq_len],
            )
        else:
            return (
                self.multi_gpu_long_cos_cached[device_index][:seq_len],
                self.multi_gpu_long_sin_cached[device_index][:seq_len],
            )

    def get_cached(
        self,
        seq_len = None,
        device_index = None,
    ):
        device_index = self._ensure_rope_cache(device_index)
        if seq_len is None or seq_len <= self.original_max_position_embeddings:
            return self.multi_gpu_short_cos_cached[device_index], self.multi_gpu_short_sin_cached[
                device_index
            ]
        return self.multi_gpu_long_cos_cached[device_index], self.multi_gpu_long_sin_cached[
            device_index
        ]


def _generation_max_len(self, args, kwargs):
    """prompt + max_new_tokens of a generate() call (0 if unknown), to size the decode buffers once."""
    try:
        ids = kwargs.get("input_ids", kwargs.get("inputs", args[0] if args else None))
        if ids is None:
            ids = kwargs.get("inputs_embeds", None)
        prompt = ids.shape[1] if hasattr(ids, "shape") and len(ids.shape) >= 2 else 0
        config = kwargs.get("generation_config", None) or getattr(self, "generation_config", None)
        new = kwargs.get("max_new_tokens", None)
        if new is None and kwargs.get("max_length", None) is not None:
            return int(kwargs["max_length"])
        if new is None:
            # A config's default max_length (often the context size) is not a request.
            new = getattr(config, "max_new_tokens", None)
        return prompt + int(new) if new is not None else 0
    except Exception:
        return 0


def _generation_plan_len(self, args, kwargs):
    """_generation_max_len, or a max_length the caller's own GenerationConfig sets explicitly (the call can grow
    to it; the model's default config is not a request). Sizes both the plan and the cache growth cap."""
    max_len = _generation_max_len(self, args, kwargs)
    if max_len or kwargs.get("max_new_tokens", None) is not None:
        return max_len
    try:
        config = kwargs.get("generation_config", None)
        explicit = config.to_diff_dict() if config is not None else {}
        if (
            explicit.get("max_new_tokens", None) is None
            and explicit.get("max_length", None) is not None
        ):
            return int(explicit["max_length"])
    except Exception:
        pass
    return max_len


def _generation_input_ids(args, kwargs):
    ids = kwargs.get("input_ids", kwargs.get("inputs", args[0] if args else None))
    return ids if ids is not None else kwargs.get("inputs_embeds", None)


def unsloth_fast_generate(self, *args, **kwargs):
    # accelerate FSDP2: gather every unit for the call (the fast decode reads weights directly) and
    # decode eagerly, since a captured graph would replay storage the reshard after it frees.
    _fsdp2 = sys.modules.get(__package__ + ".fsdp2")
    if (
        _fsdp2 is not None
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and not self.__dict__.get("_unsloth_fsdp2_generate", False)
    ):
        with _fsdp2.fsdp2_full_params_for_generate(self) as gathered:
            if gathered:
                self.__dict__["_unsloth_fsdp2_generate"] = True
                try:
                    with _decode_graphs.eager_scope():
                        return unsloth_fast_generate(self, *args, **kwargs)
                finally:
                    self.__dict__.pop("_unsloth_fsdp2_generate", None)
    restore_training_mode = self.training
    # Snapshot the real GC mode (e.g. unsloth) before for_inference clears it, so restore does not collapse it to a bool
    use_gradient_checkpointing = generation_checkpointing_mode(self)
    if restore_training_mode and not use_gradient_checkpointing:
        # Restoring the wrong mode would turn checkpointing off for training: confirm on every module.
        use_gradient_checkpointing = generation_checkpointing_mode(self, refresh = True)
    # model.eval() before generate() (an eval callback) keeps checkpointing on: restore it and use_cache after, but
    # leave every module in the eval / train mode it had.
    # Only what for_inference changed and training needs is put back (a full for_training costs a generate loop in
    # an eval callback about 25 ms a call); the GGUF int8 codes are kept through the generate instead.
    eval_state = (
        eval_generate_state(self)
        if not restore_training_mode and use_gradient_checkpointing
        else None
    )
    eval_modes = (
        [(m, m.training) for m in self.modules()]
        if not restore_training_mode and use_gradient_checkpointing and eval_state is None
        else None
    )

    from .gguf_packed import keep_gguf_int8_codes

    fp8_lora_was_attached = (
        not restore_training_mode and eval_modes is None and fp8_lora_attached(self)
    )
    with keep_gguf_int8_codes(restore_training_mode or eval_state is not None):
        FastLlamaModel.for_inference(self)
    if fp8_lora_was_attached and not fp8_lora_attached(self):
        reattach_fp8_lora_on_train(self)

    # Unpack a BatchEncoding passed as input_ids: v5 generate() calls .shape on it.
    _maybe_encoding = kwargs.get("input_ids", None)
    if (
        _maybe_encoding is not None
        and not isinstance(_maybe_encoding, torch.Tensor)
        and hasattr(_maybe_encoding, "items")
    ):
        batch_data = kwargs.pop("input_ids")
        for key, val in batch_data.items():
            kwargs.setdefault(key, val)

    dtype = _get_dtype(dtype_from_config(self.config))

    if hasattr(self, "config") and hasattr(self.config, "max_position_embeddings"):
        if "input_ids" in kwargs and kwargs["input_ids"] is not None and "max_new_tokens" in kwargs:
            _ids = kwargs["input_ids"]
            if hasattr(_ids, "shape") and (
                _ids.shape[-1] + kwargs["max_new_tokens"] > self.config.max_position_embeddings
            ):
                raise ValueError(
                    f"Unsloth: input length {_ids.shape[-1]} + max_new_tokens {kwargs['max_new_tokens']} exceeds the maximum sequence length of {self.config.max_position_embeddings}!\n"
                    "You will need to do long context extension by increasing the `max_seq_length` in `FastLanguageModel.from_pretrained`."
                )

    # Must patch accelerate for Xformers.

    # transformers raises if cache_implementation is set beside a user-supplied cache
    # (transformers 5.24 spells it cache=, past_key_values= is its deprecated alias).
    _cache_key = next((k for k in CACHE_KWARG_NAMES if kwargs.get(k, None) is not None), None)
    if _cache_key is not None:
        # FalconH1 keeps its own input preparation for its hybrid Mamba/attention cache.
        if getattr(getattr(self, "config", None), "model_type", None) == "falcon_h1":
            raise NotImplementedError(
                "Unsloth: passing past_key_values to generate() is not supported for FalconH1 yet."
            )
        kwargs[_cache_key] = _ensure_cache_is_dynamic(kwargs[_cache_key])
        # The fast decode path only seeds missing KV buffers; drop the previous generate()'s.
        for module in self.modules():
            if hasattr(module, "paged_attention"):
                del module.paged_attention_K, module.paged_attention_V, module.paged_attention
        # A user StaticCache triggers CUDA-graph auto-compile, which overwrites the decode buffers.
        if hasattr(getattr(self, "generation_config", None), "disable_compile"):
            _set_generate_param(kwargs, "disable_compile", kwargs.get("disable_compile", True))
    else:
        _set_generate_param(kwargs, "cache_implementation", "dynamic", force = True)
    # transformers 4.50 renamed num_logits_to_keep to logits_to_keep; re-emit the spelling forward() accepts.
    _provided_num = kwargs.pop("num_logits_to_keep", None)
    _provided_logits = kwargs.pop("logits_to_keep", None)
    _provided = _provided_logits if _provided_logits is not None else _provided_num
    try:
        _fwd_params = inspect.signature(self.forward).parameters
        _has_new = "logits_to_keep" in _fwd_params
        _has_old = "num_logits_to_keep" in _fwd_params
    except (TypeError, ValueError):
        # Opaque forward: keep the caller's spelling, defaulting to the new one.
        _has_old = _provided_num is not None and _provided_logits is None
        _has_new = not _has_old
    if _has_new:
        kwargs["logits_to_keep"] = _provided if _provided is not None else 1
    elif _has_old:
        kwargs["num_logits_to_keep"] = _provided if _provided is not None else 1

    kwargs.pop("token_type_ids", None)

    model_eos_token_id = getattr(self.config, "eos_token_id", None)
    if model_eos_token_id is not None and hasattr(model_eos_token_id, "__iter__"):
        model_eos_token_id = model_eos_token_id[0]

    _set_generate_param(
        kwargs, "pad_token_id", kwargs.get("pad_token_id", model_eos_token_id), overwrite = False
    )

    # Decided once per call so the prefill and every decode step agree.
    with _decode_graphs.generate_scope():
        graphs = _decode_graphs.enabled()
        plan, token = "graph", None
        if graphs and not _decode_graphs.default_covers(self):
            graphs, plan = False, "eager"
        if graphs:
            plan_len = _generation_plan_len(self, args, kwargs)
            try:
                ids = _generation_input_ids(args, kwargs)
                bsz = _decode_graphs.decode_batch(
                    int(ids.shape[0]), kwargs, getattr(self, "generation_config", None)
                )
                short = _decode_graphs.short_call(self, plan_len, int(ids.shape[1]), bsz)
                if short and _decode_graphs.HELD not in self.__dict__:
                    plan, token = "eager", None
                else:
                    plan, token = _decode_graphs.plan_call(
                        self, ids, dtype, KV_CACHE_INCREMENT, plan_len, bsz = bsz, eager = short,
                        lifted = layers_lifted(self),
                    )  # fmt: skip
                    if short:
                        plan, token = "eager", None
            except Exception:
                plan, token = "graph", None
            if plan == "eager":
                graphs = False
            else:
                _decode_graphs.start_generation(plan_len)
        # Beam search reorders the entire prompt cache before decode, wasting an early copy.
        generation = kwargs.get("generation_config") or getattr(self, "generation_config", None)
        beams = kwargs.get("num_beams") or getattr(generation, "num_beams", None) or 1
        stage_prefill = graphs and _cache_key is None and beams == 1
        redos = _decode_graphs.EAGER_REDOS
        # Mixed precision autocast.
        try:
            with (
                _decode_graphs.eager_scope() if plan == "eager" else contextlib.nullcontext(),
                _decode_graphs.plan_scope(
                    "graph" if graphs else "eager", stage_prefill = stage_prefill
                ),
                _get_inference_mode_context_manager(self),
                torch.autocast(device_type = DEVICE_TYPE_TORCH, dtype = dtype),
            ):
                # Inside eager_scope: the fold's graphs-on threshold follows this call's plan. Per attempt:
                # an OOM restores the weights before the eager redo, which runs unfolded.
                output = _decode_graphs.generate_with_fallback(
                    self, self._old_generate, graphs, args, kwargs,
                    fold = lambda retry: _lora_fold_generate(self, args, kwargs, retry = retry),
                )  # fmt: skip
        finally:
            if graphs:
                _decode_graphs.end_generation()
        if graphs and _decode_graphs.EAGER_REDOS == redos:
            _decode_graphs.record_need(self, token)
    if graphs and restore_training_mode:
        # Back to training: free the graphs and decode buffers for it, unless they fit beside it
        # (keep_for_training; they replay the updated adapters after the optimizer step).
        _decode_graphs.release_for_training(self)
    elif graphs and output_cache(output) is not None:
        # Cache views decode buffers: release them or generate() overwrites the caller's cache.
        _decode_graphs.release(self)
    elif graphs:
        # keep_only uses the expanded decode batch.
        ids = _generation_input_ids(args, kwargs)
        expected = None
        if hasattr(ids, "shape") and len(ids.shape) >= 2:
            expected = _decode_graphs.decode_batch(
                int(ids.shape[0]), kwargs, getattr(self, "generation_config", None)
            )
        _decode_graphs.keep_only(self, expected)
        self.__dict__[_decode_graphs.HELD] = True

    if eval_state is not None:
        # Graphs kept above (HELD) stay for the eval loop's next generate; the next training forward frees them.
        restore_eval_generate_state(self, eval_state, release_decode = False)
    if restore_training_mode or eval_modes is not None:
        FastLlamaModel.for_training(
            self,
            use_gradient_checkpointing = use_gradient_checkpointing,
        )
    if eval_modes is not None:
        for m, mode in eval_modes:
            m.training = mode

    return output


def _vllm_will_load_weights(fast_inference, num_labels = None):
    """Whether vLLM, which takes no revision, ends up owning the weight load.

    The loader has to answer this before it probes the config, since that probe's ref
    decides which architecture class the load is dispatched to. Mirrors the checks at the
    top of from_pretrained below, which calls this too so the two cannot drift.
    """
    if not fast_inference or num_labels is not None:
        return False
    # from_pretrained clears fast_inference when vLLM is missing but re-enables it on hip.
    if DEVICE_TYPE == "hip":
        return True
    if not is_vLLM_available():
        return False
    if DEVICE_TYPE == "cuda" and torch.cuda.get_device_capability()[0] < 7:
        return False
    return True


def _lora_variant_note(model, adapter) -> str:
    """Summary note when the adapter is a PEFT LoRA variant: its layers run PEFT's forward at runtime."""
    for module in model.modules():
        variants = module.__dict__.get("lora_variant")
        if variants and adapter in variants:
            name = type(variants[adapter]).__name__
            if name == "DoraLinearVariant" and _fast_lora.fused_dora_enabled():
                continue
            return (
                f" The adapter is a PEFT LoRA variant ({name}), so its layers run PEFT's own forward "
                "instead of the fused LoRA kernels."
            )
    return ""


def _fused_lora_skip_reason(
    lora_dropout,
    bias,
    fsdp = False,
) -> str:
    """Why patch_peft_model skipped the fused LoRA kernels, for the patched layers summary.

    Returns "" when nothing disabled them, so the common summary line is unchanged. The
    conditions mirror the fused-kernel gate in patch_peft_model.
    """
    reasons = []
    if lora_dropout != 0 and not _fast_lora.FUSED_LORA_DROPOUT:
        reasons.append(f"lora_dropout = {lora_dropout} with UNSLOTH_FUSED_LORA_DROPOUT=0")
    if fsdp:
        reasons.append(
            "FSDP1 hands them shard views of the weights they read (UNSLOTH_FORCE_FUSED_LORA=1 "
            "overrides; FSDP2 with one unit per decoder block keeps them)"
        )
    if not reasons:
        return ""
    return (
        f" The fused LoRA kernels were skipped because {' and '.join(reasons)}, "
        "which is why the counts are zero. Training is unaffected."
    )


def _layered_request_matches_adapter(
    model,
    target_modules,
    layers_to_transform,
    layers_pattern = None,
    exclude_modules = None,
    target_parameters = None,
):
    """Whether a str target with layers, which the first call stored as exact names without a layer filter, wraps exactly the modules and expert tensors wrapped now."""
    from peft.tuners.tuners_utils import BaseTunerLayer
    from .vision import _regex_targets_as_names, _target_parameters_in_layers

    base = model.get_base_model()
    adapters = {name for name, module in base.named_modules() if isinstance(module, BaseTunerLayer)}

    def _inside_adapter(name):
        parts = name.split(".")
        return any(".".join(parts[:i]) in adapters for i in range(1, len(parts)))

    wrapped = {
        name
        for name in adapters
        if not _inside_adapter(name) and type(base.get_submodule(name)).__name__ != "ParamWrapper"
    }
    moe_targets = get_moe_target_modules(base, target_modules)
    if moe_targets:
        target_modules = add_moe_target_modules(target_modules, moe_targets)
    names = _regex_targets_as_names(base, target_modules, layers_to_transform, layers_pattern)
    requested = {name for name in names if not _inside_adapter(name)}
    if isinstance(exclude_modules, str):
        requested = {name for name in requested if not re.fullmatch(exclude_modules, name)}
    elif exclude_modules:
        requested = {
            name
            for name in requested
            if name not in exclude_modules
            and not any(name.endswith("." + key) for key in exclude_modules)
        }
    if target_parameters is None:
        target_parameters = get_moe_target_parameters(base, target_modules)
    stored_parameters = set(model.peft_config["default"].target_parameters or [])
    requested_parameters = set(
        _target_parameters_in_layers(base, target_parameters, layers_to_transform, layers_pattern)
        or []
    )
    return (
        bool(wrapped or stored_parameters)
        and requested == wrapped
        and requested_parameters == stored_parameters
    )


def _resolve_all_linear(
    model,
    target_modules,
    exclude_modules = None,
):
    """(modules "all-linear" resolves to, modules the adapter wraps) on a wrapped model, both as full paths."""
    try:
        from peft.tuners.tuners_utils import (
            BaseTunerLayer,
            _ExcludedModule,
            _maybe_include_all_linear_layers,
            check_target_module_exists,
        )
    except ImportError:
        return None
    base = model.get_base_model()
    config = LoraConfig(target_modules = target_modules, exclude_modules = exclude_modules)
    config = _maybe_include_all_linear_layers(config, base)
    # A trained lm_head sits in a modules_to_save wrapper whose copies are Linear too; PEFT excluded it at creation.
    resolved = {
        name
        for name in config.target_modules
        if ".original_module" not in name
        and ".modules_to_save." not in name
        and not isinstance(check_target_module_exists(config, name), _ExcludedModule)
    }
    wrapped = {name for name, module in base.named_modules() if isinstance(module, BaseTunerLayer)}
    return resolved, wrapped


_DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

# LFM2 names its projections out_proj / in_proj / w1-w3, so the Llama default trains only q / k / v; use the notebook list.
_LFM2_MODEL_TYPES = frozenset(("lfm2", "lfm2_moe"))
_LFM2_DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "out_proj",
    "in_proj",
    "w1",
    "w2",
    "w3",
]
# get_moe_target_parameters keys routed experts on these names, so LFM2-MoE keeps training its experts by default.
_LFM2_MOE_EXPERT_TARGETS = ["gate_proj", "up_proj", "down_proj"]


def _default_lora_target_modules(model):
    config = getattr(model, "config", None)
    seen, model_types, stack = set(), set(), [config]
    while stack:
        cfg = stack.pop()
        if cfg is None or id(cfg) in seen:
            continue
        seen.add(id(cfg))
        model_types.add(str(getattr(cfg, "model_type", "") or "").lower())
        stack.append(getattr(cfg, "text_config", None))
    if not (model_types & _LFM2_MODEL_TYPES):
        return _DEFAULT_TARGET_MODULES
    targets = list(_LFM2_DEFAULT_TARGET_MODULES)
    if "lfm2_moe" in model_types:
        targets += _LFM2_MOE_EXPERT_TARGETS
    return targets


def _patched_transformers_modules(model_patcher):
    patcher_module = sys.modules.get(getattr(model_patcher, "__module__", ""))
    if patcher_module is None:
        return {}
    originals = {}
    for original in list(vars(patcher_module).values()):
        if isinstance(original, type) and original.__module__.startswith("transformers.models."):
            modeling = sys.modules.get(original.__module__)
            if modeling is not None:
                originals.setdefault(modeling, []).append(original)
    return originals


def _restore_uncompiled_transformers_classes(model_patcher):
    """FastModel rebinds the modeling module's classes to compiled copies, but pre_patch patches the originals."""
    for modeling, originals in _patched_transformers_modules(model_patcher).items():
        for original in originals:
            current = getattr(modeling, original.__name__, None)
            if current is None or current is original:
                continue
            if not getattr(current, "__module__", "").startswith("unsloth_compiled_module"):
                continue
            setattr(modeling, original.__name__, original)
            for value in vars(modeling).values():
                if type(value) is dict:
                    for key, item in list(value.items()):
                        if item is current:
                            value[key] = original


_MISSING = object()


def _snapshot_transformers_modules(model_patcher):
    snapshot = {}
    for modeling in _patched_transformers_modules(model_patcher):
        classes = [
            v
            for v in vars(modeling).values()
            if isinstance(v, type) and v.__module__ == modeling.__name__
        ]
        snapshot[modeling] = (dict(vars(modeling)), {cls: dict(vars(cls)) for cls in classes})
    return snapshot


def _record_pre_patch_changes(snapshot):
    """Record the originals of whatever pre_patch changed; the first load wins, so later loads never record patches."""
    for modeling, (module_globals, class_dicts) in snapshot.items():
        record = vars(modeling).get("_unsloth_pre_patch_originals")
        if record is None:
            record = modeling._unsloth_pre_patch_originals = ({}, {})
        changed_globals, changed_attrs = record
        for name, value in module_globals.items():
            if vars(modeling).get(name, _MISSING) is not value:
                changed_globals.setdefault(name, value)
        for cls, saved in class_dicts.items():
            now = vars(cls)
            for name in set(saved) | set(now):
                if now.get(name, _MISSING) is not saved.get(name, _MISSING):
                    changed_attrs.setdefault((cls, name), saved.get(name, _MISSING))


def _gate_pre_patch_to_unsloth_models(snapshot):
    """pre_patch edits transformers classes; run patched methods only on Unsloth-marked modules, else
    the pre-patch original (a plain model built later lacks the state the fast paths need)."""
    for modeling in snapshot:
        record = vars(modeling).get("_unsloth_pre_patch_originals")
        if record is None:
            continue
        for (cls, name), original in record[1].items():
            fast = vars(cls).get(name, _MISSING)
            if name.startswith("__") or not inspect.isfunction(fast):
                continue
            if getattr(fast, "_unsloth_gated", False):
                continue
            if original is not _MISSING and not callable(original):
                continue
            setattr(cls, name, _gated_method(cls, name, fast, original))


def _gated_method(cls, name, fast, original):
    from ._block_compile import _checkpointing, _is_hf_checkpoint_wrapper

    # transformers >= 5.23 checkpoints only while its wrapper is type(self).forward; replacing it dropped checkpointing.
    checkpoint = name == "forward" and _is_hf_checkpoint_wrapper(original)
    if checkpoint:
        original = original.__wrapped__

    @functools.wraps(fast)
    def gated(self, *args, **kwargs):
        if getattr(self, "_unsloth_fast_path", False):
            return fast(self, *args, **kwargs)
        if original is _MISSING:
            return getattr(super(cls, self), name)(*args, **kwargs)
        return original(self, *args, **kwargs)

    gated._unsloth_gated = True
    # The checkpoint wrapper goes outside the gate (its __wrapped__), as transformers' was outside forward.
    return _checkpointing(gated) if checkpoint else gated


def runs_fast_forward(
    module,
    fast,
    name = "forward",
):
    """True when `module` runs Unsloth's `fast` as its class `name`: directly, or through the gate that
    pre_patch installs (which runs `fast` only on modules marked by mark_unsloth_fast_path)."""
    return fast is not None and running_forward(module, name) is fast


def running_forward(module, name = "forward"):
    """The function `module` runs as `name`; for pre_patch's gate, the wrapped fast forward only on marked modules."""
    method = getattr(type(module), name, None)
    method = getattr(method, "__func__", method)
    if getattr(method, "_unsloth_gated", False):
        if not getattr(module, "_unsloth_fast_path", False):
            return None
        while getattr(method, "_unsloth_gated", False):
            method = getattr(method, "__wrapped__", None)
        return method
    return method


_FAST_PATH_MODELS = weakref.WeakSet()


def mark_unsloth_fast_path(model):
    """Opt every module of an Unsloth-loaded model into the patched forwards."""
    _FAST_PATH_MODELS.add(model)
    for module in model.modules():
        module._unsloth_fast_path = True


def restore_transformers_family(model_types):
    """Undo pre_patch before FastModel compiles a family: the compiler copies whatever forwards the classes hold.

    Returns the gated methods it took off."""
    removed = {}
    for model_type in model_types:
        modeling = sys.modules.get(f"transformers.models.{model_type}.modeling_{model_type}")
        record = (
            vars(modeling).get("_unsloth_pre_patch_originals") if modeling is not None else None
        )
        if record is None:
            continue
        changed_globals, changed_attrs = record
        for name, value in changed_globals.items():
            setattr(modeling, name, value)
        for (cls, name), value in changed_attrs.items():
            if getattr(vars(cls).get(name), "_unsloth_gated", False):
                removed[cls, name] = vars(cls)[name]
            if value is _MISSING:
                if name in vars(cls):
                    delattr(cls, name)
            else:
                setattr(cls, name, value)
    return removed


@contextlib.contextmanager
def stock_transformers_family(model_types):
    """transformers' own classes while FastModel compiles a family; then the gated methods return if a loaded model uses them."""
    removed = restore_transformers_family(model_types)
    try:
        yield
    finally:
        if removed:
            loaded = [module for model in list(_FAST_PATH_MODELS) for module in model.modules()]
            in_use = {type(module) for module in loaded}
            for (cls, name), method in removed.items():
                if any(issubclass(kind, cls) for kind in in_use):
                    setattr(cls, name, method)


def _base_weight_dtype(proj):
    # None: no dense .weight (GPTQ / AWQ qweight), which the fused LoRA kernels cannot read.
    base = getattr(proj, "base_layer", proj)
    cls = type(base)
    if getattr(cls, "_unsloth_mxfp4_packed_linear", False) and getattr(
        cls, "mxfp4_quant_state", None
    ):
        # Packed MXFP4 / GGUF blocks: `.weight` decodes the whole matrix on every read; this is its dtype.
        return base.compute_dtype
    weight = getattr(base, "weight", None)
    if not isinstance(weight, torch.Tensor):
        return None
    quant_state = getattr(weight, "quant_state", None)
    return quant_state.dtype if quant_state is not None else weight.dtype


def _has_packed_base(*projs):
    # GPTQ / AWQ bases hold packed qweight and no dense .weight, LLM.int8 bases int8 codes, so PEFT's own forward runs
    # instead of the fused kernels.
    bases = [getattr(p, "base_layer", p) for p in projs]
    return any(
        is_llm_int8_linear(base)
        or (
            _base_weight_dtype(base) is None
            and not getattr(type(base), "_unsloth_mxfp4_packed_linear", False)
        )
        for base in bases
    )


_FUSED_LORA_MLPS = (apply_lora_mlp_swiglu, apply_lora_mlp_geglu_exact, apply_lora_mlp_geglu_approx)


def _fused_lora_modules(model) -> list:
    """The modules patch_peft_model gave a fused LoRA kernel (attention for QKV / O, MLPs)."""
    if model is None:
        return []
    fused = []
    for module in model.modules():
        if (
            getattr(module, "apply_qkv", None) is apply_lora_qkv
            or getattr(module, "apply_o", None) is apply_lora_o
        ):
            fused.append(module)
            continue
        if _fused_lora_mlp_slot(module) is not None:
            fused.append(module)
    return fused


# `_old_forward`: an accelerate hook calls it, so the kernel can live behind the hook.
_MLP_FORWARD_SLOTS = ("forward", "_unsloth_forward", "_old_forward", "_orig_moe_forward")


def _is_fused_lora_mlp(fn) -> bool:
    func = getattr(fn, "__func__", None)
    return getattr(func, "func", func) in _FUSED_LORA_MLPS


def _fused_lora_mlp_slot(module):
    d = getattr(module, "__dict__", {})
    for name in _MLP_FORWARD_SLOTS:
        if _is_fused_lora_mlp(d.get(name)):
            return name
    return None


_PRE_FUSED_FORWARD = "_unsloth_forward_before_fused_lora"


def _install_fused_lora_mlp(mlp_module, kernel):
    """Bind the kernel into `_old_forward` (accelerate hook), `_unsloth_forward` (tiled) or `forward`."""
    d = mlp_module.__dict__
    if "_hf_hook" in d and "_old_forward" in d:
        slot = "_old_forward"
    elif hasattr(mlp_module, "_unsloth_forward"):
        slot = "_unsloth_forward"
    else:
        slot = "forward"
    current = d.get(slot)
    if _PRE_FUSED_FORWARD not in d and not _is_fused_lora_mlp(current):
        # Class forward is recorded as None: restored unbound into `forward` it would drop `self`. A plain
        # instance function already takes x: partial() stops a tiled inner slot binding `self` again.
        if current is type(mlp_module).forward:
            previous = None
        elif slot == "forward" and isinstance(current, types.FunctionType):
            previous = functools.partial(current)
        else:
            previous = current
        d[_PRE_FUSED_FORWARD] = previous
    setattr(mlp_module, slot, types.MethodType(kernel, mlp_module))
    return True


def _decline_fused_lora_for_fsdp(model, reason = None) -> int:
    """Put peft's forwards back on layers patch_peft_model gave a fused LoRA kernel.

    `TrainingArguments(fsdp=...)` only reaches the Accelerator inside `Trainer.__init__`, after
    patch_peft_model ran with no launcher env to see, so the Trainer calls this once it knows.
    Under FSDP2 the check after accelerate shards the model calls it too, with its `reason`.
    """
    if model is None or os.environ.get("UNSLOTH_FORCE_FUSED_LORA", "0") == "1":
        return 0
    n = 0
    for module in model.modules():
        if getattr(module, "apply_qkv", None) is apply_lora_qkv:
            module.apply_qkv = original_apply_qkv
            n += 1
        if getattr(module, "apply_o", None) is apply_lora_o:
            module.apply_o = original_apply_o
            n += 1
        for name in _MLP_FORWARD_SLOTS:
            if not _is_fused_lora_mlp(module.__dict__.get(name)):
                continue
            previous = module.__dict__.pop(_PRE_FUSED_FORWARD, None)
            if previous is type(module).forward:
                previous = None
            if name == "forward":
                if previous is None:
                    delattr(module, "forward")
                else:
                    module.forward = previous
            elif name == "_unsloth_forward":
                module._unsloth_forward = module.__class__.forward if previous is None else previous
            else:
                module.__dict__[name] = (
                    types.MethodType(module.__class__.forward, module)
                    if previous is None
                    else previous
                )
            n += 1
    # FSDP shards the packed GGUF bases, which their full int8 codes (fused kernels or forward) would outlive: free
    # them, also on models with no fused layer (FastModel under UNSLOTH_GGUF_LORA_INT8=1). A no-op when unprepared.
    try:
        from .gguf_packed import drop_gguf_int8_codes, mark_gguf_int8_fsdp
        mark_gguf_int8_fsdp(model)
        drop_gguf_int8_codes(model)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception:
        pass
    if n:
        if reason is None:
            reason = "the Trainer enabled FSDP"
        logger.warning_once(
            f"Unsloth: {reason}, so {n} fused LoRA projections were switched back "
            "to peft's forward, which FSDP can unshard. Set UNSLOTH_FORCE_FUSED_LORA=1 to keep them."
        )
    return n


def _fused_lora_layers(layers, mlp_function):
    """Decoder layers with a fused LoRA kernel installed (QKV, O or MLP)."""
    return [
        layer
        for layer in layers
        if getattr(getattr(layer, "self_attn", None), "apply_qkv", None) is apply_lora_qkv
        or getattr(getattr(layer, "self_attn", None), "apply_o", None) is apply_lora_o
        or any(
            getattr(
                getattr(getattr(layer, "mlp", None), "__dict__", {}).get(name), "__func__", None
            )
            is mlp_function
            for name in _MLP_FORWARD_SLOTS
        )
    ]


def _legacy_block_compile(model):
    """Per-block compile for FastLanguageModel LoRA. Off before torch 2.11 unless =1: untraced
    fused LoRA (fast_lora.TRACE_LORA_FUNCTIONS) splits each block."""
    mode = os.environ.get("UNSLOTH_BLOCK_COMPILE_LEGACY", "auto")
    if mode == "0":
        return []
    if mode != "1":
        from ..kernels.fast_lora import TRACE_LORA_FUNCTIONS
        if not TRACE_LORA_FUNCTIONS:
            return []
    try:
        from ._block_compile import patch_block_compile
        return patch_block_compile(model)
    except Exception as e:
        logger.warning(f"Unsloth: per-block compile not installed: {e}")
        return []


class FastLlamaModel:
    @staticmethod
    def _prepare_for_qat(
        model,
        qat_scheme,
        lora_mode = None,
        lora_default = "base",
        lora_merged = None,
    ):
        model = _prepare_model_for_qat(
            model,
            qat_scheme,
            lora_mode = lora_mode,
            lora_default = lora_default,
            lora_merged = lora_merged,
        )
        return model

    @staticmethod
    def pre_patch():
        init_name, function = patch_llama_rope_scaling(
            model_name = "llama",
            rope_module = LlamaRotaryEmbedding,
            scaled_rope_module = LlamaLinearScalingRotaryEmbedding,
            extended_rope_module = LlamaExtendedRotaryEmbedding,
            attention_module = LlamaAttention,
            longrope_module = LongRopeRotaryEmbedding,
        )
        if init_name is not None:
            exec(function, globals())
            LlamaAttention.__init__ = eval(init_name)
        LlamaAttention.forward = LlamaAttention_fast_forward
        LlamaSdpaAttention.forward = LlamaAttention_fast_forward
        LlamaFlashAttention2.forward = LlamaAttention_fast_forward
        LlamaDecoderLayer.forward = LlamaDecoderLayer_fast_forward
        LlamaModel.forward = LlamaModel_fast_forward
        LlamaForCausalLM.forward = CausalLM_fast_forward(LlamaModel_fast_forward_inference)
        PeftModelForCausalLM.forward = PeftModel_fast_forward
        fix_prepare_inputs_for_generation(LlamaForCausalLM)

        # retain old rotary embeddings because the 4.38.0 static KV cache slows training.
        import transformers.models.llama.modeling_llama

        transformers.models.llama.modeling_llama.LlamaRotaryEmbedding = LlamaRotaryEmbedding
        transformers.models.llama.modeling_llama.LlamaLinearScalingRotaryEmbedding = (
            LlamaLinearScalingRotaryEmbedding
        )
        return

    @staticmethod
    def from_pretrained(
        model_name = "unsloth/llama-3-8b-bnb-4bit",
        max_seq_length = None,
        dtype = None,
        load_in_4bit = True,
        token = None,
        device_map = DEFAULT_DEVICE_MAP,
        # planner options apply only when device_map = "unsloth".
        device_map_planner_kwargs = None,
        rope_scaling = None,
        fix_tokenizer = True,
        model_patcher = None,
        tokenizer_name = None,
        trust_remote_code = False,
        revision = None,
        tokenizer_revision = None,
        fast_inference = False,  # uses vLLM
        gpu_memory_utilization = 0.5,
        float8_kv_cache = False,
        random_state = 3407,
        max_lora_rank = 16,
        disable_log_stats = False,
        unsloth_vllm_standby = False,
        num_labels = None,
        qat_scheme = None,
        load_in_fp8 = False,  # fp8 LoRA (True, False, 'block')
        **kwargs,
    ):
        from ._utils import _unsloth_load_begins

        _unsloth_load_begins()
        os.environ["UNSLOTH_USE_NEW_MODEL"] = "0"
        # loader.py sends full finetuning to FastModel, so this load is always LoRA. Say so, or load-time readers (packed experts, MXFP4, expert quantization) inherit an earlier full finetuning load's "1".
        os.environ["UNSLOTH_ENABLE_FULL_FINETUNING"] = "0"
        if trust_remote_code:
            if fast_inference:
                raise NotImplementedError(
                    "Unsloth: Fast inference does not support `trust_remote_code` yet."
                )
            print(
                "Unsloth: WARNING `trust_remote_code` is True.\n"
                "Are you certain you want to do remote code execution?"
            )
        if fast_inference:
            if not is_vLLM_available():
                print("Unsloth: vLLM is not installed! Will use Unsloth inference!")
                fast_inference = False
            if DEVICE_TYPE == "cuda":
                major_version, minor_version = torch.cuda.get_device_capability()
                if major_version < 7:
                    print(
                        "Unsloth: vLLM does not work on older GPUs - will switch to Unsloth inference!"
                    )
                    fast_inference = False
            elif DEVICE_TYPE == "hip":
                fast_inference = True
            if unsloth_vllm_standby and os.environ.get("UNSLOTH_VLLM_STANDBY", "0") == "0":
                raise RuntimeError(
                    "Unsloth: `unsloth_vllm_standby` is True, but  environment variable `UNSLOTH_VLLM_STANDBY` is not set to 1!"
                )
            # vLLM fetches its default branch, so pinning only config and tokenizer mixes refs.
            if _vllm_will_load_weights(fast_inference, num_labels) and revision is not None:
                logger.warning_once(
                    f"Unsloth: Ignoring revision = `{revision}` since vLLM loads weights from "
                    "the default branch. Use `fast_inference = False` to load a pinned revision."
                )
                revision = None
                tokenizer_revision = None

        if tokenizer_revision is None and tokenizer_name in (None, model_name):
            # A direct call, or a wrapper forwarding only `revision`, leaves this unset.
            tokenizer_revision = revision

        token = hf_login(token)
        if model_patcher is None:
            model_patcher = FastLlamaModel
        SUPPORTS_BFLOAT16 = is_bfloat16_supported()

        gpu_stats_name, gpu_stats_snippet, max_memory = get_device_stats()

        try:
            vllm_version = f" vLLM: {importlib_version('vllm')}."
        except:
            vllm_version = ""

        statistics = (
            f"==((====))==  Unsloth {__version__}: Fast {model_patcher.__name__[4:-5]} patching. Transformers: {transformers_version}.{vllm_version}\n"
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

        _restore_uncompiled_transformers_classes(model_patcher)
        snapshot = _snapshot_transformers_modules(model_patcher)
        model_patcher.pre_patch()
        _record_pre_patch_changes(snapshot)
        _gate_pre_patch_to_unsloth_models(snapshot)
        # A download counter, to see whether environments are breaking or HF is down.
        get_statistics(kwargs.get("local_files_only", False))

        if dtype is None:
            dtype = torch.float16 if not SUPPORTS_BFLOAT16 else torch.bfloat16
        # XPU runs an explicit bf16 request (emulated if need be), as before the native-bf16 probe.
        elif dtype == torch.bfloat16 and not SUPPORTS_BFLOAT16 and not xpu_keeps_explicit_bf16():
            logger.warning_once("Device does not support bfloat16. Will change to float16.")
            dtype = torch.float16
        if (
            dtype == torch.bfloat16
            and DEVICE_TYPE == "xpu"
            and _vllm_will_load_weights(fast_inference, num_labels)
            and xpu_vllm_refuses_bf16()
        ):
            # No forced-float32 check here: this path never sets UNSLOTH_FORCE_FLOAT32, so the env
            # var only holds what an earlier FastModel load left behind.
            logger.warning_once(
                "Unsloth: vLLM does not accept bfloat16 on this Intel GPU. Will change to float16."
            )
            dtype = torch.float16

        assert dtype == torch.float16 or dtype == torch.bfloat16 or dtype == torch.float32

        # Pop a user config so HF does not receive it again via **kwargs beside our config= (duplicate kwarg).
        user_config = kwargs.pop("config", None)
        offload_layers = legacy_offload_layers(kwargs, kwargs.pop("offload_layers", None))
        _offload_layers_requested = offload_layers
        _quantization_config_requested = kwargs.get("quantization_config")
        offload_embedding = kwargs.pop("offload_embedding", False)
        if offload_embedding and fast_inference:
            if offload_embedding != OFFLOAD_EMBEDDING_AUTO:
                print(
                    "Unsloth: Not offloading embeddings; incompatible with fast_inference (vLLM)."
                )
            offload_embedding = False
        _offload_embedding_mode = offload_embedding
        # None: no memory plan; True / False: the block swap planner decided.
        _embedding_needed = None
        if offload_layers and kwargs.get("state_dict") is not None:
            offload_layers = refuse_block_swap_load(
                offload_layers,
                "does not take a state_dict; save it as a safetensors checkpoint and load that.",
            )
        if offload_layers and kwargs.get("quantization_config") is not None:
            offload_layers = refuse_block_swap_load(
                offload_layers,
                "does not take a quantization_config; pass load_in_4bit = True instead.",
            )
        if offload_layers and (kwargs.get("gguf_file") or kwargs.get("use_safetensors") is False):
            offload_layers = refuse_block_swap_load(
                offload_layers,
                "needs a safetensors checkpoint; it does not support gguf_file or use_safetensors = False.",
            )
        if user_config is not None:
            model_config = user_config
            # A remapped prequantized repo needs its quantization_config, or 4bit weights load without quant state.
            if getattr(model_config, "quantization_config", None) is None:
                _checkpoint_config = AutoConfig.from_pretrained(
                    model_name,
                    token = token,
                    attn_implementation = "sdpa",
                    revision = _resolved_revision(model_name, revision, token),
                )
                _checkpoint_quant = getattr(_checkpoint_config, "quantization_config", None)
                if _checkpoint_quant is not None:
                    model_config.quantization_config = _checkpoint_quant
        else:
            model_config = AutoConfig.from_pretrained(
                model_name,
                token = token,
                attn_implementation = "sdpa",
                revision = _resolved_revision(model_name, revision, token),
            )
        model_config.model_name = model_name
        _fp8_backfilled = backfill_fp8_modules_to_convert(
            model_config,
            model_name,
            token,
            revision,
            local_files_only = kwargs.get("local_files_only", False),
            subfolder = kwargs.get("subfolder"),
            cache_dir = kwargs.get("cache_dir"),
            variant = kwargs.get("variant"),
        )
        model_max_seq_length = model_config.max_position_embeddings

        verify_fp8_support_if_applicable(
            model_config, fast_inference = _vllm_will_load_weights(fast_inference, num_labels)
        )

        # Check if RoPE Scaling is even allowed
        model_function = MODEL_FOR_CAUSAL_LM_MAPPING[model_config.__class__]
        IS_FALCON_H1 = model_config.model_type.startswith("falcon_h1")

        preferred_attn_impl = resolve_attention_implementation(
            model_function, model_config, dtype = dtype
        )

        # Prefetch after the model-class check so bad repos fail early, and at the load revision or it downloads twice
        _prefetched = maybe_prefetch_hf_snapshot(
            model_name,
            token = token,
            revision = revision,
            cache_dir = kwargs.get("cache_dir"),
            local_files_only = kwargs.get("local_files_only", False),
            # A num_labels load still runs in-process, so it must be warmed even under fast_inference.
            fast_inference = fast_inference and num_labels is None,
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

        # Colab/Kaggle route the tokenizer to a special cache, so resolve the cache_dir it will actually use.
        from ..tokenizer_utils import (
            IS_COLAB_ENVIRONMENT,
            IS_KAGGLE_ENVIRONMENT,
            KAGGLE_TMP,
        )

        _tokenizer_repo = (
            tokenizer_name if (isinstance(tokenizer_name, str) and tokenizer_name) else model_name
        )
        _tokenizer_cache_dir = kwargs.get("cache_dir")
        if _tokenizer_cache_dir is None:
            if IS_COLAB_ENVIRONMENT:
                _tokenizer_cache_dir = "huggingface_tokenizers_cache"
            elif IS_KAGGLE_ENVIRONMENT:
                _tokenizer_cache_dir = os.path.join(KAGGLE_TMP, "huggingface_tokenizers_cache")
        # Warm the tokenizer repo into the load's cache when the base warm missed it: a distinct repo, fast_inference, or a differing cache_dir.
        _warm_tokenizer_repo = (
            isinstance(_tokenizer_repo, str)
            and bool(_tokenizer_repo)
            and (
                _tokenizer_repo != model_name
                or fast_inference
                or _tokenizer_cache_dir != kwargs.get("cache_dir")
            )
        )
        if _warm_tokenizer_repo:
            maybe_prefetch_hf_snapshot(
                _tokenizer_repo,
                token = token,
                cache_dir = _tokenizer_cache_dir,
                local_files_only = kwargs.get("local_files_only", False),
                tokenizer_only = True,
                revision = tokenizer_revision,
            )

        has_rope_scaling = False
        try:
            with open(inspect.getfile(model_function), "r", encoding = "utf-8") as file:
                has_rope_scaling = "self.config.rope_scaling" in file.read()
        except:
            pass
        has_rope_scaling = True

        # If max_seq_length is not specified, use the maximum from the config.
        if max_seq_length is None:
            max_seq_length = model_max_seq_length

        caller_rope_scaling = rope_scaling is not None
        if caller_rope_scaling:
            _rope = _rope_scaling_as_dict(rope_scaling)
            _rope_type = _rope.get("rope_type") or _rope.get("type")
            # Only static types Unsloth's rotary reproduces exactly (no seq_len-dependent dynamic or
            # longrope switch; Gemma's rotary ignores config scaling), else vLLM and training disagree.
            if model_config.model_type in ("gemma", "gemma2") or _rope_type not in (
                "linear",
                "yarn",
                "llama3",
            ):
                logger.warning_once(
                    f"Unsloth: `rope_scaling` of type {_rope_type} is not supported for "
                    f"{model_config.model_type} and is ignored."
                )
                rope_scaling = None
        if rope_scaling is not None:
            # On the config for the in-process load and in kwargs for load_vllm, else vLLM keeps the
            # checkpoint's RoPE and indexes past its cos/sin cache (#3083).
            rope_scaling = _user_rope_scaling(model_config, rope_scaling)
            assign_rope_scaling(model_config, rope_scaling)
            kwargs["rope_scaling"] = rope_scaling
        elif not caller_rope_scaling and max_seq_length > model_max_seq_length:
            factor = max_seq_length / model_max_seq_length

            if fast_inference:
                raise NotImplementedError(
                    "Unsloth: Fast inference does not yet work with automatic RoPE Scaling.\n"
                    f"{model_name} supports {model_max_seq_length} tokens; pass `rope_scaling` "
                    f"explicitly (for example YaRN) to use max_seq_length = {max_seq_length}."
                )

            # A Llama 3 GGUF keeps its scaling in rope_freqs.weight, which model_config never saw: read it first so
            # the window is widened over the native llama3 scaling (restored after the load), not linear.
            gguf_native_type = None
            if kwargs.get("gguf_file"):
                from .gguf_packed import gguf_native_rope_type
                gguf_native_type = gguf_native_rope_type(
                    model_config,
                    model_name,
                    kwargs["gguf_file"],
                    subfolder = kwargs.get("subfolder"),
                    revision = revision,
                    token = token,
                    cache_dir = kwargs.get("cache_dir"),
                    local_files_only = kwargs.get("local_files_only") or None,
                )
            linear_scaling, native_type = _extended_rope_scaling(
                model_config, factor, gguf_native_type
            )
            if linear_scaling is not None:
                logger.warning_once(
                    f"Unsloth: {model_name} can only handle sequence lengths of at most "
                    f"{model_max_seq_length}.\nBut with kaiokendev's RoPE scaling of "
                    f"{round(factor, 3)}, it can be magically be extended to "
                    f"{max_seq_length}!"
                )
                if not has_rope_scaling:
                    raise RuntimeError(
                        f"However, {model_name} doesn't support RoPE Scaling!\n"
                        "Please file a feature request at https://github.com/unslothai/unsloth."
                    )
                kwargs["rope_scaling"] = linear_scaling
            else:
                # Native llama3 scaling already handles long context; just widen the window.
                logger.warning_once(
                    f"Unsloth: extending {model_name} to {max_seq_length} using its native "
                    f"{native_type} RoPE scaling."
                )

        from .loader_utils import (
            check_and_disable_bitsandbytes_loading,
            gptq_trainable_quantization_config,
            quantization_config_selects_bnb_4bit,
            sync_unsloth_model_name_bnb_flags,
        )
        from unsloth_zoo.utils import get_quant_type

        load_in_8bit = kwargs.get("load_in_8bit", False)

        # The loader passes load_in_4bit=False with an explicit config, so a bnb 4-bit config is the request.
        _user_quantization_config = kwargs.get("quantization_config", None)
        _explicit_bnb_4bit = _user_quantization_config is not None and (
            quantization_config_selects_bnb_4bit(_user_quantization_config)
        )
        _checked_4bit, _checked_8bit, _ckpt_quant_method = check_and_disable_bitsandbytes_loading(
            model_config,
            load_in_4bit = load_in_4bit or _explicit_bnb_4bit,
            load_in_8bit = load_in_8bit,
            # vLLM reads packed checkpoints itself; a num_labels load stays in-process even with fast_inference.
            requantize_packed = not _vllm_will_load_weights(fast_inference, num_labels)
            # A caller's own quantizer must stay authoritative: only a bitsandbytes 4-bit one consumes the plan.
            and quantization_config_selects_bnb_4bit(_user_quantization_config),
            rewrite_modelopt = not _vllm_will_load_weights(fast_inference, num_labels),
            token = token,
            model_name = model_name,
            revision = revision,
            # vLLM reads the checkpoint itself, so it cannot take the in-process fp8 -> 4bit route.
            allow_fp8_to_nf4 = not _vllm_will_load_weights(fast_inference, num_labels),
            hub_kwargs = {
                "cache_dir": kwargs.get("cache_dir"),
                "subfolder": kwargs.get("subfolder"),
                "local_files_only": kwargs.get("local_files_only", False),
            },
        )
        # A pre-quantized checkpoint left unarmed for vLLM must not reach vLLM as a bitsandbytes load.
        if not (_explicit_bnb_4bit and _checked_4bit):
            load_in_4bit, load_in_8bit = _checked_4bit, _checked_8bit
        # vLLM reads the checkpoint itself and picks its own GPTQ kernel.
        if not _vllm_will_load_weights(fast_inference, num_labels):
            _gptq_config = gptq_trainable_quantization_config(
                model_config, _user_quantization_config
            )
            if _gptq_config is not None:
                kwargs["quantization_config"] = _gptq_config
        if offload_layers and load_in_8bit:
            offload_layers = refuse_block_swap_load(
                offload_layers, "supports 16-bit and 4-bit loads, not load_in_8bit."
            )
        if offload_layers and _ckpt_quant_method not in (None, "bitsandbytes"):
            # The host tail is rebuilt as dense or bnb 4-bit layers; packed formats would not survive it.
            offload_layers = refuse_block_swap_load(
                offload_layers,
                f"does not support {_ckpt_quant_method} checkpoints; use a bitsandbytes or 16-bit checkpoint.",
            )
        from .modelopt_fp8 import (
            keep_fp8_scale_names_on_save,
            move_config_overrides_onto_config,
            keep_task_heads_unquantized,
            modelopt_planner_quantization_config,
            modelopt_rewritten,
            pop_modelopt_key_mapping,
        )

        from .fp8_to_nf4 import (
            disarm_fp8_to_nf4,
            fp8_to_nf4_armed,
            fp8_to_nf4_planner_quantization_config,
        )

        # The fp8 config was parked on model_config, so the load must be handed this config.
        _fp8_to_nf4 = fp8_to_nf4_armed(model_config)
        _modelopt_rewritten = modelopt_rewritten(model_config)
        if _modelopt_rewritten:
            verify_fp8_support_if_applicable(
                model_config, fast_inference = _vllm_will_load_weights(fast_inference, num_labels)
            )
        if _modelopt_rewritten and num_labels is not None:
            keep_task_heads_unquantized(model_config, AutoModelForSequenceClassification)
        pop_modelopt_key_mapping(model_config, kwargs)
        # Correct UNSLOTH_MODEL_NAME's bnb tokens once the effective bnb state is known; the per-load env predates remap or disable. gpt-oss only.
        sync_unsloth_model_name_bnb_flags(load_in_4bit, load_in_8bit)

        # num_labels swaps lm_head for `score`, so dispatch_model would refuse the planner's map.
        _planner_skip_reason = None
        if user_config is not None:
            _planner_skip_reason = (
                "a caller-supplied config may not describe the repo the planner rebuilds"
            )
        if _planner_skip_reason is None and num_labels is not None:
            _planner_skip_reason = (
                planner_class_mismatch_reason(
                    resolve_model_class(
                        AutoModelForSequenceClassification,
                        model_config,
                        trust_remote_code = trust_remote_code,
                    ),
                    planner_model_class(model_config, trust_remote_code = trust_remote_code),
                )
                or "num_labels loads a task head the repo config does not describe"
            )

        # Prequantized bnb checkpoints are sized by their own config.json, which the plan cannot see; only
        # mamba out_proj stacks are large enough to refuse over (MoE routers fit the 256 MiB margin).
        if _planner_skip_reason is None and IS_FALCON_H1 and _ckpt_quant_method == "bitsandbytes":
            _bundled = getattr(model_config, "quantization_config", None)
            _bundled_skip = (
                _bundled.get("llm_int8_skip_modules")
                if isinstance(_bundled, dict)
                else getattr(_bundled, "llm_int8_skip_modules", None)
            ) or []
            if not all(_m in _bundled_skip for _m in ("mamba", "out_proj")):
                _planner_skip_reason = (
                    "this prequantized checkpoint does not bundle the mamba exclusions the "
                    "load adds, so the plan would size dense weights at 4bit"
                )

        if offload_layers and (fast_inference or num_labels is not None):
            offload_layers = refuse_block_swap_load(
                offload_layers, "does not support fast_inference or classification heads."
            )
        _ddp_auto_swap = False
        _expert_lora_note = None
        _expert_lora_rank = None
        _auto_depth = None
        # Capture "auto" before resolve_auto_block_swap below rewrites offload_layers into a count.
        _offload_layers_auto = offload_layers == "auto"
        if offload_layers == "auto":
            _ddp_auto_swap = ddp_auto_block_swap_launch(requested_device_map(device_map))
            offload_layers, device_map, _embedding_needed = resolve_auto_block_swap(
                requested_device_map(device_map),
                model_name,
                max_seq_length = max_seq_length,
                offload_embedding = bool(offload_embedding) and num_labels is None,
                planner_kwargs = planner_kwargs_with_max_memory(device_map_planner_kwargs, kwargs),
                skip_reason = _planner_skip_reason,
                **planner_config_overrides(kwargs),
                token = token,
                trust_remote_code = trust_remote_code,
                **planner_hub_kwargs(kwargs),
                revision = revision,
                **add_dtype_kwargs(dtype),
                **planner_quantization_kwargs(
                    **compressed_tensors_planner_quantization(
                        model_config,
                        load_in_4bit,
                        load_in_8bit,
                        kwargs.get("quantization_config", None),
                    ),
                    rewritten_quantization_config = modelopt_planner_quantization_config(model_config)
                    if _modelopt_rewritten
                    else fp8_to_nf4_planner_quantization_config(
                        model_config,
                        SKIP_QUANTIZATION_MODULES + (["out_proj"] if IS_FALCON_H1 else []),
                    ),
                    extra_skip_modules = ["out_proj"] if IS_FALCON_H1 else None,
                ),
            )
            _ddp_auto_swap = _ddp_auto_swap and _embedding_needed is not None
            _expert_lora_note = auto_plan_expert_lora_note()
            _expert_lora_rank = auto_plan_expert_lora_rank() or 0
            _auto_depth = auto_block_swap_last_depth()
            if _ddp_auto_swap:
                # DDP refuses a CPU parameter.
                offload_embedding = _offload_embedding_mode = False
        # Here, not in loader.py: its mapper can swap the repo, so plan the resolved name.
        device_map = resolve_unsloth_device_map(
            requested_device_map(device_map),
            model_name,
            fast_inference = fast_inference,
            planner_kwargs = planner_kwargs_with_max_memory(device_map_planner_kwargs, kwargs),
            skip_reason = _planner_skip_reason,
            # Re-quantized packed checkpoint: config.json would size it as compressed-tensors and refuse bnb flags.
            planner_config = compressed_tensors_prepared_config(model_config),
            planner_config_reason = "this unsloth_zoo cannot plan from the prepared config of a re-quantized checkpoint",
            # Packed GGUF layers stay GGUF blocks; a model rebuilt from the config would size them dense.
            planner_inputs = (
                lambda: _gguf_packed_planner_inputs(
                    model_name,
                    kwargs.get("gguf_file"),
                    model_config,
                    dtype if isinstance(dtype, torch.dtype) else None,
                    dict(
                        subfolder = kwargs.get("subfolder"),
                        revision = revision,
                        token = token,
                        cache_dir = kwargs.get("cache_dir"),
                        local_files_only = kwargs.get("local_files_only") or None,
                    ),
                )
            )
            if kwargs.get("gguf_file") and kwargs.get("gguf_packed")
            else None,
            **planner_config_overrides(kwargs),
            token = token,
            trust_remote_code = trust_remote_code,
            **planner_hub_kwargs(kwargs),
            revision = revision,
            # The dtype the load gets, not the checkpoint's; planning the wrong one mis-sizes weights 2x.
            **add_dtype_kwargs(dtype),
            # The caller's own config, still untouched in kwargs, overrides these flags; loader.py clears them whenever it forwards one.
            **planner_quantization_kwargs(
                **compressed_tensors_planner_quantization(
                    model_config,
                    load_in_4bit,
                    load_in_8bit,
                    kwargs.get("quantization_config", None),
                ),
                rewritten_quantization_config = modelopt_planner_quantization_config(model_config)
                if _modelopt_rewritten
                else fp8_to_nf4_planner_quantization_config(
                    model_config,
                    SKIP_QUANTIZATION_MODULES + (["out_proj"] if IS_FALCON_H1 else []),
                ),
                # The same extra the bnb config below adds.
                extra_skip_modules = ["out_proj"] if IS_FALCON_H1 else None,
            ),
        )

        bnb_config = None
        _ckpt_qcfg = getattr(model_config, "quantization_config", None)

        if load_in_4bit:
            llm_int8_skip_modules = SKIP_QUANTIZATION_MODULES.copy()
            if IS_FALCON_H1:
                # out_proj cannot be quantized due to mamba kernels; see tiiuae/Falcon-H1#13 (comment 2918671274).
                llm_int8_skip_modules.append("out_proj")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit = True,
                bnb_4bit_use_double_quant = True,
                bnb_4bit_quant_type = "nf4",
                bnb_4bit_compute_dtype = dtype,
                llm_int8_skip_modules = llm_int8_skip_modules,
            )
            if fsdp2_requested():
                # FSDP2 packed 4-bit needs float storage; compute dtype makes its cast a no-op.
                set_fsdp2_quant_storage(bnb_config, dtype)
            # Pre-quantized checkpoints use the quantization_config baked into config.json, ignoring our
            # runtime BitsAndBytesConfig, so merge our skip list into it to keep task heads like `score` in
            # compute dtype (#5027).
            if _ckpt_quant_method == "bitsandbytes" and _ckpt_qcfg is not None:
                if isinstance(_ckpt_qcfg, dict):
                    _ckpt_skip = list(_ckpt_qcfg.get("llm_int8_skip_modules") or [])
                    for _m in llm_int8_skip_modules:
                        if _m not in _ckpt_skip:
                            _ckpt_skip.append(_m)
                    _ckpt_qcfg["llm_int8_skip_modules"] = _ckpt_skip
                else:
                    _ckpt_skip = list(getattr(_ckpt_qcfg, "llm_int8_skip_modules", None) or [])
                    for _m in llm_int8_skip_modules:
                        if _m not in _ckpt_skip:
                            _ckpt_skip.append(_m)
                    try:
                        _ckpt_qcfg.llm_int8_skip_modules = _ckpt_skip
                    except Exception:
                        pass

        # RoPE Scaling's max_position_embeddings must be updated; see togethercomputer/LLaMA-2-7B-32K discussion 12.
        max_position_embeddings = max(max_seq_length, model_max_seq_length)
        kwargs.pop("attn_implementation", None)  # No need since we auto call it

        # Must not be None (HF now checks for the config); a BitsAndBytesConfig passed by the caller stays authoritative
        if load_in_4bit and not _explicit_bnb_4bit:
            kwargs["quantization_config"] = bnb_config

        kwargs = add_dtype_kwargs(dtype, kwargs)
        kwargs = gguf_dequantize_kwargs(kwargs)

        if offload_layers:
            import copy as _copy

            # Trim a copy: HF deep-copies config= anyway, so a trimmed caller config would stay short.
            model_config = _copy.deepcopy(model_config)
        _block_swap_saved = trim_config_for_block_swap(model_config, offload_layers)
        _undo_block_swap_keys = skip_swapped_checkpoint_keys(
            _block_swap_saved, model_config.num_hidden_layers
        )

        _gguf_embedding_to_host = bool(offload_embedding) and not _is_distributed()
        raise_handler = RaiseUninitialized()
        try:
            if num_labels is not None:
                # Transformers 5.x @strict configs reject unexpected kwargs, so set them on the config instead.
                set_task_config_attr(model_config, "num_labels", num_labels)
                if max_position_embeddings is not None:
                    model_config.max_position_embeddings = max_position_embeddings
                # Pop config-level attrs that would be rejected by @strict model init.
                for _cfg_key in ("id2label", "label2id", "rope_scaling"):
                    _cfg_val = kwargs.pop(_cfg_key, None)
                    if _cfg_val is not None:
                        if _cfg_key in ("id2label", "label2id"):
                            set_task_config_attr(model_config, _cfg_key, _cfg_val)
                        else:
                            setattr(model_config, _cfg_key, _cfg_val)
                try:
                    with sync_load_when_quantizing(kwargs.get("quantization_config"), model_config):
                        model = AutoModelForSequenceClassification.from_pretrained(
                            model_name,
                            config = model_config,
                            device_map = device_map,
                            token = token,
                            trust_remote_code = trust_remote_code,
                            attn_implementation = preferred_attn_impl,
                            revision = _resolved_revision(
                                model_name,
                                revision,
                                token,
                                kwargs.get("local_files_only", False),
                                kwargs.get("cache_dir"),
                            ),
                            **kwargs,
                        )
                finally:
                    disarm_fp8_to_nf4(model_config)
                # Task head must be a floating dtype; guard against any load path that leaves it in integer storage.
                for _head_name in ("score", "classifier", "qa_outputs"):
                    _head = getattr(model, _head_name, None)
                    if (
                        _head is not None
                        and hasattr(_head, "weight")
                        and not _head.weight.is_floating_point()
                    ):
                        _head.to(dtype)
                warn_if_bitsandbytes_quantized_nothing(
                    model, kwargs.get("quantization_config", None), model_name
                )
                check_mixed_gpu_placement(model, dtype)
                # Attach dispatch hooks for bnb multi-device loads. The hooks stand aside only when vLLM
                # owns the weights, which it never does here: vLLM has no classification head, so this
                # branch loaded the weights in-process even though the caller asked for fast_inference.
                from unsloth.models.vision import _attach_bnb_multidevice_hooks
                from unsloth.models._remote_code_buffers import (
                    restore_remote_code_non_persistent_buffers,
                )

                # transformers 5 leaves remote code's non-persistent buffers (RoPE inv_freq) uninitialised.
                restore_remote_code_non_persistent_buffers(model)
                _attach_bnb_multidevice_hooks(
                    model,
                    load_in_4bit = load_in_4bit,
                    load_in_8bit = kwargs.get("load_in_8bit", False),
                    offload_embedding = False,
                    fast_inference = _vllm_will_load_weights(fast_inference, num_labels),
                )
                # Re-apply block-fp8 weight_scale_inv tensors transformers dropped on load, from the same revision.
                _restore_dropped_fp8_scales(
                    model,
                    model_name,
                    local_files_only = kwargs.get("local_files_only", False),
                    token = token,
                    revision = revision,
                    subfolder = kwargs.get("subfolder"),
                    cache_dir = kwargs.get("cache_dir"),
                    variant = kwargs.get("variant"),
                    dtype = dtype,
                )
                _prepare_compressed_tensors_model(model)
                quantize_moe_experts_if_requested(model, load_in_fp8 = load_in_fp8)
            elif not fast_inference:
                # Re-quantized packed checkpoint: use model_config (quant config dropped), not config.json.
                from .compressed_tensors_bnb import UNSLOTH_COMPRESSED_TENSORS_ATTR

                _ct_requant = (
                    getattr(model_config, UNSLOTH_COMPRESSED_TENSORS_ATTR, None) is not None
                )
                if (
                    user_config is not None
                    or _modelopt_rewritten
                    or _ct_requant
                    or _fp8_to_nf4
                    or _block_swap_saved is not None
                    # Backfilled modules_to_convert lives only on model_config.
                    or _fp8_backfilled
                ):
                    # Transformers 5.x @strict init rejects extra kwargs alongside config=, so set overrides on the config instead.
                    if max_position_embeddings is not None:
                        model_config.max_position_embeddings = max_position_embeddings
                    _rope_scaling = kwargs.pop("rope_scaling", None)
                    if _rope_scaling is not None:
                        assign_rope_scaling(model_config, _rope_scaling)
                    if (
                        _modelopt_rewritten or _fp8_to_nf4 or _fp8_backfilled
                    ) and user_config is None:
                        move_config_overrides_onto_config(model_config, kwargs)
                    try:
                        with (
                            sync_load_when_quantizing(
                                kwargs.get("quantization_config"), model_config
                            ),
                            gguf_input_embedding_on_host(_gguf_embedding_to_host),
                        ):
                            model = AutoModelForCausalLM.from_pretrained(
                                model_name,
                                config = model_config,
                                device_map = device_map,
                                token = token,
                                trust_remote_code = trust_remote_code,
                                attn_implementation = preferred_attn_impl,
                                revision = _resolved_revision(
                                    model_name,
                                    revision,
                                    token,
                                    kwargs.get("local_files_only", False),
                                    kwargs.get("cache_dir"),
                                ),
                                **kwargs,
                            )
                    finally:
                        # The load deep-copied the config; give the caller's object its fp8 block back.
                        disarm_fp8_to_nf4(model_config)
                else:
                    with (
                        sync_load_when_quantizing(kwargs.get("quantization_config"), model_config),
                        gguf_input_embedding_on_host(_gguf_embedding_to_host),
                    ):
                        model = AutoModelForCausalLM.from_pretrained(
                            model_name,
                            device_map = device_map,
                            token = token,
                            max_position_embeddings = max_position_embeddings,
                            trust_remote_code = trust_remote_code,
                            attn_implementation = preferred_attn_impl,
                            revision = _resolved_revision(
                                model_name,
                                revision,
                                token,
                                kwargs.get("local_files_only", False),
                                kwargs.get("cache_dir"),
                            ),
                            **kwargs,
                        )
                warn_if_bitsandbytes_quantized_nothing(
                    model, kwargs.get("quantization_config", None), model_name
                )
                check_mixed_gpu_placement(model, dtype)
                from unsloth.models.vision import _attach_bnb_multidevice_hooks
                from unsloth.models._remote_code_buffers import (
                    restore_remote_code_non_persistent_buffers,
                )

                # transformers 5 leaves remote code's non-persistent buffers (RoPE inv_freq) uninitialised.
                restore_remote_code_non_persistent_buffers(model)
                _attach_bnb_multidevice_hooks(
                    model,
                    load_in_4bit = load_in_4bit,
                    load_in_8bit = kwargs.get("load_in_8bit", False),
                    offload_embedding = False,
                    fast_inference = False,
                )
                # Re-apply block-fp8 weight_scale_inv tensors transformers dropped on load, from the same revision.
                _restore_dropped_fp8_scales(
                    model,
                    model_name,
                    local_files_only = kwargs.get("local_files_only", False),
                    token = token,
                    revision = revision,
                    subfolder = kwargs.get("subfolder"),
                    cache_dir = kwargs.get("cache_dir"),
                    variant = kwargs.get("variant"),
                    dtype = dtype,
                )
                _prepare_compressed_tensors_model(model)
                quantize_moe_experts_if_requested(model, load_in_fp8 = load_in_fp8)
                if fsdp2_requested():
                    prepare_fsdp2_qlora(model, dtype)
                model.fast_generate = make_fast_generate_wrapper(model.generate)
                model.fast_generate_batches = None
            else:
                from .loader_utils import refuse_fast_inference_use_async

                refuse_fast_inference_use_async(kwargs.get("use_async", False))
                from unsloth_zoo.vllm_utils import (
                    load_vllm,
                    get_vllm_state_dict,
                    convert_vllm_to_huggingface,
                    generate_batches,
                )

                fp8_mode = None
                if load_in_fp8 != False:
                    fp8_mode = _get_fp8_mode_and_check_settings(
                        load_in_fp8,
                        fast_inference,
                    )

                from .loader_utils import refuse_fast_inference_load_in_8bit

                refuse_fast_inference_load_in_8bit(
                    load_in_8bit,
                    model_config,
                    kwargs.get("quantization_config", None),
                )

                allowed_args = inspect.getfullargspec(load_vllm).args
                _vllm_model_name = resolve_vllm_model_path(
                    model_name,
                    token,
                    revision = revision,
                    cache_dir = kwargs.get("cache_dir"),
                    local_files_only = kwargs.get("local_files_only", False),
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
                    enable_lora = True,
                    max_lora_rank = max_lora_rank,
                    disable_log_stats = disable_log_stats,
                    use_bitsandbytes = load_in_4bit,
                    unsloth_vllm_standby = unsloth_vllm_standby,
                    fp8_mode = fp8_mode,
                )
                for allowed_arg in allowed_args:
                    if allowed_arg not in load_vllm_kwargs and allowed_arg in kwargs:
                        load_vllm_kwargs[allowed_arg] = kwargs[allowed_arg]
                pass
                from .tp_vllm import vllm_tensor_parallel_kwargs

                load_vllm_kwargs.update(vllm_tensor_parallel_kwargs(allowed_args))

                llm = load_vllm(**load_vllm_kwargs)
                if os.environ.get("UNSLOTH_MEMORY_REPORT", "0") != "0":
                    from unsloth.utils.run_report import report_memory
                    report_memory("vLLM init", llm)

                _, quant_state_dict = get_vllm_state_dict(
                    llm,
                    config = model_config,
                    load_in_fp8 = load_in_fp8,
                )
                model = convert_vllm_to_huggingface(
                    quant_state_dict, model_config, dtype, bnb_config
                )
                if getattr(model, "_unsloth_vllm_nvfp4_layers", 0):
                    # NVFP4 layers hold vLLM's kept compressed-tensors tensors: run them W4A16 like a plain load.
                    _prepare_compressed_tensors_model(model)
                # The rebuilt model takes the checkpoint's config, so put the caller's RoPE back for saving.
                if rope_scaling is not None:
                    assign_rope_scaling(model.config, rope_scaling)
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
            _undo_block_swap_keys()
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

        # Counteract saved tokenizers.
        tokenizer_name = model_name if tokenizer_name is None else tokenizer_name
        # Route the tokenizer load to the custom cache_dir the prefetch warmed.
        _tokenizer_cache_kwargs = {}
        if kwargs.get("cache_dir") is not None:
            _tokenizer_cache_kwargs["cache_dir"] = kwargs["cache_dir"]
        tokenizer = load_correct_tokenizer(
            tokenizer_name = tokenizer_name,
            model_max_length = max_position_embeddings,
            padding_side = "right",
            token = token,
            trust_remote_code = trust_remote_code,
            fix_tokenizer = fix_tokenizer,
            revision = tokenizer_revision,
            config = getattr(model, "config", None),
            # Only for the GGUF's own repo: a separate tokenizer_name has no GGUF to read.
            gguf_file = kwargs.get("gguf_file") if tokenizer_name == model_name else None,
            local_files_only = kwargs.get("local_files_only", False),
            **_tokenizer_cache_kwargs,
        )

        _mark_new_model_path(model, False)
        mark_unsloth_fast_path(model)
        model, tokenizer = patch_tokenizer(model, tokenizer)
        model, tokenizer = model_patcher.post_patch(model, tokenizer, correct_dtype = dtype)
        install_accelerate_onload(model)
        set_deepspeed_moe_leaf_modules(model)
        mark_auto_offload_for_ddp(model, _ddp_auto_swap)
        remember_offload_max_memory(
            model, planner_kwargs_with_max_memory(device_map_planner_kwargs, kwargs)
        )
        if _expert_lora_note:
            setattr(model, EXPERT_LORA_NOTE_ATTR, _expert_lora_note)
        if _expert_lora_rank is not None:
            setattr(model, EXPERT_LORA_RANK_ATTR, _expert_lora_rank)
        attach_offload_layers(
            model,
            _block_swap_saved,
            model_name,
            dtype,
            load_in_4bit,
            # The load's own skip list: Falcon-H1 adds out_proj, which its mamba kernels need unquantized.
            skip_modules = llm_int8_skip_modules if load_in_4bit else SKIP_QUANTIZATION_MODULES,
            prefetch_depth = planned_prefetch_depth(device_map_planner_kwargs, _auto_depth),
            auto = _offload_layers_auto,
            token = token,
            revision = revision,
            cache_dir = kwargs.get("cache_dir"),
            local_files_only = kwargs.get("local_files_only", False),
            subfolder = kwargs.get("subfolder"),
            variant = kwargs.get("variant"),
        )
        if (
            _offload_layers_auto
            and _embedding_needed is not None
            and not _ddp_auto_swap
            and not _is_distributed()
            and getattr(model, "_unsloth_block_swap", None) is None
        ):
            # "auto" planned no layer; the trainer still re-plans for its real batch (get_peft_model drops this
            # mark when gradient checkpointing is off).
            model._unsloth_offload_layers_auto = planned_prefetch_depth(
                device_map_planner_kwargs, _auto_depth
            )
        # "auto" moves it only when memory is tight (block swap plan or free VRAM vs the step reserve); True always does.
        model._unsloth_offload_embedding_mode = (
            _offload_embedding_mode if num_labels is None else False
        )
        if num_labels is None and settle_gguf_host_embedding(
            model, offload_embedding, max_seq_length, needed = _embedding_needed
        ):
            pass
        elif num_labels is not None:
            pass
        elif offload_embedding == OFFLOAD_EMBEDDING_AUTO:
            if _embedding_needed:
                _offload_embedding_for_room(model, require_frozen = False)
            elif _embedding_needed is None:
                offload_embedding_if_tight(model, max_seq_length, at_load = True)
        elif offload_embedding:
            if _resolve_offload_embedding(model, offload_embedding):
                offload_input_embedding(model)
            else:
                _offload_embedding_for_room(model, require_frozen = False)

        for idx, layer in enumerate(model.model.layers):
            layer.self_attn.apply_qkv = original_apply_qkv
            layer.self_attn.apply_o = original_apply_o

        from transformers.trainer import Trainer

        try:
            if Trainer._inner_training_loop.__name__ != "_fast_inner_training_loop":
                inner_training_loop = inspect.getsource(Trainer._inner_training_loop)
                Trainer._original_training_loop = inner_training_loop
            else:
                inner_training_loop = Trainer._original_training_loop
        except:
            raise RuntimeError("Unsloth: Unsuccessfully patched inner_training_loop")

        start = re.search(r"logger\.info\([\"\'].+?Running training", inner_training_loop).span(0)[
            0
        ]
        end = inner_training_loop.find("\n\n", start)
        original_debug = inner_training_loop[start:end]
        spaces = re.search(r"\n([\s\t]{1,})", original_debug).group(0)[1:]
        front_spaces = re.match(r"([\s\t]{1,})", inner_training_loop).group(0)

        # Cannot use a backslash escape (SyntaxWarning in Python 3.12), so use chr(92).
        debug_info = """debug_info = \\
        f"==((====))==  Unsloth - 2x faster free finetuning | Num GPUs used = {len(set(p.device for p in model.parameters()))}\\n"\\
        f"   {chr(92)}{chr(92)}   /|    Num examples = {num_examples:,} | Num Epochs = {num_train_epochs:,} | Total steps = {max_steps:,}\\n"\\
        f"O^O/ {chr(92)}_/ {chr(92)}    Batch size per device = {self._train_batch_size:,} | Gradient accumulation steps = {args.gradient_accumulation_steps}\\n"\\
        f"{chr(92)}        /    Data Parallel GPUs = {args.world_size} | Total batch size ({self._train_batch_size} x {args.gradient_accumulation_steps} x {args.world_size}) = {total_train_batch_size:,}\\n"\\
        f' "-____-"     Trainable parameters = {get_model_param_count(model, trainable_only=True):,} of {get_model_param_count(model):,} ({get_model_param_count(model, trainable_only=True)/get_model_param_count(model)*100:.2f}% trained)'
        logger.warning(debug_info)
        import gc
        for _ in range(3):
            gc.collect()
            clean_gpu_cache()"""

        debug_info = debug_info.split("\n")
        debug_info = "\n".join([debug_info[0]] + [spaces + x[8:] for x in debug_info[1:]])
        inner_training_loop = inner_training_loop.replace(original_debug, debug_info)

        debug_info = """n_total_devices = total_train_batch_size // \\
            args.gradient_accumulation_steps // self._train_batch_size
        if n_total_devices > 1:
            logger.warning_once('Unsloth is running with multi GPUs - the effective batch size is multiplied by ' + str(n_total_devices))
        debug_info ="""
        debug_info = debug_info.split("\n")
        debug_info = "\n".join([debug_info[0]] + [spaces + x[8:] for x in debug_info[1:]])
        inner_training_loop = inner_training_loop.replace("debug_info =", debug_info, 1)
        # transformers <= 4.57 keeps the window loop in _inner_training_loop.
        from ._ga_window_sync import sync_short_accumulation_windows

        inner_training_loop = sync_short_accumulation_windows(inner_training_loop)

        front_spaces = re.match(r"[\t\s]{1,}", inner_training_loop).group(0)
        inner_training_loop = re.sub(
            r"^" + front_spaces, "", inner_training_loop, flags = re.MULTILINE
        )
        inner_training_loop = inner_training_loop.replace(
            "train_dataloader = tpu_spmd_dataloader(train_dataloader)",
            "raise RuntimeError('Unsloth: TPUs are not yet supported!')",
        )
        inner_training_loop = inner_training_loop.replace(
            "_inner_training_loop",
            "_fast_inner_training_loop",
            1,
        )
        inner_training_loop = inner_training_loop.replace(
            "is_torch_tpu_available()",
            "False",
        )
        # Plain Trainer.train() lacks the stray-forward cache reset; a grad-enabled probe would poison the Dynamo cache
        inner_training_loop = inner_training_loop.replace(
            "self.accelerator.free_memory()",
            "self.accelerator.free_memory()\n"
            "    try:\n"
            "        from unsloth.models._utils import _unsloth_reset_stray_compile_cache as _unsloth_reset_cc\n"
            "        _unsloth_reset_cc(self)\n"
            "    except Exception as _e:\n"
            "        if type(_e).__name__ == 'UnsupportedBf16PlacementError': raise\n"
            "    try:\n"
            "        from unsloth.models._utils import _unsloth_non_blocking_batches\n"
            "        _unsloth_non_blocking_batches(self)\n"
            "    except Exception: pass\n"
            "    try:\n"
            "        from unsloth.models._utils import _unsloth_resume_data_guard\n"
            "        _unsloth_resume_data_guard(self, resume_from_checkpoint)\n"
            "    except Exception: pass",
            1,
        )
        namespace = trainer_source_namespace(globals())
        exec(inner_training_loop, namespace)
        Trainer._inner_training_loop = namespace["_fast_inner_training_loop"]

        model.max_seq_length = max_seq_length
        m = model
        while hasattr(m, "model"):
            m.max_seq_length = max_seq_length
            m = m.model
        m.max_seq_length = max_seq_length
        for module in model.modules():
            module.max_seq_length = max_seq_length

        if fix_tokenizer:
            tokenizer = check_tokenizer(
                model = model,
                tokenizer = tokenizer,
                model_name = model_name,
                model_max_length = max_position_embeddings,
                padding_side = "right",
                token = token,
                cache_dir = kwargs.get("cache_dir"),
            )
        patch_saving_functions(tokenizer)

        # Not necessary since we requires transformers >= 4.37
        if False:
            name = model.config._name_or_path
            if name.startswith("unsloth/") and name.endswith("-bnb-4bit"):
                name = name[: len(name) - len("-bnb-4bit")]
                model.config.update({"_name_or_path": name})

        # Log the Unsloth version for future inference fastpaths.
        model.config.update({"unsloth_version": __version__})

        patch_saving_functions(model)
        # The GGUF export keeps its converter to this consent, as FastBaseModel's stamp does.
        model._unsloth_trust_remote_code = trust_remote_code
        Trainer._inner_training_loop = namespace["_fast_inner_training_loop"]

        # Fix gradient accumulation; see #4982.
        apply_accepts_loss_kwargs_fix(model)
        patch_gradient_accumulation_fix(Trainer)

        tokenizer.padding_side = "left"
        internal_model = model
        while hasattr(internal_model, "model"):
            internal_model._saved_temp_tokenizer = tokenizer

            internal_model = internal_model.model
        internal_model._saved_temp_tokenizer = tokenizer
        # Prevent Transformers Trainer from auto-wrapping Unsloth LoRA models in DP.
        _mark_unsloth_disable_data_parallel(model)

        # For transformers > 4.47.1, rotary_emb must be added to all attention layers.
        if IS_ATTENTION_REFACTOR or hasattr(model.model, "rotary_emb"):
            rotary_emb = model.model.rotary_emb
            config = model.config
            scaling = _rope_scaling_as_dict(
                getattr(config, "rope_scaling", None)
                or getattr(config, "rope_parameters", None)
                or {}
            )
            # Llama only (its attention reads these tables); patch_llama_rope_scaling is pre-4.48 only.
            if (
                isinstance(rotary_emb, LlamaRotaryEmbedding)
                and getattr(config, "model_type", None) == "llama"
                and "longrope" in (scaling.get("rope_type"), scaling.get("type"))
            ):
                inv_freq, attention_scaling = _compute_config_rope_inv_freq(config, scaling)
                rotary_emb = model.model.rotary_emb = LongRopeRotaryEmbedding(
                    original_max_position_embeddings = int(
                        getattr(config, "original_max_position_embeddings", None)
                        or scaling.get("original_max_position_embeddings")
                        or config.max_position_embeddings
                    ),
                    short_factor = scaling["short_factor"],
                    long_factor = scaling["long_factor"],
                    config = config,
                    attention_scaling = None if inv_freq is None else attention_scaling,
                )
            for layer in model.model.layers:
                layer.self_attn.rotary_emb = rotary_emb

        model.for_training = functools.partial(FastLlamaModel.for_training, model)
        model.for_inference = functools.partial(FastLlamaModel.for_inference, model)
        m = model
        while hasattr(m, "model"):
            m.for_training = functools.partial(FastBaseModel.for_training, m)
            m.for_inference = functools.partial(FastBaseModel.for_inference, m)
            m = m.model

        is_classification = "Classification" in str(type(model))
        if not is_classification and model.generate.__name__ != "unsloth_fast_generate":
            model._old_generate = model.generate
            unsloth_fast_generate.__doc__ = model._old_generate.__doc__
            model.generate = types.MethodType(
                with_generation_blas(
                    generate_with_decode_promote(
                        unsloth_fast_generate, for_training = FastLlamaModel.for_training
                    )
                ),
                model,
            )
        from ..tokenizer_utils import zero_pad_embedding_rows

        zero_pad_embedding_rows(model, tokenizer)

        # LAST: post_patch and the QKV/MLP patching below replace what a hook wraps, so an earlier attach is lost.
        if not _vllm_will_load_weights(fast_inference, num_labels):
            try:
                from unsloth.models.vision import _repair_dispatch_hooks
                _repaired = _repair_dispatch_hooks(model)
                if _repaired:
                    logger.info(
                        f"Unsloth: re-attached dispatch hooks to {_repaired} module(s) "
                        "left unhooked by the split, so the model trains."
                    )
            except Exception as _exc:
                logger.warning(
                    f"Unsloth: could not check the dispatch hooks "
                    f"({type(_exc).__name__}: {_exc})."
                )
        _install_bnb_nf4_override()
        return model, tokenizer

    @staticmethod
    def post_patch(
        model,
        tokenizer,
        correct_dtype = None,
    ):
        try:
            from .tp_native import cast_host_read_tables
            cast_host_read_tables(model, False, correct_dtype)
        except Exception:
            pass
        from .fsdp2_load import patch_loaded_model
        return patch_loaded_model(model, tokenizer, downcast_rope = True, correct_dtype = correct_dtype)

    @staticmethod
    @seed_default_lora_init
    def get_peft_model(
        model,
        r = 16,
        target_modules = _DEFAULT_TARGET_MODULES,
        lora_alpha = 16,
        lora_dropout = 0.0,
        bias = "none",
        layers_to_transform = None,
        layers_pattern = None,
        finetune_last_n_layers = None,
        use_gradient_checkpointing = "unsloth",
        # None keeps the caller's RNG (#14327); pass an int for a fixed LoRA init.
        random_state = None,
        max_seq_length = 2048,  # not used anymore
        use_rslora = False,
        modules_to_save = None,
        init_lora_weights = True,
        loftq_config = {},
        temporary_location = "_unsloth_temporary_saved_buffers",
        qat_scheme = None,
        target_parameters = None,  # For MoE expert layers (nn.Parameter)
        ensure_weight_tying = None,  # None = auto (tie when we redirect a tied pair)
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
        # A pre-wrapped model returns early below, before patch_peft_model; reject before PEFT injects layers.
        reject_alora(model, kwargs.get("alora_invocation_tokens"))
        # PEFT < 0.21 drops a scalar layer 0 with layers_pattern.
        if isinstance(layers_to_transform, int) and not isinstance(layers_to_transform, bool):
            layers_to_transform = [layers_to_transform]
        _text_seq2seq = _is_text_seq2seq_config(getattr(model, "config", None))
        # Read from the class so an already wrapped PeftModel keeps the legacy path.
        _has_lora_remap = callable(getattr(type(model), "unsloth_lora_target_modules", None))
        if target_modules is _DEFAULT_TARGET_MODULES and not (_text_seq2seq or _has_lora_remap):
            target_modules = _default_lora_target_modules(model)
        if _is_new_model_path(model) or _text_seq2seq or _has_lora_remap:
            for peft_arg, flag in (
                ("finetune_vision_layers", False),
                ("finetune_language_layers", True),
                ("finetune_attention_modules", True),
                ("finetune_mlp_modules", True),
                ("finetune_audio_layers", False),
            ):
                if peft_arg not in kwargs:
                    kwargs[peft_arg] = flag
            # Identity, not equality: only an omitted argument is replaced; the causal default names no T5 leaf, and
            # a remapping model reads None as its own full default.
            if target_modules is _DEFAULT_TARGET_MODULES and (_text_seq2seq or _has_lora_remap):
                target_modules = None
            return FastBaseModel.get_peft_model(
                model = model,
                r = r,
                target_modules = target_modules,
                lora_alpha = lora_alpha,
                lora_dropout = lora_dropout,
                bias = bias,
                layers_to_transform = layers_to_transform,
                layers_pattern = layers_pattern,
                finetune_last_n_layers = finetune_last_n_layers,
                use_gradient_checkpointing = use_gradient_checkpointing,
                random_state = random_state,
                max_seq_length = max_seq_length,
                use_rslora = use_rslora,
                modules_to_save = modules_to_save,
                init_lora_weights = init_lora_weights,
                loftq_config = loftq_config,
                temporary_location = temporary_location,
                qat_scheme = qat_scheme,
                target_parameters = target_parameters,
                ensure_weight_tying = ensure_weight_tying,
                offload_layers = offload_layers,
                checkpoint_skip_layers = checkpoint_skip_layers,
                prefetch_depth = prefetch_depth,
                qat_distill = qat_distill,
                qat_lora_mode = qat_lora_mode,
                **kwargs,
            )
        if _is_full_finetuning(model):
            print("Unsloth: Full finetuning is enabled, so .get_peft_model has no effect")
            # Full finetuning still compiles, so a stray pre-train forward can poison the cache.
            _unsloth_install_pretrain_detector(model)
            install_frozen_prefix_skip(model)
            # checkpoint_skip_layers / UNSLOTH_GC_KEEP_LAYERS apply to full finetuning too.
            skip_checkpointing(model, checkpoint_skip_layers)
            return model
        if random_state is not None:
            transformers_set_seed(random_state)

        max_seq = getattr(model, "max_seq_length", 512)
        dtype = model.get_input_embeddings().weight.dtype
        use_gradient_checkpointing = apply_unsloth_gradient_checkpointing(
            use_gradient_checkpointing, max_seq, dtype
        )

        if type(r) is not int:
            raise TypeError(f"Unsloth: Rank of {str(r)} must be an integer.")
        if r <= 0:
            raise TypeError(f"Unsloth: Rank of {str(r)} must be larger than 0.")
        warn_low_rank_lora_alpha(r, lora_alpha, use_rslora)

        if isinstance(model, PeftModelForCausalLM) or isinstance(
            model, PeftModelForSequenceClassification
        ):
            assert hasattr(model, "peft_config")

            if finetune_last_n_layers is not None and layers_to_transform is None:
                from .vision import _get_total_transformer_layers
                _total_layers = _get_total_transformer_layers(model)
                if _total_layers is not None and _total_layers > 0:
                    _n = max(1, min(int(finetune_last_n_layers), _total_layers))
                    layers_to_transform = list(range(_total_layers - _n, _total_layers))

            peft_config = model.peft_config["default"].to_dict()
            # Expert LoRA (target_parameters) was built with lora_dropout = 0; the same request matches it.
            from ._moe_lora_dropout import lora_config_dropout

            lora_dropout = lora_config_dropout(
                lora_dropout, peft_config.get("target_parameters"), notice = False
            )
            # A scalar-made adapter keeps the int in to_dict(); compare as a list.
            _stored_layers = peft_config.get("layers_to_transform")
            if isinstance(_stored_layers, int) and not isinstance(_stored_layers, bool):
                peft_config["layers_to_transform"] = [_stored_layers]
            _same_layered = (
                isinstance(target_modules, str)
                and layers_to_transform is not None
                and peft_config["layers_to_transform"] is None
                and _layered_request_matches_adapter(
                    model,
                    target_modules,
                    layers_to_transform,
                    layers_pattern,
                    kwargs.get("exclude_modules"),
                    target_parameters,
                )
            )
            if _same_layered:
                peft_config["layers_to_transform"] = layers_to_transform
                peft_config["layers_pattern"] = layers_pattern
            elif peft_config["layers_pattern"] and not layers_pattern:
                # The first call may have added the pattern, possibly on an older PEFT.
                from .vision import _outer_layer_stacks
                if peft_config["layers_pattern"] == _outer_layer_stacks(model.get_base_model()):
                    layers_pattern = peft_config["layers_pattern"]
            check_parameters = [
                "r",
                "lora_alpha",
                "lora_dropout",
                "bias",
                "layers_to_transform",
                "layers_pattern",
                "use_rslora",
                "init_lora_weights",
            ]
            check_all = True
            for param in check_parameters:
                check_all = check_all and (peft_config[param] == eval(param))

            # use_dora arrives via kwargs, so it cannot go in check_parameters; else a DoRA request silently passes as plain LoRA
            check_all = check_all and (
                bool(peft_config.get("use_dora", False)) == bool(kwargs.get("use_dora", False))
            )

            # Tying moves the counterpart to modules_to_tie, which to_dict() drops, so read the config object.
            requested_modules_to_save = modules_to_save
            modules_to_save = list(peft_config["modules_to_save"] or [])

            # A str target_modules is one regex: compare it whole, not character by character.
            def _as_list(targets):
                return [targets] if isinstance(targets, str) else list(targets or [])

            # The new side must be this call's request, run through the same redirect; built from stored lists, a narrowed request compares equal.
            requested_targets, requested_saved, _ = _redirect_embedding_targets(
                target_modules,
                requested_modules_to_save,
                skip = _vllm_unmovable_embedding_modules(model, target_modules),
            )
            if hasattr(model, "_need_to_train_embeddings") and not kwargs.get(
                "trainable_token_indices"
            ):
                # After add_new_tokens the first call added whichever of the pair the caller left out (below);
                # with trainable_token_indices it adds neither.
                _named = {_embedding_leaf(x) for x in _as_list(requested_targets)}
                _named |= {_embedding_leaf(x) for x in requested_saved or []}
                requested_saved = list(requested_saved or []) + sorted(EMBEDDING_MODULES - _named)
            stored_targets = peft_config["target_modules"]
            if _same_layered:
                requested_targets = stored_targets
            elif isinstance(requested_targets, str) and requested_targets.lower() == "all-linear":
                # PEFT stores "all-linear" expanded and, past 20 modules, compacted: compare resolved vs wrapped.
                resolved = _resolve_all_linear(
                    model, requested_targets, kwargs.get("exclude_modules")
                )
                if resolved is not None:
                    requested_targets, stored_targets = resolved

            old_target_modules = _as_list(stored_targets) + modules_to_save
            old_target_modules += list(
                getattr(model.peft_config["default"], "modules_to_tie", None) or []
            )
            new_target_modules = _as_list(requested_targets) + list(requested_saved or [])
            if isinstance(model, PeftModelForSequenceClassification):
                # PeftModelForSequenceClassification always adds these to modules_to_save, so mirror it.
                new_target_modules += ["classifier", "score"]
            # Tying is missed by check_parameters and leaves both lists looking alike, so compare its effective state separately.
            _requested_ties = _effective_weight_tying(
                model,
                requested_saved,
                ensure_weight_tying,
            )
            _stored_ties = bool(getattr(model.peft_config["default"], "modules_to_tie", None))
            check_all = check_all and (_requested_ties == _stored_ties)
            if _requested_ties:
                # PEFT files the counterpart under modules_to_tie, which the old side counts, so name it here even when the caller listed only one side.
                new_target_modules += list(EMBEDDING_MODULES)
            # Per-expert Linear MoE experts were auto-added at creation; recompute them to stay idempotent.
            new_target_modules += get_moe_target_modules(model, target_modules)

            # Fold only PEFT's model.embed_tokens alias; a real target such as layers.0.q_proj must not merge with layers.1.q_proj.
            def _leaf_name(module):
                return _embedding_leaf(module) or module

            new_target_modules = {_leaf_name(x) for x in new_target_modules}
            old_target_modules = {_leaf_name(x) for x in old_target_modules}
            check_all = check_all and (len(old_target_modules ^ new_target_modules) == 0)

            check_all = check_all and (
                (loftq_config == {} or loftq_config is None)
                and (peft_config["loftq_config"] == {} or peft_config["loftq_config"] is None)
            )

            if check_all:
                logger.warning("Unsloth: Already have LoRA adapters! We shall skip this step.")

                if "embed_tokens" in new_target_modules:
                    print("Unsloth: Training embed_tokens in mixed precision to save VRAM")

                    _offload_frozen_module_for_training(
                        model.get_input_embeddings(), DEVICE_TYPE_TORCH
                    )
                    _pin_device_to_decoder(model.get_base_model(), "_unsloth_embedding_on_cpu")

                if "lm_head" in new_target_modules:
                    print("Unsloth: Training lm_head in mixed precision to save VRAM")

                    _offload_frozen_module_for_training(
                        model.get_output_embeddings(), DEVICE_TYPE_TORCH
                    )

                # Pre-wrapped PEFT models pass through here too; still arm the pretrain detector so RL trainers can reset a poisoned compile cache.
                _unsloth_install_pretrain_detector(model)
                install_frozen_prefix_skip(model)
                # This branch returns before patch_peft_model, so record the GC mode here too.
                model._unsloth_gradient_checkpointing = use_gradient_checkpointing
                model = _exclude_rope_inv_freq_from_ddp(model)
                install_block_swap(
                    model,
                    auto_offload_for_launch(offload_layers),
                    prefetch_depth = prefetch_depth,
                    use_gradient_checkpointing = use_gradient_checkpointing,
                )
                _ignore_block_swap_params_for_ddp(model)
                skip_checkpointing(model, checkpoint_skip_layers)
                return model
            else:
                raise TypeError(
                    "Unsloth: Your model already has LoRA adapters. Your new parameters are different."
                )
        if isinstance(model, PeftModel):
            raise RuntimeError("Unsloth: You already added LoRA adapters to your model!")

        if loftq_config is None:
            loftq_config = {}

        signature = str(inspect.signature(LoraConfig))
        SUPPORTS_LOFTQ = "loftq_config" in signature
        SUPPORTS_RSLORA = "use_rslora" in signature

        if lora_dropout != 0 and not _fast_lora.FUSED_LORA_DROPOUT:
            logger.warning_once(
                f"Unsloth: Dropout = 0 is supported for fast patching. You are using dropout = {lora_dropout}.\n"
                f"Unsloth will patch all other layers, except LoRA matrices, causing a performance hit."
            )

        if bias != "none":
            logger.warning_once(
                f"Unsloth: bias = {bias} trains the base layers' biases. Projections without a bias keep the\n"
                f"fused LoRA kernels; projections with one use PEFT's forward, which is slower."
            )

        validate_init_lora_weights(init_lora_weights, model, r)
        if init_lora_weights == "eva":
            # EVA collects layer inputs with LoRA module forward hooks, which the fused LoRA kernels never call.
            raise NotImplementedError(
                "Unsloth: `init_lora_weights = 'eva'` is not supported by FastLanguageModel's fused LoRA path.\n"
                "Use `FastModel.from_pretrained` and `FastModel.get_peft_model` instead."
            )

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

        assert type(use_rslora) is bool
        if use_rslora:
            if not SUPPORTS_RSLORA:
                import peft
                raise RuntimeError(
                    f"Unsloth: Your PEFT version of {peft.__version__} does not support `use_rslora`.\n"
                    "Please install PEFT 0.7.2 or higher.\n"
                    "You can also install from source: `pip install git+https://github.com/huggingface/peft.git"
                )

        accepted_modules = frozenset(
            (
                "lm_head",
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ),
        )
        model.config.update({"unsloth_version": __version__})

        if type(modules_to_save) is tuple:
            modules_to_save = list(modules_to_save)

        train_lm_head = False
        train_embed_tokens = False
        final_modules = []
        # LoRA on embeddings never trains; modules_to_save does, and embedding_learning_rate matches it.
        target_modules, modules_to_save, _moved_embedding_modules = _redirect_embedding_targets(
            target_modules,
            modules_to_save,
            skip = _vllm_unmovable_embedding_modules(model, target_modules),
        )
        _raise_if_no_lora_targets_left(
            target_modules,
            _moved_embedding_modules,
            target_parameters,
        )
        for module in _moved_embedding_modules:
            if _embedding_leaf(module) == "embed_tokens":
                train_embed_tokens = True
            else:
                train_lm_head = True
        if _moved_embedding_modules:
            logger.warning_once(
                f"Unsloth: Moved {', '.join(_moved_embedding_modules)} from `target_modules` "
                f"to `modules_to_save`, so they are trained as full weight matrices.\n"
                f"This uses more VRAM than LoRA. Please list them in `modules_to_save` directly."
            )
        if isinstance(target_modules, str):
            # A str is one PEFT regex or "all-linear"; iterating it yields characters that suffix-match `layers.1`.
            final_modules = target_modules
        else:
            for module in target_modules:
                try:
                    assert module in accepted_modules
                    final_modules.append(module)
                except AssertionError as e:
                    final_modules.append(module)
                    print(
                        "Unsloth: You added custom modules, but Unsloth hasn't optimized for this.\n"
                        "Beware - your finetuning might be noticeably slower!"
                    )

        if hasattr(model, "_need_to_train_embeddings") and kwargs.get("trainable_token_indices"):
            kwargs["trainable_token_indices"] = _cover_untied_new_token_rows(
                model, kwargs["trainable_token_indices"], modules_to_save, final_modules
            )
        elif hasattr(model, "_need_to_train_embeddings"):
            # embed_tokens and lm_head may already be trained, as LoRA targets in final_modules or via modules_to_save.
            _embed_already_trained = train_embed_tokens or "embed_tokens" in final_modules
            _lm_head_already_trained = train_lm_head or "lm_head" in final_modules
            if not _lm_head_already_trained or not _embed_already_trained:
                print(
                    "Unsloth: You added new tokens but did not specify if you wanted to "
                    "train the lm_head and embed_tokens.\nWe must turn it on for you."
                )

                # Only add to modules_to_save if not already a LoRA target.
                if not _embed_already_trained:
                    train_embed_tokens = True
                    if modules_to_save is None:
                        modules_to_save = ["embed_tokens"]
                    elif "embed_tokens" not in modules_to_save:
                        modules_to_save.append("embed_tokens")

                if not _lm_head_already_trained:
                    train_lm_head = True
                    if modules_to_save is None:
                        modules_to_save = ["lm_head"]
                    elif "lm_head" not in modules_to_save:
                        modules_to_save.append("lm_head")

        # After the add_new_tokens appends, as FastBaseModel does, so a tied pair they complete trains one copy.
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
        if ensure_weight_tying and "lm_head" not in _embedding_leaves(modules_to_save):
            # PEFT rebuilds the head from the embedding's copy, so there is no second matrix to offload or upcast.
            train_lm_head = False

        # Fixing untrained tokens here is wrong: it can cause reserved tokens to pop out.

        if modules_to_save is not None:
            for module in modules_to_save:
                # By leaf: PEFT resolves model.embed_tokens to the same module.
                leaf = _embedding_leaf(module)
                if leaf == "lm_head":
                    train_lm_head = True
                elif leaf == "embed_tokens":
                    train_embed_tokens = True
                elif not _norm_modules_to_save(model, module):
                    raise TypeError(
                        f"Unsloth: Module = {module} is not allowed. Only 'lm_head', 'embed_tokens' and "
                        "normalization layers (e.g. 'input_layernorm', 'norm') are allowed. "
                        "To fully train other modules, load and call get_peft_model through FastModel."
                    )
        if isinstance(modules_to_save, (tuple, list)):
            modules_to_save = list(set(modules_to_save))

        vllm_engine = None
        if hasattr(model, "vllm_engine"):
            vllm_engine = model.vllm_engine
            vllm_fast_generate = model.fast_generate
            vllm_fast_generate_batches = model.fast_generate_batches

            if modules_to_save is not None:
                raise NotImplementedError(
                    "Unsloth: Currently fast inference does not work with training embeddings or lm_head."
                )

            if bias != "none":
                raise NotImplementedError(
                    "Unsloth: Currently fast inference does not work with using biases for LoRA."
                )

        # Does not get lora yet, so take the name from model, not base model.
        is_classification = "Classification" in str(type(model))

        # Per-expert Linear expert layouts (gpt-oss bnb-4bit) are Linear modules, so use target_modules.
        _moe_module_targets = get_moe_target_modules(model, target_modules)

        # Auto-detect MoE models and populate target_parameters for expert layers.
        _user_target_parameters = target_parameters is not None
        if target_parameters is None:
            target_parameters = get_moe_target_parameters(
                model,
                target_modules,
                moe_module_targets = _moe_module_targets,
            )
            from .remote_moe_shims import packed_expert_target_parameters
            target_parameters = packed_expert_target_parameters(
                model,
                target_parameters,
                target_modules if isinstance(target_modules, (list, tuple, str)) else None,
            )

        if _moe_module_targets:
            _added = [
                t
                for t in _moe_module_targets
                if isinstance(final_modules, str) or t not in final_modules
            ]
            final_modules = add_moe_target_modules(final_modules, _moe_module_targets)
            if _added:
                print(
                    f"Unsloth: Detected MoE model with per-expert Linear experts. "
                    f"Enabling LoRA on {len(_added)} expert projection modules."
                )
                warn_if_zoo_cannot_merge_moe_experts()

        if finetune_last_n_layers is not None and layers_to_transform is None:
            from .vision import _get_total_transformer_layers
            _total_layers = _get_total_transformer_layers(model)
            if _total_layers is not None and _total_layers > 0:
                _n = max(1, min(int(finetune_last_n_layers), _total_layers))
                layers_to_transform = list(range(_total_layers - _n, _total_layers))
        from .vision import (
            _outer_layers_pattern,
            _regex_targets_as_names,
            _target_parameters_in_layers,
        )

        _expanded = isinstance(final_modules, str) and layers_to_transform is not None
        final_modules = _regex_targets_as_names(
            model, final_modules, layers_to_transform, layers_pattern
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

        final_modules, target_parameters = drop_blocked_expert_targets(
            model, final_modules, target_parameters, kwargs, user_given = _user_target_parameters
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

        arguments = dict(
            r = r,
            lora_alpha = lora_alpha,
            target_modules = final_modules,
            lora_dropout = lora_dropout,
            bias = bias,
            task_type = TaskType.CAUSAL_LM if not is_classification else TaskType.SEQ_CLS,
            layers_to_transform = layers_to_transform,
            layers_pattern = layers_pattern,
            init_lora_weights = init_lora_weights,
            loftq_config = loftq_config,
            use_rslora = use_rslora,
            modules_to_save = modules_to_save,
            target_parameters = target_parameters,
            ensure_weight_tying = ensure_weight_tying,
            **kwargs,
        )
        # Older PEFT has no ensure_weight_tying; passing it would TypeError.
        if "ensure_weight_tying" not in inspect.signature(LoraConfig).parameters:
            del arguments["ensure_weight_tying"]
        if not SUPPORTS_LOFTQ:
            del arguments["loftq_config"]
        if not SUPPORTS_RSLORA:
            del arguments["use_rslora"]

        _saved_temp_tokenizer = model._saved_temp_tokenizer

        lora_config = LoraConfig(**arguments)
        if train_embed_tokens and restore_input_embedding(model):
            print("Unsloth: Moved the offloaded input embedding back to the GPU to train it.")
        input_embeddings_device = model.get_input_embeddings().weight.device
        if is_classification:
            output_embeddings_device = model.score.weight.device
        else:
            output_embeddings_device = output_head_weight(model.get_output_embeddings())[1].device

        if use_gradient_checkpointing == "unsloth":
            if train_embed_tokens:
                print("Unsloth: Offloading input_embeddings to disk to save VRAM")
                offload_input_embeddings(model, temporary_location)
                # The original table stays the first parameter, on the CPU.
                _pin_device_to_decoder(model, "_unsloth_embedding_on_cpu")

            collect_garbage(after = clean_gpu_cache)

            if train_lm_head:
                print("Unsloth: Offloading output_embeddings to disk to save VRAM")
                offload_output_embeddings(model, temporary_location)

            collect_garbage(after = clean_gpu_cache)

        from .lora_init import fast_lora_init, record_fast_pissa
        from ._utils import block_swap_shaped
        from .loader_utils import _patch_peft_for_native_fp8
        from ._accelerate_onload import adapters_on_execution_device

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

        try:
            from .vision import _lift_endpoint_hooks_onto_adapters
            _lifted = _lift_endpoint_hooks_onto_adapters(model)
            if _lifted:
                logger.info(
                    f"Unsloth: lifted dispatch hooks onto {_lifted} adapter-wrapped "
                    "embedding module(s), so a split model trains them."
                )
        except Exception as _exc:
            logger.warning_once(f"Unsloth: could not lift adapter hooks: {_exc}")
        fix_lora_auto_mapping(model)

        if qat_scheme is not None:
            print("Unsloth: Applying QAT to mitigate quantization degradation")
            from ._qat_distill import set_qat_distill

            set_qat_distill(model, qat_distill)
            from ._qat_lora_merged_experts import offload_planned

            with offload_planned(offload_layers):
                model = FastLlamaModel._prepare_for_qat(
                    model, qat_scheme, lora_mode = qat_lora_mode, lora_default = "auto"
                )
        elif qat_distill not in (None, False):
            raise ValueError(
                "Unsloth: qat_distill distills a QAT model from its 16-bit base; pass qat_scheme too."
            )
        elif qat_lora_mode is not None:
            raise ValueError("Unsloth: qat_lora_mode needs a qat_scheme.")

        model._saved_temp_tokenizer = _saved_temp_tokenizer

        model = FastLlamaModel.patch_peft_model(
            model, use_gradient_checkpointing, _defer_fp8_lora = True
        )
        # UNSLOTH_NF4_EMBEDDING=1: frozen untied token tables in NF4 (before the auto offload looks at them).
        quantize_frozen_embeddings_nf4(model)
        offload_embedding_if_tight(model)
        install_block_swap(
            model,
            auto_offload_for_launch(offload_layers),
            prefetch_depth = prefetch_depth,
            use_gradient_checkpointing = use_gradient_checkpointing,
        )
        enable_fp8_lora(model)
        skip_checkpointing(model, checkpoint_skip_layers)

        if ensure_weight_tying:
            try:
                input_embeddings = model.get_input_embeddings()
                output_embeddings = model.get_output_embeddings()

                if input_embeddings is not None and output_embeddings is not None:

                    def _retie_parameter(target_module, source_module):
                        if not hasattr(source_module, "weight"):
                            return
                        weight = source_module.weight
                        if "weight" in getattr(target_module, "_parameters", {}):
                            target_module._parameters.pop("weight")
                        if hasattr(target_module, "weight"):
                            try:
                                delattr(target_module, "weight")
                            except Exception as exc:
                                logger.warning_once(
                                    f"Unsloth: Could not delete existing weight attr during retie on "
                                    f"{type(target_module).__name__}: {exc}"
                                )
                        target_module.register_parameter("weight", weight)

                    # Tie the ModulesToSaveWrapper trainable copies first, since forward uses those.
                    if hasattr(input_embeddings, "modules_to_save") and hasattr(
                        output_embeddings, "modules_to_save"
                    ):
                        if hasattr(input_embeddings.modules_to_save, "default") and hasattr(
                            output_embeddings.modules_to_save, "default"
                        ):
                            _retie_parameter(
                                output_embeddings.modules_to_save.default,
                                input_embeddings.modules_to_save.default,
                            )

                    if hasattr(input_embeddings, "original_module") and hasattr(
                        output_embeddings, "original_module"
                    ):
                        _retie_parameter(
                            output_embeddings.original_module,
                            input_embeddings.original_module,
                        )
            except Exception as e:
                logger.warning_once(
                    f"Unsloth: Failed to ensure weight tying between embeddings and lm_head: {e}"
                )

        if train_embed_tokens:
            print("Unsloth: Training embed_tokens in mixed precision to save VRAM")
            assert hasattr(model.get_input_embeddings(), "modules_to_save")

            _offload_frozen_module_for_training(
                model.get_input_embeddings(),
                DEVICE_TYPE_TORCH,
                offload_device = None,
                original_device = input_embeddings_device,
            )

        if train_lm_head:
            print("Unsloth: Training lm_head in mixed precision to save VRAM")
            assert hasattr(model.get_output_embeddings(), "modules_to_save")

            _offload_frozen_module_for_training(
                model.get_output_embeddings(),
                DEVICE_TYPE_TORCH,
                offload_device = None,
                original_device = output_embeddings_device,
            )

        internal_model = model
        while hasattr(internal_model, "model"):
            if hasattr(internal_model, "_saved_temp_tokenizer"):
                internal_model._saved_temp_tokenizer.padding_side = "right"
            internal_model = internal_model.model
        if hasattr(internal_model, "_saved_temp_tokenizer"):
            internal_model._saved_temp_tokenizer.padding_side = "right"
        # Prevent Transformers Trainer from auto-wrapping Unsloth LoRA models in DP.
        _mark_unsloth_disable_data_parallel(model)

        collect_garbage(after = clean_gpu_cache)

        patch_peft_fast_inference(model)

        model.for_training = functools.partial(FastLlamaModel.for_training, model)
        model.for_inference = functools.partial(FastLlamaModel.for_inference, model)
        m = model
        while hasattr(m, "model"):
            m.for_training = functools.partial(FastBaseModel.for_training, m)
            m.for_inference = functools.partial(FastBaseModel.for_inference, m)
            m = m.model
        # Detect a stray pre-train forward so train() can drop the torch.compile graph cache it would poison (see prepare_for_training_mode).
        _unsloth_install_pretrain_detector(model)
        install_frozen_prefix_skip(model)
        model = _exclude_rope_inv_freq_from_ddp(model)
        # Not at load: the frozen set matches across ranks only after PEFT; custom loops skip Trainer.
        _ignore_block_swap_params_for_ddp(model)
        return model

    @staticmethod
    def patch_peft_model(
        model,
        use_gradient_checkpointing = "unsloth",
        _defer_fp8_lora = False,
    ):
        # Persist the GC mode: for_inference() clears it every GRPO step and TrainingArguments defaults
        # it to False, which would silently disable it at train time.
        model._unsloth_gradient_checkpointing = use_gradient_checkpointing
        reject_alora(model)
        if _is_new_model_path(model) or _is_text_seq2seq_config(getattr(model, "config", None)):
            return FastBaseModel.patch_peft_model(
                model = model,
                use_gradient_checkpointing = use_gradient_checkpointing,
            )
        if not isinstance(model, PeftModelForCausalLM) and not isinstance(
            model, PeftModelForSequenceClassification
        ):
            raise TypeError("Unsloth: Your model needs to call `.get_peft_model` first!")

        model_type = model.config.model_type

        if model_type == "llama":
            apply_lora_mlp = apply_lora_mlp_swiglu
        elif model_type == "mistral":
            apply_lora_mlp = apply_lora_mlp_swiglu
        elif model_type == "qwen2":
            apply_lora_mlp = apply_lora_mlp_swiglu
        elif model_type == "gemma":
            apply_lora_mlp = apply_lora_mlp_geglu_approx
        elif model_type == "gemma2":
            apply_lora_mlp = apply_lora_mlp_geglu_approx
        elif model_type == "cohere":
            apply_lora_mlp = apply_lora_mlp_swiglu
        elif model_type == "granite":
            apply_lora_mlp = apply_lora_mlp_swiglu
        elif model_type == "qwen3":
            apply_lora_mlp = apply_lora_mlp_swiglu
        elif model_type == "falcon_h1":
            apply_lora_mlp = apply_lora_mlp_swiglu
        elif model_type == "qwen3moe":
            apply_lora_mlp = apply_lora_mlp_swiglu
        else:
            raise NotImplementedError(f"Unsloth: {model_type} is not yet implemented!")

        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing = use_gradient_checkpointing,
            use_reentrant = True,
        )
        freeze_peft_variant_weights(model)
        _unfreeze_modules_to_save(model)

        for active_adapter in model.peft_config.keys():
            if False:
                name = model.peft_config[active_adapter].base_model_name_or_path
                if name.startswith("unsloth/") and name.endswith("-bnb-4bit"):
                    name = name[: len(name) - len("-bnb-4bit")]
                    model.peft_config[active_adapter].base_model_name_or_path = name
            # Adding a revision to enable future fast inference paths bugs out; see #492.

        from transformers.trainer import Trainer

        if Trainer._inner_training_loop.__name__ != "_fast_inner_training_loop":
            raise RuntimeError("Unsloth: Unsuccessfully patched Trainer! Please file a bug report!")

        # loftq_config must not be None, but rather {}.
        all_configs = model.peft_config
        for key, current_config in all_configs.items():
            if hasattr(current_config, "loftq_config") and current_config.loftq_config is None:
                new_args = current_config.__dict__
                new_args["loftq_config"] = {}
                current_config = current_config.__class__(**new_args)
                all_configs[key] = current_config

        n_mlp = 0
        n_qkv = 0
        n_o = 0

        active_adapter = (
            model.active_adapters[0] if hasattr(model, "active_adapters") else model.active_adapter
        )

        lora_dropout = model.peft_config[active_adapter].lora_dropout
        bias = model.peft_config[active_adapter].bias

        # Parallel blocks feed one normed input to two branches. The branch that runs later in the forward
        # has its backward first, so it must not write dX into the input: Cohere's MLP uses inplace = False.
        # FalconH1's QKV gets _QKV_INPUT_SHARED. Prefix match as IS_COHERE: Cohere2 shares the input too.
        _parallel_mlp = model_type.startswith("cohere")
        _qkv_input_shared = model_type.startswith("falcon_h1")
        _apply_lora_mlp = (
            functools.partial(apply_lora_mlp, inplace = False) if _parallel_mlp else apply_lora_mlp
        )

        # float32 bases fuse only under bfloat16 autocast, with X and the bases cast as autocast would; float32
        # training keeps PEFT's own forward (fast_lora._autocast_master_dtype). PEFT under autocast adds the
        # LoRA term to an already rounded bfloat16 base output and loses small LoRA updates.
        float32_base = (
            _base_weight_dtype(model.model.model.layers[0].self_attn.q_proj) == torch.float32
        )
        # Fused kernels read `.weight` directly, bypassing FSDP's unshard hook, so under FSDP1 they see shard
        # views (#409). FSDP2 unshards each block before its forward; the wrap is re-checked once built.
        fused_lora_declined_for_fsdp = fsdp_will_wrap() and not fsdp2_keeps_fused_lora()

        # PEFT's bias = "all" / "lora_only" only unfreezes existing base biases; the per-projection checks below
        # keep any projection with a base bias on PEFT's forward, so the rest stay fused.
        if (
            lora_dropout == 0 or _fast_lora.FUSED_LORA_DROPOUT
        ) and not fused_lora_declined_for_fsdp:
            for idx, layer in enumerate(model.model.model.layers):
                if model_type != "falcon_h1":
                    # LoRAMLP.apply has no gate/down multiplier support yet, so falcon h1 is not patched for now.

                    mlp_module = layer.mlp
                    gate_proj = mlp_module.gate_proj
                    up_proj = mlp_module.up_proj
                    down_proj = mlp_module.down_proj

                    if (
                        hasattr(gate_proj, "lora_A")
                        and hasattr(up_proj, "lora_A")
                        and hasattr(down_proj, "lora_A")
                        and (getattr(gate_proj, "base_layer", gate_proj).bias is None)
                        and (getattr(up_proj, "base_layer", up_proj).bias is None)
                        and (getattr(down_proj, "base_layer", down_proj).bias is None)
                        and not _fast_lora.dora_blocks_fused(gate_proj)
                        and not _fast_lora.dora_blocks_fused(up_proj)
                        and not _fast_lora.dora_blocks_fused(down_proj)
                        and not has_mxfp4_base(gate_proj, up_proj, down_proj)
                        and not _has_packed_base(gate_proj, up_proj, down_proj)
                        and not _fast_lora.lora_bias_blocks_fused(gate_proj)
                        and not _fast_lora.lora_bias_blocks_fused(up_proj)
                        and not _fast_lora.lora_bias_blocks_fused(down_proj)
                    ):
                        _install_fused_lora_mlp(mlp_module, _apply_lora_mlp)
                        if float32_base:
                            mlp_module.__dict__[_fast_lora._BF16_AUTOCAST_ONLY] = True
                        n_mlp += 1
                    else:
                        logger.warning_once(
                            "Not an error, but Unsloth cannot patch MLP layers with our manual autograd engine since either LoRA adapters\n"
                            "are not enabled or a bias term (like in Qwen) is used."
                        )

                q_proj = layer.self_attn.q_proj
                k_proj = layer.self_attn.k_proj
                v_proj = layer.self_attn.v_proj
                if (
                    hasattr(q_proj, "lora_A")
                    and hasattr(k_proj, "lora_A")
                    and hasattr(v_proj, "lora_A")
                    and (getattr(q_proj, "base_layer", q_proj).bias is None)
                    and (getattr(k_proj, "base_layer", k_proj).bias is None)
                    and (getattr(v_proj, "base_layer", v_proj).bias is None)
                    and not _fast_lora.dora_blocks_fused(q_proj)
                    and not _fast_lora.dora_blocks_fused(k_proj)
                    and not _fast_lora.dora_blocks_fused(v_proj)
                    and not has_mxfp4_base(q_proj, k_proj, v_proj)
                    and not _has_packed_base(q_proj, k_proj, v_proj)
                    and not _fast_lora.lora_bias_blocks_fused(q_proj)
                    and not _fast_lora.lora_bias_blocks_fused(k_proj)
                    and not _fast_lora.lora_bias_blocks_fused(v_proj)
                ):
                    layer.self_attn.apply_qkv = apply_lora_qkv
                    if _qkv_input_shared:
                        layer.self_attn.__dict__[_fast_lora._QKV_INPUT_SHARED] = True
                    if float32_base:
                        layer.self_attn.__dict__[_fast_lora._BF16_AUTOCAST_ONLY] = True
                    n_qkv += 1
                else:
                    if model_type == "qwen2":
                        n_qkv += 1
                    else:
                        logger.warning_once(
                            "Not an error, but Unsloth cannot patch Attention layers with our manual autograd engine since either LoRA adapters\n"
                            "are not enabled or a bias term (like in Qwen) is used."
                        )

                o_proj = layer.self_attn.o_proj
                if (
                    hasattr(o_proj, "lora_A")
                    and (getattr(o_proj, "base_layer", o_proj).bias is None)
                    and not _fast_lora.dora_blocks_fused(o_proj)
                    and not has_mxfp4_base(o_proj)
                    and not _has_packed_base(o_proj)
                    and not _fast_lora.lora_bias_blocks_fused(o_proj)
                ):
                    layer.self_attn.apply_o = apply_lora_o
                    if float32_base:
                        layer.self_attn.__dict__[_fast_lora._BF16_AUTOCAST_ONLY] = True
                    n_o += 1
                else:
                    logger.warning_once(
                        "Not an error, but Unsloth cannot patch O projection layer with our manual autograd engine since either LoRA adapters\n"
                        "are not enabled or a bias term (like in Qwen) is used."
                    )

        unfused_reason = _fused_lora_skip_reason(
            lora_dropout, bias, fsdp = fused_lora_declined_for_fsdp
        ) + _lora_variant_note(model, active_adapter)
        if float32_base and n_qkv + n_o + n_mlp > 0:
            unfused_reason += (
                " The base weights are float32, so the fused LoRA kernels run under bfloat16 autocast"
                " (bf16 = True) and float32 training uses PEFT's forward."
            )
        logger.warning_once(
            f"Unsloth {__version__} patched {len(model.model.model.layers)} layers with "
            f"{n_qkv} QKV layers, {n_o} O layers and {n_mlp} MLP layers.{unfused_reason}",
        )
        if n_qkv + n_o + n_mlp > 0:
            # Only layers whose fused kernels were installed (the qwen2 fallback counts unfused QKV).
            set_deepspeed_fused_lora_leaf_modules(
                _fused_lora_layers(model.model.model.layers, _apply_lora_mlp)
            )
        patch_saving_functions(model)

        # Patch cross entropy loss labels; fixes #10.
        max_seq_length = model.max_seq_length
        internal_model = model
        while hasattr(internal_model, "model"):
            internal_model.max_seq_length = max_seq_length
            internal_model = internal_model.model
        internal_model.max_seq_length = max_seq_length
        # Since transformers 4.53, must turn on explicitly and must turn off explicitly
        for module in model.modules():
            module.max_seq_length = max_seq_length
        mark_unsloth_fast_path(model)

        internal_model = model
        while hasattr(internal_model, "model"):
            if hasattr(internal_model, "_saved_temp_tokenizer"):
                internal_model._saved_temp_tokenizer.padding_side = "right"
            internal_model = internal_model.model
        if hasattr(internal_model, "_saved_temp_tokenizer"):
            internal_model._saved_temp_tokenizer.padding_side = "right"

        collect_garbage(after = clean_gpu_cache)

        patch_peft_fast_inference(model)

        model.for_training = functools.partial(FastLlamaModel.for_training, model)
        model.for_inference = functools.partial(FastLlamaModel.for_inference, model)
        m = model
        while hasattr(m, "model"):
            m.for_training = functools.partial(FastBaseModel.for_training, m)
            m.for_inference = functools.partial(FastBaseModel.for_inference, m)
            m = m.model
        if not _defer_fp8_lora:
            enable_fp8_lora(model)
        _unsloth_install_pretrain_detector(model)
        install_frozen_prefix_skip(model)
        _legacy_block_compile(model)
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

        def _for_inference(m):
            if hasattr(m, "gradient_checkpointing"):
                m.gradient_checkpointing = False
            if hasattr(m, "training"):
                m.training = False
            if hasattr(m, "_saved_temp_tokenizer"):
                m._saved_temp_tokenizer.padding_side = "left"
            m._flag_for_generation = True

        m = model
        while hasattr(m, "model"):
            _for_inference(m)
            m = m.model
        _for_inference(m)
        # Since transformers 4.53, checkpointing must be turned off explicitly.
        for module in switch_training_mode(model, False):
            module.gradient_checkpointing = False

        if hasattr(model, "get_input_embeddings"):
            embeddings = model.get_input_embeddings()
            if hasattr(embeddings, "training"):
                embeddings.training = False
        if hasattr(model, "get_output_embeddings"):
            embeddings = model.get_output_embeddings()
            if hasattr(embeddings, "training"):
                embeddings.training = False

        # Restore use_cache that prepare_model_for_training disabled for gradient checkpointing; older unsloth_zoo lacks restore_use_cache.
        try:
            from unsloth_zoo.training_utils import restore_use_cache
            restore_use_cache(model)
        except ImportError:
            pass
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
                m._saved_temp_tokenizer.padding_side = "right"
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

        if hasattr(model, "get_input_embeddings"):
            embeddings = model.get_input_embeddings()
            if hasattr(embeddings, "training"):
                embeddings.training = True
        if hasattr(model, "get_output_embeddings"):
            embeddings = model.get_output_embeddings()
            if hasattr(embeddings, "training"):
                embeddings.training = True

        # Not only under GC: with a KV cache transformers drops the packed-sequence mask (padding-free rows leak).
        try:
            from unsloth_zoo.training_utils import disable_use_cache
            disable_use_cache(model)
        except ImportError:
            pass
        return model


from .rl import PatchFastRL

# Wrap the loader leaves before PatchFastRL so downstream patchers see the wrapped versions.
try:
    from unsloth_zoo.temporary_patches.moe_grouped_modulelist import wrap_loader_for_grouped_moe
    FastLlamaModel.from_pretrained = staticmethod(
        wrap_loader_for_grouped_moe(FastLlamaModel.from_pretrained)
    )
    FastLlamaModel.get_peft_model = staticmethod(
        wrap_loader_for_grouped_moe(FastLlamaModel.get_peft_model)
    )
except Exception:
    pass

PatchFastRL(FastLanguageModel = FastLlamaModel, trainers_when_asked = True)
