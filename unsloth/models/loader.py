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

from ._utils import (
    _prepare_model_for_qat,
    is_bfloat16_supported,
    is_vLLM_available,
    HAS_FLASH_ATTENTION,
    HAS_FLASH_ATTENTION_SOFTCAPPING,
    USE_MODELSCOPE,
    get_transformers_model_type,
    hf_login,
    # `_utils.py` owns this value; re-exporting preserves imports here and avoids a loader-to-`_utils` cycle.
    DISABLE_SDPA_MODEL_NAMES,
)
from ._custom_dtype import register_custom_dtype
from .._fp8_adapter import point_adapters_at_original, record_fp8_source
from ..bnb_shim import refuse_int8 as bnb_shim_refuse_int8, vllm_blocked as bnb_shim_vllm_blocked
from .granite import FastGraniteModel
from .llama import FastLlamaModel, logger, _vllm_will_load_weights, stock_transformers_family
from ._rope_scaling import _fold_rope_parameters
from .mistral import FastMistralModel
from .qwen2 import FastQwen2Model
from .qwen3 import FastQwen3Model
from .qwen3_moe import FastQwen3MoeModel
from .reap import reap_prune as _reap_prune, raise_if_unsaved_reap
from .cohere import FastCohereModel
from transformers import AutoConfig
from transformers import __version__ as transformers_version
from peft import PeftConfig, PeftModel
from .grouped_linear_lora import register_grouped_linear_lora_for_adapter
from .fp8_to_nf4 import track_explicit_4bit_request
from .inkling2_default_load import (
    inkling2_default_load_device_map,
    inkling2_default_load_scope,
    resolve_inkling2_default_load,
    resolve_inkling2_nf4_experts_only,
    inkling2_resolver_target,
)
from .onthefly_quant import onthefly_fp4_active, onthefly_lowbit_load
from .fsdp2_load import refuse_resize, table_rows
from .fsdp2_load import sharded_load_env as fsdp2_sharded_load_env
from .float8_training import (
    convert_model_to_float8_training,
    INT8_TRAINING_RECIPE,
    mark_fp8_lora,
    refuse_int8_training_in_float32,
    resolve_float8_training,
    resolve_fp8_lora,
    _target_cuda_index,
    check_int8_lora_model_gpus,
    int8_lora_from_env,
    fp8_checkpoint_kept_for_int8,
)
from .mistral_format import (
    MistralFormatRedirect,
    is_mistral_format_view,
    mistral_format_conversions_active,
    mistral_format_redirect,
    prepare_mistral_format_checkpoint,
)
from .lora_init import (
    adapter_used_fast_pissa,
    fast_lora_init,
    guard_copied_adapter_init,
    record_fast_pissa,
)
from ..tokenizers_v1 import tokenizers_v1_on_return
from .mapper import bf16_repo_loads_16bit
from .bnb_auto_offload import offload_4bit_that_does_not_fit
from .gguf_packed import gguf_packed_config_scope
from ._gc_load_scope import gc_freeze_during_load, patch_heap_walkers
from .loader_utils import (
    warn_fp8_checkpoint_remapped,
    DEFAULT_DEVICE_MAP,
    deepspeed_zero3_device_map,
    OFFLOAD_EMBEDDING_AUTO,
    _exclude_rope_inv_freq_from_ddp,
    _get_fp8_mode_and_check_settings,
    _adapter_fp8_source,
    _fp8_load_as_is,
    _fp8_checkpoint_is_prequantized,
    _first_fp8_notice_of_this_load,
    _keep_fp8_checkpoint_for_int8,
    _fp8_dequantize_quantization_config,
    _drop_fp8_dequantize_conversions,
    _loaded_quant_method,
    _fp8_needs_offline_quantize,
    _offline_quantize_to_fp8,
    _allow_perblock_checkpoint,
    _enable_float8_tensor_backward,
    _tag_model_with_fp8_torchao_config,
    get_model_name,
    gpt_oss_checkpoint_has_fused_experts,
    GptOssUnknownExpertLayoutError,
    quantization_config_is_bnb_4bit,
    refuse_gpt_oss_fused_4bit_float16,
    _prefer_legacy_lowercase_cache,
    is_distributed,
    is_automatic_device_map,
    prepare_device_map,
    requested_device_map,
    _offline_aware_load,
    _load_probe_memo_scope,
    _memo_config_probe,
    _resolved_revision,
    _cached_missing_adapter_error,
    _probed_adapter_commit,
    _restore_load_scoped_env,
    _resolve_checkpoint_tokenizer_name,
    _is_offline_related_error,
    raise_if_fast_inference_under_fsdp2,
)
import os, contextlib, contextvars, functools, re, sys, weakref
from .tp_env import tensor_parallel_env_load, tensor_parallel_env_peft

try:
    from huggingface_hub import get_token
except:
    try:
        from huggingface_hub.utils import get_token
    except:
        from huggingface_hub.utils._token import get_token
import importlib.util
from ..device_type import (
    xpu_keeps_explicit_bf16,
    xpu_vllm_refuses_bf16,
    is_hip,
    get_device_type,
    DEVICE_TYPE,
    DEVICE_TYPE_TORCH,
    DEVICE_COUNT,
    ALLOW_PREQUANTIZED_MODELS,
    ALLOW_BITSANDBYTES,
)

from unsloth_zoo.utils import Version, _get_dtype
from unsloth_zoo.hf_utils import dtype_from_config
from ..tiling import check_tiling_available, loader_tile_mlp

transformers_version = Version(transformers_version)
SUPPORTS_FOURBIT = transformers_version >= Version("4.37")
SUPPORTS_GEMMA = transformers_version >= Version("4.38")
SUPPORTS_GEMMA2 = transformers_version >= Version("4.42")
SUPPORTS_LLAMA31 = transformers_version >= Version("4.43.2")
SUPPORTS_LLAMA32 = transformers_version > Version("4.45.0")
SUPPORTS_GRANITE = transformers_version >= Version("4.46.0")
SUPPORTS_QWEN3 = transformers_version >= Version("4.50.3")
SUPPORTS_QWEN3_MOE = transformers_version >= Version("4.50.3")
SUPPORTS_FALCON_H1 = transformers_version >= Version("4.53.0")
SUPPORTS_GEMMA3N = transformers_version >= Version("4.53.0")
SUPPORTS_GPTOSS = transformers_version >= Version("4.55.0")
SUPPORTS_GEMMA4 = transformers_version >= Version("5.5.0")
# unsloth_zoo cannot share these models' vLLM weights with the training model.
VLLM_UNSUPPORTED_MODEL_TYPES = ("gpt_oss",)
INKLING2_MODEL_TYPES_VLLM = ("inkling2", "inkling2_loop")
# vLLM 0.34.0 has only Inkling v1, so the floor is 0.35.
INKLING2_MIN_VLLM = (0, 35)
# model_type -> unsloth_zoo.empty_model symbol that rebuilds it from vLLM; an older zoo falls back.
_VLLM_NEEDS_ZOO_SYMBOL = {"nemotron_h": "extract_nemotron_h_mixer"}
# vLLM 0.31 has no attention backend for these below sm80: TRITON_ATTN needs 96 KB shared memory
# for Gemma 4's 512-wide global heads (T4 has 64 KB), FlexAttention rejects its KV sharing.
VLLM_NEEDS_SM80_MODEL_TYPES = ("gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text")


def _inkling2_vllm_missing():
    import importlib.util

    try:
        from importlib.metadata import version as _version
        from packaging.version import Version

        vllm_version = _version("vllm")
        release = Version(vllm_version).release
    except Exception:
        return "vLLM is not installed"
    if tuple(release[:2]) < INKLING2_MIN_VLLM:
        return f"Inkling 2 needs vLLM >= 0.35 (native Inkling 2), found {vllm_version}"
    try:
        if importlib.util.find_spec("unsloth_zoo.vllm_inkling2") is None:
            return "this unsloth_zoo has no vllm_inkling2; upgrade unsloth_zoo"
    except Exception:
        return "this unsloth_zoo has no vllm_inkling2; upgrade unsloth_zoo"
    return None


def _vllm_unsupported_model_types(model_types):
    unsupported = [t for t in model_types if t in VLLM_UNSUPPORTED_MODEL_TYPES]
    inkling2 = [t for t in model_types if t in INKLING2_MODEL_TYPES_VLLM]
    if inkling2:
        why = _inkling2_vllm_missing()
        if why is not None:
            unsupported.extend(f"{t} ({why})" for t in inkling2)
    for model_type, symbol in _VLLM_NEEDS_ZOO_SYMBOL.items():
        if model_type in model_types:
            import unsloth_zoo.empty_model as zoo_empty_model
            if not hasattr(zoo_empty_model, symbol):
                unsupported.append(model_type)
    return unsupported


def _vllm_engine_device():
    """The card fast_inference's vLLM engine runs on: unsloth_zoo's target device (cuda:0), not the current one."""
    import torch
    try:
        from unsloth_zoo.vllm_utils import get_target_device
        return get_target_device()
    except Exception:
        return torch.device("cuda", 0)


def _vllm_needs_newer_gpu(model_types):
    """First model type vLLM cannot run on the engine's CUDA GPU (compute capability < 8), else None."""
    if DEVICE_TYPE != "cuda":
        return None
    model_type = next((t for t in model_types if t in VLLM_NEEDS_SM80_MODEL_TYPES), None)
    if model_type is None:
        return None
    import torch

    try:
        # Mixed hosts: the current card may differ from the engine's (vLLM's UniProcExecutor takes cuda:0).
        if torch.cuda.get_device_capability(_vllm_engine_device())[0] >= 8:
            return None
    except Exception:
        return None
    return model_type


# Transformers v5 meta-device loading corrupts non-persistent buffers (inv_freq); see _fix_rope_inv_freq() below.
_NEEDS_ROPE_FIX = transformers_version >= Version("5.0.0")
if SUPPORTS_GEMMA:
    from .gemma import FastGemmaModel
if SUPPORTS_GEMMA2:
    from .gemma2 import FastGemma2Model
if SUPPORTS_FALCON_H1:
    from .falcon_h1 import FastFalconH1Model
import torch
from ._utils import (
    patch_compiling_bitsandbytes,
    patch_model_and_tokenizer,
    prepare_model_for_kbit_training,
    apply_unsloth_gradient_checkpointing,
    patch_compiled_autograd,
    process_vision_info,
    unsloth_compile_transformers,
    fast_inference_setup,
    _requested_float32,
    _mark_requested_float32,
    _mark_forced_float32,
    _drop_float16_overflowing_attention_dropout,
    _ignore_block_swap_params_for_ddp,
    block_swap_shaped,
    snapshot_residual_lora_load,
    _mark_full_finetuning,
    _get_text_only_config,
    resolve_model_class,
    _is_seq2seq_lm_config,
    _is_family_text_decoder,
    _apply_text_only_key_mapping,
    _get_remote_composite_text_only,
    _merge_key_mapping,
    _convert_qwen3_asr_package_config,
    _rebase_user_quantization_config,
    _drop_text_only_key_mapping,
    _adapter_fits_text_model,
    set_task_config_attr,
    maybe_prefetch_hf_snapshot,
)

# Source of truth is unsloth_zoo.model_lists, re-exported for callers importing FORCE_FLOAT32 from here. The fallback list is unioned in so a newer unsloth still forces float32 for these archs against an older zoo.
_FORCE_FLOAT32_FALLBACK = [
    "embedding_gemma2",  # EmbeddingGemma 2: text-only loads have no gemma4 sub-config to match
    "gemma3,",
    "gemma3text",  # Gemma3TextModel (EmbeddingGemma, standalone text-only Gemma3)
    "gemma3n",
    "gemma4",  # Gemma4 (gemma4 / gemma4_text): float16 NaNs grad norms in the backward
    "glm4_moe",  # GLM-4.x MoE (glm4_moe / glm4_moe_lite): float16 NaNs grad norms
    "gpt_oss",
    "qwen3_5",  # Qwen3.5 GDN layers produce NaN grad norms in float16 training
    "qwen3_moe",  # Qwen3-MoE (Qwen3-30B-A3B): float16 NaNs grad norms in the backward
]
try:
    from unsloth_zoo import FORCE_FLOAT32 as _ZOO_FORCE_FLOAT32
    FORCE_FLOAT32 = list(_ZOO_FORCE_FLOAT32)
except ImportError:
    FORCE_FLOAT32 = []
for _mt in _FORCE_FLOAT32_FALLBACK:
    if not any(_mt in _entry for _entry in FORCE_FLOAT32):
        FORCE_FLOAT32.append(_mt)

global DISABLE_COMPILE_MODEL_NAMES
# Must be alphabetically sorted for each entry.


def _strip_unsloth_bnb_4bit_suffix(model_name: str) -> str:
    """Remove Unsloth 4bit suffixes without lowercasing (HF cache dirs are case-sensitive)."""
    s = model_name
    for suffix in ("-unsloth-bnb-4bit", "-bnb-4bit"):
        if len(s) >= len(suffix) and s.lower().endswith(suffix.lower()):
            s = s[: -len(suffix)]
    return s


def _precision_flags_conflict(load_in_4bit, load_in_8bit, load_in_16bit, load_in_fp8):
    return (
        int(load_in_4bit) + int(load_in_8bit) + int(load_in_16bit) + int(load_in_fp8 != False) >= 2
    )


def _revision_for_resolved_repo(
    revision,
    model_name,
    old_model_name,
    mapper_moved_name = False,
):
    """Drop `revision` once the requested repo has been remapped to another one. A revision names a branch/tag/SHA on the repo the caller asked for, but from_pretrained may resolve model_name to a different repo (a pre-quantized mirror, an fp8 temp dir, a ModelScope snapshot, a -bnb-4bit strip), where that ref does not exist. Only the mapper substitution answers to use_exact_model_name, so only suggest it when it would help."""
    # Hub repo ids are case-insensitive, so a spelling-only change is still the same repo.
    if revision is None or str(model_name).lower() == str(old_model_name).lower():
        return revision
    remedy = (
        " Pass `use_exact_model_name = True` to load your repo as-is." if mapper_moved_name else ""
    )
    logger.warning_once(
        f"Unsloth: Ignoring revision = `{revision}` since `{old_model_name}` resolved to "
        f"`{model_name}`, which does not have that revision.{remedy}"
    )
    return None


def _adapter_base_in_fp8(
    base,
    mapped,
    source,
    load_in_fp8,
    fast_inference,
    full_finetuning,
    load_in_4bit,
    load_in_8bit,
    load_in_16bit,
    *,
    text_only = False,
    token = None,
    trust_remote_code = False,
):
    revision = (source or {}).get("revision")
    if load_in_fp8 == False:
        if (source or {}).get("load_in_fp8") and _first_fp8_notice_of_this_load(base):
            pinned = f" at revision `{revision}`" if revision is not None else ""
            print(
                f"Unsloth: this LoRA was trained on `{base}`{pinned} converted to FP8. To load it the same way, pass "
                f"`load_in_4bit = False, load_in_fp8 = {source['load_in_fp8']!r}`."
            )
        return mapped, None
    if (
        _precision_flags_conflict(load_in_4bit, load_in_8bit, load_in_16bit, load_in_fp8)
        or not _fp8_needs_offline_quantize(mapped, base, fast_inference)
        or _fp8_load_as_is(base, revision, token, trust_remote_code)
    ):
        return mapped, None
    if load_in_fp8 is True and (source or {}).get("load_in_fp8") == "block":
        load_in_fp8 = "block"
    fp8_mode = _get_fp8_mode_and_check_settings(
        load_in_fp8, fast_inference, full_finetuning, load_in_4bit, load_in_8bit, load_in_16bit
    )
    return (
        _offline_quantize_to_fp8(
            base,
            fp8_mode,
            text_only = text_only,
            revision = revision,
            token = token,
            trust_remote_code = trust_remote_code,
        ),
        fp8_mode,
    )


def _adapter_base_revision(source, fp8_mode, model_name, base, use_exact_model_name, vllm_loads):
    revision = (source or {}).get("revision")
    if revision is None or fp8_mode is not None:
        return None
    if vllm_loads:
        logger.warning_once(
            f"Unsloth: Ignoring revision = `{revision}` of `{base}` since vLLM loads weights "
            "from the default branch. Use `fast_inference = False` to load a pinned revision."
        )
        return None
    return _revision_for_resolved_repo(revision, model_name, base, not use_exact_model_name)


def _record_modelscope_repo_id(model, repo_id, local_dir):
    """A ModelScope load hands transformers the local snapshot, which becomes the model's name: PEFT copies it into adapter_config.json and the merge reads it as the base, so a 4bit snapshot refuses merged_16bit / GGUF and the adapter names a path on this machine only (#3726). Record the repo id, as a Hub load does."""
    if repo_id is None or local_dir is None:
        return
    from transformers import PreTrainedModel

    resolved = os.path.realpath(str(local_dir))
    for module in model.modules():
        if not isinstance(module, PreTrainedModel):
            continue
        for owner, attr in ((module, "name_or_path"), (module.config, "_name_or_path")):
            value = getattr(owner, attr, None)
            if isinstance(value, str) and value and os.path.realpath(value) == resolved:
                setattr(owner, attr, repo_id)
                # A non-PEFT GGUF export still converts the snapshot in place.
                module._unsloth_modelscope_snapshot = str(local_dir)


def _record_hub_location(model, cache_dir, subfolder, variant):
    if cache_dir is not None:
        model._unsloth_hub_cache_dir = os.fspath(cache_dir)
    if subfolder:
        model._unsloth_hub_subfolder = str(subfolder)
    if variant:
        model._unsloth_hub_variant = str(variant)


def _modelscope_snapshot_or_none(repo_id):
    """ModelScope snapshot of an adapter's base, or None to load it by repo id from the Hugging Face Hub as before: the base need not be mirrored on ModelScope."""
    from modelscope import snapshot_download
    try:
        return snapshot_download(repo_id)
    except Exception as e:
        logger.warning_once(
            f"Unsloth: Could not download `{repo_id}` from ModelScope ({e}), loading it from Hugging Face."
        )
        return None


def _revision_for_tokenizer_repo(
    tokenizer_name,
    model_name,
    old_model_name,
    revision,
    model_revision,
    is_peft = False,
):
    """Pick the revision for whichever repo the tokenizer is actually read from. It is not always the base model's: an adapter-hosted tokenizer is a separate repo with its own history, so it keeps the caller's ref even though the base model does not, while an unset tokenizer_name follows the resolved model_name. On a plain load the tokenizer belongs to the same model as the weights, so it follows model_revision even when the caller named its repo directly: a remap has already dropped the pin off the weights, and a pinned tokenizer beside a mirror's default-branch weights is the ref mismatch this gate exists to avoid."""
    repo = str(tokenizer_name if tokenizer_name else model_name).lower()
    if is_peft and repo == str(old_model_name).lower():
        return revision
    if repo == str(model_name).lower():
        return model_revision
    return None


def _config_get(
    config,
    field_name,
    default = None,
):
    if isinstance(config, dict):
        return config.get(field_name, default)
    return getattr(config, field_name, default)


def _loaded_skip_modules(model_config):
    """The skip list the load actually used, for the synthetic config stamped after it. Whatever ended up on the loaded model is the authority: a pre-quantized checkpoint brings its own list and transformers prefers it over any runtime config, while on-the-fly quantization gets the one Unsloth built. None (transformers picked the output head itself) and [] (told to exclude nothing) are different instructions on reload, so neither is normalized away."""
    return _config_get(
        getattr(model_config, "quantization_config", None) or {},
        "llm_int8_skip_modules",
    )


def _config_uses_remote_code(config):
    """Whether the model code lives outside transformers: an `auto_map` naming a model or
    config class, on this config or a sub-config, or a config class out of
    `transformers_modules`. The flag alone does not mean remote code, and skipping the
    compiler for a native architecture costs the fast LoRA forward, the fused loss and the
    compiled norms. No config keeps the old, conservative answer."""
    if config is None:
        return True

    def _remote(cfg):
        if (getattr(type(cfg), "__module__", "") or "").startswith("transformers_modules"):
            return True
        auto_map = getattr(cfg, "auto_map", None)
        if isinstance(cfg, dict):
            auto_map = cfg.get("auto_map", auto_map)
        if not auto_map:
            return False
        config_is_native = (getattr(type(cfg), "__module__", "") or "").startswith("transformers.")
        # A custom tokenizer, processor or feature extractor is not code the compiler traces.
        return any(
            str(k).startswith("AutoModel")
            or (str(k).startswith("AutoConfig") and not config_is_native)
            for k in auto_map
        )

    # Sub-configs nest: walk every level, since a remote child read as native breaks the compiler
    try:
        from transformers import PretrainedConfig as _config_class
    except Exception:
        _config_class = ()

    def _is_config(value):
        return isinstance(value, dict) or (bool(_config_class) and isinstance(value, _config_class))

    def _children(node):
        if isinstance(node, dict):
            return [value for value in node.values() if _is_config(value)]
        names = ["text_config", "vision_config", "audio_config"]
        # Instance read: transformers 4.57 makes backbone configs' `sub_configs` a property.
        sub_configs = getattr(node, "sub_configs", None)
        for sub in sub_configs if isinstance(sub_configs, dict) else ():
            if sub not in names:
                names.append(sub)
        # A callable (e.g. a Mock) is not a config.
        children = [
            child
            for child in (getattr(node, name, None) for name in names)
            if child is not None and (_is_config(child) or not callable(child))
        ]
        try:
            children.extend(value for value in vars(node).values() if _is_config(value))
        except TypeError:
            pass
        return children

    pending = [(config, 0)]
    seen = set()
    while pending:
        current, depth = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if _remote(current):
            return True
        children = _children(current)
        if not children:
            continue
        # Past the bound, answer conservatively.
        if depth >= 8:
            return True
        pending.extend((child, depth + 1) for child in children)
    return False


def _config_diff(config):
    if isinstance(config, dict):
        return config
    to_diff_dict = getattr(config, "to_diff_dict", None)
    if callable(to_diff_dict):
        try:
            diff = to_diff_dict()
            if isinstance(diff, dict):
                return diff
        except Exception:
            pass
    return {}


def _is_mistral_format_checkpoint(
    model_name,
    token = None,
    revision = None,
    local_files_only = False,
):
    # Meta's original Llama checkpoints also ship `params.json`, so require a Mistral-only file.
    markers = ("tekken.json", "consolidated.safetensors", "consolidated.safetensors.index.json")
    try:
        if os.path.isdir(model_name):
            has = lambda name: os.path.isfile(os.path.join(model_name, name))
        else:
            if local_files_only:
                return False
            from huggingface_hub import file_exists
            has = lambda name: file_exists(model_name, name, revision = revision, token = token)
        return has("params.json") and not has("config.json") and any(has(m) for m in markers)
    except Exception:
        return False


def _adapter_base_is_mistral_format(
    model_name,
    token,
    revision,
    local_files_only,
    cache_dir = None,
):
    # A cached config.json settles it without a Hub request (most adapter bases).
    if not os.path.isdir(model_name):
        try:
            from huggingface_hub import try_to_load_from_cache
            if isinstance(
                try_to_load_from_cache(
                    model_name, "config.json", revision = revision, cache_dir = cache_dir
                ),
                str,
            ):
                return False
        except Exception:
            pass
    return _is_mistral_format_checkpoint(model_name, token, revision, local_files_only)


def _mistral_format_error(model_name):
    return (
        f"Unsloth: `{model_name}` is a checkpoint in Mistral's own format: it ships `params.json` "
        "and no `config.json`, and transformers has no modeling code for it (the model card says "
        "so and points at vLLM).\n"
        "Unsloth trains through transformers, so this checkpoint cannot be loaded for training "
        "until transformers gains an implementation or a transformers-format conversion of the "
        "weights is published. For inference use vLLM with mistral-common, as the model card "
        "describes.\n"
        "If you meant a transformers-format repo, check the repo id: the converted uploads carry "
        "a `config.json`."
    )


from ._transformers_minimum import _raise_if_transformers_too_old


def _has_sequence_classification_architecture(config):
    architectures = _config_get(config, "architectures", None) or []
    return any(str(arch).endswith("ForSequenceClassification") for arch in architectures)


# Each name must also be in vision.py _multimodal_auto_classes(), since it picks the processor
_OMNI_AUTO_CLASS_NAMES = (
    "AutoModelForImageTextToText",
    "AutoModelForTextToWaveform",
    # transformers 5 maps speech-to-text models (Voxtral, Qwen2-Audio) only here.
    "AutoModelForMultimodalLM",
)


def _refuse_network_share_adapter_base(model_name, peft_config):
    """On Windows a Hub adapter's UNC base would probe a host the repo chose (SMB, NTLM leak).
    Local adapter folders are the user's own and are left alone."""
    base = getattr(peft_config, "base_model_name_or_path", None)
    if not isinstance(base, str) or not base or os.path.isdir(model_name):
        return
    try:
        from unsloth_zoo.vision_utils import _is_network_share
    except ImportError:  # an older unsloth_zoo: plain UNC paths only

        def _is_network_share(path):
            p = path.replace("\\", "/")
            host = p[2:].split("/", 1)[0].lower()
            return (
                os.name == "nt"
                and p.startswith("//")
                and host not in ("", ".", "?", "localhost", "127.0.0.1", "wsl$", "wsl.localhost")
            )

    if _is_network_share(base):
        raise ValueError(
            f"Unsloth: The adapter {model_name} names a base model on a network share ({base!r}). "
            "Refusing to load it: download the base model and load the adapter from a local folder instead."
        )


def _refuse_network_share_raw_adapter_base(
    model_name,
    local_dir = None,
    **kwargs,
):
    """Check the base a Hub repo's raw adapter_config.json names; transformers loads it even when PEFT cannot parse it."""
    if os.path.isdir(model_name):
        return
    try:
        import json
        from transformers.utils import find_adapter_config_file

        if local_dir is not None:
            config_file = os.path.join(local_dir, "adapter_config.json")
        else:
            config_file = find_adapter_config_file(model_name, **kwargs)
        with open(config_file, encoding = "utf-8") as file:
            base = json.load(file).get("base_model_name_or_path")
    except Exception:
        # No adapter_config.json or not JSON: transformers swaps in no base either.
        return
    from types import SimpleNamespace

    _refuse_network_share_adapter_base(model_name, SimpleNamespace(base_model_name_or_path = base))


def _adapter_file_shapes(path):
    if path.endswith(".safetensors"):
        from safetensors import safe_open
        with safe_open(path, framework = "pt") as handle:
            return {key: tuple(handle.get_slice(key).get_shape()) for key in handle.keys()}
    from unsloth.import_fixes import refuse_pickle_checkpoint_on_old_torch

    refuse_pickle_checkpoint_on_old_torch(path)
    state_dict = torch.load(path, map_location = "meta", weights_only = True)
    return {key: tuple(value.shape) for key, value in state_dict.items()}


def _adapter_weight_shapes(
    adapter_name,
    token = None,
    revision = None,
    local_files_only = False,
    cache_dir = None,
    header_only = False,
):
    """{tensor name: shape} of a saved adapter without loading weights, or None. header_only range-reads an uncached hub header."""
    filenames = ("adapter_model.safetensors", "adapter_model.bin")
    try:
        local = os.path.expanduser(adapter_name)
        if os.path.isdir(local):
            for filename in filenames:
                path = os.path.join(local, filename)
                if os.path.exists(path):
                    return _adapter_file_shapes(path)
            return None
        from huggingface_hub import hf_hub_download

        for filename in filenames:
            try:
                path = hf_hub_download(
                    adapter_name,
                    filename,
                    revision = revision,
                    token = token,
                    cache_dir = cache_dir,
                    local_files_only = local_files_only or header_only,
                )
            except Exception:
                continue
            return _adapter_file_shapes(path)
        if header_only and not local_files_only:
            from huggingface_hub import parse_safetensors_file_metadata
            metadata = parse_safetensors_file_metadata(
                adapter_name, "adapter_model.safetensors", revision = revision, token = token
            )
            return {key: tuple(info.shape) for key, info in metadata.tensors.items()}
    except Exception:
        pass
    return None


def _adapter_weight_keys(
    adapter_name,
    token = None,
    revision = None,
    local_files_only = False,
    cache_dir = None,
):
    """Tensor names of a saved adapter without loading weights, or None."""
    shapes = _adapter_weight_shapes(
        adapter_name,
        token = token,
        revision = revision,
        local_files_only = local_files_only,
        cache_dir = cache_dir,
    )
    return None if shapes is None else list(shapes)


_ADAPTER_VOCAB_SUFFIXES = (
    "embed_tokens.weight",
    "lm_head.weight",
    "wte.weight",
    "word_embeddings.weight",
    "embed_in.weight",
    "embed_out.weight",
)


def _adapter_vocab_rows(adapter_name, **hub_kwargs):
    rows = []
    for key, shape in (_adapter_weight_shapes(adapter_name, **hub_kwargs) or {}).items():
        if len(shape) != 2:
            continue
        key = (
            key.replace(".base_layer.", ".")
            .replace(".token_adapter.", ".")
            .replace(".lora_B.", ".")
        )
        if key.endswith(_ADAPTER_VOCAB_SUFFIXES):
            rows.append(shape[0])
        elif key.endswith("lora_embedding_A") or ".lora_embedding_A." in key:
            rows.append(shape[1])
    return max(rows, default = None)


def _adapter_token_rows(adapter_name, **hub_kwargs):
    """`trainable_token_indices` adapters save the trained rows only, so their highest token id sizes the table."""
    from peft import PeftConfig

    try:
        indices = PeftConfig.from_pretrained(adapter_name, **hub_kwargs).trainable_token_indices
    except Exception:
        return None
    if isinstance(indices, dict):
        indices = [i for rows in indices.values() for i in rows]
    return max(indices) + 1 if indices else None


def _output_vocab_rows(output):
    """Row count of `output` without reading `.weight` on a packed GGUF head (which decodes the whole matrix)."""
    if getattr(output, "_unsloth_packed_lm_head", False) or "weight" not in getattr(
        output, "_parameters", {}
    ):
        out_features = getattr(output, "out_features", None)
        if isinstance(out_features, int):
            return out_features
    return table_rows(output.weight)


def _resize_vocab(model, new_size):
    refuse_resize(model, new_size)
    try:
        getter = getattr(model, "get_output_embeddings", None)
        output = getter() if callable(getter) else None
    except Exception:
        output = None
    if (
        output is not None
        and getattr(output, "_unsloth_packed_lm_head", False)
        and new_size != getattr(output, "out_features", None)
    ):
        # Densify once: resize_token_embeddings reads `.weight` repeatedly.
        densify = getattr(output, "unsloth_densify", None)
        if callable(densify):
            densify(reason = "resizing the vocabulary needs a dense lm_head")
    model.resize_token_embeddings(new_size)
    # resize_token_embeddings rebuilds the embedding and drops _hf_hook, so this is the last module swap of all, after every repair above.
    try:
        from unsloth.models.vision import _repair_dispatch_hooks
        _repaired = _repair_dispatch_hooks(model)
        if _repaired:
            logger.info(
                f"Unsloth: re-attached dispatch hooks to {_repaired} module(s) "
                "left unhooked by the vocabulary resize."
            )
    except Exception as _exc:
        logger.warning(
            f"Unsloth: could not check the dispatch hooks after resizing "
            f"the vocabulary ({type(_exc).__name__}: {_exc})."
        )


def _replay_added_rows(model, gguf_load = False):
    """Rebuild the added rows from the tokenizer's recipe; PEFT saves only the trained ones on a GGUF base."""
    # gguf_load: _remember_gguf_load runs after from_pretrained returns, so callers pass the flag.
    if not gguf_load and "_unsloth_added_rows" not in getattr(model, "__dict__", {}):
        return False
    from ._utils import ADDED_ROWS_KEY, saved_tokenizer

    tokenizer = saved_tokenizer(model)
    history = (getattr(tokenizer, "init_kwargs", None) or {}).get(ADDED_ROWS_KEY)
    if not isinstance(history, list) or not history:
        return False
    try:
        from unsloth_zoo.tokenizer_utils import _initialize_added_rows, _round_up_vocab

        first = history[0]
        base = first[0] if isinstance(first, list) and first else None
        if type(base) is not int:
            return False
        rows = table_rows(model.get_input_embeddings().weight)
        output = model.get_output_embeddings()
        out_rows = _output_vocab_rows(output) if output is not None else base
    except Exception:
        return False
    if rows not in (base, len(tokenizer)) or out_rows not in (base, rows):
        return False
    size, previous = base, None
    for entry in history:
        if not isinstance(entry, list) or len(entry) != 6:
            return False
        old_rows, start, end, multiple, pieces, alpha = entry
        if not all(type(i) is int for i in (old_rows, start, end)) or old_rows != size:
            return False
        if (
            not 0 < start <= size
            or not start < end <= len(tokenizer)
            or previous not in (None, start)
        ):
            return False
        if multiple is not None and (type(multiple) is not int or multiple <= 1):
            return False
        if type(alpha) not in (int, float) or not 0 <= alpha <= 1:
            return False
        if pieces is not None and (
            not isinstance(pieces, list)
            or len(pieces) != end - start
            or any(
                not isinstance(p, list) or any(type(i) is not int or not 0 <= i < start for i in p)
                for p in pieces
            )
        ):
            return False
        previous = end
        if end > size:
            size = _round_up_vocab(end, multiple)
    if previous != len(tokenizer):
        return False
    if rows != base or out_rows != base:
        _resize_vocab(model, base)
    for _, start, end, multiple, pieces, alpha in history:
        _initialize_added_rows(model, start, end, multiple, pieces, alpha)
    print(
        f"Unsloth: rebuilt the {previous - base} token rows add_new_tokens added before training."
    )
    return True


def _grow_vocab_for_adapter(model, adapter_name, **hub_kwargs):
    """An adapter trained after adding tokens saves more embedding rows than its base, which PeftModel refuses to load (#1215)."""
    rows = _adapter_vocab_rows(adapter_name, **hub_kwargs)
    trained_rows_only = rows is None
    if trained_rows_only:
        rows = _adapter_token_rows(adapter_name, **hub_kwargs)
    if rows is None:
        return False
    try:
        current = table_rows(model.get_input_embeddings().weight)
        # patch_model_and_tokenizer grows only the input embedding to len(tokenizer), so lm_head can still be short.
        output = model.get_output_embeddings()
        if output is not None:
            current = min(current, _output_vocab_rows(output))
    except Exception:
        return False
    if rows <= current:
        return False
    if trained_rows_only:
        from ._utils import saved_tokenizer

        # Tokens added after the last trained one need a row too.
        tokenizer = saved_tokenizer(model)
        rows = max(rows, len(tokenizer) if hasattr(tokenizer, "__len__") else 0)
    print(f"Unsloth: the adapter adds tokens, so the vocabulary grows from {current} to {rows}.")
    _resize_vocab(model, rows)
    return True


def _composition_children(model_config):
    names = [
        name[: -len("_config")]
        for name in (getattr(model_config, "sub_configs", None) or {})
        if name.endswith("_config")
    ]
    return tuple(names) or ("thinker",)


def _adapter_targets_text_core(
    peft_config,
    weight_keys = None,
    wrapper_children = ("thinker",),
):
    """True when an adapter was trained on an extracted thinker (`text_only = True`).

    Saved keys decide (wrapper-trained keys are rooted at a wrapper child); else the saved
    regex. A leaf-name list matches either layout, so it cannot decide alone.
    """
    children = set(wrapper_children)
    if weight_keys:
        roots = {
            (key[len("base_model.model.") :] if key.startswith("base_model.model.") else key).split(
                ".", 1
            )[0]
            for key in weight_keys
        }
        return not (roots & children)
    targets = getattr(peft_config, "target_modules", None)
    return isinstance(targets, str) and not any(child in targets for child in children)


def _is_forwardless_composition(
    model_config,
    trust_remote_code = None,
    **hub_kwargs,
):
    # Only a wrapper with no forward (Qwen3-Omni) can have a thinker-trained adapter; VLM adapters never.
    auto_class = _resolve_omni_auto_model(
        model_config, trust_remote_code = trust_remote_code, **hub_kwargs
    )
    model_class = (
        resolve_model_class(
            auto_class, model_config, trust_remote_code = trust_remote_code, **hub_kwargs
        )
        if auto_class is not None
        else None
    )
    if model_class is None:
        return False
    forward = getattr(model_class, "forward", None)
    return forward is None or forward is torch.nn.Module.forward


def _config_has_native_class(auto_class, config):
    """True when transformers itself maps ``type(config)`` in ``auto_class`` (no repo code needed)."""
    try:
        return auto_class is not None and type(config) in auto_class._model_mapping
    except Exception:
        return False


def _compiled_auto_model(auto_model):
    """The compiled replacement of a concrete `auto_model` class, else `auto_model` unchanged.

    unsloth_compile_transformers swaps the class in its modeling module, which an Auto class
    resolves at load time; a class the caller imported earlier (the Whisper notebook passes
    WhisperForConditionalGeneration) still points at the stock one and skips every compiled forward.
    """
    if not isinstance(auto_model, type) or getattr(auto_model, "_model_mapping", None) is not None:
        return auto_model
    module = sys.modules.get(getattr(auto_model, "__module__", None) or "")
    replacement = getattr(module, auto_model.__name__, None) if module is not None else None
    if (
        isinstance(replacement, type)
        and replacement is not auto_model
        and replacement.__name__ == auto_model.__name__
        and callable(getattr(replacement, "from_pretrained", None))
        and _built_by_unsloth_compiler(replacement)
    ):
        return replacement
    return auto_model


def _sync_registered_auto_classes(auto_model):
    """Point registered Auto classes at their module's current class: register() stores the class object, so the
    compiler's module swap would otherwise be missed."""
    extra = getattr(getattr(auto_model, "_model_mapping", None), "_extra_content", None)
    if not isinstance(extra, dict):
        return
    for config_class, model_class in list(extra.items()):
        if not isinstance(model_class, type):
            continue
        # A class of Unsloth's own names the modeling module it was added to; its source lives elsewhere.
        home = getattr(model_class, "_unsloth_modeling_module", None) or model_class.__module__
        module = sys.modules.get(home or "")
        current = getattr(module, model_class.__name__, None) if module is not None else None
        if (
            isinstance(current, type)
            and current is not model_class
            and current.__name__ == model_class.__name__
            and callable(getattr(current, "from_pretrained", None))
            and (_built_by_unsloth_compiler(current) or _built_by_unsloth_compiler(model_class))
        ):
            extra[config_class] = current


def _built_by_unsloth_compiler(cls):
    """True when `cls` is exported by a module the compiler generated (unsloth_compiled_module_*).

    The compiled class keeps the original `__module__`, so check where it actually lives; a same-named
    class another library rebound in the modeling module is not taken.
    """
    for name, module in list(sys.modules.items()):
        if (
            name.rsplit(".", 1)[-1].startswith("unsloth_compiled_module_")
            and getattr(module, cls.__name__, None) is cls
        ):
            return True
    return False


def _has_vision_config(config):
    # Qwen2.5-Omni checkpoints name `Qwen2_5OmniModel` (no ForConditionalGeneration) and nest vision under thinker_config.
    return any(
        hasattr(sub, "vision_config") for sub in (config, getattr(config, "thinker_config", None))
    )


def _resolve_omni_auto_model(
    model_config,
    trust_remote_code = None,
    **hub_kwargs,
):
    """A multimodal auto class that really maps this config, or None.

    Qwen3-Omni names Qwen3OmniMoeForConditionalGeneration so it reads as a VLM,
    but transformers registers qwen3_omni_moe only under
    AutoModelForTextToWaveform, and asking a class with no mapping is a hard
    load failure, not a fallback.
    """
    import transformers

    for name in _OMNI_AUTO_CLASS_NAMES:
        auto_class = getattr(transformers, name, None)
        if auto_class is None:
            continue
        try:
            if (
                resolve_model_class(
                    auto_class, model_config, trust_remote_code = trust_remote_code, **hub_kwargs
                )
                is not None
            ):
                return auto_class
        except Exception:
            continue
    # Never fall back to the concrete class: no auto mapping holds it, so it downgrades to AutoTokenizer
    return None


def _resolve_speech_seq2seq_auto_model(
    model_config,
    trust_remote_code = None,
    **hub_kwargs,
):
    """AutoModelForSpeechSeq2Seq when it maps this config (Whisper, Moonshine), else None."""
    import transformers

    auto_class = getattr(transformers, "AutoModelForSpeechSeq2Seq", None)
    try:
        if auto_class is not None and resolve_model_class(
            auto_class, model_config, trust_remote_code = trust_remote_code, **hub_kwargs
        ):
            return auto_class
    except Exception:
        pass
    return None


def _resolve_audio_lm_auto_model(
    model_config,
    trust_remote_code = None,
    **hub_kwargs,
):
    """The causal or seq2seq LM auto class that builds this audio config's full model
    (AudioFlamingo3 registers only as a seq2seq LM on transformers 5.17), else None."""
    import transformers

    for name in ("AutoModelForCausalLM", "AutoModelForSeq2SeqLM"):
        auto_class = getattr(transformers, name, None)
        try:
            if _audio_lm_class(
                auto_class, model_config, trust_remote_code = trust_remote_code, **hub_kwargs
            ):
                return auto_class
        except Exception:
            continue
    return None


_AUDIO_HEAD_AUTO_CLASS_NAMES = (
    "AutoModelForCTC",
    "AutoModelForTDT",
    "AutoModelForAudioClassification",
    "AutoModelForAudioFrameClassification",
    "AutoModelForAudioXVector",
    "AutoModel",
)


def _resolve_audio_auto_model(
    model_config,
    include_bare = True,
    trust_remote_code = None,
    **hub_kwargs,
):
    """The auto class whose mapped class is the checkpoint's own architecture (Wav2Vec2ForCTC,
    ASTForAudioClassification, a bare WavLMModel), else None."""
    import transformers

    architectures = getattr(model_config, "architectures", None) or ()
    if not architectures:
        return None
    for name in _AUDIO_HEAD_AUTO_CLASS_NAMES:
        if name == "AutoModel" and not include_bare:
            continue
        auto_class = getattr(transformers, name, None)
        try:
            model_class = auto_class and resolve_model_class(
                auto_class, model_config, trust_remote_code = trust_remote_code, **hub_kwargs
            )
        except Exception:
            model_class = None
        if model_class is not None and getattr(model_class, "__name__", None) == architectures[0]:
            return auto_class
    return None


def _resolve_non_vlm_auto_model(model_config, **_probe_hub_kwargs):
    """CTC / audio classification / bare audio encoders load their own head. A causal-LM mapping
    (WhisperConfig -> WhisperForCausalLM) yields only to an audio head the checkpoint names."""
    causal_maps = (
        resolve_model_class(AutoModelForCausalLM, model_config, **_probe_hub_kwargs) is not None
    )
    return (
        _resolve_audio_auto_model(model_config, include_bare = not causal_maps, **_probe_hub_kwargs)
        # moonshine-streaming's repo config names no architectures; only its speech seq2seq class builds it.
        or (
            None
            if causal_maps
            else _resolve_speech_seq2seq_auto_model(model_config, **_probe_hub_kwargs)
        )
        or AutoModelForCausalLM
    )


def _get_user_task_config_attrs(user_config):
    if user_config is None:
        return {}
    diff = _config_diff(user_config)
    attrs = {}
    for key in ("id2label", "label2id", "problem_type"):
        if key in diff:
            attrs[key] = _config_get(user_config, key, diff.get(key))
    if isinstance(user_config, dict) and "num_labels" in user_config:
        attrs["num_labels"] = user_config["num_labels"]
    elif _has_sequence_classification_architecture(user_config):
        num_labels = _config_get(user_config, "num_labels", None)
        if num_labels is not None:
            attrs["num_labels"] = num_labels
    elif "id2label" in attrs:
        try:
            attrs["num_labels"] = len(attrs["id2label"])
        except TypeError:
            pass
    return attrs


DISABLE_COMPILE_MODEL_NAMES = [
    "aya_vision",
    "modernbert",
    "granite,llava_next",  # Granite-vision 3
]


def _dsv41_gguf_trains_eager(gguf_packed):
    # Compiled, every layer type x packed quant layout is its own graph (UD-IQ1_S: ~1 h first step, slower steps).
    if not gguf_packed or os.environ.get("UNSLOTH_DSV41_GGUF_COMPILE", "0") == "1":
        return False
    if os.environ.get("UNSLOTH_COMPILE_DISABLE", "0").lower() not in (
        "1",
        "true",
        "yes",
        "partial",
    ):
        print(
            "Unsloth: DeepSeek-V4.1 GGUF trains without torch.compile (one compiled graph per layer type and quant "
            "layout: about an hour to compile, slower steps). Set UNSLOTH_DSV41_GGUF_COMPILE=1 to compile anyway."
        )
    return True


def _set_partial_compile_disable():
    # Keep a full disable full; true/yes become "1" since zoo only reads "1" / "partial" as off.
    value = os.environ.get("UNSLOTH_COMPILE_DISABLE", "0").lower()
    os.environ["UNSLOTH_COMPILE_DISABLE"] = "1" if value in ("1", "true", "yes") else "partial"


# Architectures with gated-deltanet (linear attention) layers. Unsloth bundles the flash-linear-attention Triton kernels, so no install is needed; transformers falls back to the much slower pure PyTorch path only when they cannot be enabled.
FLA_MODEL_TYPE_PREFIXES = ("qwen3_next", "qwen3_5", "kimi_linear", "olmo_hybrid")
_fla_advised = False


def _exaone_moe_windows_need_support(config, windows):
    layer_types = getattr(config, "layer_types", None) or []
    single = getattr(config, "sliding_window", None)
    for layer_type, window in zip(layer_types, windows or []):
        if layer_type == "sliding_attention" and window and window != single:
            return True
    return False


# Config fields only modeling code reads; transformers without them silently builds another network (huggingface/transformers#47802).
_MODELING_ONLY_CONFIG_FIELDS = {
    "exaone_moe": (
        ("swiglu_limits", lambda config, v: any(float(x or 0) for x in (v or []))),
        ("sliding_windows", _exaone_moe_windows_need_support),
    ),
}


def _raise_if_modeling_ignores_config(config, model_types):
    """Refuse a checkpoint whose config needs modeling features this transformers lacks."""
    if config is None:
        return
    for model_type in model_types or []:
        fields = _MODELING_ONLY_CONFIG_FIELDS.get(model_type)
        if not fields:
            continue
        needed = [
            name
            for name, needs in fields
            if getattr(config, name, None) is not None and needs(config, getattr(config, name))
        ]
        if not needed:
            continue
        try:
            import importlib, inspect as _inspect
            source = _inspect.getsource(
                importlib.import_module(f"transformers.models.{model_type}.modeling_{model_type}")
            )
        except Exception:
            continue
        missing = [name for name in needed if name not in source]
        if not missing:
            continue
        message = (
            f"Unsloth: this {model_type} checkpoint sets {', '.join(missing)}, which the installed "
            f"transformers {transformers_version} ignores, so it would load and train a different "
            "network than the one released (for K-EXAONE 2.0: no SwiGLU clamp and a 4096 window on "
            "every sliding layer instead of 128). Install a transformers that supports it "
            "(huggingface/transformers#47802), or set UNSLOTH_ALLOW_IGNORED_CONFIG=1 to load anyway."
        )
        if os.environ.get("UNSLOTH_ALLOW_IGNORED_CONFIG", "0") == "1":
            logger.warning(message)
            return
        raise RuntimeError(message)


def _maybe_advise_fla_install(model_types):
    """One-time note when a gated-deltanet model loads without the fast kernels. They ship with Unsloth, so this fires only when they could not be enabled on this platform (no CUDA, torch < 2.7 or triton < 3.3) or when Unsloth deliberately disabled them as known-broken on this GPU / Triton combination, i.e. exactly when transformers uses the slow pure PyTorch path."""
    global _fla_advised
    if _fla_advised:
        return
    if model_types is None:
        return
    if isinstance(model_types, str):
        model_types = [model_types]  # a lone string would otherwise iterate chars
    try:
        if not any(
            isinstance(t, str) and t.startswith(FLA_MODEL_TYPE_PREFIXES) for t in model_types
        ):
            return
        from transformers.utils.import_utils import is_flash_linear_attention_available
        if is_flash_linear_attention_available():
            return  # bundled (or user-installed) fast kernels are active
    except Exception:
        return
    _fla_advised = True
    # Prefer unsloth_zoo's reason when it disabled the kernels on purpose: the generic text blames CUDA / torch / triton minimums, all satisfied on an H100 that hit the fla #640 Triton miscompile, so it would point that user in the wrong direction.
    try:
        from unsloth_zoo.temporary_patches.fla_vendor import fla_unavailable_reason
        reason = fla_unavailable_reason()
    except Exception:
        reason = None
    if reason:
        print(reason)
        return
    print(
        "Unsloth: This model uses gated-deltanet linear attention layers. Unsloth\n"
        "bundles the flash-linear-attention kernels, but they could not be enabled\n"
        "on this setup (they need CUDA with torch >= 2.7 and triton >= 3.3), so\n"
        "transformers will use a slower pure PyTorch path."
    )


def _fix_rope_inv_freq(model):
    """Fix inv_freq corruption caused by transformers v5 meta-device loading. v5 inits on meta then replaces all non-persistent buffers with uninitialized memory; vanilla restores inv_freq via _init_weights() (which needs original_inv_freq), but Unsloth rotary classes lack that attribute, so inv_freq stays corrupted, giving wrong positional encodings and 5-11x higher training loss. Recompute inv_freq from base/dim, apply scaling and rebuild the cos/sin caches. No-op on v4."""
    if not _NEEDS_ROPE_FIX:
        return model

    for name, module in model.named_modules():
        # Unsloth's LlamaRotaryEmbedding and subclasses (Extended, LinearScaling, Granite). Native v5 rotary classes carry original_inv_freq, which v5's _init_weights() uses to restore inv_freq.
        if (
            hasattr(module, "inv_freq")
            and hasattr(module, "base")
            and hasattr(module, "dim")
            and hasattr(module, "_apply_inv_freq_scaling")
            and hasattr(module, "multi_gpu_cos_cached")
        ):
            if hasattr(module, "_unsloth_recompute_inv_freq"):
                # Restore config scaling (llama3/yarn); unscaled here broke v5.
                inv_freq = module._unsloth_recompute_inv_freq()
            else:
                inv_freq = 1.0 / (
                    module.base
                    ** (
                        torch.arange(0, module.dim, 2, dtype = torch.int64, device = "cpu").float()
                        / module.dim
                    )
                )
                inv_freq = module._apply_inv_freq_scaling(inv_freq)
            module.inv_freq = inv_freq
            for cached in list(module.multi_gpu_cos_cached):
                if cached is not None:
                    module._set_cos_sin_cache(
                        seq_len = module.current_rope_size,
                        device = cached.device,
                        dtype = torch.get_default_dtype(),
                    )

        # LongRopeRotaryEmbedding (Phi-3.5 style with short_inv_freq + long_inv_freq).
        elif (
            hasattr(module, "short_inv_freq")
            and hasattr(module, "long_inv_freq")
            and hasattr(module, "base")
            and hasattr(module, "dim")
        ):
            config = getattr(model, "config", None)
            rope_scaling = getattr(config, "rope_scaling", None) if config else None
            if rope_scaling is not None:
                short_factor = rope_scaling.get("short_factor", None)
                long_factor = rope_scaling.get("long_factor", None)
                if short_factor is not None and long_factor is not None:
                    inv_freq_shape = (
                        torch.arange(0, module.dim, 2, dtype = torch.int64, device = "cpu").float()
                        / module.dim
                    )
                    sf = torch.tensor(short_factor, device = "cpu", dtype = torch.float32)
                    lf = torch.tensor(long_factor, device = "cpu", dtype = torch.float32)
                    module.short_inv_freq = 1.0 / (sf * module.base**inv_freq_shape)
                    module.long_inv_freq = 1.0 / (lf * module.base**inv_freq_shape)

                    dtype = torch.bfloat16 if is_bfloat16_supported() else torch.float16
                    t = torch.arange(
                        module.original_max_position_embeddings,
                        device = module.short_inv_freq.device,
                        dtype = torch.int64,
                    ).float()
                    freqs = torch.outer(t, module.short_inv_freq)
                    emb = torch.cat((freqs, freqs), dim = -1)
                    if hasattr(module, "_unsloth_short_cos_cpu"):
                        # Devices not built yet copy the short cache from these on first use.
                        module._unsloth_short_cos_cpu = (emb.cos() * module.scaling_factor).to(
                            dtype = dtype
                        )
                        module._unsloth_short_sin_cpu = (emb.sin() * module.scaling_factor).to(
                            dtype = dtype
                        )
                    for device_idx in range(len(module.multi_gpu_short_cos_cached)):
                        if module.multi_gpu_short_cos_cached[device_idx] is not None:
                            device_obj = module.multi_gpu_short_cos_cached[device_idx].device
                            module.multi_gpu_short_cos_cached[device_idx] = (
                                emb.cos() * module.scaling_factor
                            ).to(dtype = dtype, device = device_obj, non_blocking = True)
                            module.multi_gpu_short_sin_cached[device_idx] = (
                                emb.sin() * module.scaling_factor
                            ).to(dtype = dtype, device = device_obj, non_blocking = True)
    return model


def _patch_from_pretrained_rope_fix():
    """pre_patch swaps Unsloth's rotary classes into transformers, so a plain from_pretrained after an Unsloth load (a reward model TRL loads by name) also gets the corrupted inv_freq (#1494)."""
    if not _NEEDS_ROPE_FIX:
        return
    import functools
    from transformers import PreTrainedModel

    original = PreTrainedModel.from_pretrained.__func__
    if getattr(original, "_unsloth_rope_fix", False):
        return

    @functools.wraps(original)
    def wrapped(cls, *args, **kwargs):
        output = original(cls, *args, **kwargs)
        # output_loading_info = True returns (model, info).
        _fix_rope_inv_freq(output[0] if isinstance(output, tuple) else output)
        return output

    wrapped._unsloth_rope_fix = True
    PreTrainedModel.from_pretrained = classmethod(wrapped)


# transformers >= 5.25 kernelizes every load by default (use_kernels = None means on; Unsloth keeps that for Mamba
# layers only) through the `kernels` package. The load dies after the weights are in when a kernel cannot be resolved:
# offline (HF_HUB_OFFLINE, Studio's GGUF runs) with the kernel not cached, or online when the lookup cannot complete
# (rate limited, publisher trust unverifiable, token refused). The model runs without the kernel.
_OFFLINE_KERNEL_MISS = re.compile(
    r"of '[^']+' is not available in the local cache and Hugging Face Hub is in offline mode"
    # Offline with only other versions, or not the pinned ref, of the kernel cached.
    r"|Version \d+ not found, available versions: "
    r"|no numbered versions are available in the local cache"
    r"|Cannot find a local snapshot for \S+ \(revision: "
    r"|the ref is not in the local cache"
)
# True inside a from_pretrained whose caller left use_kernels (None = default), kernel_config and kernels_mode unset;
# the model inside its own train() / eval() when its kernels came from such a load.
_DEFAULT_HUB_KERNELS = contextvars.ContextVar("unsloth_default_hub_kernels", default = False)
# Model -> what its default kernelize bound. Kept off the model so torch.save never pickles kernel functions.
_HUB_KERNEL_FORWARDS = weakref.WeakKeyDictionary()


def _raised_in_kernels(error):
    """True if error was raised from inside the kernels package (resolution, download, trust or Hub HTTP errors)."""
    package = sys.modules.get("kernels")
    root = os.path.dirname(getattr(package, "__file__", None) or "")
    if not root:
        return False
    tb = error.__traceback__
    while tb is not None:
        where = os.path.dirname(tb.tb_frame.f_code.co_filename)
        if where == root or where.startswith(root + os.sep):
            return True
        tb = tb.tb_next
    return False


def _offline_kernel_miss(error, stop = None):
    """The exception in error's chain that says a Hub kernel could not be resolved, else None. The chain is not
    followed into `stop`, the exception already being handled when the call began."""
    seen = set()
    while error is not None and error is not stop and id(error) not in seen:
        seen.add(id(error))
        if _OFFLINE_KERNEL_MISS.search(str(error)) or _raised_in_kernels(error):
            return error
        error = error.__cause__ or error.__context__
    return None


# Set by the user, this keeps transformers' own default.
_HUB_KERNELS_ENV = "USE_HUB_KERNELS"
_HUB_KERNELS_SAID = False
# Layers whose torch version steps through the sequence in Python: the Hub kernel is their only fast path.
_HUB_SCAN_KERNELS = frozenset(
    ("mamba_chunk_scan_combined", "mamba_inner_fn", "selective_scan_fn", "selective_state_update")
)


def _needs_hub_kernels(model):
    """True for a model with Mamba layers, by the names kernelize looks up."""
    return any(
        getattr(type(layer), "kernel_layer_name", None) in _HUB_SCAN_KERNELS
        for module in model.modules()
        for layer in (module, *(getattr(module, "_kernel_funcs", None) or {}).values())
    )


def _say_hub_kernels_on():
    global _HUB_KERNELS_SAID
    if not _HUB_KERNELS_SAID:
        _HUB_KERNELS_SAID = True
        _print_best_effort(
            "Unsloth: Hub kernels are on, so transformers may download compiled kernels from Hugging Face and run "
            "them in place of some layers. use_kernels = False turns them off."
        )


def _print_best_effort(line):
    """A non-ASCII cache path on a strict stdout (redirected Windows cp1252) or a closed pipe or stream must not
    fail the load."""
    try:
        try:
            print(line)
        except UnicodeEncodeError:
            print(line.encode("ascii", "backslashreplace").decode("ascii"))
    except (OSError, ValueError):
        pass


def _set_use_kernels_or_skip(original, model, args, kwargs):
    """original(model, *args, **kwargs). Under the default use_kernels, a Hub kernel that cannot be resolved resets
    the model to its torch forwards instead of failing the load: the weights are already in, so nothing is reloaded.
    An explicit use_kernels, kernel_config or kernels_mode is the caller's and is never overridden."""
    use_kernels = args[0] if args else kwargs.get("use_kernels")
    default = _DEFAULT_HUB_KERNELS.get()
    if not (use_kernels and (default is True or default is model)):
        if use_kernels:
            # The caller's own kernelize: no longer the default load's.
            _HUB_KERNEL_FORWARDS.pop(model, None)
            _say_hub_kernels_on()
        return original(model, *args, **kwargs)
    if default is True:
        if _HUB_KERNELS_ENV not in os.environ and not _needs_hub_kernels(model):
            return original(model, False)
        _say_hub_kernels_on()
    # Each layer the default kernelize bound -> its repo, and the kernel forward functions it bound.
    layers, hub_forwards = _HUB_KERNEL_FORWARDS.get(model, ((), ()))

    def kernel_layers():
        # kernels.use_kernelized_func keeps a private function module on each layer.
        # kernelize visits these too, but they are absent from model.modules().
        for layer in model.modules():
            yield layer
            funcs = vars(layer).get("_kernel_funcs")
            if isinstance(funcs, dict):
                for func in funcs.values():
                    if getattr(type(func), "kernel_layer_name", None):
                        yield func

    def is_hub(m, forward):
        return (
            getattr(forward, "__self__", None) is m
            and m in layers
            and getattr(forward, "__func__", None) in hub_forwards
        )

    if default is model and any(
        "_kernel_repo" in m.__dict__ and layers.get(m) is not m.__dict__["_kernel_repo"]
        for m in kernel_layers()
    ):
        # Another kernelize (kernels.kernelize, an explicitly kernelized child) bound Hub layers since the load.
        _HUB_KERNEL_FORWARDS.pop(model, None)
        return original(model, *args, **kwargs)
    handling = sys.exc_info()[1]
    # kernelize, and the reset after a failed one, drop instance-level forwards (and the one behind an accelerate
    # hook); a load without kernels keeps them. The ones the default kernelize bound are the old mode's kernels.
    forwards = [
        (m, name, m.__dict__[name])
        for m in kernel_layers()
        for name in ("forward", "_old_forward")
        if name in m.__dict__ and not is_hub(m, m.__dict__[name])
    ]
    # kernelize caches the device from device_map before resolving; a load without kernels never sets it.
    kernels_device = model.__dict__.get("_kernels_device", forwards)
    try:
        output = original(model, *args, **kwargs)
        if default is model:
            # A train() / eval() mode switch only swaps the Hub kernels. Its kernelize also drops (fallback) or
            # rebinds every instance forward set since the load (Ulysses context parallel exchanges, ...), which
            # then silently stop running: put those back. A plain bound class forward is no override.
            for m, name, forward in forwards:
                if m.__dict__.get(name) is forward or (
                    getattr(forward, "__self__", None) is m
                    and getattr(forward, "__func__", None) is getattr(type(m), "forward", None)
                ):
                    continue
                m.__dict__[name] = forward
        # Hub kernels are the bound forwards kernelize just set: never an override kept from before, nor the class
        # forward a fallback leaves behind accelerate's hook.
        overrides = {id(forward) for _, _, forward in forwards}
        bound = [
            (m, forward)
            for m in kernel_layers()
            if "_kernel_repo" in m.__dict__
            for forward in (m.__dict__.get("forward"), m.__dict__.get("_old_forward"))
            if getattr(forward, "__self__", None) is m
            and id(forward) not in overrides
            and getattr(forward, "__func__", None) is not getattr(type(m), "forward", None)
        ]
        if default is model:
            # A restored override replaced the layer's new kernel: its marker no longer names a running kernel, and
            # left there it would read as another kernelize on the next switch.
            kernelized = {m for m, _ in bound}
            for m in kernel_layers():
                if "_kernel_repo" in m.__dict__ and m not in kernelized:
                    del m.__dict__["_kernel_repo"]
        _HUB_KERNEL_FORWARDS[model] = (
            weakref.WeakKeyDictionary({m: m.__dict__["_kernel_repo"] for m, _ in bound}),
            {forward.__func__ for _, forward in bound},
        )
        return output
    except Exception as error:
        miss = _offline_kernel_miss(error, stop = handling)
        if miss is None:
            raise
        message = (str(miss) or type(miss).__name__).strip().splitlines()[0].split(". ")[0]
        offline = _OFFLINE_KERNEL_MISS.search(str(miss)) is not None
        miss = handling = None
    # Outside the except block, so the failed kernelize's frames are released first.
    model.reset_kernels()
    _HUB_KERNEL_FORWARDS.pop(model, None)
    for module, name, forward in forwards:
        setattr(module, name, forward)
    # reset_kernels skips a layer whose kernel_condition no longer holds: unbind the old kernel left on it.
    for m in kernel_layers():
        for name in ("forward", "_old_forward") if "_kernel_repo" in m.__dict__ else ():
            forward = m.__dict__.get(name)
            if is_hub(m, forward):
                if name == "forward":
                    del m.__dict__["forward"]
                else:
                    m._old_forward = type(m).forward.__get__(m)
                m.__dict__.pop("_kernel_repo", None)
    if kernels_device is forwards:
        model.__dict__.pop("_kernels_device", None)
    else:
        model._kernels_device = kernels_device
    line = (
        f"Unsloth: {message}; continuing without Hub kernels (use_kernels = False). "
        + ("Load once online, or pass" if offline else "Pass")
        + " use_kernels = False to skip this."
    )
    _print_best_effort(line)
    return None


def _patch_from_pretrained_offline_kernels():
    """Hub kernels fetch and run Hub code at load, need a network and change numerics. Unless the caller passes
    use_kernels / kernel_config / kernels_mode or sets USE_HUB_KERNELS, only models in need of them get them
    (_needs_hub_kernels). A kernel that cannot be resolved does not fail such a load."""
    import functools
    from transformers import PreTrainedModel

    set_use_kernels = getattr(PreTrainedModel, "set_use_kernels", None)
    original = PreTrainedModel.from_pretrained.__func__
    if set_use_kernels is None or getattr(original, "_unsloth_offline_kernels", False):
        return

    @functools.wraps(set_use_kernels)
    def set_use_kernels_or_skip(self, *args, **kwargs):
        return _set_use_kernels_or_skip(set_use_kernels, self, args, kwargs)

    train = PreTrainedModel.train

    # train() / eval() re-kernelize a default-kernelized model for the new mode, e.g. when a trainer starts.
    @functools.wraps(train)
    def train_or_skip(self, *args, **kwargs):
        if self not in _HUB_KERNEL_FORWARDS:
            return train(self, *args, **kwargs)
        token = _DEFAULT_HUB_KERNELS.set(self)
        try:
            return train(self, *args, **kwargs)
        finally:
            _DEFAULT_HUB_KERNELS.reset(token)

    @functools.wraps(original)
    def wrapped(cls, *args, **kwargs):
        default = all(
            kwargs.get(k) is None for k in ("use_kernels", "kernel_config", "kernels_mode")
        )
        token = _DEFAULT_HUB_KERNELS.set(default)
        try:
            return original(cls, *args, **kwargs)
        finally:
            _DEFAULT_HUB_KERNELS.reset(token)

    wrapped._unsloth_offline_kernels = True
    PreTrainedModel.set_use_kernels = set_use_kernels_or_skip
    PreTrainedModel.train = train_or_skip
    PreTrainedModel.from_pretrained = classmethod(wrapped)


_patch_from_pretrained_offline_kernels()
# After the kernels patch: the rope fix wrapper stays outermost (tests read it as from_pretrained.__func__).
_patch_from_pretrained_rope_fix()
patch_heap_walkers()


def _vllm_unavailable_error():
    # vLLM installed but disabled at import (ABI break, needs transformers 5) is not "not installed".
    from unsloth import import_fixes
    if import_fixes.VLLM_DISABLED_REASON:
        return ImportError(
            f"{import_fixes.VLLM_DISABLED_REASON}\n`fast_inference = True` needs a working vLLM."
        )
    return ImportError(
        "Unsloth: Please install vLLM before enabling `fast_inference`!\n"
        "You can do this in a terminal via `pip install vllm`"
    )


def _reattach_saved_mtp_head(
    model,
    adapter_dir,
    token = None,
    revision = None,
    cache_dir = None,
    local_files_only = False,
):
    """A LoRA folder (local or on the Hub) saved with a trained MTP head gets it back, so a later
    merge keeps it."""
    if not isinstance(adapter_dir, str):
        return
    if not os.path.isfile(os.path.join(adapter_dir, "mtp_head.safetensors")):
        if os.path.isdir(adapter_dir):
            return
        from .loader_utils import _cached_as_missing

        if _cached_as_missing(adapter_dir, "mtp_head.safetensors", revision, cache_dir):
            return
        try:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(
                adapter_dir,
                "mtp_head.safetensors",
                token = token,
                revision = revision,
                cache_dir = cache_dir,
                local_files_only = local_files_only,
            )
        except Exception as error:
            from huggingface_hub import try_to_load_from_cache
            from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

            absent = isinstance(error, EntryNotFoundError) and not isinstance(
                error, LocalEntryNotFoundError
            )
            try:
                # Offline, a 404 the Hub already saw is cached as a non-str `.no_exist` sentinel.
                cached = try_to_load_from_cache(
                    adapter_dir,
                    "mtp_head.safetensors",
                    cache_dir = cache_dir,
                    revision = revision,
                )
                absent = absent or (cached is not None and not isinstance(cached, str))
                if not absent:
                    from unsloth_zoo.speculative import mtp_family_name
                    absent = mtp_family_name(getattr(model, "config", None)) is None
            except Exception:
                absent = True
            if not absent:
                print(
                    f"Unsloth: Could not check '{adapter_dir}' for a trained MTP head "
                    f"({type(error).__name__}); if it has one, merges and re-saves keep the stock head."
                )
            return
        adapter_dir = os.path.dirname(path)
    try:
        from .speculative import attach_saved_mtp_head
        attach_saved_mtp_head(model, adapter_dir)
        print(f"Unsloth: Re-attached the trained MTP head saved in '{adapter_dir}'.")
    except Exception as error:
        print(
            f"Unsloth: Could not re-attach the MTP head in '{adapter_dir}' ({error}); merges will keep the stock head."
        )


# lora_dtype unset: float32 adapters stay unless they are MoE expert LoRA whose float32 adapters and gradients would
# take more than this share of the GPU memory left after get_peft_model (UNSLOTH_AUTO_BF16_LORA=0 keeps float32).
_AUTO_BF16_LORA_FREE_SHARE = 0.25


def _auto_bf16_lora_choice(
    expert_bytes,
    adapter_bytes,
    free_bytes,
    bf16_supported,
    enabled = True,
):
    """True when unset lora_dtype should become bfloat16: routed-expert LoRA present, a bfloat16 GPU, and the float32
    adapters plus their float32 gradients (2 x adapter_bytes) above _AUTO_BF16_LORA_FREE_SHARE of the free memory.
    Inkling-2-Mini r 16 on a 24 GB card: 1.51 GiB of float32 adapters, 3.0 GiB with gradients, 8.4 GiB free -> 36%."""
    if (
        not enabled
        or not bf16_supported
        or expert_bytes <= 0
        or free_bytes is None
        or free_bytes <= 0
    ):
        return False
    return 2 * adapter_bytes > _AUTO_BF16_LORA_FREE_SHARE * free_bytes


def _auto_lora_dtype(model):
    """torch.bfloat16 when _auto_bf16_lora_choice says the float32 expert adapters would crowd a GPU, else None."""
    ep = 1
    if is_distributed():
        # Other distributed ranks (DDP / FSDP / TP) would each decide alone and could disagree; they pass lora_dtype.
        # Expert parallel ranks decide together: any crowded card switches every rank, unless one of them cannot.
        from .ep_native import ep_env_mesh, ep_env_size

        ep = ep_env_size()
        if ep <= 1:
            return None
        ep_env_mesh()  # the process group the ranks agree over
    can, crowded = _auto_bf16_lora_state(model, ep)
    if ep > 1:
        from .portable_resume import _agree
        can = _agree(can)
        if _agree(crowded is None):
            crowded = None
        elif crowded is None:
            crowded = ()  # another rank's card
    if not can or crowded is None:
        return None
    if crowded and int(os.environ.get("RANK") or 0) == 0:
        adapter_bytes, free_bytes = crowded
        print(
            f"Unsloth: the float32 LoRA adapters on the MoE experts ({adapter_bytes / 2**30:.2f} GiB, twice that with "
            f"gradients) would take a large share of the {free_bytes / 2**30:.1f} GiB of free GPU memory, so Unsloth's "
            "trainer steps them in bfloat16 with stochastic rounding. Pass lora_dtype = torch.float32 (or set UNSLOTH_AUTO_BF16_LORA=0) to "
            "keep float32."
        )
    return torch.bfloat16


def _auto_bf16_lora_state(model, ep = 1):
    """(this process may use bfloat16 adapters, (float32 adapter bytes, free bytes) of a crowded GPU or None). `ep`:
    each rank keeps 1 / ep of the expert adapters; whole ones free the rest at the split."""
    enabled = os.environ.get("UNSLOTH_AUTO_BF16_LORA", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    if not enabled or not torch.cuda.is_available():
        return False, None
    from ..optimizers.bf16_stochastic_rounding import (
        _ADAPTER_KEYS,
        _float16_frozen_weights,
        bf16_stochastic_rounding_enabled,
    )

    # Without the rounding, bfloat16 adapters lose updates under their spacing; a float16 model keeps float32 ones.
    if not bf16_stochastic_rounding_enabled() or _float16_frozen_weights(model):
        return False, None
    # Per device: under a device_map spread each GPU holds only its share of the adapters.
    per_device = {}
    for name, p in model.named_parameters():
        if ep > 1 and p.is_meta and ".experts." in name and any(k in name for k in _ADAPTER_KEYS):
            ep = 1  # a sharded load left the other ranks' experts on meta: this rank's share is already cut
        if (
            p.requires_grad
            and p.dtype == torch.float32
            and p.is_cuda
            and any(k in name for k in _ADAPTER_KEYS)
        ):
            sizes = per_device.setdefault(p.device, [0, 0])
            sizes[1] += p.numel() * p.element_size()
            if ".experts." in name:
                sizes[0] += p.numel() * p.element_size()
    if not any(expert_bytes for expert_bytes, _ in per_device.values()):
        return True, None
    try:
        bf16_supported = torch.cuda.is_bf16_supported()
        crowded = None
        for device, (expert_bytes, adapter_bytes) in per_device.items():
            free_bytes = torch.cuda.mem_get_info(device)[0]
            remote = expert_bytes - expert_bytes // ep
            expert_bytes, adapter_bytes = expert_bytes - remote, adapter_bytes - remote
            free_bytes += remote
            if _auto_bf16_lora_choice(expert_bytes, adapter_bytes, free_bytes, bf16_supported):
                crowded = (adapter_bytes, free_bytes)
                break
    except Exception:
        return False, None
    return bool(bf16_supported), crowded


def _lora_dtype_peft(fn):
    """get_peft_model(..., lora_dtype = torch.bfloat16): keep the LoRA / DoRA adapters in bfloat16 instead of
    Unsloth's float32. The trainer then steps them with stochastic rounding (optimizers/bf16_stochastic_rounding.py),
    which keeps the float32 adapters' expected update, for half the adapter, gradient and AdamW state memory. Default
    None: float32 adapters, unchanged. Cast before tensor parallel shards the adapters."""

    @functools.wraps(fn)
    def get_peft_model(
        model,
        *args,
        lora_dtype = None,
        **kwargs,
    ):
        from ..optimizers.bf16_stochastic_rounding import cast_lora_adapters_, resolve_lora_dtype

        dtype = resolve_lora_dtype(lora_dtype)  # a bad value raises before PEFT changes the model
        from ._utils import LORA_CALL

        call = {"dtype": lora_dtype}
        token = LORA_CALL.set(call)
        try:
            out = fn(model, *args, **kwargs)
        finally:
            LORA_CALL.reset(token)
        model_out = out[0] if isinstance(out, (tuple, list)) and out else out
        if dtype is None and lora_dtype is None and isinstance(model_out, torch.nn.Module):
            # Only tagged here: Unsloth's trainer casts them once it knows its optimizer rounds them.
            if call.get("planned_bf16") or _auto_lora_dtype(model_out) is not None:
                from ..optimizers.bf16_stochastic_rounding import _ADAPTER_KEYS
                for name, p in model_out.named_parameters():
                    if (
                        p.requires_grad
                        and p.dtype == torch.float32
                        and any(k in name for k in _ADAPTER_KEYS)
                    ):
                        p._unsloth_auto_bf16_lora = True
        if dtype is not None and isinstance(model_out, torch.nn.Module):
            cast_lora_adapters_(model_out, dtype)
        return out

    return get_peft_model


def _diffusion_peft_kwargs(
    model,
    args,
    kwargs,
    signature_of = None,
):
    """The caller's get_peft_model arguments, bound against its own signature (FastLanguageModel's by default)
    so positional ones keep their meaning, for FastDiffusionModel.get_peft_model. Omitted ones stay omitted
    (profile defaults apply)."""
    import inspect

    bound = inspect.signature(signature_of or FastLlamaModel.get_peft_model).bind(
        model, *args, **kwargs
    )
    arguments = dict(bound.arguments)
    arguments.pop("model", None)
    arguments.update(arguments.pop("kwargs", {}))
    return arguments


# load_vllm-only kwargs; transformers' from_pretrained rejects them.
_VLLM_ENGINE_KWARGS = (
    "max_loras",
    "use_async",
    "use_engine",
    "enforce_eager",
    "enable_prefix_caching",
    "compilation_config",
    "conservativeness",
    "max_logprobs",
    "max_num_seqs",
    "max_num_batched_tokens",
    "return_args",
    "training",
    "speculative_config",
)


def _drop_vllm_engine_kwargs(kwargs):
    dropped = [k for k in _VLLM_ENGINE_KWARGS if kwargs.pop(k, None) is not None]
    if dropped:
        print(f"Unsloth: Ignoring vLLM-only arguments {dropped} since vLLM is not used.")


def _agree_fast_inference_across_ranks(requested, fast_inference, kwargs):
    """Under torchrun keep vLLM only if every rank kept it, so one rank never waits alone in vLLM's collectives.

    The capability gates read each rank's own card: on a mixed host (an A100 and a T4) one rank would build an external_launcher engine while the other loads HF and starts training. Outside torchrun, or with an older unsloth_zoo, the local answer stands."""
    if not requested:
        return fast_inference
    try:
        from unsloth_zoo.vllm_utils import torchrun_ranks_agree
    except Exception:
        return fast_inference
    # Every rank that asked for vLLM takes part, including the ones that already dropped it.
    if torchrun_ranks_agree(fast_inference) or not fast_inference:
        return fast_inference
    print(
        "Unsloth: fast_inference (vLLM) is off on another torchrun rank (such as an older GPU) - "
        "every rank will switch to Unsloth inference!"
    )
    _drop_vllm_engine_kwargs(kwargs)
    return False


def _set_saved_tokenizer_padding(model, side):
    m = model
    while True:
        tokenizer = getattr(m, "_saved_temp_tokenizer", None)
        if tokenizer is not None:
            getattr(tokenizer, "tokenizer", tokenizer).padding_side = side
        if not hasattr(m, "model"):
            break
        m = m.model


class FastLanguageModel(FastLlamaModel):
    reap_prune = staticmethod(_reap_prune)

    # Text-diffusion models load through FastModel's slow path; these route them there for the PEFT / mode helpers.
    @staticmethod
    @tensor_parallel_env_peft
    @_lora_dtype_peft
    @functools.wraps(FastLlamaModel.get_peft_model)
    def get_peft_model(model, *args, **kwargs):
        raise_if_unsaved_reap(model)
        if getattr(model, "_unsloth_slow_diffusion", False):
            return FastDiffusionModel.get_peft_model(
                model, **_diffusion_peft_kwargs(model, args, kwargs)
            )
        model = FastLlamaModel.get_peft_model(model, *args, **kwargs)
        if getattr(model, "_unsloth_llama_train_padding", False):
            _set_saved_tokenizer_padding(model, "right")
        return model

    @staticmethod
    @functools.wraps(FastLlamaModel.for_inference)
    def for_inference(model):
        if getattr(model, "_unsloth_slow_diffusion", False):
            return FastDiffusionModel.for_inference(model)
        return FastLlamaModel.for_inference(model)

    @staticmethod
    @functools.wraps(FastLlamaModel.for_training)
    def for_training(model, use_gradient_checkpointing = None):
        if getattr(model, "_unsloth_slow_diffusion", False):
            if use_gradient_checkpointing is None:
                use_gradient_checkpointing = getattr(model, "_unsloth_gradient_checkpointing", True)
            return FastDiffusionModel.for_training(model, use_gradient_checkpointing)
        return FastLlamaModel.for_training(model, use_gradient_checkpointing)

    @staticmethod
    def get_mtp_head(model, *args, **kwargs):
        from .speculative import get_mtp_head
        return get_mtp_head(model, *args, **kwargs)

    @staticmethod
    @gc_freeze_during_load
    @onthefly_lowbit_load
    @tensor_parallel_env_load
    @fsdp2_sharded_load_env
    @tokenizers_v1_on_return
    @_offline_aware_load
    @mistral_format_redirect
    @track_explicit_4bit_request
    @offload_4bit_that_does_not_fit
    @inkling2_default_load_scope
    @_load_probe_memo_scope
    @gguf_packed_config_scope
    def from_pretrained(
        model_name = "unsloth/Llama-3.2-1B-Instruct",
        max_seq_length = 2048,
        dtype = None,
        load_in_4bit = True,  # 4-bit QLoRA
        load_in_8bit = False,  # 8-bit LoRA
        load_in_16bit = False,  # 16-bit LoRA
        full_finetuning = False,
        token = None,
        device_map = DEFAULT_DEVICE_MAP,
        # planner options apply only when device_map = "unsloth".
        device_map_planner_kwargs = None,
        rope_scaling = None,
        fix_tokenizer = True,
        trust_remote_code = False,
        use_gradient_checkpointing = "unsloth",
        resize_model_vocab = None,
        revision = None,
        use_exact_model_name = False,
        offload_embedding = OFFLOAD_EMBEDDING_AUTO,
        float32_mixed_precision = None,  # Forces float32 mixed precision
        fast_inference = False,  # uses vLLM
        gpu_memory_utilization = 0.5,
        float8_kv_cache = False,
        random_state = 3407,
        max_lora_rank = 64,
        disable_log_stats = True,
        qat_scheme = None,
        load_in_fp8 = False,  # fp8 LoRA (True, False, 'block')
        unsloth_tiled_mlp = False,
        text_only = False,
        *args,
        on_model_resolved = None,
        **kwargs,
    ):
        from ._utils import _unsloth_load_begins, gguf_drop_bitsandbytes
        from .._gguf_load import require_gguf_package, refuse_gguf_fast_inference
        from .gguf_packed import (
            check_gguf_packed_request,
            gguf_dense_load_goes_packed,
            gguf_packed_offload_default,
        )

        _unsloth_load_begins()
        if not kwargs.get("gguf_file"):
            from .nemochonk import resolve_nemochonk
            resolved_name = resolve_nemochonk(
                model_name, token, revision, kwargs.get("cache_dir"), kwargs.get("local_files_only")
            )
            if resolved_name != model_name:
                # The converted copy is a local folder: it has no hub revision and no 4-bit twin.
                model_name, revision, use_exact_model_name = resolved_name, None, True
        require_gguf_package(kwargs.get("gguf_file"))
        rope_scaling = _fold_rope_parameters(rope_scaling, kwargs)
        gguf_dense_load_goes_packed(
            model_name,
            kwargs,
            full_finetuning = full_finetuning,
            fast_inference = fast_inference,
            load_in_fp8 = load_in_fp8,
            qat_scheme = qat_scheme,
            token = token,
            revision = revision,
        )
        _gguf_packed = check_gguf_packed_request(
            kwargs,
            full_finetuning = full_finetuning,
            fast_inference = fast_inference,
            load_in_fp8 = load_in_fp8,
            qat_scheme = qat_scheme,
            token = token,
            model_name = model_name,
            revision = revision,
        )
        if _gguf_packed:
            gguf_packed_offload_default(
                model_name,
                kwargs,
                device_map = device_map,
                full_finetuning = full_finetuning,
                fast_inference = fast_inference,
                use_gradient_checkpointing = use_gradient_checkpointing,
                token = token,
                revision = revision,
            )
        # The dense / packed choice is made: a FastModel delegation must not redo the host-fit switch.
        _gguf_dense = {"gguf_packed": False} if kwargs.get("gguf_file") and not _gguf_packed else {}
        refuse_gguf_fast_inference(model_name, kwargs.get("gguf_file"), fast_inference)
        load_in_4bit, load_in_8bit = gguf_drop_bitsandbytes(
            kwargs.get("gguf_file"), load_in_4bit, load_in_8bit, gguf_packed = _gguf_packed
        )
        quantization_config = kwargs.get("quantization_config", None)
        if quantization_config is not None:
            if isinstance(quantization_config, dict):
                q_load_in_4bit = quantization_config.get("load_in_4bit", False)
                q_load_in_8bit = quantization_config.get("load_in_8bit", False)
            else:
                q_load_in_4bit = getattr(quantization_config, "load_in_4bit", False)
                q_load_in_8bit = getattr(quantization_config, "load_in_8bit", False)
            if q_load_in_4bit:
                load_in_4bit = True
                load_in_8bit = False
            if q_load_in_8bit:
                load_in_8bit = True
                load_in_4bit = False

        # Fail before any weights load.
        bnb_shim_refuse_int8(load_in_8bit)
        check_tiling_available(unsloth_tiled_mlp)
        # Login to allow private models. Before normalization: dtype is also derived below from a 4bit config's compute dtype, which is not a request for the whole model.
        user_float32 = _requested_float32(dtype)
        # FastModel re-derives dtype from the 4bit config itself; handing it the derived float32 would read as a float32 request.
        requested_dtype = dtype
        token = hf_login(token)
        # Align dtype with bnb_4bit_compute_dtype if provided and dtype is unset.
        if dtype is None and quantization_config is not None:
            bnb_compute_dtype = None
            if isinstance(quantization_config, dict):
                if quantization_config.get("load_in_4bit", False):
                    bnb_compute_dtype = quantization_config.get("bnb_4bit_compute_dtype", None)
            else:
                if getattr(quantization_config, "load_in_4bit", False):
                    bnb_compute_dtype = getattr(quantization_config, "bnb_4bit_compute_dtype", None)
            if isinstance(bnb_compute_dtype, str):
                bnb_compute_dtype = getattr(torch, bnb_compute_dtype, None)
            if isinstance(bnb_compute_dtype, torch.dtype):
                dtype = bnb_compute_dtype

        # Distributed-safe placement: under torchrun / accelerate launch each rank must load on its own device. Quantized weights make it mandatory, since Accelerate raises device relocation errors on them, but a 16-bit load needs it just as much: an unchosen placement ends up dispatching to cuda:0, so all the ranks land on card 0 and contend for it while the rest of the cards stay empty (#3459). A device the caller named is left alone.
        device_map = deepspeed_zero3_device_map(requested_device_map(device_map))
        if is_automatic_device_map(device_map):
            distributed_device_map, is_dist = prepare_device_map()
            if is_dist:
                # One whole model per rank; sharding one across the ranks' GPUs too would have every rank fighting for the same cards.
                device_map = distributed_device_map

        # @_offline_aware_load already forced offline when needed; delegations inherit it.
        fp8_lora = None
        fp8_request = kwargs.get("float8_training", None)
        if kwargs.get("float8_training", None) not in (None, False) and not full_finetuning:
            fp8_lora = resolve_fp8_lora(
                kwargs.pop("float8_training"),
                dtype = dtype,
                load_in_4bit = load_in_4bit,
                load_in_8bit = load_in_8bit,
                load_in_fp8 = load_in_fp8,
                qat_scheme = qat_scheme,
                device = _target_cuda_index(device_map),
            )
        if kwargs.get("float8_training", None) not in (None, False) and qat_scheme is not None:
            raise ValueError(
                "Unsloth: `float8_training` and `qat_scheme` cannot be combined. QAT swaps the Linear "
                "layers for fake-quantized ones first, so float8 training would convert nothing. Pick one."
            )
        if not full_finetuning:
            kwargs.pop("float8_training", None)
        # The llama path reads offloaded layers from safetensors as dense or bnb 4-bit; FastModel loads packed
        # GGUF and on-the-fly FP4 layers through load_layers_to_host so every layer keeps its quantized format.
        _offload_requested = bool(kwargs.get("offload_layers") or kwargs.get("block_swap_layers"))
        _gguf_packed_offload = _gguf_packed and _offload_requested
        _onthefly_fp4_offload = bool(onthefly_fp4_active()) and _offload_requested
        if (
            load_in_8bit
            or full_finetuning
            or qat_scheme is not None
            or _gguf_packed_offload
            or _onthefly_fp4_offload
        ):
            delegated, tokenizer = FastModel.from_pretrained(
                on_model_resolved = on_model_resolved,
                model_name = model_name,
                max_seq_length = max_seq_length,
                dtype = requested_dtype,
                load_in_4bit = load_in_4bit,
                load_in_8bit = load_in_8bit,
                load_in_16bit = load_in_16bit,
                full_finetuning = full_finetuning,
                token = token,
                device_map = device_map,
                device_map_planner_kwargs = device_map_planner_kwargs,
                rope_scaling = rope_scaling,
                fix_tokenizer = fix_tokenizer,
                trust_remote_code = trust_remote_code,
                use_gradient_checkpointing = use_gradient_checkpointing,
                resize_model_vocab = resize_model_vocab,  # [TODO] No effect
                revision = revision,
                return_logits = False,
                fullgraph = True,  # No graph breaks
                use_exact_model_name = use_exact_model_name,
                offload_embedding = offload_embedding,
                float32_mixed_precision = float32_mixed_precision,
                fast_inference = fast_inference,
                gpu_memory_utilization = gpu_memory_utilization,
                float8_kv_cache = float8_kv_cache,
                random_state = random_state,
                max_lora_rank = max_lora_rank,
                disable_log_stats = disable_log_stats,
                qat_scheme = qat_scheme,
                load_in_fp8 = load_in_fp8,
                unsloth_tiled_mlp = unsloth_tiled_mlp,
                text_only = text_only,
                *args,
                **_gguf_dense,
                **kwargs,
            )
            if (_gguf_packed_offload or _onthefly_fp4_offload) and not (
                load_in_8bit or full_finetuning or qat_scheme is not None
            ):
                # FastBaseModel.get_peft_model would leave the tokenizer left padded.
                delegated._unsloth_llama_train_padding = True
            return _mark_requested_float32(delegated, user_float32), tokenizer

        if isinstance(dtype, str) and dtype in ["float16", "bfloat16", "float32"]:
            dtype = getattr(torch, dtype)
        assert (
            dtype is None
            or dtype == torch.float16
            or dtype == torch.bfloat16
            or dtype == torch.float32
        )

        fast_inference_requested = fast_inference
        # Same fallback as FastModel, before requiring vLLM: it cannot run below compute capability 7.
        if fast_inference and DEVICE_TYPE == "cuda" and torch.cuda.get_device_capability()[0] < 7:
            print("Unsloth: vLLM does not work on older GPUs - will switch to Unsloth inference!")
            fast_inference = False
            _drop_vllm_engine_kwargs(kwargs)
        if fast_inference and bnb_shim_vllm_blocked(
            model_name,
            load_in_4bit,
            load_in_8bit,
            load_in_16bit,
            full_finetuning,
            kwargs.get("quantization_config"),
        ):
            print(
                "Unsloth: vLLM loads bitsandbytes 4-bit weights with its native library, which is "
                "unavailable - will switch to Unsloth inference!"
            )
            fast_inference = False
            _drop_vllm_engine_kwargs(kwargs)
        if fast_inference:
            if importlib.util.find_spec("vllm") is None:
                raise _vllm_unavailable_error()
            if DEVICE_TYPE_TORCH == "cuda":
                for i in range(DEVICE_COUNT):
                    if "NVIDIA GB10" in str(torch.cuda.get_device_name(i)).upper():
                        print(
                            "Unsloth: DGX Spark detected - `fast_inference=True` is currently broken as of January 2026.\n"
                            "Defaulting to native Unsloth inference."
                        )
                        fast_inference = False
                        _drop_vllm_engine_kwargs(kwargs)
                        break
        fast_inference = _agree_fast_inference_across_ranks(
            fast_inference_requested, fast_inference, kwargs
        )
        raise_if_fast_inference_under_fsdp2(fast_inference)

        # bitsandbytes unusable (absent, or unstable on some AMD stacks). A capability check, so not gated on use_exact_model_name, which only suppresses repo-name remapping.
        if not ALLOW_BITSANDBYTES:
            # A user config sets load_in_4bit/8bit above and is forwarded in kwargs, so clearing the flags alone still rebuilds the bnb quantizer downstream. Drop it only when it asks for bnb: a GPTQ / AWQ / fp8 / torchao config must pass through untouched.
            _quant_cfg = kwargs.get("quantization_config", None)
            if isinstance(_quant_cfg, dict):
                _wants_bnb = bool(
                    _quant_cfg.get("load_in_4bit", False) or _quant_cfg.get("load_in_8bit", False)
                )
            elif _quant_cfg is not None:
                _wants_bnb = bool(
                    getattr(_quant_cfg, "load_in_4bit", False)
                    or getattr(_quant_cfg, "load_in_8bit", False)
                )
            else:
                _wants_bnb = False
            if (
                load_in_4bit
                or load_in_8bit
                or _wants_bnb
                or model_name.lower().endswith("-bnb-4bit")
            ):
                print(
                    "Unsloth: `bitsandbytes` is unavailable here - disabling 4bit/8bit. "
                    "16bit LoRA and full finetuning still work."
                )
            # 8bit is bitsandbytes too: leaving either set sends the request to Transformers, which builds the bnb quantizer and fails there.
            load_in_4bit = False
            load_in_8bit = False
            if _wants_bnb:
                kwargs.pop("quantization_config", None)

        inkling2_name, inkling2_revision = inkling2_resolver_target(
            model_name,
            revision,
            token = token,
            cache_dir = kwargs.get("cache_dir", None),
            local_files_only = kwargs.get("local_files_only", False),
        )
        load_in_4bit, load_in_16bit = resolve_inkling2_default_load(
            inkling2_name,
            load_in_4bit,
            load_in_8bit = load_in_8bit,
            load_in_16bit = load_in_16bit,
            load_in_fp8 = load_in_fp8,
            full_finetuning = full_finetuning,
            fast_inference = fast_inference_requested,  # a vLLM fallback was still a request
            quantization_config = kwargs.get("quantization_config", None),
            dtype = dtype,
            device_map = device_map,
            local_files_only = kwargs.get("local_files_only", False),
            use_exact_model_name = use_exact_model_name,
            cache_dir = kwargs.get("cache_dir", None),
            max_memory = kwargs.get("max_memory", None)
            or (device_map_planner_kwargs or {}).get("max_memory", None),
            revision = inkling2_revision,
        )
        load_in_4bit, load_in_16bit = resolve_inkling2_nf4_experts_only(
            inkling2_name,
            load_in_4bit,
            load_in_16bit,
            load_in_8bit = load_in_8bit,
            load_in_fp8 = load_in_fp8,
            full_finetuning = full_finetuning,
            fast_inference = fast_inference_requested,
            quantization_config = kwargs.get("quantization_config", None),
            llm_int8_skip_modules = kwargs.get("llm_int8_skip_modules", None),
            device_map = device_map,
            local_files_only = kwargs.get("local_files_only", False),
            use_exact_model_name = use_exact_model_name,
            cache_dir = kwargs.get("cache_dir", None),
            max_memory = kwargs.get("max_memory", None)
            or (device_map_planner_kwargs or {}).get("max_memory", None),
            dtype = dtype,
            revision = inkling2_revision,
        )
        device_map = inkling2_default_load_device_map(device_map)
        old_model_name = model_name
        fp8_mode = None
        adapter_base_revision = None
        fp8_kept_for_int8 = False
        fp8_prequantized_request = False
        if not use_exact_model_name:
            new_model_name = get_model_name(
                model_name,
                load_in_4bit = load_in_4bit,
                load_in_fp8 = load_in_fp8,
                token = token,
                trust_remote_code = trust_remote_code,
                local_files_only = kwargs.get("local_files_only", False),
                cache_dir = kwargs.get("cache_dir", None),
                quantization_config = None
                if fast_inference
                else kwargs.get("quantization_config", None),
                revision = revision,
            )
        else:
            new_model_name = model_name
        if (
            load_in_fp8 != False
            and fast_inference
            and _fp8_checkpoint_is_prequantized(model_name, revision, token, trust_remote_code)
        ):
            # Already FP8: vLLM serves its own FP8 scheme, so no online FP8 (and its H100 gate) on top of it.
            if _first_fp8_notice_of_this_load(model_name):
                print(
                    f"Unsloth: `{model_name}` is already an FP8 checkpoint, so `load_in_fp8` loads it as it is."
                )
            fp8_prequantized_request = load_in_fp8
            load_in_fp8 = False
        # Unmapped names come back unchanged, not None; conflicting flags are left to the precision check below.
        if (
            load_in_fp8 != False
            and not _precision_flags_conflict(
                load_in_4bit, load_in_8bit, load_in_16bit, load_in_fp8
            )
            and _fp8_needs_offline_quantize(new_model_name, old_model_name, fast_inference)
            and not _fp8_load_as_is(model_name, revision, token, trust_remote_code)
        ):
            fp8_mode = _get_fp8_mode_and_check_settings(
                load_in_fp8,
                fast_inference,
                full_finetuning,
                load_in_4bit,
                load_in_8bit,
                load_in_16bit,
            )
            # Still the caller's repo here, so their ref is the one to quantize from.
            model_name = _offline_quantize_to_fp8(
                model_name,
                fp8_mode,
                text_only = text_only,
                revision = revision,
                token = token,
                trust_remote_code = trust_remote_code,
            )
        elif not use_exact_model_name:
            assert new_model_name is not None
            if (
                not load_in_4bit
                and not load_in_8bit
                and not load_in_16bit
                and load_in_fp8 == False
                and kwargs.get("quantization_config", None) is None
                and _keep_fp8_checkpoint_for_int8(
                    old_model_name,
                    new_model_name,
                    revision = revision,
                    token = token,
                    trust_remote_code = trust_remote_code,
                    qat_scheme = qat_scheme,
                    fast_inference = fast_inference,
                    full_finetuning = full_finetuning,
                    fp8_lora = fp8_lora,
                    dtype = dtype,
                    device_map = device_map,
                    cache_dir = kwargs.get("cache_dir", None),
                    local_files_only = kwargs.get("local_files_only", False),
                )
            ):
                print(
                    f"Unsloth: keeping the FP8 checkpoint `{old_model_name}` instead of its 16-bit copy "
                    f"`{new_model_name}`: the int8 LoRA base converts it layer by layer."
                )
                new_model_name = old_model_name
                fp8_kept_for_int8 = True
            warn_fp8_checkpoint_remapped(old_model_name, new_model_name, load_in_fp8)
            model_name = new_model_name
            # If the mapper resolved to a pre-quantized FP8 model, disable on-the-fly quantization to avoid quantizing twice.
            if load_in_fp8 != False and new_model_name != old_model_name:
                load_in_fp8 = False
        # Only this block honours use_exact_model_name; the transforms below do not.
        mapper_moved_name = model_name != old_model_name

        # AMD Instinct GPUs need blocksize = 128 on bitsandbytes < 0.49.2, and our pre-quants use blocksize = 64.
        if not ALLOW_PREQUANTIZED_MODELS and model_name.lower().endswith(
            ("-unsloth-bnb-4bit", "-bnb-4bit")
        ):
            model_name = _strip_unsloth_bnb_4bit_suffix(model_name)
            # Stripping is a remap (revision dropped); the base may only be cached under its old lowercased id.
            model_name = _prefer_legacy_lowercase_cache(
                model_name, kwargs.get("local_files_only", False), kwargs.get("cache_dir", None)
            )
        # Report the loader decision before fetching this repo, including adapter bases.
        if on_model_resolved is not None:
            on_model_resolved(model_name)
        # '-bf16' hub repos load bf16; a local dir keeps the requested quant unless 16bit is set. Say so: dropping the flags silently resurfaces as an OOM whose message never mentions quantization.
        if bf16_repo_loads_16bit(model_name, load_in_16bit):
            # A user quantization_config stays in **kwargs and still quantizes. load_in_4bit defaults to True, so a set flag is no proof of a request; an explicit load_in_16bit is.
            if (
                not load_in_16bit
                and (load_in_4bit or load_in_8bit or load_in_fp8 != False)
                and kwargs.get("quantization_config", None) is None
            ):
                print(
                    f"Unsloth: `{model_name}` is a 16bit (-bf16) checkpoint, so "
                    f"4bit/8bit/fp8 loading is disabled and the model will "
                    f"load in 16bit, which needs far more VRAM. Unsloth loads "
                    f"4bit by default. To train in 4bit, point at a 4bit repo or "
                    f"pass quantization_config = BitsAndBytesConfig(load_in_4bit = True, "
                    f"bnb_4bit_use_double_quant = True, bnb_4bit_quant_type = 'nf4', "
                    f"bnb_4bit_compute_dtype = torch.bfloat16), which quantizes this "
                    f"checkpoint while it loads."
                )
            load_in_4bit = False
            load_in_8bit = False
            load_in_fp8 = False
            load_in_16bit = True

        # Only check the flags when no non-bitsandbytes quantization_config sets the precision.
        check_precision_flags = quantization_config is None or q_load_in_4bit or q_load_in_8bit
        modelscope_pending_download = None
        modelscope_repo_id = modelscope_dir = None
        if USE_MODELSCOPE and not os.path.exists(model_name):
            from modelscope import snapshot_download

            modelscope_repo_id = model_name
            if check_precision_flags and _precision_flags_conflict(
                load_in_4bit, load_in_8bit, load_in_16bit, load_in_fp8
            ):
                # Resolve adapter/base precision before committing to a weight download.
                modelscope_pending_download = model_name
                model_name = snapshot_download(model_name, allow_file_pattern = ["*.json", "*.py"])
            else:
                model_name = snapshot_download(model_name)
            modelscope_dir = model_name

        # Gate before the probe below, or a pinned 4bit load fails against the mirror.
        base_revision = _revision_for_resolved_repo(
            revision, model_name, old_model_name, mapper_moved_name
        )
        # The PeftConfig probe reads the adapter repo, which peft loads in-process, so it keeps the ref even when vLLM takes the base model's away just after.
        adapter_revision = base_revision
        # vLLM fetches the default branch, so the pin is dead for the weights. Drop it before the probe: model_types picks the architecture class off that config, so a ref the weights are not at dispatches the wrong one. llama.py's predicate spares the in-process fallbacks.
        if base_revision is not None and _vllm_will_load_weights(
            fast_inference, kwargs.get("num_labels")
        ):
            logger.warning_once(
                f"Unsloth: Ignoring revision = `{base_revision}` since vLLM loads weights "
                "from the default branch. Use `fast_inference = False` to load a pinned revision."
            )
            base_revision = None

        from huggingface_hub.utils import (
            disable_progress_bars,
            enable_progress_bars,
            are_progress_bars_disabled,
        )

        was_disabled = are_progress_bars_disabled()
        disable_progress_bars()

        autoconfig_error = None
        peft_error = None
        autoconfig_exc = None
        peft_exc = None
        model_config = None
        peft_config = None
        local_files_only = kwargs.get("local_files_only", False)

        try:
            model_config = _memo_config_probe(
                AutoConfig.from_pretrained,
                model_name,
                token = token,
                revision = base_revision,
                trust_remote_code = trust_remote_code,
                local_files_only = local_files_only,
            )
            is_model = True
        except ImportError:
            raise
        except Exception as error:
            autoconfig_error = str(error)
            autoconfig_exc = error
            if "architecture" in autoconfig_error:
                _raise_if_transformers_too_old(autoconfig_error)
                raise ValueError(
                    f"`{model_name}` is not supported yet in `transformers=={transformers_version}`.\n"
                    f"Please update transformers via `pip install --upgrade transformers` and try again."
                )
            is_model = False
        try:
            _missing = _cached_missing_adapter_error(
                model_name,
                model_config if adapter_revision is base_revision else None,
                adapter_revision,
                token,
                local_files_only,
            )
            if _missing is not None:
                raise _missing
            peft_config = _memo_config_probe(
                PeftConfig.from_pretrained,
                model_name,
                token = token,
                revision = adapter_revision,
                trust_remote_code = trust_remote_code,
                local_files_only = local_files_only,
            )
            is_peft = True
        except ImportError:
            raise
        except Exception as error:
            peft_error = str(error)
            peft_exc = error
            if "architecture" in peft_error:
                raise ValueError(
                    f"`{model_name}` is not supported yet in `transformers=={transformers_version}`.\n"
                    f"Please update transformers via `pip install --upgrade transformers` and try again."
                )
            is_peft = False

        both_exist = (is_model and is_peft) and not SUPPORTS_LLAMA32

        if both_exist:
            raise RuntimeError(
                "Unsloth: Your repo has a LoRA adapter and a base model.\n"
                "You have 2 files `config.json` and `adapter_config.json`.\n"
                "We must only allow one config file.\n"
                "Please separate the LoRA and base models to 2 repos."
            )
        if not is_model and not is_peft:
            error = autoconfig_error if autoconfig_error is not None else peft_error
            if "rope_scaling" in error.lower() and not SUPPORTS_LLAMA31:
                raise ImportError(
                    f"Unsloth: Your transformers version of {transformers_version} does not support new RoPE scaling methods.\n"
                    f"This includes Llama 3.1. The minimum required version is 4.43.2\n"
                    f'Try `pip install --upgrade "transformers>=4.43.2"`\n'
                    f"to obtain the latest transformers build, then restart this session."
                )
            if _is_mistral_format_checkpoint(model_name, token, base_revision, local_files_only):
                # Known architectures load via a translated view; others keep the error.
                _view = prepare_mistral_format_checkpoint(
                    model_name,
                    token,
                    base_revision,
                    local_files_only,
                    cache_dir = kwargs.get("cache_dir", None),
                )
                if _view is not None:
                    if not was_disabled:
                        enable_progress_bars()
                    raise MistralFormatRedirect(_view, model_name)
                raise RuntimeError(_mistral_format_error(model_name)) from autoconfig_exc
            combined_error = (
                "Unsloth: Failed to load model. Both AutoConfig and PeftConfig loading failed.\n\n"
                f"AutoConfig error: {autoconfig_error}\n\n"
                f"PeftConfig error: {peft_error}\n\n"
            )
            # Chain an offline-related cause if either probe had one, so @_offline_aware_load still retries from cache.
            _cause = next(
                (
                    e
                    for e in (autoconfig_exc, peft_exc)
                    if e is not None and _is_offline_related_error(e)
                ),
                autoconfig_exc or peft_exc,
            )
            raise RuntimeError(combined_error) from _cause

        if peft_config is not None:
            # A ModelScope adapter is a downloaded folder by now: check it under its repo id.
            _refuse_network_share_adapter_base(modelscope_repo_id or model_name, peft_config)
            adapter_fp8_source = _adapter_fp8_source(
                model_name,
                peft_config,
                load_in_fp8,
                token = token,
                revision = revision,
                cache_dir = kwargs.get("cache_dir"),
                local_files_only = local_files_only,
            )
        else:
            # The snapshot the config probe pinned, which the weight load reuses.
            _refuse_network_share_raw_adapter_base(
                modelscope_repo_id or model_name,
                local_dir = modelscope_dir,
                token = token,
                revision = _resolved_revision(model_name, base_revision, token, local_files_only),
                local_files_only = local_files_only,
                cache_dir = kwargs.get("cache_dir"),
            )
        adapter_commit = revision
        # A name that was mapped, or a ModelScope folder, is not the repo the adapter's files come from.
        if peft_config is not None and model_name == old_model_name:
            adapter_commit = adapter_revision = _probed_adapter_commit(
                old_model_name, revision, token, local_files_only, kwargs.get("cache_dir")
            )
        _model_type_config = peft_config if peft_config is not None else model_config
        if peft_config is not None and isinstance(token, str) and token:
            _model_type_config = _memo_config_probe(
                AutoConfig.from_pretrained,
                peft_config.base_model_name_or_path,
                token = token,
                trust_remote_code = trust_remote_code,
                local_files_only = local_files_only,
                cache_dir = kwargs.get("cache_dir"),
            )
        model_types = get_transformers_model_type(
            _model_type_config,
            trust_remote_code = trust_remote_code,
        )
        _raise_if_modeling_ignores_config(model_config, model_types)
        if len(model_types) == 1:
            model_type = model_types[0]
        else:
            model_type = model_types

        if SUPPORTS_LLAMA32 and is_model and is_peft:
            if os.path.isdir(model_name):
                exist_adapter_config = os.path.exists(
                    os.path.join(model_name, "adapter_config.json")
                )
                exist_config = os.path.exists(os.path.join(model_name, "config.json"))
                both_exist = exist_adapter_config and exist_config
            else:
                # Both AutoConfig and PeftConfig loaded from this remote repo, so config.json and adapter_config.json both exist and no extra HfFileSystem call is needed.
                both_exist = True

        if is_peft:
            model_name = peft_config.base_model_name_or_path
            if not use_exact_model_name:
                model_name = get_model_name(
                    model_name,
                    load_in_4bit = load_in_4bit,
                    load_in_fp8 = load_in_fp8,
                    token = token,
                    trust_remote_code = trust_remote_code,
                    local_files_only = kwargs.get("local_files_only", False),
                    cache_dir = kwargs.get("cache_dir", None),
                    quantization_config = None
                    if fast_inference
                    else kwargs.get("quantization_config", None),
                )
            model_name, fp8_mode = _adapter_base_in_fp8(
                peft_config.base_model_name_or_path,
                model_name,
                adapter_fp8_source,
                load_in_fp8,
                fast_inference,
                full_finetuning,
                load_in_4bit,
                load_in_8bit,
                load_in_16bit,
                text_only = text_only,
                token = token,
                trust_remote_code = trust_remote_code,
            )
            # Pre-quantized models allowed? AMD Instinct GPUs need blocksize = 128 on bitsandbytes < 0.49.2, and our pre-quants use 64.
            if not ALLOW_PREQUANTIZED_MODELS and model_name.lower().endswith(
                ("-unsloth-bnb-4bit", "-bnb-4bit")
            ):
                model_name = _strip_unsloth_bnb_4bit_suffix(model_name)
                model_name = _prefer_legacy_lowercase_cache(
                    model_name, kwargs.get("local_files_only", False), kwargs.get("cache_dir", None)
                )
            # Report the loader decision before fetching this repo, including adapter bases.
            if on_model_resolved is not None:
                on_model_resolved(model_name)
            # '-bf16' hub repos load bf16; a local dir keeps the requested quant unless 16bit is set. Say so: dropping the flags silently resurfaces as an OOM that never mentions quantization.
            if bf16_repo_loads_16bit(model_name, load_in_16bit):
                # A user quantization_config stays in **kwargs and still quantizes. load_in_4bit defaults to True, so a set flag is no proof of a request; an explicit load_in_16bit is.
                if (
                    not load_in_16bit
                    and (load_in_4bit or load_in_8bit or load_in_fp8 != False)
                    and kwargs.get("quantization_config", None) is None
                ):
                    print(
                        f"Unsloth: `{model_name}` is a 16bit (-bf16) checkpoint, so "
                        f"4bit/8bit/fp8 loading is disabled and the model will "
                        f"load in 16bit, which needs far more VRAM. Unsloth loads "
                        f"4bit by default. To train in 4bit, point at a 4bit repo or "
                        f"pass quantization_config = BitsAndBytesConfig(load_in_4bit = True, "
                        f"bnb_4bit_use_double_quant = True, bnb_4bit_quant_type = 'nf4', "
                        f"bnb_4bit_compute_dtype = torch.bfloat16), which quantizes this "
                        f"checkpoint while it loads."
                    )
                load_in_4bit = False
                load_in_8bit = False
                load_in_fp8 = False
                load_in_16bit = True
            # The adapter names its base by repo id, so fetch that from ModelScope too; a precision conflict raises below before any weights are needed.
            if (
                USE_MODELSCOPE
                and not os.path.exists(model_name)
                and not (
                    check_precision_flags
                    and _precision_flags_conflict(
                        load_in_4bit, load_in_8bit, load_in_16bit, load_in_fp8
                    )
                )
            ):
                _snapshot = _modelscope_snapshot_or_none(model_name)
                if _snapshot is not None:
                    modelscope_repo_id, model_name = model_name, _snapshot
                    modelscope_dir = _snapshot
            adapter_base_revision = _adapter_base_revision(
                adapter_fp8_source,
                fp8_mode,
                model_name,
                peft_config.base_model_name_or_path,
                use_exact_model_name,
                _vllm_will_load_weights(fast_inference, kwargs.get("num_labels")),
            )
            # After the -bf16 rule: the view path no longer carries the source's suffix.
            # Not the caller's revision, which names the adapter repo.
            _cache_dir = kwargs.get("cache_dir", None)
            if _adapter_base_is_mistral_format(
                model_name, token, adapter_base_revision, local_files_only, _cache_dir
            ):
                model_name = (
                    prepare_mistral_format_checkpoint(
                        model_name,
                        token,
                        adapter_base_revision,
                        local_files_only,
                        cache_dir = _cache_dir,
                    )
                    or model_name
                )

            model_config = _memo_config_probe(
                AutoConfig.from_pretrained,
                model_name,
                token = token,
                trust_remote_code = trust_remote_code,
                local_files_only = local_files_only,
                cache_dir = kwargs.get("cache_dir"),
                **(
                    {"revision": adapter_base_revision} if adapter_base_revision is not None else {}
                ),
            )
            _raise_if_modeling_ignores_config(model_config, model_types)

        if not was_disabled:
            enable_progress_bars()
        # A view, or an adapter trained on one, still names Mistral's tensors.
        if is_mistral_format_view(model_name) and not mistral_format_conversions_active():
            raise MistralFormatRedirect(None, model_name)

        if check_precision_flags and _precision_flags_conflict(
            load_in_4bit, load_in_8bit, load_in_16bit, load_in_fp8
        ):
            raise RuntimeError(
                "Unsloth: Can only load in 4bit or 8bit or 16bit, not a combination!\n"
                "Also, we by default set `load_in_4bit = True`.\n"
                "If you want to load in 16bit or fp8, set `load_in_4bit = False` and only one of "
                "`load_in_16bit = True` or `load_in_fp8 = True`."
            )

        if modelscope_pending_download is not None:
            snapshot_download(modelscope_pending_download)

        if model_type == "llama":
            scaling_type = None
            if getattr(model_config, "rope_scaling", None) is not None:
                scaling_type1 = model_config.rope_scaling.get("type", None)
                scaling_type2 = model_config.rope_scaling.get("rope_type", None)
                scaling_type = scaling_type1 if scaling_type1 is not None else scaling_type2

            if scaling_type == "llama3" and not SUPPORTS_LLAMA31:
                raise ImportError(
                    f"Unsloth: Your transformers version of {transformers_version} does not support Llama 3.1.\n"
                    f"The minimum required version is 4.43.2\n"
                    f'Try `pip install --upgrade "transformers>=4.43.2"`\n'
                    f"to obtain the latest transformers build, then restart this session."
                )

            dispatch_model = FastLlamaModel

        elif model_type == "mistral":
            dispatch_model = FastMistralModel
        elif model_type == "gemma":
            if not SUPPORTS_GEMMA:
                raise ImportError(
                    f"Unsloth: Your transformers version of {transformers_version} does not support Gemma.\n"
                    f"The minimum required version is 4.38.\n"
                    f'Try `pip install --upgrade "transformers>=4.38"`\n'
                    f"to obtain the latest transformers build, then restart this session."
                )
            dispatch_model = FastGemmaModel
        elif model_type == "gemma2":
            if not SUPPORTS_GEMMA2:
                raise ImportError(
                    f"Unsloth: Your transformers version of {transformers_version} does not support Gemma2.\n"
                    f"The minimum required version is 4.42.3.\n"
                    f'Try `pip install --upgrade "transformers>=4.42.3"`\n'
                    f"to obtain the latest transformers build, then restart this session."
                )
            # Also check for softcapping support in flash-attn which is faster!
            if is_bfloat16_supported() and not HAS_FLASH_ATTENTION:
                print(
                    "Unsloth: If you want to finetune Gemma 2, install flash-attn to make it faster!\n"
                    "To install flash-attn, do the below:\n"
                    '\npip install --no-deps --upgrade "flash-attn>=2.6.3"'
                )
            elif HAS_FLASH_ATTENTION and not HAS_FLASH_ATTENTION_SOFTCAPPING:
                print(
                    "Unsloth: If you want to finetune Gemma 2, upgrade flash-attn to version 2.6.3 or higher!\n"
                    "Newer versions support faster and less memory usage kernels for Gemma 2's attention softcapping!\n"
                    "To update flash-attn, do the below:\n"
                    '\npip install --no-deps --upgrade "flash-attn>=2.6.3"'
                )

            dispatch_model = FastGemma2Model
        elif model_type == "qwen2":
            dispatch_model = FastQwen2Model
        elif model_type == "qwen3":  # or model_type == "qwen3_moe":
            if not SUPPORTS_QWEN3 or not SUPPORTS_QWEN3_MOE:
                raise ImportError(
                    f"Unsloth: Your transformers version of {transformers_version} does not support Qwen3.\n"
                    f"The minimum required version is 4.50.3.\n"
                    f'Try `pip install --upgrade "transformers>=4.50.3"`\n'
                    f"to obtain the latest transformers build, then restart this session."
                )
            dispatch_model = FastQwen3Model if model_type == "qwen3" else FastQwen3MoeModel
        # Optimized Cohere and Granite paths are disabled until their errors match.
        else:
            delegated, tokenizer = FastModel.from_pretrained(
                on_model_resolved = on_model_resolved,
                model_name = old_model_name,
                max_seq_length = max_seq_length,
                dtype = dtype,
                load_in_4bit = load_in_4bit,
                load_in_8bit = load_in_8bit,
                load_in_16bit = load_in_16bit,
                full_finetuning = full_finetuning,
                token = token,
                device_map = device_map,
                device_map_planner_kwargs = device_map_planner_kwargs,
                rope_scaling = rope_scaling,
                fix_tokenizer = fix_tokenizer,
                trust_remote_code = trust_remote_code,
                use_gradient_checkpointing = use_gradient_checkpointing,
                resize_model_vocab = resize_model_vocab,  # [TODO] No effect
                revision = revision,
                return_logits = False,
                fullgraph = True,  # No graph breaks
                use_exact_model_name = use_exact_model_name,
                offload_embedding = offload_embedding,
                float32_mixed_precision = float32_mixed_precision,
                fast_inference = fast_inference,
                gpu_memory_utilization = gpu_memory_utilization,
                float8_kv_cache = float8_kv_cache,
                random_state = random_state,
                max_lora_rank = max_lora_rank,
                disable_log_stats = disable_log_stats,
                qat_scheme = qat_scheme,
                # FastModel remaps old_model_name again: without the request an FP8 repo maps to its 16-bit copy.
                load_in_fp8 = fp8_prequantized_request or load_in_fp8,
                unsloth_tiled_mlp = unsloth_tiled_mlp,
                text_only = text_only,
                *args,
                **({"float8_training": fp8_request} if fp8_lora is not None else {}),
                **_gguf_dense,
                **kwargs,
            )
            return _mark_requested_float32(delegated, user_float32), tokenizer

        use_gradient_checkpointing = apply_unsloth_gradient_checkpointing(
            use_gradient_checkpointing, max_seq_length, dtype
        )

        # Keep the local checkpoint dir as tokenizer when self-sufficient; see _resolve_checkpoint_tokenizer_name.
        tokenizer_name = _resolve_checkpoint_tokenizer_name(old_model_name, kwargs)

        if fast_inference:
            fast_inference, model_name = fast_inference_setup(model_name, model_config)

        # model_name can move once more here. Skip for PEFT: model_name is then the base model, and `revision` names the adapter PeftModel.from_pretrained loads below.
        if not is_peft:
            base_revision = _revision_for_resolved_repo(
                base_revision, model_name, old_model_name, mapper_moved_name
            )
        elif adapter_base_revision is not None and fast_inference:
            adapter_base_revision = _adapter_base_revision(
                adapter_fp8_source,
                fp8_mode,
                model_name,
                peft_config.base_model_name_or_path,
                use_exact_model_name,
                False,
            )
        # A PEFT load resolved model_name to the base, which the caller's ref is not for.
        model_revision = base_revision if not is_peft else adapter_base_revision

        load_in_4bit_kwargs = load_in_4bit
        load_in_8bit_kwargs = load_in_8bit
        if quantization_config is not None and not fast_inference:
            load_in_4bit_kwargs = False
            load_in_8bit_kwargs = False
        # Mirror FastModel: an explicit 16bit load dequantizes a fine-grained fp8 checkpoint.
        _fp8_dequantize_config = None
        if (
            load_in_16bit
            and not load_in_4bit
            and not load_in_8bit
            and not fast_inference
            and kwargs.get("quantization_config", None) is None
        ):
            _fp8_dequantize_config = _fp8_dequantize_quantization_config(model_config)
            if _fp8_dequantize_config is not None:
                kwargs["quantization_config"] = _fp8_dequantize_config

        # Mirror FastModel: bitsandbytes < 0.46.0 needs dynamo disabled. Best effort, never crash the load (an old zoo without the #710 fix raises NameError here on Python 3.13).
        try:
            patch_compiling_bitsandbytes()
        except Exception as e:
            print(f"Unsloth: Could not patch bitsandbytes for torch.compile - {e}")

        _allow_perblock_checkpoint(model_config)
        model, tokenizer = dispatch_model.from_pretrained(
            model_name = model_name,
            max_seq_length = max_seq_length,
            dtype = _get_dtype(dtype),
            load_in_4bit = load_in_4bit_kwargs,
            token = token,
            device_map = device_map,
            device_map_planner_kwargs = device_map_planner_kwargs,
            rope_scaling = rope_scaling,
            fix_tokenizer = fix_tokenizer,
            model_patcher = dispatch_model,
            tokenizer_name = tokenizer_name,
            trust_remote_code = trust_remote_code,
            revision = model_revision,
            tokenizer_revision = _revision_for_tokenizer_repo(
                tokenizer_name, model_name, old_model_name, revision, model_revision, is_peft
            ),
            fast_inference = fast_inference,
            gpu_memory_utilization = gpu_memory_utilization,
            float8_kv_cache = float8_kv_cache,
            random_state = random_state,
            max_lora_rank = max_lora_rank,
            disable_log_stats = disable_log_stats,
            load_in_fp8 = load_in_fp8,
            # resize_token_embeddings below replaces the embedding and its hooks: only an explicit request offloads.
            offload_embedding = (
                False
                if resize_model_vocab is not None and offload_embedding == OFFLOAD_EMBEDDING_AUTO
                else offload_embedding
            ),
            *args,
            **kwargs,
        )
        _record_modelscope_repo_id(model, modelscope_repo_id, modelscope_dir)
        _record_hub_location(
            model, kwargs.get("cache_dir"), kwargs.get("subfolder"), kwargs.get("variant")
        )
        record_fp8_source(model, model_name)
        # Also a caller's FineGrainedFP8Config(dequantize = True) and transformers' own pre-sm89 / CPU
        # dequantize; a no-op unless the load kept Fp8Dequantize conversions.
        _drop_fp8_dequantize_conversions(model)

        if resize_model_vocab is not None:
            _resize_vocab(model, resize_model_vocab)

        if hasattr(model, "add_model_tags"):
            model.add_model_tags(
                [
                    "unsloth",
                ]
            )
        if hasattr(tokenizer, "add_model_tags"):
            tokenizer.add_model_tags(
                [
                    "unsloth",
                ]
            )

        if load_in_4bit:
            # Fix up the bitsandbytes config, but respect a user-provided quantization_config.
            if quantization_config is None:
                # load_in_4bit is the requested flag, not the effective one: a non-bnb checkpoint (MXFP4/gptq/awq) had bnb disabled by check_and_disable, so a synthetic bnb config would corrupt its real one.
                try:
                    from unsloth_zoo.utils import get_quant_type

                    # get_quant_type skips config objects (kept FineGrainedFP8Config); a dequantized fp8 load is 16bit.
                    _quant = get_quant_type(model.config) or _loaded_quant_method(model.config)
                    _stamp_bnb = _quant in (None, "bitsandbytes") and not getattr(
                        model, "_unsloth_fp8_dequantized", False
                    )
                except Exception:
                    _stamp_bnb = True
                if _stamp_bnb:
                    compute_dtype = dtype_from_config(model.config)
                    quantization_config = {
                        "bnb_4bit_compute_dtype": compute_dtype,
                        "bnb_4bit_quant_type": "nf4",
                        "bnb_4bit_use_double_quant": True,
                        "llm_int8_enable_fp32_cpu_offload": False,
                        "llm_int8_has_fp16_weight": False,
                        # Whatever the load really used. None here describes a layout that never existed, and saving it makes the adapter unreloadable.
                        "llm_int8_skip_modules": _loaded_skip_modules(model.config),
                        "llm_int8_threshold": 6.0,
                        "load_in_4bit": True,
                        "load_in_8bit": False,
                        "quant_method": "bitsandbytes",
                    }
                    model.config.update({"quantization_config": quantization_config})
            elif not getattr(model, "_unsloth_fp8_dequantized", False):
                # Weights are 16bit after fp8 dequantize: restoring the config would save them as fp8.
                if hasattr(quantization_config, "to_dict"):
                    model.config.update({"quantization_config": quantization_config.to_dict()})
                elif isinstance(quantization_config, dict):
                    model.config.update({"quantization_config": quantization_config})

        if load_in_fp8 != False:
            _tag_model_with_fp8_torchao_config(model, fp8_mode)
        elif _loaded_quant_method(model.config) == "torchao":
            _enable_float8_tensor_backward(model)

        if is_peft:
            # From huggingface/peft#184. Warm the adapter repo: PeftModel downloads it in-process and can hang on Xet, and it always loads in-process, so warm it even under fast_inference.
            _prefetched = maybe_prefetch_hf_snapshot(
                old_model_name,
                token = token,
                revision = revision,
                cache_dir = kwargs.get("cache_dir"),
                local_files_only = local_files_only,
                fast_inference = False,
                force_download = kwargs.get("force_download", False),
                # Leave use_safetensors auto, since inheriting the base format could skip a safetensors-only adapter; adapter_only restricts the warm to adapter files plus root aux.
                adapter_only = True,
            )
            # The child did the forced download; clear the flag so the load reuses the warm cache.
            if _prefetched and kwargs.get("force_download", False):
                kwargs["force_download"] = False
            # Forward cache_dir so the load reads the warmed adapter. No subfolder: that targets the base checkpoint, and adapters live at the root.
            peft_load_kwargs = {}
            if kwargs.get("cache_dir") is not None:
                peft_load_kwargs["cache_dir"] = kwargs["cache_dir"]
            _grouped_config = register_grouped_linear_lora_for_adapter(
                model,
                old_model_name,
                token = token,
                revision = adapter_commit,
                local_files_only = local_files_only,
                **peft_load_kwargs,
            )
            if _grouped_config is not None:
                peft_load_kwargs["config"] = _grouped_config
            if not fast_inference:
                _replay_added_rows(model, gguf_load = bool(kwargs.get("gguf_file")))
                _grow_vocab_for_adapter(
                    model,
                    old_model_name,
                    token = token,
                    revision = adapter_commit,
                    local_files_only = local_files_only,
                    cache_dir = kwargs.get("cache_dir"),
                )
            # PEFT re-runs PiSSA at load: rebuild the residual with the algorithm that made the adapter.
            guard_copied_adapter_init()
            fast_pissa = adapter_used_fast_pissa(
                old_model_name,
                token = token,
                revision = adapter_commit,
                local_files_only = local_files_only,
                cache_dir = kwargs.get("cache_dir"),
            )
            load_config = peft_load_kwargs.get("config", peft_config)
            with (
                fast_lora_init(force = True) if fast_pissa else contextlib.nullcontext(),
                block_swap_shaped(
                    model,
                    getattr(load_config, "init_lora_weights", True),
                    lora_config = load_config,
                    loading_adapter = True,
                ),
                snapshot_residual_lora_load(load_config),
            ):
                model = PeftModel.from_pretrained(
                    model,
                    old_model_name,
                    token = token,
                    revision = adapter_commit,
                    local_files_only = local_files_only,
                    is_trainable = True,
                    trust_remote_code = trust_remote_code,
                    **peft_load_kwargs,
                )
            point_adapters_at_original(model, adapter_fp8_source)
            restore_embedding_for_trained_tokens(model)
            if fast_pissa:
                record_fast_pissa(model)
            _reattach_saved_mtp_head(
                model,
                old_model_name,
                token = token,
                revision = adapter_commit,
                cache_dir = kwargs.get("cache_dir"),
                local_files_only = local_files_only,
            )
            model = dispatch_model.patch_peft_model(model, use_gradient_checkpointing)
            try:
                from .vision import _lift_endpoint_hooks_onto_adapters
                _lift_endpoint_hooks_onto_adapters(model)
            except Exception:
                pass  # never block loading on a placement nicety
            # Re-evaluate grouped MoE now the adapter is attached: an expert-LoRA block falls back to the original loop, an attention-only adapter keeps the grouped path.
            try:
                from unsloth_zoo.temporary_patches.moe_grouped_modulelist import (
                    auto_enable_grouped_moe,
                )
                auto_enable_grouped_moe(model)
            except Exception:
                pass  # optional speedup; never block model loading

        loader_tile_mlp(model, unsloth_tiled_mlp)

        model = _fix_rope_inv_freq(model)
        model = _exclude_rope_inv_freq_from_ddp(model)
        # Loaded adapters skip get_peft_model.
        _ignore_block_swap_params_for_ddp(model)
        # This path never sets UNSLOTH_FORCE_FLOAT32, so answer False rather than let the trainer read whatever a later load writes to the environment.
        model = _mark_forced_float32(model, False)
        # Full finetuning delegates to FastModel above, so this path is always LoRA.
        model = _mark_full_finetuning(model, False)
        check_int8_lora_model_gpus(model, fp8_lora)
        if fp8_lora is None and fp8_request in (None, False):
            fp8_lora = int8_lora_from_env(
                model, qat_scheme = qat_scheme, fast_inference = fast_inference
            )
        if fp8_kept_for_int8:
            model = fp8_checkpoint_kept_for_int8(model, fp8_lora)
        model = mark_fp8_lora(model, fp8_lora)
        from .moe_router_aux import install_statistics_load_balancing_loss

        install_statistics_load_balancing_loss(model)
        return _mark_requested_float32(model, user_float32), tokenizer


from ..kernels import (
    patch_loss_functions,
    post_patch_loss_function,
)
from .vision import (
    FastBaseModel,
    _audio_lm_class,
    _is_text_seq2seq_config,
    restore_embedding_for_trained_tokens,
)
from .diffusion import FastDiffusionModel, is_diffusion_model_type
from .diffusion_profiles import resolve_diffusion_profile
from transformers import (
    AutoModelForCausalLM,
)

try:
    from transformers import AutoModelForImageTextToText
    AutoModelForVision2Seq = AutoModelForImageTextToText
except:
    from transformers import AutoModelForVision2Seq


class FastModel(FastBaseModel):
    reap_prune = staticmethod(_reap_prune)

    @staticmethod
    def get_mtp_head(model, *args, **kwargs):
        from .speculative import get_mtp_head
        return get_mtp_head(model, *args, **kwargs)

    @staticmethod
    def _prepare_for_qat(model, qat_scheme):
        model = _prepare_model_for_qat(model, qat_scheme)
        return model

    @staticmethod
    @tensor_parallel_env_peft
    @_lora_dtype_peft
    def get_peft_model(model, *args, **kwargs):
        raise_if_unsaved_reap(model)
        # Route text-diffusion models (slow path) to the transformers-only PEFT helper.
        if getattr(model, "_unsloth_slow_diffusion", False):
            return FastDiffusionModel.get_peft_model(
                model,
                **_diffusion_peft_kwargs(model, args, kwargs, FastBaseModel.get_peft_model),
            )
        return FastBaseModel.get_peft_model(model, *args, **kwargs)

    @staticmethod
    def for_inference(model):
        if getattr(model, "_unsloth_slow_diffusion", False):
            return FastDiffusionModel.for_inference(model)
        return FastBaseModel.for_inference(model)

    @staticmethod
    def for_training(model, use_gradient_checkpointing = None):
        if getattr(model, "_unsloth_slow_diffusion", False):
            if use_gradient_checkpointing is None:
                use_gradient_checkpointing = getattr(model, "_unsloth_gradient_checkpointing", True)
            return FastDiffusionModel.for_training(model, use_gradient_checkpointing)
        return FastBaseModel.for_training(model, use_gradient_checkpointing)

    @staticmethod
    @gc_freeze_during_load
    @onthefly_lowbit_load
    @tensor_parallel_env_load
    @fsdp2_sharded_load_env
    @tokenizers_v1_on_return
    @_restore_load_scoped_env
    @_offline_aware_load
    @mistral_format_redirect
    @track_explicit_4bit_request
    @offload_4bit_that_does_not_fit
    @inkling2_default_load_scope
    @_load_probe_memo_scope
    @gguf_packed_config_scope
    def from_pretrained(
        model_name = "unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit",
        max_seq_length = 2048,
        dtype = None,
        load_in_4bit = True,  # 4-bit QLoRA
        load_in_8bit = False,  # 8-bit LoRA
        load_in_16bit = False,  # 16-bit LoRA
        full_finetuning = False,
        token = None,
        device_map = DEFAULT_DEVICE_MAP,
        # planner options apply only when device_map = "unsloth".
        device_map_planner_kwargs = None,
        rope_scaling = None,
        fix_tokenizer = True,
        trust_remote_code = False,
        use_gradient_checkpointing = "unsloth",
        resize_model_vocab = None,  # [TODO] No effect
        revision = None,
        return_logits = False,
        fullgraph = True,  # No graph breaks
        use_exact_model_name = False,
        auto_model = None,
        whisper_language = None,
        whisper_task = None,
        unsloth_force_compile = False,
        offload_embedding = OFFLOAD_EMBEDDING_AUTO,
        float32_mixed_precision = None,  # Forces float32 mixed precision
        fast_inference = False,  # uses vLLM
        gpu_memory_utilization = 0.5,
        float8_kv_cache = False,
        random_state = 3407,
        max_lora_rank = 64,
        disable_log_stats = True,
        qat_scheme = None,
        load_in_fp8 = False,  # fp8 LoRA (True, False, 'block')
        unsloth_tiled_mlp = False,
        target_parameters = None,  # For MoE expert parameters
        text_only = False,
        *args,
        on_model_resolved = None,
        **kwargs,
    ):
        from ._utils import _unsloth_load_begins, gguf_drop_bitsandbytes
        from .._gguf_load import require_gguf_package, refuse_gguf_fast_inference
        from .gguf_packed import (
            check_gguf_packed_request,
            gguf_dense_load_goes_packed,
            gguf_packed_offload_default,
        )

        _unsloth_load_begins()
        if not kwargs.get("gguf_file"):
            from .nemochonk import resolve_nemochonk
            resolved_name = resolve_nemochonk(
                model_name, token, revision, kwargs.get("cache_dir"), kwargs.get("local_files_only")
            )
            if resolved_name != model_name:
                model_name, revision, use_exact_model_name = resolved_name, None, True
        require_gguf_package(kwargs.get("gguf_file"))
        rope_scaling = _fold_rope_parameters(rope_scaling, kwargs)
        gguf_dense_load_goes_packed(
            model_name,
            kwargs,
            full_finetuning = full_finetuning,
            fast_inference = fast_inference,
            load_in_fp8 = load_in_fp8,
            qat_scheme = qat_scheme,
            token = token,
            revision = revision,
        )
        _gguf_packed = check_gguf_packed_request(
            kwargs,
            full_finetuning = full_finetuning,
            fast_inference = fast_inference,
            load_in_fp8 = load_in_fp8,
            qat_scheme = qat_scheme,
            token = token,
            model_name = model_name,
            revision = revision,
        )
        if _gguf_packed:
            gguf_packed_offload_default(
                model_name,
                kwargs,
                device_map = device_map,
                full_finetuning = full_finetuning,
                fast_inference = fast_inference,
                use_gradient_checkpointing = use_gradient_checkpointing,
                token = token,
                revision = revision,
            )
        refuse_gguf_fast_inference(model_name, kwargs.get("gguf_file"), fast_inference)
        load_in_4bit, load_in_8bit = gguf_drop_bitsandbytes(
            kwargs.get("gguf_file"), load_in_4bit, load_in_8bit, gguf_packed = _gguf_packed
        )
        user_config = kwargs.pop("config", None)
        fp8_lora = None
        if not full_finetuning and kwargs.get("float8_training", None) not in (None, False):
            fp8_lora = resolve_fp8_lora(
                kwargs.pop("float8_training"),
                dtype = dtype,
                load_in_4bit = load_in_4bit,
                load_in_8bit = load_in_8bit,
                load_in_fp8 = load_in_fp8,
                qat_scheme = qat_scheme,
                device = _target_cuda_index(device_map),
            )
        float8_training = resolve_float8_training(kwargs.pop("float8_training", None), dtype = dtype)
        if float8_training is not None and qat_scheme is not None:
            raise ValueError(
                "Unsloth: `float8_training` and `qat_scheme` cannot be combined. QAT swaps the Linear "
                "layers for fake-quantized ones first, so float8 training would convert nothing. Pick one."
            )
        quantization_config = kwargs.get("quantization_config", None)
        if quantization_config is not None:
            if isinstance(quantization_config, dict):
                q_load_in_4bit = quantization_config.get("load_in_4bit", False)
                q_load_in_8bit = quantization_config.get("load_in_8bit", False)
            else:
                q_load_in_4bit = getattr(quantization_config, "load_in_4bit", False)
                q_load_in_8bit = getattr(quantization_config, "load_in_8bit", False)
            if q_load_in_4bit:
                load_in_4bit = True
                load_in_8bit = False
            if q_load_in_8bit:
                load_in_8bit = True
                load_in_4bit = False

        # Fail before any weights load.
        bnb_shim_refuse_int8(load_in_8bit)
        check_tiling_available(unsloth_tiled_mlp)
        # Login to allow private models. Before normalization: dtype is also derived below from a 4bit config's compute dtype, which is not a request for the whole model.
        user_float32 = _requested_float32(dtype)
        if isinstance(dtype, str) and dtype in ["float16", "bfloat16", "float32"]:
            dtype = getattr(torch, dtype)
        token = hf_login(token)
        if whisper_language is not None:
            assert type(whisper_language) is str
        if whisper_task is not None:
            assert type(whisper_task) is str
        # Align dtype with bnb_4bit_compute_dtype if provided and dtype is unset.
        if dtype is None and quantization_config is not None:
            bnb_compute_dtype = None
            if isinstance(quantization_config, dict):
                if quantization_config.get("load_in_4bit", False):
                    bnb_compute_dtype = quantization_config.get("bnb_4bit_compute_dtype", None)
            else:
                if getattr(quantization_config, "load_in_4bit", False):
                    bnb_compute_dtype = getattr(quantization_config, "bnb_4bit_compute_dtype", None)
            if isinstance(bnb_compute_dtype, str):
                bnb_compute_dtype = getattr(torch, bnb_compute_dtype, None)
            if isinstance(bnb_compute_dtype, torch.dtype):
                dtype = bnb_compute_dtype
        SUPPORTS_BFLOAT16 = is_bfloat16_supported()
        if dtype is None:
            dtype = torch.float16 if not SUPPORTS_BFLOAT16 else torch.bfloat16
        # XPU runs an explicit bf16 request (emulated if need be), as before the native-bf16 probe.
        elif dtype == torch.bfloat16 and not SUPPORTS_BFLOAT16 and not xpu_keeps_explicit_bf16():
            logger.warning_once("Device does not support bfloat16. Will change to float16.")
            dtype = torch.float16
        assert dtype in (torch.float16, torch.bfloat16, torch.float32)
        assert load_in_fp8 in (True, False, "block")
        refuse_int8_training_in_float32(
            float8_training, supports_bfloat16 = SUPPORTS_BFLOAT16, user_float32 = user_float32
        )

        patch_compiled_autograd()
        # Same best-effort wrapper as the FastLanguageModel path: unsloth_zoo's patch imports bitsandbytes unconditionally, so on a host without it this raised before the capability fallback could take the 16bit path.
        try:
            patch_compiling_bitsandbytes()
        except Exception as e:
            print(f"Unsloth: Could not patch bitsandbytes for torch.compile - {e}")

        if full_finetuning and (load_in_4bit or load_in_8bit):
            print(
                "Unsloth: You selected full finetuning support, but 4bit / 8bit is enabled - disabling LoRA / QLoRA."
            )
            load_in_4bit = False
            load_in_8bit = False
            load_in_fp8 = False
            load_in_16bit = False

        # bitsandbytes unusable (absent, or unstable on some AMD stacks). A capability check, so not gated on use_exact_model_name, which only suppresses repo-name remapping.
        if not ALLOW_BITSANDBYTES:
            # A user config sets load_in_4bit/8bit above and is forwarded in kwargs, so clearing the flags alone still rebuilds the bnb quantizer downstream. Drop it only when it asks for bnb.
            _quant_cfg = kwargs.get("quantization_config", None)
            if isinstance(_quant_cfg, dict):
                _wants_bnb = bool(
                    _quant_cfg.get("load_in_4bit", False) or _quant_cfg.get("load_in_8bit", False)
                )
            elif _quant_cfg is not None:
                _wants_bnb = bool(
                    getattr(_quant_cfg, "load_in_4bit", False)
                    or getattr(_quant_cfg, "load_in_8bit", False)
                )
            else:
                _wants_bnb = False
            if (
                load_in_4bit
                or load_in_8bit
                or _wants_bnb
                or model_name.lower().endswith("-bnb-4bit")
            ):
                print(
                    "Unsloth: `bitsandbytes` is unavailable here - disabling 4bit/8bit. "
                    "16bit LoRA and full finetuning still work."
                )
            # 8bit is bitsandbytes too: leaving either set sends the request to Transformers, which builds the bnb quantizer and fails there.
            load_in_4bit = False
            load_in_8bit = False
            if _wants_bnb:
                kwargs.pop("quantization_config", None)

        if _precision_flags_conflict(load_in_4bit, load_in_8bit, load_in_16bit, load_in_fp8):
            raise RuntimeError(
                "Unsloth: Can only load in 4bit or 8bit or 16bit, not a combination!\n"
                "Also, we by default set `load_in_4bit = True`.\n"
                "If you want 8bit finetuning, set both `load_in_4bit = False` and `load_in_8bit = True`\n"
                "If you want 16bit LoRA finetuning, set `load_in_16bit = True`"
            )

        if qat_scheme is not None and not full_finetuning:
            raise ValueError(
                "Specifying `qat_scheme` in `FastLanguageModel.from_pretrained(...)` is only "
                "compatible with `full_finetuning=True`. If you wish to use QAT with LoRA, "
                "please pass in `qat_scheme` in `FastLanguageModel.get_peft_model(...)` instead."
            )
        if qat_scheme == "phone-deployment":
            qat_scheme = "int8-int4"

        # Distributed-safe placement: under torchrun / accelerate launch each rank must load on its own device. Quantized weights make it mandatory, since Accelerate raises device relocation errors on them, but a 16-bit load needs it just as much: an unchosen placement ends up dispatching to cuda:0, so all the ranks land on card 0 and contend for it while the rest of the cards stay empty (#3459). A device the caller named is left alone.
        device_map = deepspeed_zero3_device_map(requested_device_map(device_map))
        if is_automatic_device_map(device_map):
            distributed_device_map, is_dist = prepare_device_map()
            if is_dist:
                # One whole model per rank; sharding one across the ranks' GPUs too would have every rank fighting for the same cards.
                device_map = distributed_device_map

        fast_inference_requested = fast_inference
        # Same fallback as FastLanguageModel, before requiring vLLM: zoo's vLLM loader raises on compute capability < 7.
        if fast_inference and DEVICE_TYPE == "cuda" and torch.cuda.get_device_capability()[0] < 7:
            print("Unsloth: vLLM does not work on older GPUs - will switch to Unsloth inference!")
            fast_inference = False
            _drop_vllm_engine_kwargs(kwargs)
        if fast_inference and bnb_shim_vllm_blocked(
            model_name,
            load_in_4bit,
            load_in_8bit,
            load_in_16bit,
            full_finetuning,
            kwargs.get("quantization_config"),
        ):
            print(
                "Unsloth: vLLM loads bitsandbytes 4-bit weights with its native library, which is "
                "unavailable - will switch to Unsloth inference!"
            )
            fast_inference = False
            _drop_vllm_engine_kwargs(kwargs)
        if fast_inference:
            if importlib.util.find_spec("vllm") is None:
                raise _vllm_unavailable_error()
            if DEVICE_TYPE_TORCH == "cuda":
                for i in range(DEVICE_COUNT):
                    if "NVIDIA GB10" in str(torch.cuda.get_device_name(i)).upper():
                        print(
                            "Unsloth: DGX Spark detected - `fast_inference=True` is currently broken as of January 2026.\n"
                            "Defaulting to native Unsloth inference."
                        )
                        fast_inference = False
                        _drop_vllm_engine_kwargs(kwargs)
                        break
        raise_if_fast_inference_under_fsdp2(fast_inference)

        inkling2_name, inkling2_revision = inkling2_resolver_target(
            model_name,
            revision,
            token = token,
            cache_dir = kwargs.get("cache_dir", None),
            local_files_only = kwargs.get("local_files_only", False),
        )
        load_in_4bit, load_in_16bit = resolve_inkling2_default_load(
            inkling2_name,
            load_in_4bit,
            load_in_8bit = load_in_8bit,
            load_in_16bit = load_in_16bit,
            load_in_fp8 = load_in_fp8,
            full_finetuning = full_finetuning,
            fast_inference = fast_inference_requested,  # a vLLM fallback was still a request
            quantization_config = kwargs.get("quantization_config", None),
            dtype = dtype,
            device_map = device_map,
            local_files_only = kwargs.get("local_files_only", False),
            use_exact_model_name = use_exact_model_name,
            cache_dir = kwargs.get("cache_dir", None),
            max_memory = kwargs.get("max_memory", None)
            or (device_map_planner_kwargs or {}).get("max_memory", None),
            revision = inkling2_revision,
        )
        load_in_4bit, load_in_16bit = resolve_inkling2_nf4_experts_only(
            inkling2_name,
            load_in_4bit,
            load_in_16bit,
            load_in_8bit = load_in_8bit,
            load_in_fp8 = load_in_fp8,
            full_finetuning = full_finetuning,
            fast_inference = fast_inference_requested,
            quantization_config = kwargs.get("quantization_config", None),
            llm_int8_skip_modules = kwargs.get("llm_int8_skip_modules", None),
            device_map = device_map,
            local_files_only = kwargs.get("local_files_only", False),
            use_exact_model_name = use_exact_model_name,
            cache_dir = kwargs.get("cache_dir", None),
            max_memory = kwargs.get("max_memory", None)
            or (device_map_planner_kwargs or {}).get("max_memory", None),
            dtype = dtype,
            revision = inkling2_revision,
        )
        device_map = inkling2_default_load_device_map(device_map)
        old_model_name = model_name
        fp8_mode = None
        adapter_base_revision = None
        fp8_kept_for_int8 = False
        if not use_exact_model_name:
            new_model_name = get_model_name(
                model_name,
                load_in_4bit = load_in_4bit,
                load_in_fp8 = load_in_fp8,
                local_files_only = kwargs.get("local_files_only", False),
                cache_dir = kwargs.get("cache_dir", None),
                quantization_config = None
                if fast_inference
                else kwargs.get("quantization_config", None),
                revision = revision,
            )
        else:
            new_model_name = model_name
        if (
            load_in_fp8 != False
            and fast_inference
            and _fp8_checkpoint_is_prequantized(model_name, revision, token, trust_remote_code)
        ):
            if _first_fp8_notice_of_this_load(model_name):
                print(
                    f"Unsloth: `{model_name}` is already an FP8 checkpoint, so `load_in_fp8` loads it as it is."
                )
            load_in_fp8 = False
        # Unmapped names come back unchanged, not None; conflicting flags are left to the precision check below.
        if (
            load_in_fp8 != False
            and not _precision_flags_conflict(
                load_in_4bit, load_in_8bit, load_in_16bit, load_in_fp8
            )
            and _fp8_needs_offline_quantize(new_model_name, old_model_name, fast_inference)
            and not _fp8_load_as_is(model_name, revision, token, trust_remote_code)
        ):
            fp8_mode = _get_fp8_mode_and_check_settings(
                load_in_fp8,
                fast_inference,
                full_finetuning,
                load_in_4bit,
                load_in_8bit,
                load_in_16bit,
            )
            # Still the caller's repo here, so their ref is the one to quantize from.
            model_name = _offline_quantize_to_fp8(
                model_name,
                fp8_mode,
                text_only = text_only,
                revision = revision,
                token = token,
                trust_remote_code = trust_remote_code,
            )
        elif not use_exact_model_name:
            assert new_model_name is not None
            if (
                not load_in_4bit
                and not load_in_8bit
                and not load_in_16bit
                and load_in_fp8 == False
                and kwargs.get("quantization_config", None) is None
                and _keep_fp8_checkpoint_for_int8(
                    old_model_name,
                    new_model_name,
                    revision = revision,
                    token = token,
                    trust_remote_code = trust_remote_code,
                    qat_scheme = qat_scheme,
                    fast_inference = fast_inference,
                    full_finetuning = full_finetuning,
                    fp8_lora = fp8_lora,
                    dtype = dtype,
                    device_map = device_map,
                    cache_dir = kwargs.get("cache_dir", None),
                    local_files_only = kwargs.get("local_files_only", False),
                )
            ):
                print(
                    f"Unsloth: keeping the FP8 checkpoint `{old_model_name}` instead of its 16-bit copy "
                    f"`{new_model_name}`: the int8 LoRA base converts it layer by layer."
                )
                new_model_name = old_model_name
                fp8_kept_for_int8 = True
            warn_fp8_checkpoint_remapped(old_model_name, new_model_name, load_in_fp8)
            model_name = new_model_name
            # If the mapper resolved to a pre-quantized FP8 model, disable on-the-fly quantization to avoid quantizing twice.
            if load_in_fp8 != False and new_model_name != old_model_name:
                load_in_fp8 = False
        # Only this block honours use_exact_model_name; the transforms below do not.
        mapper_moved_name = model_name != old_model_name

        # Pre-quantized models allowed? AMD Instinct GPUs need blocksize = 128 on bitsandbytes < 0.49.2, and our pre-quants use 64.
        if not ALLOW_PREQUANTIZED_MODELS and model_name.lower().endswith(
            ("-unsloth-bnb-4bit", "-bnb-4bit")
        ):
            model_name = _strip_unsloth_bnb_4bit_suffix(model_name)
            model_name = _prefer_legacy_lowercase_cache(
                model_name, kwargs.get("local_files_only", False), kwargs.get("cache_dir", None)
            )
        # Report the loader decision before fetching this repo, including adapter bases.
        if on_model_resolved is not None:
            on_model_resolved(model_name)
        # '-bf16' hub repos load bf16; a local dir keeps the requested quant unless 16bit is set. Say so: dropping the flags silently resurfaces as an OOM that never mentions quantization.
        if bf16_repo_loads_16bit(model_name, load_in_16bit):
            # A user quantization_config stays in **kwargs and still quantizes. load_in_4bit defaults to True, so a set flag is no proof of a request; an explicit load_in_16bit is.
            if (
                not load_in_16bit
                and (load_in_4bit or load_in_8bit or load_in_fp8 != False)
                and kwargs.get("quantization_config", None) is None
            ):
                print(
                    f"Unsloth: `{model_name}` is a 16bit (-bf16) checkpoint, so "
                    f"4bit/8bit/fp8 loading is disabled and the model will "
                    f"load in 16bit, which needs far more VRAM. Unsloth loads "
                    f"4bit by default. To train in 4bit, point at a 4bit repo or "
                    f"pass quantization_config = BitsAndBytesConfig(load_in_4bit = True, "
                    f"bnb_4bit_use_double_quant = True, bnb_4bit_quant_type = 'nf4', "
                    f"bnb_4bit_compute_dtype = torch.bfloat16), which quantizes this "
                    f"checkpoint while it loads."
                )
            load_in_4bit = False
            load_in_8bit = False
            load_in_fp8 = False
            load_in_16bit = True

        modelscope_repo_id = modelscope_dir = None
        if USE_MODELSCOPE and not os.path.exists(model_name):
            from modelscope import snapshot_download
            modelscope_repo_id = model_name
            model_name = modelscope_dir = snapshot_download(model_name)

        # Gate before the probe below, or a pinned 4bit load fails against the mirror.
        base_revision = _revision_for_resolved_repo(
            revision, model_name, old_model_name, mapper_moved_name
        )
        # The PeftConfig probe reads the adapter repo, which peft loads in-process, so it keeps the ref even when vLLM takes the base model's away just after.
        adapter_revision = base_revision
        # vLLM fetches the default branch, so the pin is dead for the weights. Drop it here, not at dispatch: model_types, auto_model and the text-only decision all come off the config probed below, so a ref the weights are not at dispatches the wrong model.
        if base_revision is not None and fast_inference and is_vLLM_available():
            logger.warning_once(
                f"Unsloth: Ignoring revision = `{base_revision}` since vLLM loads weights "
                "from the default branch. Use `fast_inference = False` to load a pinned revision."
            )
            base_revision = None

        from huggingface_hub.utils import (
            disable_progress_bars,
            enable_progress_bars,
            are_progress_bars_disabled,
        )

        was_disabled = are_progress_bars_disabled()
        disable_progress_bars()

        autoconfig_error = None
        peft_error = None
        autoconfig_exc = None
        peft_exc = None
        model_config = None
        peft_config = None
        # @_offline_aware_load already forced offline when needed; nested calls inherit it.
        local_files_only = kwargs.get("local_files_only", False)

        # Text-diffusion slow-path dispatch, factored so the normal route and the legacy-config fallback share one call site.
        def _dispatch_diffusion():
            # FastDiffusionModel skips its check for a ModelScope download (a local folder).
            if modelscope_repo_id is not None:
                _refuse_network_share_raw_adapter_base(modelscope_repo_id, modelscope_dir)
            if fp8_lora is not None:
                raise NotImplementedError(
                    f"Unsloth: float8_training = {fp8_lora!r} (fp8 LoRA) is not supported for text-diffusion "
                    "models yet. Instead: drop float8_training for LoRA, or float8_training with "
                    "full_finetuning = True."
                )
            model, tokenizer = FastDiffusionModel.from_pretrained(
                model_name = model_name,
                max_seq_length = max_seq_length,
                dtype = dtype,
                load_in_4bit = load_in_4bit,
                load_in_8bit = load_in_8bit,
                load_in_16bit = load_in_16bit,
                full_finetuning = full_finetuning,
                token = token,
                device_map = device_map,
                device_map_planner_kwargs = device_map_planner_kwargs,
                trust_remote_code = trust_remote_code,
                revision = base_revision,
                **({"config": user_config} if user_config is not None else {}),
                **kwargs,
            )
            if float8_training is not None:
                converted = convert_model_to_float8_training(model, float8_training)
                print(
                    f"Unsloth: {'int8' if float8_training == INT8_TRAINING_RECIPE else 'float8'} training on "
                    f"{len(converted)} Linear layers."
                )
            if qat_scheme is not None:
                print("Unsloth: Applying QAT to mitigate quantization degradation")
                model = FastModel._prepare_for_qat(model, qat_scheme)
            # Returns before the FORCE_FLOAT32 scan and no diffusion type is on that list, so False. Stamped, not left unset, or the trainer reads whatever an earlier load wrote.
            model = _mark_forced_float32(model, False)
            model = _mark_full_finetuning(model, full_finetuning)
            # This early return skips the re-enable at the end of from_pretrained.
            if not was_disabled:
                enable_progress_bars()
            return _mark_requested_float32(model, user_float32), tokenizer

        try:
            model_config = user_config
            if model_config is None:
                model_config = _memo_config_probe(
                    AutoConfig.from_pretrained,
                    model_name,
                    token = token,
                    revision = base_revision,
                    trust_remote_code = trust_remote_code,
                    local_files_only = local_files_only,
                )
            is_model = True
        except ImportError:
            raise
        except Exception as error:
            autoconfig_error = str(error)
            autoconfig_exc = error
            # Legacy text-diffusion configs use model_type "diffusion_gemma", which current transformers does not register (it ships "diffusion_gemma4"), so AutoConfig raises before dispatch. Route straight to the diffusion slow path, whose loader aliases the legacy type.
            if "diffusion_gemma" in autoconfig_error and is_diffusion_model_type("diffusion_gemma"):
                return _dispatch_diffusion()
            if "architecture" in autoconfig_error:
                _raise_if_transformers_too_old(autoconfig_error)
                raise ValueError(
                    f"`{model_name}` is not supported yet in `transformers=={transformers_version}`.\n"
                    f"Please update transformers via `pip install --upgrade transformers` and try again."
                )
            is_model = False
        try:
            _missing = _cached_missing_adapter_error(
                model_name,
                model_config if user_config is None and adapter_revision is base_revision else None,
                adapter_revision,
                token,
                local_files_only,
            )
            if _missing is not None:
                raise _missing
            peft_config = _memo_config_probe(
                PeftConfig.from_pretrained,
                model_name,
                token = token,
                revision = adapter_revision,
                trust_remote_code = trust_remote_code,
                local_files_only = local_files_only,
            )
            is_peft = True
        except ImportError:
            raise
        except Exception as error:
            peft_error = str(error)
            peft_exc = error
            if "architecture" in peft_error:
                raise ValueError(
                    f"`{model_name}` is not supported yet in `transformers=={transformers_version}`.\n"
                    f"Please update transformers via `pip install --upgrade transformers` and try again."
                )
            is_peft = False
        both_exist = (is_model and is_peft) and not SUPPORTS_LLAMA32
        if both_exist:
            raise RuntimeError(
                "Unsloth: Your repo has a LoRA adapter and a base model.\n"
                "You have 2 files `config.json` and `adapter_config.json`.\n"
                "We must only allow one config file.\n"
                "Please separate the LoRA and base models to 2 repos."
            )
        if not is_model and not is_peft:
            error = autoconfig_error if autoconfig_error is not None else peft_error
            if "rope_scaling" in error.lower() and not SUPPORTS_LLAMA31:
                raise ImportError(
                    f"Unsloth: Your transformers version of {transformers_version} does not support new RoPE scaling methods.\n"
                    f"This includes Llama 3.1. The minimum required version is 4.43.2\n"
                    f'Try `pip install --upgrade "transformers>=4.43.2"`\n'
                    f"to obtain the latest transformers build, then restart this session."
                )
            if _is_mistral_format_checkpoint(model_name, token, base_revision, local_files_only):
                # Known architectures load via a translated view; others keep the error.
                _view = prepare_mistral_format_checkpoint(
                    model_name,
                    token,
                    base_revision,
                    local_files_only,
                    cache_dir = kwargs.get("cache_dir", None),
                )
                if _view is not None:
                    if not was_disabled:
                        enable_progress_bars()
                    raise MistralFormatRedirect(_view, model_name)
                raise RuntimeError(_mistral_format_error(model_name)) from autoconfig_exc
            combined_error = (
                "Unsloth: Failed to load model. Both AutoConfig and PeftConfig loading failed.\n\n"
                f"AutoConfig error: {autoconfig_error}\n\n"
                f"PeftConfig error: {peft_error}\n\n"
            )
            # Chain an offline-related cause if either probe had one, so @_offline_aware_load still retries from cache.
            _cause = next(
                (
                    e
                    for e in (autoconfig_exc, peft_exc)
                    if e is not None and _is_offline_related_error(e)
                ),
                autoconfig_exc or peft_exc,
            )
            raise RuntimeError(combined_error) from _cause

        if peft_config is not None:
            # A ModelScope adapter is a downloaded folder by now: check it under its repo id.
            _refuse_network_share_adapter_base(modelscope_repo_id or model_name, peft_config)
            adapter_fp8_source = _adapter_fp8_source(
                model_name,
                peft_config,
                load_in_fp8,
                token = token,
                revision = revision,
                cache_dir = kwargs.get("cache_dir"),
                local_files_only = local_files_only,
            )
        else:
            _refuse_network_share_raw_adapter_base(
                modelscope_repo_id or model_name,
                local_dir = modelscope_dir,
                token = token,
                revision = _resolved_revision(model_name, base_revision, token, local_files_only),
                local_files_only = local_files_only,
                cache_dir = kwargs.get("cache_dir"),
            )
        adapter_commit = revision
        # A name that was mapped, or a ModelScope folder, is not the repo the adapter's files come from.
        if peft_config is not None and model_name == old_model_name:
            adapter_commit = adapter_revision = _probed_adapter_commit(
                old_model_name, revision, token, local_files_only, kwargs.get("cache_dir")
            )
        _model_type_config = peft_config if peft_config is not None else model_config
        if peft_config is not None and isinstance(token, str) and token:
            _model_type_config = _memo_config_probe(
                AutoConfig.from_pretrained,
                peft_config.base_model_name_or_path,
                token = token,
                trust_remote_code = trust_remote_code,
                local_files_only = local_files_only,
                cache_dir = kwargs.get("cache_dir"),
            )
        model_types = get_transformers_model_type(
            _model_type_config,
            trust_remote_code = trust_remote_code,
        )
        model_types_all = ",".join(model_types) + ","
        if getattr(_model_type_config, "model_type", None) == "glm5_next_text" or (
            peft_config is not None and "glm5_next" in model_types
        ):
            # transformers has no causal LM class for a text-only merged GLM-5.3-Flash GGUF save.
            from .gguf_packed_archs import glm5_next_causal_lm
            glm5_next_causal_lm()
        elif "muse_glimmer_text" in model_types or "muse_glimmer" in model_types:
            # Neither for Muse Glimmer: GGUF saves and text_only = True need this one.
            from .muse_glimmer import muse_glimmer_causal_lm
            muse_glimmer_causal_lm()
        _maybe_advise_fla_install(model_types)
        _raise_if_modeling_ignores_config(model_config, model_types)
        _vllm_unsupported = _vllm_unsupported_model_types(model_types) if fast_inference else []
        if fast_inference and _vllm_unsupported:
            # Without this, vLLM loads the whole model first and weight sharing then crashes (unslothai/unsloth#4541).
            print(
                f"Unsloth: fast_inference (vLLM) does not support {_vllm_unsupported[0]} yet - will switch to Unsloth inference!"
            )
            fast_inference = False
            _drop_vllm_engine_kwargs(kwargs)
        _vllm_old_gpu = _vllm_needs_newer_gpu(model_types) if fast_inference else None
        if _vllm_old_gpu is not None:
            print(
                f"Unsloth: fast_inference (vLLM) cannot run {_vllm_old_gpu} on GPUs older than compute capability 8.0 "
                "(such as T4) - will switch to Unsloth inference!"
            )
            fast_inference = False
            _drop_vllm_engine_kwargs(kwargs)
        # After the last per-card gate: under torchrun every rank takes the same vLLM-or-HF path.
        fast_inference = _agree_fast_inference_across_ranks(
            fast_inference_requested, fast_inference, kwargs
        )

        # Text-diffusion models (DiffusionGemma) take a transformers-only slow path: a custom block-diffusion generate over a novel backbone, so Unsloth's autoregressive kernel/compile patching is skipped and the unmodified HF model is loaded, keeping 4bit/8bit and PEFT LoRA.
        # Remote-code checkpoints can report their backbone's type (Nemotron-Labs-Diffusion says "nemotron"), so also match the raw config.
        diffusion_config = model_config
        if diffusion_config is None and peft_config is not None:
            try:
                diffusion_config = _memo_config_probe(
                    AutoConfig.from_pretrained,
                    peft_config.base_model_name_or_path,
                    token = token,
                    trust_remote_code = trust_remote_code,
                    local_files_only = local_files_only,
                )
            except Exception:
                diffusion_config = None
        if (
            is_diffusion_model_type(model_types)
            or resolve_diffusion_profile(diffusion_config) is not None
        ):
            return _dispatch_diffusion()

        lowered_model_name = model_name.lower()
        # Build UNSLOTH_MODEL_NAME fresh from THIS load's types and flags: prepending the inherited value would let a stale "_load_in_4bit_" push gpt-oss onto the BnB router patch on a later 16bit load, and the raw model name is excluded so a path containing a sentinel is not misread. Encode the EFFECTIVE bnb state, since a non-bnb checkpoint has load_in_4bit disabled later by check_and_disable and the requested flag would route a native MXFP4 gpt-oss onto the BnB router patch. Early best-effort; sync_unsloth_model_name_bnb_flags is authoritative.
        try:
            from unsloth_zoo.utils import get_quant_type
            _bnb_compatible_quant = get_quant_type(model_config) in (None, "bitsandbytes")
        except Exception:
            _bnb_compatible_quant = True
        string = model_types_all
        # zoo's bnb split-expert classes load random experts on a fused gpt-oss checkpoint.
        _gpt_oss_bnb_4bit = (
            (load_in_4bit and _bnb_compatible_quant)
            or quantization_config_is_bnb_4bit(getattr(model_config, "quantization_config", None))
            or quantization_config_is_bnb_4bit(quantization_config)
        )
        _gpt_oss_fused = False
        if "gpt_oss" in model_types_all:
            try:
                _gpt_oss_fused = bool(
                    gpt_oss_checkpoint_has_fused_experts(
                        model_config,
                        model_name,
                        token = token,
                        revision = base_revision,
                        subfolder = kwargs.get("subfolder"),
                        cache_dir = kwargs.get("cache_dir"),
                        local_files_only = local_files_only,
                        variant = kwargs.get("variant"),
                        use_safetensors = kwargs.get("use_safetensors"),
                    )
                )
            except GptOssUnknownExpertLayoutError:
                # Only fatal where the layout decides the expert classes or the float16 refusal.
                if (load_in_4bit and _bnb_compatible_quant) or (
                    _gpt_oss_bnb_4bit
                    and (
                        dtype == torch.float16 or (not SUPPORTS_BFLOAT16 and dtype == torch.float32)
                    )
                ):
                    raise
        if _gpt_oss_fused and _gpt_oss_bnb_4bit:
            refuse_gpt_oss_fused_4bit_float16(dtype, SUPPORTS_BFLOAT16)
        if load_in_4bit and _bnb_compatible_quant and not _gpt_oss_fused:
            string += "_load_in_4bit_"
        elif load_in_4bit and _bnb_compatible_quant:
            print(
                "Unsloth: this gpt-oss checkpoint stores fused experts, so it loads with its own "
                "fused expert layout. A pre-quantized checkpoint such as "
                "unsloth/gpt-oss-20b-unsloth-bnb-4bit loads faster and uses less memory."
            )
        if load_in_8bit and _bnb_compatible_quant:
            string += "_load_in_8bit_"
        if load_in_16bit:
            string += "_load_in_16bit_"
        if load_in_fp8:
            string += "load_in_fp8"
        # Restored if the int8 refusal below fires, so a refused load leaves no family state behind.
        _refusal_env = {
            name: os.environ.get(name)
            for name in (
                "UNSLOTH_MODEL_NAME",
                "UNSLOTH_DISABLE_STATIC_GENERATION",
                "UNSLOTH_FORCE_CUSTOM_DTYPE",
                "UNSLOTH_FORCE_FLOAT32",
            )
        }
        os.environ["UNSLOTH_MODEL_NAME"] = string

        LATEST = "\nPlease use transformers via `pip install --no-deps git+https://github.com/huggingface/transformers.git`"
        NIGHTLY = (
            '\nPlease use nightly transformers via pip install --upgrade "transformers>=4.49.0"`'
        )
        if "pixtral" in model_types_all and transformers_version < Version("4.49.0"):
            raise RuntimeError("Unsloth: Pixtral only works on transformers >= 4.49.0." + LATEST)
        elif "qwen2_5" in model_types_all and transformers_version < Version("4.49.0"):
            raise RuntimeError("Unsloth: Qwen 2.5 only works on transformers >= 4.49.0." + LATEST)
        # Gemma 4 must come before Gemma 3N, and Gemma 3N before Gemma 3.
        elif "gemma4" in model_types_all:
            if not SUPPORTS_GEMMA4:
                raise RuntimeError("Unsloth: Gemma 4 requires transformers >= 5.5.0" + LATEST)
            os.environ["UNSLOTH_DISABLE_STATIC_GENERATION"] = "1"
            os.environ["UNSLOTH_HIGH_PRECISION_LAYERNORM"] = "1"
        elif "gemma3n" in model_types_all:
            if transformers_version < Version("4.53.0"):
                raise RuntimeError(
                    "Unsloth: Gemma 3N only works on transformers >= 4.53.0" + LATEST
                )
            os.environ["UNSLOTH_DISABLE_STATIC_GENERATION"] = "1"
            register_custom_dtype(
                "float16;torch.float16;torch.float16;"
                "if name.endswith('norm'): "
                "module._pre_set_compute_dtype = torch.float32\n"
                ";"
                "from unsloth_zoo.temporary_patches.gemma3n import patch_Gemma3nConv_Embed_forwards; patch_Gemma3nConv_Embed_forwards()"
            )
            # Set norms to float32 since they get upcasted anyway (gemma-3, gemma-3n); Granite-4 rms norms are stored as 16 bit and are upcast too.
            os.environ["UNSLOTH_HIGH_PRECISION_LAYERNORM"] = "1"
        elif "gemma3" in model_types_all:
            if transformers_version < Version("4.50.0.dev0"):
                raise RuntimeError(
                    "Unsloth: Gemma 3 only works on transformers >= 4.50.0." + NIGHTLY
                )
            os.environ["UNSLOTH_HIGH_PRECISION_LAYERNORM"] = "1"
            # ROCm/HIP: the Gemma3 compiled forward gives NaN on RDNA GPUs (gfx1100-gfx1151), so disable torch.compile for the model forward; loss compilation is fine (#3385).
            from unsloth.kernels.utils import is_rdna

            if is_rdna():
                _set_partial_compile_disable()
        elif "cohere2" in model_types_all and transformers_version < Version("4.50.0.dev0"):
            raise RuntimeError(
                "Unsloth: Cohere's Command model only works on transformers >= 4.50.0." + NIGHTLY
            )
        elif "deepseek_v41," in model_types_all or "deepseek_v41_text," in model_types_all:
            # Non-reentrant checkpointing needs prepare_compiled_checkpoint (newer unsloth_zoo); else keep compile off.
            try:
                from unsloth_zoo.temporary_patches.deepseek_v41 import prepare_compiled_checkpoint
            except ImportError:
                prepare_compiled_checkpoint = None
            if (
                prepare_compiled_checkpoint is None
                or not prepare_compiled_checkpoint()
                or _dsv41_gguf_trains_eager(_gguf_packed)
            ):
                _set_partial_compile_disable()
        elif "nemochonk," in model_types_all:
            # Block compile recompiled 666 times in 26 steps (3.4 s per step, not 0.5); fused_steps.py fuses instead.
            _set_partial_compile_disable()
        elif "csm" in model_types_all:
            _set_partial_compile_disable()  # Inference is too slow
            os.environ["UNSLOTH_DISABLE_STATIC_GENERATION"] = "1"  # Sesame fails
            # Set the down projection compute dtype to float32 for float16 machines, and norms to float32 since they get upcasted anyway.
            register_custom_dtype(
                "all;torch.float32;torch.float16;"
                "if name.endswith(('_proj', 'fc1', 'fc2', 'codebook', 'head')): module.to(torch.float16)"
                ";"
            )
        elif "granitemoehybrid" in model_types_all:
            # Granite-4 rms norms are stored as 16 bit, but norms are upcast to float32 anyway.
            os.environ["UNSLOTH_HIGH_PRECISION_LAYERNORM"] = "1"
            os.environ["UNSLOTH_DISABLE_STATIC_GENERATION"] = "1"
        elif "olmo2" in model_types_all and transformers_version < Version("4.50.0.dev0"):
            raise RuntimeError("Unsloth: OLMo-2 only works on transformers >= 4.50.0." + NIGHTLY)
        elif "olmo3" in model_types_all and transformers_version < Version("4.57.0.dev0"):
            raise RuntimeError("Unsloth: OLMo-3 only works on transformers >= 4.57.0." + LATEST)
        elif "falcon_h1" in model_types_all:
            # Falcon must use float32 Triton (TRITON_F32_DEFAULT = 'ieee') since Mamba kernels error on lower precision.
            register_custom_dtype(
                "float16;torch.float32;torch.float16;"
                "if name.endswith(('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj', 'head')): module.to(torch.float16)"
                ";"
                "os.environ['TRITON_F32_DEFAULT'] = 'ieee'"
            )
        elif "nemotron_h" in model_types_all:
            # NemotronH (hybrid Mamba-2 + Transformer) uses the same Mamba kernels as Falcon-H1, which need float32 Triton precision.
            register_custom_dtype(
                "float16;torch.float32;torch.float16;"
                "if name.endswith(('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj', 'head')): module.to(torch.float16)"
                ";"
                "os.environ['TRITON_F32_DEFAULT'] = 'ieee'"
            )
        elif "gpt_oss" in model_types_all:
            os.environ["UNSLOTH_DISABLE_STATIC_GENERATION"] = "1"
            # Use the EFFECTIVE bnb state, not the raw flag: a native MXFP4 checkpoint loaded with the default load_in_4bit=True has bnb disabled later, so the raw flag picks the wrong dtype path.
            if not (load_in_4bit and _bnb_compatible_quant) and transformers_version < Version(
                "5.0.0"
            ):
                # Only upcast MoE biases for MXFP4, not BnB, nor experts transformers 4.x dequantized (dense forward).
                register_custom_dtype(
                    "all;None;None;"
                    "x = 'gate_up_proj_bias'\n"
                    "dense = type(getattr(module, 'gate_up_proj', None)) is torch.nn.Parameter and module.gate_up_proj.is_floating_point()\n"
                    "if hasattr(module, x) and not dense: "
                    "setattr(module, x, torch.nn.Parameter(getattr(module, x).to(torch.float32)) if isinstance(getattr(module, x), torch.nn.Parameter) else getattr(module, x).to(torch.float32))\n"
                    ""
                    "x = 'down_proj_bias'\n"
                    "if hasattr(module, x) and not dense: "
                    "setattr(module, x, torch.nn.Parameter(getattr(module, x).to(torch.float32)) if isinstance(getattr(module, x), torch.nn.Parameter) else getattr(module, x).to(torch.float32))\n"
                    ""
                    ";"
                )
            elif not (load_in_4bit and _bnb_compatible_quant):
                # Only upcast MoE biases for MXFP4, not BnB. In place: a bias expert parallel loading already cut to
                # this rank keeps its Parameter and the cut's mark (a new Parameter would leave the block unshardable).
                register_custom_dtype(
                    "all;None;None;"
                    "x = 'gate_up_proj_bias'\n"
                    "if hasattr(module, x) and isinstance(getattr(module, x), torch.nn.Parameter): "
                    "getattr(module, x).data = getattr(module, x).data.to(torch.float32)\n"
                    "elif hasattr(module, x): "
                    "setattr(module, x, getattr(module, x).to(torch.float32))\n"
                    ""
                    "x = 'down_proj_bias'\n"
                    "if hasattr(module, x) and isinstance(getattr(module, x), torch.nn.Parameter): "
                    "getattr(module, x).data = getattr(module, x).data.to(torch.float32)\n"
                    "elif hasattr(module, x): "
                    "setattr(module, x, getattr(module, x).to(torch.float32))\n"
                    ""
                    ";"
                )
            else:
                register_custom_dtype(
                    "torch.float16;torch.bfloat16;torch.float16;"
                    "if ('down_projs' in name) and hasattr(module, 'weight') and "
                    "not module.weight.is_meta and "  # another expert parallel rank's expert
                    "torch.amax(dequantize_module_weight(module)) >= 0:"
                    "module._pre_set_compute_dtype = torch.float32\n"
                    ""
                    "if ('mlp.router' in name) and hasattr(module, 'weight'):"
                    "module._pre_set_compute_dtype = torch.float32\n"
                    ";"
                )
            os.environ["UNSLOTH_HIGH_PRECISION_LAYERNORM"] = "1"
        elif "inkling2" in model_types_all:
            from .inkling2 import raise_if_inkling2_parallel_unsupported
            raise_if_inkling2_parallel_unsupported(model_config, model_types)
            # Inkling 2 (Mini and Small): compiled, every new sequence length recompiles the layers (A100, Mini QLoRA at
            # 1024 tokens: 85-840 s per step, eager 4.4 s), and the compiled block attention residual has wrong grads.
            _set_partial_compile_disable()
        else:
            for check_model_name in DISABLE_COMPILE_MODEL_NAMES:
                if check_model_name in lowered_model_name:
                    _set_partial_compile_disable()
                    os.environ["UNSLOTH_DISABLE_STATIC_GENERATION"] = "1"
                    if transformers_version < Version("4.50.0.dev0"):
                        raise RuntimeError(
                            f"Unsloth: {check_model_name} only works on transformers >= 4.50.0."
                            + NIGHTLY
                        )
                    break
        # transformers 4.x T5: the fullgraph-compiled layer inlines a compiler-disabled T5Attention (dynamo Unsupported).
        if (
            transformers_version < Version("5.0.0")
            and getattr(model_config, "model_type", None) in ("t5", "mt5", "umt5")
            and _is_text_seq2seq_config(model_config)
        ):
            _set_partial_compile_disable()

        if auto_model is not None:
            # All other models need to disable static cache.
            os.environ["UNSLOTH_DISABLE_STATIC_GENERATION"] = "1"

        if SUPPORTS_LLAMA32 and is_model and is_peft:
            if os.path.isdir(model_name):
                exist_adapter_config = os.path.exists(
                    os.path.join(model_name, "adapter_config.json")
                )
                exist_config = os.path.exists(os.path.join(model_name, "config.json"))
                both_exist = exist_adapter_config and exist_config
            else:
                # Both AutoConfig and PeftConfig loaded from this remote repo, so config.json and adapter_config.json both exist and no extra HfFileSystem call is needed.
                both_exist = True

        if is_peft:
            model_name = peft_config.base_model_name_or_path
            if not use_exact_model_name:
                model_name = get_model_name(
                    model_name,
                    load_in_4bit,
                    load_in_fp8 = load_in_fp8,
                    local_files_only = kwargs.get("local_files_only", False),
                    cache_dir = kwargs.get("cache_dir", None),
                    quantization_config = None
                    if fast_inference
                    else kwargs.get("quantization_config", None),
                )
            model_name, fp8_mode = _adapter_base_in_fp8(
                peft_config.base_model_name_or_path,
                model_name,
                adapter_fp8_source,
                load_in_fp8,
                fast_inference,
                full_finetuning,
                load_in_4bit,
                load_in_8bit,
                load_in_16bit,
                text_only = text_only,
                token = token,
                trust_remote_code = trust_remote_code,
            )
            # Pre-quantized models allowed? AMD Instinct GPUs need blocksize = 128 on bitsandbytes < 0.49.2, and our pre-quants use 64.
            if not ALLOW_PREQUANTIZED_MODELS and model_name.lower().endswith(
                ("-unsloth-bnb-4bit", "-bnb-4bit")
            ):
                model_name = _strip_unsloth_bnb_4bit_suffix(model_name)
                model_name = _prefer_legacy_lowercase_cache(
                    model_name, kwargs.get("local_files_only", False), kwargs.get("cache_dir", None)
                )
            # Report the loader decision before fetching this repo, including adapter bases.
            if on_model_resolved is not None:
                on_model_resolved(model_name)
            # '-bf16' hub repos load bf16; a local dir keeps the requested quant unless 16bit is set. Say so: dropping the flags silently resurfaces as an OOM that never mentions quantization.
            if bf16_repo_loads_16bit(model_name, load_in_16bit):
                # A user quantization_config stays in **kwargs and still quantizes. load_in_4bit defaults to True, so a set flag is no proof of a request; an explicit load_in_16bit is.
                if (
                    not load_in_16bit
                    and (load_in_4bit or load_in_8bit or load_in_fp8 != False)
                    and kwargs.get("quantization_config", None) is None
                ):
                    print(
                        f"Unsloth: `{model_name}` is a 16bit (-bf16) checkpoint, so "
                        f"4bit/8bit/fp8 loading is disabled and the model will "
                        f"load in 16bit, which needs far more VRAM. Unsloth loads "
                        f"4bit by default. To train in 4bit, point at a 4bit repo or "
                        f"pass quantization_config = BitsAndBytesConfig(load_in_4bit = True, "
                        f"bnb_4bit_use_double_quant = True, bnb_4bit_quant_type = 'nf4', "
                        f"bnb_4bit_compute_dtype = torch.bfloat16), which quantizes this "
                        f"checkpoint while it loads."
                    )
                load_in_4bit = False
                load_in_8bit = False
                load_in_fp8 = False
                load_in_16bit = True
            # The adapter names its base by repo id, so fetch that from ModelScope too.
            if USE_MODELSCOPE and not os.path.exists(model_name):
                _snapshot = _modelscope_snapshot_or_none(model_name)
                if _snapshot is not None:
                    modelscope_repo_id, model_name = model_name, _snapshot
                    modelscope_dir = _snapshot
            adapter_base_revision = _adapter_base_revision(
                adapter_fp8_source,
                fp8_mode,
                model_name,
                peft_config.base_model_name_or_path,
                use_exact_model_name,
                fast_inference and is_vLLM_available(),
            )
            # After the -bf16 rule: the view path no longer carries the source's suffix.
            # Not the caller's revision, which names the adapter repo.
            _cache_dir = kwargs.get("cache_dir", None)
            if _adapter_base_is_mistral_format(
                model_name, token, adapter_base_revision, local_files_only, _cache_dir
            ):
                model_name = (
                    prepare_mistral_format_checkpoint(
                        model_name,
                        token,
                        adapter_base_revision,
                        local_files_only,
                        cache_dir = _cache_dir,
                    )
                    or model_name
                )

            if user_config is not None:
                model_config = user_config
            else:
                model_config = _memo_config_probe(
                    AutoConfig.from_pretrained,
                    model_name,
                    token = token,
                    trust_remote_code = trust_remote_code,
                    local_files_only = local_files_only,
                    **(
                        {"revision": adapter_base_revision}
                        if adapter_base_revision is not None
                        else {}
                    ),
                )
            _raise_if_modeling_ignores_config(model_config, model_types)

        if not was_disabled:
            enable_progress_bars()
        # A view, or an adapter trained on one, still names Mistral's tensors.
        if is_mistral_format_view(model_name) and not mistral_format_conversions_active():
            raise MistralFormatRedirect(None, model_name)

        do_logging = os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1"
        if do_logging:
            redirector = contextlib.nullcontext()
        else:
            redirector = contextlib.redirect_stdout(open(os.devnull, "w", encoding = "utf-8"))

        model_types = ["siglip"] + model_types
        os.environ["UNSLOTH_FORCE_FLOAT32"] = "0"
        do_forced_float32 = False
        for model_type_arch in model_types:
            if model_type_arch != "siglip":
                break
        for disable_name in FORCE_FLOAT32:
            # Add a comma to model_types_all so an exact match at the end still matches.
            if (
                (
                    disable_name.lower()
                    == model_type_arch.lower().replace("-", "").replace("_", "")
                    or disable_name.lower() in model_types_all
                )
                and (
                    # An explicit bf16 load kept on XPU stays bf16, not the fp16 + float32 path.
                    dtype == torch.float16 or (not SUPPORTS_BFLOAT16 and dtype != torch.bfloat16)
                )
                and not (
                    # An explicit float32 16-bit load stays float32 without bf16 (else bf16-loaded fp16 weights).
                    user_float32
                    and not (load_in_4bit or load_in_8bit or quantization_config is not None)
                )
            ):
                os.environ["UNSLOTH_FORCE_FLOAT32"] = "1"
                do_forced_float32 = True
                dtype = torch.bfloat16  # Change to bfloat16 loading
                break
        try:
            refuse_int8_training_in_float32(
                float8_training,
                supports_bfloat16 = SUPPORTS_BFLOAT16,
                forced_float32 = do_forced_float32,
                model_type = model_type_arch,
            )
        except ValueError:
            for name, value in _refusal_env.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            raise
        # A bf16 load of this family would otherwise drop to fp16 when vLLM refuses bf16 (forced float32 is caught in FastBaseModel).
        if (
            not do_forced_float32
            and fast_inference
            and DEVICE_TYPE == "xpu"
            and (dtype == torch.bfloat16 or (dtype is None and SUPPORTS_BFLOAT16))
            and any(
                name.lower() == model_type_arch.lower().replace("-", "").replace("_", "")
                or name.lower() in model_types_all
                for name in FORCE_FLOAT32
            )
            and is_vLLM_available()
            and xpu_vllm_refuses_bf16()
        ):
            raise RuntimeError(
                "Unsloth: vLLM does not accept bfloat16 on this Intel GPU, and this model cannot "
                "run in float16. Load it with fast_inference = False."
            )
        use_gradient_checkpointing = apply_unsloth_gradient_checkpointing(
            use_gradient_checkpointing, max_seq_length, dtype
        )
        with stock_transformers_family(model_types), redirector:
            patch_loss_functions(torch_compile = False)
            model_types, supports_sdpa = unsloth_compile_transformers(
                dtype = dtype,
                model_name = model_name,
                model_types = model_types,
                token = token,
                sdpa_dynamic_mask = True,
                sdpa_bool_masks = True,
                sdpa_gqa_replace = True,
                sdpa_dynamic_compile = True,
                compile_attention = True,
                # Encoder-decoders on transformers 4.x build the decoder's causal mask in _update_causal_mask; stubbing it makes the decoder bidirectional under eager attention (T5).
                disable_causal_masks = not _is_text_seq2seq_config(model_config),
                compile_torch_modules = True,
                compile_custom_modules = True,
                compile_function_calls = True,
                fuse_lm_head = True,
                gradient_checkpointing = True,
                manual_replacements = True,
                fast_lora_forwards = True,
                fast_residual_stream = False,
                accurate_accumulation = True,
                epilogue_fusion = True,
                max_autotune = False,
                shape_padding = True,
                cudagraphs = False,
                debug = False,
                fullgraph = fullgraph,
                import_from_cache = False,
                disable = False,
                return_logits = return_logits,
                # Only real remote code is untraceable; a native architecture keeps every optimization.
                trust_remote_code = trust_remote_code and _config_uses_remote_code(model_config),
                unsloth_force_compile = unsloth_force_compile,
            )
        for model_type in DISABLE_SDPA_MODEL_NAMES:
            if model_type in model_types_all:
                supports_sdpa = False
        auto_model = _compiled_auto_model(auto_model)

        # Keep the local checkpoint dir as tokenizer when self-sufficient; a VLM also needs local processor files, else fall back to the base repo so its cached processor loads.
        _ckpt_arch = getattr(model_config, "architectures", None) or []
        _ckpt_is_vlm = any(
            x.endswith("ForConditionalGeneration") for x in _ckpt_arch
        ) or _has_vision_config(model_config)
        # T5 / BART end in ForConditionalGeneration too but ship a tokenizer, not a processor.
        _ckpt_is_vlm = _ckpt_is_vlm and not _is_text_seq2seq_config(model_config)
        tokenizer_name = _resolve_checkpoint_tokenizer_name(
            old_model_name, kwargs, require_processor = _ckpt_is_vlm
        )

        _qwen3_asr_key_mapping = None
        # vLLM reads the package layout (thinker_config) itself, so fast_inference keeps the repo config.
        if user_config is None and not fast_inference:
            model_config, _qwen3_asr_key_mapping = _convert_qwen3_asr_package_config(model_config)
            if _qwen3_asr_key_mapping:
                _merge_key_mapping(kwargs, _qwen3_asr_key_mapping)
                print(
                    f"Unsloth: {old_model_name} uses the qwen-asr package layout; "
                    "converting it to transformers' Qwen3-ASR format while loading."
                )
        # Capture task intent before text_only can replace a parent VLM config with its nested text config.
        task_config_attrs = _get_user_task_config_attrs(user_config)
        for _cfg_key in ("num_labels", "id2label", "label2id", "problem_type"):
            _cfg_val = kwargs.get(_cfg_key, None)
            if _cfg_val is not None:
                task_config_attrs[_cfg_key] = _cfg_val
        _num_labels = task_config_attrs.get("num_labels", None)
        for _cfg_key, _cfg_val in task_config_attrs.items():
            set_task_config_attr(model_config, _cfg_key, _cfg_val)

        # Class probes below fetch remote modeling code exactly as the load will.
        _probe_hub_kwargs = dict(
            trust_remote_code = trust_remote_code,
            revision = base_revision if not is_peft else adapter_base_revision,
            code_revision = kwargs.get("code_revision", None),
            token = token,
            cache_dir = kwargs.get("cache_dir", None),
            local_files_only = local_files_only,
            force_download = kwargs.get("force_download", None),
            proxies = kwargs.get("proxies", None),
        )
        architectures = getattr(model_config, "architectures", None)
        if architectures is None:
            architectures = []
        is_vlm = any(x.endswith("ForConditionalGeneration") for x in architectures)
        is_vlm = is_vlm or _has_vision_config(model_config)
        if (
            is_peft
            and not text_only
            and auto_model is None
            and _is_forwardless_composition(model_config, **_probe_hub_kwargs)
        ):
            _adapter_keys = _adapter_weight_keys(
                old_model_name,
                token = token,
                revision = adapter_revision,
                local_files_only = local_files_only,
                cache_dir = kwargs.get("cache_dir"),
            )
            if _adapter_targets_text_core(
                peft_config, _adapter_keys, _composition_children(model_config)
            ):
                print(
                    "Unsloth: this adapter was trained on the thinker alone (`text_only = True`), "
                    "so its base is loaded the same way."
                )
                text_only = True
            elif not _adapter_keys and not isinstance(
                getattr(peft_config, "target_modules", None), str
            ):
                print(
                    "Unsloth: could not read this adapter's weight names, so the full model is "
                    "loaded. If it was trained with `text_only = True`, pass `text_only = True` here too."
                )
        load_text_only = text_only and auto_model is None
        text_only_decoder = False
        _text_key_mapping = None
        if load_text_only:
            if hasattr(model_config, "vision_config"):
                text_config = _get_text_only_config(model_config, old_model_name)
                # Skip the vision tower only for families with their own text decoder (Gemma 3); others would load random weights, so keep the full model.
                text_class = resolve_model_class(
                    AutoModelForCausalLM, text_config, **_probe_hub_kwargs
                )
                # Repo-code composites (Nemotron-Omni) keep a whole causal LM under one checkpoint prefix; load only it when every text weight is found there.
                family_decoder = text_class is not None and _is_family_text_decoder(
                    getattr(model_config, "model_type", ""),
                    getattr(text_config, "model_type", ""),
                )
                remote_text_only = None
                # InternVL: get_text_config() is the wrapper itself, so the family check always passes.
                if not family_decoder or type(text_config) is type(model_config):
                    remote_text_only = _get_remote_composite_text_only(
                        model_config,
                        model_name,
                        trust_remote_code = trust_remote_code,
                        token = token,
                        revision = base_revision if not is_peft else adapter_base_revision,
                        local_files_only = local_files_only,
                        fast_inference = fast_inference,
                        subfolder = kwargs.get("subfolder"),
                        device_map = device_map,
                        variant = kwargs.get("variant"),
                        cache_dir = kwargs.get("cache_dir"),
                        code_revision = kwargs.get("code_revision"),
                    )
                if (
                    remote_text_only is not None
                    and is_peft
                    and not _adapter_fits_text_model(
                        old_model_name,
                        remote_text_only[1],
                        token = token,
                        revision = revision,
                        local_files_only = local_files_only,
                        cache_dir = kwargs.get("cache_dir"),
                        text_names = remote_text_only[2],
                    )
                ):
                    # An adapter trained on the full composite names its weights (and often its target regex) under the wrapper prefix; keep the full model it was trained on.
                    remote_text_only = None
                if remote_text_only is not None:
                    text_config, _text_key_mapping = remote_text_only[:2]
                    logger.warning_once(
                        f"Loading {old_model_name} as text-only: only its language model "
                        f"({type(text_config).__name__}) is built, vision/audio weights are skipped. "
                        "Use FastVisionModel with text_only = False for multimodal inputs."
                    )
                    _merge_key_mapping(kwargs, _text_key_mapping)
                    _rebase_user_quantization_config(kwargs, _text_key_mapping)
                    # The post-load stamp writes this into model.config; use the rebased copy the load used.
                    quantization_config = kwargs.get("quantization_config", quantization_config)
                    model_config = text_config
                    is_vlm = False
                    text_only_decoder = True
                elif not family_decoder:
                    load_text_only = False
                else:
                    logger.warning_once(
                        f"Loading {old_model_name} as text-only; vision/audio towers skipped. "
                        "Use FastVisionModel for multimodal inputs."
                    )
                    # Remap VLM text weights (tf >= 5) while model_config is still the parent (#5816).
                    _text_key_mapping = _apply_text_only_key_mapping(
                        kwargs, model_config, text_config
                    )
                    model_config = text_config
                    is_vlm = False
                    # model_config is no longer the repo's config, so anything rebuilding it from model_name (the device-map planner) sees a different model.
                    text_only_decoder = True
            elif (
                is_vlm
                and resolve_model_class(AutoModelForCausalLM, model_config, **_probe_hub_kwargs)
                is None
                and _resolve_omni_auto_model(model_config, **_probe_hub_kwargs) is not None
            ):
                # Qwen3-Omni has no causal-LM class; load the composition, text_intent picks the thinker.
                load_text_only = False
            else:
                is_vlm = False
        for _cfg_key, _cfg_val in task_config_attrs.items():
            set_task_config_attr(model_config, _cfg_key, _cfg_val)
        if auto_model is None:
            if _num_labels is not None:
                from transformers import AutoModelForSequenceClassification
                auto_model = AutoModelForSequenceClassification
                # Audio classifiers (AST, wav2vec2) map only under the audio classification auto class.
                if resolve_model_class(auto_model, model_config, **_probe_hub_kwargs) is None:
                    import transformers as _transformers
                    _audio_cls = getattr(_transformers, "AutoModelForAudioClassification", None)
                    if _audio_cls is not None and resolve_model_class(
                        _audio_cls, model_config, **_probe_hub_kwargs
                    ):
                        auto_model = _audio_cls
            elif _is_text_seq2seq_config(model_config) or (
                # SeamlessM4T: Seq2SeqLM-mapped (text-to-text) beside its speech classes, no causal-LM class.
                not is_vlm
                and _is_seq2seq_lm_config(model_config)
                and resolve_model_class(AutoModelForCausalLM, model_config, **_probe_hub_kwargs)
                is None
            ):
                if fast_inference:
                    raise NotImplementedError(
                        "Unsloth: fast_inference (vLLM) does not support encoder-decoder models "
                        "such as T5 or BART. Please load with fast_inference = False."
                    )
                from transformers import AutoModelForSeq2SeqLM

                auto_model = AutoModelForSeq2SeqLM
                # The zoo's source probe says sdpa where transformers refuses it (T5 on 4.57).
                if not getattr(
                    resolve_model_class(auto_model, model_config, **_probe_hub_kwargs),
                    "_supports_sdpa",
                    True,
                ):
                    supports_sdpa = False
            elif is_vlm:
                # Some repo-code VL models register only a generic auto class (Nemotron-VL uses AutoModelForCausalLM, DeepSeek-OCR AutoModel), so the VLM auto class raises "Unrecognized configuration class". Fall back to what the repo registered, matching the CONCRETE class name, since transformers resolves remote code by that exact name.
                _auto_map = getattr(model_config, "auto_map", {}) or {}
                _vlm_class_name = AutoModelForVision2Seq.__name__
                _has_vlm_class = _vlm_class_name in _auto_map
                # Untrusted: keep only auto_map entries transformers builds natively (Step-3.7: step3p7 is image-text).
                if not trust_remote_code:
                    import transformers as _transformers

                    _native_map = {
                        _name: _ref
                        for _name, _ref in _auto_map.items()
                        if _config_has_native_class(
                            getattr(_transformers, _name, None), model_config
                        )
                    }
                    # Remote causal LM class: native AutoModel would be a headless backbone (Kimi-K2.5).
                    if (
                        "AutoModelForCausalLM" in _auto_map
                        and "AutoModelForCausalLM" not in _native_map
                    ):
                        _native_map.pop("AutoModel", None)
                    _auto_map = _native_map
                if not _has_vlm_class and "AutoModelForCausalLM" in _auto_map:
                    auto_model = AutoModelForCausalLM
                elif not _has_vlm_class and "AutoModel" in _auto_map:
                    from transformers import AutoModel
                    auto_model = AutoModel
                else:
                    auto_model = AutoModelForVision2Seq
                    # Only when the image-text class has no mapping, so anything that resolves today keeps the class it resolves to now.
                    if resolve_model_class(auto_model, model_config, **_probe_hub_kwargs) is None:
                        auto_model = (
                            _resolve_omni_auto_model(model_config, **_probe_hub_kwargs)
                            or _resolve_speech_seq2seq_auto_model(model_config, **_probe_hub_kwargs)
                            or _resolve_audio_lm_auto_model(model_config, **_probe_hub_kwargs)
                            or _resolve_audio_auto_model(model_config, **_probe_hub_kwargs)
                            or auto_model
                        )
                        # A vision_config with only a causal-LM class mapped (the DeepSeek-V4.1 port builds no vision
                        # tower yet): the image-text auto class would raise "Unrecognized configuration class".
                        if (
                            auto_model is AutoModelForVision2Seq
                            and resolve_model_class(auto_model, model_config, **_probe_hub_kwargs)
                            is None
                            and resolve_model_class(
                                AutoModelForCausalLM, model_config, **_probe_hub_kwargs
                            )
                            is not None
                        ):
                            auto_model = AutoModelForCausalLM
                            is_vlm = False
            else:
                auto_model = _resolve_non_vlm_auto_model(model_config, **_probe_hub_kwargs)
        _sync_registered_auto_classes(auto_model)

        load_in_4bit_kwargs = load_in_4bit
        load_in_8bit_kwargs = load_in_8bit
        if quantization_config is not None and not fast_inference:
            load_in_4bit_kwargs = False
            load_in_8bit_kwargs = False

        # FastBaseModel remaps again via fast_inference_setup. Skip for PEFT: model_name is then the base model, and `revision` names the adapter PeftModel loads below.
        if not is_peft:
            base_revision = _revision_for_resolved_repo(
                base_revision, model_name, old_model_name, mapper_moved_name
            )
        # A PEFT load resolved model_name to the base, which the caller's ref is not for.
        model_revision = base_revision if not is_peft else adapter_base_revision

        # _grow_vocab_for_adapter resizes the embedding after the load, which the offload hooks do not survive.
        _adapter_grows_vocab = False
        if is_peft and not fast_inference and offload_embedding == OFFLOAD_EMBEDDING_AUTO:
            _adapter_hub_kwargs = dict(
                token = token,
                revision = adapter_revision,
                local_files_only = local_files_only,
                cache_dir = kwargs.get("cache_dir"),
            )
            _adapter_rows = _adapter_vocab_rows(
                old_model_name, header_only = True, **_adapter_hub_kwargs
            )
            if _adapter_rows is None:
                _adapter_rows = _adapter_token_rows(old_model_name, **_adapter_hub_kwargs)
            _text_config = (
                model_config.get_text_config()
                if hasattr(model_config, "get_text_config")
                else model_config
            )
            _base_vocab = _config_get(_text_config, "vocab_size")
            _adapter_grows_vocab = (
                _adapter_rows is not None
                and _base_vocab is not None
                and _adapter_rows > _base_vocab
            )

        _allow_perblock_checkpoint(model_config)
        model, tokenizer = FastBaseModel.from_pretrained(
            model_name = model_name,
            max_seq_length = max_seq_length,
            rope_scaling = rope_scaling,
            dtype = _get_dtype(dtype),
            load_in_4bit = load_in_4bit_kwargs,
            load_in_8bit = load_in_8bit_kwargs,
            load_in_16bit = load_in_16bit,
            full_finetuning = full_finetuning,
            token = token,
            device_map = device_map,
            device_map_planner_kwargs = device_map_planner_kwargs,
            fix_tokenizer = fix_tokenizer,
            trust_remote_code = trust_remote_code,
            revision = model_revision,
            tokenizer_revision = _revision_for_tokenizer_repo(
                tokenizer_name, model_name, old_model_name, revision, model_revision, is_peft
            ),
            model_types = model_types,
            tokenizer_name = tokenizer_name,
            auto_model = auto_model,
            use_gradient_checkpointing = use_gradient_checkpointing,
            supports_sdpa = supports_sdpa,
            whisper_language = whisper_language,
            whisper_task = whisper_task,
            auto_config = model_config,
            auto_config_from_caller = user_config is not None,
            # resize_token_embeddings below replaces the embedding module and hooks do not follow, so an offload installed during the load would leave a CPU embedding feeding a GPU decoder. An explicit request is left alone.
            offload_embedding = (
                False
                if (resize_model_vocab is not None or _adapter_grows_vocab)
                and offload_embedding == OFFLOAD_EMBEDDING_AUTO
                else offload_embedding
            ),
            float32_mixed_precision = float32_mixed_precision,
            fast_inference = fast_inference,
            gpu_memory_utilization = gpu_memory_utilization,
            float8_kv_cache = float8_kv_cache,
            random_state = random_state,
            max_lora_rank = max_lora_rank,
            disable_log_stats = disable_log_stats,
            load_in_fp8 = load_in_fp8,
            text_only = load_text_only,
            text_intent = bool(text_only),
            text_only_decoder = text_only_decoder,
            *args,
            **kwargs,
        )
        _drop_text_only_key_mapping(model, _text_key_mapping)
        # Saves write the native layout, matching the converted config.
        _drop_text_only_key_mapping(model, _qwen3_asr_key_mapping)
        _record_modelscope_repo_id(model, modelscope_repo_id, modelscope_dir)
        _record_hub_location(
            model, kwargs.get("cache_dir"), kwargs.get("subfolder"), kwargs.get("variant")
        )
        record_fp8_source(model, model_name)

        if resize_model_vocab is not None:
            _resize_vocab(model, resize_model_vocab)

        if hasattr(model, "add_model_tags"):
            model.add_model_tags(
                [
                    "unsloth",
                ]
            )
        if hasattr(tokenizer, "add_model_tags"):
            tokenizer.add_model_tags(
                [
                    "unsloth",
                ]
            )

        if load_in_4bit:
            # Fix up the bitsandbytes config, but respect a user-provided quantization_config.
            if quantization_config is None:
                # load_in_4bit is the requested flag, not the effective one: a non-bnb checkpoint had bnb disabled by check_and_disable, so a synthetic bnb config would corrupt its real one.
                try:
                    from unsloth_zoo.utils import get_quant_type

                    # get_quant_type skips config objects (kept FineGrainedFP8Config); a dequantized fp8 load is 16bit.
                    _quant = get_quant_type(model.config) or _loaded_quant_method(model.config)
                    _stamp_bnb = _quant in (None, "bitsandbytes") and not getattr(
                        model, "_unsloth_fp8_dequantized", False
                    )
                except Exception:
                    _stamp_bnb = True
                if _stamp_bnb:
                    compute_dtype = dtype_from_config(model.config)
                    quantization_config = {
                        "bnb_4bit_compute_dtype": compute_dtype,
                        "bnb_4bit_quant_type": "nf4",
                        "bnb_4bit_use_double_quant": True,
                        "llm_int8_enable_fp32_cpu_offload": False,
                        "llm_int8_has_fp16_weight": False,
                        # Whatever the load really used. None here describes a layout that never existed, and saving it makes the adapter unreloadable.
                        "llm_int8_skip_modules": _loaded_skip_modules(model.config),
                        "llm_int8_threshold": 6.0,
                        "load_in_4bit": True,
                        "load_in_8bit": False,
                        "quant_method": "bitsandbytes",
                    }
                    model.config.update({"quantization_config": quantization_config})
            elif not getattr(model, "_unsloth_fp8_dequantized", False):
                # Weights are 16bit after fp8 dequantize: restoring the config would save them as fp8.
                if hasattr(quantization_config, "to_dict"):
                    model.config.update({"quantization_config": quantization_config.to_dict()})
                elif isinstance(quantization_config, dict):
                    model.config.update({"quantization_config": quantization_config})

        if load_in_fp8 != False:
            _tag_model_with_fp8_torchao_config(model, fp8_mode)
        elif _loaded_quant_method(model.config) == "torchao":
            _enable_float8_tensor_backward(model)

        if is_peft:
            # Gemma4 ClippableLinear wraps nn.Linear and PEFT cannot inject LoRA on it directly, so patch PEFT to target the inner .linear child (same patch as vision.py). See huggingface/peft#3129.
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

            # Warm the adapter repo: PeftModel downloads it in-process and can hang on Xet, and it always loads in-process, so warm it even under fast_inference.
            _prefetched = maybe_prefetch_hf_snapshot(
                old_model_name,
                token = token,
                revision = revision,
                cache_dir = kwargs.get("cache_dir"),
                local_files_only = local_files_only,
                fast_inference = False,
                force_download = kwargs.get("force_download", False),
                # Leave use_safetensors auto, since inheriting the base format could skip a safetensors-only adapter; adapter_only restricts the warm to adapter files plus root aux.
                adapter_only = True,
            )
            # The child did the forced download; clear the flag so the load reuses the warm cache.
            if _prefetched and kwargs.get("force_download", False):
                kwargs["force_download"] = False
            # Forward cache_dir so the load reads the warmed adapter. No subfolder: that targets the base checkpoint, and adapters live at the root.
            peft_load_kwargs = {}
            if kwargs.get("cache_dir") is not None:
                peft_load_kwargs["cache_dir"] = kwargs["cache_dir"]
            _grouped_config = register_grouped_linear_lora_for_adapter(
                model,
                old_model_name,
                token = token,
                revision = adapter_commit,
                local_files_only = local_files_only,
                **peft_load_kwargs,
            )
            if _grouped_config is not None:
                peft_load_kwargs["config"] = _grouped_config
            if not fast_inference:
                _replay_added_rows(model, gguf_load = bool(kwargs.get("gguf_file")))
                _grow_vocab_for_adapter(
                    model,
                    old_model_name,
                    token = token,
                    revision = adapter_commit,
                    local_files_only = local_files_only,
                    cache_dir = kwargs.get("cache_dir"),
                )
            guard_copied_adapter_init()
            fast_pissa = adapter_used_fast_pissa(
                old_model_name,
                token = token,
                revision = adapter_commit,
                local_files_only = local_files_only,
                cache_dir = kwargs.get("cache_dir"),
            )
            _report_unplaced = contextlib.nullcontext()
            try:
                from unsloth_zoo.peft_utils import (
                    adapter_layout_kwargs,
                    report_unplaced_adapter_tensors,
                )
            except ImportError:
                pass  # older unsloth_zoo
            else:
                # The full vision model given a LoRA of its text decoder alone (a CPU run, text_only = True), or back.
                peft_load_kwargs.update(
                    adapter_layout_kwargs(
                        model,
                        old_model_name,
                        token = token,
                        revision = adapter_commit,
                        local_files_only = local_files_only,
                        **peft_load_kwargs,
                    )
                )
                _report_unplaced = report_unplaced_adapter_tensors()
            try:
                load_config = peft_load_kwargs.get("config", peft_config)
                with (
                    _report_unplaced,
                    fast_lora_init(force = True) if fast_pissa else contextlib.nullcontext(),
                    block_swap_shaped(
                        model,
                        getattr(load_config, "init_lora_weights", True),
                        lora_config = load_config,
                        loading_adapter = True,
                    ),
                    snapshot_residual_lora_load(load_config),
                ):
                    model = PeftModel.from_pretrained(
                        model,
                        old_model_name,
                        token = token,
                        revision = adapter_commit,
                        local_files_only = local_files_only,
                        is_trainable = True,
                        trust_remote_code = trust_remote_code,
                        **peft_load_kwargs,
                    )
            finally:
                # Always restore the original PEFT method, even if loading fails.
                if _clippable_linear_cls is not None:
                    _LoraModel._create_and_replace = _original_car

            point_adapters_at_original(model, adapter_fp8_source)
            restore_embedding_for_trained_tokens(model)
            model = FastBaseModel.post_patch_model(
                model, use_gradient_checkpointing, trust_remote_code = trust_remote_code
            )
            if fast_pissa:
                record_fast_pissa(model)
            _reattach_saved_mtp_head(
                model,
                old_model_name,
                token = token,
                revision = adapter_commit,
                cache_dir = kwargs.get("cache_dir"),
                local_files_only = local_files_only,
            )
            try:
                from .vision import _lift_endpoint_hooks_onto_adapters
                _lift_endpoint_hooks_onto_adapters(model)
            except Exception:
                pass  # never block loading on a placement nicety
            # Re-evaluate grouped MoE now the adapter is attached: an expert-LoRA block falls back to the original loop, an attention-only adapter keeps the grouped path.
            try:
                from unsloth_zoo.temporary_patches.moe_grouped_modulelist import (
                    auto_enable_grouped_moe,
                )
                auto_enable_grouped_moe(model)
            except Exception:
                pass  # optional speedup; never block model loading

        if qat_scheme is not None:
            print("Unsloth: Applying QAT to mitigate quantization degradation")
            model = FastModel._prepare_for_qat(model, qat_scheme)

        loader_tile_mlp(model, unsloth_tiled_mlp)

        model = _fix_rope_inv_freq(model)
        model = _exclude_rope_inv_freq_from_ddp(model)
        model = _drop_float16_overflowing_attention_dropout(model, dtype)
        # Loaded adapters skip get_peft_model.
        _ignore_block_swap_params_for_ddp(model)
        if float8_training is not None:
            converted = convert_model_to_float8_training(model, float8_training)
            print(
                f"Unsloth: {'int8' if float8_training == INT8_TRAINING_RECIPE else 'float8'} training on "
                f"{len(converted)} Linear layers."
            )
        model = _mark_forced_float32(model, do_forced_float32)
        model = _mark_full_finetuning(model, full_finetuning)
        check_int8_lora_model_gpus(model, fp8_lora)
        if fp8_lora is None and float8_training is None:
            fp8_lora = int8_lora_from_env(
                model,
                full_finetuning = full_finetuning,
                qat_scheme = qat_scheme,
                fast_inference = fast_inference,
            )
        if fp8_kept_for_int8:
            model = fp8_checkpoint_kept_for_int8(model, fp8_lora)
        model = mark_fp8_lora(model, fp8_lora)
        from .moe_router_aux import install_statistics_load_balancing_loss

        install_statistics_load_balancing_loss(model)
        return _mark_requested_float32(model, user_float32), tokenizer


class FastVisionModel(FastModel):
    pass


class FastTextModel(FastModel):
    pass
