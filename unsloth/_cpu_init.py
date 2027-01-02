# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

# CPU backend: never imports the GPU model or kernel stack.

import contextlib
import dataclasses
import functools
import inspect
import os
import sys
import threading
import types
from typing import Optional

import torch

from ._no_network import loads_without_network
from ._version import __version__
from ._lora_init_seed import seed_default_lora_init
from ._rope_buffers import keep_rope_out_of_ddp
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
from unsloth_zoo.cpu import (
    FastCPUModel,
    cpu_capabilities,
    cpu_bf16_supported,
    install_cpu_training_defaults,
)

DEVICE_TYPE = "cpu"
DEVICE_TYPE_TORCH = "cpu"
DEVICE_COUNT = 0

# Same every_n_layers / offload router the GPU route installs from models/_utils.py.
from ._gc_kwargs import patch_gradient_checkpointing_enable_kwargs

patch_gradient_checkpointing_enable_kwargs()

# The CPU route skips _gpu_init: a compressed-tensors checkpoint still loads through transformers' quantizer here.
from .import_fixes import (
    fix_transformers_4_global_scale_cast,
    fix_transformers_quantizer_unquantized_converters,
)

fix_transformers_quantizer_unquantized_converters()
fix_transformers_4_global_scale_cast()
del fix_transformers_quantizer_unquantized_converters, fix_transformers_4_global_scale_cast

from .import_fixes import fix_transformers_bnb_dense_checkpoint_linears

fix_transformers_bnb_dense_checkpoint_linears()
del fix_transformers_bnb_dense_checkpoint_linears

from .import_fixes import fix_transformers_awq_gptqmodel_meta_import

fix_transformers_awq_gptqmodel_meta_import()
del fix_transformers_awq_gptqmodel_meta_import

from ._adapter_side_files import install as _install_adapter_side_files

_install_adapter_side_files()
del _install_adapter_side_files

from .import_fixes import names_nemochonk, separate_avx2_compile_cache

separate_avx2_compile_cache()
del separate_avx2_compile_cache

from .import_fixes import (
    fix_compressed_tensors_kv_cache_in_training,
    fix_transformers_init_of_integer_weights,
)

fix_compressed_tensors_kv_cache_in_training()
fix_transformers_init_of_integer_weights()
del fix_compressed_tensors_kv_cache_in_training, fix_transformers_init_of_integer_weights
from .import_fixes import fix_compressed_tensors_model_setup

fix_compressed_tensors_model_setup()
del fix_compressed_tensors_model_setup

# FP8 checkpoints dequantize on CPU: cast their tensors to the requested dtype, as the GPU route does.
from .import_fixes import fix_transformers_fp8_modulelist_experts

fix_transformers_fp8_modulelist_experts()
del fix_transformers_fp8_modulelist_experts

# Must run before any config is read.
from ._config_versions import fix_transformers_configs_of_other_versions

fix_transformers_configs_of_other_versions()
del fix_transformers_configs_of_other_versions

# Tokenizer files naming host paths (vocab_file, vocab, merges, ...); the GPU route installs it in _gpu_init.
from .import_fixes import fix_transformers_tokenizer_config_vocab_file_override

fix_transformers_tokenizer_config_vocab_file_override()
del fix_transformers_tokenizer_config_vocab_file_override

# As on the GPU route: a torchcodec without FFmpeg would fail every datasets Audio column.
from .import_fixes import disable_torchcodec_if_broken, patch_torchcodec_audio_decoder

patch_torchcodec_audio_decoder()
disable_torchcodec_if_broken()
del disable_torchcodec_if_broken, patch_torchcodec_audio_decoder

# Must run before TRL is imported: its availability checks are always truthy on transformers >= 5.3.
from .import_fixes import (
    fix_trl_vllm_ascend,
    fix_vllm_guided_decoding_params,
    fix_vllm_lora_tokenizer_module,
    fix_vllm_weight_transfer_module,
)

for _cpu_vllm_trl_fix in (
    fix_vllm_lora_tokenizer_module,
    fix_vllm_weight_transfer_module,
    fix_vllm_guided_decoding_params,
    fix_trl_vllm_ascend,
):
    try:
        _cpu_vllm_trl_fix()
    except Exception:
        pass
del (
    _cpu_vllm_trl_fix,
    fix_trl_vllm_ascend,
    fix_vllm_guided_decoding_params,
    fix_vllm_lora_tokenizer_module,
    fix_vllm_weight_transfer_module,
)

# After fix_trl_vllm_ascend: TRL <= 0.28 with transformers >= 5.3 cannot import some trainers before it.
install_cpu_training_defaults()

# As on the GPU route: accelerate's autocast forward wrapper stays inside train / evaluate / predict.
try:
    from ._accelerate_amp_scope import install_accelerate_amp_scope
    install_accelerate_amp_scope()
except Exception:
    pass

try:
    from ._frame_block import install_frame_block
    install_frame_block()
except Exception:
    pass

# TRL's fused LM head runs `model.base_model`, the whole causal LM for Llama4ForCausalLM: run its decoder instead.
from .import_fixes import fix_trl_fused_lm_head_backbone

try:
    fix_trl_fused_lm_head_backbone()
except Exception:
    pass
del fix_trl_fused_lm_head_backbone

from .import_fixes import fix_transformers_trainer_removed_attributes

fix_transformers_trainer_removed_attributes()
del fix_transformers_trainer_removed_attributes

# peft 0.19-0.21 reject torchao below their minimum in get_peft_model; CPU LoRA never uses torchao.
from .import_fixes import fix_peft_stale_torchao_import_error

fix_peft_stale_torchao_import_error()
del fix_peft_stale_torchao_import_error

from .import_fixes import fix_peft_torchao_missing_tensor_subclass

fix_peft_torchao_missing_tensor_subclass()
del fix_peft_torchao_missing_tensor_subclass

# The PEFT guard must follow the PEFT import fixes above; without them it silently no-ops.
from .import_fixes import (
    patch_peft_bin_load_old_torch,
    patch_torch_export_pt2_unsafe_load,
    patch_unsafe_trainer_rng_load,
)

patch_unsafe_trainer_rng_load()
patch_torch_export_pt2_unsafe_load()
patch_peft_bin_load_old_torch()
del patch_peft_bin_load_old_torch, patch_torch_export_pt2_unsafe_load, patch_unsafe_trainer_rng_load

from .import_fixes import fix_peft_seq2seq_generation_hook

fix_peft_seq2seq_generation_hook()
del fix_peft_seq2seq_generation_hook

from .import_fixes import fix_transformers_torchao_buffer_init

fix_transformers_torchao_buffer_init()
del fix_transformers_torchao_buffer_init

from .import_fixes import fix_transformers_torchao_checkpoint_message

fix_transformers_torchao_checkpoint_message()
del fix_transformers_torchao_checkpoint_message

from .import_fixes import (
    patch_peft_float8_adapter_upcast,
    patch_peft_lora_only_bias,
    patch_peft_normed_embeddings,
    patch_peft_numbered_expert_adapters,
    patch_peft_adapter_updates_must_fit,
    fix_transformers_load_adapter_of_renamed_models,
    patch_peft_slow_adapter_filter,
    patch_peft_token_rows_head_bias,
)

patch_peft_float8_adapter_upcast()
patch_peft_lora_only_bias()
patch_peft_normed_embeddings()
patch_peft_token_rows_head_bias()
patch_peft_slow_adapter_filter()
patch_peft_numbered_expert_adapters()
patch_peft_adapter_updates_must_fit()
fix_transformers_load_adapter_of_renamed_models()
del patch_peft_numbered_expert_adapters, patch_peft_adapter_updates_must_fit
del fix_transformers_load_adapter_of_renamed_models
del patch_peft_lora_only_bias, patch_peft_normed_embeddings, patch_peft_token_rows_head_bias
del patch_peft_slow_adapter_filter, patch_peft_float8_adapter_upcast

# PEFT 0.22 widens layer-scoped regexes; keep them, and the CPU loader's resolved expert parameters, as asked.
try:
    from peft.utils import transformers_weight_conversion as _twc
except (ImportError, AttributeError):
    pass
else:
    from .import_fixes import _patch_peft_moe_keep_linear_targets, _patch_peft_weight_converter_init

    _patch_peft_moe_keep_linear_targets(_twc, preserve_parameter_targets = True)
    if hasattr(_twc, "build_peft_weight_mapping"):
        # PEFT 0.19 passes arguments that newer Transformers dropped
        _patch_peft_weight_converter_init(_twc)
    del _patch_peft_moe_keep_linear_targets, _patch_peft_weight_converter_init, _twc

print(
    f"Unsloth {__version__}: no GPU found, training on CPU ({__import__('platform').machine()}, "
    f"{torch.get_num_threads()} threads, bfloat16 = {cpu_bf16_supported()}). CPU training is much "
    f"slower than GPU training; supported: text LoRA / full finetuning with SFTTrainer, and "
    f"DPO / ORPO / KTO / CPO with TRL's trainers. "
    f"Set UNSLOTH_DISABLE_CPU_FALLBACK=1 to raise instead."
)


# One copy per module: concurrent first loads must share lora_init's lock and PEFT swap.
_LOAD_BY_FILE_LOCK = threading.Lock()


def _load_by_file(alias, *parts):
    # By file: the __init__ of unsloth.utils and unsloth.models imports the GPU model stack.
    import sys
    import importlib.util
    from pathlib import Path

    name = f"{__name__.rsplit('.', 1)[0]}.{alias}"
    with _LOAD_BY_FILE_LOCK:
        module = sys.modules.get(name)
        if module is None:
            path = Path(__file__).resolve().parent.joinpath(*parts)
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[name] = module
    return module


def _patch_cpu_dora_factored_norm():
    # GPU applies this patch via models/_utils.py, which CPU never imports. UNSLOTH_DORA_FACTORED_NORM=0 disables it.
    import os
    if os.environ.get("UNSLOTH_DORA_FACTORED_NORM", "1") == "0":
        return False
    try:
        dora = _load_by_file("_cpu_dora", "kernels", "dora.py")
        # The traced NF4 dequant helpers import unsloth.utils, which is the GPU model stack.
        dora._nf4_helpers = lambda: None
        return dora.patch_peft_dora_factored_norm()
    except Exception:
        return False


_patch_cpu_dora_factored_norm()


def _patch_cpu_rms_norms(model):
    try:
        return _load_by_file("_cpu_rms_norm", "kernels", "cpu_rms_norm.py").patch_model_rms_norms(
            model
        )
    except Exception:
        return []


def _patch_cpu_mamba_lora(model):
    _load_by_file("_cpu_mamba_lora", "models", "_mamba_lora.py").patch_mamba_fused_lora(model)


def _cpu_run_report():
    return _load_by_file("_cpu_run_report", "utils", "run_report.py")


def _cpu_lora_init():
    return _load_by_file("_cpu_lora_init", "models", "lora_init.py")


def _cpu_adapter_info(lora_init, args, kwargs):
    """Return the fast PiSSA flag and the adapter's base model as (name, revision), or None."""
    name = args[0] if args else kwargs.get("model_name")
    if name is None:
        return False, None
    name = str(name)
    hub = {
        k: kwargs[k]
        for k in ("cache_dir", "local_files_only", "subfolder")
        if kwargs.get(k) is not None
    }
    token = kwargs.get("token") or os.environ.get("HF_TOKEN")
    revision = kwargs.get("revision")
    local = os.path.isdir(name)
    base = None
    if not local or kwargs.get("gguf_file"):
        from unsloth_zoo.cpu.loader import _adapter_base_model
        base = _adapter_base_model(name, token, revision, **hub)
        if not local and base is None:
            return False, None
    if local:
        name = os.path.join(name, hub.pop("subfolder", ""))
    from ._fp8_adapter import resolve_adapter_fp8_base
    from ._gguf_load import adapter_base

    # Only for its message: a base that was a temporary FP8 copy and is gone.
    resolve_adapter_fp8_base(name, adapter_base(name) if base is None else base[0])
    return lora_init.adapter_used_fast_pissa(name, token = token, revision = revision, **hub), base


def _report_cpu_memory(stage, owner):
    # UNSLOTH_MEMORY_REPORT=1: host RAM (RSS, peak, available) at the same stages the GPU route reports.
    if os.environ.get("UNSLOTH_MEMORY_REPORT", "0") == "0":
        return
    try:
        _cpu_run_report().report_memory(stage, owner, cpu = True)
    except Exception:
        pass


def _triton_missing():
    try:
        import triton  # noqa: F401
    except ImportError:
        return True
    return False


def _stub_package(sub):
    """A bare unsloth.<sub> package (its __init__ not run), with a spec and bound on unsloth like a real import."""
    import importlib.machinery
    import sys

    name = f"{__package__}.{sub}"
    package = types.ModuleType(name)
    package.__path__ = [os.path.join(os.path.dirname(os.path.abspath(__file__)), sub)]
    package.__package__ = name
    package.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package = True)
    package.__spec__.submodule_search_locations = package.__path__
    sys.modules[name] = package
    parent = sys.modules.get(__package__)
    if parent is not None:
        setattr(parent, sub, package)
    return package


def _import_without_triton(module):
    """Import with a bare unsloth.models: its __init__ needs Triton and applies the GPU patches."""
    import importlib
    import sys

    name = f"{__package__}.{module}"
    if module.startswith(("models.", "save")) and f"{__package__}.models" not in sys.modules:
        _stub_package("models")
    try:
        return importlib.import_module(name)
    except ImportError:
        if not _triton_missing():
            raise
    for sub in ("kernels", "models"):
        # Stub only packages whose real import failed: a failed import leaves no sys.modules entry.
        if f"{__package__}.{sub}" not in sys.modules:
            _stub_package(sub)
    return importlib.import_module(name)


def _patch_cpu_lora_merge():
    try:
        from peft.tuners.tuners_utils import BaseTuner
    except Exception:
        return
    original = BaseTuner._unload_and_optionally_merge
    if getattr(original, "_unsloth_lora_merge_patched", False):
        return

    tried, lock = False, threading.Lock()

    @functools.wraps(original)
    def unload(self, *args, **kwargs):
        nonlocal tried
        if tried:  # another patch, as the one for GGUF models, may wrap this one
            return original(self, *args, **kwargs)
        with lock:  # a merge in another thread waits for the rounding too
            if not tried:
                try:
                    _import_without_triton("models.lora_merge").patch_peft_lora_merge()
                except Exception as error:
                    print(f"Unsloth (CPU): merging with PEFT's own rounding ({error!r}).")
                tried = True
        return BaseTuner._unload_and_optionally_merge(self, *args, **kwargs)

    unload._unsloth_lora_merge_patched = True
    BaseTuner._unload_and_optionally_merge = unload


_patch_cpu_lora_merge()


def _gguf_packed_module():
    return _import_without_triton("models.gguf_packed")


def _cpu_gguf_packed_load(kwargs, model_name = None):
    if not kwargs.get("gguf_packed") and not kwargs.get("gguf_file"):
        kwargs.pop("gguf_packed", None)
        return None
    gguf_packed = _gguf_packed_module()
    # Also for a dense load: the parts of a split file are fetched with its token and local_files_only.
    if not gguf_packed.check_gguf_packed_request(
        kwargs,
        full_finetuning = kwargs.get("full_finetuning", False),
        load_in_fp8 = kwargs.get("load_in_fp8", False),
        qat_scheme = kwargs.get("qat_scheme"),
        token = kwargs.get("token"),
        model_name = model_name,
        revision = kwargs.get("revision"),
    ):
        return None
    kwargs.pop("gguf_packed", None)
    # The GGUF's own blocks are the quantization: bitsandbytes 4-bit has nothing to add.
    kwargs["load_in_4bit"] = False
    kwargs["quantization_config"] = gguf_packed.gguf_packed_quantization_config()
    return gguf_packed.gguf_packed_load()


def _check_cpu_gguf_packed(model):
    if not _gguf_packed_module().is_gguf_packed_model(model):
        raise RuntimeError(
            "Unsloth: `gguf_packed = True` loaded the GGUF dense on the CPU backend, because this unsloth_zoo "
            "replaces the packed GGUF quantization config. Upgrade it with `pip install -U unsloth_zoo`, or drop "
            "`gguf_packed` to train on the dequantized GGUF."
        )


def _restore_cpu_gguf_rope(model, args, kwargs, where):
    """Llama 3.1+ GGUFs keep their RoPE scaling only in `rope_freqs.weight`, which transformers drops."""
    name = kwargs.get("model_name", args[0] if args else None)
    if kwargs.get("gguf_file") and isinstance(name, (str, os.PathLike)):
        _gguf_packed_module().restore_gguf_rope_freqs(
            model, os.fspath(name), kwargs["gguf_file"], **where
        )


def _cpu_stream_merged_gguf(model, save_directory, tokenizer, quantization_method, options):
    """Merge the LoRA straight into a copy of the source GGUF, or return None if that is not possible."""
    if not options.pop("is_main_process", True) or options.pop("push_to_hub", False):
        return None
    if not getattr(model, "peft_config", None):
        return None
    if not _gguf_packed_module().is_gguf_packed_model(model):
        return None
    merge = _import_without_triton("models.gguf_stream_merge")
    try:
        plan, reason = merge.plan_stream_merge(
            model,
            tokenizer,
            quantization_method,
            imatrix_file = options.get("imatrix_file"),
            first_conversion = options.get("first_conversion"),
        )
    except merge.StreamMergeFallback as error:
        plan, reason = None, str(error)
    if plan is None:
        print(f"Unsloth (CPU): merging the packed GGUF base through a 16-bit copy ({reason}).")
        return None
    folder = os.fspath(save_directory)
    os.makedirs(folder, exist_ok = True)
    stem = os.path.basename(os.path.normpath(folder)) or "model"
    output = os.path.join(folder, f"{stem}.{plan['method'].upper()}.gguf")
    partial = output + ".partial"
    save = _import_without_triton("save")
    template = None if tokenizer is None else save._gguf_chat_template(tokenizer)[1]
    source = os.path.basename(plan["layout"]["path"])
    print(f"Unsloth (CPU): merging the LoRA into a copy of {source}.")
    try:
        merge.write_stream_merged_gguf(plan, partial, chat_template = template)
        os.replace(partial, output)
    except merge.StreamMergeFallback as error:
        print(f"Unsloth (CPU): merging the packed GGUF base through a 16-bit copy ({error}).")
        return None
    finally:
        if os.path.exists(partial):
            os.remove(partial)
    note = save._stream_merge_note(model, plan)
    if note:
        print(note)
    return [output]


@contextlib.contextmanager
def _lora_survives_requant(model, quantization_method):
    if not getattr(model, "peft_config", None):
        yield
        return
    save, packed = _import_without_triton("save"), _gguf_packed_module()
    methods = _import_without_triton("models.gguf_stream_merge")._normalized_methods(
        quantization_method
    )
    step = save._gguf_requant_step(model, methods)
    if step is None:
        note = save._packed_gguf_requant_note(model, methods)
        if note:
            print(note)
        yield
        return
    from unsloth_zoo import llama_cpp

    note, convert, done = save._gguf_requant_kept_note(methods), llama_cpp.convert_to_gguf, False
    if note:
        print(note)

    @functools.wraps(convert)
    def after_the_merge(model_name, input_folder, *args, **kwargs):
        nonlocal done
        if not done:
            with packed.lora_survives_requant(step):
                missing = packed.keep_lora_in_merged_files(model, input_folder)
            done = True
            if missing and note:
                print(
                    f"Unsloth (CPU): {len(missing)} trained weights, as {missing[0]}, may still lose their LoRA in "
                    'this file. Export with quantization_method = "q8_0" to keep all of it.'
                )
        return convert(model_name, input_folder, *args, **kwargs)

    llama_cpp.convert_to_gguf = after_the_merge
    try:
        yield
    finally:
        llama_cpp.convert_to_gguf = convert


def _is_gguf_of(path, method):
    name = os.path.basename(path)
    return name.endswith(f".{method.upper()}.gguf") and not name.startswith("mmproj-")


@contextlib.contextmanager
def _already_quantized(made):
    from unsloth_zoo import llama_cpp

    quantize = llama_cpp.quantize_gguf

    @functools.wraps(quantize)
    def only_the_others(input_gguf, output_gguf, quant_type, *args, **kwargs):
        path = made.get(quant_type)
        if path is not None and os.path.abspath(path) == os.path.abspath(output_gguf):
            return output_gguf
        return quantize(input_gguf, output_gguf, quant_type, *args, **kwargs)

    llama_cpp.quantize_gguf = only_the_others
    try:
        yield
    finally:
        llama_cpp.quantize_gguf = quantize


@contextlib.contextmanager
def _text_only_config_for_converter(model):
    """The CPU export's converter runs read a text-only class (GLM-5.3-Flash, Muse Glimmer) as its published one."""
    if getattr(getattr(model, "config", None), "model_type", None) not in (
        "glm5_next_text",
        "muse_glimmer_text",
    ):
        yield
        return
    from unsloth_zoo import llama_cpp

    swapped, convert = _import_without_triton("save")._gguf_converter_text_only_config, None

    @functools.wraps(llama_cpp.convert_to_gguf)
    def with_swapped_config(model_name, input_folder, *args, **kwargs):
        with swapped(input_folder):
            return convert(model_name, input_folder, *args, **kwargs)

    convert, llama_cpp.convert_to_gguf = llama_cpp.convert_to_gguf, with_swapped_config
    try:
        yield
    finally:
        llama_cpp.convert_to_gguf = convert


def _attach_cpu_lora_gguf(model):
    merged_export = getattr(model, "save_pretrained_gguf", None)
    if merged_export is None or getattr(merged_export, "_unsloth_cpu_lora_gguf", False):
        return model
    # Rebound to self per call: a closure over the bound method would export the original after deepcopy.
    merged_func = (
        merged_export.__func__ if getattr(merged_export, "__self__", None) is model else None
    )

    def save_pretrained_gguf(
        self,
        save_directory,
        tokenizer = None,
        quantization_method = "fast_quantized",
        save_method = None,
        **kwargs,
    ):
        if save_method is not None and str(save_method).lower() == "lora":
            # An adapter export dequantizes nothing, so it runs without Triton too (macOS has no Triton wheels).
            save = _import_without_triton("save")
            if tokenizer is None:
                raise ValueError("Unsloth: Saving to GGUF must have a tokenizer.")
            return save._unsloth_save_lora_gguf(
                self,
                tokenizer,
                os.path.normpath(os.fspath(save_directory)),
                outtype = save._lora_gguf_outtype(quantization_method),
                token = kwargs.get("token"),
            )
        export = merged_export if merged_func is None else types.MethodType(merged_func, self)
        made, split = {}, _import_without_triton("save")
        rounded, exact = split._split_requant_methods(self, quantization_method)
        if rounded and exact and kwargs.get("is_main_process", True):
            print(split._gguf_requant_split_note(rounded, exact))
            save_directory, _ = split._preflight_gguf_disk(
                model = self,
                save_directory = os.path.normpath(os.fspath(save_directory)),
                quantization_method = quantization_method,
                model_dtype = "bf16",
            )
            files = self.save_pretrained_gguf(
                save_directory, tokenizer, quantization_method = rounded, **kwargs
            )
            made = {
                method: path for method in rounded for path in files if _is_gguf_of(path, method)
            }
        direct = (
            None
            if made
            else _cpu_stream_merged_gguf(
                self, save_directory, tokenizer, quantization_method, dict(kwargs)
            )
        )
        if direct is not None:
            return direct
        _load_by_file(
            "_cpu_deepseek_v41_lora_gguf", "models", "deepseek_v41", "lora_gguf.py"
        ).refuse_merged_deepseek_v41_gguf(self)
        with (
            _gguf_packed_module().gguf_source_tokenizer_for_export(self),
            _text_only_config_for_converter(self),
            _already_quantized(made) if made else _lora_survives_requant(self, quantization_method),
        ):
            return export(
                save_directory, tokenizer, quantization_method = quantization_method, **kwargs
            )

    save_pretrained_gguf._unsloth_cpu_lora_gguf = True
    model.save_pretrained_gguf = types.MethodType(save_pretrained_gguf, model)
    return model


def _raise_if_transformers_too_old(error, handling = None):
    # As the GPU loaders: name the transformers release a model type needs.
    minimum = _load_by_file("_cpu_transformers_minimum", "models", "_transformers_minimum.py")
    minimum.raise_if_transformers_too_old_in_chain(error, handling)


def _drop_cpu_offload_kwargs(kwargs, where):
    """transformers would pass offload_layers to the model constructor, which refuses it."""
    offload = kwargs.pop("offload_layers", None)
    legacy = kwargs.pop("block_swap_layers", None)
    if offload is None:
        offload = legacy
    kwargs.pop("prefetch_depth", None)
    if offload is None or offload is False or offload == 0 or offload == "auto":
        return
    if isinstance(offload, bool) or not isinstance(offload, int) or offload < 0:
        raise ValueError(
            f"Unsloth: offload_layers must be a layer count (0 = off) or 'auto', not {offload!r}."
        )
    print(
        f"Unsloth (CPU): {where}(offload_layers = {offload}) is ignored: on CPU every layer is "
        "already in host RAM."
    )


def _cpu_skip_checkpointing(model, layers):
    """K evenly spaced layers ("max" = all) skip checkpointing; 0 / "auto" keep the CPU trainer's RAM choice."""
    if not layers:
        from ._gc_kwargs import _gc_keep_layers_env
        layers = _gc_keep_layers_env()
    if not layers or layers == "auto":
        return []
    from transformers.modeling_layers import GradientCheckpointingLayer
    from ._gc_kwargs import _skip_aware_flag

    eligible = [
        m
        for m in model.modules()
        if isinstance(m, GradientCheckpointingLayer) and hasattr(m, "gradient_checkpointing")
    ]
    if layers == "max":
        chosen = eligible
    else:
        count = max(0, min(int(layers), len(eligible)))
        chosen = (
            [eligible[(k + 1) * len(eligible) // count - 1] for k in range(count)] if count else []
        )
    for layer in chosen:
        # The flag reads False while marked, so Trainer / for_training re-enabling checkpointing keeps it.
        current = layer.__dict__.pop("gradient_checkpointing", None)
        _skip_aware_flag(type(layer))
        if current is not None:
            layer.__dict__["_unsloth_gc_flag"] = current
        layer.__dict__["_unsloth_skip_checkpoint"] = True
    return chosen


class FastLanguageModel(FastCPUModel):
    @staticmethod
    def from_pretrained(
        *args,
        unsloth_tiled_mlp = False,
        **kwargs,
    ):
        handling = sys.exc_info()[1]  # a caller's in-flight error is not this load's
        _drop_cpu_offload_kwargs(kwargs, "from_pretrained")
        try:
            model, tokenizer = _cpu_load(*args, unsloth_tiled_mlp = unsloth_tiled_mlp, **kwargs)
        except Exception as error:
            _raise_if_transformers_too_old(error, handling)
            raise
        _cpu_declare_own_mean_loss(model)
        return model, tokenizer

    @staticmethod
    @seed_default_lora_init
    @functools.wraps(FastCPUModel.get_peft_model)
    def get_peft_model(*args, **kwargs):
        _drop_cpu_offload_kwargs(kwargs, "get_peft_model")
        # A GPU get_peft_model option, not a LoraConfig field: LoraConfig would refuse it.
        checkpoint_skip_layers = kwargs.pop("checkpoint_skip_layers", 0)
        # PEFT edits these in place: the caller may pass the same ones to the next model.
        for name in ("modules_to_save", "rank_pattern", "alpha_pattern"):
            if isinstance(kwargs.get(name), (list, dict)):
                kwargs[name] = kwargs[name].copy()
        lora_init = _cpu_lora_init()
        with lora_init.fast_lora_init() as fast:
            model = FastCPUModel.get_peft_model(*args, **kwargs)
        if fast["pissa"]:
            lora_init.record_fast_pissa(model)
        _cpu_skip_checkpointing(model, checkpoint_skip_layers)
        keep_rope_out_of_ddp(model)
        _patch_cpu_mamba_lora(model)
        _cpu_declare_own_mean_loss(model)
        return _attach_cpu_lora_gguf(model)


def _cpu_declare_own_mean_loss(model):
    """Trainer does not divide by the accumulation steps for a forward with **kwargs: tell it when the loss is a plain
    mean. Marked as a guess, so apply_accepts_loss_kwargs_fix decides again."""
    import ast
    import inspect
    import textwrap

    head = model.get_base_model() if hasattr(model, "get_base_model") else model
    state, guess = getattr(head, "__dict__", {}), "_unsloth_guessed_accepts_loss_kwargs"
    if guess in state and state.get("accepts_loss_kwargs") == state[guess]:
        del state["accepts_loss_kwargs"], state[guess]  # the forward may have changed since
    if hasattr(head, "accepts_loss_kwargs"):
        return
    used = state.get("forward")
    if used is None or (getattr(used, "__module__", None) or "").startswith("unsloth"):
        used = type(head).forward  # our chunked loss wraps the class forward and runs only in SFT
    try:
        used = inspect.unwrap(used)
        forward = ast.parse(textwrap.dedent(inspect.getsource(used))).body[0]
        namespace = used.__globals__
    except Exception:
        return

    def is_known_loss(name, func):
        if name == "loss_function":
            module = getattr(getattr(head, name, None), "__module__", None) or ""
            return module.startswith(("transformers.loss", "unsloth"))
        owner, *path = ast.unparse(func).split(".")
        found = functools.reduce(lambda o, part: getattr(o, part, None), path, namespace.get(owner))
        return found is torch.nn.CrossEntropyLoss or found is torch.nn.functional.cross_entropy

    nodes = list(ast.walk(forward))
    if any(
        "num_items_in_batch" in [getattr(n, k, None) for k in ("arg", "id", "value")] for n in nodes
    ):
        return  # remote code can divide by it outside the loss call
    own_mean = False
    for call in (node for node in nodes if isinstance(node, ast.Call)):
        name = getattr(call.func, "attr", getattr(call.func, "id", ""))
        if "loss" not in name.lower() and name != "cross_entropy":
            continue
        if any(isinstance(arg, ast.Starred) for arg in call.args):
            return
        if len(call.args) > {"CrossEntropyLoss": 1, "cross_entropy": 3}.get(name, len(call.args)):
            return
        for keyword in call.keywords:
            reduction = getattr(keyword.value, "value", None)
            if keyword.arg in (None, "size_average", "reduce") or (
                keyword.arg == "reduction" and reduction != "mean"
            ):
                return
        if name in ("CrossEntropyLoss", "cross_entropy", "loss_function"):
            if not is_known_loss(name, call.func):
                return
            own_mean = True
    if own_mean:
        state["accepts_loss_kwargs"] = state[guess] = False


@loads_without_network
def _cpu_load(
    *args,
    unsloth_tiled_mlp = False,
    **kwargs,
):
    handling = sys.exc_info()[1]
    if not kwargs.get("gguf_file"):
        try:
            return _cpu_from_pretrained(*args, unsloth_tiled_mlp = unsloth_tiled_mlp, **kwargs)
        except Exception as error:
            _raise_if_transformers_too_old(error, handling)  # the recorded GGUF retry could hide it
            from ._gguf_load import gguf_only_base_hint, recorded_gguf_retry_kwargs

            model_name = kwargs.get("model_name", args[0] if args else None)
            recorded = recorded_gguf_retry_kwargs(model_name, kwargs)
            if recorded is None:
                # As on GPU: the missing config.json error does not say to pass gguf_file.
                hint = (
                    gguf_only_base_hint(
                        os.fspath(model_name),
                        kwargs.get("token"),
                        kwargs.get("revision"),
                        kwargs.get("cache_dir"),
                        bool(kwargs.get("local_files_only")),
                    )
                    if isinstance(model_name, (str, os.PathLike))
                    else None
                )
                if hint is None or hint in str(error):
                    raise
                raise ValueError(hint) from error
        return FastLanguageModel.from_pretrained(
            *args, unsloth_tiled_mlp = unsloth_tiled_mlp, **recorded
        )
    # As on GPU: config, model and tokenizer share one parse of the GGUF's metadata.
    with _gguf_packed_module()._scanning_gguf_splits(), _gguf_packed_module()._gguf_metadata_memo():
        return _cpu_load_gguf(handling, *args, unsloth_tiled_mlp = unsloth_tiled_mlp, **kwargs)


def _cpu_load_gguf(
    handling,
    *args,
    unsloth_tiled_mlp = False,
    **kwargs,
):
    model_name = kwargs.get("model_name", args[0] if args else None)
    if not kwargs.get("gguf_packed") and isinstance(model_name, (str, os.PathLike)):
        from ._gguf_load import adapter_base

        where = {
            k: kwargs.get(k)
            for k in ("token", "revision", "cache_dir", "local_files_only", "subfolder")
        }
        hub = [where[k] for k in ("token", "revision", "cache_dir")]
        base = adapter_base(os.fspath(model_name), *hub, bool(where["local_files_only"]))
        kwargs = _gguf_packed_module().packed_kwargs_if_misread(
            os.fspath(model_name), kwargs, where, base
        )
    if kwargs.get("gguf_packed"):
        return _cpu_from_pretrained(*args, unsloth_tiled_mlp = unsloth_tiled_mlp, **kwargs)
    try:
        with _gguf_packed_module().reading_whole_gguf():
            return _cpu_from_pretrained(*args, unsloth_tiled_mlp = unsloth_tiled_mlp, **kwargs)
    except Exception as error:
        _raise_if_transformers_too_old(
            error, handling
        )  # before the packed retry: it cannot help either
        packed = _gguf_packed_module().gguf_packed_retry_kwargs(error, kwargs, handling)
        if packed is None:
            raise
    return _cpu_from_pretrained(*args, unsloth_tiled_mlp = unsloth_tiled_mlp, **packed)


@functools.lru_cache(maxsize = None)
def _zoo_takes_architecture_skip_modules():
    # An older unsloth_zoo would hand the kwarg to transformers, which refuses it.
    import inspect
    from unsloth_zoo.cpu import loader
    return (
        "architecture_skip_modules"
        in inspect.signature(loader.FastCPUModel.from_pretrained).parameters
    )


@functools.lru_cache(maxsize = None)
def _zoo_takes_rope_scaling_resolver():
    # An older unsloth_zoo would hand the kwarg to transformers, which refuses it.
    import inspect
    from unsloth_zoo.cpu import loader
    return (
        "rope_scaling_resolver" in inspect.signature(loader.FastCPUModel.from_pretrained).parameters
    )


def _cpu_rope_scaling_resolver(
    config,
    rope_scaling,
    max_seq_length,
    gguf_source = None,
):
    rope = _load_by_file("_rope_scaling", "models", "_rope_scaling.py")
    native_type = None
    window = getattr(config, "max_position_embeddings", None)
    if (
        gguf_source is not None
        and rope_scaling is None
        and isinstance(window, int)
        and isinstance(max_seq_length, int)
        and max_seq_length > window
    ):
        name, gguf_file, where = gguf_source
        native_type = _gguf_packed_module().gguf_native_rope_type(config, name, gguf_file, **where)
    overrides = rope.load_rope_overrides(config, rope_scaling, max_seq_length, native_type)
    if rope_scaling is None and "rope_scaling" in overrides:
        print(
            f"Unsloth (CPU): this model handles {config.max_position_embeddings} tokens; RoPE scaling of "
            f"{round(overrides['rope_scaling']['factor'], 3)} extends it to max_seq_length = {max_seq_length}."
        )
    return overrides


def _attach_inkling2_lora_targets(model):
    """Inkling 2's q/k/v/o_proj wrap .linear, which PEFT cannot target; expose the GPU loader's alias map."""
    config = getattr(model, "config", None)
    types_ = {getattr(config, "model_type", None)}
    text = getattr(config, "text_config", None)
    if text is not None:
        types_.add(getattr(text, "model_type", None))
    if not any(isinstance(t, str) and t.startswith("inkling2") for t in types_):
        return
    inkling2 = _load_by_file("_cpu_inkling2", "models", "inkling2.py")
    if inkling2.is_inkling2_config(config):
        type(model).unsloth_lora_target_modules = inkling2._unsloth_lora_target_modules


def _cpu_requested_float32(args, kwargs):
    dtype = args[2] if len(args) > 2 else kwargs.get("dtype")
    if dtype is None:
        dtype = kwargs.get("torch_dtype")
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype.removeprefix("torch."), None)
    return dtype is torch.float32


def _cpu_model_config(name, adapter_base, where):
    """config.json of the model, or of its adapter's base, as a dict (empty when it cannot be read), its name and hub options."""
    from transformers import PretrainedConfig

    where = {k: v for k, v in where.items() if v is not None}
    try:
        from unsloth_zoo.cpu.loader import _adapter_base_model
        from unsloth_zoo.vision_utils import _is_network_share

        name = os.fspath(name)
        if adapter_base is None and os.path.isdir(name):
            adapter_base = _adapter_base_model(name, None, None, subfolder = where.get("subfolder"))
        if adapter_base is not None:
            name = adapter_base[0]
            where.pop("subfolder", None)
            where["revision"] = adapter_base[1]
            if _is_network_share(str(name)):
                return {}, name, where
        return PretrainedConfig.get_config_dict(name, **where)[0], name, where
    except Exception:
        return {}, name, where  # the load itself reports it


def _refuse_cpu_nemochonk_full_finetuning(config, name, where):
    """As the GPU loaders: a converted or merged copy may have any name."""
    configuration = _import_without_triton("models.nemochonk.configuration").NemoChonkConfig
    _import_without_triton("models.nemochonk.convert").refuse_full_finetuning(
        name, configuration.from_dict(config), **where
    )


def _register_cpu_text_only_class(config):
    if config.get("model_type") == "glm5_next_text":
        _import_without_triton("models.gguf_packed_archs").glm5_next_causal_lm()
    elif config.get("model_type") == "muse_glimmer_text":
        _import_without_triton("models.muse_glimmer").muse_glimmer_causal_lm()


@contextlib.contextmanager
def _cpu_packed_experts(config):
    """Experts of an NVFP4 / MXFP8 checkpoint in 16-bit, as every other layer of it on CPU. Transformers has no
    converter for the experts of some models (Gemma 4 26B-A4B) and would leave them random."""
    quant = config.get("quantization_config") or (config.get("text_config") or {}).get(
        "quantization_config"
    )
    if (quant or {}).get("quant_method") == "fp8":
        _import_without_triton("models._fp8_turned_experts").install_fp8_turned_experts()
    if (quant or {}).get("quant_method") not in ("compressed-tensors", "compressed_tensors"):
        yield
        return
    loader = _import_without_triton("models.packed_expert_loader")
    env = loader.PACKED_EXPERTS_ENV
    if not loader.install_packed_expert_loading() or os.environ.get(env) is not None:
        yield
        return
    os.environ[env] = "0"
    try:
        yield
    finally:
        os.environ.pop(env, None)


def _cpu_from_pretrained(
    *args,
    unsloth_tiled_mlp = False,
    **kwargs,
):
    from .tiling import check_tiling_available, loader_tile_mlp

    check_tiling_available(unsloth_tiled_mlp)
    from ._gguf_load import require_gguf_package

    require_gguf_package(kwargs.get("gguf_file"))
    requested_name = kwargs.get("model_name", args[0] if args else None)
    if not kwargs.get("gguf_file") and names_nemochonk(requested_name):
        resolve_nemochonk = _import_without_triton("models.nemochonk").resolve_nemochonk
        hub_names = ("token", "revision", "cache_dir", "local_files_only")
        resolved_name = resolve_nemochonk(
            requested_name,
            *map(kwargs.get, hub_names),
            full_finetuning = kwargs.get("full_finetuning", False),
        )
        if resolved_name != requested_name:
            args, kwargs = args[1:], {**kwargs, "model_name": resolved_name, "revision": None}
    packed_load = _cpu_gguf_packed_load(kwargs, kwargs.get("model_name", args[0] if args else None))
    where = {
        k: kwargs.get(k)
        for k in ("revision", "token", "cache_dir", "local_files_only", "subfolder")
    }
    lora_init = _cpu_lora_init()
    lora_init.guard_copied_adapter_init()
    fast_pissa, adapter_base = _cpu_adapter_info(lora_init, args, kwargs)
    if kwargs.get("gguf_file") and adapter_base is not None:
        # The adapter's revision and subfolder do not locate the base GGUF.
        where.update(revision = adapter_base[1], subfolder = None)
    pissa_init = lora_init.fast_lora_init(force = True) if fast_pissa else contextlib.nullcontext()
    # A dense GGUF load builds its tokenizer from the same metadata: same pre-tokenizer splits as a packed one.
    tokenizer_overrides = (
        _gguf_packed_module()._extra_gguf_tokenizer_overrides()
        if packed_load is None and kwargs.get("gguf_file")
        else contextlib.nullcontext()
    )
    if _zoo_takes_architecture_skip_modules() and "architecture_skip_modules" not in kwargs:
        kwargs["architecture_skip_modules"] = _load_by_file(
            "_quantization_skip", "models", "_quantization_skip.py"
        )._architecture_skip_modules
    if _zoo_takes_rope_scaling_resolver() and "rope_scaling_resolver" not in kwargs:
        # The GPU loaders' RoPE handling (legacy "type", rope_theta on transformers 5, automatic scaling).
        kwargs["rope_scaling_resolver"] = _cpu_rope_scaling_resolver
        name = kwargs.get("model_name", args[0] if args else None)
        if adapter_base is not None:
            name = adapter_base[0]
        if kwargs.get("gguf_file") and isinstance(name, (str, os.PathLike)):
            kwargs["rope_scaling_resolver"] = functools.partial(
                _cpu_rope_scaling_resolver,
                gguf_source = (os.fspath(name), kwargs["gguf_file"], dict(where)),
            )
        # Without this fold, automatic linear scaling would replace a YaRN request in rope_parameters.
        if kwargs.get("rope_parameters") is not None:
            kwargs["rope_scaling"] = _load_by_file(
                "_rope_scaling", "models", "_rope_scaling.py"
            )._fold_rope_parameters(kwargs.get("rope_scaling"), kwargs)
    config = {}
    checks = _load_by_file("_cpu_missing_weights", "models", "_missing_weights.py")
    if not kwargs.get("gguf_file"):
        config, config_name, config_where = _cpu_model_config(
            kwargs.get("model_name", args[0] if args else None), adapter_base, where
        )
        if kwargs.get("full_finetuning") and config.get("model_type") == "nemochonk":
            _refuse_cpu_nemochonk_full_finetuning(config, config_name, config_where)
        _register_cpu_text_only_class(config)
        checks.stop_for_mlx_checkpoint(
            config.get("quantization_config"), config_name, where["token"]
        )
        _load_by_file("_model_repairs", "models", "_model_repairs.py").repair_model_type(
            config.get("model_type")
        )
    tokenizer_hub = contextlib.nullcontext()
    if kwargs.get("gguf_file"):
        tokenizer_hub = _gguf_packed_module()._gguf_tokenizer_hub(
            kwargs.get("model_name", args[0] if args else None),
            kwargs.get("token"),
            kwargs.get("local_files_only"),
            kwargs.get("cache_dir"),
        )
    packed_experts = (
        _cpu_packed_experts(config) if packed_load is None else contextlib.nullcontext()
    )
    with (
        packed_load or contextlib.nullcontext(),
        packed_experts,
        tokenizer_overrides,
        tokenizer_hub,
        pissa_init,
        checks.adapter_must_fit(kwargs.get("model_name", args[0] if args else None)),
    ):
        model, tokenizer = FastCPUModel.from_pretrained(*args, **kwargs)
    if getattr(model, "_unsloth_per_expert_checkpoint", False):
        _import_without_triton("models.packed_expert_loader").restore_expert_merges(model)
    if _cpu_requested_float32(args, kwargs):
        # Keep an explicit float32 request in float32; generated RL/SFT trainers would pick fp16 autocast on CPU.
        model._unsloth_user_float32 = True
    if packed_load is not None:
        _check_cpu_gguf_packed(model)
    _restore_cpu_gguf_rope(model, args, kwargs, where)
    if kwargs.get("gguf_file"):
        loaded = kwargs.get("model_name", args[0] if args else None)
        name = adapter_base[0] if adapter_base is not None else loaded
        _gguf_packed_module()._remember_gguf_load(
            model, kwargs["gguf_file"], where["subfolder"], name, where, tokenizer, loaded
        )
    if fast_pissa:
        lora_init.record_fast_pissa(model)
    # As the GPU loaders: transformers v5 can replace a byte-level pre-tokenizer, dropping every space and newline.
    tokenizer = _import_without_triton("tokenizer_utils")._repair_tokenizer_backend_from_json(
        tokenizer,
        cache_dir = kwargs.get("cache_dir"),
        revision = kwargs.get("revision"),
    )
    if kwargs.get("fix_tokenizer", True):
        folder = os.path.join(
            str(kwargs.get("model_name", args[0] if args else "")), where["subfolder"] or ""
        )
        # adapter_base is None for a folder.
        lora = adapter_base is not None or os.path.isfile(
            os.path.join(folder, "adapter_config.json")
        )
        tokenizer_utils = _import_without_triton("tokenizer_utils")
        with tokenizer_utils._loads_a_lora(lora):
            tokenizer = tokenizer_utils._repair_chat_template(tokenizer)
    _attach_inkling2_lora_targets(model)
    loader_tile_mlp(model, unsloth_tiled_mlp)
    _patch_cpu_rms_norms(model)
    keep_rope_out_of_ddp(model)
    _patch_cpu_mamba_lora(model)
    _report_cpu_memory("load", model)
    tokenizer = _import_without_triton("tokenizer_utils")._mark_inline_reasoning_split(tokenizer)
    return _attach_cpu_lora_gguf(model), tokenizer


FastModel = FastLanguageModel
FastTextModel = FastLanguageModel


class FastVisionModel(FastLanguageModel):
    @staticmethod
    def from_pretrained(*args, **kwargs):
        raise NotImplementedError(
            "Unsloth: vision / audio models are not supported on the CPU backend yet."
        )


def is_bfloat16_supported(including_emulation = False):
    return True if including_emulation else cpu_bf16_supported()


def is_vLLM_available():
    return False


def get_chat_template(*args, **kwargs):
    from .chat_templates import get_chat_template as _get_chat_template
    return _get_chat_template(*args, **kwargs)


def apply_chat_template(*args, **kwargs):
    from .chat_templates import apply_chat_template as _apply_chat_template
    return _apply_chat_template(*args, **kwargs)


def standardize_data_formats(*args, **kwargs):
    from unsloth_zoo.dataset_utils import standardize_data_formats as _standardize_data_formats
    return _standardize_data_formats(*args, **kwargs)


def standardize_sharegpt(*args, **kwargs):
    return standardize_data_formats(*args, **kwargs)


def train_on_responses_only(*args, **kwargs):
    from .chat_templates import train_on_responses_only as _train_on_responses_only
    if _train_on_responses_only is None:
        from unsloth_zoo.dataset_utils import train_on_responses_only as _train_on_responses_only
    return _train_on_responses_only(*args, **kwargs)


def check_dataset(*args, **kwargs):
    from .chat_templates import check_dataset as _check_dataset
    return _check_dataset(*args, **kwargs)


def to_sharegpt(*args, **kwargs):
    from .chat_templates import to_sharegpt as _to_sharegpt
    return _to_sharegpt(*args, **kwargs)


def add_new_tokens(*args, **kwargs):
    from unsloth_zoo.tokenizer_utils import add_new_tokens as _add_new_tokens
    return _add_new_tokens(*args, **kwargs)


def PatchDPOTrainer():
    """No-op like the GPU route: TRL's DPO / ORPO / CPO trainers run as is on CPU."""


def PatchKTOTrainer():
    """No-op like the GPU route: TRL's KTO trainer runs as is on CPU."""


try:
    from trl import SFTConfig as _SFTConfig, SFTTrainer as _SFTTrainer
except ImportError:
    # trl is not a default dependency on Apple Silicon: importing unsloth must still work there.
    class _SFTConfig:
        def __init__(self, *args, **kwargs):
            raise ImportError("Unsloth: CPU training needs TRL. Install it with `pip install trl`.")

    _SFTTrainer = _SFTConfig


try:
    from ._row_tools import patch_trl_row_tools
    patch_trl_row_tools()
    del patch_trl_row_tools
except ImportError:
    pass

_load_by_file("_token_budget", "utils", "token_budget.py").patch_length_grouped_samplers()


import unsloth.optimizers.muon  # noqa: E402,F401  (side effect: HfArgumentParser accepts --optim muon)
import unsloth.optimizers.adamw_4bit  # noqa: E402,F401


def _install_cpu_muon(config_cls = _SFTConfig):
    # Stock trl.SFTConfig rejects optim = "muon" on CPU; unsloth_zoo's CPU rounding covers torch AdamW only.
    import functools

    from unsloth.optimizers.muon import (
        _MUON_PLACEHOLDER,
        UnslothMuon,
        is_muon,
        is_muon_8bit,
        is_muon_marked,
        mark_muon,
    )

    # Check the __init__, not the class flag: dataclass subclasses (GKDConfig) inherit the flag, not the patch.
    if isinstance(config_cls, type) and not getattr(
        config_cls.__init__, "_unsloth_cpu_muon_init", False
    ):
        original_init = config_cls.__init__

        @functools.wraps(original_init)
        def __init__(self, *args, **kwargs):
            muon = is_muon(kwargs.get("optim", None))
            eight_bit = is_muon_8bit(kwargs.get("optim", None))
            if muon:
                kwargs["optim"] = _MUON_PLACEHOLDER
            original_init(self, *args, **kwargs)
            if muon or is_muon_marked(self):
                mark_muon(self, eight_bit = eight_bit)

        __init__._unsloth_cpu_muon_init = True
        config_cls.__init__ = __init__
        config_cls._unsloth_accepts_muon = True

    if config_cls is not _SFTConfig:
        return  # Trainer.create_optimizer is shared across configs.
    try:
        from transformers import Trainer
    except ImportError:
        return
    original = Trainer.create_optimizer
    if getattr(original, "_unsloth_cpu_muon", False):
        return

    @functools.wraps(original)
    def create_optimizer(self, *args, **kwargs):
        optimizer = original(self, *args, **kwargs)
        from unsloth.optimizers.bnb_module_overrides import hold_module_overrides_weakly

        hold_module_overrides_weakly()  # UNSLOTH_CPU_8BIT_OPTIMIZER=1 imports bitsandbytes only now
        inner, seen = optimizer, set()
        while hasattr(getattr(inner, "optimizer", None), "param_groups") and id(inner) not in seen:
            seen.add(id(inner))
            inner = inner.optimizer
        if inner is not None and type(inner) not in (torch.optim.AdamW, torch.optim.Adam):
            try:
                from unsloth.optimizers.bf16_stochastic_rounding import (
                    _kind,
                    _turned_off_in_optim_args,
                    _unsloth_model,
                    enable_bf16_stochastic_rounding,
                )
                kind = _kind(inner)
                if (
                    kind == "muon"
                    or (
                        kind in ("torchao", "bitsandbytes")
                        and _unsloth_model(getattr(self, "model", None))
                    )
                ) and not _turned_off_in_optim_args(getattr(self, "args", None)):
                    enable_bf16_stochastic_rounding(inner, seed = getattr(self.args, "seed", 3407))
            except Exception as exc:
                print(
                    f"Unsloth: bfloat16 stochastic rounding was not enabled for "
                    f"{type(inner).__name__} ({exc})."
                )
        return optimizer

    create_optimizer._unsloth_cpu_muon = True
    Trainer.create_optimizer = create_optimizer


_install_cpu_muon()


def _install_cpu_adamw_4bit(config_cls = _SFTConfig):
    # Stock trl.SFTConfig rejects optim = "adamw_4bit_unsloth": build with the placeholder, then mark, like UnslothTrainingArguments.
    import functools
    from types import SimpleNamespace

    from unsloth.optimizers.adamw_4bit import is_adamw_4bit, is_adamw_4bit_marked, mark_adamw_4bit

    if not isinstance(config_cls, type) or getattr(
        config_cls.__init__, "_unsloth_cpu_adamw_4bit_init", False
    ):
        return
    original_init = config_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        incoming = SimpleNamespace(
            optim = kwargs.get("optim", None), optim_args = kwargs.get("optim_args", None)
        )
        adamw_4bit = is_adamw_4bit(incoming.optim) or is_adamw_4bit_marked(incoming)
        if adamw_4bit:
            kwargs["optim"] = "adamw_torch"
        original_init(self, *args, **kwargs)
        if adamw_4bit:
            mark_adamw_4bit(self)

    __init__._unsloth_cpu_adamw_4bit_init = True
    config_cls.__init__ = __init__
    config_cls._unsloth_accepts_adamw_4bit = True  # also lets HfArgumentParser offer the name


_install_cpu_adamw_4bit()


def _install_cpu_max_steps_none(config_cls = _SFTConfig):
    import functools

    if not isinstance(config_cls, type) or getattr(
        config_cls.__init__, "_unsloth_max_steps_none", False
    ):
        return
    original_init = config_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        if "max_steps" in kwargs and kwargs["max_steps"] is None:
            kwargs["max_steps"] = -1
        original_init(self, *args, **kwargs)

    __init__._unsloth_max_steps_none = True
    config_cls.__init__ = __init__


_install_cpu_max_steps_none()


@dataclasses.dataclass(**_KW_ONLY)
class _CpuLrGroups:
    loraplus_lr_ratio: Optional[float] = None
    embedding_learning_rate: Optional[float] = None


def _install_cpu_lr_groups(config_cls = _SFTConfig):
    # Stock TRL configs refuse the LoRA+ / embedding lr keywords, so pop them before __init__ and set them after.
    import functools

    if not isinstance(config_cls, type) or getattr(
        config_cls.__init__, "_unsloth_lr_groups_init", False
    ):
        return
    original_init = config_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        extra = {
            key: kwargs.pop(key, None) for key in ("loraplus_lr_ratio", "embedding_learning_rate")
        }
        _check_loraplus_ratio(extra["loraplus_lr_ratio"])
        original_init(self, *args, **kwargs)
        for key, value in extra.items():
            # UnslothTrainingArguments sets its own before this runs: keep it unless a value came in here.
            if value is not None or not hasattr(self, key):
                setattr(self, key, value)

    __init__._unsloth_lr_groups_init = True
    config_cls.__init__ = __init__
    # Declared as fields: dataclasses.replace(), to_dict() and HfArgumentParser know nothing else.
    declared = getattr(config_cls, "__dataclass_fields__", {})
    fields = {k: v for k, v in _CpuLrGroups.__dataclass_fields__.items() if k not in declared}
    config_cls.__dataclass_fields__ = {**declared, **fields}
    # Python 3.14 keeps no __annotations__ in the class dict; 3.9 would return the parent's here.
    own = (
        config_cls.__annotations__
        if sys.version_info >= (3, 10)
        else config_cls.__dict__.get("__annotations__", {})
    )
    config_cls.__annotations__ = {**own, **dict.fromkeys(fields, Optional[float])}
    for key in fields:
        setattr(config_cls, key, None)


def _install_cpu_lr_groups_optimizer():
    import functools

    try:
        from transformers import Trainer
    except ImportError:
        return
    original = Trainer.create_optimizer
    if getattr(original, "_unsloth_cpu_lr_groups", False):
        return

    @functools.wraps(original)
    def create_optimizer(self, *args, **kwargs):
        training_args = getattr(self, "args", None)
        wants = (
            getattr(training_args, "loraplus_lr_ratio", None) is not None
            or getattr(training_args, "embedding_learning_rate", None) is not None
        )
        if (
            wants
            and getattr(self, "optimizer", None) is None
            and not isinstance(self, UnslothTrainer)
        ):
            return UnslothTrainer.create_optimizer(self, *args, **kwargs)
        return original(self, *args, **kwargs)

    create_optimizer._unsloth_cpu_lr_groups = True
    Trainer.create_optimizer = create_optimizer


_install_cpu_lr_groups()
_install_cpu_lr_groups_optimizer()


def _install_cpu_label_smoothing_shift(trainer_cls):
    import functools

    original = vars(trainer_cls).get("compute_loss")
    if original is None or getattr(original, "_unsloth_cpu_label_smoothing", False):
        return

    @functools.wraps(original)
    def compute_loss(self, model, inputs, *args, **kwargs):
        if getattr(self, "label_smoother", None) is None or "labels" not in inputs:
            return original(self, model, inputs, *args, **kwargs)
        smoothing = _load_by_file("_cpu_label_smoothing", "models", "fused_label_smoothing.py")
        return smoothing.shift_missed_label_smoothing(
            self,
            model,
            lambda: original(self, model, inputs, *args, **kwargs),
            args[1] if len(args) > 1 else kwargs.get("num_items_in_batch"),
        )

    compute_loss._unsloth_cpu_label_smoothing = True
    trainer_cls.compute_loss = compute_loss


try:
    from transformers import Trainer as _HFTrainer

    _install_cpu_label_smoothing_shift(_HFTrainer)
    _load_by_file(
        "_cpu_ddp_defaults", "models", "_ddp_defaults.py"
    ).patch_trainer_evaluation_before_train(_HFTrainer)
    del _HFTrainer
except ImportError:
    pass
_install_cpu_label_smoothing_shift(_SFTTrainer)


def _cpu_experimental_rl_config(name):
    if name == "ORPOConfig":
        from trl.experimental.orpo import ORPOConfig as config
    elif name == "CPOConfig":
        from trl.experimental.cpo import CPOConfig as config
    elif name == "GKDConfig":
        from trl.experimental.gkd import GKDConfig as config
    elif name == "OnlineDPOConfig":
        from trl.experimental.online_dpo import OnlineDPOConfig as config
    else:
        return None
    return config


def _cpu_rl_config(name):
    config = getattr(sys.modules.get("trl"), name, None)
    if config is None:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            config = _cpu_experimental_rl_config(name)
    return config


for _name in (
    "DPOConfig",
    "KTOConfig",
    "ORPOConfig",
    "CPOConfig",
    "GRPOConfig",
    "RLOOConfig",
    "RewardConfig",
    "DistillationConfig",
    "GKDConfig",
    "OnlineDPOConfig",
):
    try:
        _config = _cpu_rl_config(_name)
    except Exception:  # trl's lazy import of one config can fail on an optional dependency
        _config = None
    if isinstance(_config, type):
        _install_cpu_muon(_config)
        _install_cpu_adamw_4bit(_config)
        _install_cpu_max_steps_none(_config)
        _install_cpu_lr_groups(_config)
del (
    _name,
    _config,
    _cpu_rl_config,
    _cpu_experimental_rl_config,
    _install_cpu_muon,
    _install_cpu_adamw_4bit,
    _install_cpu_max_steps_none,
    _install_cpu_lr_groups,
    _install_cpu_lr_groups_optimizer,
)


class UnslothTrainingArguments(_SFTConfig):
    _unsloth_accepts_muon = True
    _unsloth_accepts_adamw_4bit = True

    def __init__(
        self,
        embedding_learning_rate = None,
        q_galore_config = None,
        *args,
        loraplus_lr_ratio = None,
        **kwargs,
    ):
        if q_galore_config is not None:
            raise NotImplementedError(
                "Unsloth: q_galore_config is not supported on the CPU backend."
            )
        if loraplus_lr_ratio is not None and not loraplus_lr_ratio > 0:
            raise ValueError(
                f"Unsloth: loraplus_lr_ratio must be a positive number, got {loraplus_lr_ratio!r}."
            )
        self.embedding_learning_rate = embedding_learning_rate
        self.loraplus_lr_ratio = loraplus_lr_ratio
        from unsloth.optimizers.muon import (
            _MUON_PLACEHOLDER,
            is_muon,
            is_muon_8bit,
            is_muon_marked,
            mark_muon,
            unmark_muon,
        )

        from unsloth.optimizers.adamw_4bit import (
            is_adamw_4bit,
            is_adamw_4bit_marked,
            mark_adamw_4bit,
            unmark_adamw_4bit,
        )

        from types import SimpleNamespace

        # Read the marker before super().__init__, where the CPU normalization turns adamw_torch into adamw_torch_fused.
        incoming = SimpleNamespace(
            optim = kwargs.get("optim", None), optim_args = kwargs.get("optim_args", None)
        )
        adamw_4bit = is_adamw_4bit(incoming.optim) or is_adamw_4bit_marked(incoming)
        if adamw_4bit:
            kwargs["optim"] = "adamw_torch"
        muon = is_muon(kwargs.get("optim", None))
        muon_8bit = is_muon_8bit(kwargs.get("optim", None))
        if muon:
            kwargs["optim"] = _MUON_PLACEHOLDER
        super().__init__(*args, **kwargs)
        if adamw_4bit or is_adamw_4bit_marked(self):
            mark_adamw_4bit(self)
        else:
            unmark_adamw_4bit(self)
        if muon or is_muon_marked(self):
            mark_muon(self, eight_bit = muon_8bit)
        else:
            unmark_muon(self)


def _parent_create_optimizer(trainer, *args, **kwargs):
    # super() would raise for trainers that are not an UnslothTrainer.
    if isinstance(trainer, UnslothTrainer):
        return super(UnslothTrainer, trainer).create_optimizer(*args, **kwargs)
    from transformers import Trainer

    # Unwrap our routing hook, or a frozen pipeline stage would be routed straight back here.
    method = Trainer.create_optimizer
    while getattr(method, "_unsloth_cpu_lr_groups", False) and hasattr(method, "__wrapped__"):
        method = method.__wrapped__
    return method(trainer, *args, **kwargs)


class UnslothTrainer(_SFTTrainer):
    def create_optimizer(self, *args, **kwargs):
        embedding_lr = getattr(self.args, "embedding_learning_rate", None)
        ratio = getattr(self.args, "loraplus_lr_ratio", None)
        if (embedding_lr is None and ratio is None) or self.optimizer is not None:
            return _parent_create_optimizer(self, *args, **kwargs)
        _check_loraplus_ratio(ratio)
        model = self.model
        # Pipeline parallel: this stage's parameters only (models/pp_env.py checked the whole model at init).
        pipeline_stage = self.__dict__.get("_unsloth_pipeline_parallel") is not None
        if pipeline_stage and not any(p.requires_grad for p in model.parameters()):
            # A frozen stage (adapters on later layers only) keeps the stock empty groups.
            return _parent_create_optimizer(self, *args, **kwargs)
        decay = set(self.get_decay_parameter_names(model))
        custom = getattr(self, "optimizer_cls_and_kwargs", None)
        if custom is not None:
            optimizer_cls, optimizer_kwargs = custom[0], dict(custom[1])
        else:
            optimizer_cls, optimizer_kwargs = _SFTTrainer.get_optimizer_cls_and_kwargs(
                self.args, model
            )
        if any(key in optimizer_kwargs for key in ("params", "model", "optimizer_dict")):
            raise NotImplementedError(
                "Unsloth: embedding_learning_rate / loraplus_lr_ratio cannot be combined with "
                f"optim = {self.args.optim!r} on CPU."
            )
        getter_ids = set()
        modules = [
            getattr(model, getter, lambda: None)()
            for getter in ("get_input_embeddings", "get_output_embeddings")
        ]
        for owner in (model, getattr(getattr(model, "base_model", None), "model", None)):
            modules.append(getattr(owner, "lm_head", None))
        for module in modules:
            # A trainable_token_indices wrapper's .weight is a merged copy, never a parameter: skip building it.
            weight = getattr(module, "weight", None) if _token_rows(module) is None else None
            if weight is not None:
                getter_ids.add(id(weight))
        # LoRA+ alone keeps the GPU's plain embedding split (by name or getter) at the base rate.
        split_embeddings = embedding_lr is not None
        row_ids = _trainable_token_row_ids(model) if split_embeddings else set()
        factor_ids = _input_embedding_lora_ids(model) if split_embeddings else set()
        embedding_ids = getter_ids | _embedding_module_weight_ids(model) | row_ids | factor_ids
        lora_b_ids = set()
        groups, previous_groups, module_groups = {}, {}, {}
        row_groups = {}
        layout_changed = False
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            is_embedding = id(param) in embedding_ids
            was_embedding = (
                name.endswith("modules_to_save.default.weight") or id(param) in getter_ids
            )
            if not split_embeddings:
                is_embedding = was_embedding
            if ratio is not None and not is_embedding and ".lora_B." in name:
                lora_b_ids.add(id(param))
            decays = name in decay
            groups.setdefault((is_embedding, decays), []).append(param)
            previous_groups.setdefault((was_embedding, decays), []).append(param)
            # The layout before token rows took embedding_learning_rate (module_identity checkpoints).
            by_rows = is_embedding and id(param) not in factor_ids
            by_module = by_rows and id(param) not in row_ids
            module_groups.setdefault((by_module, decays), []).append(param)
            if factor_ids and row_ids:
                row_groups.setdefault((by_rows, decays), []).append(param)
            layout_changed |= is_embedding != was_embedding

        if ratio is not None and not lora_b_ids and not pipeline_stage:
            raise ValueError(
                "Unsloth: loraplus_lr_ratio was set but no trainable LoRA B parameter was found, "
                "so LoRA+ would do nothing. Add LoRA adapters with get_peft_model, or drop loraplus_lr_ratio."
            )
        lr = optimizer_kwargs.get("lr", self.args.learning_rate)
        if embedding_lr is None:
            embedding_lr = lr

        def layout(groups):
            # Match the GPU optimizer's param-group order: base, LoRA+ B factors, embeddings; decay first.
            result = []
            for is_embedding, plus, group_lr in (
                (False, False, lr),
                (False, True, lr * (ratio or 1.0)),
                (True, False, embedding_lr),
            ):
                for decays in (True, False):
                    params = [
                        param
                        for param in groups.get((is_embedding, decays), ())
                        if (id(param) in lora_b_ids) is plus
                    ]
                    if params:
                        result.append(
                            {
                                "params": params,
                                "lr": group_lr,
                                "weight_decay": self.args.weight_decay if decays else 0.0,
                            }
                        )
            return result

        grouped = layout(groups)
        if layout_changed:
            marker = _TOKEN_ROWS_SPLIT if row_ids else _MODULE_IDENTITY_SPLIT
            if factor_ids:
                marker = _EMBEDDING_LORA_SPLIT
            for group in grouped:
                group[_EMBEDDING_SPLIT_MARKER] = marker
        self.optimizer = optimizer_cls(grouped, **optimizer_kwargs)
        # Trainer.create_optimizer skips its embedding override once self.optimizer exists; mirror unsloth/trainer.py.
        if "bitsandbytes" in str(optimizer_cls) and optimizer_kwargs.get("optim_bits", None) == 8:
            import bitsandbytes
            manager = bitsandbytes.optim.GlobalOptimManager.get_instance()
            for module in model.modules():
                if isinstance(module, torch.nn.Embedding):
                    manager.register_module_override(module, "weight", {"optim_bits": 32})
        if layout_changed:
            previous_layout = _group_layout(layout(previous_groups))
            previous_layouts = {None: previous_layout, True: previous_layout}
            if row_ids and factor_ids:
                previous_layouts[_TOKEN_ROWS_SPLIT] = _group_layout(layout(row_groups))
            if row_ids or factor_ids:
                previous_layouts[_MODULE_IDENTITY_SPLIT] = _group_layout(layout(module_groups))
            _install_legacy_resume(self.optimizer, previous_layouts = previous_layouts)
        # bf16 stochastic rounding is enabled by the parent call below, not here.
        return _parent_create_optimizer(self, *args, **kwargs)

    def create_scheduler(
        self,
        num_training_steps,
        optimizer = None,
    ):
        scheduler = super().create_scheduler(num_training_steps, optimizer)
        return _install_legacy_scheduler_resume(scheduler, optimizer or self.optimizer)


class UnslothVisionDataCollator:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "Unsloth: vision / audio models are not supported on the CPU backend yet."
        )


def _install_cpu_trainer_module():
    # `from unsloth.trainer import ...` would otherwise load unsloth/trainer.py and the GPU kernel stack.
    import sys
    import types
    import importlib.machinery

    module_name = __name__.rsplit(".", 1)[0] + ".trainer"
    trainer = types.ModuleType(module_name)
    trainer.__package__ = module_name.rsplit(".", 1)[0]
    trainer.__spec__ = importlib.machinery.ModuleSpec(module_name, loader = None)
    trainer.UnslothTrainer = UnslothTrainer
    trainer.UnslothTrainingArguments = UnslothTrainingArguments
    trainer.UnslothVisionDataCollator = UnslothVisionDataCollator
    sys.modules[module_name] = trainer
    package = sys.modules.get(trainer.__package__)
    if package is not None:
        setattr(package, "trainer", trainer)


_install_cpu_trainer_module()
del _install_cpu_trainer_module


def _cpu_cp_config(args, kwargs):
    if "args" in kwargs:
        return kwargs["args"]
    # The config is not always second: DPOTrainer(model, ref_model, args), GRPOTrainer(model, reward_funcs, args).
    for item in args[1:]:
        if hasattr(item, "context_parallel_size"):
            return item
    return args[1] if len(args) > 1 else None


def _cpu_config_cp_size(args, kwargs):
    size = getattr(_cpu_cp_config(args, kwargs), "context_parallel_size", None)
    if "context_parallel_size" in kwargs:
        size = kwargs["context_parallel_size"]
    if isinstance(size, int) and not isinstance(size, bool) and size > 1:
        return size
    return None


def _cpu_cp_sft_trainer(trainer_cls) -> bool:
    """SFTTrainer and subclasses, but not TRL trainers built on it: GKDTrainer's teacher would stay unsharded."""
    return (
        isinstance(_SFTTrainer, type)
        and issubclass(trainer_cls, _SFTTrainer)
        and not any(
            klass is not _SFTTrainer and (klass.__module__ or "").split(".")[0] == "trl"
            for klass in trainer_cls.__mro__
            if issubclass(klass, _SFTTrainer)
        )
    )


def _refuse_cpu_cp(trainer_cls, size):
    raise NotImplementedError(
        f"Unsloth: context_parallel_size = {size} was requested for {trainer_cls.__name__}, but on the CPU backend "
        "context parallelism is supported with SFTTrainer / UnslothTrainer only; every rank would otherwise train "
        "on the whole sequence as plain data parallel. Use SFTTrainer, run DPO / GRPO context parallelism on GPUs, "
        "or set context_parallel_size = 1."
    )


def _cpu_cp_requested(args, kwargs) -> bool:
    from .parallel_env import env_cp_size

    if env_cp_size() > 1:
        from .context_parallel import _pipeline_owns_cp
        if _pipeline_owns_cp():
            return False
    config = _cpu_cp_config(args, kwargs)
    size = getattr(config, "context_parallel_size", None)
    if "context_parallel_size" in kwargs:
        # The keyword wins over the config, and None opts out like 1 (context_parallel.patch_sft_trainer).
        size = kwargs["context_parallel_size"]
    if isinstance(size, int) and not isinstance(size, bool) and size > 1:
        return True
    return env_cp_size() > 1


def _cpu_ulysses_collate(collator, examples):
    # Module-level, not a closure: the partial over it must pickle for spawn DataLoader workers.
    from .utils.packing import _mask_padding_free_boundary_labels

    if not collator.padding_free:
        # pack_dataset rows keep seq_lengths with packing=False; the collator is shared with eval, so copy, don't mutate.
        if "seq_lengths" not in examples[0]:
            return type(collator).torch_call(collator, examples)
        from dataclasses import replace
        from unsloth_zoo.cpu.trainer import cpu_packing_supported

        # Stale seq_lengths (truncate_dataset or in-collator truncation) would misplace boundaries: use the plain path.
        limit = getattr(collator, "max_length", None)
        if not cpu_packing_supported() or any(
            sum(row["seq_lengths"]) != len(row["input_ids"])
            or (limit is not None and len(row["input_ids"]) > limit)
            for row in examples
        ):
            return type(collator).torch_call(collator, examples)
        collator = replace(collator, padding_free = True)
    batch = type(collator).torch_call(collator, examples)
    if "seq_lengths" in examples[0]:
        lengths = [n for row in examples for n in row["seq_lengths"]]
    else:
        lengths = [len(row["input_ids"]) for row in examples]
    batch["packed_seq_lengths"] = torch.tensor(lengths, dtype = torch.int32)
    _mask_padding_free_boundary_labels(batch)
    return batch


def _install_cpu_repeat_sampler_resume(cls):
    # The CPU backend runs stock TRL, bypassing the generated trainers' epoch hook.
    original = getattr(cls, "get_train_dataloader", None)
    if original is None or getattr(original, "_unsloth_cpu_repeat_resume", False):
        return

    @functools.wraps(original)
    def get_train_dataloader(self, *args, **kwargs):
        loader = original(self, *args, **kwargs)
        batch = getattr(loader, "batch_sampler", None)
        if batch is None or hasattr(batch, "set_epoch"):
            return loader
        inner = getattr(batch, "batch_sampler", None)
        sampler = getattr(batch if inner is None else inner, "sampler", None)
        if sampler is None or hasattr(sampler, "_unsloth_tp_set_epoch"):
            return loader
        helper = _load_by_file("_cpu_repeat_sampler", "utils", "repeat_sampler.py")
        helper.make_repeat_sampler_resumable(sampler)
        return helper.forward_repeat_sampler_set_epoch(loader)

    get_train_dataloader._unsloth_cpu_repeat_resume = True
    cls.get_train_dataloader = get_train_dataloader


def _install_cpu_single_bos_prompts(cls):
    original = getattr(cls, "_tokenize_prompts", None)
    if original is None or getattr(original, "_unsloth_single_bos", False):
        return
    tokenize_prompts = _load_by_file("_cpu_single_bos", "utils", "single_bos.py").tokenize_prompts
    turn = getattr(cls, "_generate_single_turn", None)
    rest = (
        (None, {})
        if turn is None or "multimodal_fields" in inspect.signature(turn).parameters
        else (None,)
    )

    @functools.wraps(original)
    def _tokenize_prompts(self, prompts):
        if not prompts or not isinstance(prompts[0], str):
            return original(self, prompts)
        ids = tokenize_prompts(self.processing_class, prompts, return_tensors = None, padding = False)
        return (ids["input_ids"], *rest)

    _tokenize_prompts._unsloth_single_bos = True
    cls._tokenize_prompts = _tokenize_prompts


# install_cpu_training_defaults already imported the available preference trainers.
for _kind in ("GRPO", "RLOO"):
    _module = sys.modules.get(f"trl.trainer.{_kind.lower()}_trainer")
    _install_cpu_repeat_sampler_resume(getattr(_module, f"{_kind}Trainer", None))
    _install_cpu_single_bos_prompts(getattr(_module, f"{_kind}Trainer", None))
del _kind, _module
try:
    # The defaults above import it only with TRL >= 1.18; TRL < 1.10 has none.
    from trl.trainer.distillation_trainer import DistillationTrainer as _distillation_trainer
except Exception:
    pass
else:
    _install_cpu_repeat_sampler_resume(_distillation_trainer)
    del _distillation_trainer


from ._kto_row_order import shuffle_rows_of_trl_kto

shuffle_rows_of_trl_kto()
del shuffle_rows_of_trl_kto

# The GPU route checks in the __init__ it generates (models/rl.py).
from .import_fixes import name_empty_train_dataset

for _kind in ("DPO", "KTO", "GRPO", "RLOO"):
    _module = sys.modules.get(f"trl.trainer.{_kind.lower()}_trainer")
    name_empty_train_dataset(getattr(_module, f"{_kind}Trainer", None))
name_empty_train_dataset(None if _SFTTrainer is _SFTConfig else _SFTTrainer)
del _kind, _module, name_empty_train_dataset


@contextlib.contextmanager
def _plain_cpu_device(args):
    """transformers 4.x loads the optimizer of a multi-process run to args.device, here "cpu:0", which torch cannot."""
    device = getattr(args, "device", None)
    if getattr(device, "type", None) != "cpu" or device.index is None:
        yield
        return
    # The second name is the cache of transformers' own cached_property, used before 4.57.
    names = ("_setup_devices", "__cached__setup_devices")
    cached = next((name for name in names if name in vars(args)), None)
    if cached is None:
        yield
        return
    vars(args)[cached] = torch.device("cpu")
    try:
        yield
    finally:
        vars(args)[cached] = device


def _install_cpu_parallel_resume_guard():
    # Refuses a plain resume from unsloth_tp/ or unsloth_ep/ shards, where stock Trainer silently restarts AdamW.
    try:
        from transformers import Trainer
    except ImportError:
        return
    original = getattr(Trainer, "_load_optimizer_and_scheduler", None)
    if original is None or getattr(original, "_unsloth_cpu_resume_guard", False):
        return

    @functools.wraps(original)
    def _load_optimizer_and_scheduler(self, checkpoint, *args, **kwargs):
        if (
            checkpoint is not None
            and getattr(self, "optimizer", None) is not None
            and not getattr(self, "is_deepspeed_enabled", False)
            and not getattr(self, "is_fsdp_enabled", False)
            and not os.path.isfile(os.path.join(checkpoint, "optimizer.pt"))
            and any(
                os.path.isdir(os.path.join(checkpoint, d)) for d in ("unsloth_tp", "unsloth_ep")
            )
        ):
            adafactor = _import_without_triton("models.adafactor_sharded")
            adafactor.refuse_adafactor_on_another_layout(self, checkpoint)
            raise RuntimeError(
                f"Unsloth: {checkpoint} was written under tensor / pipeline / expert parallel without the "
                "1-GPU optimizer.pt, so its optimizer state only resumes on the layout it was saved on. "
                "Resume with the same UNSLOTH_TP_SIZE / UNSLOTH_PP_SIZE / UNSLOTH_EP_SIZE and process "
                "count, or save there with UNSLOTH_PORTABLE_RESUME=1. To start a new run from these "
                "weights, load the checkpoint with from_pretrained and train without resume_from_checkpoint."
            )
        if (
            checkpoint is not None
            and getattr(self, "optimizer", None) is not None
            and not self.__dict__.get("_unsloth_portable_resume")
        ):
            # EP optimizer.pt is keyed by name; read positionally, rank 0's expert moments go to the wrong parameters.
            try:
                installed = _import_without_triton(
                    "models.portable_resume"
                ).install_portable_resume(self)
            except Exception as e:
                print(f"Unsloth: layout-portable resume not installed ({e}).")
                installed = False
            if installed:
                return self._load_optimizer_and_scheduler(checkpoint, *args, **kwargs)
        with _plain_cpu_device(self.args):
            return original(self, checkpoint, *args, **kwargs)

    _load_optimizer_and_scheduler._unsloth_cpu_resume_guard = True
    Trainer._load_optimizer_and_scheduler = _load_optimizer_and_scheduler

    add = Trainer.add_callback
    _SYNC_REF_TRAINER_MODULES = tuple(
        f"trl.trainer.{name}_trainer" for name in ("dpo", "kto", "grpo", "rloo")
    )
    # Generated trainers (unsloth_compiled_cache) replace the TRL class and live in their own module.
    _SYNC_REF_GENERATED_TRAINERS = (
        "_UnslothDPOTrainer",
        "_UnslothKTOTrainer",
        "_UnslothGRPOTrainer",
        "_UnslothRLOOTrainer",
    )

    @functools.wraps(add)
    def add_callback(self, callback):
        result = add(self, callback)
        if (
            type(callback).__name__ == "SyncRefModelCallback"
            and type(callback).__module__ == "trl.trainer.callbacks"
            and any(
                c.__module__ in _SYNC_REF_TRAINER_MODULES
                or c.__name__ in _SYNC_REF_GENERATED_TRAINERS
                for c in type(self).__mro__
            )
            and getattr(self.args, "sync_ref_model", False)
            and callback.ref_model is not None
            and callback.ref_model is getattr(self, "ref_model", None)
        ):
            portable = _import_without_triton("models.portable_resume")
            if not portable._sharded_trainer(self):
                # Install the optimizer loader first so it stays inside the reference loader.
                portable.install_portable_resume(self)
                _import_without_triton("models.fsdp2_native")._checkpoint_synced_reference(
                    self, callback.ref_model
                )
        return result

    Trainer.add_callback = add_callback


_install_cpu_parallel_resume_guard()
del _install_cpu_parallel_resume_guard


def _install_cpu_ademamix_layout_record():
    # Records the row absmax1 layout of CPU AdEMAMix 8-bit checkpoints, so a CUDA resume does not read it as flat.
    try:
        from transformers import Trainer
    except ImportError:
        return
    save = getattr(Trainer, "_save_optimizer_and_scheduler", None)
    if save is None or getattr(save, "_unsloth_cpu_layout_record", False):
        return

    @functools.wraps(save)
    def _save_optimizer_and_scheduler(self, *args, **kwargs):
        # Importing unsloth.models here would make later saves rewrite a stock PEFT Llama 4 expert LoRA.
        inner = getattr(self, "optimizer", None)
        while isinstance(getattr(inner, "optimizer", None), torch.optim.Optimizer):
            inner = inner.optimizer
        register = getattr(inner, "register_state_dict_post_hook", None)
        if getattr(inner, "optimizer_name", None) != "ademamix" or register is None:
            return save(self, *args, **kwargs)
        module = _import_without_triton("models.fsdp2_bnb_optim")
        handle = register(module.ademamix_layout_hook)
        try:
            return save(self, *args, **kwargs)
        finally:
            handle.remove()

    _save_optimizer_and_scheduler._unsloth_cpu_layout_record = True
    Trainer._save_optimizer_and_scheduler = _save_optimizer_and_scheduler


_install_cpu_ademamix_layout_record()
del _install_cpu_ademamix_layout_record


def _checkpoint_lora_is_float32(checkpoint):
    path = os.path.join(checkpoint, "adapter_model.safetensors")
    if not os.path.isfile(path):
        return False
    try:
        from safetensors import safe_open
        with safe_open(path, framework = "pt") as f:
            for key in f.keys():
                if ".lora_" in key:
                    return f.get_slice(key).get_dtype() == "F32"
    except Exception:
        return False
    return False


def _install_cpu_float32_lora_resume():
    # bf16 lora_dtype runs save float32 adapters; reloading them into bf16 params rounds updates away.
    try:
        from transformers import Trainer
    except ImportError:
        return
    load = getattr(Trainer, "_load_from_checkpoint", None)
    if load is None or getattr(load, "_unsloth_cpu_float32_lora", False):
        return

    @functools.wraps(load)
    def _load_from_checkpoint(
        self,
        resume_from_checkpoint,
        model = None,
        *args,
        **kwargs,
    ):
        target = self.model if model is None else model
        marked = any(
            vars(c).get("_unsloth_cpu_lora_dtype", None) is torch.bfloat16
            for c in (target, getattr(target, "base_model", None))
            if c is not None and hasattr(c, "__dict__")
        )
        if (
            marked
            and isinstance(resume_from_checkpoint, (str, os.PathLike))
            and _checkpoint_lora_is_float32(resume_from_checkpoint)
        ):
            from unsloth_zoo.cpu.loader import _cast_lora_adapters
            _cast_lora_adapters(target, torch.float32)
        return load(self, resume_from_checkpoint, model, *args, **kwargs)

    _load_from_checkpoint._unsloth_cpu_float32_lora = True
    Trainer._load_from_checkpoint = _load_from_checkpoint


_install_cpu_float32_lora_resume()
del _install_cpu_float32_lora_resume


def _cpu_router_collate(collator, examples):
    # A real attention_mask would disable packed-document isolation.
    batch = type(collator).torch_call(collator, examples)
    if "attention_mask" not in batch:
        lengths = [len(row["input_ids"]) for row in examples]
        if collator.padding_free:
            lengths = [sum(lengths)]
        width = batch["input_ids"].shape[1]
        # Every batch carries the key: Accelerate's dispatch_batches concatenates by the first batch's keys.
        batch["_unsloth_router_mask"] = torch.arange(width) < torch.tensor(lengths)[:, None]
    return batch


def _cpu_pack_short_convs(args, kwargs):
    # Before unsloth_zoo's probe: stock LFM2 torch convs mix packed examples and would turn packing off.
    model = kwargs.get("model", args[0] if args else None)
    config = kwargs.get("args", args[1] if len(args) > 1 else None)
    if not (getattr(config, "packing", False) or getattr(config, "padding_free", False)):
        return
    if not isinstance(model, torch.nn.Module) or not any(
        "ShortConv" in type(m).__name__ for m in model.modules()
    ):
        return
    from .utils.packing import _iter_stateful_mixers, patch_hybrid_linear_attention_varlen

    if all(kind == "short_conv" for _, kind in _iter_stateful_mixers(model)):
        patch_hybrid_linear_attention_varlen(model)


def _install_cpu_context_parallel():
    # context_parallel loads the GPU model stack, so import it only when a trainer requests it.
    import functools

    trainer_cls = _SFTTrainer
    if not isinstance(trainer_cls, type) or trainer_cls is _SFTConfig:
        return  # TRL missing: the stub already raises
    original_init = trainer_cls.__init__
    cp_keys = (
        "context_parallel_size",
        "context_parallel_backend",
        "context_parallel_rotate_method",
    )
    cp_defaults = (1, "auto", "allgather")
    config_init = _SFTConfig.__init__
    config_fields = getattr(_SFTConfig, "__dataclass_fields__", {})

    @functools.wraps(config_init)
    def config_with_cp_fields(self, *args, **kwargs):
        # Stock TRL lacks the GPU route's CP fields (same defaults); validated when a trainer requests CP.
        cp = {
            key: kwargs.pop(key, default)
            for key, default in zip(cp_keys, cp_defaults)
            if key not in config_fields
        }
        config_init(self, *args, **kwargs)
        for key, value in cp.items():
            setattr(self, key, value)

    _SFTConfig.__init__ = config_with_cp_fields

    # GPU scripts pass CP fields to DPOConfig / GRPOConfig, even at size 1.
    import trl

    for name in ("DPOConfig", "GRPOConfig"):
        try:
            rl_config = getattr(trl, name, None)
        except Exception:  # trl's lazy import of one config can fail on an optional dependency
            rl_config = None
        if not isinstance(rl_config, type) or "context_parallel_size" in getattr(
            rl_config, "__dataclass_fields__", {}
        ):
            continue
        rl_init = rl_config.__init__

        def rl_config_with_cp_fields(
            self,
            *args,
            _init = rl_init,
            **kwargs,
        ):
            cp = {key: kwargs.pop(key, default) for key, default in zip(cp_keys, cp_defaults)}
            _init(self, *args, **kwargs)
            for key, value in cp.items():
                setattr(self, key, value)

        functools.update_wrapper(rl_config_with_cp_fields, rl_init)
        rl_config.__init__ = rl_config_with_cp_fields

    try:
        from transformers import Trainer as _Trainer
    except ImportError:
        _Trainer = None
    if isinstance(_Trainer, type):
        trainer_init = _Trainer.__init__

        @functools.wraps(trainer_init)
        def refuse_non_sft_cp(self, *args, **kwargs):
            if not _cpu_cp_sft_trainer(type(self)):
                size = _cpu_config_cp_size(args, kwargs)
                if size is not None:
                    _refuse_cpu_cp(type(self), size)
            return trainer_init(self, *args, **kwargs)

        _Trainer.__init__ = refuse_non_sft_cp
    state = {}

    @functools.wraps(original_init)
    def cp_fields_into_config(self, *args, **kwargs):
        # Stock TRL rejects CP kwargs (the GPU route's SFTConfig declares them), so move them onto the config.
        cp = {key: kwargs.pop(key) for key in cp_keys if key in kwargs}
        config = kwargs["args"] if "args" in kwargs else (args[1] if len(args) > 1 else None)
        if config is not None:
            for key, value in cp.items():
                setattr(config, key, value)
        result = original_init(self, *args, **kwargs)
        # TRL's to_dict() rebuild drops these non-dataclass fields: restore them on self.args before the CP manager.
        resolved = getattr(self, "args", None)
        if config is not None and resolved is not None and resolved is not config:
            for key in cp_keys:
                if hasattr(config, key):
                    setattr(resolved, key, getattr(config, key))
        return result

    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        requested = _cpu_cp_requested(args, kwargs)
        if not _cpu_cp_sft_trainer(type(self)):
            size = _cpu_config_cp_size(args, kwargs)
            if size is not None:
                _refuse_cpu_cp(type(self), size)
            requested = False
        if requested and "init" not in state:
            current = trainer_cls.__init__
            trainer_cls.__init__ = (
                cp_fields_into_config  # patch_sft_trainer wraps the class's __init__
            )
            try:
                from .context_parallel import patch_sft_trainer
                patch_sft_trainer()
                state["init"] = trainer_cls.__init__
            except Exception as error:
                raise RuntimeError(
                    "Unsloth: context parallelism was requested (context_parallel_size > 1 or "
                    "UNSLOTH_CP_SIZE / UNSLOTH_PARALLEL cp), but it could not be set up on the CPU backend: "
                    f"{type(error).__name__}: {error}. Unset it to train without context parallelism."
                ) from error
            finally:
                trainer_cls.__init__ = current
        init = state.get("init")
        if init is None:
            # context_parallel_size = 1 / None opts out, but stock TRL still rejects the keyword.
            init = cp_fields_into_config if any(key in kwargs for key in cp_keys) else original_init
        if not requested:
            _cpu_pack_short_convs(args, kwargs)
        init(self, *args, **kwargs)
        manager = getattr(self, "_context_parallel_manager", None)
        ulysses = manager is not None and manager.backend == "ulysses"
        model = getattr(self, "model", None)
        model_config = getattr(model, "config", None)
        aux = manager is None and (
            getattr(self, "aux_loss_enabled", False)
            or getattr(
                getattr(model_config, "text_config", None) or model_config,
                "output_router_logits",
                False,
            )
        )
        if ulysses or aux:
            collator = getattr(self, "data_collator", None)
            config = getattr(self, "args", None)
            bfd = getattr(config, "packing", False) and getattr(
                config, "packing_strategy", None
            ) in ("bfd", "bfd_split")
            if ulysses or bfd or getattr(collator, "padding_free", False):
                try:
                    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
                except ImportError:
                    DataCollatorForLanguageModeling = None
                if (
                    DataCollatorForLanguageModeling is not None
                    and type(collator) is DataCollatorForLanguageModeling
                    and "torch_call" not in vars(collator)
                ):
                    if ulysses:
                        # TRL >= 1.x keeps attention-only BFD rows apart; Ulysses needs one flattened row with lengths.
                        if bfd:
                            collator.padding_free = True
                        collator.torch_call = functools.partial(_cpu_ulysses_collate, collator)
                    else:
                        router = _load_by_file(
                            "models._cpu_router_aux", "models", "moe_router_aux.py"
                        )
                        if router.install_packed_router_aux_mask(model, cpu = True):
                            collator.torch_call = functools.partial(_cpu_router_collate, collator)
        if os.environ.get("UNSLOTH_MEMORY_REPORT", "0") != "0":
            try:
                _cpu_run_report().install_memory_report(self, cpu = True)
            except Exception:
                pass
        # A config TRL rebuilt from to_dict() loses CP attributes set on it.
        if (
            requested
            and init
            is not cp_fields_into_config  # else an outer, hand-installed patch owns the check
            and getattr(self, "_context_parallel_manager", None) is None
        ):
            raise RuntimeError(
                "Unsloth: context parallelism was requested but the trainer did not set it up on the CPU "
                "backend (pass a trl.SFTConfig as args); refusing to train without it."
            )

    trainer_cls.__init__ = __init__


_install_cpu_context_parallel()
del _install_cpu_context_parallel


def _load_dataprep(name: str):
    # By file: dataprep/__init__ also imports synthetic.py, which needs a GPU device type.
    import sys
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent / "dataprep" / f"{name}.py"
    module_name = f"{__name__.rsplit('.', 1)[0]}._cpu_{name}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    # Registered so pickle (spawn workers, datasets num_proc) can import the classes back.
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


_raw_text = _load_dataprep("raw_text")
RawTextDataLoader = _raw_text.RawTextDataLoader
TextPreprocessor = _raw_text.TextPreprocessor
load_ebook_dataset = _load_dataprep("ebooks").load_ebook_dataset
load_pretokenized_dataset = _load_dataprep("pretokenized").load_pretokenized_dataset
del _raw_text, _load_dataprep

__all__ = [
    "FastLanguageModel",
    "FastModel",
    "FastTextModel",
    "FastVisionModel",
    "is_bfloat16_supported",
    "is_vLLM_available",
    "get_chat_template",
    "apply_chat_template",
    "standardize_data_formats",
    "standardize_sharegpt",
    "train_on_responses_only",
    "check_dataset",
    "to_sharegpt",
    "add_new_tokens",
    "PatchDPOTrainer",
    "PatchKTOTrainer",
    "UnslothTrainer",
    "UnslothTrainingArguments",
    "UnslothVisionDataCollator",
    "RawTextDataLoader",
    "TextPreprocessor",
    "load_ebook_dataset",
    "load_pretokenized_dataset",
    "DEVICE_TYPE",
    "DEVICE_TYPE_TORCH",
    "DEVICE_COUNT",
    "__version__",
]
