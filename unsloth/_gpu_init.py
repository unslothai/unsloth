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

import warnings, importlib, sys
from packaging.version import Version
import os, re, subprocess, inspect, functools
import numpy as np

os.environ["UNSLOTH_IS_PRESENT"] = "1"

critical_modules = ["trl", "transformers", "peft"]
already_imported = [mod for mod in critical_modules if mod in sys.modules]

from .import_fixes import (
    fix_message_factory_issue,
    patch_torch_missing_attribute_error,
    check_triton_py_ssize_t_clean,
    check_python_headers_for_triton,
    fix_triton_module_cache_python_key,
    check_transformers_prequantized_vlm_quant_state,
    fix_torch_check_is_size,
    settle_mkl_vector_math,
    fix_torchao_torch_symbol_skew,
    fix_torchao_pytree_register_constant,
    disable_unloadable_mslk,
    disable_torchao_if_torch_too_old,
    propagate_torchao_fix_to_subprocesses,
    check_fbgemm_gpu_version,
    check_transformers_dependency_versions,
    disable_broken_causal_conv1d,
    disable_broken_vllm,
    configure_amdgpu_asic_id_table_path,
    fix_bitsandbytes_rocm_arch_detection,
    torchvision_compatibility_check,
    disable_torchaudio_if_cuda_mismatched,
    fix_diffusers_warnings,
    fix_huggingface_hub,
    fix_broken_hf_xet_wheel,
)

# Redirect a read-only Hugging Face cache before anything below imports huggingface_hub /
# transformers / vllm (disable_broken_vllm probes `import vllm`, check_fbgemm_gpu_version imports
# transformers, fix_huggingface_hub imports huggingface_hub), any of which would freeze Hub's
# cache constants with the un-redirected paths. hf_cache.py is stdlib-only, so it loads straight
# from unsloth_zoo_downloads (or, on older zoo, its file) without the full unsloth_zoo init.
try:
    try:
        from unsloth_zoo_downloads.hf_cache import redirect_hf_cache_if_readonly as _redirect
    except ImportError:
        import importlib.util as _importlib_util
        from pathlib import Path as _Path

        _redirect = None
        _zoo_spec = _importlib_util.find_spec("unsloth_zoo")
        if _zoo_spec is not None and _zoo_spec.origin:
            _hf_cache_file = _Path(_zoo_spec.origin).with_name("hf_cache.py")
            if _hf_cache_file.is_file():
                _hf_cache_spec = _importlib_util.spec_from_file_location(
                    "unsloth_zoo._early_hf_cache", _hf_cache_file
                )
                _hf_cache = _importlib_util.module_from_spec(_hf_cache_spec)
                _hf_cache_spec.loader.exec_module(_hf_cache)
                _redirect = _hf_cache.redirect_hf_cache_if_readonly
                del _hf_cache, _hf_cache_spec
            del _hf_cache_file
        del _zoo_spec, _importlib_util, _Path
    if _redirect is not None:
        _redirect()
    del _redirect
except Exception:
    pass

# Before anything imports huggingface_hub, which freezes HF_HUB_DISABLE_XET at import time.
fix_broken_hf_xet_wheel()
# Must precede the first `import torch`: it sets AMDGPU_ASIC_ID_TABLE_PATH, read when libdrm loads.
configure_amdgpu_asic_id_table_path()
# Must precede the fixes below and `import unsloth_zoo`: they import transformers, which raises bare AttributeError if newer than torch.
# It imports torch, which is why the ROCm table above comes first.
patch_torch_missing_attribute_error()
# Must precede `import unsloth_zoo` below, which imports bnb on ROCm.
fix_bitsandbytes_rocm_arch_detection()
# Torch-only, so it can run first; torchao 0.18 on torch < 2.10 needs it before any torchao import.
fix_torchao_torch_symbol_skew()
# Same skew for torchao 0.17+ on torch 2.6 (no pytree register_constant).
fix_torchao_pytree_register_constant()
# Before anything imports transformers -> torchao, which imports mslk unguarded.
disable_unloadable_mslk()
# Before unsloth_zoo and transformers (and vllm, below): real torchao on a torch without torch.distributed.
from ._torchao_nodist import fix_torchao_without_torch_distributed

fix_torchao_without_torch_distributed()
del fix_torchao_without_torch_distributed
# After the torchao shims, before transformers imports torchao: a torchao too new for this torch reads as absent.
disable_torchao_if_torch_too_old()
disable_broken_causal_conv1d()
disable_broken_vllm()
fix_message_factory_issue()
fix_torch_check_is_size()
settle_mkl_vector_math()
# The fixes above cover only this process; vLLM's architecture inspector is a subprocess that imports torchao and hits the same ImportError.
propagate_torchao_fix_to_subprocesses()
# Warn, do not raise: this only adds the correct remedy just before transformers prints its misleading one.
check_transformers_dependency_versions()
# Same reason: nothing has failed yet, and a run that launches no Triton kernel never will.
check_triton_py_ssize_t_clean()
# Before the model load: without Python.h the first Triton kernel fails after it.
check_python_headers_for_triton()
# Before triton's driver first compiles and caches cuda_utils (#2760).
fix_triton_module_cache_python_key()
# Before unsloth_zoo and every kernel module ask whether Triton is there.
from ._triton_off import switch_off as _triton_switch_off

_TRITON_OFF = _triton_switch_off()
del _triton_switch_off
check_fbgemm_gpu_version()
torchvision_compatibility_check()
# Before `import unsloth_zoo`: its patches import torchaudio via transformers, and a broken
# torchaudio would fail the whole import before the later fixes run.
disable_torchaudio_if_cuda_mismatched()
fix_diffusers_warnings()
fix_huggingface_hub()
del configure_amdgpu_asic_id_table_path
del fix_bitsandbytes_rocm_arch_detection
del disable_broken_causal_conv1d
del disable_broken_vllm
del fix_message_factory_issue
del patch_torch_missing_attribute_error
del fix_torch_check_is_size
del settle_mkl_vector_math
del fix_torchao_torch_symbol_skew
del fix_torchao_pytree_register_constant
del disable_unloadable_mslk
del disable_torchao_if_torch_too_old
del propagate_torchao_fix_to_subprocesses
del check_fbgemm_gpu_version
del check_transformers_dependency_versions
del check_triton_py_ssize_t_clean
del check_python_headers_for_triton
del fix_triton_module_cache_python_key
del torchvision_compatibility_check
del fix_diffusers_warnings
del fix_huggingface_hub
del fix_broken_hf_xet_wheel

# If imported before Unsloth, the unpatched versions run, risking OOM or slower training.
if already_imported:
    # stacklevel=2 points the warning at the user's import line
    warnings.warn(
        f"WARNING: Unsloth should be imported before [{', '.join(already_imported)}] "
        f"to ensure all optimizations are applied. Your code may run slower or encounter "
        f"memory issues without these optimizations.\n\n"
        f"Please restructure your imports with 'import unsloth' at the top of your file.",
        stacklevel = 2,
    )
del already_imported, critical_modules

# Pin BNB_ROCM_VERSION before bitsandbytes is first imported (`import unsloth_zoo` below pulls it in on ROCm hosts).
from .import_fixes import maybe_set_windows_rocm_bnb_version

maybe_set_windows_rocm_bnb_version()
del maybe_set_windows_rocm_bnb_version

# Multi-GPU is not yet supported (beta available on request).

# Fixes https://github.com/unslothai/unsloth/issues/1266
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

# docker --gpus sets NVIDIA_VISIBLE_DEVICES but not CUDA_VISIBLE_DEVICES, so Inductor compile workers miss the pinned GPU.
# Only for pinned ids, not all/none/void/empty. Opt out with UNSLOTH_FORCE_SINGLE_COMPILE_WORKER=0.
_nvd = os.environ.get("NVIDIA_VISIBLE_DEVICES", "").strip().lower()
_cgroup_pinned = _nvd not in ("", "all", "none", "void")
if (
    os.environ.get("UNSLOTH_FORCE_SINGLE_COMPILE_WORKER", "auto") != "0"
    and _cgroup_pinned
    and "CUDA_VISIBLE_DEVICES" not in os.environ
):
    # honour an existing thread count, but always plant the sentinel
    if os.environ.get("TORCHINDUCTOR_COMPILE_THREADS") in (None, "", "1"):
        os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
        os.environ["UNSLOTH_FORCE_SINGLE_COMPILE_WORKER"] = "1"
del _nvd, _cgroup_pinned


from importlib.metadata import version as importlib_version
from importlib.metadata import PackageNotFoundError


def _nvidia_smi_gpu_name():
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output = True,
            text = True,
            # A UnicodeDecodeError here would replace the original error.
            errors = "replace",
            timeout = 5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if smi.returncode != 0 or not smi.stdout.strip():
        return None
    return smi.stdout.strip().splitlines()[0].strip()


def _nvidia_smi_driver_cuda():
    """(newest CUDA the driver supports or None, [compute capability per GPU] or [] if any row is unreadable)."""

    def read(argv):
        try:
            smi = subprocess.run(argv, capture_output = True, text = True, errors = "replace", timeout = 5)
        except (OSError, subprocess.SubprocessError):
            return ""
        return (smi.stdout or "") if smi.returncode == 0 else ""

    # Drivers from r610 print "CUDA UMD Version".
    found = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", read(["nvidia-smi"]))
    driver = (int(found.group(1)), int(found.group(2))) if found else None
    capabilities = []
    for row in read(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]
    ).splitlines():
        found = re.fullmatch(r"(\d+)\.(\d+)", row.strip())
        if found is None:
            return driver, []
        capabilities.append((int(found.group(1)), int(found.group(2))))
    return driver, capabilities


# CUDA indexes each torch minor is published on for both Linux x86_64 and Windows x64, newest first
# (download.pytorch.org/whl, checked 2026-12). A minor not listed gets no guessed command.
_TORCH_CUDA_INDEXES = {
    (2, 6): ((12, 6), (12, 4), (11, 8)),
    (2, 7): ((12, 8), (12, 6), (11, 8)),
    (2, 8): ((12, 9), (12, 8), (12, 6)),
    (2, 9): ((13, 0), (12, 8), (12, 6)),
    (2, 10): ((13, 0), (12, 8), (12, 6)),
    (2, 11): ((13, 0), (12, 8), (12, 6)),
    (2, 12): ((13, 2), (13, 0), (12, 6)),
    (2, 13): ((13, 2), (13, 0), (12, 6)),
    (2, 14): ((13, 2), (13, 0), (12, 6)),
    (2, 15): ((13, 4), (13, 2)),
    # Not cu135: it has no torchaudio for torch 2.16, so the command would fail.
    (2, 16): ((13, 4), (13, 2)),
}


def _cuda_torch_install_hint(torch_build):
    """Reinstall advice for a CPU-only torch wheel, or "" when the build is not one.

    Prints a command only when it is known to work: x86_64 / AMD64, every GPU Turing or newer
    (older cards' coverage varies per release and OS), Blackwell on cu128+ (pytorch
    .ci/manywheel/build_cuda.sh), and a driver of the same CUDA major (minor-version compatibility).
    """
    import platform

    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)([^+]*)\+cpu(?:\..*)?", torch_build or "")
    if match is None:
        return ""
    release = torch_build.split("+", 1)[0]
    driver, capabilities = _nvidia_smi_driver_cuda()
    driver_note = (
        "" if driver is None else f" (the NVIDIA driver supports CUDA {driver[0]}.{driver[1]})"
    )
    link_only = (
        f"\nThis is a CPU-only PyTorch wheel. To train on the GPU, reinstall torch from a CUDA index "
        f"listed at https://pytorch.org/get-started/locally/{driver_note}."
    )
    tags = _TORCH_CUDA_INDEXES.get((int(match.group(1)), int(match.group(2))))
    if (
        tags is None
        or match.group(4)
        or platform.machine().lower() not in ("x86_64", "amd64")
        or not capabilities
    ):
        return link_only
    if min(capabilities) < (7, 5):
        sm = ", ".join(f"sm_{x}{y}" for x, y in sorted(set(capabilities)))
        return link_only + f" Pre-Turing GPUs ({sm}) are only in some older CUDA builds."
    if max(capabilities) >= (10, 0):
        tags = [t for t in tags if t >= (12, 8)]
    if not tags:
        return (
            f"\nThis is a CPU-only PyTorch wheel, and no CUDA build of torch {release} supports Blackwell "
            f"GPUs: install torch 2.7 or newer from https://pytorch.org/get-started/locally/."
        )
    usable = [t for t in tags if driver is None or t <= driver] or [
        t for t in tags if driver is not None and t[0] == driver[0]
    ]
    if not usable:
        return (
            f"\nThis is a CPU-only PyTorch wheel, and no CUDA build of torch {release} runs on this "
            f"driver{driver_note}: update the NVIDIA driver, then reinstall torch from a CUDA index."
        )
    tag = "cu{}{}".format(*usable[0])
    index = f"https://download.pytorch.org/whl/{tag}"
    # Companions unpinned: a leftover version may not exist on this index; torch's pin picks theirs.
    packages = [f"torch=={release}+{tag}"]
    try:
        from importlib.metadata import version as _dist_version
        for name in ("torchvision", "torchaudio"):
            try:
                _dist_version(name)
                packages.append(name)
            except Exception:
                pass
    except Exception:
        pass
    packages = " ".join(packages)
    if sys.platform == "win32":
        exe = sys.executable
        # PowerShell parses a leading quoted string as a value, not a command: it needs the call operator.
        pip_exe = f'& "{exe}"' if any(c.isspace() for c in exe) else exe
        uv_exe = f'"{exe}"'
    else:
        import shlex
        pip_exe = uv_exe = shlex.quote(sys.executable)
    return (
        f"\nThis is a CPU-only PyTorch wheel. To train on the GPU, reinstall a CUDA build:\n"
        f"    {pip_exe} -m pip install --force-reinstall {packages} --index-url {index}\n"
        f"or, in a uv environment:\n"
        f"    uv pip install --python {uv_exe} --reinstall {packages} --index {index}"
    )


def _reraise_device_type_error_with_gpu_hint(exception):
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    # Zoo's error lists AMD, so match "ROCm" only; empty or "-1" mask hides GPUs on purpose.
    if "ROCm" in str(exception) or (mask is not None and "".join(mask.split()) in ("", "-1")):
        raise exception
    gpu_name = _nvidia_smi_gpu_name()
    if gpu_name is None:
        raise exception
    try:
        import torch as _torch
        torch_build = _torch.__version__  # local tag names the build: +cpu, +cu128, +rocm6.4, +xpu
    except Exception:
        torch_build = "unknown"
    mask_note = "" if mask is None else f", CUDA_VISIBLE_DEVICES={mask!r}"
    raise NotImplementedError(
        f"Unsloth: nvidia-smi sees {gpu_name} but torch.cuda.is_available() is False "
        f"(torch {torch_build}{mask_note}). PyTorch likely does not match this "
        f"machine; reinstall it for {sys.executable} per "
        f"https://github.com/unslothai/unsloth#-install"
        f"{_cuda_torch_install_hint(torch_build)}\n"
        f"To train on the CPU on purpose, set UNSLOTH_FORCE_CPU=1 (or CUDA_VISIBLE_DEVICES=-1) before "
        f"importing unsloth. In Windows PowerShell 5.1, $env:CUDA_VISIBLE_DEVICES = '' deletes the "
        f"variable instead of hiding the GPU, so use '-1' there."
    ) from exception


try:
    unsloth_zoo_version = importlib_version("unsloth_zoo")
    if Version(unsloth_zoo_version) < Version("2026.8.15"):
        print(
            "Unsloth: Please update Unsloth and Unsloth-Zoo to the latest version!\n"
            "Do this via `pip install --upgrade --force-reinstall --no-cache-dir --no-deps unsloth unsloth_zoo`"
        )
    _restore_nccl_debug = None
    if os.environ.get("UNSLOTH_DEBUG_DISTRIBUTED"):
        # unsloth_zoo's logging switches reset NCCL_DEBUG to WARN on import.
        from .distributed_debug import keep_debug_nccl_env
        _restore_nccl_debug = keep_debug_nccl_env()
        del keep_debug_nccl_env
    from .parallel_env import (
        ALLOCATOR_ENV as _ALLOCATOR_ENV,
        apply_late_allocator_env,
        cuda_started,
    )

    _allocator_env_before = {k: os.environ.get(k) for k in _ALLOCATOR_ENV}
    # Zoo sets allocator env before CUDA starts; torchrun ranks > 0 bind early and miss them.
    _cuda_started_before = cuda_started()
    import unsloth_zoo

    if _cuda_started_before:
        apply_late_allocator_env(_allocator_env_before)
    del (
        _ALLOCATOR_ENV,
        _allocator_env_before,
        _cuda_started_before,
        apply_late_allocator_env,
        cuda_started,
    )

    if _restore_nccl_debug is not None:
        _restore_nccl_debug()
    del _restore_nccl_debug
except PackageNotFoundError:
    raise ImportError(
        f"Unsloth: Please install unsloth_zoo via `pip install unsloth_zoo` then retry!"
    )
except NotImplementedError as device_type_error:
    _reraise_device_type_error_with_gpu_hint(device_type_error)
except:
    raise
del PackageNotFoundError, importlib_version

# No accelerator at all: zoo chose its CPU backend and skipped every GPU patch. Stop here, before
# any CUDA/Triton work, and let __init__ load the CPU backend instead (as the MLX branch does).
if unsloth_zoo.__dict__.get("_IS_CPU_BACKEND", False):
    from . import _CPUBackendSelected
    raise _CPUBackendSelected()

try:
    import torch
except ModuleNotFoundError:
    raise ImportError(
        "Unsloth: Pytorch is not installed. Go to https://pytorch.org/.\n"
        "We have some installation instructions on our Github page."
    )
except:
    raise

try:
    from .import_fixes import fix_torch_compiler_disable_unless_decode
    fix_torch_compiler_disable_unless_decode()
    del fix_torch_compiler_disable_unless_decode
except Exception:
    pass

# Re-assert after unsloth_zoo's patch_torch_compile, which historically popped
# TORCHINDUCTOR_COMPILE_THREADS.
if os.environ.get("UNSLOTH_FORCE_SINGLE_COMPILE_WORKER", "0") == "1":
    try:
        from unsloth_zoo.torch_config import set_torch_config
        set_torch_config(torch._inductor.config, "compile_threads", 1)
    except Exception:
        try:
            torch._inductor.config.compile_threads = 1
        except Exception:
            pass
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"

    def _force_single_compile_worker_in_zoo():
        setattr(
            importlib.import_module("unsloth_zoo.temporary_patches.common"),
            "determine_compile_threads",
            lambda: 1,
        )
        # Zoo's options dicts outrank the env var; rewrite in place (shared by identity).
        for module in list(sys.modules.values()):
            name = getattr(module, "__name__", "")
            if name != "unsloth_zoo" and not name.startswith("unsloth_zoo."):
                continue
            try:
                values = list(vars(module).values())
            except Exception:
                continue
            for value in values:
                if isinstance(value, dict) and "compile_threads" in value:
                    value["compile_threads"] = 1

    try:
        _force_single_compile_worker_in_zoo()
    except Exception:
        pass
    del _force_single_compile_worker_in_zoo

from unsloth_zoo.device_type import (
    is_hip,
    get_device_type,
    DEVICE_TYPE,
    DEVICE_TYPE_TORCH,
    DEVICE_COUNT,
    ALLOW_PREQUANTIZED_MODELS,
)

# UNSLOTH_ZOO_DISABLE_GPU_INIT makes zoo answer "cpu", so unsloth's own check raises instead.
try:
    from .device_type import (
        arch_lacks_bf16,
        arch_lacks_buffer_ops,
        apply_gfx101x_triton_workaround,
        cuda_bf16_capability,
        cuda_order_mismatch_names,
        distributed_launch,
        hip_current_arch,
        hip_visible_archs,
        xpu_supports_native_bf16,
        zoo_shares_xpu_bf16,
    )
except NotImplementedError as device_type_error:
    _reraise_device_type_error_with_gpu_hint(device_type_error)
del (
    _reraise_device_type_error_with_gpu_hint,
    _nvidia_smi_gpu_name,
    _nvidia_smi_driver_cuda,
    _cuda_torch_install_hint,
    _TORCH_CUDA_INDEXES,
)

from .import_fixes import (
    fix_transformers5_bare_annotation_configs,
    fix_transformers5_legacy_config_types,
    fix_transformers_config_commit_hash,
    fix_transformers5_image_processing_reexports,
    fix_transformers_composite_prefix_renaming,
    fix_transformers_bnb_prequantized_save,
    fix_transformers_fully_masked_rows,
    fix_transformers_flash_attention_mrope_packed_sequence,
    fix_transformers_flash_attention_mrope_packed_rows,
    fix_transformers_untrusted_config_fields,
    fix_transformers_chat_template_path_traversal,
    fix_transformers_tokenizer_config_vocab_file_override,
    fix_transformers_mistral_regex_hub_error,
    fix_transformers_chunked_mask_block_sequence_ids,
    fix_transformers_flex_mask_graph_breaks,
    fix_transformers_longcat_lsa_config,
    fix_transformers_rope_scaling_drops_theta,
    fix_transformers_fp8_modulelist_experts,
    fix_transformers_fp8_unscaled_checkpoint_linears,
    fix_transformers_bnb_dense_checkpoint_linears,
    fix_transformers_quantizer_unquantized_converters,
    fix_transformers_awq_gptqmodel_meta_import,
    fix_transformers_validate_rope_ignore_keys,
    fix_transformers5_remote_code_legacy_defaults,
    fix_transformers_config_only_remote_code,
    fix_transformers_remote_rope_scaling_none,
    fix_torch_jit_script_removed,
    fix_transformers_is_torch_fx_available,
    fix_transformers5_remote_code_model_api,
    fix_xformers_performance_issue,
    fix_flash_attn_4_namespace_shadow,
    fix_vllm_aimv2_issue,
    fix_vllm_lora_tokenizer_module,
    fix_vllm_weight_transfer_module,
    fix_torchao_nf4tensor_move,
    fix_compressed_tensors_activation_quant_gradient,
    fix_compressed_tensors_kv_cache_in_training,
    fix_compressed_tensors_model_setup,
    fix_torchao_safe_int_mm_repr_probe,
    check_vllm_torch_sm100_compatibility,
    fix_vllm_guided_decoding_params,
    fix_vllm_pdl_blackwell,
    fix_cudnn_sdpa_d256_masked_backward,
    fix_cudnn_sdpa_backward_grad_layout,
    fix_cudnn_sdpa_known_bad_shapes,
    fix_rocm_windows_fused_sdpa,
    fix_rocm_wide_head_sdpa,
    raise_open_file_limit,
    fix_triton_compiled_kernel_missing_attrs,
    fix_dynamo_config_thread_visibility,
    fix_inductor_reduction_readback_race,
    fix_inductor_triton_wrapper_eager_vals,
    fix_flex_attention_eager_saved_tensor_hooks,
    patch_trunc_normal_precision_issue,
    ignore_logger_messages,
    patch_ipykernel_hf_xet,
    patch_trackio,
    patch_datasets,
    patch_psutil_cpu_freq,
    patch_enable_input_require_grads,
    patch_unsafe_trainer_rng_load,
    patch_peft_bin_load_old_torch,
    patch_torch_export_pt2_unsafe_load,
    fix_openenv_no_vllm,
    patch_openspiel_env_async,
    fix_executorch,
    patch_vllm_for_notebooks,
    patch_torchcodec_audio_decoder,
    disable_torchcodec_if_broken,
    disable_broken_wandb,
    fix_accelerate_dtensor_check_without_torch_distributed,
    fix_trl_vllm_ascend,
    fix_peft_transformers_tensor_parallel_import_compat,
    fix_peft_transformers_weight_conversion_import,
    patch_peft_weight_converter_compatibility,
    patch_peft_float8_adapter_upcast,
    patch_peft_shared_active_adapter,
    patch_peft_lora_only_bias,
    fix_peft_stale_torchao_import_error,
    fix_peft_torchao_missing_tensor_subclass,
    fix_transformers_torchao_buffer_init,
    fix_transformers_torchao_checkpoint_message,
    patch_accelerate_recursively_apply,
)

fix_transformers5_legacy_config_types()
# transformers >= 5.18 no longer stamps config._commit_hash; Unsloth pins loads and probes to it.
fix_transformers_config_commit_hash()
# Must run first: guards PretrainedConfig before vLLM defines its config classes.
fix_transformers5_bare_annotation_configs()
# Probe-gated: no-op unless SDPA gets a query row that attends to nothing; runs before model imports so plain generate is covered.
fix_transformers_fully_masked_rows()
fix_transformers_flash_attention_mrope_packed_sequence()
fix_transformers_flash_attention_mrope_packed_rows()
fix_transformers_chunked_mask_block_sequence_ids()
fix_transformers_flex_mask_graph_breaks()
# Config and path-traversal patches; no-ops once
# transformers carries the fix; before any config or tokenizer loads.
fix_transformers_untrusted_config_fields()
fix_transformers_chat_template_path_traversal()
fix_transformers_tokenizer_config_vocab_file_override()
fix_transformers_mistral_regex_hub_error()
# Probe-gated: no-ops unless this transformers merges a submodule's own prefix renaming into a
# composite model's conversion mapping. Ordered here, before anything loads a checkpoint, so a
# plain transformers.from_pretrained in the same process keeps its bitsandbytes quant_state too.
fix_transformers_composite_prefix_renaming()
fix_transformers_bnb_prequantized_save()
# After the repair above, never before it, and this is the ONLY call: on exactly the releases
# the repair covers, warning first tells users to downgrade away from a version that now works,
# and a second call cannot retract a warning already logged. The check reads the live attribute,
# so a repair that declined to install still warns. Being this late also keeps it below
# `disable_torchaudio_if_cuda_mismatched`, which matters because this is the only check here
# that IMPORTS transformers rather than reading its metadata.
# A run that loads no pre-quantized multimodal checkpoint never fails either way.
check_transformers_prequantized_vlm_quant_state()
del check_transformers_prequantized_vlm_quant_state
# Probe-gated: no-op unless assigning config.rope_scaling drops the RoPE base; must run before configs exist so llama.py retry keeps it.
fix_transformers_rope_scaling_drops_theta()
fix_transformers_fp8_modulelist_experts()
fix_transformers_fp8_unscaled_checkpoint_linears()
fix_transformers_bnb_dense_checkpoint_linears()
fix_transformers_quantizer_unquantized_converters()
fix_transformers_awq_gptqmodel_meta_import()
fix_transformers_validate_rope_ignore_keys()
fix_transformers5_remote_code_legacy_defaults()
fix_transformers_config_only_remote_code()
fix_transformers_longcat_lsa_config()
# Remote code written for 4.x reads plain RoPE as rope_scaling None and imports is_torch_fx_available.
fix_transformers_remote_rope_scaling_none()
fix_torch_jit_script_removed()
fix_transformers_is_torch_fx_available()
# Probe-gated and lazy: only wraps get_class_in_module.
fix_transformers5_image_processing_reexports()
fix_transformers5_remote_code_model_api()
fix_xformers_performance_issue()
# Must run AFTER fix_xformers_performance_issue (it rewrites xformers' cutlass.py on disk) and
# BEFORE models/_utils.py imports xformers.ops.
fix_flash_attn_4_namespace_shadow()
fix_vllm_aimv2_issue()
fix_vllm_lora_tokenizer_module()
fix_vllm_weight_transfer_module()
# torchao 0.18.0 moved nf4tensor; torchtune (via xcodec2) imports the old path. Lazy alias.
fix_torchao_nf4tensor_move()
fix_compressed_tensors_activation_quant_gradient()
fix_compressed_tensors_kv_cache_in_training()
fix_compressed_tensors_model_setup()
fix_torchao_safe_int_mm_repr_probe()
# Check vLLM + torch < 2.9.0 + SM100 compatibility BEFORE importing vLLM
check_vllm_torch_sm100_compatibility()
fix_vllm_guided_decoding_params()
fix_trl_vllm_ascend()
fix_vllm_pdl_blackwell()
fix_cudnn_sdpa_d256_masked_backward()
fix_cudnn_sdpa_backward_grad_layout()
# torch 2.11 - 2.14 cuDNN SDPA bugs fixed by cuDNN 9.26 / torch 2.15 (pytorch#193893, #196678).
fix_cudnn_sdpa_known_bad_shapes()
# Windows ROCm only, probe-gated: fused attention fails on every call there (gfx1151, torch 2.11).
fix_rocm_windows_fused_sdpa()
# Windows ROCm, and gfx11 cards on Linux: fused SDPA miscomputes heads wider than 256 (Gemma 4 global layers).
fix_rocm_wide_head_sdpa()
raise_open_file_limit()
fix_triton_compiled_kernel_missing_attrs()
from .torch_native_fallback import fix_torch_native_triton_fallback

fix_torch_native_triton_fallback()
# Must run before unsloth_zoo's patch_torch_compile and the gpt-oss patches raise the dynamo
# recompile limits, so those settings reach the autograd worker threads on torch >= 2.12.
fix_dynamo_config_thread_visibility()
fix_inductor_reduction_readback_race()
# torch < 2.13: dynamic-shape Triton kernel decomposition assertion (Gemma2 GEGLU under block compile).
fix_inductor_triton_wrapper_eager_vals()
# Eager flex_attention inside a non-reentrant checkpoint (DDP) restarted the layer's recompute mid forward.
fix_flex_attention_eager_saved_tensor_hooks()
patch_trunc_normal_precision_issue()
ignore_logger_messages()
patch_ipykernel_hf_xet()
patch_trackio()
patch_datasets()
# Apple Silicon M4+ only: psutil <= 7.2.2 reads the clock 1000x too small.
patch_psutil_cpu_freq()
patch_enable_input_require_grads()
patch_unsafe_trainer_rng_load()
patch_torch_export_pt2_unsafe_load()
fix_openenv_no_vllm()
patch_openspiel_env_async()
fix_executorch()
patch_vllm_for_notebooks()
patch_torchcodec_audio_decoder()
disable_torchcodec_if_broken()
disable_broken_wandb()
# After unsloth_zoo, whose ROCm torchao loader must be in place before accelerate is imported.
fix_accelerate_dtensor_check_without_torch_distributed()
# Must run before patch_peft_weight_converter_compatibility: it stubs the transformers v5
# submodules peft 0.19.x imports, so the next patch can wrap build_peft_weight_mapping instead of
# being swallowed by its ImportError.
fix_peft_transformers_tensor_parallel_import_compat()
fix_peft_transformers_weight_conversion_import()
patch_peft_weight_converter_compatibility()
patch_peft_float8_adapter_upcast()
patch_peft_shared_active_adapter()
patch_peft_lora_only_bias()
# After peft is importable, so the already-bound is_torchao_available in peft.tuners.lora.torchao is
# replaced too, not just import_utils'.
fix_peft_stale_torchao_import_error()
# peft.tuners.lora.model imported dispatch_torchao by value, so both copies must be replaced.
fix_peft_torchao_missing_tensor_subclass()
fix_transformers_torchao_buffer_init()
fix_transformers_torchao_checkpoint_message()
# After the PEFT import shims above: on an import failure the guard would silently not install.
patch_peft_bin_load_old_torch()
patch_accelerate_recursively_apply()

del fix_transformers5_bare_annotation_configs
del fix_transformers5_legacy_config_types
del fix_transformers_config_commit_hash
del fix_transformers_untrusted_config_fields
del fix_transformers_chat_template_path_traversal
del fix_transformers_tokenizer_config_vocab_file_override
del fix_transformers_mistral_regex_hub_error
del fix_transformers_rope_scaling_drops_theta
del fix_transformers_bnb_prequantized_save
del fix_transformers_fp8_modulelist_experts
del fix_transformers_fp8_unscaled_checkpoint_linears
del fix_transformers_bnb_dense_checkpoint_linears
del fix_transformers_quantizer_unquantized_converters
del fix_transformers_awq_gptqmodel_meta_import
del fix_transformers_validate_rope_ignore_keys
del fix_transformers_longcat_lsa_config
del fix_transformers_remote_rope_scaling_none
del fix_torch_jit_script_removed
del fix_transformers_is_torch_fx_available
del fix_transformers5_remote_code_model_api
del fix_xformers_performance_issue
del fix_flash_attn_4_namespace_shadow
del fix_vllm_aimv2_issue
del fix_vllm_lora_tokenizer_module
del fix_vllm_weight_transfer_module
del fix_torchao_nf4tensor_move
del fix_compressed_tensors_activation_quant_gradient
del fix_compressed_tensors_kv_cache_in_training
del fix_compressed_tensors_model_setup
del fix_torchao_safe_int_mm_repr_probe
del check_vllm_torch_sm100_compatibility
del fix_vllm_guided_decoding_params
del fix_trl_vllm_ascend
del fix_vllm_pdl_blackwell
del fix_cudnn_sdpa_d256_masked_backward
del fix_cudnn_sdpa_backward_grad_layout
del fix_cudnn_sdpa_known_bad_shapes
del fix_rocm_windows_fused_sdpa
del fix_rocm_wide_head_sdpa
del raise_open_file_limit
del fix_triton_compiled_kernel_missing_attrs
del fix_dynamo_config_thread_visibility
del fix_inductor_reduction_readback_race
del fix_inductor_triton_wrapper_eager_vals
del patch_trunc_normal_precision_issue
del ignore_logger_messages
del patch_ipykernel_hf_xet
del patch_trackio
del patch_datasets
del patch_psutil_cpu_freq
del patch_enable_input_require_grads
del fix_openenv_no_vllm
del patch_openspiel_env_async
del fix_executorch
del patch_vllm_for_notebooks
del patch_torchcodec_audio_decoder
del disable_torchcodec_if_broken
del disable_torchaudio_if_cuda_mismatched
del disable_broken_wandb
del fix_accelerate_dtensor_check_without_torch_distributed
del fix_peft_transformers_tensor_parallel_import_compat
del fix_peft_transformers_weight_conversion_import
del patch_peft_weight_converter_compatibility
del patch_peft_float8_adapter_upcast
del patch_peft_shared_active_adapter
del patch_peft_lora_only_bias
del fix_peft_stale_torchao_import_error
del fix_peft_torchao_missing_tensor_subclass
del fix_transformers_torchao_buffer_init
del fix_transformers_torchao_checkpoint_message
del patch_accelerate_recursively_apply

# Torch 2.4 has including_emulation
if DEVICE_TYPE == "cuda" and not torch.cuda.is_available():
    # UNSLOTH_ALLOW_CPU=1 keeps DEVICE_TYPE "cuda" with no device; get_device_capability() would raise.
    SUPPORTS_BFLOAT16 = False
    torch.cuda.is_bf16_supported = lambda *args, **kwargs: False
elif DEVICE_TYPE == "cuda":
    # Current device, as torch answers; distributed launches keep the weakest card so ranks agree.
    _cuda_cap = cuda_bf16_capability()
    SUPPORTS_BFLOAT16 = _cuda_cap is not None and _cuda_cap[0] >= 8
    del _cuda_cap

    # Same rule for the public probe, else a merged 16-bit save picks bf16 for an fp16 distributed run.
    _bf16_from_weakest = distributed_launch()
    old_is_bf16_supported = torch.cuda.is_bf16_supported
    if "including_emulation" in str(inspect.signature(old_is_bf16_supported)):

        def is_bf16_supported(including_emulation = False):
            supported = old_is_bf16_supported(including_emulation)
            if including_emulation or not _bf16_from_weakest:
                return supported
            return supported and SUPPORTS_BFLOAT16

        torch.cuda.is_bf16_supported = is_bf16_supported
    else:

        def is_bf16_supported():
            return SUPPORTS_BFLOAT16

        torch.cuda.is_bf16_supported = is_bf16_supported

    _mixed_names = cuda_order_mismatch_names()
    if _mixed_names:
        _order_hint = (
            "$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'"
            if os.name == "nt"
            else "export CUDA_DEVICE_ORDER=PCI_BUS_ID"
        )
        print(
            f"Unsloth: visible GPUs differ ({', '.join(_mixed_names)}), so CUDA's device indices may "
            "not match nvidia-smi's and CUDA_VISIBLE_DEVICES can select another card. "
            f"Run `{_order_hint}` before starting Python to make them match."
        )
        del _order_hint
    del _mixed_names
elif DEVICE_TYPE == "hip":
    _hip_torch_bf16 = torch.cuda.is_bf16_supported()

    # Current card, so set_device is followed; all visible cards when distributed (ranks agree).
    def is_bf16_supported(*args, **kwargs):
        arch = "" if distributed_launch() else hip_current_arch()
        archs = [arch] if arch else hip_visible_archs()
        return not any(arch_lacks_bf16(a) for a in archs) and _hip_torch_bf16

    SUPPORTS_BFLOAT16 = is_bf16_supported()
    torch.cuda.is_bf16_supported = is_bf16_supported
elif DEVICE_TYPE == "xpu":
    # Don't patch torch.xpu.is_bf16_supported: Studio reads its strict answer.
    SUPPORTS_BFLOAT16 = (
        xpu_supports_native_bf16() if zoo_shares_xpu_bf16() else torch.xpu.is_bf16_supported()
    )
elif DEVICE_TYPE == "npu":
    # No arm left the name unbound, so consumers fell back to their own False.
    SUPPORTS_BFLOAT16 = torch.npu.is_bf16_supported()

# gfx101x: Triton buffer-op kernels silently write nothing; must be set before the first compile.
if DEVICE_TYPE == "hip" and any(arch_lacks_buffer_ops(arch) for arch in hip_visible_archs()):
    apply_gfx101x_triton_workaround()

# For Gradio HF Spaces?
# triton is optional (no PyPI Windows wheel); code below treats triton None as no Triton kernels, and CPU-only installs must import.
try:
    import triton
except Exception as _triton_import_exception:
    triton = None
    TRITON_IMPORT_ERROR = f"{type(_triton_import_exception).__name__}: {_triton_import_exception}"
    # No Triton package at all (AMD Windows wheels), not an installed but broken one.
    _TRITON_MISSING = (
        isinstance(_triton_import_exception, ModuleNotFoundError)
        and _triton_import_exception.name == "triton"
    )
    del _triton_import_exception
else:
    TRITON_IMPORT_ERROR = None
    _TRITON_MISSING = False

if TRITON_IMPORT_ERROR is not None and not _TRITON_OFF:  # _triton_off has said why
    if DEVICE_TYPE in ("cuda", "hip") and torch.cuda.is_available():
        # A real accelerator with no Triton: the fused kernels are gone, so say so loudly.
        warnings.warn(
            f"Unsloth: `triton` could not be imported ({TRITON_IMPORT_ERROR}), so the fused Triton "
            "kernels are unavailable and training will be slower or may fail.\n"
            "On Windows install `triton-windows`, on Linux reinstall `triton`.",
            stacklevel = 2,
        )
    else:
        # No usable accelerator anyway (CPU only install, or UNSLOTH_ALLOW_CPU=1): expected state.
        print(
            f"Unsloth: `triton` is not available ({TRITON_IMPORT_ERROR}) - continuing without the "
            "fused Triton kernels, which a CPU only install does not use.\n"
            "On Windows, Triton is published as the separate `triton-windows` package."
        )

if DEVICE_TYPE == "cuda":
    libcuda_dirs = lambda: None
    if triton is None:
        pass
    elif Version(triton.__version__) >= Version("3.0.0"):
        # Try loading bitsandbytes and triton
        try:
            from triton.backends.nvidia.driver import libcuda_dirs
        except:
            pass
    else:
        from triton.common.build import libcuda_dirs

    try:
        import bitsandbytes as bnb

        # Bind the submodule by name: a half-imported bitsandbytes lacks functional, which would otherwise be misreported as a CUDA linking failure.
        import bitsandbytes.functional as bnb_functional
    except:
        print(
            "Unsloth: `bitsandbytes` is not installed - 4bit QLoRA unallowed, but 16bit and full finetuning works!"
        )
        bnb = None
        bnb_functional = None
    try:
        cdequantize_blockwise_fp32 = bnb_functional.lib.cdequantize_blockwise_fp32
        libcuda_dirs()
    except:
        if not torch.cuda.is_available():
            # Driverless UNSLOTH_ALLOW_CPU host: missing libcuda is expected; do not ldconfig as root.
            pass
        elif hasattr(os, "geteuid") and os.geteuid() == 0:
            warnings.warn("Unsloth: Running `ldconfig /usr/lib64-nvidia` to link CUDA.")

            if os.path.exists("/usr/lib64-nvidia"):
                os.system("ldconfig /usr/lib64-nvidia")
            elif os.path.exists("/usr/local"):
                # Sometimes bitsandbytes cannot be linked properly in Runpod for example
                possible_cudas = (
                    subprocess.check_output(["ls", "-al", "/usr/local"]).decode("utf-8").split("\n")
                )
                find_cuda = re.compile(r"[\s](cuda\-[\d\.]{2,})$")
                possible_cudas = [find_cuda.search(x) for x in possible_cudas]
                possible_cudas = [x.group(1) for x in possible_cudas if x is not None]

                if len(possible_cudas) == 0:
                    os.system("ldconfig /usr/local/")
                else:
                    find_number = re.compile(r"([\d\.]{2,})")
                    latest_cuda = np.argsort(
                        [float(find_number.search(x).group(1)) for x in possible_cudas]
                    )[::-1][0]
                    latest_cuda = possible_cudas[latest_cuda]
                    os.system(f"ldconfig /usr/local/{latest_cuda}")
                    del find_number, latest_cuda
                del possible_cudas, find_cuda

            if bnb is not None:
                importlib.reload(bnb)
            if triton is not None:
                importlib.reload(triton)
            # No bnb means no 4bit, not a failed import; missing Triton was already reported above.
            try:
                libcuda_dirs = lambda: None
                if triton is None:
                    pass
                elif Version(triton.__version__) >= Version("3.0.0"):
                    try:
                        from triton.backends.nvidia.driver import libcuda_dirs
                    except:
                        # TODO: check triton for intel installed properly.
                        pass
                else:
                    from triton.common.build import libcuda_dirs
                cdequantize_blockwise_fp32 = bnb_functional.lib.cdequantize_blockwise_fp32
                libcuda_dirs()
            except:
                warnings.warn(
                    "Unsloth: CUDA is not linked properly.\n"
                    "Try running `python -m bitsandbytes` then `python -m xformers.info`\n"
                    "We tried running `ldconfig /usr/lib64-nvidia` ourselves, but it didn't work.\n"
                    "You need to run in your terminal `sudo ldconfig /usr/lib64-nvidia` yourself, then import Unsloth.\n"
                    "Also try `sudo ldconfig /usr/local/cuda-xx.x` - find the latest cuda version.\n"
                    "Unsloth will still run for now, but maybe it might crash - let's hope it works!"
                )
        elif bnb is not None:
            warnings.warn(
                "Unsloth: CUDA is not linked properly.\n"
                "You need to run in your terminal `sudo ldconfig /usr/lib64-nvidia` yourself, then import Unsloth.\n"
                "Also try `sudo ldconfig /usr/local/cuda-xx.x` - find the latest cuda version.\n"
                "Unsloth will still run for now, but maybe it might crash - let's hope it works!"
            )
    del libcuda_dirs
elif DEVICE_TYPE == "hip":
    pass
elif DEVICE_TYPE == "xpu":
    # Same degradation as the cuda branch above: no bnb means no 4bit, not a failed `import unsloth`.
    try:
        import bitsandbytes as bnb
    except Exception:
        print(
            "Unsloth: `bitsandbytes` is not installed - 4bit QLoRA unallowed, but 16bit and full finetuning works!"
        )
        bnb = None

    from .import_fixes import patch_bitsandbytes_triton_quantize_fallback

    patch_bitsandbytes_triton_quantize_fallback("xpu")
    del patch_bitsandbytes_triton_quantize_fallback

# After the bitsandbytes import above, never before: it only patches an already-imported bitsandbytes.
from .import_fixes import patch_bitsandbytes_paged_optimizer_resume

patch_bitsandbytes_paged_optimizer_resume()
del patch_bitsandbytes_paged_optimizer_resume
from .import_fixes import patch_bitsandbytes_optimizer_step_sync

patch_bitsandbytes_optimizer_step_sync()
del patch_bitsandbytes_optimizer_step_sync
from .optimizers.bnb_module_overrides import hold_module_overrides_weakly

hold_module_overrides_weakly()
del hold_module_overrides_weakly
try:
    from .optimizers.own_8bit import patch_bitsandbytes_optimizers
    patch_bitsandbytes_optimizers()
    del patch_bitsandbytes_optimizers
except Exception as _own_8bit_error:
    print(
        f"Unsloth: could not route bitsandbytes optimizers to Unsloth's kernels ({_own_8bit_error})."
    )
    del _own_8bit_error


def _define_kernels_against_triton_stub():
    try:
        from unsloth_zoo.stubs import triton_stub
    except ImportError:
        return None
    import builtins
    import functools
    import threading
    import types

    real_import = builtins.__import__
    lock = threading.Lock()

    class _KernelWithoutTriton:
        # The stub's jit returns a bare function, which `kernel[grid]` cannot subscript.
        def __init__(self, fn):
            functools.update_wrapper(self, fn)
            self.fn = fn

        def __call__(self, *args, **kwargs):
            return self.fn(*args, **kwargs)

        def __getitem__(self, grid):
            if _TRITON_OFF:
                raise RuntimeError(
                    f"Unsloth: the Triton kernel `{getattr(self.fn, '__name__', self.fn)}` has no PyTorch version, and "
                    "Triton cannot build its C helper here. The warning at `import unsloth` says what to install."
                )
            package = "triton-windows" if sys.platform == "win32" else "triton"
            raise RuntimeError(
                f"Unsloth: the Triton kernel `{getattr(self.fn, '__name__', self.fn)}` cannot run because "
                f"`triton` is not installed. Install it with `pip install {package}` (Windows uses the "
                "`triton-windows` package), then restart Python."
            )

    stub_jit = triton_stub.jit

    def jit(fn = None, **kwargs):
        if fn is None:
            return lambda f: _KernelWithoutTriton(f)
        return _KernelWithoutTriton(fn)

    # Swapped only while `import unsloth` runs; remove() restores it.
    triton_stub.jit = jit

    def _stub_module(name):
        # Unknown attributes of a stub module are no-ops, not submodules, so create missing ones explicitly.
        module = triton_stub
        with lock:
            for i, part in enumerate(name.split(".")[1:], start = 2):
                child = vars(module).get(part)
                if not isinstance(child, types.ModuleType):
                    child = triton_stub._make_module(".".join(name.split(".")[:i]))
                    setattr(module, part, child)
                module = child
        return module

    def _import(
        name,
        globals = None,
        locals = None,
        fromlist = (),
        level = 0,
    ):
        importer = (globals or {}).get("__name__") or ""
        if (
            level
            or not (name == "triton" or name.startswith("triton."))
            or importer.split(".")[0] != "unsloth"
        ):
            return real_import(name, globals, locals, fromlist, level)
        module = _stub_module(name)
        return module if fromlist else triton_stub

    builtins.__import__ = _import

    def remove():
        if builtins.__import__ is _import:
            builtins.__import__ = real_import
        if triton_stub.jit is jit:
            triton_stub.jit = stub_jit

    return remove


_remove_triton_stub = _define_kernels_against_triton_stub() if _TRITON_MISSING else None
try:
    from .models import *
    from .models import __version__
    from .save import *
    from .chat_templates import *
    from .tokenizer_utils import *
    from .trainer import *
finally:
    # Also on a failed import: the hook must never outlive `import unsloth`.
    if _remove_triton_stub is not None:
        _remove_triton_stub()
del _define_kernels_against_triton_stub, _remove_triton_stub

# Export dataprep utilities for CLI and downstream users
from .dataprep.raw_text import RawTextDataLoader, TextPreprocessor
from .dataprep import ebooks as _ebooks

load_ebook_dataset = _ebooks.load_ebook_dataset
from .dataprep.pretokenized import load_pretokenized_dataset
from unsloth_zoo.rl_environments import (
    check_python_modules,
    create_locked_down_function,
    execute_with_time_limit,
    Benchmarker,
    is_port_open,
    launch_openenv,
)

try:
    from ._accelerate_amp_scope import install_accelerate_amp_scope
    install_accelerate_amp_scope()
except Exception:
    pass

try:
    from .models._batch_prefetch import install as _install_batch_prefetch
    _install_batch_prefetch()
except Exception:
    pass

# Skipped under UNSLOTH_ALLOW_CPU=1 (CPU-only CI): rebinding trl.SFTTrainer.__init__ changes
# inspect.getsource() and corrupts downstream drift detectors.
if os.environ.get("UNSLOTH_ALLOW_CPU", "0") != "1":
    _patch_trl_trainer()

    from .context_parallel import patch_sft_trainer
    patch_sft_trainer()
