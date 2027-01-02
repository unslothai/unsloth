# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import os, importlib.util, platform, sys

# Restored at the end of this file.
from ._import_gc import raise_gc_threshold as _raise_gc_threshold

_raise_gc_threshold(sys.modules.get(__name__))
del _raise_gc_threshold

# transformers and TRL both scan every installed distribution at import: share one scan until the end of this file.
from ._import_metadata_cache import install as _install_metadata_cache

_metadata_cache_token = _install_metadata_cache(sys.modules.get(__name__))
del _install_metadata_cache

from ._import_stats import install as _install_import_stats

_import_stats_token = _install_import_stats(sys.modules.get(__name__))
del _install_import_stats

from ._import_transformers_index import install as _install_transformers_index

_install_transformers_index()
del _install_transformers_index

from ._triton_key import install as _install_triton_key

_install_triton_key()
del _install_triton_key

_trl_modules_loaded_before = frozenset(x for x in sys.modules if x.startswith("trl."))
_import_runs = True  # until all is imported; read by models._lazy_trainers

from ._windows_refused_libraries import install as _survive_refused_libraries

_survive_refused_libraries()
del _survive_refused_libraries

from ._windows_without_scipy import install as _install_scipy_stand_ins

_install_scipy_stand_ins()
del _install_scipy_stand_ins

os.environ["UNSLOTH_IS_PRESENT"] = "1"

# Before anything asks for a GPU: NVIDIA's driver reads CUDA_VISIBLE_DEVICES once, at the first question.
from ._windows_empty_cuda_mask import install as _hide_gpus_for_an_empty_mask

_hide_gpus_for_an_empty_mask()
del _hide_gpus_for_an_empty_mask

# Windows: before torch loads, since its CPU allocator (mimalloc) reads its options once, at load. Freed step buffers
# stay committed for the next step instead of coming back as fresh zero-filled pages. UNSLOTH_CPU_HEAP_REUSE=0 opts out.
from ._cpu_allocator_env import keep_freed_cpu_memory_committed as _keep_freed_cpu_memory_committed

_keep_freed_cpu_memory_committed()
del _keep_freed_cpu_memory_committed

from ._onednn_amx_env import install as _keep_onednn_off_broken_amx

_keep_onednn_off_broken_amx()
del _keep_onednn_off_broken_amx

# Before torch loads: HIP reads it at its first call. Ryzen AI under Linux: copies between RAM and GPU memory stay right
# when the PC is short of memory. UNSLOTH_ROCM_PIN_COPIES=1 opts out.
from ._rocm_shared_ram_copies import install as _do_not_pin_copies_on_shared_ram

_do_not_pin_copies_on_shared_ram()
del _do_not_pin_copies_on_shared_ram

from ._windows_clean_exit import install as _close_python_cleanly

_close_python_cleanly()
del _close_python_cleanly

from ._fsspec_reference_guard import install as _guard_fsspec_references

_guard_fsspec_references()
del _guard_fsspec_references

from ._windows_hub_refs import install as _let_hub_refs_be_replaced

_let_hub_refs_be_replaced()
del _let_hub_refs_be_replaced

from ._windows_full_speed import install as _ask_for_the_fast_cores

_ask_for_the_fast_cores()
del _ask_for_the_fast_cores

# Opt into ROCm AOTriton kernels torch still gates as experimental; setdefault keeps an explicit "0".
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

# Before anything can create a process group: c10d and NCCL read these at init.
if os.environ.get("UNSLOTH_DEBUG_DISTRIBUTED"):
    from .distributed_debug import apply_debug_distributed_env as _apply_debug_distributed_env
    _apply_debug_distributed_env()
    del _apply_debug_distributed_env

# Also before any process group (torchrun, accelerate, the Trainer): NCCL reads it at the first communicator.
from .nccl_env import apply_nccl_default_env as _apply_nccl_default_env

_apply_nccl_default_env()
del _apply_nccl_default_env

# Before CUDA starts, when NVIDIA's driver reads it.
from ._cuda_build_threads import (
    build_gpu_code_on_several_threads as _build_gpu_code_on_several_threads,
)

_build_gpu_code_on_several_threads()
del _build_gpu_code_on_several_threads

# UNSLOTH_PARALLEL="dp=..,tp=..,pp=..,cp=.." -> UNSLOTH_TP_SIZE / UNSLOTH_PP_SIZE / UNSLOTH_CP_SIZE / UNSLOTH_FSDP2,
# before anything below reads those. A conflict with a variable set by hand raises here, on every rank.
from .parallel_env import apply_parallel_env as _apply_parallel_env, parallelize

_apply_parallel_env()
del _apply_parallel_env

# Before the first `import torch` (the NCCL version read below, the device binding): ROCm's libdrm reads
# AMDGPU_ASIC_ID_TABLE_PATH when torch loads. _gpu_init calls it again; it keeps a value already set.
from .import_fixes import configure_amdgpu_asic_id_table_path as _configure_amdgpu_ids

_configure_amdgpu_ids()
del _configure_amdgpu_ids

# After the layout variables exist: Ulysses context parallelism on NCCL < 2.32.3 turns off graph buffer
# registration before any process group starts (see unsloth/nccl_env.py).
from .nccl_env import apply_ulysses_graph_register_env as _apply_ulysses_graph_register_env

_apply_ulysses_graph_register_env()
del _apply_ulysses_graph_register_env

# UNSLOTH_FSDP2=1 under plain torchrun: export accelerate's FSDP2 launch env before transformers or
# accelerate read it. A conflicting launch (DeepSpeed, FSDP_VERSION=1) raises here, on every rank.
from .fsdp2_launch import apply_unsloth_fsdp2_launch_env as _apply_fsdp2_env

_apply_fsdp2_env()
del _apply_fsdp2_env

from .parallel_env import bind_local_cuda_device as _bind_local_cuda_device

_bind_local_cuda_device()
del _bind_local_cuda_device

# After device binding, before transformers / PEFT check for bitsandbytes. UNSLOTH_BNB_SHIM=0 opts out.
try:
    from .bnb_shim import install as _install_bnb_shim
    _install_bnb_shim()
    del _install_bnb_shim
except Exception as _bnb_shim_error:
    print(f"Unsloth: could not set up the bitsandbytes stand-in ({_bnb_shim_error}).")
    del _bnb_shim_error

# Before transformers, which reads sentencepiece availability during its own import. On Windows
# the extension is never imported at all: a code integrity policy can refuse it by reputation,
# and any probe to find out whether this machine will is itself the refusal the user sees. See
# import_fixes.disable_sentencepiece_on_windows; UNSLOTH_DISABLE_SENTENCEPIECE=0 opts out.
try:
    from .import_fixes import disable_sentencepiece_on_windows as _no_sentencepiece
    _no_sentencepiece()
    del _no_sentencepiece
except Exception:
    pass

# Must run before any gloo process group exists.
from ._gloo_worker_threads import limit_gloo_worker_threads as _limit_gloo_worker_threads

_limit_gloo_worker_threads()
del _limit_gloo_worker_threads

# Transformers 4.x imports TF/Flax if installed and reads these vars once at import, so set them first; explicit opt-ins still win.
if "transformers" not in sys.modules:
    _TRUE = {"1", "ON", "YES", "TRUE"}
    # Overwrite, not setdefault (unset means AUTO); skip backends already imported, since opting one out breaks from_tf loads.
    for _var, _modules, _opt_ins in (
        ("USE_TF", ("tensorflow",), ("USE_TF", "FORCE_TF_AVAILABLE")),
        ("USE_FLAX", ("flax", "jax"), ("USE_FLAX",)),
    ):
        if any(_m in sys.modules for _m in _modules):
            continue
        if any(os.environ.get(_v, "").upper() in _TRUE for _v in _opt_ins):
            continue
        os.environ[_var] = "0"
    del _TRUE, _var, _modules, _opt_ins
else:
    # Transformers derives flags from find_spec: clear cached flags AND set the vars unconditionally, since waiting for the body deadlocks.
    _TRUE = {"1", "ON", "YES", "TRUE"}
    _import_utils = sys.modules.get("transformers.utils.import_utils")
    for _var, _flag, _const, _modules, _opt_ins, _cached in (
        (
            "USE_TF",
            "_tf_available",
            "USE_TF",
            ("tensorflow",),
            ("USE_TF", "FORCE_TF_AVAILABLE"),
            ("USE_TF", "FORCE_TF_AVAILABLE"),
        ),
        (
            "USE_FLAX",
            "_flax_available",
            "USE_JAX",
            ("flax", "jax"),
            ("USE_FLAX",),
            ("USE_JAX",),
        ),
    ):
        if any(_m in sys.modules for _m in _modules):
            continue
        if any(os.environ.get(_v, "").upper() in _TRUE for _v in _opt_ins):
            continue
        # An opt-in can be consumed then restored, so read the snapshot Transformers used; env USE_FLAX lands in the constant USE_JAX.
        if any(str(getattr(_import_utils, _v, "")).upper() in _TRUE for _v in _cached):
            continue
        os.environ[_var] = "0"
        try:
            # Mid-body, import_utils already copied the env into USE_TF / USE_JAX; only the constant works.
            if hasattr(_import_utils, _const):
                setattr(_import_utils, _const, "0")
            # Absent on 5.x, and a module proxy can refuse the write.
            if getattr(_import_utils, _flag, False):
                setattr(_import_utils, _flag, False)
        except (AttributeError, TypeError):
            pass
    del _TRUE, _import_utils, _var, _flag, _const, _modules, _opt_ins, _cached

# Relax Metal's context-store timeout before MLX initializes Metal; an explicit user value wins.
if platform.system() == "Darwin" and platform.machine() == "arm64":
    os.environ.setdefault("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", "1")

if platform.system() == "Windows":
    import sys as _sys
    for _name in ("stdout", "stderr"):
        _s = getattr(_sys, _name, None)
        try:
            _enc = (getattr(_s, "encoding", None) or "").lower()
            if _s is not None and hasattr(_s, "reconfigure") and "utf" not in _enc:
                _s.reconfigure(encoding = "utf-8", errors = "replace")
        except Exception:
            pass


class _UnslothDeviceStats:
    """Portable device metadata used by backend memory-reporting helpers."""

    def __init__(
        self,
        name,
        total_memory = 0,
    ):
        """Store a display name and total memory in bytes."""
        self.name = name
        self.total_memory = int(total_memory or 0)
        self.major = 0
        self.minor = 0
        self.multi_processor_count = 0
        # MLX hosts return this from torch.cuda.get_device_properties. Inductor's cache key reads gcnArchName when
        # torch.version.cuda is None (CacheBase.get_system), so every CPU torch.compile raised AttributeError there.
        self.gcnArchName = name


class _CPUBackendSelected(Exception):
    """Raised by _gpu_init when unsloth_zoo found no accelerator and selected the CPU backend."""


def _bytes_to_gb(value):
    """Convert byte counts to GiB rounded"""
    return round(float(value or 0) / 1024 / 1024 / 1024, 3)


def _is_mlx_available():
    # Transitional: keep non-Apple-Silicon imports off unsloth_zoo until unsloth_zoo.mlx is GPU-host safe.
    if (
        os.environ.get("UNSLOTH_FORCE_GPU_PATH", "0") == "1"
        or platform.system() != "Darwin"
        or platform.machine() != "arm64"
        or importlib.util.find_spec("mlx") is None
    ):
        return False
    try:
        from unsloth_zoo.mlx import is_mlx_available
    except ImportError:
        return False
    return is_mlx_available()


# Detect Apple Silicon + MLX before any torch/numpy imports
_IS_MLX = _is_mlx_available()

if _IS_MLX:
    # Run this first: it turns the bare AttributeError into a diagnosis, and _gpu_init.py never runs on this path.
    # The triton shim check is deliberately not mirrored: it is a CUDA/ROCm/XPU driver shim and Apple Silicon has no triton.
    try:
        from .import_fixes import patch_torch_missing_attribute_error as _patch_torch_attr
        _patch_torch_attr()
        del _patch_torch_attr
    except Exception:
        pass
    # _gpu_init does this on the GPU path only; torchao 0.18 + torch < 2.10 dies on ScalingType.
    try:
        from .import_fixes import fix_torchao_torch_symbol_skew as _fix_torchao
        _fix_torchao()
        del _fix_torchao
    except Exception:
        pass
    try:
        # Same for torchao 0.17+ on torch 2.6 (`register_constant`).
        from .import_fixes import fix_torchao_pytree_register_constant as _fix_pytree
        _fix_pytree()
        del _fix_pytree
    except Exception:
        pass
    try:
        # Same reason: MLX audio reaches xcodec2 -> torchtune -> the old torchao.dtypes.nf4tensor path.
        from .import_fixes import fix_torchao_nf4tensor_move as _fix_nf4
        _fix_nf4()
        del _fix_nf4
    except Exception:
        pass
    try:
        from .import_fixes import fix_transformers_validate_rope_ignore_keys as _fix_validate_rope
        _fix_validate_rope()
        del _fix_validate_rope
    except Exception:
        pass
    try:
        from .import_fixes import fix_torch_jit_script_removed as _fix_jit_script
        _fix_jit_script()
        del _fix_jit_script
    except Exception:
        pass
    try:
        from .import_fixes import fix_transformers_is_torch_fx_available as _fix_torch_fx
        _fix_torch_fx()
        del _fix_torch_fx
    except Exception:
        pass
    try:
        # This branch imports transformers itself, so a --no-deps floor miss surfaces here with the same wrong remedy.
        from .import_fixes import check_transformers_dependency_versions as _check_tf_deps
        _check_tf_deps()
        del _check_tf_deps
    except Exception:
        pass
    try:
        # Restores image helpers transformers 5 stopped re-exporting for remote code; lazy.
        from .import_fixes import (
            fix_transformers5_image_processing_reexports as _fix_image_reexports,
        )
        _fix_image_reexports()
        del _fix_image_reexports
    except Exception:
        pass
    try:
        # 4.x remote configs are built here too, and read plain RoPE as rope_scaling None.
        from .import_fixes import (
            fix_transformers_remote_rope_scaling_none as _fix_remote_rope_scaling,
        )
        _fix_remote_rope_scaling()
        del _fix_remote_rope_scaling
    except Exception:
        pass
    try:
        from .import_fixes import fix_transformers5_legacy_config_types as _fix_legacy_types
        _fix_legacy_types()
        del _fix_legacy_types
    except Exception:
        pass
    try:
        from .import_fixes import fix_transformers_config_commit_hash as _fix_commit_hash
        _fix_commit_hash()
        del _fix_commit_hash
    except Exception:
        pass
    try:
        from ._config_versions import (
            fix_transformers_configs_of_other_versions as _fix_config_versions,
        )
        _fix_config_versions()
        del _fix_config_versions
    except Exception:
        pass
    try:
        # Same reason: MLX loads hub configs and saves tokenizers through transformers too.
        from .import_fixes import (
            fix_transformers_untrusted_config_fields as _fix_untrusted_config,
            fix_transformers_chat_template_path_traversal as _fix_template_names,
            fix_transformers_tokenizer_config_vocab_file_override as _fix_vocab_paths,
            fix_transformers_mistral_regex_hub_error as _fix_mistral_hub,
        )

        _fix_untrusted_config()
        _fix_template_names()
        _fix_vocab_paths()
        _fix_mistral_hub()
        del _fix_untrusted_config, _fix_template_names, _fix_vocab_paths, _fix_mistral_hub
    except Exception:
        pass
    try:
        from ._tokenizer_conversion import (
            fix_transformers_repeated_tokenizer_conversion as _fix_tokenizer_conversion,
        )
        _fix_tokenizer_conversion()
        del _fix_tokenizer_conversion
    except Exception:
        pass
    try:
        from .import_fixes import fix_gemma4_string_tool_arguments as _fix_gemma4_tool_args
        _fix_gemma4_tool_args()
        del _fix_gemma4_tool_args
    except Exception:
        pass
    try:
        # MLX can load hub checkpoints through transformers too; a no-op where its quantizers are absent.
        from .import_fixes import (
            fix_transformers_quantizer_unquantized_converters as _fix_unquantized_converters,
            fix_transformers_4_global_scale_cast as _fix_global_scale_cast,
            fix_transformers_awq_gptqmodel_meta_import as _fix_awq_import,
        )

        _fix_unquantized_converters()
        _fix_global_scale_cast()
        _fix_awq_import()
        del _fix_unquantized_converters, _fix_global_scale_cast, _fix_awq_import
    except Exception:
        pass
    try:
        # A torchcodec without FFmpeg breaks every datasets Audio column; few Macs have FFmpeg, so hide that warning.
        # Not patch_torchcodec_audio_decoder, as elsewhere: it loads trl and peft, 0.8 s.
        import warnings as _warnings
        from .import_fixes import disable_torchcodec_if_broken as _disable_torchcodec

        with _warnings.catch_warnings():
            _warnings.filterwarnings(
                "ignore", message = ".*cannot load its FFmpeg libraries.*decode through soundfile"
            )
            _disable_torchcodec()
        del _warnings, _disable_torchcodec
    except Exception:
        pass
    try:
        import unsloth_zoo
    except ImportError as _e:
        raise ImportError(
            "Unsloth: MLX support requires `unsloth-zoo` with MLX modules. "
            "Reinstall with `pip install unsloth-zoo` or rerun install.sh."
        ) from _e
    # An older unsloth-zoo lacks mlx.trainer / mlx.loader; surface an install hint instead.
    try:
        from unsloth_zoo.mlx.trainer import (
            MLXTrainer,
            MLXTrainingConfig,
            _normalize_mlx_optimizer_name,
        )
        from unsloth_zoo.mlx import trainer as _mlx_zoo_trainer
        from unsloth_zoo.mlx.loader import FastMLXModel
    except ImportError as _e:
        raise ImportError(
            "Unsloth: MLX support requires an unsloth-zoo build that includes "
            "`unsloth_zoo.mlx.trainer` and `unsloth_zoo.mlx.loader`. Upgrade with "
            "`pip install -U unsloth-zoo` or rerun install.sh."
        ) from _e

    import copy as _copy
    import dataclasses as _dataclasses
    from typing import Optional as _Optional
    import inspect as _inspect
    import importlib.machinery as _machinery
    import sys as _sys
    import types as _types
    import warnings as _warnings

    # Own version, not unsloth_zoo's; `_version` imports nothing, so this stays torch-free.
    from ._version import __version__

    DEVICE_TYPE = "mlx"
    _MLX_TRAINER_ACCEPTS_VAR_KWARGS = False
    _MLX_TRAINER_SUPPORTED_KWARGS = frozenset()
    try:
        _MLX_TRAINER_INIT_PARAMETERS = _inspect.signature(MLXTrainer.__init__).parameters
        _MLX_TRAINER_ACCEPTS_VAR_KWARGS = any(
            param.kind is _inspect.Parameter.VAR_KEYWORD
            for param in _MLX_TRAINER_INIT_PARAMETERS.values()
        )
        _MLX_TRAINER_SUPPORTED_KWARGS = frozenset(
            name
            for name, param in _MLX_TRAINER_INIT_PARAMETERS.items()
            if name != "self"
            and param.kind
            in (
                _inspect.Parameter.POSITIONAL_OR_KEYWORD,
                _inspect.Parameter.KEYWORD_ONLY,
            )
        )
    except (TypeError, ValueError):
        pass

    def _mlx_trainer_supports_kwarg(name):
        """Return whether the installed zoo MLXTrainer accepts a kwarg."""
        return _MLX_TRAINER_ACCEPTS_VAR_KWARGS or name in _MLX_TRAINER_SUPPORTED_KWARGS

    def _is_mlx_cuda_device_target(device):
        """Return True when a torch .to/.cuda target asks for CUDA on MLX."""
        if device is None:
            return False
        return str(device).lower().startswith("cuda")

    def _patch_mlx_batch_encoding_to_cuda():
        """Treat tokenizer_output.to("cuda") as a no-op on the MLX backend."""
        try:
            from transformers.tokenization_utils_base import BatchEncoding
        except Exception:
            return

        original_to = getattr(BatchEncoding, "to", None)
        if original_to is None or getattr(original_to, "_unsloth_mlx_cuda_noop", False):
            return

        def batch_encoding_to(
            self,
            device = None,
            *args,
            **kwargs,
        ):
            target = kwargs.get("device", device)
            if _is_mlx_cuda_device_target(target):
                return self
            # Device given by keyword: also passing positional None raises "multiple values for 'device'".
            if "device" in kwargs:
                return original_to(self, *args, **kwargs)
            return original_to(self, device, *args, **kwargs)

        batch_encoding_to._unsloth_mlx_cuda_noop = True
        batch_encoding_to._unsloth_original_to = original_to
        BatchEncoding.to = batch_encoding_to

    _patch_mlx_batch_encoding_to_cuda()

    # Load raw_text without dataprep/__init__.py, which imports torch via synthetic.py.
    from pathlib import Path as _Path

    _raw_text_path = _Path(__file__).resolve().parent / "dataprep" / "raw_text.py"
    _raw_text_spec = importlib.util.spec_from_file_location("unsloth._mlx_raw_text", _raw_text_path)
    if _raw_text_spec is None or _raw_text_spec.loader is None:
        raise ImportError("Unsloth: could not load MLX raw_text dataprep helpers.")
    _raw_text = importlib.util.module_from_spec(_raw_text_spec)
    _raw_text_spec.loader.exec_module(_raw_text)
    RawTextDataLoader = _raw_text.RawTextDataLoader
    TextPreprocessor = _raw_text.TextPreprocessor
    _ebook_path = _Path(__file__).resolve().parent / "dataprep" / "ebooks.py"
    _ebook_spec = importlib.util.spec_from_file_location("unsloth._mlx_ebooks", _ebook_path)
    _ebook = importlib.util.module_from_spec(_ebook_spec)
    _ebook_spec.loader.exec_module(_ebook)
    load_ebook_dataset = _ebook.load_ebook_dataset
    del _ebook, _ebook_spec, _ebook_path
    _pretok_path = _Path(__file__).resolve().parent / "dataprep" / "pretokenized.py"
    _pretok_spec = importlib.util.spec_from_file_location("unsloth._mlx_pretokenized", _pretok_path)
    _pretok = importlib.util.module_from_spec(_pretok_spec)
    _pretok_spec.loader.exec_module(_pretok)
    load_pretokenized_dataset = _pretok.load_pretokenized_dataset
    del _pretok, _pretok_spec, _pretok_path
    del _raw_text, _raw_text_spec, _raw_text_path, _Path

    def _mlx_from_pretrained(*args, **kwargs):
        # mlx-lm reads safetensors only: a GGUF request fails loudly here instead of loading something else.
        from ._gguf_load import refuse_gguf_on_mlx

        refuse_gguf_on_mlx(args[0] if args else kwargs.get("model_name"), kwargs.get("gguf_file"))
        # CUDA's vLLM options and defaults; zoo's loader takes none of them.
        fast_inference = kwargs.pop("fast_inference", False)
        gpu_memory_utilization = kwargs.pop("gpu_memory_utilization", 0.5)
        max_lora_rank = kwargs.pop("max_lora_rank", 64)
        # Not for full finetuning: zoo trains any non-bf16 target in float32, doubling weight memory.
        try:
            bound = _inspect.signature(FastMLXModel.from_pretrained).bind_partial(*args, **kwargs)
            bound.apply_defaults()
            options = bound.arguments
        except Exception:
            options = {"max_seq_length": 2048, "random_state": 3407, **kwargs}
        full_finetuning = options.get("full_finetuning", False)
        if not full_finetuning and not is_bfloat16_supported():
            if len(args) > 2:
                if args[2] is None:
                    args = (*args[:2], "float16", *args[3:])
            elif kwargs.get("dtype") is None:
                kwargs["dtype"] = "float16"
        model, tokenizer = FastMLXModel.from_pretrained(*args, **kwargs)
        if kwargs.get("fix_tokenizer", True):
            from ._chat_template_repairs import repair_mlx_tokenizer
            repair_mlx_tokenizer(model, tokenizer, args[0] if args else kwargs.get("model_name"))
        try:
            from unsloth_zoo.mlx import vllm_utils
        except ImportError:  # a zoo build older than vllm-metal support keeps MLX generation
            vllm_utils = None

        # fast_inference uses vLLM (vllm-metal) when it is installed, else zoo's batched MLX generation.
        if vllm_utils is not None and vllm_utils.use_vllm(fast_inference):
            engine = vllm_utils.load_vllm(
                model,
                max_seq_length = options["max_seq_length"],
                gpu_memory_utilization = gpu_memory_utilization,
                max_lora_rank = max_lora_rank,
                enable_lora = not full_finetuning,
                seed = options["random_state"],
            )
            vllm_utils.attach_vllm_engine(model, engine)
            model.load_lora = _types.MethodType(vllm_utils.load_lora, model)
        return model, tokenizer

    from ._no_network import loads_without_network

    _mlx_from_pretrained = loads_without_network(_mlx_from_pretrained)

    class FastLanguageModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return _mlx_from_pretrained(*args, **kwargs)

        @staticmethod
        def get_peft_model(*args, **kwargs):
            return FastMLXModel.get_peft_model(*args, **kwargs)

        @staticmethod
        def for_inference(*args, **kwargs):
            return args[0] if args else None

        @staticmethod
        def for_training(*args, **kwargs):
            return args[0] if args else None

    class FastVisionModel(FastLanguageModel):
        @staticmethod
        def from_pretrained(*args, **kwargs):
            kwargs.setdefault("text_only", False)
            return _mlx_from_pretrained(*args, **kwargs)

    FastTextModel = FastLanguageModel
    FastModel = FastLanguageModel
    # The MLX loader dispatches on the checkpoint's config, not on the class.
    FastLlamaModel = FastMistralModel = FastGraniteModel = FastLanguageModel
    FastQwen2Model = FastQwen3Model = FastQwen3MoeModel = FastFalconH1Model = FastLanguageModel

    class FastSentenceTransformer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise NotImplementedError(
                "Unsloth: FastSentenceTransformer is not yet supported on MLX."
            )

        @staticmethod
        def get_peft_model(*args, **kwargs):
            raise NotImplementedError(
                "Unsloth: FastSentenceTransformer is not yet supported on MLX."
            )

    # Decision models (Laya, Clef): models/decision_mlx.py, by path because unsloth.models needs torch.
    _decision_spec = importlib.util.spec_from_file_location(
        "unsloth._decision_mlx",
        os.path.join(os.path.dirname(__file__), "models", "decision_mlx.py"),
    )
    _decision_mlx = importlib.util.module_from_spec(_decision_spec)
    sys.modules[_decision_spec.name] = _decision_mlx
    _decision_spec.loader.exec_module(_decision_mlx)
    FastDecisionModel = _decision_mlx.FastDecisionModel
    DecisionTrainer = _decision_mlx.DecisionTrainer
    del _decision_spec

    def is_bfloat16_supported():
        try:
            import re
            import mlx.core as mx

            # Name the GPU: with a CPU default device a bare call describes the CPU.
            info = mx.device_info(mx.gpu) if hasattr(mx, "device_info") else mx.metal.device_info()
            # Family over name (VMs report "Apple Paravirtual device"); matches zoo's _apple_bf16_supported.
            match = re.fullmatch(r"applegpu_g(\d+)[a-z]", str(info.get("architecture", "") or ""))
            if match:
                return int(match.group(1)) >= 15
            name = info.get("device_name", "") or ""
            return not name.startswith(("Apple M1", "Apple M2"))
        except Exception:
            return True

    is_bf16_supported = is_bfloat16_supported

    def _mlx_memory_fn(name):
        import mlx.core as mx

        fn = getattr(mx, name, None)
        if fn is None and hasattr(mx, "metal"):
            fn = getattr(mx.metal, name, None)
        return fn if callable(fn) else None

    def _mlx_memory_bytes(name):
        fn = _mlx_memory_fn(name)
        return int(fn()) if fn is not None else 0

    def _mlx_peak_memory_bytes():
        # mx.reset_peak_memory zeroes the peak, where torch resets it to current usage.
        return max(_mlx_memory_bytes("get_peak_memory"), _mlx_memory_bytes("get_active_memory"))

    def get_gpu_memory_stats():
        """Return MLX device stats, peak memory, and total memory in GiB."""
        import mlx.core as mx

        info = mx.device_info(mx.gpu)
        total = info.get("memory_size") or info.get("max_recommended_working_set_size") or 0
        stats = _UnslothDeviceStats(info.get("device_name", "Apple GPU"), total)
        max_memory = _bytes_to_gb(total) or 1.0
        return stats, _bytes_to_gb(_mlx_peak_memory_bytes()), max_memory

    def clear_gpu_memory():
        """Clear MLX's cached GPU memory for compatibility cleanup helpers."""
        import mlx.core as mx

        clear_cache = getattr(mx, "clear_cache", None)
        if clear_cache is None and hasattr(mx, "metal"):
            clear_cache = getattr(mx.metal, "clear_cache", None)
        if callable(clear_cache):
            # Generation runs on its own streams, which a bare mx.synchronize() does not wait on. Best effort:
            # synchronizing a stream bound on another thread raises (mlx 0.31.2 thread-local encoders).
            _synchronize = getattr(mx, "synchronize", None)
            if callable(_synchronize):
                _drained = []
                for _module in (
                    "mlx_lm.generate",
                    "mlx_vlm.generate",
                    "mlx_vlm.generate.dispatch",
                    "mlx_vlm.generate.ar",
                    # Speculative decoding owns a second stream wired_limit never sees.
                    "mlx_vlm.speculative.common",
                ):
                    try:
                        _stream = getattr(sys.modules.get(_module), "generation_stream", None)
                        # 0.6.x aliases one object across every mlx_vlm.generate name.
                        if _stream is None or any(_stream is _seen for _seen in _drained):
                            continue
                        _drained.append(_stream)
                        _synchronize(_stream)
                    except Exception:
                        continue
                try:
                    _synchronize()
                except Exception:
                    pass
            clear_cache()

    def _patch_mlx_torch_cuda_compat_api():
        """Expose CUDA-shaped torch helpers for compatibility callers on MLX."""
        try:
            import torch
        except Exception:
            return

        cuda = getattr(torch, "cuda", None)
        if cuda is not None and not getattr(cuda, "_unsloth_mlx_cuda_compat_api", False):

            def get_device_properties(device = None):
                """Return MLX device stats through torch.cuda's compatibility API."""
                return get_gpu_memory_stats()[0]

            def get_device_name(device = None):
                """Return the MLX device name through torch.cuda's compatibility API."""
                return get_device_properties(device).name

            def max_memory_reserved(device = None):
                """MLX peak memory in exact bytes, never below memory_reserved."""
                return _mlx_peak_memory_bytes()

            def empty_cache():
                """Clear MLX cache through torch.cuda.empty_cache()."""
                clear_gpu_memory()

            def memory_current(device = None):
                """Live MLX memory in bytes; the peak is max_*."""
                return _mlx_memory_bytes("get_active_memory")

            def mem_get_info(device = None):
                """(free, total) bytes; free uses live memory, not the peak, so it recovers after a spike."""
                total = int(get_gpu_memory_stats()[2] * 1024 * 1024 * 1024)
                return (max(total - memory_current(), 0), total)

            def reset_peak_memory_stats(device = None):
                """Scope later max_* calls to the run, not earlier model-load peaks."""
                import mlx.core as mx

                reset = _mlx_memory_fn("reset_peak_memory")
                if reset is not None:
                    reset()
                    # mlx zeroes the peak; this allocation re-raises it to current usage, like torch.
                    mx.array(0)

            def synchronize(device = None):
                """Wait for queued MLX work when torch.cuda.synchronize() is called."""
                import mlx.core as mx

                sync = getattr(mx, "synchronize", None)
                if callable(sync):
                    sync()

            cuda.get_device_properties = get_device_properties
            cuda.get_device_name = get_device_name
            cuda.max_memory_reserved = max_memory_reserved
            cuda.max_memory_allocated = max_memory_reserved
            cuda.memory_reserved = memory_current
            cuda.memory_allocated = memory_current
            cuda.empty_cache = empty_cache
            cuda.mem_get_info = mem_get_info
            cuda.reset_peak_memory_stats = reset_peak_memory_stats
            cuda.synchronize = synchronize
            cuda.current_device = lambda: 0
            cuda.device_count = lambda: 1
            cuda.set_device = lambda device = None: None
            cuda.get_device_capability = lambda device = None: (0, 0)
            cuda.is_bf16_supported = lambda *args, **kwargs: is_bfloat16_supported()
            cuda._unsloth_mlx_cuda_compat_api = True

        tensor_to = getattr(torch.Tensor, "to", None)
        if tensor_to is not None and not getattr(tensor_to, "_unsloth_mlx_cuda_noop", False):

            def _coerce_mlx_dtype_to_torch(value):
                """Map MLX dtype objects to their torch dtype equivalents."""
                try:
                    import mlx.core as mx
                except Exception:
                    return value
                dtype_map = {
                    mx.bool_: torch.bool,
                    mx.int8: torch.int8,
                    mx.int16: torch.int16,
                    mx.int32: torch.int32,
                    mx.int64: torch.int64,
                    mx.uint8: torch.uint8,
                    mx.float16: torch.float16,
                    mx.float32: torch.float32,
                    mx.bfloat16: torch.bfloat16,
                }
                mapped = dtype_map.get(value, None)
                if mapped is not None:
                    return mapped
                dtype_name = str(value).rsplit(".", 1)[-1]
                name_map = {
                    "bool_": torch.bool,
                    "int8": torch.int8,
                    "int16": torch.int16,
                    "int32": torch.int32,
                    "int64": torch.int64,
                    "uint8": torch.uint8,
                    "float16": torch.float16,
                    "float32": torch.float32,
                    "bfloat16": torch.bfloat16,
                }
                return name_map.get(dtype_name, value)

            def mlx_tensor_to(self, *args, **kwargs):
                """Ignore CUDA device targets while preserving dtype conversions."""
                args = list(args)
                kwargs = dict(kwargs)
                removed_cuda_device = False
                if args and _is_mlx_cuda_device_target(args[0]):
                    args.pop(0)
                    removed_cuda_device = True
                if _is_mlx_cuda_device_target(kwargs.get("device", None)):
                    kwargs.pop("device", None)
                    removed_cuda_device = True
                if removed_cuda_device and not args:
                    cuda_only_kwargs = ("non_blocking", "copy", "memory_format")
                    if all(key in cuda_only_kwargs for key in kwargs):
                        return self
                if removed_cuda_device and not args and not kwargs:
                    return self
                if args:
                    args[0] = _coerce_mlx_dtype_to_torch(args[0])
                if "dtype" in kwargs:
                    kwargs["dtype"] = _coerce_mlx_dtype_to_torch(kwargs["dtype"])
                return tensor_to(self, *args, **kwargs)

            mlx_tensor_to._unsloth_mlx_cuda_noop = True
            mlx_tensor_to._unsloth_original_to = tensor_to
            torch.Tensor.to = mlx_tensor_to

        tensor_cuda = getattr(torch.Tensor, "cuda", None)
        if tensor_cuda is not None and not getattr(tensor_cuda, "_unsloth_mlx_cuda_noop", False):

            def mlx_tensor_cuda(self, *args, **kwargs):
                """Treat tensor.cuda() as a no-op on MLX."""
                return self

            mlx_tensor_cuda._unsloth_mlx_cuda_noop = True
            mlx_tensor_cuda._unsloth_original_cuda = tensor_cuda
            torch.Tensor.cuda = mlx_tensor_cuda

    _patch_mlx_torch_cuda_compat_api()

    _MLX_TRAINING_CONFIG_FIELDS = {_field.name for _field in _dataclasses.fields(MLXTrainingConfig)}
    _MLX_TRAINING_ARGUMENT_ALIASES = {
        "max_length": "max_seq_length",
        "loraplus_lr_ratio": "lora_plus_ratio",
        "evaluation_strategy": "eval_strategy",
    }
    _MLX_COMPAT_EXTRA_ARGUMENTS = frozenset(
        (
            "bf16",
            "dataloader_num_workers",
            "dataloader_pin_memory",
            "dataset_kwargs",
            "ddp_find_unused_parameters",
            "disable_tqdm",
            "fp16",
            "full_determinism",
            "gradient_checkpointing_kwargs",
            "hub_model_id",
            "hub_token",
            "log_level",
            "padding_free",
            "push_to_hub",
            "remove_unused_columns",
            "save_on_each_node",
            "save_safetensors",
            "torch_compile",
        )
    )
    _MLX_IMPLEMENTED_EXTRA_ARGUMENTS = frozenset(
        (
            "eval_delay",
            "eval_strategy",
            "image_size",
            "include_num_input_tokens_seen",
            "logging_first_step",
            "logging_strategy",
            "preserve_dataset_order",
            "save_strategy",
            "warmup_ratio",
        )
    )
    _MLX_ALLOWED_EXTRA_ARGUMENTS = _MLX_COMPAT_EXTRA_ARGUMENTS | _MLX_IMPLEMENTED_EXTRA_ARGUMENTS

    def _is_mlx_no_save_strategy(value):
        if hasattr(value, "value"):
            value = value.value
        strategy = str(value or "").strip().lower()
        strategy = strategy.rsplit(".", 1)[-1]
        return strategy in ("no", "none", "false")

    # Mirrors zoo's _normalize_mlx_optimizer_name; adamw_8bit is a real MLX optimizer, never collapse it.
    _MLX_ADAMW_OPTIMIZER_ALIASES = frozenset(
        (
            "paged_adamw_8bit",
            "adamw_bnb_8bit",
            "paged_adamw_32bit",
            "adamw_torch",
            "adamw_torch_fused",
            "paged_adamw",
            "adamw_32bit",
            "adamw_hf",
            "adamw_anyprecision",
            "adamw_apex_fused",
        )
    )

    def _normalize_mlx_training_value(key, value):
        if key == "eval_steps" and value is None:
            return 0
        if key == "max_steps" and value is None:
            return -1
        if key == "lora_plus_ratio" and value is None:
            return 0.0
        if key == "num_train_epochs" and value is not None and not isinstance(value, bool):
            try:
                epochs = float(value)
            except (TypeError, ValueError):
                pass
            else:
                if epochs.is_integer():
                    return int(epochs)
        if key == "lr_scheduler_type" and hasattr(value, "value"):
            return value.value
        if key != "optim":
            return value
        try:
            return _normalize_mlx_optimizer_name(value)
        except ValueError:
            # Older unsloth-zoo lacks the CUDA/TRL optimizer aliases, so map the common adamw_* names.
            opt = str(getattr(value, "value", value) or "adamw").strip().lower()
            opt = opt.rsplit(".", 1)[-1].replace("-", "_")
            if opt in _MLX_ADAMW_OPTIMIZER_ALIASES:
                return "adamw"
            raise

    def _mlx_training_argument_values(args, config_class = MLXTrainingConfig):
        values = {}
        for field in _dataclasses.fields(config_class):
            if hasattr(args, field.name):
                values[field.name] = _normalize_mlx_training_value(
                    field.name,
                    getattr(args, field.name),
                )
        for alias, target in _MLX_TRAINING_ARGUMENT_ALIASES.items():
            if target not in values and hasattr(args, alias):
                values[target if target in _MLX_ALLOWED_EXTRA_ARGUMENTS else alias] = getattr(
                    args, alias
                )
        for name in _MLX_ALLOWED_EXTRA_ARGUMENTS:
            if hasattr(args, name):
                values[name] = getattr(args, name)
        trl_arguments = getattr(config_class, "_unsloth_mlx_trl_arguments", None)
        if trl_arguments is not None:
            for name in trl_arguments:
                if name not in values and hasattr(args, name):
                    values[name] = getattr(args, name)
            # Anything else set is refused. Compare to a fresh config: TrainingArguments rewrites fields at init.
            if not isinstance(args, MLXTrainingConfig) and _dataclasses.is_dataclass(args):
                # TRL defaults bf16 on, and older transformers refuses that on a Mac.
                precision = {"bf16": False} if hasattr(args, "bf16") else {}
                fresh = type(args)(output_dir = args.output_dir, **precision)
                for field in _dataclasses.fields(args):
                    if (
                        field.init
                        and field.name not in values
                        and field.name not in ("do_eval", "do_predict", "do_train")
                    ):
                        value = getattr(args, field.name, None)
                        if value != getattr(fresh, field.name, None):
                            values[field.name] = value
        if _is_mlx_no_save_strategy(values.get("save_strategy", None)):
            values["save_steps"] = 0
        return values

    def _split_mlx_trainer_kwargs(
        kwargs,
        extra_trainer_kwargs = (),
        config_class = MLXTrainingConfig,
    ):
        trainer_kwargs = {}
        config_kwargs = {}
        ignored_kwargs = {}
        config_fields = {field.name for field in _dataclasses.fields(config_class)}
        aliases = getattr(
            config_class,
            "_unsloth_mlx_argument_aliases",
            _MLX_TRAINING_ARGUMENT_ALIASES,
        )
        for key, value in kwargs.items():
            if key in _MLX_TRAINER_KWARGS or key in extra_trainer_kwargs:
                trainer_kwargs[key] = value
                continue
            target = aliases.get(key, key)
            if target in config_fields or target in _MLX_ALLOWED_EXTRA_ARGUMENTS:
                config_kwargs[key] = value
            else:
                ignored_kwargs[key] = value
        return trainer_kwargs, config_kwargs, ignored_kwargs

    def _is_mlx_training_args_like(value):
        if isinstance(value, (MLXTrainingConfig, dict, str, os.PathLike)):
            return True
        return any(
            hasattr(value, name)
            for name in (
                "output_dir",
                "per_device_train_batch_size",
                "gradient_accumulation_steps",
                "max_steps",
                "learning_rate",
            )
        )

    def _should_use_trl_positional_schema(args):
        if len(args) < 2:
            return False
        if _is_mlx_training_args_like(args[1]):
            return True
        # TRL callers often pass explicit defaults: SFTTrainer(model, None, None, train_dataset, ...)
        return len(args) >= 3 and args[1] is None and (args[2] is None or callable(args[2]))

    def _assign_mlx_positional_kwarg(kwargs, name, value):
        if name in kwargs:
            raise TypeError(f"UnslothTrainer.__init__() got multiple values for argument {name!r}")
        kwargs[name] = value

    def _normalize_mlx_trainer_init_args(
        args,
        kwargs,
        positional_names = None,
    ):
        kwargs = dict(kwargs)
        if len(args) == 0:
            return kwargs

        if positional_names is None:
            use_trl_schema = _should_use_trl_positional_schema(args)
            positional_names = (
                _TRL_SFT_TRAINER_POSITIONAL_KWARGS
                if use_trl_schema
                else _MLX_TRAINER_POSITIONAL_KWARGS
            )
        if len(args) > len(positional_names):
            raise TypeError(
                f"UnslothTrainer.__init__() takes at most "
                f"{len(positional_names)} positional arguments on MLX "
                f"({len(args)} given)"
            )
        for name, value in zip(positional_names, args):
            _assign_mlx_positional_kwarg(kwargs, name, value)
        return kwargs

    def _is_meaningful_mlx_extra_value(value):
        if value is None or value is False:
            return False
        if isinstance(value, (str, bytes)) and len(value) == 0:
            return False
        if isinstance(value, (dict, list, tuple, set, frozenset)) and len(value) == 0:
            return False
        return True

    def _warn_ignored_mlx_training_args(extra_kwargs):
        names = sorted(
            key
            for key, value in extra_kwargs.items()
            if (key in _MLX_COMPAT_EXTRA_ARGUMENTS and _is_meaningful_mlx_extra_value(value))
        )
        if not names:
            return
        _warnings.warn(
            "Unsloth MLX: accepting but not applying unsupported "
            "TrainingArguments kwargs: "
            f"{', '.join(names)}. These options are not implemented by "
            "MLXTrainer yet.",
            RuntimeWarning,
            stacklevel = 3,
        )

    def _is_meaningful_mlx_trainer_kwarg(key, value):
        if key == "optimizers" and value == (None, None):
            return False
        return _is_meaningful_mlx_extra_value(value)

    def _raise_unsupported_mlx_trainer_kwargs(ignored_kwargs, trainer_name = "SFTTrainer"):
        names = sorted(
            key
            for key, value in ignored_kwargs.items()
            if _is_meaningful_mlx_trainer_kwarg(key, value)
        )
        if not names:
            return
        raise NotImplementedError(
            f"Unsloth MLX: unsupported {trainer_name} kwargs cannot be ignored safely: "
            f"{', '.join(names)}. Remove these kwargs or use a supported MLX "
            "trainer configuration."
        )

    def _raise_unknown_mlx_training_args(extra_kwargs):
        names = sorted(key for key in extra_kwargs if key not in _MLX_ALLOWED_EXTRA_ARGUMENTS)
        if not names:
            return
        raise NotImplementedError(
            "Unsloth MLX: unsupported TrainingArguments/SFTConfig kwargs: "
            f"{', '.join(names)}. Remove these kwargs or use fields implemented "
            "by MLXTrainingConfig."
        )

    def _positive_mlx_context_length(value):
        if value is None or isinstance(value, bool):
            return None
        try:
            length = int(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if length <= 0:
            return None
        return length

    def _positive_mlx_training_number(value):
        if value is None or isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if number <= 0:
            return None
        return number

    def _set_mlx_cuda_style_context_length(args, length):
        args.max_seq_length = length
        args.max_length = length
        args._unsloth_mlx_max_length_value = length
        return args

    class UnslothTrainingArguments(MLXTrainingConfig):
        """MLX-compatible public training arguments for Unsloth notebooks."""

        _unsloth_mlx_argument_aliases = _MLX_TRAINING_ARGUMENT_ALIASES

        def __init__(self, *args, **kwargs):
            if len(args) == 1 and isinstance(args[0], dict):
                kwargs = {**args[0], **kwargs}
            elif len(args) == 1 and isinstance(args[0], (str, os.PathLike)):
                kwargs = {"output_dir": os.fspath(args[0]), **kwargs}
            elif args:
                raise TypeError(
                    "UnslothTrainingArguments on MLX accepts keyword arguments, "
                    "a dict, or a single positional output_dir."
                )

            aliases = self._unsloth_mlx_argument_aliases
            config_fields = {field.name for field in _dataclasses.fields(type(self))}
            max_length_is_alias = "max_length" in aliases
            max_length_value = kwargs.get("max_length", None) if max_length_is_alias else None
            # Only the canonical max_seq_length marks context length explicit; TRL max_length stays a
            # compatibility alias that defers to the model's context length.
            max_seq_length_explicit = (
                _positive_mlx_context_length(kwargs.get("max_seq_length", None)) is not None
            )
            if max_length_is_alias and "max_length" in kwargs and "max_seq_length" not in kwargs:
                kwargs["max_seq_length"] = kwargs["max_length"]
            elif (
                max_length_is_alias
                and "max_length" in kwargs
                and _positive_mlx_context_length(kwargs.get("max_seq_length", None)) is not None
            ):
                max_length_value = kwargs["max_seq_length"]
            if "max_steps" in kwargs and kwargs["max_steps"] is None:
                kwargs["max_steps"] = -1
                kwargs.setdefault("num_train_epochs", 3)
            if "num_train_epochs" in kwargs and "max_steps" not in kwargs:
                kwargs["max_steps"] = -1

            dataset_order_explicit = "dataset_order" in kwargs or bool(
                kwargs.get("preserve_dataset_order", False)
            )
            append_eos_explicit = "append_eos" in kwargs
            grad_clip_explicit = any(
                name in kwargs for name in ("max_grad_norm", "max_grad_value", "max_grad_leaf_norm")
            )
            warmup_ratio = kwargs.get("warmup_ratio", None)
            warmup_steps_supplied = "warmup_steps" in kwargs
            warmup_steps_value = kwargs.get("warmup_steps", None)
            warmup_steps_explicit = False
            if warmup_steps_supplied:
                try:
                    warmup_steps_explicit = int(warmup_steps_value) > 0
                except (TypeError, ValueError):
                    warmup_steps_explicit = True
            filtered_kwargs = {}
            extra_kwargs = {}
            for key, value in kwargs.items():
                target = aliases.get(key, key)
                if key != target and target in kwargs:
                    continue
                value = _normalize_mlx_training_value(target, value)
                if target in config_fields:
                    filtered_kwargs[target] = value
                else:
                    extra_kwargs[target if target in _MLX_ALLOWED_EXTRA_ARGUMENTS else key] = value

            _raise_unknown_mlx_training_args(extra_kwargs)

            if _is_mlx_no_save_strategy(extra_kwargs.get("save_strategy", None)):
                filtered_kwargs["save_steps"] = 0

            if warmup_ratio is not None and not warmup_steps_explicit:
                import math as _math
                max_steps = filtered_kwargs.get(
                    "max_steps",
                    getattr(MLXTrainingConfig, "max_steps", 60),
                )
                try:
                    if int(max_steps) > 0:
                        filtered_kwargs["warmup_steps"] = max(
                            0,
                            _math.ceil(int(max_steps) * float(warmup_ratio)),
                        )
                except (TypeError, ValueError):
                    pass

            super().__init__(**filtered_kwargs)
            self._unsloth_mlx_dataset_order_explicit = dataset_order_explicit
            self._unsloth_mlx_append_eos_explicit = append_eos_explicit
            self._unsloth_mlx_max_seq_length_explicit = max_seq_length_explicit
            self._unsloth_mlx_max_length_value = max_length_value
            if max_length_is_alias and "max_length" in kwargs:
                self.max_length = max_length_value
            self._unsloth_mlx_grad_clip_explicit = grad_clip_explicit
            self._unsloth_mlx_warmup_steps_explicit = warmup_steps_explicit
            self._unsloth_mlx_extra_args = extra_kwargs
            for key, value in extra_kwargs.items():
                setattr(self, key, value)
            _warn_ignored_mlx_training_args(extra_kwargs)
            self._unsloth_mlx_logging_steps_explicit = "logging_steps" in kwargs
            self._unsloth_mlx_initial_logging_steps = self.logging_steps
            self._unsloth_mlx_initial_warmup_steps = self.warmup_steps
            # zoo's eval_steps=0 would silently never evaluate.
            eval_strategy = getattr(self, "eval_strategy", None)
            if getattr(eval_strategy, "value", eval_strategy) == "steps" and not self.eval_steps:
                self.eval_steps = kwargs.get("logging_steps") or 10

    def _resolve_mlx_cuda_style_max_seq_length(args, model = None):
        model_max_seq_length = _positive_mlx_context_length(
            getattr(model, "max_seq_length", None),
        )
        args_max_seq_length = _positive_mlx_context_length(
            getattr(args, "max_seq_length", None),
        )
        args_max_seq_length_explicit = getattr(
            args,
            "_unsloth_mlx_max_seq_length_explicit",
            None,
        )
        if args_max_seq_length_explicit is None:
            default_max_seq_length = getattr(MLXTrainingConfig, "max_seq_length", 2048)
            args_max_seq_length_explicit = (
                args_max_seq_length is not None and args_max_seq_length != default_max_seq_length
            )
        if not args_max_seq_length_explicit:
            args_max_seq_length = None

        if args_max_seq_length is None and model_max_seq_length is not None:
            args_max_seq_length = model_max_seq_length
        elif (
            args_max_seq_length is not None
            and model_max_seq_length is not None
            and args_max_seq_length > model_max_seq_length
        ):
            print(
                "Unsloth: You set `max_seq_length` as "
                f"{args_max_seq_length} but the maximum the model supports is "
                f"{model_max_seq_length}. We shall reduce it."
            )
            args_max_seq_length = model_max_seq_length

        if args_max_seq_length is not None:
            _set_mlx_cuda_style_context_length(args, args_max_seq_length)
            return args

        model_max_length = model_max_seq_length
        if model_max_length is None:
            model_max_length = _positive_mlx_context_length(
                getattr(model, "max_length", None),
            )
        if model_max_length is not None:
            _set_mlx_cuda_style_context_length(args, model_max_length)
            return args

        args_max_length = _positive_mlx_context_length(
            getattr(args, "max_length", None),
        )
        if args_max_length is None:
            args_max_length = _positive_mlx_context_length(
                getattr(args, "_unsloth_mlx_max_length_value", None),
            )
        if args_max_length is not None:
            _set_mlx_cuda_style_context_length(args, args_max_length)
            if model is not None:
                setattr(model, "max_seq_length", args_max_length)
            return args

        _set_mlx_cuda_style_context_length(args, 1024)
        return args

    def _mlx_dataset_order_edited(args):
        return getattr(args, "_unsloth_mlx_dataset_order_implicit", False) and not isinstance(
            args.dataset_order, _MLXImplicitStr
        )

    def _default_mlx_dataset_order(args):
        if (
            not getattr(args, "streaming", False)
            and not getattr(args, "preserve_dataset_order", False)
            and not getattr(args, "group_by_length", False)
            and not getattr(args, "_unsloth_mlx_dataset_order_explicit", False)
            and not _mlx_dataset_order_edited(args)
        ):
            default_order = getattr(MLXTrainingConfig, "dataset_order", "default")
            if getattr(args, "dataset_order", default_order) in (None, default_order):
                args.dataset_order = "torch_randperm"

    def _default_mlx_grad_clip(args):
        if isinstance(args, UnslothTrainingArguments) and not getattr(
            args, "_unsloth_mlx_grad_clip_explicit", False
        ):
            max_grad_norm = _positive_mlx_training_number(
                getattr(args, "max_grad_norm", None),
            )
            max_grad_value = _positive_mlx_training_number(
                getattr(args, "max_grad_value", None),
            )
            max_grad_leaf_norm = _positive_mlx_training_number(
                getattr(args, "max_grad_leaf_norm", None),
            )
            if max_grad_norm is None and max_grad_value is None and max_grad_leaf_norm is None:
                args.max_grad_norm = 1.0

    def _mlx_has_text_completions(args, dataset):
        """True for plain string prompt / completion rows, which no chat template ends."""
        # A one-shot iterator would lose the row read here.
        if dataset is None or iter(dataset) is dataset:
            return False
        row = next(iter(dataset), None)
        if not isinstance(row, dict) or not all(
            isinstance(row.get(key), str) for key in ("prompt", "completion")
        ):
            return False
        # Full-sequence loss renders a text or chat column first, and that already ends its turns.
        other_text = (args.dataset_text_field, "text", "messages", "conversations")
        return args.completion_only_loss is not False or not any(row.get(key) for key in other_text)

    def _apply_unsloth_trainer_mlx_defaults(
        args,
        model = None,
        max_seq_length_explicit = False,
        train_dataset = None,
    ):
        _default_mlx_dataset_order(args)

        if isinstance(args, UnslothTrainingArguments) and not getattr(
            args, "_unsloth_mlx_append_eos_explicit", False
        ):
            # Templated text already ends its turns; plain completions need the EOS TRL appends.
            args.append_eos = _mlx_has_text_completions(args, train_dataset)

        _default_mlx_grad_clip(args)

        if not max_seq_length_explicit:
            _resolve_mlx_cuda_style_max_seq_length(args, model = model)
        return args

    def _mlx_context_length_edited(args):
        initial = getattr(args, "_unsloth_mlx_initial_max_seq_length", None)
        if initial is None:
            return False
        # Assigning zoo's default value over the filled-in one is still an edit.
        replaced = isinstance(initial, _MLXImplicitInt) and not isinstance(
            args.max_seq_length, _MLXImplicitInt
        )
        return replaced or args.max_seq_length != initial

    def _coerce_mlx_training_args(
        args,
        overrides = None,
        config_class = None,
    ):
        overrides = overrides or {}
        if isinstance(args, config_class or MLXTrainingConfig) and not overrides:
            return args
        config_class = config_class or UnslothTrainingArguments
        dataset_order_explicit = None
        append_eos_explicit = None
        max_seq_length_explicit = None
        max_length_value = None
        grad_clip_explicit = None
        if args is None:
            values = {}
        elif isinstance(args, dict):
            values = dict(args)
        elif isinstance(args, (str, os.PathLike)):
            values = {"output_dir": os.fspath(args)}
        else:
            dataset_order_explicit = getattr(
                args,
                "_unsloth_mlx_dataset_order_explicit",
                False,
            ) or _mlx_dataset_order_edited(args)
            append_eos_explicit = getattr(
                args,
                "_unsloth_mlx_append_eos_explicit",
                None,
            )
            max_seq_length_explicit = getattr(
                args,
                "_unsloth_mlx_max_seq_length_explicit",
                None,
            )
            if max_seq_length_explicit is None:
                args_max_seq_length = _positive_mlx_context_length(
                    getattr(args, "max_seq_length", None),
                )
                default_max_seq_length = getattr(MLXTrainingConfig, "max_seq_length", 2048)
                max_seq_length_explicit = (
                    args_max_seq_length is not None
                    and args_max_seq_length != default_max_seq_length
                )
            max_seq_length_explicit = max_seq_length_explicit or _mlx_context_length_edited(args)
            max_length_value = getattr(
                args,
                "_unsloth_mlx_max_length_value",
                getattr(args, "max_length", None),
            )
            grad_clip_explicit = getattr(
                args,
                "_unsloth_mlx_grad_clip_explicit",
                None,
            )
            values = _mlx_training_argument_values(args, config_class)
            if hasattr(args, "max_length"):
                values["max_length"] = getattr(args, "max_length")
            if (
                values.get("warmup_ratio")
                and getattr(args, "_unsloth_mlx_warmup_steps_explicit", True) is False
                and values.get("warmup_steps")
                == getattr(args, "_unsloth_mlx_initial_warmup_steps", values.get("warmup_steps"))
            ):
                if overrides.get("warmup_ratio", values["warmup_ratio"]):
                    values.pop("warmup_steps", None)
                else:
                    values["warmup_steps"] = 0
            if getattr(args, "_unsloth_mlx_logging_steps_explicit", True) is False and values.get(
                "logging_steps"
            ) == getattr(args, "_unsloth_mlx_initial_logging_steps", None):
                values.pop("logging_steps", None)
            # An untouched default norm must not outvote a clip the trainer sets below.
            if (
                not grad_clip_explicit
                and values.get("max_grad_norm") == getattr(config_class, "max_grad_norm", None)
            ) or (
                grad_clip_explicit is False
                and hasattr(config_class, "_unsloth_mlx_trl_arguments")
                and not isinstance(args, _MLXTRLConfig)
                and not any(
                    _positive_mlx_training_number(values.get(name)) is not None
                    for name in ("max_grad_norm", "max_grad_value", "max_grad_leaf_norm")
                )
            ):
                values.pop("max_grad_norm", None)
        for key, value in overrides.items():
            target = key if key == "max_length" else _MLX_TRAINING_ARGUMENT_ALIASES.get(key, key)
            # The canonical spelling wins over its alias, whatever the keyword order.
            if target == key or target not in overrides:
                values[target] = value
        if hasattr(config_class, "_unsloth_mlx_trl_arguments"):
            values["_unsloth_mlx_config_copy"] = True
        coerced = config_class(**values)
        if (
            dataset_order_explicit is not None
            and "dataset_order" not in overrides
            and "preserve_dataset_order" not in overrides
        ):
            coerced._unsloth_mlx_dataset_order_explicit = dataset_order_explicit
        if append_eos_explicit is not None and "append_eos" not in overrides:
            coerced._unsloth_mlx_append_eos_explicit = append_eos_explicit
        if (
            max_seq_length_explicit is not None
            and "max_seq_length" not in overrides
            and (
                "max_length" not in overrides
                or "max_length" not in config_class._unsloth_mlx_argument_aliases
            )
        ):
            coerced._unsloth_mlx_max_seq_length_explicit = max_seq_length_explicit
        if max_length_value is not None and "max_length" not in overrides:
            coerced._unsloth_mlx_max_length_value = max_length_value
            coerced.max_length = max_length_value
        if (
            grad_clip_explicit is not None
            and "max_grad_norm" not in overrides
            and "max_grad_value" not in overrides
            and "max_grad_leaf_norm" not in overrides
        ):
            coerced._unsloth_mlx_grad_clip_explicit = grad_clip_explicit
        return coerced

    _MLX_TRAINER_POSITIONAL_KWARGS = (
        "model",
        "tokenizer",
        "train_dataset",
        "eval_dataset",
        "dataset_text_field",
        "max_seq_length",
        "packing",
        "data_collator",
        "args",
        "formatting_func",
        "processor",
        "callbacks",
    )
    _TRL_SFT_TRAINER_POSITIONAL_KWARGS = (
        "model",
        "args",
        "data_collator",
        "train_dataset",
        "eval_dataset",
        "processing_class",
        "compute_loss_func",
        "compute_metrics",
        "callbacks",
        "optimizers",
        "optimizer_cls_and_kwargs",
        "preprocess_logits_for_metrics",
        "peft_config",
        "formatting_func",
    )
    _MLX_TRAINER_KWARGS = frozenset(_MLX_TRAINER_POSITIONAL_KWARGS)

    def _filter_supported_mlx_trainer_kwargs(trainer_kwargs, extra_trainer_kwargs = ()):
        """Drop inert/empty kwargs unsupported by this zoo MLXTrainer."""
        unsupported = {
            key: value
            for key, value in trainer_kwargs.items()
            if not _mlx_trainer_supports_kwarg(key) and key not in extra_trainer_kwargs
        }
        names = sorted(
            key for key, value in unsupported.items() if _is_meaningful_mlx_extra_value(value)
        )
        if names:
            subject = ", ".join(names)
            verb = "requires" if len(names) == 1 else "require"
            raise NotImplementedError(
                "Unsloth MLX: "
                f"{subject} {verb} an unsloth-zoo build with "
                "matching MLXTrainer support. Upgrade unsloth-zoo together "
                "with unsloth."
            )
        for key in unsupported:
            trainer_kwargs.pop(key, None)
        return trainer_kwargs

    def _is_mlx_native_text_collator(collator):
        """HF pad/copy collators are redundant on MLX; match by class name."""
        for klass in type(collator).__mro__:
            name = klass.__name__
            if name in (
                "DataCollatorForSeq2Seq",
                "DataCollatorWithPadding",
                "DefaultDataCollator",
            ):
                return True
            if name == "DataCollatorForLanguageModeling":
                # Plain causal padding is fine; MLM masking changes semantics.
                return not bool(getattr(collator, "mlm", False))
            if not klass.__module__.startswith("transformers.") and (
                {"__call__", "torch_call", "numpy_call"} & set(vars(klass))
            ):
                return False
        return False

    _MLX_VISION_COLLATOR_FORWARDED_KWARGS = frozenset(
        ("completion_only_loss", "formatting_func", "max_seq_length")
    )
    _MLX_VISION_COLLATOR_IMAGE_KWARGS = frozenset(("image_size", "resize"))
    # Only with train_on_responses_only = True, which passes them on.
    _MLX_VISION_COLLATOR_RESPONSE_KWARGS = (
        "instruction_part",
        "response_part",
        "force_match",
        "num_proc",
        "last_response_only",
        "mask_out_tokens",
    )
    _MLX_VISION_COLLATOR_POSITIONAL_KWARGS = (
        "max_seq_length",
        "formatting_func",
        "resize",
        "ignore_index",
        "train_on_responses_only",
        "instruction_part",
        "response_part",
        "force_match",
        "num_proc",
        "completion_only_loss",
        "pad_to_multiple_of",
        "resize_dimension",
        "snap_to_patch_size",
        "last_response_only",
        "chat_template_kwargs",
        "mask_out_tokens",
    )
    _MLX_VISION_COLLATOR_UNSUPPORTED_DEFAULTS = {
        "ignore_index": -100,
        "train_on_responses_only": False,
        "instruction_part": None,
        "response_part": None,
        "force_match": True,
        "num_proc": None,
        "pad_to_multiple_of": None,
        "resize_dimension": 0,
        "snap_to_patch_size": False,
        "last_response_only": False,
    }

    def _is_default_mlx_vision_collator_value(key, value):
        """Return whether an unsupported collator value is the CUDA default."""
        if key not in _MLX_VISION_COLLATOR_UNSUPPORTED_DEFAULTS:
            return False
        default = _MLX_VISION_COLLATOR_UNSUPPORTED_DEFAULTS[key]
        if default is None:
            return value is None
        if isinstance(default, bool):
            return value is default
        return value == default and type(value) is type(default)

    def _has_mlx_training_arg_value(args, key):
        """Return whether training args already carry an explicit config value."""
        if args is None or isinstance(args, (str, os.PathLike)):
            return False
        if isinstance(args, dict):
            return key in args
        return getattr(args, key, None) is not None

    def _raise_unsupported_mlx_vision_collator_kwargs(collator_kwargs):
        """Reject VLM collator kwargs that cannot be ignored safely on MLX."""
        unsupported = sorted(
            key
            for key, value in collator_kwargs.items()
            if (
                key not in _MLX_VISION_COLLATOR_FORWARDED_KWARGS
                and key not in _MLX_VISION_COLLATOR_IMAGE_KWARGS
                and (
                    (
                        key in _MLX_VISION_COLLATOR_UNSUPPORTED_DEFAULTS
                        and not _is_default_mlx_vision_collator_value(key, value)
                    )
                    or (
                        key not in _MLX_VISION_COLLATOR_UNSUPPORTED_DEFAULTS
                        and _is_meaningful_mlx_extra_value(value)
                    )
                )
            )
        )
        if unsupported:
            raise NotImplementedError(
                "Unsloth MLX: unsupported UnslothVisionDataCollator kwargs "
                f"cannot be ignored safely: {', '.join(unsupported)}."
            )

    def _mlx_is_text_list(value):
        return (
            isinstance(value, list) and bool(value) and all(isinstance(text, str) for text in value)
        )

    def _mlx_detached(value):
        # Copies containers but shares other objects: copying a lazy image would load it.
        shared = {}

        def share(item):
            if isinstance(item, (dict, list, tuple, set, frozenset)):
                for child in item.values() if isinstance(item, dict) else item:
                    share(child)
            else:
                shared[id(item)] = item

        try:
            share(value)
            return _copy.deepcopy(value, shared)
        except Exception:
            return value

    def _mlx_row_formatting_func(formatting_func):
        # Unsloth's CUDA SFT path calls formatting_func on batches, TRL per row.
        batched = None

        def one_row_batch(example):
            return {key: [value] for key, value in example.items()}

        def formatting_func_per_row(example):
            nonlocal batched
            if not isinstance(example, dict):
                return formatting_func(example)
            if batched is None:
                # Built first, apart from the row: the row call may change the row in place.
                batch = one_row_batch(_mlx_detached(example))
                try:
                    texts = formatting_func(example)
                except (IndexError, TypeError):
                    # Other errors are the function's own validation and must surface.
                    try:
                        texts = formatting_func(batch)
                    except Exception:
                        texts = None
                    if not _mlx_is_text_list(texts):
                        raise
                    batched = True
                    return texts
                if not _mlx_is_text_list(texts):
                    # An empty list fits both styles, so the next row decides.
                    if not (isinstance(texts, list) and not texts):
                        batched = False
                    return texts
                batched = True
                return formatting_func(batch)
            if batched:
                return formatting_func(one_row_batch(example))
            return formatting_func(example)

        return formatting_func_per_row

    class UnslothTrainer(MLXTrainer):
        """Backend-aware public trainer that routes supported SFT notebooks to MLX."""

        _unsloth_mlx_trainer_name = "SFTTrainer"
        _unsloth_mlx_positional_kwargs = None
        _unsloth_mlx_extra_kwargs = frozenset()
        _unsloth_mlx_config_class = MLXTrainingConfig

        def _unsloth_mlx_coerce_args(self, args, overrides):
            return _coerce_mlx_training_args(args, overrides)

        def _unsloth_mlx_apply_defaults(self, args, model, max_seq_length_explicit, train_dataset):
            return _apply_unsloth_trainer_mlx_defaults(
                args,
                model = model,
                max_seq_length_explicit = max_seq_length_explicit,
                train_dataset = train_dataset,
            )

        def __init__(self, *args, **kwargs):
            kwargs = _normalize_mlx_trainer_init_args(
                args,
                kwargs,
                self._unsloth_mlx_positional_kwargs,
            )
            processing_class = kwargs.pop("processing_class", None)
            if (
                processing_class is None
                and kwargs.get("tokenizer") is None
                and kwargs.get("processor") is None
                and not isinstance(kwargs.get("data_collator"), UnslothVisionDataCollator)
            ):
                # TRL falls back to the model's own tokenizer too; a vision collator brings its own.
                processing_class = getattr(kwargs.get("model"), "_tokenizer", None)
            processor_from_processing_class = False
            if processing_class is not None:
                if kwargs.get("processor", None) is None:
                    kwargs["processor"] = processing_class
                    processor_from_processing_class = True
                if kwargs.get("tokenizer", None) is None:
                    kwargs["tokenizer"] = getattr(
                        processing_class,
                        "tokenizer",
                        processing_class,
                    )
            kwargs.setdefault("tokenizer", None)

            data_collator = kwargs.pop("data_collator", None)
            response_options = None
            if data_collator is not None:
                if isinstance(data_collator, UnslothVisionDataCollator):
                    collator_processor = getattr(data_collator, "processor", None)
                    if collator_processor is not None and (
                        kwargs.get("processor", None) is None or processor_from_processing_class
                    ):
                        kwargs["processor"] = collator_processor
                        if kwargs.get("tokenizer", None) is None:
                            kwargs["tokenizer"] = getattr(
                                collator_processor,
                                "tokenizer",
                                collator_processor,
                            )
                    collator_kwargs = getattr(data_collator, "kwargs", None) or {}
                    collator_explicit_kwargs = getattr(
                        data_collator,
                        "_unsloth_mlx_explicit_kwargs",
                        set(collator_kwargs),
                    )
                    collator_image_size = collator_kwargs.get(
                        "image_size",
                        collator_kwargs.get("resize", None),
                    )
                    if isinstance(collator_image_size, list):
                        collator_image_size = tuple(collator_image_size)
                    if (
                        isinstance(collator_image_size, str)
                        and collator_image_size.lower() == "max"
                    ):
                        collator_image_size = "max"
                    if "image_size" not in kwargs and (
                        isinstance(collator_image_size, int)
                        or collator_image_size == "max"
                        or (
                            isinstance(collator_image_size, tuple)
                            and len(collator_image_size) == 2
                            and all(isinstance(x, int) for x in collator_image_size)
                        )
                    ):
                        kwargs["image_size"] = collator_image_size
                    for collator_key in _MLX_VISION_COLLATOR_FORWARDED_KWARGS:
                        collator_defaulted_value = collator_key not in collator_explicit_kwargs
                        if collator_defaulted_value and _has_mlx_training_arg_value(
                            kwargs.get("args"), collator_key
                        ):
                            continue
                        if (
                            collator_key in collator_kwargs
                            and collator_key not in kwargs
                            and collator_kwargs[collator_key] is not None
                        ):
                            kwargs[collator_key] = collator_kwargs[collator_key]
                    if collator_kwargs.get("train_on_responses_only") and not getattr(
                        self, "preference_kind", None
                    ):
                        collator_kwargs = dict(collator_kwargs)
                        del collator_kwargs["train_on_responses_only"]
                        response_options = {
                            key: collator_kwargs.pop(key)
                            for key in _MLX_VISION_COLLATOR_RESPONSE_KWARGS
                            if key in collator_kwargs
                        }
                    _raise_unsupported_mlx_vision_collator_kwargs(collator_kwargs)
                elif _is_mlx_native_text_collator(data_collator):
                    pass
                else:
                    raise NotImplementedError(
                        "Unsloth MLX: custom data_collator is not supported by "
                        "MLXTrainer. Pass the dataset directly or use the MLX "
                        "trainer's native batching path."
                    )

            if kwargs.get("formatting_func") is not None:
                kwargs["formatting_func"] = _mlx_row_formatting_func(kwargs["formatting_func"])
            trainer_kwargs, config_kwargs, ignored_kwargs = _split_mlx_trainer_kwargs(
                kwargs,
                self._unsloth_mlx_extra_kwargs,
                self._unsloth_mlx_config_class,
            )
            _raise_unsupported_mlx_trainer_kwargs(ignored_kwargs, self._unsloth_mlx_trainer_name)
            trainer_kwargs = _filter_supported_mlx_trainer_kwargs(
                trainer_kwargs,
                self._unsloth_mlx_extra_kwargs,
            )
            trainer_kwargs["args"] = self._unsloth_mlx_coerce_args(
                trainer_kwargs.get("args"),
                config_kwargs,
            )
            trainer_kwargs["args"] = self._unsloth_mlx_apply_defaults(
                trainer_kwargs["args"],
                trainer_kwargs.get("model"),
                trainer_kwargs.get("max_seq_length") is not None,
                # A formatting_func renders its own text.
                None
                if trainer_kwargs.get("formatting_func") is not None
                else trainer_kwargs.get("train_dataset"),
            )

            super().__init__(**trainer_kwargs)
            self.processing_class = (
                processing_class
                if processing_class is not None
                else self.processor or self.tokenizer
            )
            if trainer_kwargs.get("max_seq_length") is not None and not getattr(
                self, "preference_kind", None
            ):
                _set_mlx_cuda_style_context_length(
                    self.args,
                    self.args.max_seq_length,
                )
            self._unsloth_mlx_ignored_trainer_kwargs = ignored_kwargs
            if response_options is not None:
                _mlx_zoo_trainer.train_on_responses_only(
                    self, tokenizer = self.processor or self.tokenizer, **response_options
                )

    class UnslothVisionDataCollator:
        def __init__(
            self,
            model = None,
            processor = None,
            *args,
            **kwargs,
        ):
            explicit_kwargs = set(kwargs)
            if len(args) > len(_MLX_VISION_COLLATOR_POSITIONAL_KWARGS):
                raise TypeError(
                    "UnslothVisionDataCollator on MLX accepts at most "
                    f"{len(_MLX_VISION_COLLATOR_POSITIONAL_KWARGS)} positional "
                    "options after model and processor."
                )
            for key, value in zip(_MLX_VISION_COLLATOR_POSITIONAL_KWARGS, args):
                if key in kwargs:
                    raise TypeError(
                        f"UnslothVisionDataCollator got multiple values for argument {key!r}"
                    )
                kwargs[key] = value
                explicit_kwargs.add(key)
            if "completion_only_loss" not in kwargs:
                kwargs["completion_only_loss"] = True
            self.model = model
            self.processor = processor
            self.args = ()
            self.kwargs = kwargs
            self._unsloth_mlx_explicit_kwargs = explicit_kwargs

        def __call__(self, features):
            raise NotImplementedError(
                "Unsloth: UnslothVisionDataCollator is a compatibility placeholder "
                "on MLX. Pass the dataset to UnslothTrainer; MLXTrainer performs "
                "vision batching internally."
            )

    def get_chat_template(*args, **kwargs):
        """Apply an Unsloth chat template through a lazy MLX-safe import."""
        from .chat_templates import get_chat_template as _get_chat_template
        return _get_chat_template(*args, **kwargs)

    def apply_chat_template(*args, **kwargs):
        """Format a dataset with an Unsloth chat template through a lazy import."""
        from .chat_templates import apply_chat_template as _apply_chat_template
        return _apply_chat_template(*args, **kwargs)

    def standardize_data_formats(*args, **kwargs):
        """Normalize ShareGPT-style datasets through the shared zoo helper."""
        from unsloth_zoo.dataset_utils import standardize_data_formats as _standardize_data_formats
        return _standardize_data_formats(*args, **kwargs)

    def standardize_sharegpt(*args, **kwargs):
        """Alias ShareGPT standardization to the shared dataset-format helper."""
        return standardize_data_formats(*args, **kwargs)

    def to_sharegpt(*args, **kwargs):
        from .chat_templates import to_sharegpt as _to_sharegpt
        return _to_sharegpt(*args, **kwargs)

    from unsloth_zoo import rl_environments as _rl_environments

    check_python_modules = _rl_environments.check_python_modules
    create_locked_down_function = _rl_environments.create_locked_down_function
    execute_with_time_limit = _rl_environments.execute_with_time_limit
    Benchmarker = _rl_environments.Benchmarker
    is_port_open = _rl_environments.is_port_open
    launch_openenv = _rl_environments.launch_openenv

    def train_on_responses_only(*args, **kwargs):
        """Mask non-response tokens through the shared zoo dataset helper."""
        # Prefer the chat_templates export, which bounds the zoo's map() workers; it is None without torch.
        from .chat_templates import train_on_responses_only as _train_on_responses_only

        if _train_on_responses_only is None:
            from unsloth_zoo.dataset_utils import (
                train_on_responses_only as _train_on_responses_only,
            )
        return _train_on_responses_only(*args, **kwargs)

    def check_dataset(*args, **kwargs):
        from .chat_templates import check_dataset as _check_dataset
        return _check_dataset(*args, **kwargs)

    def PatchDPOTrainer():
        """No-op on MLX: trl's preference trainers already resolve to the MLX ones."""

    def PatchKTOTrainer():
        """No-op on MLX: trl's preference trainers already resolve to the MLX ones."""

    def PatchFastRL(algorithm = None, FastLanguageModel = None):
        """No-op on MLX: trl's RL trainers already resolve to the MLX ones."""

    _mlx_trl_mapped_names = {"SFTConfig", "SFTTrainer"}

    def _safe_mlx_trl_star_exports(_trl, exports):
        """Return importable TRL star exports plus the MLX SFT shims."""
        safe_exports = []
        for name in exports:
            try:
                getattr(_trl, name)
            except Exception:
                continue
            safe_exports.append(name)
        for name in sorted(_mlx_trl_mapped_names):
            if name not in safe_exports:
                safe_exports.append(name)
        return safe_exports

    # Stub trl trainers with no MLX implementation so they fail clearly instead of deep in torch code.
    _MLX_UNSUPPORTED_TRL_TRAINERS = (
        "PPOTrainer",
        "RewardTrainer",
    )

    def _make_mlx_unsupported_trl_trainer(name, supported):
        def __init__(self, *args, **kwargs):
            raise NotImplementedError(
                f"Unsloth: {name} is not yet supported on the MLX (Apple Silicon) "
                f"backend, which runs {', '.join(supported)}; use a CUDA/ROCm GPU "
                f"for {name}."
            )

        return type(name, (), {"__init__": __init__, "_unsloth_mlx_unsupported": True})

    class _MLXSFTConfig(UnslothTrainingArguments):
        """Keeps TRL's 3 epoch default; the native MLX config would silently stop at 60 steps."""

        def __init__(self, *args, **kwargs):
            keys = set(kwargs)
            if len(args) == 1 and isinstance(args[0], dict):
                keys |= set(args[0])
            if not ({"max_steps", "num_train_epochs"} & keys):
                kwargs.setdefault("num_train_epochs", 3)
            super().__init__(*args, **kwargs)

    # TRL's own defaults: zoo's base config would run DPO at 200x the learning rate with no signal.
    _MLX_TRL_CONFIG_DEFAULTS = {
        "dataset_order": None,
        "eval_strategy": "no",
        "gradient_accumulation_steps": 1,
        "learning_rate": 1e-6,
        "logging_steps": 10,
        "max_grad_norm": 1.0,
        "max_seq_length": None,
        "max_steps": -1,
        "num_train_epochs": 3,
        "per_device_train_batch_size": 8,
        "save_steps": 500,
        "warmup_steps": 0,
        "weight_decay": 0.0,
    }
    # Defaults TRL changed: stem -> first release, new defaults.
    _MLX_TRL_VERSIONED_DEFAULTS = {
        "DPO": ("0.29.0", {"max_prompt_length": None, "truncation_mode": "keep_start"}),
        "GRPO": ("1.10.0", {"max_completion_length": 512}),
    }
    # What HfArgumentParser needs where zoo's own annotation is missing, too narrow or refused.
    _MLX_TRL_CONFIG_TYPES = {
        "dataset_order": _Optional[str],
        "eval_strategy": str,
        "max_seq_length": _Optional[int],
        "num_train_epochs": float,
        "scale_rewards": str,
    }
    _MLX_TRL_INERT_CONFIG_VALUES = {
        "base_model_attribute_name": "model",
        "cache_implementation": None,
        "ds3_gather_for_generation": True,
        "f_divergence_type": "reverse_kl",
        "is_encoder_decoder": None,
        "label_pad_token_id": -100,
        "ld_alpha": None,
        "model_init_kwargs": None,
        "padding_value": None,
        "ref_model_init_kwargs": None,
        "rpo_alpha": None,
        "tools": None,
        "use_liger_loss": False,
        "use_logits_to_keep": False,
        "use_transformers_paged": False,
        "use_weighting": False,
        "wandb_log_unique_prompts": False,
    }

    class _MLXImplicitStr(str):
        pass

    class _MLXImplicitInt(int):
        pass

    _MLX_IMPLICIT_TYPES = (_MLXImplicitStr, _MLXImplicitInt)

    class _MLXTRLConfig(_MLXSFTConfig):
        _unsloth_mlx_trl_arguments = (*_MLX_TRL_INERT_CONFIG_VALUES, "f_alpha_divergence_coef")

        def __init__(self, *args, **kwargs):
            if len(args) == 1 and isinstance(args[0], dict):
                kwargs = {**args[0], **kwargs}
                args = ()
            fields = _dataclasses.fields(type(self))
            config_fields = {field.name for field in fields}
            # HfArgumentParser and dataclasses.replace pass every field, untouched defaults included.
            if not kwargs.pop("_unsloth_mlx_config_copy", False) and config_fields <= set(kwargs):
                for field in fields:
                    value = kwargs[field.name]
                    if value == field.default or isinstance(value, _MLX_IMPLICIT_TYPES):
                        del kwargs[field.name]
            # A value set on either other knob decides the clip, so TRL's default norm must stay out of it.
            if (
                kwargs.get("max_grad_value") is not None
                or kwargs.get("max_grad_leaf_norm") is not None
            ):
                kwargs.setdefault("max_grad_norm", 0.0)
            divergence = kwargs.get("f_divergence_type", "reverse_kl")
            # Only alpha_divergence reads it, and its default differs across TRL releases.
            if getattr(divergence, "value", divergence) == "reverse_kl":
                kwargs.pop("f_alpha_divergence_coef", None)
            for key, value in _MLX_TRL_INERT_CONFIG_VALUES.items():
                if key not in config_fields and key in kwargs:
                    # None: some TRL releases default these fields to it.
                    if getattr(kwargs[key], "value", kwargs[key]) in (value, None):
                        del kwargs[key]
            super().__init__(*args, **kwargs)
            # Typed so a dataclasses.replace clone can tell zoo's default from an explicit equal value.
            for key, implicit in (
                ("dataset_order", _MLXImplicitStr),
                ("max_seq_length", _MLXImplicitInt),
            ):
                if getattr(self, key) is None:
                    setattr(self, key, implicit(getattr(MLXTrainingConfig, key)))
            self._unsloth_mlx_initial_max_seq_length = self.max_seq_length
            self._unsloth_mlx_dataset_order_implicit = isinstance(
                self.dataset_order, _MLXImplicitStr
            )

    def _resolve_mlx_trl_grad_clip(args):
        no_other_clip = args.max_grad_value is None and args.max_grad_leaf_norm is None
        if no_other_clip and (args.max_grad_norm or 0) <= 0:
            # TRL only clips on a positive norm; zoo would fall back to leaf clipping at 1.0.
            args.max_grad_leaf_norm = 0.0
        elif (
            not no_other_clip
            and not getattr(args, "_unsloth_mlx_grad_clip_explicit", False)
            and args.max_grad_norm == type(args).max_grad_norm
        ):
            args.max_grad_norm = 0.0

    class _MLXTRLPolicyTrainer(UnslothTrainer):
        _unsloth_mlx_keep_dataset_order = False

        def __init__(self, *args, **kwargs):
            kwargs = _normalize_mlx_trainer_init_args(
                args,
                kwargs,
                self._unsloth_mlx_positional_kwargs,
            )
            for key in ("model", "ref_model"):
                if isinstance(kwargs.get(key), (str, os.PathLike)):
                    raise NotImplementedError(
                        f"Unsloth MLX: {self._unsloth_mlx_trainer_name} needs {key} loaded "
                        "with FastLanguageModel.from_pretrained, not a model name."
                    )
            super().__init__(**kwargs)

        def _unsloth_mlx_coerce_args(self, args, overrides):
            if self.preference_kind == "grpo" and args is not None:
                # Its config resolution is not idempotent, and TRL's fills in both batch knobs zoo requires one of.
                if overrides or not isinstance(args, (self.config_class, dict, str, os.PathLike)):
                    raise NotImplementedError(
                        "Unsloth MLX: set every GRPO option on a GRPOConfig built after "
                        "`import unsloth`, not on an existing config or the trainer."
                    )
            if isinstance(args, self.config_class) and not overrides:
                return args
            # A native zoo config with no clip set means zoo's leaf default, not TRL's "off".
            if (
                isinstance(args, MLXTrainingConfig)
                and not isinstance(args, (_MLXTRLConfig, UnslothTrainingArguments))
                and (args.max_grad_norm or 0) <= 0
                and args.max_grad_value is None
                and args.max_grad_leaf_norm is None
                and not {"max_grad_norm", "max_grad_value", "max_grad_leaf_norm"} & set(overrides)
            ):
                overrides = {**overrides, "max_grad_leaf_norm": 1.0}
            return _coerce_mlx_training_args(args, overrides, self._unsloth_mlx_config_class)

        def _unsloth_mlx_apply_defaults(self, args, model, max_seq_length_explicit, train_dataset):
            # args may be the caller's config, which another trainer can reuse.
            args = _copy.copy(args)
            if not self._unsloth_mlx_keep_dataset_order:
                _default_mlx_dataset_order(args)
            if isinstance(args, _MLXTRLConfig):
                _resolve_mlx_trl_grad_clip(args)
            model_length = _positive_mlx_context_length(getattr(model, "max_seq_length", None))
            args_explicit = getattr(args, "_unsloth_mlx_max_seq_length_explicit", None)
            if args_explicit is None:
                args_explicit = args.max_seq_length != MLXTrainingConfig.max_seq_length
            args_explicit = (
                max_seq_length_explicit or args_explicit or _mlx_context_length_edited(args)
            )
            if model_length is not None and (
                not args_explicit or args.max_seq_length > model_length
            ):
                args.max_seq_length = model_length
            if not args_explicit:
                # A trainer's own resolved length is not an edit if that config is reused.
                args._unsloth_mlx_initial_max_seq_length = args.max_seq_length
            return args

    _MLX_TRL_POLICY_TRAINERS = (
        (
            "DPO",
            "MLXDPOTrainer",
            "MLXDPOConfig",
            (
                "model",
                "ref_model",
                "args",
                "data_collator",
                "train_dataset",
                "eval_dataset",
                "processing_class",
                "compute_metrics",
                "callbacks",
                "optimizers",
                "optimizer_cls_and_kwargs",
                "preprocess_logits_for_metrics",
                "peft_config",
            ),
            ("ref_model",),
            False,
        ),
        (
            "ORPO",
            "MLXORPOTrainer",
            "MLXORPOConfig",
            (
                "model",
                "args",
                "data_collator",
                "train_dataset",
                "eval_dataset",
                "processing_class",
                "model_init",
                "callbacks",
                "optimizers",
                "preprocess_logits_for_metrics",
                "peft_config",
                "compute_metrics",
            ),
            (),
            False,
        ),
        (
            # TRL cuts KTO batches in dataset order: each row's KL pair is its neighbor in the batch.
            "KTO",
            "MLXKTOTrainer",
            "MLXKTOConfig",
            (
                "model",
                "ref_model",
                "args",
                "train_dataset",
                "eval_dataset",
                "processing_class",
                "data_collator",
                "model_init",
                "callbacks",
                "optimizers",
                "preprocess_logits_for_metrics",
                "peft_config",
                "compute_metrics",
                "model_adapter_name",
                "ref_adapter_name",
            ),
            ("ref_model", "model_adapter_name", "ref_adapter_name"),
            True,
        ),
        (
            "GRPO",
            "MLXGRPOTrainer",
            "MLXGRPOConfig",
            (
                "model",
                "reward_funcs",
                "args",
                "train_dataset",
                "eval_dataset",
                "processing_class",
                "reward_processing_classes",
                "callbacks",
                "optimizers",
                "peft_config",
            ),
            ("reward_funcs", "reward_processing_classes", "teacher_model"),
            True,
        ),
        (
            "CPO",
            "MLXCPOTrainer",
            "MLXCPOConfig",
            (
                "model",
                "args",
                "data_collator",
                "train_dataset",
                "eval_dataset",
                "processing_class",
                "model_init",
                "callbacks",
                "optimizers",
                "preprocess_logits_for_metrics",
                "peft_config",
                "compute_metrics",
            ),
            (),
            False,
        ),
    )

    def _mlx_trl_config_fields(stem, zoo_config):
        zoo_fields = {field.name: field for field in _dataclasses.fields(zoo_config)}
        defaults = dict(_MLX_TRL_CONFIG_DEFAULTS)
        if stem in _MLX_TRL_VERSIONED_DEFAULTS:
            since, changed = _MLX_TRL_VERSIONED_DEFAULTS[stem]
            # Read the install, not trl.__version__: touching the module can pull torch.
            try:
                if _Version(_package_version("trl")) >= _Version(since):
                    defaults.update(changed)
            except _PackageNotFoundError:
                pass
        if "scale_rewards" in zoo_fields:
            defaults["scale_rewards"] = zoo_fields["scale_rewards"].default
        fields = [
            (name, _MLX_TRL_CONFIG_TYPES.get(name) or zoo_fields[name].type, value)
            for name, value in defaults.items()
        ]
        if stem == "DPO":
            # HfArgumentParser drops a plain default on a list field, and TRL types this one list[str].
            fields.append(
                ("loss_type", list[str], _dataclasses.field(default_factory = lambda: ["sigmoid"]))
            )
        # UnslothTrainingArguments' copy of each field would hide the zoo config's own default.
        declared = {name for name, *_ in fields}
        base_fields = {field.name: field for field in _dataclasses.fields(MLXTrainingConfig)}
        for name, field in zoo_fields.items():
            base = base_fields.get(name)
            if base is None or name in declared:
                continue
            if (field.default, field.default_factory) == (base.default, base.default_factory):
                continue
            fields.append(
                (
                    name,
                    field.type,
                    _dataclasses.field(
                        default = field.default, default_factory = field.default_factory
                    ),
                )
            )
        return fields

    def _build_mlx_trl_policy_trainers():
        aliases = {
            key: value
            for key, value in _MLX_TRAINING_ARGUMENT_ALIASES.items()
            if key != "max_length"
        }
        built = {}
        for stem, trainer, config, positional, extra, keep_order in _MLX_TRL_POLICY_TRAINERS:
            zoo_trainer = getattr(_mlx_zoo_trainer, trainer, None)
            zoo_config = getattr(_mlx_zoo_trainer, config, None)
            if zoo_trainer is None or zoo_config is None:
                continue
            # Real field defaults, since HfArgumentParser reads them instead of calling the config bare.
            config_class = _dataclasses.make_dataclass(
                f"{stem}Config",
                _mlx_trl_config_fields(stem, zoo_config),
                bases = (_MLXTRLConfig, zoo_config),
                init = False,
                namespace = {"__module__": __name__, "_unsloth_mlx_argument_aliases": aliases},
            )
            built[f"{stem}Config"] = config_class
            # Pickle finds a class by module and name; importing unsloth also installs the trl shim.
            globals()[f"{stem}Config"] = config_class
            built[f"{stem}Trainer"] = type(
                f"{stem}Trainer",
                (_MLXTRLPolicyTrainer, zoo_trainer),
                {
                    "_unsloth_mlx_trainer_name": f"{stem}Trainer",
                    "_unsloth_mlx_positional_kwargs": positional,
                    "_unsloth_mlx_extra_kwargs": frozenset(extra),
                    "_unsloth_mlx_config_class": config_class,
                    "_unsloth_mlx_keep_dataset_order": keep_order,
                },
            )
        return built

    from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
    from importlib.metadata import version as _package_version

    from packaging.version import Version as _Version

    from ._mlx_trl_all import (
        install_lazy_trl_all as _install_lazy_trl_all,
        raw_trl_all as _raw_trl_all,
    )

    def _install_mlx_trl_sft_shim():
        """Install MLX-backed TRL SFT shims without replacing the TRL module."""
        _trl = _sys.modules.get("trl")
        if _trl is None:
            try:
                import trl as _trl
            except ImportError:
                _trl = _types.ModuleType("trl")
                _trl.__version__ = "0.0.0+unsloth-mlx"
                _trl.__package__ = "trl"
                _trl.__path__ = []
                _trl.__spec__ = _machinery.ModuleSpec("trl", loader = None, is_package = True)
                _sys.modules["trl"] = _trl

        _mapped = {"SFTConfig": _MLXSFTConfig, "SFTTrainer": UnslothTrainer}
        _mapped.update(_build_mlx_trl_policy_trainers())
        for _name, _shim in _mapped.items():
            setattr(_trl, _name, _shim)
        _mlx_trl_mapped_names.update(_mapped)
        _supported = sorted(
            _name[: -len("Trainer")] for _name in _mapped if _name.endswith("Trainer")
        )
        # Names come from trl's __all__, never a getattr probe: that triggers trl's lazy import and pulls torch.
        _trl_exports = set(_raw_trl_all(_trl))
        # Stub every non-SFT trl trainer so newer ones fail clearly too; take names from __all__ and never resolve them, since that pulls torch.
        _unsupported = set(_MLX_UNSUPPORTED_TRL_TRAINERS) | {
            _n for _n in _trl_exports if _n.endswith("Trainer")
        }
        _unsupported -= set(_mapped)
        for _name in _unsupported:
            _current = vars(_trl).get(_name)
            if getattr(_current, "_unsloth_mlx_unsupported", False):
                continue
            if _name in _trl_exports or _current is not None:
                setattr(_trl, _name, _make_mlx_unsupported_trl_trainer(_name, _supported))
        # Filtered on first read of trl.__all__: resolving every name here imported all of trl (datasets, peft, ...).
        _install_lazy_trl_all(_trl, _safe_mlx_trl_star_exports)
        _trl.__UNSLOTH_MLX_COMPAT__ = True

    def _install_mlx_unsloth_trainer_shim():
        module_name = f"{__name__}.trainer"
        _trainer = _types.ModuleType(module_name)
        _trainer.__package__ = __name__
        _trainer.__spec__ = _machinery.ModuleSpec(module_name, loader = None)
        _trainer.MLXTrainer = MLXTrainer
        _trainer.MLXTrainingConfig = MLXTrainingConfig
        _trainer.UnslothTrainer = UnslothTrainer
        _trainer.UnslothTrainingArguments = UnslothTrainingArguments
        _trainer.UnslothVisionDataCollator = UnslothVisionDataCollator
        _sys.modules[module_name] = _trainer
        globals()["trainer"] = _trainer

    _install_mlx_trl_sft_shim()
    _install_mlx_unsloth_trainer_shim()

else:
    try:
        from .import_fixes import snapshot_cudnn_sdpa_before_import as _snapshot_cudnn_sdpa
        _snapshot_cudnn_sdpa()
        del _snapshot_cudnn_sdpa
    except Exception:
        pass
    try:
        # GPU path: load everything from _gpu_init
        from ._gpu_init import *
        from ._gpu_init import __version__
        _IS_CPU_BACKEND = False
    except _CPUBackendSelected:
        _IS_CPU_BACKEND = True
        _sys_mod = __import__("sys").modules
        _sys_mod.pop(f"{__name__}._gpu_init", None)
        del _sys_mod
        from ._cpu_init import *  # __all__ carries __version__

    # UNSLOTH_OOM_SNAPSHOT=1 / <dir>: dump CUDA allocator history on out of memory.
    if not _IS_CPU_BACKEND and __import__("os").environ.get("UNSLOTH_OOM_SNAPSHOT"):
        try:
            from .oom_snapshot import (
                enable_oom_snapshot as _enable_oom_snapshot,
                oom_snapshot_dir as _oom_dir,
            )
            if _oom_dir() is not None:
                _enable_oom_snapshot()
            del _enable_oom_snapshot, _oom_dir
        except Exception:
            pass

    # Both backends: the CPU path never runs _gpu_init.
    try:
        from ._tokenizer_conversion import (
            fix_transformers_repeated_tokenizer_conversion as _fix_tokenizer_conversion,
        )
        _fix_tokenizer_conversion()
        del _fix_tokenizer_conversion
    except Exception:
        pass
    try:
        from .import_fixes import fix_transformers_deepseek_v41_native as _fix_dsv41
        _fix_dsv41()
        del _fix_dsv41
    except Exception:
        pass
    try:
        from .import_fixes import fix_transformers_nemochonk_native as _fix_nemochonk
        _fix_nemochonk()
        del _fix_nemochonk
    except Exception:
        pass
    try:
        from .import_fixes import (
            fix_transformers_mistral_tokenizer_choice as _fix_mistral_tokenizer,
        )
        _fix_mistral_tokenizer()
        del _fix_mistral_tokenizer
    except Exception:
        pass
    try:
        from .import_fixes import fix_transformers_lora_of_a_bare_encoder as _fix_encoder_lora
        _fix_encoder_lora()
        del _fix_encoder_lora
    except Exception:
        pass
    try:
        from .import_fixes import fix_transformers_adapter_tensor_names as _fix_adapter_names
        _fix_adapter_names()
        del _fix_adapter_names
    except Exception:
        pass
    try:
        from ._saved_layouts import install as _install_saved_layouts
        _install_saved_layouts()
        del _install_saved_layouts
    except Exception:
        pass
    try:
        from .import_fixes import patch_trainer_max_steps_none as _patch_max_steps_none
        _patch_max_steps_none()
        del _patch_max_steps_none
    except Exception:
        pass
    try:
        from .import_fixes import patch_trainer_zero_steps as _patch_zero_steps
        _patch_zero_steps()
        del _patch_zero_steps
    except Exception:
        pass
    try:
        from .import_fixes import patch_align_special_tokens_baked_eos as _patch_baked_eos
        _patch_baked_eos()
        del _patch_baked_eos
    except Exception:
        pass
    try:
        from .import_fixes import patch_trainer_torchao_block_size as _patch_torchao_block_size
        _patch_torchao_block_size()
        del _patch_torchao_block_size
    except Exception:
        pass
    try:
        from .import_fixes import (
            patch_trainer_resume_converted_weights as _patch_resume_converted,
        )
        _patch_resume_converted()
        del _patch_resume_converted
    except Exception:
        pass
    try:
        from .import_fixes import (
            patch_trainer_resume_without_grad_scaler as _patch_resume_scaler,
        )
        _patch_resume_scaler()
        del _patch_resume_scaler
    except Exception:
        pass
    try:
        from .import_fixes import fix_gemma4_string_tool_arguments as _fix_gemma4_tool_args
        _fix_gemma4_tool_args()
        del _fix_gemma4_tool_args
    except Exception:
        pass

    # Raw Accelerator.prepare() loops never reach the Trainer init that also installs these.
    try:
        if not _IS_CPU_BACKEND:
            from .models.fsdp2 import install_fsdp2_hooks as _install_fsdp2_hooks
            _install_fsdp2_hooks()
            del _install_fsdp2_hooks
    except Exception:
        pass

    # With UNSLOTH_FSDP2=1 only the Trainer shards natively; a custom loop's Accelerator keeps accelerate's FSDP2.
    try:
        from .fsdp2_launch import (
            install_raw_accelerator_fsdp2_fallback as _install_raw_accelerator_fallback,
        )
        _install_raw_accelerator_fallback()
        del _install_raw_accelerator_fallback
    except Exception:
        pass

    # FastSentenceTransformer never runs the loaders that wrap Trainer.__init__, so UNSLOTH_FSDP2=1 would use DDP.
    from .fsdp2_launch import install_native_fsdp2_trainer_init as _install_native_trainer_init

    _install_native_trainer_init()
    del _install_native_trainer_init

    if any(
        os.environ.get(_name, "").strip() not in ("", "1")
        for _name in ("UNSLOTH_TP_SIZE", "UNSLOTH_PP_SIZE", "UNSLOTH_CP_SIZE", "UNSLOTH_EP_SIZE")
    ):
        from .models.tp_env import (
            install_tensor_parallel_env_trainer_init as _install_tp_trainer_init,
        )
        _install_tp_trainer_init()
        del _install_tp_trainer_init

    def get_gpu_memory_stats():
        """Return CUDA/ROCm/XPU/NPU device stats, peak memory, and total memory in GiB."""
        try:
            import torch

            if hasattr(torch, "xpu") and torch.xpu.is_available():
                props = torch.xpu.get_device_properties(0)
                peak = (
                    torch.xpu.max_memory_reserved()
                    if hasattr(torch.xpu, "max_memory_reserved")
                    else torch.xpu.max_memory_allocated()
                )
                total = getattr(props, "total_memory", 0)
                return props, _bytes_to_gb(peak), _bytes_to_gb(total) or 1.0
            if hasattr(torch, "cuda") and torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                peak = torch.cuda.max_memory_reserved()
                total = getattr(props, "total_memory", 0)
                return props, _bytes_to_gb(peak), _bytes_to_gb(total) or 1.0
            # Last, so no existing device changes branch. npu fell through to a fake 1 GiB.
            if hasattr(torch, "npu") and torch.npu.is_available():
                props = torch.npu.get_device_properties(0)
                peak = (
                    torch.npu.max_memory_reserved()
                    if hasattr(torch.npu, "max_memory_reserved")
                    else torch.npu.max_memory_allocated()
                )
                total = getattr(props, "total_memory", 0)
                return props, _bytes_to_gb(peak), _bytes_to_gb(total) or 1.0
        except Exception:
            pass
        stats = _UnslothDeviceStats("Unknown GPU", 0)
        return stats, 0.0, 1.0

    def clear_gpu_memory():
        """Clear cached GPU memory on CUDA, ROCm, XPU, or NPU when available."""
        try:
            import torch
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                torch.xpu.empty_cache()
            elif hasattr(torch, "cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "npu") and torch.npu.is_available():
                torch.npu.empty_cache()
        except Exception:
            pass


from .tiling import tile_mlp, untile_mlp

# A pip --target / PYTHONPATH layout makes dill pickle modules by value, breaking dataset fingerprints.
try:
    from .import_fixes import fix_dill_module_by_value_pickling as _fix_dill
    _fix_dill()
    del _fix_dill
except Exception:
    pass

try:
    from .import_fixes import fix_slow_tokenizer_pickling as _fix_tokenizer_pickling
    _fix_tokenizer_pickling()
    del _fix_tokenizer_pickling
except Exception:
    pass

try:
    from .import_fixes import fix_transformers_sentencepiece_protobuf as _fix_sentencepiece_protobuf
    _fix_sentencepiece_protobuf()
    del _fix_sentencepiece_protobuf
except Exception:
    pass

# GPU backend only: the CPU backend (and MLX) never loads unsloth.kernels, and sets no compile cache tag.
if not globals().get("_IS_CPU_BACKEND", True):
    try:
        from .kernels.triton_launch import sync_compile_cache_tag_to_workers as _sync_tag
        _sync_tag()
        del _sync_tag
    except Exception:
        pass

# Last, after every import that may pull in vLLM (import_fixes.restore_cudnn_sdpa_after_import).
if not globals().get("_IS_CPU_BACKEND", True):
    try:
        from .import_fixes import restore_cudnn_sdpa_after_import as _restore_cudnn_sdpa
        _restore_cudnn_sdpa()
        del _restore_cudnn_sdpa
    except Exception:
        pass
    # Zoo's fused forward and mask patch only for models Unsloth loads or trains.
    try:
        from unsloth_zoo.fused_losses.forward_install import require_model_marker as _require_marker
        _require_marker()
        del _require_marker
    except Exception:
        pass

from ._import_stats import uninstall as _uninstall_import_stats

_uninstall_import_stats(_import_stats_token)
del _uninstall_import_stats, _import_stats_token

from ._import_metadata_cache import uninstall as _uninstall_metadata_cache

_uninstall_metadata_cache(_metadata_cache_token)
del _uninstall_metadata_cache, _metadata_cache_token

_import_runs = False

from ._import_gc import restore_gc_threshold as _restore_gc_threshold

_restore_gc_threshold()
del _restore_gc_threshold
