# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Export backend - exports models in various formats."""

import glob
import json
import structlog
import tempfile
import time
from loggers import get_logger
import os
import re
import sys
import shutil
import contextlib
from pathlib import Path
from typing import Optional, Tuple, List

# unsloth imports torch, so --no-torch installs raise here; stay importable and return a clean PyTorch is not installed error
try:
    from unsloth import FastLanguageModel, FastVisionModel, _IS_MLX
    _UNSLOTH_IMPORT_ERROR = None
except Exception as _unsloth_exc:
    FastLanguageModel = None
    FastVisionModel = None
    _IS_MLX = False
    _UNSLOTH_IMPORT_ERROR = _unsloth_exc

from huggingface_hub import HfApi, ModelCard
from hub.utils.hf_tokens import HfTokenArg, apply_token_to_child_env, is_anonymous, normalize_token
from utils.hardware import clear_gpu_cache

from utils.models import is_vision_model, audio_vlm_multimodal_lm_checked, get_base_model_from_lora
from utils.models.model_identity import restore_hf_cache_repo_identity
from utils.models.model_config import (
    detect_audio_type,
    load_mlx_adapter_processor,
    load_mlx_adapter_tokenizer,
)
from utils.paths import (
    ensure_dir,
    outputs_root,
    resolve_export_write_dir,
    resolve_output_dir,
)
from core.inference import get_inference_backend
from core.export import q4nx
from utils.paths.path_utils import any_not_appledouble_metadata, drop_appledouble_metadata
from utils.utils import hf_env_offline

# GPU/PyTorch-only imports, skipped on MLX and --no-torch installs so the module stays importable.
torch = None
_TORCH_IMPORT_ERROR: Optional[BaseException] = None
if not _IS_MLX:
    try:
        from peft import PeftModel, PeftModelForCausalLM
        import torch
    except Exception as _torch_exc:
        _TORCH_IMPORT_ERROR = _torch_exc

logger = get_logger(__name__)

_ADAPTER_WEIGHT_NAMES = {
    "mlx": frozenset({"adapters.safetensors"}),
    "peft": frozenset({"adapter_model.safetensors", "adapter_model.bin"}),
}
_ZOO_UPGRADE_MESSAGE = (
    "PEFT adapter conversion requires an updated unsloth-zoo. Upgrade "
    "unsloth-zoo, then retry adapter_format='peft' (or GGUF adapter export)."
)


def _other_adapter_weight_names(resolved_format: str) -> frozenset:
    return _ADAPTER_WEIGHT_NAMES["peft" if resolved_format == "mlx" else "mlx"]


def _resolve_adapter_format(adapter_format: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Return (format, error); omission resolves to the platform's native format."""
    if adapter_format is None:
        return ("mlx" if _IS_MLX else "peft"), None
    if adapter_format not in _ADAPTER_WEIGHT_NAMES:
        return None, f"Invalid adapter_format '{adapter_format}'. Choose 'mlx' or 'peft'."
    if adapter_format == "mlx" and not _IS_MLX:
        return None, (
            "adapter_format='mlx' is only available on Apple-silicon MLX "
            "servers; this server exports the native PEFT format."
        )
    return adapter_format, None


def _load_in_4bit_kwargs(load_in_4bit: bool) -> dict:
    # Passing the default True reads as an explicit request to requantize fp8 checkpoints to NF4.
    return {} if load_in_4bit else {"load_in_4bit": False}


# Export merges one module at a time and trains nothing, so the auto plan keeps 1 GiB for that, not a training step.
_EXPORT_AUTO_OFFLOAD_KWARGS = {
    "offload_layers": "auto",
    "device_map_planner_kwargs": {"reserve_bytes": 1 << 30},
}


_EXPORT_RAM_HEADROOM_BYTES = 4 << 30


def _checkpoint_files(model_id: str, token, local_files_only: bool):
    if Path(model_id).is_dir():
        folder = Path(model_id)
    elif local_files_only:
        from huggingface_hub import snapshot_download
        folder = Path(snapshot_download(model_id, token = token, local_files_only = True))
    else:
        info = HfApi(token = token).model_info(model_id, files_metadata = True)
        return [(f.rfilename, f.size or 0) for f in info.siblings or []], None
    return [(p.name, p.stat().st_size) for p in folder.iterdir() if p.is_file()], folder


def _checkpoint_dtype(model_id: str, folder, token) -> Optional[str]:
    try:
        if folder is not None:
            path = folder / "config.json"
        else:
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(model_id, "config.json", token = token))
        config = json.loads(path.read_text(encoding = "utf-8"))
        text = config.get("text_config") or {}
        return (
            str(
                config.get("dtype")
                or config.get("torch_dtype")
                or text.get("dtype")
                or text.get("torch_dtype")
                or ""
            )
            or None
        )
    except Exception:
        return None


def _default_weight_bytes(files, suffix: str, stem: str) -> int:
    single = [size for name, size in files if name == stem + suffix]
    if single:
        return single[0]
    shards = re.compile(rf"{re.escape(stem)}-\d+-of-\d+{re.escape(suffix)}")
    chosen = [size for name, size in files if shards.fullmatch(name)]
    if chosen:
        return sum(chosen)
    return sum(size for name, size in files if name.endswith(suffix) and name.startswith(stem))


def _checkpoint_weight_bytes(model_id: str, token, local_files_only: bool) -> Optional[int]:
    try:
        files, folder = _checkpoint_files(model_id, token, local_files_only)
        serialized = _default_weight_bytes(files, ".safetensors", "model") or _default_weight_bytes(
            files, ".bin", "pytorch_model"
        )
        if not serialized:
            return None
        dtype = _checkpoint_dtype(model_id, folder, token)
        if dtype in ("float32", "float"):
            return serialized // 2
        return serialized
    except Exception:
        return None


def _export_memory_budget() -> Optional[Tuple[int, int]]:
    try:
        import psutil
        from utils.hardware.hardware import trusted_mem_get_info

        if torch is None or not torch.cuda.is_available():
            return None
        free, _total = trusted_mem_get_info(torch.cuda.current_device())
        return int(free), int(psutil.virtual_memory().available)
    except Exception:
        return None


def _adapter_base_fit(
    weight_bytes: int, free_vram: int, free_ram: int
) -> Tuple[dict, Optional[str]]:
    """(load kwargs, refusal) for a 16-bit base: a GPU spill lands on meta, which the merge cannot read."""
    reserve = _EXPORT_AUTO_OFFLOAD_KWARGS["device_map_planner_kwargs"]["reserve_bytes"]
    if weight_bytes <= free_vram - reserve:
        return {}, None
    if weight_bytes <= free_vram - reserve + free_ram - _EXPORT_RAM_HEADROOM_BYTES:
        return _EXPORT_AUTO_OFFLOAD_KWARGS, None
    gb = 1024**3
    return {}, (
        f"This base model needs about {weight_bytes / gb:.0f} GB to merge the LoRA, but this "
        f"computer only has {free_vram / gb:.0f} GB of free GPU memory and {free_ram / gb:.0f} GB "
        f"of free system memory, so the merged export would fail. Run the export on a machine "
        f"with more GPU or system memory, or export the LoRA adapter alone."
    )


def _offload_layers_kwargs(offload_layers, device_map_kw: Optional[dict] = None) -> dict:
    if not offload_layers or offload_layers == "auto":
        return {}
    # A fixed count loads onto one card; core raises on a multi-GPU map.
    if (device_map_kw or {}).get("device_map") in ("unsloth_balanced", "balanced"):
        return {}
    return {"offload_layers": offload_layers}


def _export_runtime_available() -> bool:
    """True if export can run: MLX active, or Unsloth imported (only succeeds on a GPU host)."""
    return bool(_IS_MLX) or (FastLanguageModel is not None)


def _export_runtime_message() -> str:
    """Precise reason the export runtime is unavailable, mirroring hardware.export_capability()."""
    if torch is None:
        return (
            "PyTorch is not installed. Model export requires PyTorch with a supported accelerator "
            "(NVIDIA, AMD, or Intel GPU) or Apple Silicon (MLX). Install PyTorch to enable export."
        )
    return (
        "Export requires an NVIDIA, AMD, or Intel GPU, or Apple Silicon (MLX). No supported "
        "accelerator was found on this host. (PyTorch is installed, but Unsloth cannot export on "
        "CPU only.)"
    )


# Kept for call sites / tests referencing the PyTorch-missing text.
_PYTORCH_MISSING_MESSAGE = (
    "PyTorch is not installed. Model export requires PyTorch with a supported accelerator "
    "(NVIDIA, AMD, or Intel GPU) or Apple Silicon (MLX). Install PyTorch to enable export."
)

_LLAMA_CPP_SCRIPTS_WARNING_EMITTED = False


@contextlib.contextmanager
def _llama_cpp_scripts_pin():
    """Pins convert_hf_to_gguf.py to the setup.sh llama.cpp ref; a user-set UNSLOTH_LLAMA_CPP_SCRIPTS_DIR outranks the pin and skips the strict scan"""
    global _LLAMA_CPP_SCRIPTS_WARNING_EMITTED
    if _IS_MLX:
        # The MLX save path pins itself under a non-reentrant lock; nesting here deadlocks.
        yield
        return
    try:
        from unsloth_zoo.llama_cpp import (
            LLAMA_CPP_DEFAULT_DIR,
            _resolve_local_convert_script,  # noqa: F401
        )
    except Exception:
        # Not just ImportError: a half-built unsloth_zoo raises RuntimeError or AttributeError.
        if not _LLAMA_CPP_SCRIPTS_WARNING_EMITTED:
            logger.warning(
                "Unsloth: installed unsloth_zoo does not honor "
                "UNSLOTH_LLAMA_CPP_SCRIPTS_DIR; convert_hf_to_gguf.py will "
                "still be downloaded from llama.cpp master and may drift "
                "past the pinned llama-quantize binary. Upgrade unsloth_zoo "
                "to activate the local script pin."
            )
            _LLAMA_CPP_SCRIPTS_WARNING_EMITTED = True
        yield
        return

    if os.environ.get("UNSLOTH_LLAMA_CPP_CONVERTER_TAG", "").strip():
        # The pin outranks the tag, so pinning here is what made setting a tag do nothing.
        yield
        return

    try:
        from unsloth_zoo.llama_cpp import _converter_dir_is_incomplete
        incomplete = _converter_dir_is_incomplete(LLAMA_CPP_DEFAULT_DIR)
    except Exception:
        # An older unsloth_zoo has no such check, and it only ever skips the pin.
        incomplete = False
    if incomplete:
        # Pinning an entrypoint with no conversion/ beside it stops the staged resolver fetching a co-versioned set that runs
        yield
        return

    try:
        from unsloth_zoo.llama_cpp import internal_scripts_dir_pin
    except ImportError:
        internal_scripts_dir_pin = None

    if internal_scripts_dir_pin is not None:
        with internal_scripts_dir_pin(LLAMA_CPP_DEFAULT_DIR):
            yield
        return

    # Older unsloth_zoo has no internal pin, so the variable is scoped by hand; strict mode still exempts there, and upgrading unsloth_zoo is the fix
    existing = os.environ.get("UNSLOTH_LLAMA_CPP_SCRIPTS_DIR")
    if existing is not None:
        yield
        return
    os.environ["UNSLOTH_LLAMA_CPP_SCRIPTS_DIR"] = LLAMA_CPP_DEFAULT_DIR
    try:
        yield
    finally:
        os.environ.pop("UNSLOTH_LLAMA_CPP_SCRIPTS_DIR", None)


@contextlib.contextmanager
def _converter_remote_code(approved: bool):
    """Keep convert_hf_to_gguf.py to the load's consent-gated trust decision for one conversion.

    The converter loads several architectures' tokenizers with trust_remote_code=True, so a
    checkpoint loaded with built-in classes (never seen by the consent gate) could run its
    auto_map code there. Transformers imports that code only from its HF_MODULES_CACHE copy,
    which the converter child inherits: a path no directory can be created at refuses it.
    Covers the MLX save path too, which has no guard of its own.
    """
    if approved:
        yield
        return
    existing = os.environ.get("HF_MODULES_CACHE")
    os.environ["HF_MODULES_CACHE"] = os.path.join(os.path.abspath(__file__), "no_remote_code")
    try:
        yield
    finally:
        if existing is None:
            os.environ.pop("HF_MODULES_CACHE", None)
        else:
            os.environ["HF_MODULES_CACHE"] = existing


def _multi_gpu_device_map_kwargs() -> dict:
    """Shards only on multi-GPU hosts, since unsloth's sequential device_map stacks the model on GPU0."""
    if _IS_MLX:
        return {}
    try:
        from utils.hardware import get_device_map, get_parent_visible_gpu_ids

        visible = get_parent_visible_gpu_ids()
        if len(visible) > 1:
            device_map = get_device_map(visible)
        elif not visible:
            # UUID/MIG masks resolve to no numeric ids; get_device_map(None) falls back to the visible count.
            device_map = get_device_map(None)
        else:
            return {}
        # A "balanced"-only whitelist dropped the map the moment CUDA began asking for a planned one.
        if device_map in ("balanced", "unsloth", "unsloth_balanced"):
            return {"device_map": device_map}
    except Exception as exc:
        logger.debug(f"multi-GPU device_map resolution failed; using loader default: {exc}")
    return {}


def _is_oom_error(exc: BaseException) -> bool:
    """True for accelerator OOM by exception type or message: accelerate and transformers re-raise plain RuntimeError, ROCm and XPU use own classes"""
    if torch is not None:
        oom_types = tuple(
            t
            for t in (
                getattr(torch, "OutOfMemoryError", None),
                getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None),
                getattr(getattr(torch, "xpu", None), "OutOfMemoryError", None),
            )
            if isinstance(t, type)
        )
        if oom_types and isinstance(exc, oom_types):
            return True
    return "out of memory" in f"{type(exc).__name__}: {exc}".lower()


def _is_cpu_spill_rejection(exc: BaseException) -> bool:
    """bitsandbytes refuses a map that spills to CPU/disk with a plain ``ValueError``.

    Busy secondary GPUs can make ``balanced`` spill to CPU even where the old sequential
    load fit on GPU0, and that message says nothing about memory, so the retry has to
    match it explicitly. See transformers ``quantizers/quantizer_bnb_4bit.py``. Unsloth
    re-raises it as "does not fit in GPU memory" with the original as ``__cause__``.
    """
    while exc is not None:
        if "dispatched on the cpu or the disk" in str(exc).lower():
            return True
        exc = exc.__cause__
    return False


def _is_device_map_infeasible(exc: BaseException) -> bool:
    """Matched by class name so no version defining it is needed; can fire when other jobs hold the GPUs although the model still fits"""
    return type(exc).__name__ == "DeviceMapInfeasible"


class _CpuSpillRetry(Exception):
    """A multi-GPU load that succeeded but left modules offloaded to CPU/disk."""


def _cpu_offloaded_modules(model) -> int:
    """Full-precision loads accept a CPU/disk map silently, then die on meta tensors; inspect the map."""
    device_map = getattr(model, "hf_device_map", None) or {}
    return sum(1 for target in device_map.values() if str(target) in ("cpu", "disk"))


def _accepts_by_keyword(params, name):
    """Positional-only params do not count: call sites pass by keyword; counting them gives a TypeError."""
    import inspect

    parameter = params.get(name)
    return parameter is not None and parameter.kind is not inspect.Parameter.POSITIONAL_ONLY


def _supports_kwarg(fn, name):
    """True if `fn` accepts keyword `name` directly or via **kwargs."""
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return _accepts_by_keyword(params, name) or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _imatrix_export_supported(save_fn):
    """True when this build can apply an imatrix, not merely swallow the keyword: the MLX binding
    takes `**kwargs` and filters them, so only unsloth_zoo itself settles it."""
    import inspect

    try:
        params = inspect.signature(save_fn).parameters
    except (TypeError, ValueError):
        return False
    if _accepts_by_keyword(params, "imatrix_file"):
        return True
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return False
    try:
        from unsloth_zoo.llama_cpp import resolve_imatrix_file  # noqa: F401
    except Exception:
        # Runs before export_gguf's exception boundary, which must return a tuple, not raise.
        return False
    return True


def _reported_gguf_files(result):
    """None means use legacy heuristics; an empty result is None too, as it may be a stale manifest."""
    if not isinstance(result, dict):
        return None
    files = result.get("gguf_files")
    if not isinstance(files, (list, tuple)):
        return None

    resolved = []
    for entry in files:
        # A malformed payload must not be half-trusted.
        if not isinstance(entry, (str, os.PathLike)):
            return None
        path = os.path.abspath(os.fspath(entry))
        if path.lower().endswith(".gguf") and os.path.isfile(path):
            resolved.append(path)
    return resolved or None


def _materialized_imatrix_path(model_dir, imatrix_file):
    """Imatrix copy the owned-root scan must skip; compare full paths, since basenames can hide outputs."""
    if imatrix_file is True:
        name = "imatrix_unsloth.gguf"
    elif isinstance(imatrix_file, (str, os.PathLike)):
        base = os.path.basename(os.fspath(imatrix_file))
        if not base.endswith(".gguf_file"):
            return None
        name = base[: -len(".gguf_file")] + ".gguf"
    else:
        return None
    return Path(model_dir) / name


def _is_imatrix(path, imatrix_path):
    """Uses os.path.samefile, not ==: case folding or APFS NFD spelling makes byte-exact comparison miss."""
    if imatrix_path is None:
        return False
    try:
        return os.path.samefile(path, imatrix_path)
    except OSError:
        # Either side may be gone by cleanup time; fall back to a folded comparison.
        return _folded(path) == _folded(imatrix_path)


def _folded(path):
    import unicodedata
    return unicodedata.normalize("NFC", os.path.normcase(os.fspath(path)))


def _compressed_export_supported():
    """True if the installed unsloth build can do FP8/NVFP4 compressed-tensors export."""
    try:
        import unsloth.save as _us
        return hasattr(_us, "_normalize_compressed_method")
    except Exception:
        return False


def _torchao_export_supported():
    """True if the installed unsloth build has the portable torchao FP8/INT8 export path and a real
    torchao to run it; False where torchao is stubbed (its config classes return None)."""
    try:
        if _torchao_runtime_unavailable():
            return False
        import unsloth.save as _us
        return hasattr(_us, "_normalize_torchao_method")
    except Exception:
        return False


def _torchao_runtime_unavailable():
    try:
        from core._torchao_stub import _is_windows_rocm, is_stubbed
        if is_stubbed("torchao"):
            return True
        # Windows ROCm only gets real torchao through install_torchao_windows_rocm_real_or_stub().
        return _is_windows_rocm() and "torchao" not in sys.modules
    except Exception:
        return False


def _torchao_too_old():
    """Installed torchao version when it is below what transformers' TorchAoConfig accepts, else None."""
    try:
        from core._torchao_stub import torchao_too_old_for_export
        return torchao_too_old_for_export()
    except Exception:
        return None


def _is_torchao_alias(alias):
    """Any torchao spelling unsloth's normalizer accepts, else a torchao_ prefix, so the Windows
    ROCm guard catches it before it is misread as compressed-tensors."""
    if not alias:
        return False
    try:
        import unsloth.save as _us
        if _us._normalize_torchao_method(alias) is not None:
            return True
    except Exception:
        pass
    return str(alias).lower().startswith("torchao")


def _has_nvidia_gpu():
    """True only on a real NVIDIA CUDA box (not ROCm/XPU/CPU/MLX); compressed-tensors needs it."""
    try:
        from utils.hardware import hardware as _hw
        return _hw.DEVICE == _hw.DeviceType.CUDA and not _hw.IS_ROCM
    except Exception:
        try:
            import torch
            return bool(torch.cuda.is_available()) and getattr(torch.version, "hip", None) is None
        except Exception:
            return False


def _hf_offline(timeout = 3):
    """Honors HF offline env vars, else a TCP probe avoids hangs; set UNSLOTH_OFFLINE_PROBE=0 to skip it."""
    if hf_env_offline():
        return True
    if os.environ.get("UNSLOTH_OFFLINE_PROBE", "1").strip().lower() in {"0", "false", "no", "off"}:
        return False

    # Shared bounded, proxy-aware probe (also used by the export worker before version activation).
    from utils.transformers_version import hf_endpoint_unreachable

    if hf_endpoint_unreachable(timeout):
        logger.warning("Hugging Face endpoint unreachable; loading checkpoint in offline mode")
        return True
    return False


try:
    from unsloth.models.loader_utils import _force_hf_offline
except Exception:
    import contextlib as _contextlib

    @_contextlib.contextmanager
    def _force_hf_offline():
        yield


def _offline_window_if(local_files_only):
    """Forced-offline window when offline was detected, else a no-op context."""
    return _force_hf_offline() if local_files_only else contextlib.nullcontext()


def _is_wsl():
    """Detect if running under Windows Subsystem for Linux."""
    try:
        return "microsoft" in open("/proc/version", encoding = "utf-8").read().lower()
    except Exception:
        return False


def _apply_wsl_sudo_patch():
    """WSL: do_we_need_sudo()'s apt-get update hangs on a password prompt; setup.sh pre-installs deps."""
    if not _is_wsl():
        return

    try:
        import unsloth_zoo.llama_cpp as llama_cpp_module

        def _wsl_do_we_need_sudo(system_type = "debian"):
            logger.info("WSL detected — skipping sudo check (build deps pre-installed by setup.sh)")
            return False

        llama_cpp_module.do_we_need_sudo = _wsl_do_we_need_sudo
        logger.info("Applied WSL sudo patch to unsloth_zoo.llama_cpp.do_we_need_sudo")
    except Exception as e:
        logger.warning(f"Could not apply WSL sudo patch: {e}")


MODEL_CARD = """---
base_model: {base_model}
tags:
- text-generation-inference
- transformers
- unsloth
- {model_type}
- {extra}
license: apache-2.0
language:
- en
---

# Uploaded finetuned {method} model

- **Developed by:** {username}
- **License:** apache-2.0
- **Finetuned from model :** {base_model}

This {model_type} model was trained 2x faster with [Unsloth](https://github.com/unslothai/unsloth) and Huggingface's TRL library.

[<img src="https://raw.githubusercontent.com/unslothai/unsloth/main/images/unsloth%20made%20with%20love.png" width="200"/>](https://github.com/unslothai/unsloth)
"""


# Both llama.cpp spellings: the Hub filters on the exact string, and upstream's add_tags is a no-op.
GGUF_MODEL_CARD = """---
tags:
- gguf
- llama.cpp
- llama-cpp
- unsloth{vlm_tag}
---

# {name} : GGUF

This model was converted to GGUF format using [Unsloth](https://github.com/unslothai/unsloth).

**Example usage**:
- For text only LLMs:    `llama-cli -hf {repo_id} --jinja`
- For multimodal models: `llama-mtmd-cli -hf {repo_id} --jinja`

## Available model files:
{files}
"""


# Local bookkeeping whose base model can be a local path; keep it out of the Hub upload, including the GGUF push
# unsloth_gguf_lora.json: names a local GGUF path, meaningless (and private) on the Hub.
_HUB_UPLOAD_IGNORE = ["export_metadata.json", "unsloth_gguf_lora.json", "._*"]
# REAP's report: uploaded with a pruned export, and deleted from a reused repo by any other merged
# or base upload (GGUF files carry one each) (upload_folder never removes remote files on its own; one it uploads in the
# same commit is kept).
_REAP_REPORT = "reap_report.json"
# Root weights an earlier export left: a stale model.safetensors shadows a new shard index.
_FULL_WEIGHT_DELETE_PATTERNS = [
    _REAP_REPORT,
    "model.safetensors",
    "model-?????-of-?????.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model-?????-of-?????.bin",
    "pytorch_model.bin.index.json",
]

_STAGING_PREFIX = "unsloth-hub-upload-"
# compressed_method of a QAT run's export in its trained scheme (models.export.QAT_EXPORT_METHOD).
QAT_EXPORT_METHOD = "qat"
_WEIGHT_SHARD = re.compile(r"model.*-\d{5}-of-\d{5}")


def _card_base_model(model) -> str:
    """The base a Hub card names: after REAP the config points at a staging copy, so the id the
    pruned model came from is used instead."""
    source = getattr(model, "_unsloth_reap_source", None)
    if source:
        return source
    return getattr(getattr(model, "config", None), "_name_or_path", "unknown") or "unknown"


def _own_staging(path):
    """Cancel kills the worker before any cleanup can run, so the orchestrator sweeps this folder."""
    try:
        from core.export.reap import _register_staging
        _register_staging(path)
    except ImportError as exc:
        logger.warning(f"Could not register an export's temporary folder: {exc}")


@contextlib.contextmanager
def _own_core_staging():
    """Core's torchao exports make their own temporary 16-bit merge; own those folders too."""
    make = tempfile.mkdtemp

    def mkdtemp(*args, **kwargs):
        path = make(*args, **kwargs)
        if os.path.basename(path).lstrip(".").startswith("unsloth-torchao-"):
            _own_staging(path)
        return path

    tempfile.mkdtemp = mkdtemp
    try:
        yield
    finally:
        tempfile.mkdtemp = make


def _staging_dir(export_parent):
    """Temp dir and export filesystem are not reliably roomy or writable; only the export dir must be."""
    roomiest = []
    for parent in (Path(tempfile.gettempdir()), Path(export_parent)):
        try:
            roomiest.append((shutil.disk_usage(parent).free, parent))
        except OSError:
            continue
    roomiest.sort(key = lambda candidate: -candidate[0])
    for _, parent in roomiest:
        try:
            staging = tempfile.TemporaryDirectory(prefix = _STAGING_PREFIX, dir = parent)
            break
        except OSError:
            continue
    else:
        staging = tempfile.TemporaryDirectory(prefix = _STAGING_PREFIX)
    _own_staging(staging.name)
    return staging


@contextlib.contextmanager
def _upload_staging(export_parent):
    """A folder to upload whole, so inside the staging folder: its owner marker must not go up too."""
    with _staging_dir(export_parent) as staged:
        folder = os.path.join(staged, "model")
        os.mkdir(folder)
        yield folder


def _dir_is_fresh(directory):
    # Finder metadata does not count; the upload drops it anyway.
    return not (
        Path(directory).is_dir() and any_not_appledouble_metadata(Path(directory).iterdir())
    )


def _write_replacing_links(
    source,
    destination,
    *,
    move = False,
):
    # copytree writes through a destination symlink or hard link, changing the file it points at.
    for dirpath, _, files in os.walk(source):
        target = os.path.join(destination, os.path.relpath(dirpath, source))
        if os.path.islink(target):
            os.unlink(target)
        os.makedirs(target, exist_ok = True)
        for name in files:
            dst = os.path.join(target, name)
            if os.path.lexists(dst):
                os.unlink(dst)
            # shutil.move copies when the destination is a mount on another filesystem.
            (shutil.move if move else shutil.copy2)(os.path.join(dirpath, name), dst)


def _holds_checkpoint_weights(directory, files = None):
    if files is not None:
        return any(
            "/" not in name and Path(name).suffix in (".safetensors", ".bin") for name in files
        )
    return Path(directory).is_dir() and any(
        entry.suffix in (".safetensors", ".bin") for entry in Path(directory).iterdir()
    )


def _escaped_patterns(names):
    # glob.escape keeps "model[v2].safetensors" a literal for upload_folder's fnmatch.
    return None if names is None else [glob.escape(name) for name in names]


# Single-file weights carry no index: a leftover one beside them is not part of the save.
_UNSHARDED_WEIGHTS = ({"model.safetensors"}, {"pytorch_model.bin"})
# A rewrite within one timestamp tick (FAT/exFAT: 2 s) of a file's last write can keep its mtime.
_SAME_TICK_NS = 3_000_000_000


class _ReusedFolderWrites:
    """Files one save wrote into a reused folder, told apart from leftovers by a read-only
    (size, mtime, inode, ctime) snapshot, so a killed export leaves the folder untouched.
    ``written()`` is None when they cannot be told apart: the caller stages a second save."""

    def __init__(self, directory):
        self._root = Path(directory)
        try:
            self._before: Optional[dict] = self._scan(time.time_ns() - _SAME_TICK_NS)
        except OSError as exception:
            logger.info(f"Reused folder not tracked, staging a second save: {exception}")
            self._before = None

    @property
    def tracked(self) -> bool:
        return self._before is not None

    def _scan(self, settled_before: Optional[int] = None) -> dict:
        notes = {}
        for path in self._root.rglob("*"):
            if path.is_symlink():
                raise OSError(f"{path} is a symlink")
            if not path.is_file():
                continue
            stat = path.stat()
            # A hard link changes with a file outside the folder (the save may write one).
            if stat.st_nlink > 1:
                raise OSError(f"{path} is hard linked")
            # Also a clock skewed ahead (network filesystems): a rewrite could match its times.
            if settled_before is not None and stat.st_mtime_ns > settled_before:
                raise OSError(f"{path} was written too recently to tell a rewrite apart")
            notes[path.relative_to(self._root).as_posix()] = (
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ino,
                stat.st_ctime_ns,
            )
        return notes

    def _index_shards(self, name) -> Optional[set]:
        try:
            weight_map = json.loads((self._root / name).read_text(encoding = "utf-8"))["weight_map"]
            return {str(shard) for shard in weight_map.values()}
        except Exception:
            return None

    def written(self) -> Optional[List[str]]:
        """Relative posix paths the save wrote, or None to stage a second save."""
        if self._before is None:
            return None
        try:
            after = self._scan()
        except OSError as exception:
            logger.info(f"Reused folder not tracked, staging a second save: {exception}")
            return None
        written = {name for name, note in after.items() if self._before.get(name) != note}
        # A save can keep a file it would write into an empty folder: huggingface_hub's local_dir
        # download skips one its bookkeeping or hash calls current (unsloth_zoo fetches the shard
        # index that way), and unsloth_zoo fetches tokenizer.model only when it is missing.
        kept = set(after) - written
        if "tokenizer.model" in kept:
            logger.info("Reused folder keeps tokenizer.model, staging a second save")
            return None
        for name in sorted(kept):
            if "/" in name or not name.endswith(".index.json"):
                continue
            shards = self._index_shards(name)
            if shards is None or shards in _UNSHARDED_WEIGHTS:
                logger.info(f"Reused folder keeps {name}, staging a second save")
                return None
            # Listing only shards this save wrote = its own skipped index; else a previous export's.
            if shards and shards <= written:
                written.add(name)
        return sorted(written)


def _ensure_hub_repo_private(hf_api, repo_id):
    """Tighten an existing repo to private: create_repo sets `private` only at creation."""
    try:
        hf_api.update_repo_settings(repo_id = repo_id, private = True, repo_type = "model")
        return
    except Exception as exception:
        try:
            info = hf_api.repo_info(repo_id = repo_id, repo_type = "model")
            if bool(getattr(info, "private", False)):
                return
        except Exception:
            pass
        raise RuntimeError(
            f"private=True was requested but {repo_id!r} could not be confirmed private "
            "(the token likely lacks `write:repo_settings`, or the repository belongs to "
            "someone else). Refusing to upload rather than publish to a public repository."
        ) from exception


def _open_hub_repo(hf_api, repo_id, private):
    """Call right before the upload: once the repo exists, a later failure leaves it empty; create it private before anything lands"""
    repo_url = hf_api.create_repo(repo_id, private = private, exist_ok = True)
    repo_id = getattr(repo_url, "repo_id", repo_id)
    if private:
        _ensure_hub_repo_private(hf_api, repo_id)
    return repo_id


def _should_publish_model_card(hf_api, repo_id):
    try:
        return not hf_api.file_exists(repo_id, "README.md", repo_type = "model")
    except Exception as exception:
        logger.warning(f"Could not check the model card for {repo_id}: {exception}")
        return False


def _hub_upload_ignore_patterns(hf_api, repo_id, folder):
    if (Path(folder) / "README.md").is_file() and not _should_publish_model_card(hf_api, repo_id):
        return [*_HUB_UPLOAD_IGNORE, "README.md"]
    return _HUB_UPLOAD_IGNORE


def _hub_push_token(hf_token: HfTokenArg) -> HfTokenArg:
    if hf_token is None:
        from huggingface_hub import get_token
        return get_token()
    return hf_token


def _root_adapter_refusal(hf_token: HfTokenArg, repo_id: Optional[str]) -> Optional[str]:
    hf_token = _hub_push_token(hf_token)
    if not repo_id or not hf_token:
        return None
    hf_api = HfApi(token = hf_token)
    if "/" not in repo_id:
        repo_id = f"{hf_api.whoami()['name']}/{repo_id}"
    if not hf_api.file_exists(repo_id, "adapter_config.json", repo_type = "model"):
        return None
    return (
        f"{repo_id} already holds a LoRA adapter, and loading it would still give that "
        "adapter instead of this model. Push to a different repository ID."
    )


def _mlx_kept_sidecars(model, folder, written) -> Optional[List[str]]:
    """unsloth_zoo's MLX save copies source sidecars and its fallback README only when missing:
    a kept sidecar counts as written if it equals a fresh copy; any other kept one -> None."""
    try:
        kept = {
            path.name
            for path in Path(folder).iterdir()
            if path.is_file() and path.name not in written
        }
    except OSError as exception:
        logger.info(f"Could not list the reused folder, staging a second save: {exception}")
        return None
    if "README.md" in kept:
        logger.info("Reused folder keeps README.md, staging a second save")
        return None
    source = getattr(model, "_src_path", None)
    if not kept or not isinstance(source, (str, os.PathLike)) or not os.path.isdir(source):
        return written
    try:
        from unsloth_zoo.mlx.utils import _copy_source_sidecars
    except Exception as exception:
        logger.info(f"MLX sidecar rules unavailable, staging a second save: {exception}")
        return None
    import filecmp

    written = list(written)
    try:
        with tempfile.TemporaryDirectory(prefix = _STAGING_PREFIX) as scratch:
            # Exactly the sidecars a save into an empty folder copies (small, non-weight files).
            _copy_source_sidecars(source, scratch)
            for name in sorted(kept):
                fresh = Path(scratch, name)
                if not fresh.is_file():
                    continue
                if not filecmp.cmp(fresh, Path(folder, name), shallow = False):
                    logger.info(f"Reused folder keeps a different {name}, staging a second save")
                    return None
                written.append(name)
    except Exception as exception:
        logger.info(f"Could not check the kept MLX sidecars, staging a second save: {exception}")
        return None
    return sorted(written)


def _push_mlx_merged(
    model,
    tokenizer,
    *,
    save_method,
    output_path,
    output_is_fresh,
    repo_id,
    hf_token,
    private,
    reused_writes = None,
):
    """Upload an MLX merged save; returns the repo id the Hub resolved."""
    with contextlib.ExitStack() as stack:
        upload_dir = output_path
        written = None
        if not output_is_fresh:
            # A reused folder can hold leftovers: upload only what this save wrote
            written = reused_writes.written() if reused_writes else None
            if written:
                written = _mlx_kept_sidecars(model, output_path, written)
        if not output_is_fresh and not written:
            # Without a local save this is the only one.
            upload_dir = stack.enter_context(
                _upload_staging(Path(output_path).parent if output_path else tempfile.gettempdir())
            )
            model.save_pretrained_merged(upload_dir, tokenizer, save_method = save_method)
            written = None
        hf_api = HfApi(token = hf_token)
        repo_id = _open_hub_repo(hf_api, repo_id, private)
        hf_api.upload_folder(
            folder_path = upload_dir,
            repo_id = repo_id,
            repo_type = "model",
            allow_patterns = _escaped_patterns(written),
            ignore_patterns = _hub_upload_ignore_patterns(hf_api, repo_id, upload_dir),
            delete_patterns = _FULL_WEIGHT_DELETE_PATTERNS,
        )
    return repo_id


def _publish_unsloth_model_card(hf_api, repo_id, model, hf_token):
    """Writes the card upload_to_huggingface skips once the repo is opened first; best-effort, and an existing README is kept"""
    try:
        if hf_api.file_exists(repo_id, "README.md", repo_type = "model"):
            return
        config = getattr(model, "config", None)
        if config is None:
            return
        base_model = _card_base_model(model)
        # method/extra reproduce what upload_to_huggingface passed for this path
        # ("finetuned", "trl"): the template already carries the unsloth tag, so `extra`
        # is where trl goes, and the heading already reads "Uploaded finetuned ... model".
        content = MODEL_CARD.format(
            username = repo_id.split("/")[0],
            base_model = repo_id if os.path.isdir(base_model) else base_model,
            model_type = getattr(config, "model_type", "llm"),
            method = "",
            extra = "trl",
        )
        ModelCard(content).push_to_hub(repo_id, token = hf_token, commit_message = "Unsloth Model Card")
    except Exception as exception:
        logger.warning(f"Could not publish the model card: {exception}")


def _checkpoint_load_refusal(
    checkpoint_path,
    pinned_base,
    adapter_free = False,
) -> Optional[str]:
    """Why a local checkpoint must not load now: a pinned adapter base it no longer names (or any,
    when it was checked with no adapter config), or weight entries that point outside the folder."""
    from core.export.decision import adapter_base_changed, adapter_load_bases
    from utils.security.file_security import escaping_weight_references

    if (pinned_base and adapter_base_changed(checkpoint_path, pinned_base)) or (
        adapter_free and adapter_load_bases(checkpoint_path)
    ):
        return "The adapter's base model changed after it was checked. Load it again."
    if escaping_weight_references(checkpoint_path):
        return "This checkpoint's weight index names files outside its folder."
    # A local base loads too: its own index must stay inside its folder as well.
    if pinned_base and os.path.isdir(pinned_base) and escaping_weight_references(pinned_base):
        return "The base model's weight index names files outside its folder."
    return None


def _restaged_checkpoint_refusal(checkpoint_path) -> Optional[str]:
    """GGUF export of a full model re-stages its folder from disk, so an index written after the load
    is followed: re-check it right before the conversion."""
    if checkpoint_path and os.path.isdir(str(checkpoint_path)):
        return _checkpoint_load_refusal(checkpoint_path, None)
    return None


def _with_base_processor(tokenizer, base_model: str, **load_kw):
    """A text-only VLM adapter saves a bare tokenizer; the export still needs the base's processor (mmproj)."""
    if tokenizer is None or hasattr(tokenizer, "tokenizer"):
        return tokenizer
    try:
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(base_model, **load_kw)
    except Exception as e:
        logger.info(f"No processor from base model {base_model}: {e}")
        return tokenizer
    if not hasattr(processor, "tokenizer"):
        return tokenizer
    processor.tokenizer = tokenizer
    if getattr(tokenizer, "chat_template", None):
        processor.chat_template = tokenizer.chat_template
    return processor


def _restore_use_cache(model) -> None:
    """The load prepares the model for training (use_cache=False on every config); export saves it."""
    try:
        from unsloth_zoo.training_utils import restore_use_cache
    except ImportError:
        return
    restore_use_cache(model)


def _cached_hub_adapter_commit(checkpoint_path: str) -> Optional[str]:
    """The commit of a Hub adapter's cached snapshot (the one its load just used), else None."""
    if not checkpoint_path or os.path.isdir(checkpoint_path):
        return None
    if os.path.isabs(checkpoint_path) or checkpoint_path.count("/") != 1:
        return None
    try:
        from huggingface_hub import try_to_load_from_cache
        path = try_to_load_from_cache(checkpoint_path, "adapter_config.json")
    except Exception:
        return None
    if not isinstance(path, str):
        return None
    commit = os.path.basename(os.path.dirname(path))
    return commit if re.fullmatch(r"[0-9a-f]{40}", commit) else None


_TRAINING_PRECISION_KEYS = ("unsloth_training_method", "unsloth_load_in_4bit")


def _adapter_config(
    checkpoint_path,
    revision: Optional[str] = None,
    fetch: bool = False,
    hf_token = None,
) -> dict:
    """fetch downloads a Hub adapter's config the cache lacks (hf_token: None ambient, False anonymous)."""
    if not checkpoint_path:
        return {}
    config_path = os.path.join(checkpoint_path, "adapter_config.json")
    if not os.path.isfile(config_path):
        try:
            from huggingface_hub import try_to_load_from_cache
            config_path = try_to_load_from_cache(
                checkpoint_path, "adapter_config.json", revision = revision
            )
        except Exception:
            return {}
        if not isinstance(config_path, str) and fetch:
            config_path = _download_adapter_config(checkpoint_path, revision, hf_token)
        if not isinstance(config_path, str):
            return {}
    try:
        with open(config_path, encoding = "utf-8-sig") as f:
            config = json.load(f)
    except (OSError, ValueError):
        return {}
    return config if isinstance(config, dict) else {}


def _training_precision(checkpoint_path, revision: Optional[str] = None) -> dict:
    config = _adapter_config(checkpoint_path, revision)
    return {key: config[key] for key in _TRAINING_PRECISION_KEYS if key in config}


# Inits Unsloth rebuilds from the base on load (its RESIDUAL_INIT_LORA_WEIGHTS; LoftQ is separate).
_RESIDUAL_LORA_INITS = ("pissa", "olora", "corda", "lora_ga")


def _download_adapter_config(checkpoint_path, revision, token) -> Optional[str]:
    from utils.transformers_version import _is_canonical_repo_id
    from utils.utils import hf_env_offline

    if (
        os.path.exists(checkpoint_path)
        or not _is_canonical_repo_id(checkpoint_path)
        or hf_env_offline()
    ):
        return None
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(
            checkpoint_path, "adapter_config.json", revision = revision, token = token
        )
    except Exception as exc:
        logger.debug("No adapter_config.json for %s: %s", checkpoint_path, exc)
        return None


def adapter_rewrites_base(
    checkpoint_path,
    revision: Optional[str] = None,
    fetch: bool = False,
    hf_token = None,
) -> bool:
    """Residual inits (PiSSA, ...) re-run on the base at load; Unsloth refuses that on 4-bit, so use a 16-bit base."""
    init = _adapter_config(checkpoint_path, revision, fetch, hf_token).get("init_lora_weights")
    return isinstance(init, str) and init.lower().split("_niter_")[0] in _RESIDUAL_LORA_INITS


def _stamp_training_precision(adapter_dir: str, fields: dict) -> None:
    config_path = os.path.join(adapter_dir, "adapter_config.json")
    with open(config_path, encoding = "utf-8") as f:
        config = json.load(f)
    config.update(fields)
    with open(config_path, "w", encoding = "utf-8") as f:
        json.dump(config, f, indent = 2)


def _gguf_training_base(checkpoint_path: str) -> Optional[str]:
    try:
        from utils.models.gguf_training import gguf_training_base
    except ImportError:
        return None
    return gguf_training_base(checkpoint_path)


_SPLIT_GGUF_FIRST_SHARD = re.compile(r"^(?P<stem>.*)-0*1-of-(?P<count>\d+)\.gguf$", re.IGNORECASE)


def _refetch_gguf_training_base(checkpoint_path: str, token) -> Tuple[Optional[str], Optional[str]]:
    """(base GGUF, refusal) for a GGUF run whose base is no longer on disk: the Hugging Face cache it was trained from
    moved or was cleared. Downloads the trained-on repo file at its recorded revision into the current cache (every
    shard of a split GGUF); (None, None) when the folder is no Hub GGUF run, so the ordinary load decides."""
    try:
        from utils.models.gguf_training import gguf_training_base, gguf_training_origin
    except ImportError:
        return None, None
    origin = gguf_training_origin(checkpoint_path)
    if origin is None:
        return None, None
    repo, filename, revision = origin["repo"], origin["filename"], origin.get("revision")
    where = f"{filename} from {repo}" + (f" (revision {revision[:12]})" if revision else "")
    if _hf_offline():
        return None, (
            f"This adapter was trained on the GGUF {where}, which is no longer in the Hugging Face "
            "cache, and Hugging Face is unreachable. Download it again (or point Studio back at the "
            "cache it was trained from) and retry."
        )
    names = _split_gguf_names(filename)
    from huggingface_hub import hf_hub_download

    logger.info("Base GGUF %s is not in the Hugging Face cache; downloading it again", where)
    size = _trained_on_size(checkpoint_path)
    try:
        paths = [hf_hub_download(repo, name, revision = revision, token = token) for name in names]
        base = gguf_training_base(checkpoint_path)
        if base is None and size is not None and not _gguf_size_matches(paths[0], size):
            # A cached copy at that revision that is not the trained-on file (truncated, replaced): fetch it afresh.
            paths = [
                hf_hub_download(repo, name, revision = revision, token = token, force_download = True)
                for name in names
            ]
            base = gguf_training_base(checkpoint_path)
    except Exception as exc:
        return (
            None,
            f"This adapter was trained on the GGUF {where}, which is no longer in the Hugging Face cache, and downloading it again failed: {exc}",
        )
    if base is None and size is not None and not _gguf_size_matches(paths[0], size):
        return None, (
            f"This adapter was trained on the GGUF {where}, and the copy downloaded again does not match "
            "the file it was trained on."
        )
    if base is None or _missing_split_shards(base):
        # The recorded folder may still hold only the first shard; the fresh download has the whole set.
        base = paths[0]
    return base, None


def _split_gguf_names(filename: str) -> List[str]:
    """Every shard of a split GGUF named by its first shard, else just ``filename``."""
    split = _SPLIT_GGUF_FIRST_SHARD.match(filename)
    if not split:
        return [filename]
    count, width = int(split.group("count")), len(split.group("count"))
    return [
        f"{split.group('stem')}-{i:0{width}d}-of-{split.group('count')}.gguf"
        for i in range(1, count + 1)
    ]


def _missing_split_shards(gguf_base: str) -> bool:
    """A split GGUF base whose later shards are not beside its first (an interrupted re-download)."""
    from utils.models.model_config import colocated_split_shards
    return not colocated_split_shards(Path(gguf_base))[1]


def _trained_on_size(checkpoint_path: str) -> Optional[int]:
    """Size of the base stamped in a GGUF run's LoRA GGUF (the run folder or a checkpoint-N's parent), else None."""
    try:
        from utils.models.gguf_lora import lora_stamp_identity
        from utils.models.gguf_training import read_gguf_lora_record
    except ImportError:
        return None
    folder = Path(checkpoint_path).expanduser()
    for candidate in (folder, folder.parent):
        record = read_gguf_lora_record(candidate)
        if record:
            return lora_stamp_identity(candidate, record)[0]
    return None


def _gguf_size_matches(path: str, size: int) -> bool:
    from utils.models.gguf_lora import _size_matches
    return _size_matches(Path(path), size)


# Trainer state and GGUF exports the adapter reload never reads (checkpoint-N folders carry optimizer.pt).
_STAGE_SKIP = frozenset(
    {
        "adapter_config.json",
        "optimizer.pt",
        "scheduler.pt",
        "training_args.bin",
        "trainer_state.json",
    }
)


@contextlib.contextmanager
def _adapter_on_gguf_base(checkpoint_path: str, gguf_base: str):
    """The adapter folder to load with its base folder at ``gguf_base``'s folder. The loader reads the base from
    adapter_config.json, and the folder training recorded there goes stale once the Hugging Face cache moves; a
    temporary copy of the folder (links to its files) carries the current one."""
    folder = Path(checkpoint_path).expanduser()
    try:
        config = json.loads((folder / "adapter_config.json").read_text(encoding = "utf-8-sig"))
    except (OSError, ValueError):
        config = None
    recorded = config.get("base_model_name_or_path") if isinstance(config, dict) else None
    try:
        current = isinstance(recorded, str) and os.path.samefile(
            os.path.join(recorded, os.path.basename(gguf_base)), gguf_base
        )
    except (OSError, ValueError):
        current = False
    if not isinstance(config, dict) or current:
        yield checkpoint_path
        return
    logger.info(
        "Adapter base folder %s no longer holds %s; loading against %s",
        recorded,
        os.path.basename(gguf_base),
        os.path.dirname(os.path.abspath(gguf_base)),
    )
    config["base_model_name_or_path"] = os.path.dirname(os.path.abspath(gguf_base))
    if "unsloth_gguf_file" in config:
        config["unsloth_gguf_file"] = os.path.abspath(gguf_base)
    with tempfile.TemporaryDirectory(prefix = "unsloth_gguf_adapter_") as staged:
        for entry in folder.iterdir():
            if (
                entry.name in _STAGE_SKIP
                or entry.name.startswith("rng_state")
                or entry.suffix.lower() == ".gguf"
                or not entry.is_file()
            ):
                continue
            target = os.path.join(staged, entry.name)
            try:
                os.symlink(entry.resolve(), target)
            except OSError:  # Windows without symlink rights
                try:
                    os.link(entry.resolve(), target)
                except OSError:
                    shutil.copy2(entry, target)
        with open(os.path.join(staged, "adapter_config.json"), "w", encoding = "utf-8") as f:
            json.dump(config, f, indent = 2)
        yield staged


def _newer_lora_converter(zoo_llama_cpp, converter: str, base_dir: Optional[str]) -> str:
    """The latest llama.cpp release's convert_lora_to_gguf.py, from unsloth_zoo's converter cache, when the one at
    hand does not know the base model; else `converter`. unsloth_zoo keeps a pinned or offline choice."""
    newer_converter_for = getattr(
        zoo_llama_cpp, "_newer_converter_for", None
    )  # absent in an older unsloth_zoo
    if newer_converter_for is None or not base_dir:
        return converter
    if not getattr(zoo_llama_cpp, "_auto_install_enabled", lambda: True)():
        return converter
    try:
        with open(os.path.join(base_dir, "config.json"), encoding = "utf-8") as f:
            architectures = json.load(f).get("architectures")
    except (OSError, ValueError, AttributeError):
        return converter
    if not isinstance(architectures, list) or not architectures:
        return converter
    newer = newer_converter_for(
        architectures[0], os.path.join(os.path.dirname(converter), "convert_hf_to_gguf.py")
    )
    if newer is None:
        return converter
    found = os.path.join(os.path.dirname(newer[0]), "convert_lora_to_gguf.py")
    return found if os.path.isfile(found) else converter


class ExportBackend:
    # {"layout", "adapter_only"} for a decision checkpoint (GGUF only), else None.
    decision: Optional[dict] = None

    def __init__(self):
        self.inference_backend = get_inference_backend()
        self.current_checkpoint = None
        self._checkpoint_token = None
        self._checkpoint_local_files_only = False
        self.current_model = None
        self.current_tokenizer = None
        self.is_vision = False
        self.is_peft = False
        self._audio_type = None
        self.decision = None
        self.diffusion_lm_profile = None
        # True from a load's start until cleanup_memory clears the GPU cache.
        self._gpu_cache_dirty = False

    def _peft_merge_refusal(self) -> Optional[str]:
        return getattr(self, "_merge_refusal", None) if getattr(self, "is_peft", False) else None

    def _diffusion_refusal(self, method: str) -> Optional[str]:
        profile = getattr(self, "diffusion_lm_profile", None)
        if not profile:
            return None
        from utils.models.diffusion_lm import export_refusal

        return export_refusal(profile, method)

    def cleanup_memory(self):
        """Offload and delete all models from memory"""
        try:
            logger.info("Starting memory cleanup...")

            model_names = list(self.inference_backend.models.keys())
            # Before the resets below; no flag (built without __init__) always clears.
            needs_clear = (
                bool(model_names)
                or self.current_model is not None
                or self.current_tokenizer is not None
                or getattr(self, "_gpu_cache_dirty", True)
            )
            for model_name in model_names:
                self.inference_backend.unload_model(model_name)

            self.current_model = None
            self.current_tokenizer = None
            self.current_checkpoint = None
            self._checkpoint_token = None
            self._checkpoint_local_files_only = False
            self._audio_type = None
            self.decision = None

            if needs_clear:
                clear_gpu_cache()
                self._gpu_cache_dirty = False

            logger.info("Memory cleanup completed successfully")
            return True

        except Exception as e:
            logger.error(f"Error during memory cleanup: {e}")
            return False
        finally:
            # Even when an unload above failed: a later load must never inherit this load's REAP
            # settings (they would read as "already pruned" for an unpruned model).
            try:
                from core.export.reap import discard_reap_staging
                discard_reap_staging(self)
            except Exception as e:
                logger.warning(f"Could not clear the REAP state: {e}")

    def scan_checkpoints(
        self, outputs_dir: Optional[str] = None
    ) -> List[Tuple[str, List[Tuple[str, str]]]]:
        """Returns [(model_name, [(display_name, checkpoint_path), ...]), ...] for the outputs folder."""
        if outputs_dir is None:
            outputs_dir = str(outputs_root())
        from utils.models.checkpoints import scan_checkpoints

        return scan_checkpoints(outputs_dir = outputs_dir)

    def _load_gguf_trained_checkpoint(
        self,
        checkpoint_path: str,
        gguf_base: str,
        max_seq_length: int,
        token,
        placement = None,
    ) -> Tuple[bool, str]:
        """Reloads on the same GGUF, packed: the base folder has no config.json to load."""
        from unsloth import FastLanguageModel

        logger.info(f"Loading LoRA trained on GGUF {gguf_base}")
        with _adapter_on_gguf_base(checkpoint_path, gguf_base) as adapter_folder:
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name = adapter_folder,
                gguf_file = os.path.basename(gguf_base),
                gguf_packed = True,
                max_seq_length = max_seq_length,
                load_in_4bit = False,
                token = token,
                local_files_only = True,
                **(placement or {}),
            )
        self._audio_type = None
        self.is_vision = False
        self.diffusion_lm_profile = None
        self.is_peft = isinstance(model, (PeftModel, PeftModelForCausalLM))
        self.trust_remote_code = False
        self.current_model = model
        self.current_tokenizer = tokenizer
        self.current_checkpoint = checkpoint_path
        self._checkpoint_token = token
        self._checkpoint_local_files_only = True
        self._adapter_commit = None
        self._gguf_base = gguf_base
        return True, "Loaded Text model trained on a GGUF (PEFT Adapter) successfully"

    def load_checkpoint(
        self,
        checkpoint_path: str,
        max_seq_length: int = 2048,
        load_in_4bit: bool = True,
        trust_remote_code: bool = False,
        hf_token: HfTokenArg = None,
        _device_map_override: Optional[dict] = None,
        base_model: Optional[str] = None,
        offload_layers = "auto",
        _offload_retry: bool = False,
        adapter_free: bool = False,
        adapter_only: bool = False,
    ) -> Tuple[bool, str]:
        """Load a checkpoint for export.

        ``base_model`` is the caller's authorized adapter base; it wins over adapter_config.json.

        ``hf_token`` authenticates the actual weight load for gated/private checkpoints, matching
        the token the worker used for the security preflight (otherwise a gated repo passes scanning
        then 401s at from_pretrained).

        ``adapter_only`` promises that only ``export_lora_adapter`` follows: a plain LoRA then loads without its
        base model's weights.

        ``offload_layers = "auto"`` only retries a single-GPU 4-bit load that spilled to the CPU (#13696).

        ``False`` (denied the ambient token) must travel all the way down: ``None`` reads as "go and
        find a credential" (``if token is None: get_token()`` in ``save.py`` and ``hf_login``), and
        ``get_token()`` reads the operator's stored login off disk.
        """
        token = normalize_token(hf_token)
        # Probe cache guards refuse anonymous reads, misreading a cached VLM offline.
        probe_token = token or None
        pinned_base = base_model
        without_weights = False
        try:
            logger.info(f"Loading checkpoint: {checkpoint_path}")

            self.cleanup_memory()
            self._gpu_cache_dirty = True
            self.diffusion_lm_profile = None
            self._gguf_base = None
            self._qat_export_applied = False
            self._merge_refusal = None
            self.adapter_only = False

            # Before the base / audio / vision probes: a decision run never reaches the chat loaders.
            from core.export.decision import decision_kind

            decision = decision_kind(checkpoint_path)
            if decision is not None and decision[1] and adapter_free:
                # An adapter-only decision run loads a base: its adapter config was written after the check.
                return (
                    False,
                    "The adapter's base model changed after it was checked. Load it again.",
                )
            if decision is not None:
                return self._load_decision_checkpoint(
                    str(Path(checkpoint_path).expanduser()),
                    *decision,
                    token = token,
                    base_model = base_model,
                )

            # The decision loader above checks its own base against the pin.
            refusal = _checkpoint_load_refusal(checkpoint_path, pinned_base, adapter_free)
            if refusal:
                return False, refusal

            checkpoint_path_obj = Path(checkpoint_path)

            gguf_base = _gguf_training_base(checkpoint_path)
            if not _IS_MLX and (gguf_base is None or _missing_split_shards(gguf_base)):
                fetched, refusal = _refetch_gguf_training_base(checkpoint_path, token)
                if refusal:
                    return False, refusal
                gguf_base = fetched or gguf_base
            if gguf_base is not None and not _IS_MLX:
                placement = (
                    _multi_gpu_device_map_kwargs()
                    if _device_map_override is None
                    else _device_map_override
                )
                # As the ordinary export load: only a fixed layer count offloads up front.
                placement = {**placement, **_offload_layers_kwargs(offload_layers, placement)}
                return self._load_gguf_trained_checkpoint(
                    checkpoint_path, gguf_base, max_seq_length, token, placement
                )

            adapter_config = checkpoint_path_obj / "adapter_config.json"
            if adapter_config.exists():
                base_model = base_model or get_base_model_from_lora(checkpoint_path)
                if not base_model:
                    return False, "Could not determine base model for adapter"
            else:
                base_model = None

            model_id = base_model or checkpoint_path

            # Skip the Hub when offline so a no-internet export uses the local cache.
            local_files_only = _hf_offline()

            # Shard across every visible GPU instead of stacking on GPU0 (#7053); {} on single-GPU/CPU/MLX.
            _device_map_kw = (
                _multi_gpu_device_map_kwargs()
                if _device_map_override is None
                else _device_map_override
            )
            _offload_kw = (
                _EXPORT_AUTO_OFFLOAD_KWARGS
                if _offload_retry
                else _offload_layers_kwargs(offload_layers, _device_map_kw)
            )

            # Probes run inside the forced-offline window, else a gated base 404s.
            with _offline_window_if(local_files_only):
                self._audio_type = detect_audio_type(
                    model_id, hf_token = probe_token, local_files_only = local_files_only
                )
                # audio_vlm (Gemma 3n/4, LFM3-Omni) also takes images: its text load ships no processor.
                self.is_vision = self._audio_type in (None, "audio_vlm") and is_vision_model(
                    model_id, hf_token = probe_token, local_files_only = local_files_only
                )
                # Only a definitive no (not an unreadable config) takes the multimodal load below.
                audio_vlm_multimodal = False
                if self._audio_type == "audio_vlm" and not self.is_vision:
                    takes, known = audio_vlm_multimodal_lm_checked(
                        model_id, hf_token = probe_token, local_files_only = local_files_only
                    )
                    audio_vlm_multimodal = known and takes
                from utils.models.diffusion_lm import diffusion_lm_profile_for_model

                self.diffusion_lm_profile = (
                    None
                    if self._audio_type
                    else diffusion_lm_profile_for_model(
                        model_id, hf_token = probe_token, local_files_only = local_files_only
                    )
                )
                if self.diffusion_lm_profile:
                    # DiffusionGemma ships a vision tower; its text-diffusion load is FastModel's.
                    self.is_vision = False

            # Again right before the load: the folder may have been edited during the probes.
            refusal = _checkpoint_load_refusal(checkpoint_path, pinned_base, adapter_free)
            if refusal:
                return False, refusal

            base_weights = contextlib.nullcontext()
            if (
                adapter_only
                and base_model
                and not _IS_MLX
                and (self.is_vision or not self._audio_type)
                and not self.diffusion_lm_profile
            ):
                from core.export.adapter_only import (
                    base_is_out_of_reach,
                    base_weights_unused,
                    base_without_weights,
                    export_reads_base,
                )
                if base_weights_unused(checkpoint_path):
                    logger.info(
                        "Only the LoRA is exported: the base model's weights are not loaded"
                    )
                    self.adapter_only = without_weights = True
                    base_weights = base_without_weights()
                    _device_map_kw = {}

            if (
                base_model
                and not self.adapter_only
                and not load_in_4bit
                and not _IS_MLX
                and offload_layers == "auto"
                and not _offload_kw
                and not _device_map_kw
                and not self.diffusion_lm_profile
            ):
                weight_bytes = _checkpoint_weight_bytes(base_model, token, local_files_only)
                budget = _export_memory_budget() if weight_bytes else None
                if budget:
                    _offload_kw, self._merge_refusal = _adapter_base_fit(weight_bytes, *budget)

            if self._audio_type == "csm":
                from unsloth import FastModel
                from transformers import CsmForConditionalGeneration

                logger.info("Loading as CSM audio model...")
                model, tokenizer = FastModel.from_pretrained(
                    model_name = checkpoint_path,
                    max_seq_length = max_seq_length,
                    dtype = None,
                    auto_model = CsmForConditionalGeneration,
                    load_in_4bit = False,
                    trust_remote_code = trust_remote_code,
                    token = token,
                    local_files_only = local_files_only,
                    **_device_map_kw,
                    **_offload_kw,
                )

            elif self._audio_type == "whisper":
                from unsloth import FastModel
                from transformers import WhisperForConditionalGeneration

                logger.info("Loading as Whisper audio model...")
                model, tokenizer = FastModel.from_pretrained(
                    model_name = checkpoint_path,
                    dtype = None,
                    load_in_4bit = False,
                    auto_model = WhisperForConditionalGeneration,
                    whisper_language = "English",
                    whisper_task = "transcribe",
                    trust_remote_code = trust_remote_code,
                    token = token,
                    local_files_only = local_files_only,
                    **_device_map_kw,
                    **_offload_kw,
                )

            elif self._audio_type == "snac":
                logger.info("Loading as SNAC (Orpheus) audio model...")
                model, tokenizer = FastLanguageModel.from_pretrained(
                    model_name = checkpoint_path,
                    max_seq_length = max_seq_length,
                    dtype = None,
                    **_load_in_4bit_kwargs(load_in_4bit),
                    trust_remote_code = trust_remote_code,
                    token = token,
                    local_files_only = local_files_only,
                    **_device_map_kw,
                    **_offload_kw,
                )

            elif self._audio_type == "bicodec":
                from unsloth import FastModel
                from utils.models.spark_tts_adapter import spark_tts_adapter_load_target

                logger.info("Loading as BiCodec (Spark-TTS) audio model...")
                with spark_tts_adapter_load_target(
                    checkpoint_path, hf_token = token, local_files_only = local_files_only
                ) as load_target:
                    model, tokenizer = FastModel.from_pretrained(
                        model_name = load_target,
                        max_seq_length = max_seq_length,
                        dtype = None if _IS_MLX else torch.float32,
                        load_in_4bit = False,
                        trust_remote_code = trust_remote_code,
                        token = token,
                        local_files_only = local_files_only,
                        **_device_map_kw,
                        **_offload_kw,
                    )

            elif self._audio_type == "dac":
                from unsloth import FastModel
                logger.info("Loading as DAC (OuteTTS) audio model...")
                model, tokenizer = FastModel.from_pretrained(
                    model_name = checkpoint_path,
                    max_seq_length = max_seq_length,
                    load_in_4bit = False,
                    trust_remote_code = trust_remote_code,
                    token = token,
                    local_files_only = local_files_only,
                    **_device_map_kw,
                    **_offload_kw,
                )

            elif self._audio_type == "audio_vlm" and audio_vlm_multimodal:
                # LFM3-Audio: the text load builds the bare backbone with no LM head; Training and Chat use this class.
                from unsloth import FastModel
                from transformers import AutoModelForMultimodalLM

                logger.info("Loading as audio-input model (AutoModelForMultimodalLM)...")
                model, tokenizer = FastModel.from_pretrained(
                    model_name = checkpoint_path,
                    auto_model = AutoModelForMultimodalLM,
                    max_seq_length = max_seq_length,
                    dtype = None,
                    **_load_in_4bit_kwargs(load_in_4bit),
                    trust_remote_code = trust_remote_code,
                    token = token,
                    local_files_only = local_files_only,
                    **_device_map_kw,
                    **_offload_kw,
                )
                if base_model and not hasattr(tokenizer, "feature_extractor"):
                    with _offline_window_if(local_files_only):
                        tokenizer = _with_base_processor(
                            tokenizer,
                            base_model,
                            trust_remote_code = trust_remote_code,
                            token = token,
                            local_files_only = local_files_only,
                        )

            elif self.diffusion_lm_profile:
                from unsloth import FastModel
                logger.info(f"Loading as text-diffusion model ({self.diffusion_lm_profile})...")
                # Text-diffusion has no block swapping; skip offload like Training does.
                model, tokenizer = FastModel.from_pretrained(
                    model_name = checkpoint_path,
                    max_seq_length = max_seq_length,
                    dtype = None,
                    **_load_in_4bit_kwargs(load_in_4bit),
                    trust_remote_code = trust_remote_code,
                    token = token,
                    local_files_only = local_files_only,
                    **_device_map_kw,
                )

            elif self.is_vision:
                logger.info("Loading as vision model...")
                with base_weights:
                    model, processor = FastVisionModel.from_pretrained(
                        model_name = checkpoint_path,
                        max_seq_length = max_seq_length,
                        dtype = None,
                        **_load_in_4bit_kwargs(load_in_4bit),
                        trust_remote_code = trust_remote_code,
                        token = token,
                        local_files_only = local_files_only,
                        **_device_map_kw,
                        **_offload_kw,
                    )
                if _IS_MLX and adapter_config.exists():
                    processor = load_mlx_adapter_processor(processor, checkpoint_path)
                elif base_model:
                    with _offline_window_if(local_files_only):
                        processor = _with_base_processor(
                            processor,
                            base_model,
                            trust_remote_code = trust_remote_code,
                            token = token,
                            local_files_only = local_files_only,
                        )
                tokenizer = processor

            else:
                logger.info("Loading as text model...")
                with base_weights:
                    model, tokenizer = FastLanguageModel.from_pretrained(
                        model_name = checkpoint_path,
                        max_seq_length = max_seq_length,
                        dtype = None,
                        **_load_in_4bit_kwargs(load_in_4bit),
                        trust_remote_code = trust_remote_code,
                        token = token,
                        local_files_only = local_files_only,
                        **_device_map_kw,
                        **_offload_kw,
                    )
                if _IS_MLX and adapter_config.exists():
                    tokenizer = load_mlx_adapter_tokenizer(tokenizer, checkpoint_path)

            if without_weights and export_reads_base(model):
                raise RuntimeError("exporting this adapter reads the base model's weights")

            # Only for the multi-GPU map: a single-GPU host has no second placement to retry on.
            _offloaded = _cpu_offloaded_modules(model) if _device_map_kw else 0
            if _device_map_override is None and _offloaded:
                del model
                raise _CpuSpillRetry(f"{_offloaded} module(s) offloaded to CPU/disk")

            if _IS_MLX:
                # MLX doesn't use PeftModel - detect LoRA via adapter_config.json
                self.is_peft = adapter_config.exists()
            else:
                self.is_peft = isinstance(model, (PeftModel, PeftModelForCausalLM))
                # A single-GPU full-precision spill loads silently; the merge cannot read the spilled weights.
                if self.is_peft and not _device_map_kw and _cpu_offloaded_modules(model):
                    self._merge_refusal = self._merge_refusal or (
                        "The base model did not fit in GPU memory, so part of it was left in system "
                        "memory where the LoRA merge cannot read it. Run the export on a machine "
                        "with more GPU memory, or export the LoRA adapter alone."
                    )
                _restore_use_cache(model)

            restored_repo_id = restore_hf_cache_repo_identity(model, base_model)
            if restored_repo_id:
                logger.info(
                    f"Restored Hub model identity for legacy adapter export: {restored_repo_id}"
                )

            # A Hub adapter has no config.json for the probe, but core loads a diffusion base through its
            # diffusion path: classify from what loaded, so the merged / GGUF refusals still apply.
            if not self.diffusion_lm_profile and not _IS_MLX:
                from utils.models.diffusion_lm import loaded_diffusion_profile
                self.diffusion_lm_profile = loaded_diffusion_profile(model)

            # The MLX GGUF LoRA converter honors the approved load decision.
            self.trust_remote_code = bool(trust_remote_code)
            self.current_model = model
            self.current_tokenizer = tokenizer
            self.current_checkpoint = checkpoint_path
            self._checkpoint_token = token
            self._checkpoint_local_files_only = bool(local_files_only)
            # The base config's _commit_hash names the base repo, not the adapter's.
            self._adapter_commit = (
                (checkpoint_path, _cached_hub_adapter_commit(checkpoint_path))
                if self.is_peft
                else None
            )
            if not self.is_peft and not _IS_MLX:
                # The 16-bit reload rounds fp32 A_log / dt_bias; restore the checkpoint's fp32 copies.
                from core.export.fp32_decay import restore_fp32_decay_parameters
                restore_fp32_decay_parameters(model, checkpoint_path)
                self._attach_full_checkpoint_mtp_head(checkpoint_path)

            if self._audio_type:
                model_type = f"Audio ({self._audio_type})"
            elif self.diffusion_lm_profile:
                model_type = f"Text-diffusion ({self.diffusion_lm_profile})"
            elif self.is_vision:
                model_type = "Vision"
            else:
                model_type = "Text"
            peft_info = " (PEFT Adapter)" if self.is_peft else " (Merged Model)"

            logger.info(f"Successfully loaded {model_type} model{peft_info}")
            return True, f"Loaded {model_type} model{peft_info} successfully"

        except Exception as e:
            if without_weights and not base_is_out_of_reach(e):
                retry_reason = str(e)
                retry_kw = {"adapter_only": False}
            # "balanced" budgets from free memory read before our CUDA context; can OOM on shared GPUs.
            elif (
                _device_map_override is None
                and (
                    isinstance(e, _CpuSpillRetry)
                    or _is_oom_error(e)
                    or _is_cpu_spill_rejection(e)
                    or _is_device_map_infeasible(e)
                )
                and _multi_gpu_device_map_kwargs()
            ):
                # Retry outside this block: the live traceback pins the half-built model frames, so an in-block retry inherits the exhausted device
                retry_reason = str(e)
                # Name the map: an omitted one is unsloth's DEFAULT_DEVICE_MAP, which requested_device_map
                # upgrades back to the planner, re-running the placement that just failed.
                retry_kw = {"_device_map_override": {"device_map": "sequential"}}
            elif (
                offload_layers == "auto"
                and not _offload_retry
                and _device_map_override is None
                and not self.diffusion_lm_profile
                and _is_cpu_spill_rejection(e)
                and not _multi_gpu_device_map_kwargs()
            ):
                retry_reason = str(e)
                retry_kw = {"_offload_retry": True}
            else:
                logger.error(f"Error loading checkpoint: {e}")
                import traceback

                logger.error(traceback.format_exc())
                return False, f"Failed to load checkpoint: {str(e)}"

        if "adapter_only" in retry_kw:
            logger.warning(
                f"Could not load the LoRA without its base model's weights ({retry_reason}); "
                f"loading the base model."
            )
        elif "_offload_retry" in retry_kw:
            logger.warning(
                f"Export load does not fit in GPU memory ({retry_reason}); retrying with "
                f"offload_layers='auto' to keep the layers the GPU cannot hold in host RAM."
            )
        else:
            logger.warning(
                f"Multi-GPU export load unusable ({retry_reason}); retrying on "
                f"the sequential loader default."
            )
        self.cleanup_memory()
        return self.load_checkpoint(
            checkpoint_path,
            max_seq_length = max_seq_length,
            load_in_4bit = load_in_4bit,
            offload_layers = offload_layers,
            trust_remote_code = trust_remote_code,
            hf_token = hf_token,
            base_model = base_model,
            adapter_free = adapter_free,
            **retry_kw,
        )

    def _load_decision_checkpoint(
        self,
        checkpoint_path: str,
        layout: str,
        adapter_only: bool,
        token: HfTokenArg = None,
        base_model: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Records a decision checkpoint; its weights load (adapters) or convert (merged) at export."""
        from core.export.decision import (
            DecisionExportError,
            adapter_base,
            check_decision_eligibility,
        )

        if not _export_runtime_available():
            return False, _export_runtime_message()
        if adapter_only:
            # The base FastDecisionModel will load must be the one the route authorized and scanned.
            try:
                resolved = adapter_base(checkpoint_path)
            except DecisionExportError as exc:
                return False, str(exc)
            if base_model and resolved != base_model:
                return False, (
                    f"This adapter loads {resolved}, not the authorized base model {base_model}."
                )
        try:
            check_decision_eligibility(checkpoint_path, token)
        except DecisionExportError as exc:
            return False, str(exc)
        self.decision = {"layout": layout, "adapter_only": adapter_only}
        # The base is loaded only at export: kept here and rechecked right before that load.
        self._decision_base_pin = resolved if adapter_only else None
        # An adapter folder loads its base at export time, under the credential of this load.
        self._decision_token = token
        self.is_vision = False
        self.is_peft = adapter_only
        self.current_checkpoint = checkpoint_path
        name = "Clef" if layout == "clef" else "Laya"
        kind = "LoRA adapters" if adapter_only else "merged"
        logger.info(f"Decision checkpoint ({name}, {kind}) ready for GGUF export")
        return True, f"Loaded {name} decision model ({kind}); it exports to GGUF only"

    def _export_decision_gguf(
        self, quantization_method, push_to_hub: bool, imatrix_file, npu_q4nx: bool
    ) -> Tuple[bool, str, Optional[str]]:
        if push_to_hub:
            return (
                False,
                "Decision model GGUF export saves to the run folder only; Hub upload is not supported.",
                None,
            )
        if imatrix_file or npu_q4nx:
            return (
                False,
                "Decision model GGUF export does not support imatrix or Q4NX conversion.",
                None,
            )
        from core.export.decision import DecisionExportError, adapter_base, run_decision_gguf_export

        pinned = getattr(self, "_decision_base_pin", None)
        if pinned:
            try:
                current = adapter_base(self.current_checkpoint)
            except DecisionExportError as exc:
                return False, str(exc), None
            if current != pinned:
                return (
                    False,
                    "The adapter's base model changed after it was loaded. Load it again.",
                    None,
                )
        refusal = _checkpoint_load_refusal(self.current_checkpoint, pinned)
        if refusal:
            return False, refusal, None
        try:
            data = run_decision_gguf_export(
                self.current_checkpoint,
                quantization_method,
                local_files_only = _hf_offline(),
                print_output = True,
                token = getattr(self, "_decision_token", None),
            )
        except (DecisionExportError, ValueError, RuntimeError) as exc:
            logger.error(f"Decision GGUF export failed: {exc}")
            return False, str(exc), None
        output_dir = str(Path(self.current_checkpoint).resolve() / "gguf")
        quants = ", ".join((data or {}).get("quantizations") or [])
        return True, f"Decision model exported to GGUF ({quants}) in {output_dir}", output_dir

    def _decision_only_gguf(self) -> Tuple[bool, str, Optional[str]]:
        return False, "Decision models export to GGUF only.", None

    def _sync_gguf_reap_reports(self, folder, ggufs) -> List[str]:
        """One report beside each GGUF this export wrote (a reused folder keeps other files);
        returns their names, written or removed."""
        try:
            from core.export.reap import gguf_report_name, sync_reap_report

            names = []
            for gguf in ggufs:
                name = gguf_report_name(gguf)
                sync_reap_report(self, folder, name, [os.path.basename(gguf)])
                names.append(name)
            return names
        except Exception as exc:  # noqa: BLE001 - the report never blocks an export
            logger.warning(f"Could not update the REAP reports in {folder}: {exc}")
            return []

    def _sync_reap_report(self, folder) -> None:
        """reap_report.json in ``folder`` describes the weights it holds (written for a REAP pruned
        model, a stale one removed otherwise); run before a folder is uploaded."""
        try:
            from core.export.reap import sync_reap_report
            sync_reap_report(self, folder)
        except Exception as exc:  # noqa: BLE001 - the report never blocks an export
            logger.warning(f"Could not update reap_report.json in {folder}: {exc}")

    def _export_dir_overlaps_checkpoint(self, save_directory) -> bool:
        """Export dir inside / around the checkpoint or a local base: some files pre-exist."""
        config = getattr(self.current_model, "config", None)
        # An MLX model also names the folder its sidecars are copied from.
        sources = (
            self.current_checkpoint,
            getattr(config, "_name_or_path", None),
            getattr(self.current_model, "_src_path", None),
        )
        for source in sources:
            if not isinstance(source, (str, os.PathLike)) or not os.path.isdir(source):
                continue
            try:
                export_dir, source = Path(save_directory).resolve(), Path(source).resolve()
            except OSError:
                return True
            if export_dir == source or source in export_dir.parents or export_dir in source.parents:
                return True
        return False

    def _write_export_metadata(self, save_directory: str):
        """Write export_metadata.json with base model info for Chat page discovery."""
        try:
            base_model = (
                get_base_model_from_lora(self.current_checkpoint)
                if self.current_checkpoint
                else None
            )
            source = self.current_checkpoint
            metadata = {
                "base_model": base_model,
                "source_checkpoint": str(Path(source).resolve())
                if source and Path(source).exists()
                else None,
            }
            metadata_path = os.path.join(save_directory, "export_metadata.json")
            with open(metadata_path, "w", encoding = "utf-8") as f:
                json.dump(metadata, f, indent = 2)
            logger.info(f"Wrote export metadata to {metadata_path}")
        except Exception as e:
            logger.warning(f"Could not write export metadata: {e}")

    def _export_qat_torchao(
        self,
        save_directory: str,
        *,
        push_to_hub: bool,
        repo_id: Optional[str],
        hf_token: HfTokenArg,
        private: bool,
        qat_scheme: Optional[str],
        qat_distill = None,
    ) -> Tuple[bool, str, Optional[str]]:
        """Quantize a QAT-LoRA checkpoint in the scheme it trained with, as Core does after training:
        QAT is applied again the way get_peft_model applies it, then save_pretrained_torchao merges
        in 16-bit and quantizes the merge with the QAT config into '<save_directory>-torchao'."""
        if not qat_scheme:
            return False, "No trained QAT scheme was found for this checkpoint.", None
        if getattr(self, "_qat_export_applied", False):
            return False, "This model was already exported with QAT. Load it again first.", None
        if _IS_MLX:
            return False, "QAT (torchao) export is not supported on macOS/MLX.", None
        if _torchao_runtime_unavailable():
            return False, "QAT export needs torchao, which could not be loaded.", None
        _old_torchao = _torchao_too_old()
        if _old_torchao:
            return (
                False,
                f"QAT export needs torchao 0.15 or newer, but torchao {_old_torchao} is installed.",
                None,
            )
        if not self.is_peft:
            return False, "QAT export in the trained scheme is available for LoRA runs only.", None
        if any(
            type(m).__name__ in ("Linear4bit", "Linear8bitLt") for m in self.current_model.modules()
        ):
            return (
                False,
                "QAT export needs the checkpoint loaded on its 16-bit base, not in 4-bit.",
                None,
            )
        if not save_directory and not push_to_hub:
            return False, "Choose a folder to save the QAT export to.", None
        refusal = push_to_hub and _root_adapter_refusal(hf_token, repo_id)
        if refusal:
            return False, refusal, None
        if push_to_hub:
            hf_token = _hub_push_token(hf_token)
            if not repo_id or not hf_token:
                return False, "Repository ID and Hugging Face token required for Hub upload", None
        output_path: Optional[str] = None
        try:
            from unsloth.models._qat_distill import set_qat_distill
            from unsloth.models._utils import _prepare_model_for_qat

            saved_locally = bool(save_directory)
            with contextlib.ExitStack() as stack:
                if saved_locally:
                    save_directory = str(resolve_export_write_dir(save_directory))
                    final_dir = f"{save_directory}-torchao"
                    if push_to_hub and not _dir_is_fresh(final_dir):
                        return (
                            False,
                            f"{final_dir} already holds files; choose an empty folder to upload a "
                            "QAT export from.",
                            None,
                        )
                    ensure_dir(Path(save_directory).parent)
                else:
                    staged = stack.enter_context(_staging_dir(tempfile.gettempdir()))
                    save_directory = os.path.join(staged, "model")
                    final_dir = f"{save_directory}-torchao"
                # Same steps and order as get_peft_model(qat_scheme = ...) in unsloth/models/llama.py.
                logger.info(f"Applying QAT scheme '{qat_scheme}' for the export")
                # Re-applying QAT rounds the frozen base in place: no other export may use this load.
                self._qat_export_applied = True
                set_qat_distill(self.current_model, qat_distill)
                self.current_model = _prepare_model_for_qat(
                    self.current_model, qat_scheme, lora_default = "auto"
                )
                # Same credential handling as the merged export: an explicit token or the no-ambient sentinel.
                token_kw = (
                    {"token": hf_token}
                    if (hf_token or is_anonymous(hf_token))
                    and _supports_kwarg(self.current_model.save_pretrained_torchao, "token")
                    else {}
                )
                self.current_model.save_pretrained_torchao(
                    save_directory, self.current_tokenizer, **token_kw
                )
                if not Path(final_dir).is_dir():
                    raise RuntimeError("QAT export did not produce its output folder")
                self._write_export_metadata(final_dir)
                if saved_locally:
                    output_path = str(Path(final_dir).resolve())
                    self._local_export_path = output_path
                if push_to_hub:
                    hf_api = HfApi(token = hf_token)
                    repo_url = hf_api.create_repo(repo_id, private = private, exist_ok = True)
                    repo_id = getattr(repo_url, "repo_id", repo_id)
                    if private:
                        _ensure_hub_repo_private(hf_api, repo_id)
                    hf_api.upload_folder(
                        folder_path = final_dir,
                        repo_id = repo_id,
                        repo_type = "model",
                        ignore_patterns = _HUB_UPLOAD_IGNORE,
                        delete_patterns = _FULL_WEIGHT_DELETE_PATTERNS,
                    )
                    logger.info(f"Model pushed successfully to {repo_id}")
            logger.info(f"QAT export ({qat_scheme}) saved to {final_dir}")
            return True, f"Model exported in its trained QAT scheme ({qat_scheme})", output_path
        except Exception as e:
            logger.error(f"Error exporting in the trained QAT scheme: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False, f"Export failed: {str(e)}", None

    @_own_core_staging()
    def export_merged_model(
        self,
        save_directory: str,
        format_type: str = "16-bit (FP16)",
        push_to_hub: bool = False,
        repo_id: Optional[str] = None,
        hf_token: HfTokenArg = None,
        private: bool = False,
        compressed_method: Optional[str] = None,
        install_missing_dependencies: bool = False,
        qat_scheme: Optional[str] = None,
        qat_distill = None,
    ) -> Tuple[bool, str, Optional[str]]:
        """Export a merged model; compressed_method (fp8, w8a8, nvfp4 and others) overrides format_type, resolved via unsloth.save COMPRESSED_EXPORT_SCHEMES"""
        if self.decision is not None:
            return self._decision_only_gguf()
        if not _export_runtime_available():
            return False, _export_runtime_message(), None
        if not self.current_model or not self.current_tokenizer:
            return False, "No model loaded. Please select a checkpoint first.", None
        refusal = self._diffusion_refusal("merged") or self._peft_merge_refusal()
        if refusal:
            return False, refusal, None
        if compressed_method == QAT_EXPORT_METHOD:
            return self._export_qat_torchao(
                save_directory,
                push_to_hub = push_to_hub,
                repo_id = repo_id,
                hf_token = hf_token,
                private = private,
                qat_scheme = qat_scheme,
                qat_distill = qat_distill,
            )

        # save_pretrained_merged is a no-op merge for non-PEFT base models, so one path covers both.

        output_path: Optional[str] = None
        save_dir_was_empty = False
        reused_writes: Optional[_ReusedFolderWrites] = None
        # compressed-tensors (NVIDIA-only) vs portable torchao FP8/INT8.
        _LABEL_TO_ALIAS = {
            "FP8 (compressed-tensors)": "fp8",
            "NVFP4 (compressed-tensors)": "nvfp4",
        }
        compressed_alias = compressed_method or _LABEL_TO_ALIAS.get(format_type)

        # Fail fast: a stubbed torchao otherwise crashes in transformers with TorchAoConfig(quant_type=None).
        if _is_torchao_alias(compressed_alias) and _torchao_runtime_unavailable():
            return (
                False,
                "Portable torchao FP8/INT8 export needs torchao, which could not be loaded "
                "on this Windows ROCm build. Update Unsloth to install it, or use "
                "16-bit merged or GGUF quantization instead.",
                None,
            )

        # transformers 5 refuses torchao < 0.15 as "requires torchao to be installed"; name the real cause.
        if _is_torchao_alias(compressed_alias):
            _old_torchao = _torchao_too_old()
            if _old_torchao:
                return (
                    False,
                    f"Portable torchao FP8/INT8 export needs torchao 0.15 or newer, but torchao "
                    f"{_old_torchao} is installed. Update Unsloth to install a newer torchao, or "
                    "use 16-bit merged or GGUF quantization instead.",
                    None,
                )

        compressed_suffix: Optional[str] = None
        # Classify the alias: torchao-portable vs compressed-tensors.
        torchao_info = None
        if compressed_alias and _torchao_export_supported():
            try:
                import unsloth.save as _us_t
                torchao_info = _us_t._normalize_torchao_method(compressed_alias)
            except Exception:
                torchao_info = None
        is_torchao = torchao_info is not None
        is_compressed = compressed_alias is not None and not is_torchao
        try:
            if _IS_MLX and (is_compressed or is_torchao):
                return (
                    False,
                    "Quantized (FP8/FP4/INT) export is not supported on macOS/MLX. "
                    "Use 16-bit or GGUF.",
                    None,
                )

            if is_torchao:
                # Portable torchao: no NVIDIA GPU, no calibration.
                compressed_suffix = torchao_info[1]

            if is_compressed:
                # compressed-tensors needs CUDA; enforce in the backend even if the UI gate is bypassed.
                if not _has_nvidia_gpu():
                    return (
                        False,
                        "Compressed-tensors (FP8/FP4) export requires an NVIDIA GPU. On other "
                        "hardware use the portable FP8/INT8 (torchao) formats or 16-bit.",
                        None,
                    )
                if not _compressed_export_supported():
                    return (
                        False,
                        "Compressed-tensors (FP8/FP4) export requires an Unsloth build with "
                        "compressed-tensors support. Upgrade unsloth, or choose 16-bit.",
                        None,
                    )
                import unsloth.save as _us

                # Prefer the llm-compressor-main shadow (transformers 5.x), since the shipped 0.10.x cannot quantize newer models
                _shadow_pp = None
                _shadow_offered = False
                try:
                    from utils.transformers_version import (
                        _llmcompressor_main_disabled,
                        llmcompressor_shadow_pythonpath,
                    )

                    # Same rule as the consent probe: the dialog names the shadow whenever it can be provisioned.
                    _shadow_offered = not _llmcompressor_main_disabled() and not hf_env_offline()
                    _shadow_pp = llmcompressor_shadow_pythonpath(
                        allow_provision = install_missing_dependencies,
                    )
                except Exception as e:
                    logger.warning(f"llm-compressor-main shadow unavailable: {e}")
                if _shadow_pp:
                    os.environ[_us._COMPRESSED_QUANTIZE_PYTHONPATH_ENV] = _shadow_pp
                else:
                    # Consent for the shadow does not cover installing into this interpreter instead.
                    if _shadow_offered:
                        install_missing_dependencies = False
                    # The workspace 0.10.x cannot exceed its transformers ceiling, so fail fast for sidecar models.
                    os.environ.pop(_us._COMPRESSED_QUANTIZE_PYTHONPATH_ENV, None)
                    _exceeds, _tf_ver = _us._transformers_exceeds_llm_compressor_ceiling()
                    if _exceeds:
                        return (
                            False,
                            "FP8/FP4 compressed-tensors export is not available for this model: it "
                            f"runs under transformers {_tf_ver}, but the installed llm-compressor "
                            f"supports transformers <= {_us._LLM_COMPRESSOR_MAX_TRANSFORMERS} and the "
                            "llm-compressor-main runtime is not set up (install not approved, "
                            "offline, UNSLOTH_DISABLE_LLMCOMPRESSOR_MAIN, or provisioning failed). "
                            "Approve the install, or export to GGUF or 16-bit instead.",
                            None,
                        )

                try:
                    info = _us._normalize_compressed_method(compressed_alias)
                except Exception as e:
                    return False, f"Unsupported compressed export '{compressed_alias}': {e}", None
                if info is None:
                    return (
                        False,
                        f"'{compressed_alias}' is not a recognized compressed-tensors export.",
                        None,
                    )
                compressed_suffix = info[2]

            if _IS_MLX:
                mlx_save_method = "merged_4bit" if format_type == "4-bit (FP4)" else "merged_16bit"
            elif is_compressed or is_torchao:
                save_method = compressed_alias
            elif format_type == "4-bit (FP4)":
                save_method = "merged_4bit_forced"
            else:
                save_method = "merged_16bit"

            refusal = push_to_hub and _root_adapter_refusal(hf_token, repo_id)
            if refusal:
                return False, refusal, None
            if save_directory:
                save_directory = str(resolve_export_write_dir(save_directory))
                logger.info(f"Saving merged model locally to: {save_directory}")
                # Reused folders may hold leftovers, so only a fresh one is pushed as is.
                save_dir_was_empty = _dir_is_fresh(save_directory)
                ensure_dir(Path(save_directory).parent if is_compressed else Path(save_directory))
                if (
                    push_to_hub
                    and not (is_compressed or is_torchao or save_dir_was_empty)
                    and not self._export_dir_overlaps_checkpoint(save_directory)
                ):
                    reused_writes = _ReusedFolderWrites(save_directory)
                if (
                    push_to_hub
                    and (is_compressed or is_torchao)
                    and not _dir_is_fresh(f"{save_directory}-{compressed_suffix}")
                ):
                    # The quantized "<dir>-<suffix>" sibling is pushed whole; an earlier export's files there must not go up.
                    reused_writes = _ReusedFolderWrites(f"{save_directory}-{compressed_suffix}")

                # save.py turns None into get_token(), so the merge needs the token spelled out.
                merged_token_kw = (
                    {"token": hf_token}
                    if (hf_token or is_anonymous(hf_token))
                    and _supports_kwarg(self.current_model.save_pretrained_merged, "token")
                    else {}
                )
                # Always explicit: the library defaults to auto-installing, so an unconsented export must say False.
                consent_kw = (
                    {"install_missing_dependencies": bool(install_missing_dependencies)}
                    if _supports_kwarg(
                        self.current_model.save_pretrained_merged, "install_missing_dependencies"
                    )
                    else {}
                )
                final_dir = (
                    f"{save_directory}-{compressed_suffix}"
                    if (is_compressed or is_torchao)
                    else save_directory
                )
                # The compressor first writes a 16-bit merge to its save_directory, so stage it away from the user's folder.
                if is_compressed:
                    destination = Path(final_dir)
                    if destination.is_symlink():
                        raise ValueError("Compressed export destination cannot be a symbolic link")
                    try:
                        staging = tempfile.TemporaryDirectory(
                            prefix = ".unsloth-compressed-", dir = destination.parent
                        )
                        _own_staging(staging.name)
                    except OSError:
                        if not destination.is_dir():
                            raise
                        staging = _staging_dir(destination.parent)
                    with staging as work_dir:
                        staged = Path(work_dir) / Path(save_directory).name
                        self.current_model.save_pretrained_merged(
                            str(staged),
                            self.current_tokenizer,
                            save_method = save_method,
                            **consent_kw,
                            **merged_token_kw,
                        )
                        compressed = staged.with_name(f"{staged.name}-{compressed_suffix}")
                        if not compressed.is_dir():
                            raise RuntimeError(
                                "Compressed export did not produce its output folder"
                            )
                        if destination.is_dir():
                            # Same stale-shard cleanup save_pretrained does when it writes in place.
                            for stale in destination.iterdir():
                                if (
                                    _WEIGHT_SHARD.fullmatch(
                                        stale.name.replace(".bin", "").replace(".safetensors", "")
                                    )
                                    and stale.is_file()
                                    and not (compressed / stale.name).exists()
                                ):
                                    stale.unlink()
                            _write_replacing_links(compressed, destination, move = True)
                        else:
                            shutil.move(compressed, destination)
                elif _IS_MLX:
                    self.current_model.save_pretrained_merged(
                        save_directory,
                        self.current_tokenizer,
                        save_method = mlx_save_method,
                        **merged_token_kw,
                    )
                else:
                    self.current_model.save_pretrained_merged(
                        save_directory,
                        self.current_tokenizer,
                        save_method = save_method,
                        **consent_kw,
                        **merged_token_kw,
                    )

                self._write_export_metadata(final_dir)
                if not _IS_MLX:
                    # Compressed / torchao siblings carry no stitched MTP head; an EAGLE-3 drafter ships.
                    self._package_drafter_merged(
                        final_dir,
                        repo_id if push_to_hub else None,
                        allow_mtp = not (is_compressed or is_torchao),
                    )
                logger.info(f"Model saved successfully to {final_dir}")
                output_path = str(Path(final_dir).resolve())
                # Complete on disk even if the Hub upload below fails (the worker syncs REAP's report).
                self._local_export_path = output_path
                # Before any upload: the folder's REAP report must describe the weights it now holds.
                self._sync_reap_report(output_path)

            if push_to_hub:
                hf_token = _hub_push_token(hf_token)
                if not repo_id or not hf_token:
                    return (
                        False,
                        "Repository ID and Hugging Face token required for Hub upload",
                        None,
                    )

                logger.info(f"Pushing merged model to Hub: {repo_id}")

                if _IS_MLX:
                    repo_id = _push_mlx_merged(
                        self.current_model,
                        self.current_tokenizer,
                        save_method = mlx_save_method,
                        output_path = output_path,
                        output_is_fresh = save_dir_was_empty,
                        repo_id = repo_id,
                        hf_token = hf_token,
                        private = private,
                        reused_writes = reused_writes,
                    )
                else:
                    uploaded = False
                    if output_path and Path(output_path).is_dir():
                        # Upload the built artifact; push_to_hub_merged would redo the merge and quantization.
                        with contextlib.ExitStack() as stack:
                            upload_dir = output_path
                            # A reused folder can hold leftovers: upload only what this save wrote
                            written = reused_writes.written() if reused_writes else None
                            if written is None and not (
                                is_compressed or is_torchao or save_dir_was_empty
                            ):
                                upload_dir = stack.enter_context(
                                    _upload_staging(Path(output_path).parent)
                                )
                                self.current_model.save_pretrained_merged(
                                    upload_dir,
                                    self.current_tokenizer,
                                    save_method = save_method,
                                    **merged_token_kw,
                                )
                                self._package_drafter_merged(upload_dir, repo_id)
                                self._sync_reap_report(upload_dir)
                            if (
                                (is_compressed or is_torchao)
                                and reused_writes is not None
                                and written is None
                            ):
                                # An untracked reused quantized sibling is rebuilt in a fresh folder, sidecars too.
                                staged = stack.enter_context(_staging_dir(Path(output_path).parent))
                                rebuilt = os.path.join(staged, "model")
                                self.current_model.save_pretrained_merged(
                                    rebuilt,
                                    self.current_tokenizer,
                                    save_method = save_method,
                                    **consent_kw,
                                    **merged_token_kw,
                                )
                                upload_dir = f"{rebuilt}-{compressed_suffix}"
                                self._package_drafter_merged(upload_dir, repo_id, allow_mtp = False)
                                self._sync_reap_report(upload_dir)
                            # Whatever was built, only weights are worth a repo; without them the
                            # merging push below runs instead, as it did before this was uploaded.
                            if _holds_checkpoint_weights(upload_dir, written):
                                hf_api = HfApi(token = hf_token)
                                repo_url = hf_api.create_repo(
                                    repo_id, private = private, exist_ok = True
                                )
                                repo_id = getattr(repo_url, "repo_id", repo_id)
                                if private:
                                    _ensure_hub_repo_private(hf_api, repo_id)
                                hf_api.upload_folder(
                                    folder_path = upload_dir,
                                    repo_id = repo_id,
                                    repo_type = "model",
                                    allow_patterns = _escaped_patterns(written),
                                    ignore_patterns = _HUB_UPLOAD_IGNORE,
                                    delete_patterns = _FULL_WEIGHT_DELETE_PATTERNS,
                                )
                                uploaded = True
                    if uploaded:
                        # Last and best-effort like the GGUF card; an existing card is kept, as push_to_hub_merged does
                        try:
                            if not hf_api.file_exists(repo_id, "README.md", repo_type = "model"):
                                base_model = _card_base_model(self.current_model)
                                content = MODEL_CARD.format(
                                    username = repo_id.split("/")[0],
                                    base_model = repo_id if os.path.isdir(base_model) else base_model,
                                    model_type = getattr(
                                        self.current_model.config, "model_type", "llm"
                                    ),
                                    method = compressed_alias or format_type,
                                    extra = "unsloth",
                                )
                                ModelCard(content).push_to_hub(
                                    repo_id, token = hf_token, commit_message = "Unsloth Model Card"
                                )
                        except Exception as exception:
                            logger.warning(f"Could not publish the model card: {exception}")
                    else:
                        self.current_model.push_to_hub_merged(
                            repo_id,
                            self.current_tokenizer,
                            save_method = save_method,
                            token = hf_token,
                            private = private,
                            **(
                                {"install_missing_dependencies": bool(install_missing_dependencies)}
                                if _supports_kwarg(
                                    self.current_model.push_to_hub_merged,
                                    "install_missing_dependencies",
                                )
                                else {}
                            ),
                        )
                logger.info(f"Model pushed successfully to {repo_id}")

            return True, "Model exported successfully", output_path

        except Exception as e:
            logger.error(f"Error exporting merged model: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False, f"Export failed: {str(e)}", None

    def export_base_model(
        self,
        save_directory: str,
        push_to_hub: bool = False,
        repo_id: Optional[str] = None,
        hf_token: HfTokenArg = None,
        private: bool = False,
        base_model_id: Optional[str] = None,
    ) -> Tuple[bool, str, Optional[str]]:
        if self.decision is not None:
            return self._decision_only_gguf()
        if not _export_runtime_available():
            return False, _export_runtime_message(), None
        if not self.current_model or not self.current_tokenizer:
            return False, "No model loaded. Please select a checkpoint first.", None

        # A LoRA load stays one after REAP merged its adapters in memory for a pruned export.
        if self.is_peft or getattr(self, "_reap_merged_peft", False):
            return (
                False,
                "This is a PEFT model. Use 'Merged Model' export type instead.",
                None,
            )

        output_path: Optional[str] = None
        save_dir_was_empty = False
        reused_writes: Optional[_ReusedFolderWrites] = None
        try:
            refusal = push_to_hub and _root_adapter_refusal(hf_token, repo_id)
            if refusal:
                return False, refusal, None
            if save_directory:
                save_directory = str(resolve_export_write_dir(save_directory))
                logger.info(f"Saving base model locally to: {save_directory}")
                save_dir_was_empty = _dir_is_fresh(save_directory)
                ensure_dir(Path(save_directory))
                if (
                    push_to_hub
                    and not save_dir_was_empty
                    and not self._export_dir_overlaps_checkpoint(save_directory)
                ):
                    reused_writes = _ReusedFolderWrites(save_directory)

                if _IS_MLX:
                    # fuse() is a no-op without LoRA layers, so this handles non-LoRA models too.
                    self.current_model.save_pretrained_merged(
                        save_directory,
                        self.current_tokenizer,
                        save_method = "merged_16bit",
                    )
                else:
                    self.current_model.save_pretrained(save_directory)
                    self.current_tokenizer.save_pretrained(save_directory)
                    # A full fine-tune trained with a drafter ships it like a merged export.
                    self._package_drafter_merged(save_directory, repo_id if push_to_hub else None)

                self._write_export_metadata(save_directory)
                logger.info(f"Model saved successfully to {save_directory}")
                output_path = str(Path(save_directory).resolve())
                self._local_export_path = output_path
                self._sync_reap_report(output_path)

            if push_to_hub:
                hf_token = _hub_push_token(hf_token)
                if not repo_id or not hf_token:
                    return (
                        False,
                        "Repository ID and Hugging Face token required for Hub upload",
                        None,
                    )

                logger.info(f"Pushing base model to Hub: {repo_id}")

                if _IS_MLX:
                    _push_mlx_merged(
                        self.current_model,
                        self.current_tokenizer,
                        save_method = "merged_16bit",
                        output_path = output_path,
                        output_is_fresh = save_dir_was_empty,
                        repo_id = repo_id,
                        hf_token = hf_token,
                        private = private,
                        reused_writes = reused_writes,
                    )
                else:
                    base_model = base_model_id or _card_base_model(self.current_model)

                    with contextlib.ExitStack() as stack:
                        upload_dir = save_directory
                        # A reused folder can hold leftovers: upload only what this save wrote
                        written = reused_writes.written() if reused_writes else None
                        if save_directory and not save_dir_was_empty and written is None:
                            upload_dir = stack.enter_context(
                                _upload_staging(Path(save_directory).parent)
                            )
                            self.current_model.save_pretrained(upload_dir)
                            self.current_tokenizer.save_pretrained(upload_dir)
                            self._package_drafter_merged(upload_dir, repo_id)
                            self._sync_reap_report(upload_dir)
                        hf_api = HfApi(token = hf_token)
                        repo_url = hf_api.create_repo(repo_id, private = private, exist_ok = True)
                        repo_id = getattr(repo_url, "repo_id", repo_id)
                        if private:
                            _ensure_hub_repo_private(hf_api, repo_id)
                        username = repo_id.split("/")[0]

                        if _should_publish_model_card(hf_api, repo_id):
                            content = MODEL_CARD.format(
                                username = username,
                                base_model = base_model,
                                model_type = self.current_model.config.model_type,
                                method = "",
                                extra = "unsloth",
                            )
                            ModelCard(content).push_to_hub(
                                repo_id, token = hf_token, commit_message = "Unsloth Model Card"
                            )

                        if save_directory:
                            hf_api.upload_folder(
                                folder_path = upload_dir,
                                repo_id = repo_id,
                                repo_type = "model",
                                allow_patterns = _escaped_patterns(written),
                                ignore_patterns = _HUB_UPLOAD_IGNORE,
                                delete_patterns = _FULL_WEIGHT_DELETE_PATTERNS,
                            )
                            logger.info(f"Model pushed successfully to {repo_id}")
                        else:
                            return (
                                False,
                                "Local save directory required for Hub upload",
                                None,
                            )

            return True, "Model exported successfully", output_path

        except Exception as e:
            logger.error(f"Error exporting base model: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False, f"Export failed: {str(e)}", None

    def export_gguf(
        self,
        save_directory: str,
        quantization_method = "Q4_K_M",
        push_to_hub: bool = False,
        repo_id: Optional[str] = None,
        hf_token: HfTokenArg = None,
        imatrix_file = None,
        private: bool = False,
        npu_q4nx: bool = False,
    ) -> Tuple[bool, str, Optional[str]]:
        """A list of ``quantization_method`` values yields one GGUF per quant from a single model load."""
        if not _export_runtime_available():
            return False, _export_runtime_message(), None
        if self.decision is not None:
            return self._export_decision_gguf(
                quantization_method, push_to_hub, imatrix_file, npu_q4nx
            )
        if not self.current_model or not self.current_tokenizer:
            return False, "No model loaded. Please select a checkpoint first.", None
        refusal = self._diffusion_refusal("gguf") or self._peft_merge_refusal()
        if refusal:
            return False, refusal, None

        # Older unsloth builds raise on an unexpected imatrix_file kwarg even for a plain no-imatrix export.
        if imatrix_file and not _imatrix_export_supported(self.current_model.save_pretrained_gguf):
            return (
                False,
                "This Unsloth build does not support GGUF imatrix export. "
                "Upgrade unsloth and unsloth_zoo, or disable the imatrix option.",
                None,
            )
        # Truthiness, as above: a disabled imatrix must not reach an exporter without the kwarg.
        imatrix_kw = {"imatrix_file": imatrix_file} if imatrix_file else {}
        # True only after the load's consent gate passed; only then may the converter run auto_map code.
        remote_code_approved = bool(getattr(self, "trust_remote_code", False))
        # Resolution reads a Hub repo, so the local save needs the token; kept out of imatrix_kw, which the
        # push shares and names token= itself.
        local_token_kw = (
            {"token": hf_token}
            if imatrix_file
            and (hf_token or is_anonymous(hf_token))
            and _supports_kwarg(self.current_model.save_pretrained_gguf, "token")
            else {}
        )

        output_path: Optional[str] = None
        exported_ggufs: List[str] = []
        gguf_reports: List[str] = []
        drafter_gguf_files: List[str] = []
        exported_modelfile = False
        exported_modelfile_bytes: Optional[bytes] = None
        exported_is_vlm = False
        exported_config: Optional[bytes] = None
        try:
            # Normalize to a lowercased list so multiple quants come from one model load.
            if isinstance(quantization_method, (list, tuple)):
                quant_methods = [str(q).lower() for q in quantization_method if str(q).strip()]
            else:
                quant_methods = [str(quantization_method).lower()]
            if not quant_methods:
                quant_methods = ["q4_k_m"]
            quant_method = quant_methods if len(quant_methods) > 1 else quant_methods[0]
            if npu_q4nx and not save_directory:
                return False, "The AMD NPU (Q4NX) export needs a local save directory.", None
            if npu_q4nx and not any(q in q4nx.SOURCE_QUANTS for q in quant_methods):
                return (
                    False,
                    "The AMD NPU (Q4NX) export needs a Q4_0, Q4_1 or Q4_K_M GGUF in the selection.",
                    None,
                )

            if save_directory:
                save_directory = str(resolve_export_write_dir(save_directory))
                # Keep unsloth relative-path internals anchored to the repo cwd.
                abs_save_dir = os.path.abspath(save_directory)
                logger.info(f"Saving GGUF model locally to: {abs_save_dir}")

                ensure_dir(Path(abs_save_dir))

                # On WSL, patch out sudo check before llama.cpp build
                _apply_wsl_sudo_patch()

                # Keep all intermediates under an export-owned root.
                model_tmp_root = tempfile.mkdtemp(prefix = "_tmp_model_", dir = abs_save_dir)
                _own_staging(model_tmp_root)
                model_tmp_path = Path(model_tmp_root)
                _model_tmp = os.path.join(model_tmp_root, "model")
                # Resolve before anything can raise; the cleanup below needs it too.
                imatrix_path = _materialized_imatrix_path(_model_tmp, imatrix_file)
                try:
                    # Pinned to setup.sh's llama.cpp ref so the converter cannot drift past the pinned
                    # llama-quantize gguf API; scoped to the conversion.
                    refusal = _restaged_checkpoint_refusal(self.current_checkpoint)
                    if refusal:
                        return False, refusal, None
                    with _llama_cpp_scripts_pin(), _converter_remote_code(remote_code_approved):
                        result = self.current_model.save_pretrained_gguf(
                            _model_tmp,
                            self.current_tokenizer,
                            quantization_method = quant_method,
                            **imatrix_kw,
                            **local_token_kw,
                        )

                    # Scan only the owned root; exact reported paths cover external outputs.
                    reported = result if isinstance(result, dict) else {}
                    produced = {p for p in model_tmp_path.rglob("*.gguf") if p.is_file()}
                    produced.update(Path(f) for f in _reported_gguf_files(result) or [])
                    produced = {p for p in produced if not _is_imatrix(p, imatrix_path)}
                    modelfiles = {p for p in model_tmp_path.rglob("Modelfile") if p.is_file()}
                    reported_modelfile = reported.get("modelfile_location")
                    if reported_modelfile and Path(reported_modelfile).is_file():
                        modelfiles.add(Path(os.path.abspath(os.fspath(reported_modelfile))))

                    relocated_ggufs = []
                    for src in sorted(produced):
                        if src.is_symlink():
                            raise RuntimeError(
                                f"GGUF conversion produced a symlink, refusing to relocate it: {src}"
                            )
                        dest = os.path.join(abs_save_dir, src.name)
                        if os.path.isdir(dest):
                            # move would nest the file, and the allow-list would match neither.
                            raise RuntimeError(
                                f"Cannot relocate {src.name}: a directory of that name is "
                                f"already in {abs_save_dir}"
                            )
                        shutil.move(str(src), dest)
                        relocated_ggufs.append(dest)
                        # Older exports named the projector `X-mmproj.gguf`: this one replaces it.
                        renamed = re.match(r"mmproj-(.+?)(-\d{5}-of-\d{5})?\.gguf$", src.name)
                        if renamed:
                            old = f"{renamed[1]}-mmproj{renamed[2] or ''}.gguf"
                            with contextlib.suppress(OSError):
                                Path(abs_save_dir, old).unlink()
                        logger.info(f"Relocated GGUF: {src.name} → {abs_save_dir}/")
                    if not relocated_ggufs:
                        raise RuntimeError(
                            "GGUF conversion produced no files: no .gguf outputs for "
                            f"{abs_save_dir}"
                        )
                    exported_ggufs = [str(f) for f in drop_appledouble_metadata(relocated_ggufs)]
                    if not exported_ggufs:
                        # final_ggufs below would pass on an earlier export's .gguf left here.
                        raise RuntimeError(
                            "GGUF conversion produced only AppleDouble metadata companions "
                            f"and no usable .gguf file for {abs_save_dir}"
                        )
                    # Runs the converter again (on an EAGLE-3 drafter folder): same trust decision.
                    with _converter_remote_code(remote_code_approved):
                        drafter_gguf_files = self._package_drafter_gguf(
                            reported.get("save_directory") or _model_tmp,
                            abs_save_dir,
                            exported_ggufs,
                        )
                    exported_ggufs.extend(f for f in drafter_gguf_files if f.endswith(".gguf"))
                    exported_is_vlm = bool(
                        reported.get("is_vlm", getattr(self, "is_vision", False))
                    )
                    # In memory: the temp root goes, and a config.json here reads as a checkpoint.
                    merged_config = (
                        Path(reported.get("save_directory") or _model_tmp) / "config.json"
                    )
                    if merged_config.is_file():
                        exported_config = merged_config.read_bytes()

                    if modelfiles:
                        modelfile = sorted(modelfiles)[0]
                        if modelfile.is_symlink():
                            raise RuntimeError(
                                "GGUF conversion produced a symlinked Modelfile, "
                                f"refusing to relocate it: {modelfile}"
                            )
                        # Optional: a blocked destination publishes from memory, never fails.
                        modelfile_dest = os.path.join(abs_save_dir, "Modelfile")
                        try:
                            if os.path.isdir(modelfile_dest):
                                raise OSError(
                                    f"a directory named Modelfile is already in {abs_save_dir}"
                                )
                            shutil.move(str(modelfile), modelfile_dest)
                            exported_modelfile = True
                            logger.info(f"Relocated Modelfile → {abs_save_dir}/")
                        except OSError as exception:
                            logger.warning(f"Could not relocate the Modelfile: {exception}")
                            try:
                                exported_modelfile_bytes = modelfile.read_bytes()
                            except OSError as read_exception:
                                logger.warning(
                                    f"Could not read the Modelfile to upload it: {read_exception}"
                                )
                finally:
                    # The imatrix is an input, so counting it would retain the merged checkpoint on every such export.
                    unrelocated = []
                    if model_tmp_path.is_dir():
                        unrelocated = sorted(
                            str(p)
                            for p in model_tmp_path.rglob("*.gguf")
                            if not _is_imatrix(p, imatrix_path)
                        )
                    if unrelocated:
                        with contextlib.suppress(ImportError):
                            from core.export.reap import _unregister_staging
                            _unregister_staging(model_tmp_root)
                        logger.error(
                            "Kept GGUF files that could not be relocated: %s",
                            ", ".join(unrelocated),
                        )
                    else:
                        shutil.rmtree(model_tmp_root, ignore_errors = True)

                # iterdir, not glob.glob: glob hides dot-leading names, so an empty model stem .Q4_K_M.gguf reads as none; this list is the success gate
                final_ggufs = sorted(
                    str(p)
                    for p in drop_appledouble_metadata(list(Path(abs_save_dir).iterdir()))
                    if p.is_file() and p.name.lower().endswith(".gguf")
                )
                logger.info(
                    "GGUF export complete. Final files in %s:\n  %s",
                    abs_save_dir,
                    "\n  ".join(os.path.basename(f) for f in final_ggufs) or "(none)",
                )
                if not final_ggufs:
                    # Reporting success over an empty directory is what hid #7897.
                    return (
                        False,
                        f"GGUF conversion reported success but wrote no .gguf file to "
                        f"{abs_save_dir}. Check the export log for the path the "
                        f"converter actually used, then upgrade with "
                        f"`pip install --upgrade unsloth unsloth_zoo` and retry.",
                        None,
                    )

                # Only write metadata once an artifact is actually present.
                self._write_export_metadata(abs_save_dir)
                output_path = str(Path(abs_save_dir).resolve())
                # Before the upload below, which allow-lists each file's report when there is one.
                # The model's own GGUFs only: an EAGLE-3 drafter is converted separately, not pruned.
                drafter_names = {os.path.basename(f) for f in drafter_gguf_files}
                gguf_reports = self._sync_gguf_reap_reports(
                    output_path,
                    [f for f in exported_ggufs if os.path.basename(f) not in drafter_names],
                )

                if npu_q4nx:
                    sources = q4nx.source_ggufs(exported_ggufs, quant_methods)
                    try:
                        if not sources:
                            raise RuntimeError("no Q4_0, Q4_1 or Q4_K_M GGUF was written")
                        # Q4_0 fits some models and Q4_1 others: a refused source falls to the next.
                        for index, source in enumerate(sources):
                            try:
                                with q4nx.staged_output(Path(abs_save_dir) / "npu-q4nx") as staging:
                                    q4nx.convert_gguf_to_q4nx(
                                        source,
                                        staging,
                                        json.loads(exported_config) if exported_config else None,
                                    )
                                    self._write_q4nx_companions(staging, exported_config)
                                    # The NPU folder is deployed on its own, so it carries its own report.
                                    self._sync_reap_report(staging)
                                break
                            except q4nx.SourceMismatch:
                                if index == len(sources) - 1:
                                    raise
                    except Exception as exception:
                        logger.error(f"Q4NX conversion failed: {exception}")
                        return (
                            False,
                            f"GGUF files were saved to {output_path}, but the AMD NPU (Q4NX) "
                            f"conversion failed: {exception}",
                            output_path,
                        )

            if push_to_hub:
                hf_token = _hub_push_token(hf_token)
                if not repo_id or not hf_token:
                    return (
                        False,
                        "Repository ID and Hugging Face token required for Hub upload",
                        None,
                    )

                logger.info(f"Pushing GGUF model to Hub: {repo_id}")

                if output_path and Path(output_path).is_dir():
                    # These are already built; push_to_hub_gguf would convert the model again.
                    hf_api = HfApi(token = hf_token)
                    repo_url = hf_api.create_repo(repo_id, private = private, exist_ok = True)
                    repo_id = getattr(repo_url, "repo_id", repo_id)
                    if private:
                        _ensure_hub_repo_private(hf_api, repo_id)
                    # Allow-list, not the folder; glob.escape keeps "model[v2].gguf" a literal.
                    hf_api.upload_folder(
                        folder_path = output_path,
                        repo_id = repo_id,
                        repo_type = "model",
                        allow_patterns = [
                            *(glob.escape(os.path.basename(f)) for f in exported_ggufs),
                            *(["Modelfile"] if exported_modelfile else []),
                            *(["drafter.json"] if drafter_gguf_files else []),
                            *(
                                glob.escape(name)
                                for name in gguf_reports
                                if (Path(output_path) / name).is_file()
                            ),
                        ],
                        # A report an earlier pruned export pushed for these same files.
                        delete_patterns = [glob.escape(name) for name in gguf_reports] or None,
                    )
                    if exported_config is not None:
                        hf_api.upload_file(
                            path_or_fileobj = exported_config,
                            path_in_repo = "config.json",
                            repo_id = repo_id,
                            repo_type = "model",
                            commit_message = "Unsloth config.json",
                        )
                    if exported_modelfile_bytes is not None:
                        hf_api.upload_file(
                            path_or_fileobj = exported_modelfile_bytes,
                            path_in_repo = "Modelfile",
                            repo_id = repo_id,
                            repo_type = "model",
                            commit_message = "Unsloth Ollama Modelfile",
                        )
                    # Last (advertises the files), best-effort: RepoCard hardcodes huggingface.co.
                    try:
                        if not hf_api.file_exists(repo_id, "README.md", repo_type = "model"):
                            ModelCard(
                                GGUF_MODEL_CARD.format(
                                    name = repo_id.split("/")[-1],
                                    repo_id = repo_id,
                                    vlm_tag = "\n- vision-language-model" if exported_is_vlm else "",
                                    files = "\n".join(
                                        f"- `{os.path.basename(f)}`" for f in exported_ggufs
                                    ),
                                )
                            ).push_to_hub(
                                repo_id, token = hf_token, commit_message = "Unsloth Model Card"
                            )
                    except Exception as exception:
                        logger.warning(f"Could not publish the model card: {exception}")
                else:
                    refusal = _restaged_checkpoint_refusal(self.current_checkpoint)
                    if refusal:
                        return False, refusal, None
                    # Converts as well as pushes, so it needs the same scoped pin.
                    with _llama_cpp_scripts_pin(), _converter_remote_code(remote_code_approved):
                        self.current_model.push_to_hub_gguf(
                            repo_id,
                            self.current_tokenizer,
                            quantization_method = quant_method,
                            token = hf_token,
                            private = private,
                            **imatrix_kw,
                        )
                logger.info(f"GGUF model pushed successfully to {repo_id}")

            return (
                True,
                f"GGUF model exported successfully ({', '.join(quant_methods)})",
                output_path,
            )

        except Exception as e:
            logger.error(f"Error exporting GGUF model: {e}")
            import traceback

            logger.error(traceback.format_exc())
            if output_path:
                # Only the Hub leg can raise once output_path is set, so the files are on disk.
                return (
                    False,
                    f"GGUF files were saved to {output_path}, but the Hub upload failed: {e}",
                    output_path,
                )
            return False, f"GGUF export failed: {str(e)}", None

    def _attach_full_checkpoint_mtp_head(self, checkpoint_path: str) -> None:
        """A full fine-tune keeps its trained MTP head only inside its shards, which transformers
        drops on load: attach it so every export writes it back."""
        try:
            from core.export.drafter_export import training_manifest

            token = getattr(self, "_checkpoint_token", None)
            manifest = training_manifest(
                checkpoint_path,
                token,
                revision = self._loaded_commit(),
                local_files_only = getattr(self, "_checkpoint_local_files_only", False),
            )
            if not manifest or manifest.get("strategy") != "mtp":
                return
            source = checkpoint_path
            if not os.path.isdir(source):
                source = self._loaded_hub_snapshot(checkpoint_path, token)
                if source is None:
                    logger.warning(
                        f"Could not find the cached files of {checkpoint_path} to attach its trained MTP head"
                    )
                    return
            if os.path.isfile(os.path.join(source, "adapter_config.json")):
                return
            from unsloth import FastModel

            FastModel.get_mtp_head(self.current_model, source = source)
            logger.info(f"Attached the trained MTP head from {checkpoint_path}")
        except Exception as exception:
            logger.warning(f"Could not attach the trained MTP head: {exception}")

    def _loaded_commit(self) -> Optional[str]:
        """The Hub commit current_checkpoint was loaded at; None for a local folder, or a Hub adapter
        whose commit is unknown (no pin beats the base's commit)."""
        if getattr(self, "is_peft", False):
            recorded = getattr(self, "_adapter_commit", None)
            if recorded and recorded[0] == getattr(self, "current_checkpoint", None):
                return recorded[1]
            return None
        return getattr(getattr(self.current_model, "config", None), "_commit_hash", None)

    def _loaded_manifest_kwargs(self) -> dict:
        """The load's commit and offline decision for a Hub id's drafter manifest read."""
        kwargs = {}
        revision = self._loaded_commit()
        if revision:
            kwargs["revision"] = revision
        if getattr(self, "_checkpoint_local_files_only", False):
            kwargs["local_files_only"] = True
        return kwargs

    def _loaded_hub_snapshot(self, repo_id: str, token) -> Optional[str]:
        """The local snapshot folder of a Hub checkpoint the current model was loaded from."""
        revision = self._loaded_commit()
        try:
            from huggingface_hub import hf_hub_download

            # Not snapshot_download: offline it refuses a snapshot lacking files the load never needed.
            config = hf_hub_download(
                repo_id, "config.json", revision = revision, token = token, local_files_only = True
            )
        except Exception:
            return None
        path = os.path.dirname(config)
        return path if os.path.isdir(path) else None

    def _package_drafter_merged(
        self,
        final_dir: str,
        repo_id: Optional[str],
        allow_mtp: bool = True,
    ) -> None:
        """Ship the drafter trained with this fine-tune next to a merged export (best-effort: the
        merged model is valid without it)."""
        try:
            from core.export.drafter_export import package_merged
            info = package_merged(
                self.current_checkpoint,
                final_dir,
                verifier = repo_id,
                allow_mtp = allow_mtp,
                token = self._checkpoint_token,
                **self._loaded_manifest_kwargs(),
            )
            if info:
                logger.info(f"Packaged the trained {info['strategy']} drafter into {final_dir}")
        except Exception as exception:
            logger.warning(f"Could not package the trained drafter: {exception}")

    def _package_drafter_lora(
        self,
        adapter_dir: str,
        head_saved: Optional[bool] = None,
    ) -> bool:
        try:
            from core.export.drafter_export import package_lora
            return (
                package_lora(
                    self.current_checkpoint,
                    adapter_dir,
                    head_saved,
                    token = self._checkpoint_token,
                    **self._loaded_manifest_kwargs(),
                )
                is not None
            )
        except Exception as exception:
            logger.warning(f"Could not carry the drafter manifest with the adapter: {exception}")
            return False

    def _push_drafter_lora_manifest(self, hf_api, repo_id: str) -> None:
        """push_to_hub uploads the head beside the adapter but not Studio's manifest."""
        try:
            from unsloth.save import _attached_mtp_head
            from core.export.drafter_export import DRAFTER_MANIFEST
            with tempfile.TemporaryDirectory() as tmp:
                head = _attached_mtp_head(self.current_model) is not None
                if self._package_drafter_lora(tmp, head_saved = head):
                    hf_api.upload_file(
                        path_or_fileobj = os.path.join(tmp, DRAFTER_MANIFEST),
                        path_in_repo = DRAFTER_MANIFEST,
                        repo_id = repo_id,
                        repo_type = "model",
                    )
        except Exception as exception:
            logger.warning(f"Could not upload the drafter manifest with the adapter: {exception}")

    def _package_drafter_gguf(self, merged_dir: str, gguf_dir: str, ggufs: List[str]) -> List[str]:
        try:
            from core.export.drafter_export import package_gguf

            info, files = package_gguf(
                self.current_checkpoint,
                merged_dir,
                gguf_dir,
                ggufs,
                token = self._checkpoint_token,
                **self._loaded_manifest_kwargs(),
            )
            if info:
                logger.info(f"Packaged the trained {info['strategy']} drafter with the GGUF export")
            return files
        except Exception as exception:
            logger.warning(
                f"Could not package the trained drafter with the GGUF export: {exception}"
            )
            return []

    def _write_q4nx_companions(self, q4nx_dir: Path, config: Optional[bytes]) -> None:
        """The tokenizer files FastFlowLM loads next to model.q4nx (see q4nx.CONFIG_FILES)."""
        with tempfile.TemporaryDirectory(prefix = "_tmp_tokenizer_", dir = q4nx_dir) as scratch:
            self.current_tokenizer.save_pretrained(scratch)
            for name in q4nx.TOKENIZER_FILES:
                # The converter rebuilds tokenizer.json from the GGUF; the HF one is what FLM ships.
                if (Path(scratch) / name).is_file():
                    shutil.copyfile(Path(scratch) / name, q4nx_dir / name)
        # generation_config holds stop ids config.json lacks (Phi-4-mini's <|end|>, 200020).
        generation = getattr(self.current_model, "generation_config", None)
        q4nx.write_flm_tokenizer_config(
            q4nx_dir,
            json.loads(config) if config else None,
            {"eos_token_id": getattr(generation, "eos_token_id", None)},
        )

    def _save_mlx_adapter(
        self,
        destination: str,
        resolved_format: str,
        gguf_outtype: Optional[str] = None,
        hf_token: HfTokenArg = None,
    ) -> None:
        """Save the loaded MLX adapter as mlx or peft, plus a GGUF LoRA when gguf_outtype is set."""
        if resolved_format == "mlx":
            self.current_model.save_lora_adapters(destination)
            self.current_tokenizer.save_pretrained(destination)
            return
        saver = getattr(self.current_model, "save_lora_adapters", None)
        if not _supports_kwarg(saver, "adapter_format"):
            raise RuntimeError(_ZOO_UPGRADE_MESSAGE)
        # The zoo converter refuses an existing path; stage fresh so a repeat export overwrites.
        parent = Path(destination).parent
        ensure_dir(parent)
        with tempfile.TemporaryDirectory(prefix = _STAGING_PREFIX, dir = parent) as tmp_dir:
            staged = os.path.join(tmp_dir, "adapter")
            saver(staged, adapter_format = "peft")
            self.current_tokenizer.save_pretrained(staged)
            if gguf_outtype:
                self._convert_peft_dir_to_gguf(staged, gguf_outtype, hf_token)
            ensure_dir(Path(destination))
            for name in os.listdir(staged):
                src, dst = os.path.join(staged, name), os.path.join(destination, name)
                if os.path.isdir(src):
                    shutil.copytree(src, dst, dirs_exist_ok = True)
                else:
                    os.replace(src, dst)

    def _convert_peft_dir_to_gguf(
        self, save_directory: str, outtype: str, hf_token: HfTokenArg
    ) -> None:
        """Convert a PEFT adapter with llama.cpp's convert_lora_to_gguf.py, as the CUDA path does."""
        import importlib.util
        import subprocess
        import sys as _sys

        with open(os.path.join(save_directory, "adapter_config.json"), "r", encoding = "utf-8") as f:
            peft_cfg = json.load(f)
        rejects = []
        if peft_cfg.get("alpha_pattern"):
            rejects.append("per-module alpha values (GGUF LoRA stores one global alpha)")
        if peft_cfg.get("use_rslora") and peft_cfg.get("rank_pattern"):
            rejects.append("rsLoRA with per-module ranks (bakes to per-module alphas)")
        if peft_cfg.get("use_dora"):
            rejects.append("DoRA magnitudes (no GGUF LoRA representation)")
        if peft_cfg.get("modules_to_save") or getattr(
            self.current_model, "_unsloth_full_state_modules", None
        ):
            rejects.append("full-module state (modules_to_save or replaced embeddings)")
        if peft_cfg.get("target_parameters"):
            rejects.append("expert-parameter adapters (llama.cpp has no expert handling)")
        if rejects:
            raise RuntimeError(
                "This adapter cannot be exported as a GGUF LoRA: "
                + "; ".join(rejects)
                + ". Export the PEFT safetensors adapter instead."
            )

        if importlib.util.find_spec("torch") is None:
            raise RuntimeError(
                "GGUF adapter export needs the 'torch' Python package for "
                "llama.cpp's converter; install it and retry."
            )

        from unsloth_zoo import llama_cpp as _zoo_llama_cpp
        from utils import llama_cpp_source

        default_dir = os.path.normpath(_zoo_llama_cpp.LLAMA_CPP_DEFAULT_DIR)
        source_dir = os.path.join(os.path.dirname(default_dir), "llama.cpp-source")
        base_source_dir = source_dir
        # A user-set scripts dir is authoritative and is checked before any network revision lookup.
        pinned_dir = os.environ.get("UNSLOTH_LLAMA_CPP_SCRIPTS_DIR", "").strip()
        if pinned_dir:
            converter = os.path.join(os.path.expanduser(pinned_dir), "convert_lora_to_gguf.py")
            if not os.path.exists(converter):
                raise RuntimeError(
                    f"UNSLOTH_LLAMA_CPP_SCRIPTS_DIR={pinned_dir} has no convert_lora_to_gguf.py; point it "
                    "at a full llama.cpp checkout or unset it."
                )
        elif os.path.exists(os.path.join(default_dir, "convert_lora_to_gguf.py")):
            converter = os.path.join(default_dir, "convert_lora_to_gguf.py")
        else:
            # The installed binaries' revision (else latest), from its unslothai/llama.cpp release.
            try:
                repo, tag = _zoo_llama_cpp._resolve_converter_revision(default_dir)
            except Exception:
                repo, tag = None, None
            converter = None
            if tag and llama_cpp_source.is_fork_release_tag(repo, tag):
                source_dir = f"{source_dir}-{tag}"
                if os.path.exists(os.path.join(source_dir, "convert_lora_to_gguf.py")):
                    converter = os.path.join(source_dir, "convert_lora_to_gguf.py")
            elif tag and not getattr(_zoo_llama_cpp, "_converter_network_allowed", lambda: True)():
                # Offline only: online, the download path resolves the stable mix release first.
                cached = sorted(
                    glob.glob(f"{glob.escape(source_dir)}-{glob.escape(tag)}-mix-*"),
                    key = os.path.getmtime,
                )
                cached = [
                    d for d in cached if os.path.isfile(os.path.join(d, "convert_lora_to_gguf.py"))
                ]
                if cached:
                    converter = os.path.join(cached[-1], "convert_lora_to_gguf.py")
            # Trees the previous git-clone exporter left: llama.cpp-source-<upstream tag>, or
            # llama.cpp-source when no revision was known.
            legacy = base_source_dir + (f"-{tag.split('-mix-')[0]}" if tag else "")
            if converter is None and os.path.isfile(
                os.path.join(legacy, "convert_lora_to_gguf.py")
            ):
                converter = os.path.join(legacy, "convert_lora_to_gguf.py")
            if converter is None and not tag:
                # No revision known (offline, no marker): the newest tree any exporter left.
                trees = [
                    d
                    for d in glob.glob(f"{glob.escape(base_source_dir)}-*")
                    if os.path.isfile(os.path.join(d, "convert_lora_to_gguf.py"))
                ]
                if trees:
                    converter = os.path.join(
                        max(trees, key = os.path.getmtime), "convert_lora_to_gguf.py"
                    )
        if converter is None:
            if not getattr(_zoo_llama_cpp, "_converter_network_allowed", lambda: True)():
                raise RuntimeError(
                    "GGUF adapter export needs llama.cpp's convert_lora_to_gguf.py, which is not "
                    "installed, and offline mode forbids downloading it; extract the "
                    f"{llama_cpp_source.FORK_REPO} release's llama.cpp-source-<tag>.tar.gz into "
                    f"{source_dir}."
                )
            if not getattr(_zoo_llama_cpp, "_auto_install_enabled", lambda: True)():
                raise RuntimeError(
                    "GGUF adapter export needs llama.cpp's converter sources and automatic "
                    "installation was declined (UNSLOTH_AUTO_INSTALL=0); extract the "
                    f"{llama_cpp_source.FORK_REPO} release's llama.cpp-source-<tag>.tar.gz into "
                    f"{source_dir}."
                )
            # Not install_llama_cpp: it probes apt-get even when only fetching sources, which fails on macOS.
            try:
                fetched = llama_cpp_source.download_converter_source(
                    repo, tag, Path(source_dir).parent
                )
            except Exception as exc:
                raise RuntimeError(
                    "Could not download llama.cpp's converter sources from the "
                    f"{llama_cpp_source.FORK_REPO} release: {exc}"
                ) from exc
            converter = os.path.join(str(fetched), "convert_lora_to_gguf.py")
            if not os.path.exists(converter):
                raise RuntimeError(f"convert_lora_to_gguf.py is missing from {fetched}.")
        base_model_id = peft_cfg.get("base_model_name_or_path") or getattr(
            self.current_model, "_hf_repo", None
        )
        if not base_model_id:
            raise RuntimeError(
                "Could not determine the adapter's base model for GGUF "
                "conversion (no base_model_name_or_path)."
            )
        # The snapshot the model was loaded from carries the adapter's pinned base revision.
        loaded_base = next(
            (
                str(p)
                for p in (
                    getattr(self.current_model, "_config_src_path", None),
                    getattr(self.current_model, "_src_path", None),
                    base_model_id,
                )
                if isinstance(p, (str, os.PathLike))
                and os.path.isfile(os.path.join(str(p), "config.json"))
            ),
            None,
        )
        converter = _newer_lora_converter(_zoo_llama_cpp, converter, loaded_base)
        if importlib.util.find_spec("gguf") is None and not os.path.isdir(
            os.path.join(os.path.dirname(converter), "gguf-py")
        ):
            raise RuntimeError(
                "GGUF adapter export needs the 'gguf' Python package (or a "
                "full llama.cpp checkout with gguf-py); install it and retry."
            )

        # transformers 5 renames Granite hybrid layer_types; unpatched, q_proj / k_proj are written unpermuted.
        patch_granite = getattr(_zoo_llama_cpp, "_patch_granite_layer_types", None)
        if patch_granite is not None:
            patch_granite(os.path.dirname(converter))

        model_name = str(base_model_id).replace("\\", "/").rstrip("/").split("/")[-1] or "model"
        out_gguf = os.path.join(save_directory, f"{model_name}-lora-{outtype}.gguf")
        cmd = [
            _sys.executable,
            converter,
            save_directory,
            "--outfile",
            out_gguf,
            "--outtype",
            outtype,
        ]
        if loaded_base:
            cmd += ["--base", loaded_base]
        else:
            cmd += ["--base-model-id", str(base_model_id)]
        if getattr(self, "trust_remote_code", False):
            cmd.append("--trust-remote-code")
        env = os.environ.copy()
        apply_token_to_child_env(env, normalize_token(hf_token))
        logger.info(f"Converting adapter at '{save_directory}' to GGUF -> '{out_gguf}'")
        result = subprocess.run(
            cmd,
            env = env,
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"LoRA -> GGUF conversion failed (exit {result.returncode}): "
                + (result.stderr or result.stdout or "").strip()[-2000:]
            )
        if not os.path.isfile(out_gguf):
            raise RuntimeError(
                f"LoRA GGUF conversion reported success but wrote no .gguf file to {out_gguf}. "
                "Check the export log for the path the converter actually used."
            )

    def export_lora_adapter(
        self,
        save_directory: str,
        push_to_hub: bool = False,
        repo_id: Optional[str] = None,
        hf_token: HfTokenArg = None,
        private: bool = False,
        gguf: bool = False,
        gguf_outtype: str = "q8_0",
        adapter_format: Optional[str] = None,
    ) -> Tuple[bool, str, Optional[str]]:
        """Adapter only, not merged; adapter_format is mlx or peft (omitted = platform native); gguf writes a LoRA GGUF (q8_0/f16/bf16/f32)"""
        if self.decision is not None:
            return self._decision_only_gguf()
        if not _export_runtime_available():
            return False, _export_runtime_message(), None
        if not self.current_model or not self.current_tokenizer:
            return False, "No model loaded. Please select a checkpoint first.", None
        refusal = self._diffusion_refusal("gguf") if gguf else None
        if refusal:
            return False, refusal, None

        if getattr(self, "_reap_merged_peft", False):
            return (
                False,
                "The LoRA adapters were merged into the model for a REAP export. Load the "
                "checkpoint again to export the adapter.",
                None,
            )
        if not self.is_peft:
            return False, "This is not a PEFT model. No adapter to export.", None

        resolved_format, format_error = _resolve_adapter_format(adapter_format)
        if format_error:
            return False, format_error, None

        _GGUF_LORA_OUTTYPES = ("q8_0", "f16", "bf16", "f32")
        if gguf:
            if adapter_format == "mlx":
                return (
                    False,
                    "GGUF LoRA files are built from a PEFT-format adapter; "
                    "omit adapter_format or use 'peft' with gguf=True.",
                    None,
                )
            resolved_format = "peft"
            # convert_lora_to_gguf.py ignores DoRA's lora_magnitude_vector, silently dropping it.
            _peft_config = getattr(self.current_model, "peft_config", {}).get("default")
            if getattr(_peft_config, "use_dora", False):
                return (
                    False,
                    "GGUF LoRA export is not supported for DoRA adapters: the GGUF LoRA "
                    "format has no way to represent DoRA's magnitude vectors, so the "
                    "exported file would silently lose the DoRA behavior. Use the "
                    "safetensors adapter instead, or merge to a full GGUF model.",
                    None,
                )
            outtype = str(gguf_outtype).lower()
            if outtype not in _GGUF_LORA_OUTTYPES:
                return (
                    False,
                    f"Invalid GGUF LoRA outtype '{gguf_outtype}'. "
                    f"Choose one of {', '.join(_GGUF_LORA_OUTTYPES)}.",
                    None,
                )
            if _IS_MLX:
                if not _supports_kwarg(
                    getattr(self.current_model, "save_lora_adapters", None), "adapter_format"
                ):
                    return False, _ZOO_UPGRADE_MESSAGE, None
            else:
                # getattr so an older build without save_pretrained_gguf returns a clean message instead of a generic 500.
                _save_gguf_fn = getattr(self.current_model, "save_pretrained_gguf", None)
                if _save_gguf_fn is None or not _supports_kwarg(_save_gguf_fn, "save_method"):
                    return (
                        False,
                        "This Unsloth build does not support GGUF LoRA adapter export. "
                        "Upgrade unsloth and unsloth_zoo, or export the safetensors adapter.",
                        None,
                    )

        gguf_staging = contextlib.ExitStack()
        staged_gguf_dir = None

        def save_lora_gguf(directory):
            nonlocal staged_gguf_dir
            reused_writes = None if _dir_is_fresh(directory) else _ReusedFolderWrites(directory)
            written = None
            # Untracked folder: skip the wasted in-place conversion.
            if reused_writes is None or reused_writes.tracked:
                if _IS_MLX:
                    self._save_mlx_adapter(
                        directory, "peft", gguf_outtype = outtype, hf_token = hf_token
                    )
                else:
                    self.current_model.save_pretrained_gguf(
                        directory,
                        self.current_tokenizer,
                        save_method = "lora",
                        quantization_method = outtype,
                        # False keeps a denied caller off get_token().
                        token = normalize_token(hf_token),
                    )
                written = reused_writes.written() if reused_writes else None
            if reused_writes and written is None:
                tmp_dir = gguf_staging.enter_context(_staging_dir(Path(directory).parent))
                staged = os.path.join(tmp_dir, Path(directory).name)
                ensure_dir(Path(staged))
                ggufs = save_lora_gguf(staged)
                _write_replacing_links(staged, directory)
                staged_gguf_dir = staged
                return [os.path.join(directory, os.path.basename(f)) for f in ggufs]
            final_ggufs = sorted(
                str(p)
                for p in drop_appledouble_metadata(list(Path(directory).iterdir()))
                if p.is_file()
                and p.name.lower().endswith(".gguf")
                and (written is None or p.name in written)
            )
            if not final_ggufs:
                raise RuntimeError(
                    f"LoRA GGUF conversion reported success but wrote no .gguf file to "
                    f"{directory}. Check the export log for the path the converter actually "
                    "used, then upgrade with `pip install --upgrade unsloth unsloth_zoo` and retry."
                )
            return final_ggufs

        def save_peft_adapter(directory, local = False):
            self.current_model.save_pretrained(directory)
            fields = dict(precision)
            gguf_base = getattr(self, "_gguf_base", None)
            if local and gguf_base:
                # Reopening the export must reload its base the packed way; never pushed (a local path).
                fields["unsloth_gguf_file"] = gguf_base
            if fields:
                _stamp_training_precision(directory, fields)
            if precision:
                from core.training.low_precision import copy_base_precision_note
                copy_base_precision_note(self.current_checkpoint, directory)
            self.current_tokenizer.save_pretrained(directory)
            self._package_drafter_lora(directory)

        output_path: Optional[str] = None
        save_dir_was_empty = False
        try:
            precision = (
                _training_precision(self.current_checkpoint, self._loaded_commit())
                if not (gguf or _IS_MLX)
                else {}
            )
            if save_directory:
                save_directory = str(resolve_export_write_dir(save_directory))
                logger.info(f"Saving LoRA adapter locally to: {save_directory}")
                save_dir_was_empty = _dir_is_fresh(save_directory)
                # One folder, one format (recursive: peft nests named adapters).
                if _IS_MLX and Path(save_directory).is_dir():
                    other = _other_adapter_weight_names(resolved_format)
                    if any(
                        name in other for _, _, names in os.walk(save_directory) for name in names
                    ):
                        return (
                            False,
                            f"'{save_directory}' already holds the other format's adapter "
                            "weights; refusing to mix MLX- and PEFT-format files in one "
                            "directory. Use a different directory or remove the old adapter first.",
                            None,
                        )
                ensure_dir(Path(save_directory))

                if gguf:
                    _apply_wsl_sudo_patch()
                    final_ggufs = save_lora_gguf(save_directory)
                    gguf_base = getattr(self, "_gguf_base", None)
                    if gguf_base:
                        from utils.models.gguf_training import record_exported_gguf_lora
                        final_ggufs = record_exported_gguf_lora(
                            save_directory, final_ggufs, gguf_base, outtype
                        )
                    logger.info(
                        "LoRA GGUF export complete. Files in %s:\n  %s",
                        save_directory,
                        "\n  ".join(os.path.basename(f) for f in final_ggufs) or "(none)",
                    )
                elif _IS_MLX:
                    self._save_mlx_adapter(save_directory, resolved_format)
                else:
                    save_peft_adapter(save_directory, local = True)
                self._write_export_metadata(save_directory)
                logger.info(f"Adapter saved successfully to {save_directory}")
                output_path = str(Path(save_directory).resolve())

            if push_to_hub:
                hf_token = _hub_push_token(hf_token)
                if not repo_id or not hf_token:
                    return (
                        False,
                        "Repository ID and Hugging Face token required for Hub upload",
                        None,
                    )

                logger.info(f"Pushing LoRA adapter to Hub: {repo_id}")

                # Needs a local save_directory so the conversion is not re-run.
                if gguf and not (output_path and Path(output_path).is_dir()):
                    return (
                        False,
                        "GGUF LoRA Hub upload requires a local save directory; set one and retry.",
                        None,
                    )

                hf_api = HfApi(token = hf_token)

                if gguf:
                    with contextlib.ExitStack() as stack:
                        upload_dir = staged_gguf_dir or output_path
                        if not save_dir_was_empty and staged_gguf_dir is None:
                            # A reused folder can hold leftovers, so upload a clean second save.
                            upload_dir = os.path.join(
                                stack.enter_context(_staging_dir(Path(output_path).parent)),
                                Path(output_path).name,
                            )
                            save_lora_gguf(upload_dir)
                        repo_id = _open_hub_repo(hf_api, repo_id, private)
                        hf_api.upload_folder(
                            folder_path = upload_dir,
                            repo_id = repo_id,
                            repo_type = "model",
                            ignore_patterns = _hub_upload_ignore_patterns(
                                hf_api, repo_id, upload_dir
                            ),
                        )
                elif _IS_MLX:
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        # Serialise first so a failed write does not leave an empty repo behind.
                        self._save_mlx_adapter(tmp_dir, resolved_format)
                        repo_id = _open_hub_repo(hf_api, repo_id, private)
                        hf_api.upload_folder(
                            folder_path = tmp_dir,
                            repo_id = repo_id,
                            repo_type = "model",
                        )
                elif precision:
                    with tempfile.TemporaryDirectory() as upload_dir:
                        save_peft_adapter(upload_dir)
                        repo_id = _open_hub_repo(hf_api, repo_id, private)
                        _publish_unsloth_model_card(hf_api, repo_id, self.current_model, hf_token)
                        hf_api.upload_folder(
                            folder_path = upload_dir,
                            repo_id = repo_id,
                            repo_type = "model",
                            ignore_patterns = [*_HUB_UPLOAD_IGNORE, "README.md"],
                        )
                else:
                    # Create the repo here: another client could create it public first, and private cannot fix that.
                    repo_id = _open_hub_repo(hf_api, repo_id, private)
                    _publish_unsloth_model_card(hf_api, repo_id, self.current_model, hf_token)
                    self.current_model.push_to_hub(repo_id, token = hf_token, private = private)
                    self.current_tokenizer.push_to_hub(repo_id, token = hf_token, private = private)
                    self._push_drafter_lora_manifest(hf_api, repo_id)
                logger.info(f"Adapter pushed successfully to {repo_id}")

            return True, "LoRA adapter exported successfully", output_path

        except Exception as e:
            logger.error(f"Error exporting LoRA adapter: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False, f"Adapter export failed: {str(e)}", None
        finally:
            gguf_staging.close()


_export_backend = None


def get_export_backend() -> ExportBackend:
    global _export_backend
    if _export_backend is None:
        _export_backend = ExportBackend()
    return _export_backend
