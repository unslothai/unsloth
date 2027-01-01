# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import asyncio
import functools
import json
import hashlib
import os
import re
import secrets
import socket
import subprocess

from utils.subprocess_compat import windows_hidden_subprocess_kwargs
import sys
import threading
import time
from collections import deque
from contextlib import aclosing
from pathlib import Path

import httpx

from utils.debug_log_sources import MANAGED_ENGINE_LOG_FAMILIES
from utils.hardware.hardware import resolve_requested_gpu_ids
from utils.rocm_blas_env import strip_torch_blas_env

from . import usage_cap
from .engine_install import (
    ENGINE_NAMES,
    built_for_this_gpu,
    driver_library_path,
    engine_lease,
    installed,
    profile,
    profile_digest,
    rocm_loads_quantization,
    stale,
    support_reason,
)
from .engine_specs import SERVER_ENGINES, STACK_ENGINES, Launch, model_format
from .chat_template_helpers import (
    INLINE_THOUGHT_PAIRS,
    THOUGHT_PROBE_TOOL,
    compile_runtime_chat_template,
    drops_thinking_after_tool_result,
)
from .managed_engine_log import ManagedEngineLog
from .engine_adapters import (
    ADAPTERS,
    gpu_memory_fraction,
    metal_memory_rows,
    memory_reserve_mib,
    RESERVE_SHARE,
    launch_arguments,
    reasoning_parser_for_template,
    tool_parser_for_template,
)


def _offline(env) -> bool:
    return any(
        str(env.get(key, "")).strip().lower() in {"1", "true", "yes", "on"}
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )


def _mig_rows(gpu_ids: list[int]):
    """R570+ MIG rows for these ids, or None (untranslatable: keep the physical-id behaviour)."""
    try:
        from utils.hardware import mig

        from .engine_install import gpu_platform

        if gpu_platform() == "rocm":
            return None
        rows = mig.rows_for(gpu_ids)
        if rows is None or mig.mask_for(gpu_ids) is None:
            return None
        return rows
    except Exception:
        return None


_CA_BUNDLE_VARIABLES = ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE")


def _point_tls_at_studio_ca_bundle(child_env: dict[str, str]) -> None:
    """The engines' hash-pinned venvs keep an old certifi that still trusts revoked roots."""
    if any(child_env.get(name) for name in _CA_BUNDLE_VARIABLES):
        return
    try:
        import certifi
        bundle = certifi.where()
    except Exception:
        return
    if os.path.isfile(bundle):
        child_env["SSL_CERT_FILE"] = bundle
        child_env["REQUESTS_CA_BUNDLE"] = bundle


def _apply_cuda_environment(env: dict[str, str], info: dict, separator: str) -> None:
    """vLLM 0.30 without flashinfer-cubin needs nvcc on PATH for FlashInfer."""
    from .engine_install import cuda_environment

    cuda = cuda_environment(info)
    env.update(cuda)
    if cuda.get("CUDA_HOME"):
        env["PATH"] = cuda["CUDA_HOME"] + "/bin" + separator + env["PATH"]


def _child_cuda_mask(gpu_ids: list[int]) -> str:
    """Instance UUIDs on an R570+ MIG host (numeric ids would name the whole host), else the numeric mask."""
    try:
        from utils.hardware import mig
        pinned = mig.mask_for(gpu_ids)
    except Exception:
        pinned = None
    return pinned or ",".join(str(i) for i in gpu_ids)


def _mig_cards() -> set[int] | None:
    """Cards ``nvidia-smi -L`` lists with MIG partitions; None when the listing failed."""
    try:
        from utils.hardware import nvidia
        return nvidia.get_mig_gpu_indices_or_none()
    except Exception:
        return None


def _windows_amd_adapter_names() -> list[str] | None:
    if sys.platform != "win32":
        return None
    script = (
        "$ErrorActionPreference='Stop';"
        "(Get-CimInstance Win32_VideoController"
        " | Where-Object { $_.PNPDeviceID -match 'VEN_1002&DEV_' }"
        ' | Select-Object -ExpandProperty Name) -join "`n"'
    )
    try:
        done = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 10,
            **windows_hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    return [line.strip() for line in done.stdout.splitlines() if line.strip()]


def _windows_amd_selection() -> tuple[dict[int, bool] | None, int | None]:
    """Matching rows for multi-card picks, or the HIP id of a sole renumbered discrete card."""
    names = _windows_amd_adapter_names()
    if not names or len(names) < 2:
        return None, None
    from utils.hardware import hardware

    def key(name):
        return hardware._normalize_adapter_name(str(name or ""))

    try:
        devices = hardware.get_backend_visible_gpu_info().get("devices") or []
        rows = [key(name) for name in names]
        hip = {int(d["index"]): key(d.get("name")) for d in devices}
        discrete = {
            int(d["index"])
            for d in devices
            if not d.get("unified_memory") and not d.get("shared_memory")
        }
    except Exception:
        return None, None
    usable = {i for i, name in hip.items() if not 0 <= i < len(rows) or rows[i] == name}
    if usable & discrete and len(usable) < len(devices):
        return {i: i in discrete for i in usable}, None
    if len(discrete) == 1 and not hardware._rocm_visibility_mask_active():
        gpu = next(iter(discrete))
        if gpu not in usable and hip[gpu] and rows.count(hip[gpu]) == 1:
            return None, gpu
    return None, None


def _card_numbers(name: str, platform: str, gpu_ids: list[int]) -> list[int]:
    """Studio's GPU ids as the card numbers an engine that masks itself puts in its own mask."""
    from utils.hardware import hardware

    if platform == "rocm":
        # The engine's HIP_VISIBLE_DEVICES counts cards after an inherited ROCR_VISIBLE_DEVICES.
        relative = hardware._rocr_relative_visibility(",".join(str(i) for i in gpu_ids))
        return [int(i) for i in relative.split(",")] if relative else list(gpu_ids)
    # On a MIG host Studio's ids are CUDA devices: only the per-device map names the card.
    rows = _mig_rows(gpu_ids)
    if rows is not None:
        if any(row.get("mig") for row in rows):
            raise ValueError(f"{name} runs only on whole GPUs, not MIG instances. Choose Default.")
        return [int(row["physical_index"]) for row in rows]
    if _mig_cards() != set():
        raise ValueError(
            "Unsloth could not confirm which whole GPU this is (MIG partitions, or nvidia-smi -L "
            f"failed), so {name} cannot start on it. Try again, or choose Default."
        )
    if hardware._mask_names_cuda_ordinals(hardware._get_parent_visible_gpu_spec()):
        order = os.environ.get("CUDA_DEVICE_ORDER")
        raise ValueError(
            f"{name} numbers GPUs as nvidia-smi does, but Unsloth's CUDA_VISIBLE_DEVICES "
            f"follows CUDA_DEVICE_ORDER={order}. Set CUDA_DEVICE_ORDER=PCI_BUS_ID."
        )
    hardware.resolve_requested_gpu_ids(gpu_ids)
    return list(gpu_ids)


def validate_load(engine: str, request) -> list[int]:
    """Returns the physical GPU ids to launch on, all inside the GPUs Studio may use."""
    profile(engine)
    gpu_ids = list(request.gpu_ids or [])
    if len(set(gpu_ids)) != len(gpu_ids) or any(gpu_id < 0 for gpu_id in gpu_ids):
        raise ValueError("Select distinct, non-negative GPU indices.")
    if engine == "strata":
        reason = support_reason(engine)
        if reason:
            raise ValueError(reason)
    if profile(engine)["platform"] == "metal":
        # The engine env brings its own MLX, so the one Apple GPU is there even when Studio's MLX is not.
        if gpu_ids not in ([], [0]):
            raise ValueError("Apple Silicon has one GPU. Select GPU 0.")
        gpu_ids = [0]
    else:
        gpu_ids = resolve_requested_gpu_ids(gpu_ids or None)
    if not gpu_ids:
        raise ValueError("Unsloth has no GPU it can assign to this engine.")
    server = SERVER_ENGINES.get(engine)
    if server is not None and server.sets_device_mask and profile(engine)["platform"] == "rocm":
        # Before the support checks below, so they read the card the engine will run on.
        usable, sole = _windows_amd_selection()
        if sole is not None and not request.gpu_ids and sole in gpu_ids:
            gpu_ids = [sole]
        elif not request.gpu_ids:
            picks = gpu_ids
            if usable:
                picks = sorted((i for i in picks if i in usable), key = lambda i: not usable[i])
            if len(picks) > 1:
                gpu_ids = [next((i for i in picks if support_reason(engine, i) is None), picks[0])]
            elif picks:
                gpu_ids = picks
        elif usable and not usable.keys() >= set(gpu_ids):
            refused = next(gpu_id for gpu_id in gpu_ids if gpu_id not in usable)
            raise ValueError(
                f"{server.name} cannot run on GPU {refused} on this PC: Windows lists the AMD "
                f"GPUs in a different order than ROCm, and {server.name} would start on "
                f"another one. Select GPU {', '.join(str(i) for i in sorted(usable))}."
            )
    if not request.gpu_ids and (
        engine not in STACK_ENGINES or getattr(request, "engine_parallelism", "tensor") == "tensor"
    ):
        gpu_ids = gpu_ids[:1]
    from . import wsl_host

    if len(gpu_ids) > 1 and wsl_host.active() and profile(engine)["platform"] == "rocm":
        raise ValueError(
            f"On Windows, {ENGINE_NAMES[engine]} runs on one AMD GPU. Select a single GPU."
        )
    if not wsl_host.active() and profile(engine)["platform"] == "rocm":
        from utils.hardware.hardware import _rocm_visibility_masks_are_stacked

        # HIP renumbers devices under these masks, so the engine's own mask could name another card.
        if os.environ.get("GPU_DEVICE_ORDINAL", "").strip():
            mask = "GPU_DEVICE_ORDINAL set"
        elif _rocm_visibility_masks_are_stacked():
            mask = "both ROCR_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES (or CUDA_VISIBLE_DEVICES) set"
        else:
            mask = None
        if mask:
            raise ValueError(
                f"{ENGINE_NAMES[engine]} cannot select AMD GPUs while Unsloth runs with {mask}. "
                "Use only HIP_VISIBLE_DEVICES or only ROCR_VISIBLE_DEVICES instead."
            )
    mig_rows = _mig_rows(gpu_ids)
    for position, gpu_id in enumerate(gpu_ids):
        checked = int(mig_rows[position]["physical_index"]) if mig_rows else gpu_id
        reason = support_reason(engine, checked)
        if reason:
            raise ValueError(f"GPU {gpu_id}: {reason}")
    if server is not None and server.sets_device_mask:
        # Refused here, before the resident model is unloaded.
        _card_numbers(server.name, profile(engine)["platform"], gpu_ids)
    info = installed(engine)
    if not info:
        raise ValueError(
            f"Install {ENGINE_NAMES[engine]} in Settings > System > Inference engines first."
        )
    if stale(info):
        raise ValueError(
            f"Unsloth's packages changed since {ENGINE_NAMES[engine]} was installed. Repair it in Settings > System > Inference engines."
        )
    if info.get("profile_digest") != profile_digest(engine) and not (
        info.get("restored") and built_for_this_gpu(engine, info)
    ):
        raise ValueError(
            f"Update {ENGINE_NAMES[engine]} in Settings > System > Inference engines first."
        )
    server = SERVER_ENGINES.get(engine)
    is_gguf = bool(request.gguf_variant or request.model_path.lower().endswith(".gguf"))
    if getattr(request, "is_lora", False) or (
        is_gguf and (server is None or "gguf" not in server.formats)
    ):
        raise ValueError(
            "Optional engines require a full model checkpoint. GGUF files and LoRA adapters use Default."
            if server is None
            else f"{server.name} cannot load this kind of model. Choose Default for it."
        )
    if getattr(request, "chat_template_override", None):
        raise ValueError("Optional engines do not yet support template overrides.")
    if server is not None:
        if getattr(request, "engine_precision", "auto") != "auto":
            raise ValueError(f"{server.name} loads a model at its stored precision.")
        return gpu_ids
    from .engine_adapters import _release_at_least

    # Refused here, before the resident model is unloaded.
    precision = getattr(request, "engine_precision", "auto")
    loadable = profile(engine)["precisions"]
    if precision not in loadable:
        names = {"bf16": "BF16", "fp16": "FP16", "int8": "INT8", "fp8": "FP8", "int4": "4-bit"}
        offered = ", ".join(names[p] for p in loadable if p != "auto")
        raise ValueError(
            f"{ENGINE_NAMES[engine]} on this GPU cannot load weights as {names.get(precision, precision)}. "
            f"Choose {offered} or Model default."
        )
    if (
        engine == "sglang"
        and precision in ("int8", "int4")
        and _release_at_least(info.get("version"), "0.5.18")
    ):
        raise ValueError(
            f"SGLang {info.get('version')} cannot convert weights to {precision.upper()} when "
            "loading. Choose FP8 or Model default, or use vLLM."
        )
    return gpu_ids


def _read_model_file(
    config,
    name,
    hf_token = None,
) -> str | None:
    if config.is_local:
        path = Path(config.path) / name
        return path.read_text(encoding = "utf-8") if path.is_file() else None
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        return Path(hf_hub_download(config.identifier, name, token = hf_token)).read_text(
            encoding = "utf-8"
        )
    except EntryNotFoundError:
        return None


def _model_chat_template(config, hf_token = None):
    template = _read_model_file(config, "chat_template.jinja", hf_token)
    if template is not None:
        return template
    metadata = json.loads(_read_model_file(config, "tokenizer_config.json", hf_token) or "{}")
    template = metadata.get("chat_template")
    if isinstance(template, list):
        template = {entry["name"]: entry["template"] for entry in template}
    if isinstance(template, dict):
        template = template.get("tool_use") or template.get("default")
    return template


def served_template_options(options, template, identifier) -> dict:
    options = dict(options or {})
    if not template:
        return options
    parser = tool_parser_for_template(template, "vllm")
    if parser or "tools" not in template:
        options["tool_parser"] = parser
    if options.get("reasoning_flags") is None and (
        "<think>" in template or "enable_thinking" in template or "reasoning" in template
    ):
        from .llama_cpp import detect_reasoning_flags
        options["reasoning_flags"] = detect_reasoning_flags(
            template, identifier, log_source = "managed engine"
        )
        if not options.get("reasoning_parser"):
            # Without a parser the engine refuses the field, so it must not be on by default.
            options["reasoning_flags"]["preserve_thinking_default"] = False
    return options


def _hub_gguf_filename(config, hf_token) -> str:
    from utils.models.model_config import list_gguf_variants
    from .llama_cpp import _gguf_files_for_variant

    repo = getattr(config, "gguf_hf_repo", None) or config.identifier
    wanted = (getattr(config, "gguf_variant", None) or "").strip().lower()
    variants, _ = list_gguf_variants(repo, hf_token)
    for variant in variants:
        if not wanted or variant.quant.lower() == wanted:
            return variant.filename
    matches = _gguf_files_for_variant((variant.filename for variant in variants), wanted)
    if len(matches) == 1:
        return matches[0]
    raise ValueError("That quantization is not in this GGUF repository.")


def _quant_method(quant) -> str:
    method = quant.get("quant_method") if isinstance(quant, dict) else None
    return method.strip().lower() if isinstance(method, str) else ""


def _validate_server_model(server, config, hf_token) -> dict:
    local = Path(config.path) if getattr(config, "is_local", False) else None
    found = model_format(local, str(getattr(config, "path", None) or config.identifier))
    metadata = {}
    if found != "gguf":
        try:
            if local is not None:
                source = local / "config.json"
            else:
                from huggingface_hub import hf_hub_download
                source = Path(hf_hub_download(config.identifier, "config.json", token = hf_token))
            metadata = json.loads(source.read_text(encoding = "utf-8"))
        except Exception:
            metadata = {}
        if isinstance(metadata, dict) and metadata:
            text_config = metadata.get("text_config")
            quant = metadata.get("quantization_config") or (
                text_config.get("quantization_config") if isinstance(text_config, dict) else None
            )
            found = _quant_method(quant) or "safetensors"
    if getattr(config, "is_gguf", False):
        found = "gguf"
    if found not in server.formats:
        wanted = " or ".join(
            name.upper() if name != "safetensors" else name for name in server.formats
        )
        raise ValueError(
            f"{server.name} loads {wanted} models, and this one is "
            f"{(found or 'another format').upper() if found != 'safetensors' else found}. "
            "Choose a compatible engine for this model."
        )
    server.check_model(local, config)
    server.check_config(metadata if isinstance(metadata, dict) else {})
    gguf_file = None
    if getattr(config, "is_gguf", False) and not getattr(config, "gguf_file", None):
        gguf_file = _hub_gguf_filename(config, hf_token)
    try:
        template = None if found == "gguf" else _model_chat_template(config, hf_token)
    except Exception:
        template = None
    options = {
        "tool_parser": tool_parser_for_template(template, "vllm")
        or ("native" if template is None or "tools" in template else None),
        "precision": "auto",
        "parallelism": "tensor",
        "is_vision": bool(metadata.get("vision_config") or getattr(config, "is_vision", False)),
        "model_format": found,
    }
    if gguf_file:
        options["gguf_file"] = gguf_file
    if template and any(tag in template for tag, _ in INLINE_THOUGHT_PAIRS):
        options["thought_template"] = template
    if template is None or "<think>" in template or "enable_thinking" in template:
        from .llama_cpp import detect_reasoning_flags
        options["reasoning_parser"] = "native"
        if template is not None:
            options["reasoning_flags"] = detect_reasoning_flags(
                template, config.identifier, log_source = "managed engine"
            )
    return options


# The families vllm-metal 0.36.0 serves with image input; it serves every other one as text only.
_METAL_VISION_MODEL_TYPES = frozenset(
    {
        "gemma4",
        "lfm2-vl",
        "lfm2_vl",
        "lfm3_vl",
        "paddleocr_vl",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen3_vl",
    }
)


def _turboquant_refusal(text_config: dict) -> str | None:
    """Why vllm-metal 0.36.0 would refuse TurboQuant at engine start, after the resident model is gone."""
    if text_config.get("model_type") in ("qwen4_moe_text", "inkling2_loop_text"):
        return "not supported for this architecture"
    layer_types = text_config.get("layer_types") or []
    if text_config.get("global_head_dim") and len(layer_types) == text_config.get(
        "num_hidden_layers"
    ):
        return "per-layer KV shapes"
    heads = text_config.get("num_attention_heads")
    head_dim = text_config.get("head_dim") or (
        text_config.get("hidden_size", 0) // heads if isinstance(heads, int) and heads > 0 else None
    )
    if head_dim and head_dim not in (64, 128, 256, 512):
        return f"head size {head_dim}"
    return "MLA" if text_config.get("kv_lora_rank") else None


def validate_model(
    config,
    hf_token = None,
    gpu_ids = None,
    engine = "vllm",
    precision = "auto",
    parallelism = "tensor",
    kv_cache_dtype = "auto",
    seed = None,
    gpu_memory_utilization = None,
    mtp = "auto",
    parallel_requests = None,
) -> dict:
    """Check plain metadata before releasing the previous resident model."""
    if engine in SERVER_ENGINES:
        options = _validate_server_model(SERVER_ENGINES[engine], config, hf_token)
        if engine == "strata":
            # Always sent: Strata keeps an earlier Off unless told auto.
            options["mtp"] = mtp
            if parallel_requests is not None:
                options["parallel_requests"] = parallel_requests
        return options
    if config.is_local:
        path = Path(config.path) / "config.json"
    else:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(config.identifier, "config.json", token = hf_token))
    metadata = json.loads(path.read_text(encoding = "utf-8"))
    quant = (
        metadata.get("quantization_config")
        or metadata.get("text_config", {}).get("quantization_config")
        or {}
    )
    if _quant_method(quant) == "exl3":
        raise ValueError(
            f"{ENGINE_NAMES[engine]} cannot load EXL3 checkpoints. Choose ExLlamaV3 for this model."
        )
    # Some MLX conversions record their quantization only under "quantization".
    if (quant or metadata.get("quantization")) and precision != "auto":
        raise ValueError(
            "This checkpoint is already quantized. Choose Model default to use its stored precision."
        )
    if quant.get("quant_method") == "bitsandbytes" and not profile(engine)["bitsandbytes"]:
        raise ValueError(
            f"{ENGINE_NAMES[engine]} on this GPU cannot load BitsAndBytes checkpoints. Choose an unquantized "
            "or AWQ checkpoint."
        )
    # vllm-metal 0.36.0 rejects GPTQ itself and vLLM has no BitNet method; other formats load per model
    # family through mlx-lm, so they are left to the engine.
    if profile(engine)["platform"] == "metal" and quant.get("quant_method") in ("gptq", "bitnet"):
        raise ValueError(
            f"{ENGINE_NAMES[engine]} on Apple Silicon cannot load this checkpoint's quantization. Choose an "
            "unquantized, MLX-quantized or AWQ checkpoint."
        )
    if profile(engine)["platform"] == "rocm" and not rocm_loads_quantization(quant):
        raise ValueError(
            f"{ENGINE_NAMES[engine]} on AMD GPUs cannot load this checkpoint's quantization. Choose an "
            "unquantized, AWQ, or INT8 / INT4 compressed-tensors checkpoint."
        )
    if (
        quant.get("quant_method") == "bitsandbytes"
        and len(gpu_ids or [0]) > 1
        and parallelism == "tensor"
    ):
        raise ValueError(
            "Prequantized BitsAndBytes checkpoints do not support tensor parallelism with this engine. Select one GPU, another multi-GPU mode, or a tensor-parallel compatible checkpoint such as AWQ or GPTQ."
        )
    if (
        quant.get("quant_method") == "bitsandbytes"
        and engine == "sglang"
        and parallelism == "pipeline"
        and len(gpu_ids or [0]) > 1
    ):
        raise ValueError(
            "SGLang cannot load prequantized BitsAndBytes checkpoints across pipeline stages. "
            "Select one GPU, use Replicas, or load an unquantized checkpoint with 4-bit precision."
        )
    template = _model_chat_template(config, hf_token)
    identifier = getattr(config, "identifier", None) or str(config.path)
    reasoning_parser = reasoning_parser_for_template(template, engine, identifier)
    options = {
        "tool_parser": tool_parser_for_template(template, engine),
        "precision": precision,
        "parallelism": parallelism,
        "is_vision": bool(metadata.get("vision_config") or getattr(config, "is_vision", False)),
        "quantization": quant.get("quant_method"),
        # BNB's INT8 outlier extraction synchronizes on the CPU and cannot be captured.
        "disable_cuda_graph": engine == "sglang"
        and quant.get("quant_method") == "bitsandbytes"
        and quant.get("load_in_8bit", False),
        "load_format": "bitsandbytes"
        if quant.get("quant_method") == "bitsandbytes"
        or (engine == "vllm" and precision == "int4" and parallelism != "pipeline")
        else "auto",
    }
    if profile(engine)["platform"] == "metal":
        # vllm-metal serves FP8 and AWQ checkpoints as text only.
        options["is_vision"] = (
            options["is_vision"]
            and metadata.get("model_type") in _METAL_VISION_MODEL_TYPES
            and quant.get("quant_method") not in ("fp8", "awq")
        )
        # vLLM 0.36.0 renders Qwen4 chats only with the repo's own tokenizer code; MLX conversions declare none.
        if "Qwen4MoeForConditionalGeneration" in (metadata.get("architectures") or ()):
            tokenizer = json.loads(
                _read_model_file(config, "tokenizer_config.json", hf_token) or "{}"
            )
            if "auto_map" not in tokenizer:
                options["tokenizer_mode"] = "hf"
    if kv_cache_dtype not in profile(engine)["kv_cache_dtypes"]:
        label = {"fp8": "an FP8", "turboquant": "a TurboQuant"}.get(kv_cache_dtype, kv_cache_dtype)
        raise ValueError(
            f"{ENGINE_NAMES[engine]} on this GPU cannot use {label} KV cache. Choose Model default for KV cache."
        )
    # Unset options stay out of the dict, so a default load keeps its argv and cache key.
    if kv_cache_dtype != "auto":
        options["kv_cache_dtype"] = kv_cache_dtype
    if seed is not None:
        options["seed"] = seed
    if gpu_memory_utilization is not None:
        options["gpu_memory_utilization"] = gpu_memory_utilization
    if template and any(tag in template for tag, _ in INLINE_THOUGHT_PAIRS):
        options["thought_template"] = template
    if engine == "sglang" and "</think>" in generation_prompt_thought_closers(
        template, on_error = False
    ):
        options["opens_thought"] = True
    if reasoning_parser:
        from .llama_cpp import detect_reasoning_flags
        options["reasoning_parser"] = reasoning_parser
        options["reasoning_flags"] = detect_reasoning_flags(
            template,
            # The detector reads DeepSeek's `thinking` toggle off the id; a renamed local directory loses it.
            f"deepseek {identifier}"
            if reasoning_parser in ("deepseek_v3", "deepseek-v3")
            else identifier,
            log_source = "managed engine",
        )
    if (precision == "fp8" or kv_cache_dtype == "fp8") and profile(engine)["platform"] == "cuda":
        from utils.hardware.nvidia import _nvidia_smi_executable

        result = subprocess.run(
            [
                _nvidia_smi_executable(),
                "--id",
                ",".join(str(i) for i in (gpu_ids or [0])),
                "--query-gpu=compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output = True,
            **windows_hidden_subprocess_kwargs(),
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 60,
            check = True,
        )
        caps = [float(cap) for cap in result.stdout.splitlines() if cap.strip()]
        if precision == "fp8":
            # Eager TorchAO FP8 on Ampere: Triton cannot compile its casts, SGLang online FP8 is invalid.
            options["disable_cuda_graph"] = any(cap < 8.9 for cap in caps)
        if kv_cache_dtype == "fp8" and any(cap < 8.0 for cap in caps):
            # vLLM 0.30 refuses an FP8 KV cache at startup on Turing; Ampere runs it.
            raise ValueError(
                "An FP8 KV cache needs an Ampere or newer NVIDIA GPU. "
                "Choose Model default for KV cache on this GPU."
            )
    metadata = metadata.get("text_config") or metadata
    if engine == "sglang" and kv_cache_dtype == "fp8" and metadata.get("kv_lora_rank"):
        # Studio pins SGLang to the Triton attention backend, whose MLA path has no FP8 KV cache.
        raise ValueError(
            "SGLang cannot use an FP8 KV cache with this model's attention. "
            "Choose Model default for KV cache, or use vLLM."
        )
    if kv_cache_dtype == "turboquant":
        reason = _turboquant_refusal(metadata)
        if reason:
            raise ValueError(
                f"TurboQuant cannot compress this model's attention cache ({reason}). "
                "Choose Model default for KV cache."
            )
    size = len(gpu_ids or [0])
    if size > 1 and parallelism == "tensor":
        for field in ("num_attention_heads", "hidden_size", "intermediate_size"):
            value = metadata.get(field)
            if isinstance(value, int) and value > 0 and value % size:
                raise ValueError(
                    f"This model's {field} ({value}) cannot be split across {size} GPUs. "
                    "Select a GPU count that divides it evenly."
                )
        kv_heads = metadata.get("num_key_value_heads", metadata.get("num_attention_heads"))
        if isinstance(kv_heads, int) and kv_heads > 0:
            if max(kv_heads, size) % min(kv_heads, size):
                raise ValueError(
                    f"This model's {kv_heads} KV heads are incompatible with {size} GPUs. "
                    "Select a GPU count that divides the KV heads or is a multiple of them."
                )

    return options


def _deep_gemm_unloadable(environment: str) -> bool:
    """vLLM's DeepGEMM _C fits one CPython only; a mismatch crashes Hopper/Blackwell warmup (vllm-project/vllm#41849)."""
    for site in Path(environment).glob("lib/python3.*/site-packages"):
        if (site / "deep_gemm").is_dir():
            return False
        vendored = site / "vllm" / "third_party" / "deep_gemm"
        if vendored.is_dir():
            tag = "cpython-3" + site.parent.name.removeprefix("python3.")
            return not any(vendored.glob(f"_C.{tag}-*.so")) and not any(
                vendored.glob("_C.abi3*.so")
            )
    return False


# The engine's own torch on its devices: what vLLM budgets against on ROCm (amd-smi may be absent).
_DEVICE_MEMORY = (
    "import json, torch; print(json.dumps("
    "[torch.cuda.mem_get_info(i) for i in range(torch.cuda.device_count())]))"
)
# vllm-metal budgets --gpu-memory-utilization against this, not total RAM.
_METAL_WORKING_SET = (
    "import mlx.core as mx; print(mx.device_info()['max_recommended_working_set_size'])"
)


def _metal_working_set(info: dict, child_env: dict) -> int:
    """0 (budget against total RAM) when the engine env cannot report it."""
    try:
        output = subprocess.run(
            [info["path"] + "/bin/python", "-I", "-c", _METAL_WORKING_SET],
            env = child_env,
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 120,
            check = True,
        ).stdout
        return max(0, int(output.strip().splitlines()[-1]))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return 0


def _memory_line(output: str) -> list:
    """wsl.exe returns stderr with stdout, and torch can warn there after the measurement."""
    for line in reversed(output.splitlines()):
        if line.startswith("[["):
            return json.loads(line)
    raise ValueError("The GPU memory probe printed no measurement")


def _wsl_amd_usable_mib(gpu_ids) -> list[tuple[float, bool]] | None:
    """(MiB, is an APU) per GPU, or None; DXG allocations past host capacity hang rather than fail."""
    try:
        import psutil
        import torch
        from utils.hardware.hardware import (
            _normalize_adapter_name,
            _props_gfx_arch,
            _rocm_props_are_positively_unified,
            _torch_ordinal_physical_ids,
            _windows_amd_adapter_records_or_none,
        )

        records = list((_windows_amd_adapter_records_or_none() or {}).values())
        count = torch.cuda.device_count()
        physical = _torch_ordinal_physical_ids(count) or list(range(count))
        available = psutil.virtual_memory().available
        caps = []
        for gpu_id in gpu_ids:
            props = torch.cuda.get_device_properties(physical.index(gpu_id))
            matches = [
                record
                for record in records
                if record.get("gfx") == _props_gfx_arch(props)
                or _normalize_adapter_name(record["name"]) == _normalize_adapter_name(props.name)
            ]
            if len(matches) != 1 or "dedicated_memory_bytes" not in matches[0]:
                return None
            usable = matches[0]["dedicated_memory_bytes"]
            unified = bool(_rocm_props_are_positively_unified(props))
            if unified:
                usable += 0.8 * available
            caps.append((usable / 2**20, unified))
        return caps
    except Exception:
        return None


def _engine_memory_rows(
    info: dict, child_env: dict, gpu_ids: list[int]
) -> list[tuple[float, float]]:
    """(total, free) MiB of each device the engine will see, in its order."""
    from . import wsl_host

    command = [info["path"] + "/bin/python", "-I", "-c", _DEVICE_MEMORY]
    if info.get("host") == "wsl":
        output = wsl_host.guest(command, env = child_env, timeout = 180)
    else:
        output = subprocess.run(
            command,
            env = child_env,
            capture_output = True,
            **windows_hidden_subprocess_kwargs(),
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 180,
            check = True,
        ).stdout
    rows = [(total / 2**20, free / 2**20) for free, total in _memory_line(output)]
    if info.get("host") == "wsl":
        caps = _wsl_amd_usable_mib(list(gpu_ids))
        if caps is None or len(caps) != len(rows):
            # Windows did not say; the VM's own free memory is the smaller, safe bound.
            meminfo = wsl_host.guest(["cat", "/proc/meminfo"], timeout = 60)
            match = re.search(r"^MemAvailable:\s+(\d+) kB", meminfo, re.M)
            if not match:
                raise ValueError("Could not read the memory of the WSL environment")
            caps = [(int(match.group(1)) / 1024, True)] * len(rows)
        # A discrete card's cap is its whole dedicated memory, so what HIP already allocated comes off it.
        rows = [
            (total, max(0.0, min(free, cap if unified else cap - (total - free))))
            for (total, free), (cap, unified) in zip(rows, caps)
        ]
    return rows


def _rocm_visibility(env: dict, gpu_ids) -> dict:
    """vLLM refuses differing HIP and CUDA masks, and HIP numbers devices after ROCR_VISIBLE_DEVICES."""
    from utils.hardware.hardware import _rocr_relative_visibility

    physical = ",".join(str(i) for i in gpu_ids)
    mask = _rocr_relative_visibility(physical)
    if mask is None:
        env.pop("ROCR_VISIBLE_DEVICES", None)
        mask = physical
    return {"HIP_VISIBLE_DEVICES": mask, "CUDA_VISIBLE_DEVICES": mask}


# SGLang raises when its derived gRPC port (HTTP + 10000) exceeds 65535.
_PORT_LIMIT = 55535
# Launch options that change no compiled artifact, so they share the compile cache.
_UNCACHED_OPTIONS = frozenset(
    ("seed", "gpu_memory_utilization", "opens_thought", "thought_template")
)


def _free_port(limit: int | None = _PORT_LIMIT) -> int:
    """Windows hands out ephemeral ports in sequence, so past the limit only random tries find a lower one."""
    limit = limit or 65535
    for attempt in range(100):
        with socket.socket() as sock:
            candidate = 0 if attempt == 0 else 20000 + secrets.randbelow(limit - 20000 + 1)
            try:
                sock.bind(("127.0.0.1", candidate))
            except OSError:
                continue
            port = sock.getsockname()[1]
        if port <= limit:
            return port
    raise RuntimeError("Could not allocate an inference server port.")


def _port_accepts(base_url: str, timeout: float = 2) -> bool:
    """Sends nothing, so a process squatting on the port learns no key."""
    from urllib.parse import urlsplit

    target = urlsplit(base_url)
    try:
        with socket.create_connection((target.hostname, target.port), timeout = timeout):
            return True
    except (OSError, ValueError):
        return False


# Measures engine silence, not total startup: a first load can compile unlogged for tens of minutes.
STARTUP_STALL_S = 3600
STARTUP_LIMIT_S = 4 * 3600
UNSIZED_READY_S = 60

# vLLM 0.30 error on hybrid models when its default max_num_seqs outruns the KV budget (#8861).
_MAMBA_SEQ_LIMIT = re.compile(
    r"max_num_seqs \((\d+)\) exceeds available Mamba cache blocks \((\d+)\)"
)


# Per launch config, so a reload skips the failing first launch.
_SEQ_LIMITS: dict[tuple, int] = {}


class _MambaSeqLimit(RuntimeError):
    def __init__(self, message: str, blocks: int):
        super().__init__(message)
        self.blocks = blocks


class _EngineExited(RuntimeError):
    """The engine process exited during startup (not a stop, cancel or timeout)."""


def _token_file_token(env, *, for_log = False) -> str | None:
    """The WSL guest gets its own HF_HOME, so the `hf auth login` token has to cross over."""
    if (env.get("HF_HUB_DISABLE_IMPLICIT_TOKEN") or "").upper() in ("1", "ON", "YES", "TRUE"):
        return None
    home = env.get("HF_HOME") or os.path.join(
        env.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "huggingface"
    )
    path = env.get("HF_TOKEN_PATH") or os.path.join(
        os.path.expandvars(os.path.expanduser(home)), "token"
    )
    try:
        token_path = Path(os.path.expandvars(os.path.expanduser(path)))
        if for_log:
            # A credential helper's FIFO belongs to the real consumer; bound reads of plain files.
            if not token_path.is_file():
                return None
            with token_path.open("rb") as stream:
                raw = stream.read(4097)
            if len(raw) > 4096:
                return None
            return raw.decode("utf-8").strip() or None
        token = token_path.read_text(encoding = "utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return token or None


CONTINUATION_FIELDS = {"continue_final_message": True, "add_generation_prompt": False}


def generation_prompt_thought_closers(
    template,
    *,
    messages = None,
    tools = None,
    template_kwargs = None,
    on_error = True,
) -> tuple[str, ...]:
    if not isinstance(template, str):
        return ()
    possible = tuple(
        dict.fromkeys(close for open_tag, close in INLINE_THOUGHT_PAIRS if open_tag in template)
    )
    if not possible:
        return ()
    rendered = _rendered_thought_closers(template, messages, tools, template_kwargs)
    return possible if rendered is None and on_error else rendered or ()


def _rendered_thought_closers(
    template: str,
    messages: list[dict] | None,
    tools: list[dict] | None,
    template_kwargs: dict | None,
) -> tuple[str, ...] | None:
    try:
        prompt = (
            compile_runtime_chat_template(template)
            .render(
                messages = [{"role": "user", "content": "Hi"}] if messages is None else messages,
                tools = tools,
                documents = None,
                add_generation_prompt = True,
                bos_token = "",
                eos_token = "",
                **(template_kwargs or {}),
            )
            .rstrip()
        )
    except Exception:
        return None
    return tuple(
        dict.fromkeys(
            close for open_tag, close in INLINE_THOUGHT_PAIRS if prompt.endswith(open_tag)
        )
    )


@functools.lru_cache(maxsize = 16)
def template_drops_thinking_after_tool_result(template: str) -> bool:
    def render(messages, thinking, add_generation_prompt):
        for call in (call for message in messages for call in message.get("tool_calls", ())):
            # Templates read an object, which llama.cpp parses the string into.
            call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        try:
            return compile_runtime_chat_template(template).render(
                messages = messages,
                tools = [THOUGHT_PROBE_TOOL],
                add_generation_prompt = add_generation_prompt,
                bos_token = "",
                eos_token = "",
                enable_thinking = thinking,
                thinking = thinking,
            )
        except Exception:
            return None

    return drops_thinking_after_tool_result(render)


def chat_template_kwargs_for_probe(body: dict) -> dict:
    kwargs = dict(body.get("chat_template_kwargs") or {})
    if body.get("reasoning_effort") is not None:
        kwargs["reasoning_effort"] = body["reasoning_effort"]
    return kwargs


def sglang_prefill(message: dict, opens_thought: bool) -> dict:
    """SGLang appends only the trailing assistant turn's string content to the prompt, so a thought must be in it."""
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(part.get("text") or "" for part in content if isinstance(part, dict))
    thought = (message.get("reasoning_content") or message.get("reasoning") or "").strip()
    if thought:
        opener = "" if opens_thought else "<think>\n"
        content = f"{opener}{thought}\n</think>\n\n{content or ''}"
    rest = {k: v for k, v in message.items() if k not in ("reasoning", "reasoning_content")}
    return {**rest, "content": content}


# The prompt closed the thought, but a forcing parser (deepseek_r1) files the rest as one.
def fold_reasoning_into_answer(part: dict) -> None:
    reasoning = part.pop("reasoning", None)
    reasoning = part.pop("reasoning_content", None) or reasoning
    if reasoning:
        part["content"] = reasoning + (part.get("content") or "")


def _local_client(timeout: float) -> httpx.Client:
    from .llama_cpp import _local_ssl_context
    return httpx.Client(trust_env = False, timeout = timeout, verify = _local_ssl_context())


class ManagedEngine:
    def __init__(self, engine: str):
        self.engine = engine
        self.adapter = ADAPTERS.get(engine)
        self.server = SERVER_ENGINES.get(engine)
        self.served_template = None
        self.thought_template = None
        self._workdir = None
        self.process = None
        self.model = None
        self.context = 0
        self.phase = "starting"
        self.download_bytes = None
        self._cancel = threading.Event()
        self._lock = threading.RLock()
        self._lease = None
        self._reader = None
        self._attempt_log = None
        self._tail = deque(maxlen = 200)
        self._mamba_blocks = None
        self._last_output = time.monotonic()
        self._unsized_since = None
        self.base_url = ""
        self.reasoning_parser = None
        self.opens_thought = False
        self._guest_environment = None
        # A URL-safe token can start with '-', which CLI parsers read as an option.
        self.key = "studio-" + secrets.token_urlsafe(32)

    def _native_runtime_env(self, info, gpu_count):
        from utils.paths.path_utils import _is_wsl

        env = self.adapter.environment(gpu_count)
        if self.engine == "vllm":
            # 0.26 has no non-UVA buffer fallback, and vLLM disables pinned memory on WSL2.
            if info.get("platform") == "cuda" and info.get("version") == "0.26.0" and _is_wsl():
                env["VLLM_WSL2_ENABLE_PIN_MEMORY"] = "1"
            if _deep_gemm_unloadable(info["path"]):
                env["VLLM_USE_DEEP_GEMM"] = "0"
        return env

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(
        self,
        model: str,
        context: int,
        gpu_ids,
        env: dict,
        cancel_event = None,
        options = None,
        trust_remote_code = False,
        model_path = None,
    ):
        """``model`` is the served name; ``model_path`` is what the engine loads when they differ."""
        options = dict(options or {})
        try:
            return self._start_seq_limited(
                model, context, gpu_ids, env, cancel_event, options, trust_remote_code, model_path
            )
        except _EngineExited as exc:
            if not self._drafter_retry(model, model_path, options):
                raise
            if cancel_event is not None and cancel_event.is_set():
                self.stop()
                raise RuntimeError("Model load cancelled") from exc
            # A drafter trained with the fine-tune must not keep the model itself from loading.
            from loggers import get_logger

            get_logger(__name__).warning(
                "vLLM did not start with the trained drafter (%s); retrying without it.", exc
            )
            self._tail.clear()
            self._mamba_blocks = None
            self.phase = "starting"
            return self._start_seq_limited(
                model,
                context,
                gpu_ids,
                env,
                cancel_event,
                {**options, "no_speculative_config": True},
                trust_remote_code,
                model_path,
            )

    def _drafter_retry(self, model, model_path, options) -> bool:
        if self.engine != "vllm" or (options or {}).get("no_speculative_config"):
            return False
        from core.inference.engine_adapters import vllm_speculative_args
        return bool(vllm_speculative_args(model_path or model))

    def _start_seq_limited(
        self, model, context, gpu_ids, env, cancel_event, options, trust_remote_code, model_path
    ):
        args = (model, context, gpu_ids, env, cancel_event)
        key = (
            self.engine,
            model_path or model,
            context,
            tuple(gpu_ids or ()),
            repr(sorted(options.items())),
        )
        if key in _SEQ_LIMITS and "max_num_seqs" not in options:
            options["max_num_seqs"] = _SEQ_LIMITS[key]
        try:
            return self._start_once(*args, options or None, trust_remote_code, model_path)
        except _MambaSeqLimit as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Model load cancelled") from exc
            if exc.blocks >= options.get("max_num_seqs", exc.blocks + 1):
                raise
            # Once, at the count vLLM measured: fewer sequences only shrink its CUDA graphs.
            _SEQ_LIMITS[key] = exc.blocks
            self._tail.clear()
            self._mamba_blocks = None
            self.phase = "starting"
            return self._start_once(
                *args, {**options, "max_num_seqs": exc.blocks}, trust_remote_code, model_path
            )

    def _start_once(
        self,
        model: str,
        context: int,
        gpu_ids,
        env: dict,
        cancel_event,
        options,
        trust_remote_code,
        model_path,
    ):
        from utils.process_lifetime import (
            adopt_pid,
            child_popen_kwargs,
            spawn_on_lifetime_thread,
            is_process_shutting_down,
        )

        with self._lock:
            if (
                is_process_shutting_down()
                or self._cancel.is_set()
                or (cancel_event is not None and cancel_event.is_set())
            ):
                raise RuntimeError("Model load cancelled")
            capture_logs = self.engine in MANAGED_ENGINE_LOG_FAMILIES
            attempt_log = ManagedEngineLog.open(self.engine) if capture_logs else None
            self._attempt_log = attempt_log
            secrets_to_redact = (self.key,)
            try:
                if capture_logs:
                    secrets_to_redact = self._log_secrets(env)
                lease = engine_lease(self.engine)
                lease.__enter__()
                self._lease = lease
                info = installed(self.engine)
                if info is None:
                    raise RuntimeError("The selected engine is no longer installed.")
                port = _free_port(_PORT_LIMIT if self.engine == "sglang" else None)
                self.base_url = f"http://127.0.0.1:{port}"
                if self.engine == "sglang" and model_path and ":" in model:
                    # SGLang reserves colons for LoRA aliases.
                    model = "unsloth-local-" + hashlib.sha256(model.encode()).hexdigest()[:16]
                picks = self.server is not None and self.server.picks_context
                self.model, self.context = model, context or (0 if picks else 4096)
                self.reasoning_parser = (options or {}).get("reasoning_parser")
                self.opens_thought = bool((options or {}).get("opens_thought"))
                self.thought_template = (options or {}).get("thought_template")
                stdin = None
                cwd = None
                if sys.platform.startswith("linux"):
                    from core._linux_cc import ensure_linux_c_compiler

                    ensure_linux_c_compiler(warn = False)
                    env = {k: v for k, v in env.items() if k != "CC"}
                    if cc := os.environ.get("CC"):
                        env["CC"] = cc
                if self.server is not None:
                    command, child_env, cwd = self._server_command(
                        info, env, gpu_ids, options, model, model_path, port, cancel_event
                    )
                    if self.engine == "strata" and sys.platform == "win32":
                        stdin = subprocess.PIPE
                elif info.get("host") == "wsl":
                    command, child_env = self._wsl_command(
                        info, env, gpu_ids, options, trust_remote_code, model, model_path, port
                    )
                    if capture_logs:
                        # Keep launcher diagnostics in the same encoding as guest stdout.
                        child_env["WSL_UTF8"] = "1"
                        # The guest may have received an implicit token from a credential helper.
                        if child_env.get("HF_TOKEN"):
                            secrets_to_redact += (child_env["HF_TOKEN"],)
                    # The guest runner ends the engine when this pipe closes (stop, or Studio dying).
                    stdin = subprocess.PIPE
                    self._guest_environment = info["path"]
                else:
                    child_env = {
                        k: v
                        for k, v in env.items()
                        if not k.startswith(("PYTHON", "UV_", "PIP_", "SGLANG_", "VLLM_"))
                    }
                    from utils.native_path_leases import child_env_without_native_path_secret

                    child_env = child_env_without_native_path_secret(child_env)
                    child_env.pop("VIRTUAL_ENV", None)
                    child_env.pop("LD_PRELOAD", None)
                    child_env.pop("LD_LIBRARY_PATH", None)
                    if driver := driver_library_path(env):
                        child_env["LD_LIBRARY_PATH"] = driver
                    child_env["PATH"] = os.pathsep.join(
                        [
                            info["path"] + "/bin",
                            *([info["studio_prefix"] + "/bin"] if info.get("shared") else []),
                            child_env.get("PATH", os.defpath),
                        ]
                    )
                    child_env["CUDA_VISIBLE_DEVICES"] = _child_cuda_mask(gpu_ids or [0])
                    rocm = info.get("platform") == "rocm"
                    if rocm:
                        child_env.update(_rocm_visibility(child_env, gpu_ids or [0]))
                    child_env["PYTHONNOUSERSITE"] = "1"
                    _point_tls_at_studio_ca_bundle(child_env)
                    from .engine_install import engine_root

                    cache = (
                        engine_root()
                        / self.engine
                        / "cache"
                        / self._cache_key(info, model, gpu_ids, options)
                    )
                    child_env["VLLM_CACHE_ROOT"] = str(cache)
                    child_env["TORCHINDUCTOR_CACHE_DIR"] = str(cache / "inductor")
                    child_env["TRITON_CACHE_DIR"] = str(cache / "triton")
                    # FlashInfer's JIT build files name this env's sources; a shared ~/.cache outlives a replaced env.
                    child_env["FLASHINFER_WORKSPACE_BASE"] = info["path"]
                    child_env.pop("CUDA_PATH", None)
                    _apply_cuda_environment(child_env, info, os.pathsep)
                    measure = (
                        (lambda ids: _engine_memory_rows(info, child_env, ids))
                        if rocm
                        else (
                            lambda ids: metal_memory_rows(ids, _metal_working_set(info, child_env))
                        )
                        if info.get("platform") == "metal"
                        else None
                    )
                    memory_fraction = gpu_memory_fraction(
                        gpu_ids or [0],
                        memory_reserve_mib(self.engine, options),
                        RESERVE_SHARE,
                        measure,
                    )
                    child_env.update(self._native_runtime_env(info, len(gpu_ids or [0])))
                    child_env.update(self.adapter.key_environment(self.key))
                    command = self.adapter.command(
                        info["path"] + "/bin/python",
                        model_path or model,
                        port,
                        self.key,
                        self.context,
                        memory_fraction,
                        len(gpu_ids or [0]),
                        **(
                            {
                                "options": {**options, "engine_version": info.get("version")},
                                "trust_remote_code": trust_remote_code,
                            }
                            if options
                            else {}
                        ),
                        **(
                            {"served_model_name": model}
                            if model_path and model_path != model
                            else {}
                        ),
                    )
                self.process = spawn_on_lifetime_thread(
                    lambda: subprocess.Popen(
                        command,
                        env = child_env,
                        cwd = cwd,
                        stdin = stdin,
                        stdout = subprocess.PIPE,
                        stderr = subprocess.STDOUT,
                        text = True,
                        encoding = "utf-8",
                        errors = "replace",
                        start_new_session = True,
                        creationflags = 0x08000000 if sys.platform == "win32" else 0,
                        **child_popen_kwargs(),
                    )
                )
                adopt_pid(self.process.pid)
                if is_process_shutting_down():
                    raise RuntimeError("Unsloth is shutting down")
                self._reader = threading.Thread(
                    target = self._drain,
                    args = (self.process, attempt_log, secrets_to_redact),
                    daemon = True,
                )
                self._reader.start()
            except Exception as exc:
                self._record_start_failure(attempt_log, exc, secrets_to_redact)
                self.stop()
                raise
        started = self._last_output = time.monotonic()
        self._unsized_since = None
        from core.inference.llama_cpp import LlamaCppBackend

        try:
            with _local_client(2) as client:
                while (
                    time.monotonic() - self._last_output < STARTUP_STALL_S
                    and time.monotonic() - started < STARTUP_LIMIT_S
                ):
                    if self._cancel.is_set() or (
                        cancel_event is not None and cancel_event.is_set()
                    ):
                        raise RuntimeError("Model load cancelled")
                    if not self.alive():
                        if self._reader is not None:
                            self._reader.join(timeout = 2)
                        message = "Engine failed to start. " + "\n".join(self._tail)
                        if self._mamba_blocks:
                            raise _MambaSeqLimit(message, self._mamba_blocks)
                        raise _EngineExited(message)
                    # Skip the costly ownership scan (and its false "not listening" error) until the engine listens.
                    if not _port_accepts(self.base_url):
                        self._cancel.wait(0.25)
                        continue
                    # The port was released before the engine binds it: probe (with the key) only our own listener.
                    port_number = int(self.base_url.rsplit(":", 1)[1])
                    if not (
                        self.server is not None
                        and self._workdir is not None
                        and self.server.owns_listener(self._workdir, port_number)
                    ) and not LlamaCppBackend._health_listener_is_ours(self.process, port_number):
                        self._cancel.wait(0.25)
                        continue
                    try:
                        response = client.get(
                            self.base_url
                            + (self.server.health_path if self.server is not None else "/health"),
                            headers = self.headers,
                        )
                        if response.status_code == 200 and self._reports_ready(response):
                            self.phase = "ready"
                            if attempt_log is not None:
                                attempt_log.write_redacted("Managed engine is ready.")
                            return
                    except httpx.HTTPError:
                        pass
                    self._cancel.wait(0.25)
                raise RuntimeError(
                    "Engine startup timed out. Try a smaller model or context length.\n"
                    + "\n".join(list(self._tail)[-20:])
                )
        except Exception as exc:
            self._record_start_failure(attempt_log, exc, secrets_to_redact)
            if isinstance(exc, _MambaSeqLimit) or (
                isinstance(exc, _EngineExited) and self._drafter_retry(model, model_path, options)
            ):
                # An external stop() must still be able to cancel the relaunch.
                self._teardown()
            else:
                self.stop()
            raise

    def _reports_ready(self, response) -> bool:
        if self.server is None:
            return True

        def get(path):
            try:
                with _local_client(2) as client:
                    reply = client.get(self.base_url + path, headers = self.headers)
                return reply.json() if reply.status_code == 200 else None
            except (httpx.HTTPError, ValueError):
                return None

        try:
            health = response.json()
        except ValueError:
            health = None
        if not self.server.ready(health, get):
            return False
        if not self.context:
            self.context = self.server.served_context(health, get)
            if not self.context:
                # Loaded but silent about its window: fail after UNSIZED_READY_S, not at the hour-long stall limit.
                self._unsized_since = self._unsized_since or time.monotonic()
                if time.monotonic() - self._unsized_since > UNSIZED_READY_S:
                    raise RuntimeError(
                        f"{self.server.name} loaded the model but did not report its context "
                        "window. Set a Context Length and load again."
                    )
                return False
        props = get("/props")
        template = props.get("chat_template") if isinstance(props, dict) else None
        self.served_template = template if isinstance(template, str) and template.strip() else None
        return True

    def _server_command(self, info, env, gpu_ids, options, model, model_path, port, cancel_event):
        import tempfile

        from .engine_install import engine_root
        from utils.native_path_leases import child_env_without_native_path_secret

        child_env = {k: v for k, v in env.items() if not k.startswith(("PYTHON", "UV_", "PIP_"))}
        child_env = child_env_without_native_path_secret(child_env)
        for name in ("VIRTUAL_ENV", "LD_PRELOAD", "LD_LIBRARY_PATH"):
            child_env.pop(name, None)
        if driver := driver_library_path(env):
            child_env["LD_LIBRARY_PATH"] = driver
        child_env["PATH"] = os.pathsep.join(
            [info["path"] + "/bin", child_env.get("PATH", os.defpath)]
        )
        own_mask = self.server.sets_device_mask
        if not own_mask:
            child_env["CUDA_VISIBLE_DEVICES"] = _child_cuda_mask(gpu_ids or [0])
            if info.get("platform") == "rocm":
                child_env.update(_rocm_visibility(child_env, gpu_ids or [0]))
        child_env["PYTHONNOUSERSITE"] = "1"
        _point_tls_at_studio_ca_bundle(child_env)
        local = model_path
        hub_cache = None
        model_data_dir = None
        if self.engine == "strata":
            strip_torch_blas_env(child_env)
            from .engine_strata import STRATA_CACHE_DIR, qwen4_catalog_build
            from utils.hf_cache_settings import get_hf_cache_paths

            paths = get_hf_cache_paths()
            hub_cache = Path(env.get("HF_HUB_CACHE") or paths.hub_cache)
            # An engine repair rotates env-* directories. Weights must outlive that rotation.
            model_data_dir = hub_cache / STRATA_CACHE_DIR
            gguf_file = (options or {}).get("gguf_file")
            build = qwen4_catalog_build(model, gguf_file)
            if not local and not build:
                local = self._local_snapshot(model, env, options)
        elif not local:
            local = self._local_snapshot(model, env, options)
        if self._cancel.is_set() or (cancel_event is not None and cancel_event.is_set()):
            raise RuntimeError("Model load cancelled")
        runs = engine_root() / self.engine / "run"
        runs.mkdir(mode = 0o700, parents = True, exist_ok = True)
        self._workdir = Path(tempfile.mkdtemp(prefix = "start-", dir = runs))
        # Studio's mask renumbers the selection from zero.
        picked = list(gpu_ids or [0])
        launch_gpus = list(range(len(picked)))
        by_hip_index = False
        if own_mask:
            launch_gpus = _card_numbers(self.server.name, info.get("platform"), picked)
            if info.get("platform") == "rocm" and len(picked) == 1:
                by_hip_index = _windows_amd_selection()[1] == picked[0]
        command = self.server.command(
            Launch(
                env_path = Path(info["path"]),
                model_path = str(local or ""),
                served_name = model,
                port = port,
                key = self.key,
                context = self.context,
                gpu_ids = launch_gpus,
                workdir = self._workdir,
                options = dict(options or {}),
                hub_cache = hub_cache,
                model_data_dir = model_data_dir,
                cancelled = lambda: self._cancel.is_set()
                or bool(cancel_event and cancel_event.is_set()),
                by_hip_index = by_hip_index,
            )
        )
        child_env.update(command.env)
        return [str(part) for part in command.argv], child_env, command.cwd

    def _local_snapshot(self, model, env, options) -> str:
        import glob

        from huggingface_hub import hf_hub_download, snapshot_download

        self.phase = "downloading"
        implicit_off = (env.get("HF_HUB_DISABLE_IMPLICIT_TOKEN") or "").upper() in (
            "1",
            "ON",
            "YES",
            "TRUE",
        )
        token = env.get("HF_TOKEN") or (False if implicit_off else None)
        cache = env.get("HF_HUB_CACHE") or None
        gguf_file = (options or {}).get("gguf_file")
        if gguf_file:
            split = re.match(r"^(.*)-\d{5}-of-(\d{5})\.gguf$", gguf_file, re.IGNORECASE)
            if split:
                pattern = f"{glob.escape(split.group(1))}-?????-of-{split.group(2)}.gguf"
                root = snapshot_download(
                    model, allow_patterns = [pattern], token = token, cache_dir = cache
                )
                return str(Path(root) / gguf_file)
            return hf_hub_download(model, gguf_file, token = token, cache_dir = cache)
        return snapshot_download(model, token = token, cache_dir = cache)

    def _cache_key(self, info, model, gpu_ids, options) -> str:
        # Compiler caches are keyed per launch config: reuse across dtype/GPU changes breaks.
        policy = Path(__file__).with_name("engine_adapters.py").read_bytes()
        policy += Path(__file__).with_name(f"{self.engine}_server.py").read_bytes()
        return hashlib.sha256(
            policy
            + json.dumps(
                [
                    info.get("profile_digest"),
                    model,
                    self.context,
                    gpu_ids,
                    {k: v for k, v in options.items() if k not in _UNCACHED_OPTIONS}
                    if options
                    else options,
                ],
                sort_keys = True,
            ).encode()
        ).hexdigest()[:16]

    def _wsl_command(
        self, info, env, gpu_ids, options, trust_remote_code, model, model_path, port
    ) -> tuple[list[str], dict]:
        """Only needed variables cross into WSL; the token crosses through WSLENV, not argv."""
        from . import wsl_host
        from hub.utils.hf_tokens import _HF_TOKEN_ENV_KEYS

        guest_root = wsl_host.GUEST_ROOT
        environment = info["path"]
        wsl_host.guest(["test", "-x", environment + "/bin/python"], timeout = 300)
        cache = f"{guest_root}/cache/{self.engine}/{self._cache_key(info, model, gpu_ids, options)}"
        rocm = info.get("platform") == "rocm"
        # NVIDIA GPUs are matched by UUID; the one AMD GPU a WSL engine may use is the same ordinal.
        devices = ",".join(
            str(i)
            for i in (
                list(gpu_ids or [0]) if rocm else wsl_host.guest_gpu_indices(list(gpu_ids or [0]))
            )
        )
        guest_env = {
            "PATH": environment
            + "/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/wsl/lib",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": devices,
            **({"HIP_VISIBLE_DEVICES": devices, **wsl_host.rocm_environment()} if rocm else {}),
            "PYTHONNOUSERSITE": "1",
            # C++ links FlashInfer JIT kernels against WSL's driver, outside the usual linker paths.
            "LIBRARY_PATH": "/usr/lib/wsl/lib",
            # Weights download inside the distro's own disk; /mnt/c reads are far slower.
            "HF_HOME": f"{guest_root}/hf",
            "VLLM_CACHE_ROOT": cache,
            "TORCHINDUCTOR_CACHE_DIR": cache + "/inductor",
            "TRITON_CACHE_DIR": cache + "/triton",
            "FLASHINFER_WORKSPACE_BASE": environment,
            **({"HF_ENDPOINT": env["HF_ENDPOINT"]} if env.get("HF_ENDPOINT") else {}),
            # Cache-only mode must hold in the guest too.
            **({"HF_HUB_OFFLINE": "1"} if _offline(env) else {}),
        }
        _apply_cuda_environment(guest_env, info, ":")
        guest_env.update(self.adapter.environment(len(gpu_ids or [0])))
        if self.engine == "vllm" and info.get("deep_gemm_unloadable"):
            guest_env["VLLM_USE_DEEP_GEMM"] = "0"
        target = wsl_host.to_guest_path(model_path) if model_path else model
        measure = (lambda ids: _engine_memory_rows(info, guest_env, ids)) if rocm else None
        command = self.adapter.command(
            environment + "/bin/python",
            target,
            port,
            self.key,
            self.context,
            gpu_memory_fraction(
                gpu_ids or [0], memory_reserve_mib(self.engine, options), RESERVE_SHARE, measure
            ),
            len(gpu_ids or [0]),
            **(
                {
                    "options": {**options, "engine_version": info.get("version")},
                    "trust_remote_code": trust_remote_code,
                }
                if options
                else {}
            ),
            **({"served_model_name": model} if model_path and model_path != model else {}),
        )
        # The engine launchers are Studio source files; the guest reads them through /mnt.
        server = str(Path(__file__).with_name(f"{self.engine}_server.py"))
        command = [wsl_host.to_guest_path(arg) if arg == server else arg for arg in command]
        secrets = {
            key: env[key]
            for key in (*_HF_TOKEN_ENV_KEYS, "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY")
            if env.get(key)
        }
        if not any(key in secrets for key in _HF_TOKEN_ENV_KEYS):
            token = _token_file_token(env)
            if token:
                secrets["HF_TOKEN"] = token
        # The engine key goes through WSLENV like the tokens: guest_env lands on /usr/bin/env's argv.
        secrets.update(self.adapter.key_environment(self.key))
        return wsl_host.guest_command(
            [
                f"{guest_root}/bin/run-engine",
                "/usr/bin/env",
                *[f"{k}={v}" for k, v in guest_env.items()],
                *command,
            ],
            secrets = secrets,
            withhold = tuple(key.upper() for key in _HF_TOKEN_ENV_KEYS if key not in secrets),
        )

    @property
    def headers(self):
        return {"Authorization": "Bearer " + self.key}

    def _log_secrets(self, env) -> tuple[str, ...]:
        from hub.utils.hf_tokens import _HF_TOKEN_ENV_KEYS

        exact = {self.key, _token_file_token(env, for_log = True)}
        exact.update(env.get(key) for key in _HF_TOKEN_ENV_KEYS)
        return tuple(sorted(filter(None, exact), key = len, reverse = True))

    @staticmethod
    def _redact_output(line: str, exact_secrets: tuple[str, ...]) -> str:
        from utils.log_redaction import redact_log_text

        for secret in exact_secrets:
            line = line.replace(secret, "[redacted]")
        line = redact_log_text(line)
        # An ANSI escape inside an exact secret may only become visible after the scrub above.
        for secret in exact_secrets:
            line = line.replace(secret, "[redacted]")
        return line

    def _record_start_failure(self, attempt_log, exc, exact_secrets) -> None:
        if attempt_log is None:
            return
        exc.managed_engine_log_path = attempt_log.path
        if isinstance(exc, (_MambaSeqLimit, _EngineExited)):
            message = "Engine exited during startup."
        else:
            try:
                message = self._redact_output(f"Engine startup failed: {exc}", exact_secrets)
            except Exception:
                message = "Engine startup failed."
        attempt_log.write_redacted(message)

    def _drain(self, proc, attempt_log, exact_secrets):
        for line in proc.stdout:
            self._last_output = time.monotonic()
            if self.engine == "vllm" and (limit := _MAMBA_SEQ_LIMIT.search(line)):
                # Data-parallel ranks each report their own count; the tightest binds all.
                self._mamba_blocks = min(int(limit.group(2)), self._mamba_blocks or 1 << 30)
            stage = (self.server or self.adapter).progress(line)
            # Downloads come before the weights load: a later "x of y GB" line is the engine's own log.
            if stage == "downloading" and self.phase not in ("starting", "downloading"):
                stage = None
            if stage and self.phase != "ready":
                self.phase = stage
                if stage == "downloading" and self.server is not None:
                    self.download_bytes = self.server.download(line) or self.download_bytes
                else:
                    self.download_bytes = None
            try:
                clean = self._redact_output(line, exact_secrets)
            except Exception:
                # A failed scrub must never publish the raw line or stop draining the child.
                continue
            self._tail.append(clean.strip()[-1000:])
            if attempt_log is not None:
                attempt_log.write_redacted(clean)

    def stop(self) -> bool:
        self._cancel.set()
        return self._teardown()

    def _teardown(self) -> bool:
        from utils.process_lifetime import terminate_pid, forget_pid
        with self._lock:
            if self.process is not None:
                exited = self.process.poll()
                if exited is not None and self._attempt_log is not None:
                    self._attempt_log.write_redacted(
                        f"Managed engine exited on its own (code {exited})."
                    )
                graceful = False
                if self.process.stdin is not None:
                    # Closing the pipe asks the launcher to stop its managed server.
                    try:
                        self.process.stdin.close()
                        self.process.wait(timeout = self.server.stop_timeout if self.server else 15)
                        graceful = True
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                if not graceful:
                    terminate_pid(
                        self.process.pid,
                        timeout = self.server.stop_timeout if self.server else 5,
                        owner_verified = True,
                    )
                try:
                    self.process.wait(timeout = 5)
                except subprocess.TimeoutExpired:
                    return False
                if self._guest_environment and not graceful:
                    from .wsl_host import kill_environment
                    kill_environment(self._guest_environment)
                self._guest_environment = None
                forget_pid(self.process.pid)
                if self._reader:
                    self._reader.join(timeout = 2)
                    self._reader = None
                self.process.stdout.close()
                self.process = None
            if self._attempt_log is not None:
                self._attempt_log.write_redacted("Managed engine stopped.")
                self._attempt_log.close()
                self._attempt_log = None
            if self._lease is not None:
                self._lease.__exit__(None, None, None)
                self._lease = None
            if self._workdir is not None:
                import shutil
                shutil.rmtree(self._workdir, ignore_errors = True)
                self._workdir = None
        return True

    def reasoning_fields(
        self,
        enable_thinking = None,
        reasoning_effort = None,
        preserve_thinking = None,
    ) -> dict:
        """Request fields for the template's thinking controls; without a parser thinking stays off."""
        from .llama_cpp import _template_off_alias, reasoning_effort_is_off

        if not self.reasoning_parser:
            return {"chat_template_kwargs": {"enable_thinking": False}}
        kwargs = {}
        if enable_thinking is not None:
            kwargs["enable_thinking"] = bool(enable_thinking)
        elif reasoning_effort is None:
            kwargs["enable_thinking"] = False
        if "enable_thinking" in kwargs:
            # DeepSeek V3.1+ templates read `thinking`; vLLM drops whichever one a template never names.
            kwargs["thinking"] = kwargs["enable_thinking"]
        if preserve_thinking is not None:
            kwargs["preserve_thinking"] = bool(preserve_thinking)
        if enable_thinking is False or (
            enable_thinking is None and reasoning_effort_is_off(reasoning_effort)
        ):
            if off := _template_off_alias(self.served_template or self.thought_template):
                kwargs["reasoning_effort"] = off
                reasoning_effort = None
        fields = {"chat_template_kwargs": kwargs}
        if reasoning_effort is not None:
            # vLLM hands it to the template, which owns the accepted levels.
            fields["reasoning_effort"] = reasoning_effort
        return fields

    def continue_final_message(self, body: dict) -> None:
        body.update(CONTINUATION_FIELDS)
        if self.engine == "sglang" and body.get("messages"):
            *head, last = body["messages"]
            body["messages"] = [*head, sglang_prefill(last, self.opens_thought)]

    def replay_reasoning(
        self,
        messages,
        preserve_thinking = None,
    ):
        """vLLM reads a past turn's thinking from ``reasoning``; SGLang and Studio keep ``reasoning_content``."""
        if self.engine != "vllm" or not (self.reasoning_parser and preserve_thinking):
            return messages
        # Moved, not copied: the context fit prices the whole message, so a copy charges the thought twice.
        return [
            {k: v for k, v in message.items() if k != "reasoning_content"}
            | {"reasoning": message["reasoning_content"]}
            if isinstance(message, dict)
            and message.get("role") == "assistant"
            and isinstance(message.get("reasoning_content"), str)
            and "reasoning" not in message
            else message
            for message in messages
        ]

    def _reply_cap_in_window(
        self,
        messages,
        system_prompt,
        limit,
        params,
        tools = None,
    ):
        """vLLM and SGLang refuse prompt + max_tokens past the window, where llama-server stops at it."""
        try:
            prompt = self.count_tokens(
                messages,
                system_prompt,
                tools = tools,
                enable_thinking = params.get("enable_thinking"),
                reasoning_effort = params.get("reasoning_effort"),
                preserve_thinking = params.get("preserve_thinking"),
            )[0]
        except Exception:
            # An estimate would cut a fitting reply short; the engine judges the cap itself.
            return limit
        return max(1, min(limit, self.context - prompt))

    def _completion_cap_in_window(self, prompt, limit):
        try:
            return max(1, min(limit, self.context - self._tokenize({"prompt": prompt})))
        except Exception:
            return limit

    def _tokenize(self, body):
        with _local_client(30) as client:
            if self.server is not None:

                def post(path, payload):
                    response = client.post(self.base_url + path, headers = self.headers, json = payload)
                    response.raise_for_status()
                    return response.json()

                return int(self.server.count_tokens(post, self.model, body))
            response = client.post(
                self.base_url + "/tokenize",
                headers = self.headers,
                json = {"model": self.model, **body},
            )
            response.raise_for_status()
            return int(response.json()["count"])

    def count_tokens(
        self,
        messages,
        system_prompt = "",
        **kwargs,
    ):
        from .llama_cpp import reasoning_effort_is_off

        if not (self.server or self.adapter).exact_token_count:
            raise RuntimeError("Exact prompt token counting is unavailable for this engine.")
        if system_prompt:
            messages = [{"role": "system", "content": system_prompt}, *messages]
        fields = self.reasoning_fields(
            kwargs.get("enable_thinking"),
            kwargs.get("reasoning_effort"),
            kwargs.get("preserve_thinking"),
        )
        # /tokenize takes template controls only in chat_template_kwargs; /chat/completions moves effort there itself.
        effort = fields.pop("reasoning_effort", None)
        if effort is not None:
            template_kwargs = fields["chat_template_kwargs"]
            template_kwargs["reasoning_effort"] = effort
            template_kwargs.setdefault("enable_thinking", not reasoning_effort_is_off(effort))
        body = {
            "messages": self.replay_reasoning(messages, kwargs.get("preserve_thinking")),
            "add_generation_prompt": True,
            **fields,
        }
        if kwargs.get("tools"):
            body["tools"] = kwargs["tools"]
        if (
            kwargs.get("continue_final_message")
            and messages
            and messages[-1].get("role") == "assistant"
        ):
            # Price what the request sends: SGLang folds the partial's thought into its content.
            self.continue_final_message(body)
        return self._tokenize(body), self.model

    @property
    def prompt_progress(self) -> bool:
        return self.server is not None and self.server.prompt_progress

    def _chat_payload(
        self,
        *,
        messages,
        system_prompt = "",
        perf_callback = None,
        **params,
    ):
        if params.get("tools") or params.get("use_adapter") is not None:
            raise ValueError(
                "Tools and adapter comparisons are not supported by this optional engine profile."
            )
        if params.get("videos"):
            raise ValueError(
                "Video input is not yet supported by the Unsloth managed engine transport."
            )
        from .orchestrator import _encoded_images, InferenceOrchestrator

        request_images = _encoded_images(
            params.get("images") or ([params["image"]] if params.get("image") is not None else []),
            InferenceOrchestrator._pil_to_base64,
        )
        if request_images:
            messages = [dict(message) for message in messages]
            pending = iter(request_images)
            used_placeholders = False
            for message in messages:
                content = message.get("content", "")
                if not isinstance(content, list):
                    continue
                parts = []
                for part in content:
                    if part.get("type") == "image":
                        used_placeholders = True
                        image = next(pending)
                        parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/png;base64," + image},
                            }
                        )
                    else:
                        parts.append(part)
                message["content"] = parts
            if not used_placeholders:
                for message in reversed(messages):
                    if message.get("role") == "user":
                        content = message.get("content", "")
                        parts = (
                            [{"type": "text", "text": content}]
                            if isinstance(content, str)
                            else list(content)
                        )
                        parts.extend(
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/png;base64," + image},
                            }
                            for image in request_images
                        )
                        message["content"] = parts
                        break
        if not self.reasoning_parser and (
            params.get("enable_thinking") or params.get("preserve_thinking")
        ):
            raise ValueError("Reasoning controls are unavailable for this engine profile.")
        from .engine_transport import engine_messages

        messages = self.replay_reasoning(engine_messages(messages), params.get("preserve_thinking"))
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if perf_callback is not None and self.prompt_progress:
            payload["return_progress"] = True
        if system_prompt:
            payload["messages"] = [{"role": "system", "content": system_prompt}, *messages]
        for key in (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
            "seed",
            "stop",
            "logit_bias",
            "response_format",
        ):
            if params.get(key) is not None:
                payload[key] = params[key]
        # -1 or full context leaves no room for the prompt; let the engine budget it.
        limit = params.get("max_new_tokens") or 0
        if limit > 0 and (not self.context or limit < self.context):
            payload["max_tokens"] = (
                self._reply_cap_in_window(messages, system_prompt, limit, params)
                if self.context and not request_images
                else limit
            )
        payload.update(
            self.reasoning_fields(
                params.get("enable_thinking"),
                params.get("reasoning_effort"),
                params.get("preserve_thinking"),
            )
        )
        if params.get("continue_final_message"):
            self.continue_final_message(payload)
        return payload

    def _cancelled(self, cancel_event):
        return lambda: (
            self._cancel.is_set() or (cancel_event is not None and cancel_event.is_set())
        )

    def generate(
        self,
        *,
        messages,
        system_prompt = "",
        cancel_event = None,
        stats_holder = None,
        perf_callback = None,
        **params,
    ):
        from .engine_transport import stream_chat_events

        payload = self._chat_payload(
            messages = messages, system_prompt = system_prompt, perf_callback = perf_callback, **params
        )
        read = self._delta_reader(payload, params, stats_holder, perf_callback)
        for event in stream_chat_events(
            self.base_url, self.headers, payload, self._cancelled(cancel_event)
        ):
            yield from read(event)

    async def stream(
        self,
        *,
        cancel_event = None,
        stats_holder = None,
        perf_callback = None,
        **params,
    ):
        from .engine_transport import chat_events

        payload = await asyncio.to_thread(self._chat_payload, perf_callback = perf_callback, **params)
        read = self._delta_reader(payload, params, stats_holder, perf_callback)
        async with (
            usage_cap.ModelCall(usage_cap.LOCAL, payload) as metered,
            aclosing(
                chat_events(self.base_url, self.headers, payload, self._cancelled(cancel_event))
            ) as events,
        ):
            async for event in events:
                metered.read(event)
                for delta in read(event):
                    yield delta

    def _delta_reader(self, payload, params, stats_holder, perf_callback):
        from .external_provider import StudioTimingClock
        from .llama_cpp import _report_live_llama_timings

        continuing = bool(params.get("continue_final_message"))
        thinking = False
        clock = StudioTimingClock()
        engine_timed = False

        def read(event):
            nonlocal thinking, engine_timed
            if isinstance(event.get("prompt_progress"), dict):
                _report_live_llama_timings(perf_callback, event)
            if stats_holder is not None:
                if isinstance(event.get("timings"), dict):
                    engine_timed = True
                    stats_holder.setdefault("stats", {})["timings"] = event["timings"]
                clock.observe(event)
                if event.get("usage"):
                    stats = stats_holder.setdefault("stats", {})
                    stats["usage"] = event["usage"]
                    # vLLM and SGLang report none; the last usage update covers the whole reply.
                    if not engine_timed:
                        measured = clock.timings(event["usage"])
                        if measured is not None:
                            stats["timings"] = measured
            if event.get("error"):
                error = event["error"] if isinstance(event["error"], dict) else {}
                constrained = payload.get("response_format", {"type": "text"}) != {"type": "text"}
                # vLLM: "Grammar error: ...", SGLang: "Failed to compile json grammar: ...".
                rejected = re.search(r"grammar|schema", str(error.get("message")), re.IGNORECASE)
                if constrained and rejected and str(error.get("code")).startswith("4"):
                    from .grammar_constraint import ResponseFormatError
                    raise ResponseFormatError(error.get("message") or "Invalid response_format.")
                raise RuntimeError("Engine generation failed.")
            for choice in event.get("choices", []):
                if choice.get("finish_reason") and stats_holder is not None:
                    stats_holder.setdefault("stats", {})["finish_reason"] = choice["finish_reason"]
                delta = choice.get("delta", {})
                if continuing:
                    fold_reasoning_into_answer(delta)
                # The parser splits thinking out; <think> markup is what the route's extractor reads.
                reasoning = delta.get("reasoning") or delta.get("reasoning_content")
                if reasoning:
                    yield reasoning if thinking else "<think>" + reasoning
                    thinking = True
                content = delta.get("content")
                if content:
                    yield "</think>" + content.lstrip("\n") if thinking else content
                    thinking = False

        return read
