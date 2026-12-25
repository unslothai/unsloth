# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import threading
from collections import Counter
from typing import Any, Optional

LORA_BASE_PRECISION_LOAD_KWARGS: dict[str, dict[str, Any]] = {
    "fp8": {"load_in_4bit": False, "load_in_fp8": True},
    "fp8_block": {"load_in_4bit": False, "load_in_fp8": "block"},
    "fp8_block_experts": {"load_in_4bit": False, "load_in_fp8": "block"},
    "fp8_lora": {"load_in_4bit": False, "float8_training": "fp8_lora"},
    "nvfp4": {"load_in_4bit": "nvfp4"},
    "mxfp4": {"load_in_4bit": "mxfp4"},
}

# load_in_fp8 alone keeps a 16-bit MoE's routed-expert stacks in 16 bit; this env var opts them into block FP8.
LORA_BASE_PRECISION_ENV: dict[str, dict[str, str]] = {
    "fp8_block_experts": {"UNSLOTH_MOE_EXPERTS_QUANTIZE": "fp8_block"},
}


def _zoo_expert_formats() -> tuple:
    try:
        from unsloth_zoo.packed_experts import EXPERTS_QUANTIZE_FORMATS
    except ImportError:
        return ()
    return tuple(EXPERTS_QUANTIZE_FORMATS)


def lora_base_precision_env(precision: str) -> dict[str, str]:
    env = LORA_BASE_PRECISION_ENV.get(precision, {})
    fmt = env.get("UNSLOTH_MOE_EXPERTS_QUANTIZE")
    if fmt is not None and fmt not in _zoo_expert_formats():
        raise RuntimeError(
            f"lora_base_precision '{precision}' needs a newer unsloth_zoo with {fmt} routed experts. "
            "Update with `unsloth studio update`, or pick 'fp8_block'."
        )
    return dict(env)


# Full Finetuning: the float8_training recipe Core trains the Linear layers with.
FULL_FINETUNING_PRECISION_RECIPES: dict[str, str] = {"int8": "int8"}


def full_finetuning_precision_load_kwargs(precision: str) -> dict[str, Any]:
    """from_pretrained kwargs for a Full Finetuning precision; raises when the installed Core lacks it."""
    recipe = FULL_FINETUNING_PRECISION_RECIPES[precision]
    try:
        from unsloth.models.float8_training import resolve_float8_training
        resolved = resolve_float8_training(recipe)
    except (ImportError, ValueError):
        resolved = None
    if resolved is None:
        raise RuntimeError(
            f"full_finetuning_precision '{precision}' needs a newer Unsloth with float8_training = "
            f"'{recipe}'. Update with `unsloth studio update`, or pick 'default'."
        )
    return {"float8_training": recipe}


def core_has_int8_full_finetuning() -> bool:
    """Whether the installed Core ships the int8 full finetuning kernels. Torch-free: a file check, since
    importing unsloth would load torch on a polled status route."""
    import importlib.util

    try:
        spec = importlib.util.find_spec("unsloth")
    except (ImportError, ValueError):
        return False
    for root in (spec.submodule_search_locations or []) if spec else []:
        if os.path.isfile(os.path.join(root, "kernels", "int8_training.py")):
            return True
    return False


# Matched by class name so torchao need not be imported.
_MODULE_MARKERS = (
    "FakeQuantized",
    "Float8",
    "NVFP4",
    "Mxfp4",
    "MXFP4",
    "Fp8",
    "FP8",
    "Int8Training",
)


def low_precision_module_counts(model: Any) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for module in model.modules():
        name = type(module).__name__
        if "_unsloth_fp8_lora" in getattr(module, "__dict__", {}):
            # fp8_lora keeps the base class; get_peft_model sets this attribute.
            counts[f"{name}[fp8_lora]"] += 1
            continue
        if any(marker in name for marker in _MODULE_MARKERS):
            counts[name] += 1
            continue
        weight = getattr(module, "weight", None)
        weight_type = type(weight).__name__ if weight is not None else ""
        dtype = str(getattr(weight, "dtype", ""))
        if any(marker in weight_type for marker in _MODULE_MARKERS):
            counts[f"{name}[{weight_type}]"] += 1
        elif "float8" in dtype:
            counts[f"{name}[{dtype.replace('torch.', '')}]"] += 1
    return dict(counts)


# lora_base_precision choices that ask Core for load_in_fp8; an FP8 layer shows under one of these names.
_LOAD_IN_FP8_PRECISIONS = ("fp8", "fp8_block", "fp8_block_experts")
_FP8_COUNT_MARKERS = ("Float8", "FP8", "Fp8", "float8")


def _quant_config_dict(quant: Any) -> dict:
    if isinstance(quant, dict):
        return quant
    to_dict = getattr(quant, "to_dict", None)
    if callable(to_dict):
        try:
            return dict(to_dict())
        except Exception:
            pass
    return {"quant_method": getattr(quant, "quant_method", None)}


def _checkpoint_quant_config(model: Any) -> Optional[dict]:
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", None)
    quant = getattr(config, "quantization_config", None) or getattr(
        text_config, "quantization_config", None
    )
    return _quant_config_dict(quant) if quant else None


def _describe_quant(quant: dict) -> str:
    method = quant.get("quant_method")
    method = str(getattr(method, "value", method) or "unknown").lower()
    algo = quant.get("quant_algo") or (quant.get("quantization") or {}).get("quant_algo")
    return f"{method} ({algo})" if algo else method


def fp8_not_applied_warning(precision: Any, model: Any, counts: dict) -> Optional[str]:
    """The run warning when FP8 base precision converted no layer: Core keeps a checkpoint that is already
    quantized (bitsandbytes, MXFP4, NVFP4, GPTQ...) in its own format and only prints it to the log."""
    if precision not in _LOAD_IN_FP8_PRECISIONS or model is None:
        return None
    if any(marker in name for name in counts for marker in _FP8_COUNT_MARKERS):
        return None
    config = getattr(model, "config", None)
    name = getattr(config, "_name_or_path", None) or "this model"
    quant = _checkpoint_quant_config(model)
    if quant is not None:
        return (
            f"FP8 base precision was not applied: {name} is already quantized as {_describe_quant(quant)}, "
            "and only 16-bit checkpoints are converted to FP8. It trains in its own format instead. "
            "For FP8, pick the model's 16-bit (bf16) checkpoint."
        )
    return f"FP8 base precision was not applied: Unsloth converted no layer of {name} to FP8."


_FP8_LORA_KERNELS = "unsloth.kernels.fp8_lora"


def fp8_lora_gemm_summary(
    stats: Optional[dict] = None, compiled: bool = False
) -> Optional[tuple[str, bool]]:
    """(log line, warn) from Core's counters in the already imported kernel module; never imports torch or Unsloth.
    compiled: warn when no base GEMM was counted."""
    if stats is None:
        import sys

        module = sys.modules.get(_FP8_LORA_KERNELS)
        # Older Core leaves some 16-bit fallback paths uncounted and would read as all fp8.
        if getattr(module, "FP8_LORA_STATS_VERSION", 0) < 2:
            return None
        stats = getattr(module, "FP8_LORA_STATS", None)
    if not isinstance(stats, dict):
        return None
    try:
        fwd, dgrad = int(stats.get("fwd", 0)), int(stats.get("dgrad", 0))
        fwd_16, dgrad_16 = int(stats["fwd_16bit"]), int(stats["dgrad_16bit"])
    except (KeyError, TypeError, ValueError):
        return None
    fp8, fallback = fwd + dgrad, fwd_16 + dgrad_16
    if fp8 + fallback == 0:
        return "FP8 LoRA: no base GEMM was counted", compiled
    line = (
        f"FP8 LoRA base GEMMs: fp8 forward {fwd}, backward {dgrad}; "
        f"16-bit fallbacks forward {fwd_16}, backward {dgrad_16} "
        "(counted GEMMs only: compiled code, CUDA graph replays and fused kernels reading the weight "
        "directly are partly uncounted)"
    )
    return line, fallback > 0 or fp8 == 0


LORA_PRECISION_CHOICES = ("fp8_lora", "gguf_int8_base")
_PROBE_MARKER = "STUDIO_LORA_PRECISION "
_PROBE_TIMEOUT_S = 300.0
_probe_lock = threading.Lock()
_probe_result: Optional[dict[str, dict[str, Any]]] = None
_probe_thread: Optional[threading.Thread] = None


def _verdict(ok: Any, reason: Any) -> dict[str, Any]:
    if ok:
        return {"supported": True, "reason": None}
    return {"supported": False, "reason": (str(reason).strip() or None) if reason else None}


def core_lora_precision_verdicts(
    precision: Any,
    legacy_fp8: Any,
    legacy_int8: Any,
    device: Optional[int] = None,
) -> dict[str, dict[str, Any]]:
    """unsloth.precision's fp8_lora_available / int8_lora_available for ``device`` when Core ships them, else Core's
    load-time checks: ``legacy_fp8()`` raises its ValueError refusal, ``legacy_int8()`` returns None or why not."""
    out: dict[str, dict[str, Any]] = {}
    fp8 = getattr(precision, "fp8_lora_available", None)
    if callable(fp8):
        out["fp8_lora"] = _verdict(*fp8(device))
    else:
        try:
            legacy_fp8()
            out["fp8_lora"] = _verdict(True, None)
        except ValueError as exc:
            out["fp8_lora"] = _verdict(False, exc)
    int8 = getattr(precision, "int8_lora_available", None)
    if callable(int8):
        out["gguf_int8_base"] = _verdict(*int8(device))
    else:
        reason = legacy_int8()
        out["gguf_int8_base"] = _verdict(reason is None, reason)
    return out


def merge_gpu_verdicts(per_gpu: list[dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Refused only when every visible GPU refuses: training may select any of them (gpu_ids)."""
    out: dict[str, dict[str, Any]] = {}
    for verdicts in per_gpu:
        for choice, verdict in verdicts.items():
            if choice not in out or (verdict["supported"] and not out[choice]["supported"]):
                out[choice] = verdict
    return out


def _probe_main() -> None:
    """Child process entry: Core is imported here, never in the server."""
    import json

    result: dict = {}
    try:
        import torch
        if torch.cuda.is_available():
            import unsloth  # noqa: F401 -- Core's import-time setup, as the training worker does
            import unsloth.precision as precision

            def legacy_fp8():
                from unsloth.models.float8_training import resolve_fp8_lora
                torch.cuda.set_device(index)
                resolve_fp8_lora("fp8_lora")

            def legacy_int8():
                from unsloth.kernels.int8_lora import int8_lora_supported
                return int8_lora_supported(torch.device("cuda", index))

            per_gpu = []
            for index in range(torch.cuda.device_count()):
                # By index, not set_device: that opens a CUDA context, which fails on a GPU a chat model has filled.
                per_gpu.append(
                    core_lora_precision_verdicts(precision, legacy_fp8, legacy_int8, index)
                )
            result = merge_gpu_verdicts(per_gpu)
    except Exception as exc:  # noqa: BLE001 -- unknown, never a refusal
        result = {"_error": f"{type(exc).__name__}: {exc}"[:500]}
    print(_PROBE_MARKER + json.dumps(result), flush = True)


def parse_probe_output(stdout: str) -> dict[str, dict[str, Any]]:
    """Empty (unknown) when the probe printed no verdict, failed, or printed garbage."""
    import json

    for line in reversed((stdout or "").splitlines()):
        if line.startswith(_PROBE_MARKER):
            try:
                data = json.loads(line[len(_PROBE_MARKER) :])
            except ValueError:
                return {}
            return {
                k: _verdict(v.get("supported"), v.get("reason"))
                for k, v in data.items()
                if k in LORA_PRECISION_CHOICES and isinstance(v, dict)
            }
    return {}


def _run_probe() -> dict[str, dict[str, Any]]:
    import subprocess
    import sys

    from utils.child_stdio import utf8_child_env

    backend = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    code = (
        "import sys; sys.path.insert(0, %r); from core.training.low_precision import _probe_main; _probe_main()"
        % backend
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = _PROBE_TIMEOUT_S,
            # No argument on purpose: it also drops a stale Xet-shim GPU-init override (probe would read stubs).
            env = {**utf8_child_env(), "UNSLOTH_DISABLE_STATISTICS": "1"},
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    return parse_probe_output(proc.stdout)


def lora_precision_support(start: bool = True) -> Optional[dict[str, dict[str, Any]]]:
    """{choice: {"supported", "reason"}} from Core, or None until the background probe answers."""
    global _probe_thread, _probe_result
    if _probe_result is not None or not start:
        return _probe_result
    with _probe_lock:
        if _probe_result is None and (_probe_thread is None or not _probe_thread.is_alive()):

            def _work():
                global _probe_result
                _probe_result = _run_probe()

            _probe_thread = threading.Thread(target = _work, name = "lora-precision-probe", daemon = True)
            _probe_thread.start()
    return _probe_result


def wait_for_lora_precision_support(timeout_s: float = 30.0) -> None:
    """Block until Core has answered, starting the probe if nothing has asked yet; an unknown verdict stays unknown
    after ``timeout_s`` and Core's own load-time check decides."""
    if lora_precision_support() is None and _probe_thread is not None:
        _probe_thread.join(timeout_s)
