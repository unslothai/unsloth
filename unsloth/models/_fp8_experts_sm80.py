# SPDX-License-Identifier: AGPL-3.0-only

"""Below sm89 transformers dequantizes every FP8 checkpoint; this opt-in keeps frozen MoE experts FP8."""

import contextlib
import contextvars
import functools
import os

import torch

__all__ = [
    "fp8_experts_stay_fp8_below_sm89",
    "keep_fp8_experts_below_sm89",
    "patch_fp8_quantizer_keep_experts",
    "FP8_EXPERTS_SM80_STATS",
]

_ENV = "UNSLOTH_FP8_EXPERTS_KEEP_SM80"
_ACTIVE = contextvars.ContextVar("unsloth_fp8_experts_keep_sm80", default = False)
FP8_EXPERTS_SM80_STATS = {"kept": 0}
_SCALE_SUFFIXES = (".weight_scale_inv", "_scale_inv")


def _env_off(name, default = "1"):
    return os.environ.get(name, default).strip().lower() in ("0", "false", "off", "no", "dequant")


def _env_on(name):
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "on", "yes")


def _quant_dict(config):
    quant = getattr(config, "quantization_config", None)
    if quant is None:
        quant = getattr(getattr(config, "text_config", None), "quantization_config", None)
    if quant is not None and not isinstance(quant, dict):
        quant = getattr(quant, "to_dict", lambda: None)()
    return quant if isinstance(quant, dict) else None


def _fp8_weights_are_experts_only(weight_map, convert = ()):
    if not isinstance(weight_map, dict):
        return False
    convert = tuple(c for c in (convert or ()) if isinstance(c, str) and c)
    experts = 0
    for key in weight_map:
        suffix = next((s for s in _SCALE_SUFFIXES if key.endswith(s)), None)
        if suffix is None:
            continue
        weight = key[: -len(suffix)]
        if ".experts." in weight or weight.endswith(".experts"):
            experts += 1
            continue
        if any(c in weight for c in convert):
            continue
        return False
    return experts > 0


def fp8_experts_stay_fp8_below_sm89(
    model_config,
    weight_map,
    *,
    dtype = None,
    load_in_4bit = False,
    load_in_8bit = False,
    full_finetuning = False,
    fast_inference = False,
    quantization_config = None,
    device_index = None,
    load_in_16bit = False,
    dequantize = False,
):
    try:
        if not _env_on(_ENV):
            return False
        # load_in_16bit / dequantize ask for 16-bit weights; quantization_config replaces the checkpoint's.
        if (
            load_in_4bit
            or load_in_8bit
            or load_in_16bit
            or full_finetuning
            or fast_inference
            or dequantize
            or quantization_config is not None
        ):
            return False
        if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
            return False
        index = torch.cuda.current_device() if device_index is None else device_index
        if not ((8, 0) <= tuple(torch.cuda.get_device_capability(index)) < (8, 9)):
            return False
        # The fused W8A16 kernel computes in bf16 and is the only path that reads FP8 codes on sm80.
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype, None)
        if dtype is not None and dtype != torch.bfloat16:
            return False
        if _env_off("UNSLOTH_MOE_FP8_FUSED", "auto") or _env_off("UNSLOTH_MOE_FP8_FUSED_SM80"):
            return False
        try:
            from unsloth_zoo.temporary_patches import moe_fp8_grouped  # noqa: F401
        except Exception:
            return False
        quant = _quant_dict(model_config)
        if quant is None:
            return False
        method = quant.get("quant_method", "")
        if str(getattr(method, "value", method)).lower() != "fp8" or quant.get("dequantize"):
            return False
        block = quant.get("weight_block_size")
        if not (isinstance(block, (list, tuple)) and len(block) == 2):
            return False
        # A callable index is read only here, so loads that fail a cheap check above never touch the Hub.
        if callable(weight_map):
            weight_map = weight_map()
        return _fp8_weights_are_experts_only(weight_map, quant.get("modules_to_convert") or ())
    except Exception:
        return False


@contextlib.contextmanager
def keep_fp8_experts_below_sm89(active):
    if not active:
        yield
        return
    patch_fp8_quantizer_keep_experts()
    token = _ACTIVE.set(True)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def patch_fp8_quantizer_keep_experts():
    try:
        from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer
    except Exception:
        return False
    original = FineGrainedFP8HfQuantizer.validate_environment
    if getattr(original, "_unsloth_keep_fp8_experts", False):
        return True

    @functools.wraps(original)
    def validate_environment(self, *args, **kwargs):
        config = self.quantization_config
        before = bool(getattr(config, "dequantize", False))
        result = original(self, *args, **kwargs)
        # transformers flips dequantize below sm89; undo only that flip, only for a vetted pre-quantized load.
        if (
            _ACTIVE.get()
            and not before
            and getattr(self, "pre_quantized", False)
            and getattr(config, "dequantize", False)
            and torch.cuda.is_available()
            and (8, 0) <= tuple(torch.cuda.get_device_capability()) < (8, 9)
        ):
            config.dequantize = False
            FP8_EXPERTS_SM80_STATS["kept"] += 1
        return result

    validate_environment._unsloth_keep_fp8_experts = True
    validate_environment._unsloth_original = original
    FineGrainedFP8HfQuantizer.validate_environment = validate_environment
    return True
