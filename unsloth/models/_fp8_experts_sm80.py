# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Keep the block-FP8 MoE experts of an FP8 checkpoint in FP8 on sm80 / sm86 (A100, A10, RTX 30xx).

Below sm89 transformers 5.x sets `dequantize = True` on every FP8 checkpoint, so all FP8 weights are
expanded to 16-bit at load: the routed experts of Qwen4-35B-A3B-FP8 alone grow from ~32 GB to ~64 GB.
unsloth_zoo's fused W8A16 grouped GEMM already decodes e4m3 codes in software on sm80 / sm86
(`moe_fp8_grouped`, exact for every finite code), so frozen FP8 expert stacks can stay FP8 there.

Only checkpoints whose FP8 tensors are all routed-expert weights (or `modules_to_convert` embeddings,
which transformers' FP8Embedding decodes per looked-up row) qualify: dense FP8Linear layers need FP8
matmul hardware, so any other FP8 tensor keeps the old whole-model dequantize.

Opt in with UNSLOTH_FP8_EXPERTS_KEEP_SM80=1. It is a memory lever, not a speed one: on an A100 the
software-decoding kernel is slower than bf16 grouped_mm at small token counts (tiny Qwen4-MoE, 64 experts,
512 tokens per step: 0.17-0.29 vs 0.145-0.149 s per step, 30% less memory after load), so the default stays the
16-bit dequantize. Use it when the 16-bit experts would not fit (Qwen4-35B-A3B-FP8: ~64 GB of bf16 experts).
"""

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
    """True when every block-scaled FP8 weight in the checkpoint index is a routed expert (or a listed embedding)."""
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
    """Whether this FP8 checkpoint's experts can stay FP8 on the current sm80 / sm86 GPU."""
    try:
        if not _env_on(_ENV):
            return False
        # load_in_16bit / dequantize ask for 16-bit weights; a caller's quantization_config replaces the checkpoint's.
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
    """While active, transformers' FP8 quantizer keeps a pre-quantized checkpoint FP8 below sm89."""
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
