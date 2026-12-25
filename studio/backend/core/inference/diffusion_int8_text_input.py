# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keep an int8 denoiser's text projection in floating point (``FamilyProfile.int8_float_input``).

FLUX.2 klein reads Qwen3 hidden states whose few massive channels set the int8 scale of the whole token, so the other
channels share a handful of the 255 steps. torchao builds only: the native W8A8 of Turing and ROCm keeps the layer int8."""

from __future__ import annotations

import os
from typing import Any, Optional

FLOAT_TEXT_INPUT_ENV = "UNSLOTH_DIFFUSION_INT8_FLOAT_TEXT_INPUT"


def _float_inputs(scheme: Optional[str], family: Optional[str]) -> dict[str, int]:
    """Linear name to input width; empty for other schemes or with the switch off."""
    return {} if _switched_off() else _family_rows(scheme, family)


def _switched_off() -> bool:
    raw = (os.environ.get(FLOAT_TEXT_INPUT_ENV) or "").strip().lower()
    return raw in ("0", "off", "false", "no")


def _family_rows(scheme: Optional[str], family: Optional[str]) -> dict[str, int]:
    if scheme != "int8":
        return {}
    from .family_profile import profile_table
    return dict(profile_table("int8_float_input").get(str(family or "").strip().lower(), ()))


def cache_key_parts(scheme: Optional[str], family: Optional[str]) -> dict:
    """Only the switched-off build gets its own key: builds cached before this layer was kept still load."""
    return {"int8_float_input": False} if _switched_off() and _family_rows(scheme, family) else {}


def without_float_inputs(filter_fn: Any, scheme: str, family: Optional[str]) -> Any:
    """``filter_fn`` of a load-time int8 build, minus those Linears (also as the ``base_layer`` of a LoRA wrapper)."""
    keep = _float_inputs(scheme, family)
    if not keep:
        return filter_fn

    def wanted(module: Any, fqn: str) -> bool:
        width = keep.get(fqn.removesuffix(".base_layer"))
        if width is not None and getattr(module, "in_features", None) == width:
            return False
        return filter_fn(module, fqn)

    return wanted


def _unpacked_weight(module: Any) -> Any:
    from .diffusion_convrot import (
        build_convrot_hadamard,
        is_rotated_linear,
        rotate_convrot_activation,
    )

    stored = module.weight
    weight = stored.qdata.float().mul_(stored.scale.float())
    if is_rotated_linear(module):
        # the Hadamard is symmetric and orthogonal: rotating a second time undoes it
        group = int(module.convrot_groupsize)
        h = build_convrot_hadamard(group, device = weight.device, dtype = weight.dtype)
        weight = rotate_convrot_activation(weight, h, group)
    return weight.to(stored.dtype)


def unpack_float_inputs(
    transformer: Any,
    scheme: str,
    family: Optional[str],
    logger: Any = None,
) -> int:
    """Turn those Linears of a loaded int8 file into plain bf16 ones and return their count. Hosted and cached files
    quantise them and stay valid. Call before padding, pinning and kernels."""
    import torch

    from .diffusion_int8_fused import _plain_int8_weight

    done = 0
    for name, width in _float_inputs(scheme, family).items():
        try:
            module = transformer.get_submodule(name)
            if module.in_features != width or not _plain_int8_weight(module.weight):
                continue
            with torch.no_grad():
                weight = _unpacked_weight(module)
            plain = torch.nn.Linear(width, weight.shape[0], bias = False, device = "meta")
            plain.weight = torch.nn.Parameter(weight, requires_grad = False)
            plain.bias = module.bias
            parent, _, leaf = name.rpartition(".")
            setattr(transformer.get_submodule(parent), leaf, plain.train(module.training))
            done += 1
        except Exception as exc:  # noqa: BLE001 - accuracy only: that layer runs as stored
            if logger is not None:
                logger.warning("diffusion.int8_text_input: %s stays int8 (%s)", name, exc)
            continue
        if logger is not None:
            logger.info(
                "diffusion.int8_text_input: %s takes its input unrounded (%s=0 keeps int8)",
                name,
                FLOAT_TEXT_INPUT_ENV,
            )
    return done
