# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Speed LoRAs for image models also change norms (``.diff``) and biases (``.diff_b``): base + strength * change."""

from __future__ import annotations

import re
from typing import Any, Optional

from loggers import get_logger

from . import video_lora_diffs as shared

logger = get_logger(__name__)

# {"adapters": {name: {parameter: change}}, "originals": {parameter: value without LoRAs}}
_STATE_ATTR = "_unsloth_lora_changes"
_SUFFIXES = {".diff": "weight", ".diff_b": "bias"}
FLUX2_FAMILIES = ("flux.2-klein", "flux.2-dev")
FAMILIES = ("qwen-image-2.1", "krea-2", *FLUX2_FAMILIES)
_FLUX2_NORM = re.compile(
    r"^(?:double_blocks\.(\d+)\.(img|txt)_attn|single_blocks\.(\d+))\.norm\.(query|key)_norm$"
)


def _strip(key: str) -> str:
    from .diffusion_lora_files import _strip as strip
    return strip(key)


def is_change(key: str) -> bool:
    return key.endswith(tuple(_SUFFIXES))


def _krea2_name(module: str, leaf: str) -> Optional[str]:
    from .diffusion_single_file_converters import krea2_checkpoint_to_diffusers
    try:
        return next(iter(krea2_checkpoint_to_diffusers({f"{module}.{leaf}": None})))
    except (ValueError, AttributeError):
        return None


def parameter_name(key: str, family: Optional[str]) -> Optional[str]:
    """The norm or bias of this family's model that an entry changes; None for anything else."""
    suffix = next((s for s in _SUFFIXES if key.endswith(s)), None)
    if suffix is None:
        return None
    module, leaf = _strip(key)[: -len(suffix)], _SUFFIXES[suffix]
    if family == "krea-2":
        if leaf == "bias":
            return _krea2_name(module, "bias")
        return _krea2_name(module.removesuffix(".scale"), "scale")
    if family == "qwen-image-2.1":
        is_norm = "norm" in module.rpartition(".")[2]
        return f"{module}.{leaf}" if leaf == "bias" or is_norm else None
    if family in FLUX2_FAMILIES:
        hit = _FLUX2_NORM.match(module) if leaf == "weight" else None
        if hit is None:
            return None
        double, stream, single, part = hit.groups()
        added = "added_" if stream == "txt" else ""
        block = f"transformer_blocks.{double}" if double else f"single_transformer_blocks.{single}"
        return f"{block}.attn.norm_{added}{part[0]}.weight"
    return None


def split(root: Any, state: dict, name: str, family: Optional[str]) -> tuple[dict, dict]:
    """(changes by parameter name, the rest); raises when Studio cannot apply an entry."""
    from .diffusion_lora import LoraSelectionError

    names = {key: parameter_name(key, family) for key in state if is_change(key)}
    unknown = [key for key, parameter in names.items() if parameter is None]
    if unknown:
        raise LoraSelectionError(shared.unknown_parts(name, unknown, "image"))
    changes = {parameter: state[key] for key, parameter in names.items()}
    try:
        shared.check(root, {n: [(value, 1.0)] for n, value in changes.items()}, "image model")
    except ValueError as exc:
        raise LoraSelectionError(f"{name}: {exc}") from exc
    return changes, {key: value for key, value in state.items() if key not in names}


def _state(pipe: Any) -> Optional[dict]:
    return getattr(pipe, "__dict__", {}).get(_STATE_ATTR)


def held(pipe: Any) -> bool:
    return bool(_state(pipe))


def attach(pipe: Any, name: str, changes: dict) -> None:
    """Holds the changes; ``set_weights`` applies them."""
    state = pipe.__dict__.setdefault(_STATE_ATTR, {"adapters": {}, "originals": {}})
    for parameter in changes:
        if parameter not in state["originals"]:
            value = shared._parameter(pipe.transformer, parameter).data
            state["originals"][parameter] = value.detach().to("cpu", copy = True)
    state["adapters"][name] = changes
    logger.info("diffusion.lora: %s also changes %d norm(s) and bias(es)", name, len(changes))


def set_weights(pipe: Any, weights: dict) -> bool:
    """Writes original + strength * change into every copy of each parameter; at 0 the original's own bits."""
    import torch

    state = _state(pipe)
    if not state:
        return False
    from . import diffusion_gguf_dense_cache

    root = pipe.transformer
    out = []
    for name, original in state["originals"].items():
        param = shared._parameter(root, name)
        if param is None or param.is_meta:
            raise ValueError(f"{name} is not in memory, so the LoRA cannot change it")
        terms = [
            (changes[name], float(weights.get(adapter, 0.0)))
            for adapter, changes in state["adapters"].items()
            if name in changes
        ]
        out.append((param, shared._changed(name, original, terms)))
    write = shared.every_copy(root)
    with torch.inference_mode():
        for param, value in out:
            write(param, value)
    diffusion_gguf_dense_cache.invalidate(root)
    return True


def remove(pipe: Any) -> None:
    if held(pipe):
        set_weights(pipe, {})
        pipe.__dict__.pop(_STATE_ATTR, None)


def drop_unread_factors(state: dict, family: Optional[str], name: str) -> dict:
    """Some Krea-2 files hold LoRA factors for norms and modulation tables, which no loader reads: left out, named."""
    if family != "krea-2":
        return state
    unread = [k for k in state if _KREA2_UNREAD.search(_strip(k))]
    if not unread:
        return state
    stems = {_KREA2_UNREAD.search(_strip(k)).group(1) for k in unread}
    logger.warning(
        "diffusion.lora: %s holds LoRA factors for %d norm and modulation table(s) (%s); LoRA factors apply to "
        "layers only, so they are left out",
        name,
        len(stems),
        shared._shown(stems),
    )
    return {k: v for k, v in state.items() if k not in set(unread)}


_KREA2_UNREAD = re.compile(
    r"^((?:blocks|txtfusion\.(?:layerwise|refiner)_blocks)\.\d+\.(?:attn\.qknorm\.[qk]norm|mod))"
    r"\.(?:lora_(?:A|B|down|up)\.weight|alpha)$"
)
