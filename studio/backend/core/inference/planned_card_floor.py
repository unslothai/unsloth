# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A pipeline without weights, built from its configs, for the load's own question what a card must hold at once."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Optional

from loggers import get_logger

logger = get_logger(__name__)

# The least a Linear takes, as a part of its values: 4 bits in a pipeline, and a GGUF can be smaller.
_LEAST_BYTES_PER_VALUE = {"pipeline": 0.5}
_LEAST_BYTES_IN_A_GGUF = 0.25


def _module(library: str, class_name: str, config: Path) -> Any:
    import torch

    from .diffusion_cast_cache import _load_class

    cls = _load_class(library, class_name)
    if not isinstance(cls, type) or not issubclass(cls, torch.nn.Module):
        return None
    values = json.loads(config.read_text(encoding = "utf-8"))
    with torch.device("meta"):
        if library != "transformers":
            return cls.from_config(values)
        module = cls(cls.config_class.from_dict(values))
        # A head tied to the embedding is one tensor.
        module.tie_weights()
        return module


def _component_dtype(name: str, dtype: Any) -> Any:
    return dtype.get(name, dtype["default"]) if isinstance(dtype, dict) else dtype


def least_pipeline(
    folder: Path, *, kind: str, torch_dtype: Any, dense_denoiser: bool, unused: Iterable[str]
) -> Optional[Any]:
    """Never more than the load holds: a part that cannot be built is left out, the layers of a text encoder count as
    nothing, as a load can drop them, and those of the denoiser as the smallest format, unless it runs in full size."""
    import torch

    from .diffusion_memory import CARD_BYTES_ATTR

    index = json.loads((folder / "model_index.json").read_text(encoding = "utf-8"))
    components: dict[str, Any] = {}
    for name, spec in index.items():
        config = folder / name / "config.json"
        if name in unused or not isinstance(spec, (list, tuple)) or len(spec) != 2:
            continue
        if not all(isinstance(part, str) for part in spec) or not config.is_file():
            continue
        try:
            module = _module(*spec, config)
        except Exception as exc:  # noqa: BLE001 -- needs values, or another version's class
            logger.debug("video.card_floor: %s left out: %r", name, exc)
            continue
        if module is None:
            continue
        components[name] = module = module.to(_component_dtype(name, torch_dtype))
        if name.startswith("text_encoder"):
            part = 0.0
        elif name.startswith("transformer") and not dense_denoiser:
            part = _LEAST_BYTES_PER_VALUE.get(kind, _LEAST_BYTES_IN_A_GGUF)
        else:
            continue
        for layer in module.modules():
            if isinstance(layer, torch.nn.Linear):
                least = max(1, int(layer.weight.numel() * part))
                setattr(layer.weight, CARD_BYTES_ATTR, least)
    if not components:
        return None
    return type("PipelineWithoutWeights", (), {"components": components, **components})()


def configs_digest(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted([folder / "model_index.json", *folder.glob("*/config.json")]):
        digest.update(str(path.relative_to(folder)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()
