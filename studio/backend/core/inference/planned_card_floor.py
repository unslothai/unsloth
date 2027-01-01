# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A pipeline without weights, built from its configs, for the load's own question what a card must hold at once."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, Iterable, Optional

from loggers import get_logger

logger = get_logger(__name__)

# The least a Linear takes, as a part of its values: 4 bits in a pipeline, and a GGUF can be smaller.
_LEAST_BYTES_PER_VALUE = {"pipeline": 0.5}
_LEAST_BYTES_IN_A_GGUF = 0.25
# The denoiser reads their last layer, so no load drops any (see diffusion_te_truncate).
_READ_TO_THE_LAST_LAYER = ("T5EncoderModel", "UMT5EncoderModel")


def part_classes(folder: Path) -> dict[str, tuple[str, Any]]:
    """The class of each part, imported as a load imports it: two threads that are first in diffusers at the same
    time break it for the whole process."""
    from utils.lean_media_imports import install_lean_media_imports
    from utils.torch_warmup import diffusers_import_window

    from .diffusion_cast_cache import _load_class

    index = json.loads((folder / "model_index.json").read_text(encoding = "utf-8"))
    parts = {
        name: spec
        for name, spec in index.items()
        if isinstance(spec, (list, tuple))
        and len(spec) == 2
        and all(isinstance(part, str) for part in spec)
    }
    install_lean_media_imports()
    with diffusers_import_window(logger):
        return {name: (spec[0], _load_class(*spec)) for name, spec in parts.items()}


def _module(library: str, cls: Any, config: Path) -> Any:
    import torch

    if not isinstance(cls, type) or not issubclass(cls, torch.nn.Module):
        return None
    values = json.loads(config.read_text(encoding = "utf-8"))
    with torch.device("meta"):
        # Something that wraps torch.empty hides it from this context, and the weights would take real RAM.
        if not torch.nn.Linear(1, 1).weight.is_meta:
            return None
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
    nothing where a load can drop them, and those of the denoiser as the smallest format, unless it runs in full size."""
    import torch

    from .diffusion_memory import CARD_BYTES_ATTR

    components: dict[str, Any] = {}
    for name, (library, cls) in part_classes(folder).items():
        config = folder / name / "config.json"
        if name in unused or not config.is_file():
            continue
        try:
            module = _module(library, cls, config)
        except Exception as exc:  # noqa: BLE001 -- needs values, or another version's class
            logger.debug("video.card_floor: %s left out: %r", name, exc)
            continue
        if module is None:
            continue
        components[name] = module = module.to(_component_dtype(name, torch_dtype))
        if name.startswith("text_encoder"):
            part = _LEAST_BYTES_PER_VALUE["pipeline"] * (cls.__name__ in _READ_TO_THE_LAST_LAYER)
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


def _configs(folder: Path) -> list[Path]:
    return sorted([folder / "model_index.json", *folder.glob("*/config.json")], key = Path.as_posix)


def copied_configs(folder: Path) -> tempfile.TemporaryDirectory:
    """For a thread that outlives ``folder``."""
    copy = tempfile.TemporaryDirectory(prefix = "unsloth-configs-")
    for path in _configs(folder):
        to = Path(copy.name) / path.relative_to(folder)
        to.parent.mkdir(exist_ok = True)
        to.write_bytes(path.read_bytes())
    return copy


def configs_digest(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in _configs(folder):
        digest.update(
            path.relative_to(folder).as_posix().encode() + b"\0" + path.read_bytes() + b"\0"
        )
    return digest.hexdigest()
