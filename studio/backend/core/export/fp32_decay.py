# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
import re
from pathlib import Path
from typing import Optional

from loggers import get_logger

logger = get_logger(__name__)

DECAY_PARAMETER_NAMES = ("A_log", "dt_bias")
_LAYER_SUFFIX = re.compile(r"(?:^|\.)(layers\.\d+\..*)$")


def _is_decay_name(name: str) -> bool:
    return name.rsplit(".", 1)[-1] in DECAY_PARAMETER_NAMES


def _layer_suffix(name: str) -> Optional[str]:
    match = _LAYER_SUFFIX.search(name)
    return match.group(1) if match else None


def _checkpoint_shards(checkpoint_dir: Path) -> dict:
    index = checkpoint_dir / "model.safetensors.index.json"
    if index.is_file():
        with open(index, encoding = "utf-8") as handle:
            weight_map = json.load(handle).get("weight_map") or {}
        return {
            name: checkpoint_dir / shard
            for name, shard in weight_map.items()
            if _is_decay_name(name)
        }
    single = checkpoint_dir / "model.safetensors"
    if not single.is_file():
        return {}
    from safetensors import safe_open

    with safe_open(str(single), framework = "pt") as handle:
        return {name: single for name in handle.keys() if _is_decay_name(name)}


def _match_checkpoint_name(live_name: str, names: set, by_suffix: dict) -> Optional[str]:
    if live_name in names:
        return live_name
    # The prefix can be renamed (multimodal wrappers): match the layer path, but only if it is unique.
    suffix = _layer_suffix(live_name)
    candidates = by_suffix.get(suffix) if suffix else None
    return candidates[0] if candidates and len(candidates) == 1 else None


def restore_fp32_decay_parameters(model, checkpoint_path) -> int:
    import torch

    if model is None or not checkpoint_path or not hasattr(model, "named_parameters"):
        return 0
    try:
        if any(getattr(m, "_unsloth_block_swap", None) is not None for m in model.modules()):
            # Block swap keeps its own 16-bit host copies of each layer; leave its layout alone.
            return 0
        candidates = [
            (name, param)
            for name, param in model.named_parameters()
            if _is_decay_name(name)
            and param.dtype in (torch.float16, torch.bfloat16)
            and param.device.type != "meta"
        ]
    except Exception:  # noqa: BLE001
        return 0
    if not candidates:
        return 0
    checkpoint_dir = Path(os.fspath(checkpoint_path))
    if not checkpoint_dir.is_dir():
        return 0
    try:
        shards = _checkpoint_shards(checkpoint_dir)
    except Exception as exc:  # noqa: BLE001
        logger.debug("fp32 decay restore: could not read the checkpoint index: %s", exc)
        return 0
    if not shards:
        return 0
    names = set(shards)
    by_suffix: dict = {}
    for name in names:
        suffix = _layer_suffix(name)
        if suffix:
            by_suffix.setdefault(suffix, []).append(name)

    from safetensors import safe_open

    planned = {}
    for live_name, param in candidates:
        source = _match_checkpoint_name(live_name, names, by_suffix)
        if source is not None:
            planned.setdefault(shards[source], []).append((live_name, param, source))
    restored = 0
    modules = dict(model.named_modules())
    for shard, items in planned.items():
        try:
            with safe_open(str(shard), framework = "pt") as handle:
                for live_name, param, source in items:
                    if handle.get_slice(source).get_dtype() != "F32":
                        continue
                    value = handle.get_tensor(source)
                    if tuple(value.shape) != tuple(param.shape):
                        continue
                    module_name, _, attr = live_name.rpartition(".")
                    module = modules.get(module_name)
                    if module is None or module._parameters.get(attr) is not param:
                        continue
                    module._parameters[attr] = torch.nn.Parameter(
                        value.to(device = param.device), requires_grad = param.requires_grad
                    )
                    restored += 1
        except Exception as exc:  # noqa: BLE001
            logger.debug("fp32 decay restore: skipped %s: %s", shard, exc)
    if restored:
        logger.info(
            "Kept %d fp32 linear-attention decay parameter(s) (A_log / dt_bias) from the checkpoint",
            restored,
        )
    return restored
