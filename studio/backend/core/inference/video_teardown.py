# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Any


def _is_components_manager(obj: Any) -> bool:
    return type(obj).__name__ == "ComponentsManager"


def _holds_module(value: Any) -> bool:
    import torch

    if isinstance(value, torch.nn.Module) or _is_components_manager(value):
        return True
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple, set)):
        return any(isinstance(v, torch.nn.Module) or _is_components_manager(v) for v in value)
    return False


def _drop_module_attributes(obj: Any) -> int:
    """Never mutates a shared container."""
    try:
        attributes = vars(obj)
    except TypeError:
        return 0
    dropped = 0
    for key, value in list(attributes.items()):
        try:
            if not _holds_module(value):
                continue
            if _is_components_manager(value):
                _drop_module_attributes(value)
            replacement = None
            if isinstance(value, (dict, list, set, tuple)):
                try:
                    replacement = type(value)()
                except Exception:  # noqa: BLE001 - a container type that needs arguments
                    replacement = None
            attributes[key] = replacement
            dropped += 1
        except Exception:  # noqa: BLE001 - teardown is best effort
            continue
    return dropped


def release_pipe_references(pipe: Any) -> int:
    """Only for a pipe never run again."""
    if pipe is None:
        return 0
    for name in ("_all_hooks", "_unsloth_background_pins"):
        if name in getattr(pipe, "__dict__", {}):
            pipe.__dict__[name] = []
    return _drop_module_attributes(pipe)
