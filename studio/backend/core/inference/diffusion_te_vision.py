# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Leaves an unread vision tower out of a text encoder when loading."""

from __future__ import annotations

import importlib
import logging
import os
import re
import threading
from contextlib import contextmanager
from typing import Any, Iterator, Optional

DROP_VISION_ENV = "UNSLOTH_DIFFUSION_TE_DROP_VISION"
VISION_DROPPED_ATTR = "_unsloth_vision_dropped"
# Families whose text encoder never runs its vision tower.
TEXT_ONLY_VISION_FAMILIES = frozenset(
    {
        "flux.3-klein",
        "flux.3-klein-base",
        "hunyuanimage-2.1",
        "krea-2",
        "qwen-image",
        "qwen-image-layered",
    }
)
# Tower prefixes: `visual.` (bare Qwen3VLModel or 4.x checkpoint), `model.visual.` (conditional generation).
VISION_TOWER_PREFIXES = ("visual.", "model.visual.")
_UNEXPECTED_VISUAL = r"(^|\.)visual\."

_local = threading.local()


def drop_enabled() -> bool:
    return (os.environ.get(DROP_VISION_ENV) or "").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def family_drops_vision_tower(family: Optional[str]) -> bool:
    return drop_enabled() and (family or "").strip().lower() in TEXT_ONLY_VISION_FAMILIES


def is_vision_tower_key(name: str) -> bool:
    return str(name).startswith(VISION_TOWER_PREFIXES)


def _holds_visual(module: Any) -> bool:
    """Reads _modules because isinstance would fail under a stubbed torch in sys.modules."""
    children = getattr(module, "_modules", None)
    return isinstance(children, dict) and children.get("visual") is not None


def _tower_owner(text_encoder: Any) -> Any:
    if _holds_visual(text_encoder):
        return text_encoder
    inner = getattr(text_encoder, "model", None)
    if _holds_visual(inner):
        return inner
    return None


def drop_vision_tower(text_encoder: Any) -> bool:
    owner = _tower_owner(text_encoder)
    if owner is None:
        return False
    try:
        owner.visual = None
    except Exception:  # noqa: BLE001 - a frozen module keeps its tower
        return False
    for holder in (text_encoder, owner):
        try:
            setattr(holder, VISION_DROPPED_ATTR, True)
        except Exception:  # noqa: BLE001
            pass
    return True


def drop_pipeline_vision_tower(pipe: Any, family: Optional[str]) -> bool:
    if pipe is None or not family_drops_vision_tower(family):
        return False
    return drop_vision_tower(getattr(pipe, "text_encoder", None))


def vision_dropped(module: Any) -> bool:
    if module is None:
        return False
    return bool(
        getattr(module, VISION_DROPPED_ATTR, False)
        or getattr(getattr(module, "model", None), VISION_DROPPED_ATTR, False)
    )


def has_vision_tower(text_encoder: Any) -> bool:
    return _tower_owner(text_encoder) is not None


def _skipping() -> bool:
    return bool(getattr(_local, "depth", 0))


def _stand_in_class(tower_class: type) -> Any:
    module_base = next(
        c
        for c in tower_class.__mro__
        if c.__name__ == "Module" and c.__module__ == "torch.nn.modules.module"
    )

    class SkippedVisionTower(module_base):
        """Empty vision tower stand-in; transformers 5.x collects its ignore pattern to skip the tower's weights."""

        _keys_to_ignore_on_load_unexpected = [_UNEXPECTED_VISUAL]

    return SkippedVisionTower


_PATCH_LOCK = threading.Lock()
_PATCHED: set = set()


_VISION_SPECS = (
    ("transformers.models.qwen3_vl.modeling_qwen3_vl", "Qwen3VLVisionModel"),
    (
        "transformers.models.qwen2_5_vl.modeling_qwen2_5_vl",
        "Qwen2_5_VisionTransformerPretrainedModel",
    ),
)


def _vision_classes() -> list:
    classes = []
    for mod_name, attr in _VISION_SPECS:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:  # noqa: BLE001
            continue
        cls = getattr(mod, attr, None)
        if isinstance(cls, type):
            classes.append(cls)
    return classes


def _install() -> bool:
    classes = _vision_classes()
    if not classes:
        return False
    with _PATCH_LOCK:
        for cls in classes:
            if cls in _PATCHED:
                continue
            original = cls._from_config
            stand_in = _stand_in_class(cls)

            def _from_config(
                klass,
                config,
                *args,
                _original = original,
                _stand_in = stand_in,
                **kwargs,
            ):
                if _skipping():
                    _local.built = getattr(_local, "built", 0) + 1
                    return _stand_in()
                return _original.__func__(klass, config, *args, **kwargs)

            cls._from_config = classmethod(_from_config)
            _PATCHED.add(cls)
    return True


class _UnusedVisualKeysFilter(logging.Filter):
    """Drops the transformers 4.x unused-weights record only when every key is a tower key."""

    _KEYS = re.compile(r"'([^']+)'")

    def filter(self, record: logging.LogRecord) -> bool:
        if not _skipping():
            return True
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            return True
        if "were not used when" not in msg:
            return True
        head = msg.split("- This IS expected", 1)[0]
        keys = self._KEYS.findall(head.split(":", 1)[-1])
        return not (keys and all(re.search(_UNEXPECTED_VISUAL, k) for k in keys))


_FILTER = _UnusedVisualKeysFilter()


@contextmanager
def vision_tower_skipped(enabled: bool = True) -> Iterator[None]:
    """Thread-local, so loads in other threads keep their tower."""
    if not enabled or not _install():
        yield
        return
    log = logging.getLogger("transformers.modeling_utils")
    _local.depth = getattr(_local, "depth", 0) + 1
    log.addFilter(_FILTER)
    try:
        yield
    finally:
        _local.depth -= 1
        if not _local.depth:
            log.removeFilter(_FILTER)
