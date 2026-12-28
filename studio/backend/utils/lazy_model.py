# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Base of Studio's API models. Each one is built on first use, not while Studio starts."""

from __future__ import annotations

import threading
from typing import Any, Optional

import pydantic

_build_lock = threading.RLock()
_building: set[type] = set()


class BaseModel(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(defer_build = True)

    # Nested and constructed models get built too, or they cannot be serialized: pydantic#13647.
    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: pydantic.GetCoreSchemaHandler
    ) -> Any:
        cls.model_rebuild(raise_errors = False)
        return handler(source)

    @classmethod
    def model_construct(cls, *args: Any, **kwargs: Any) -> Any:
        cls.model_rebuild()
        return super().model_construct(*args, **kwargs)

    # Pydantic's own rebuild is not thread-safe: two first uses at once can give an empty instance.
    @classmethod
    def model_rebuild(
        cls,
        *,
        _parent_namespace_depth: int = 2,
        **kwargs: Any,
    ) -> Optional[bool]:
        with _build_lock:
            if cls in _building:
                return None
            _building.add(cls)
            try:
                return super().model_rebuild(
                    _parent_namespace_depth = _parent_namespace_depth + 1, **kwargs
                )
            finally:
                _building.remove(cls)
