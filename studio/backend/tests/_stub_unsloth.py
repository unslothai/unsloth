# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Import core.inference.inference in the backend job, which installs neither unsloth nor trl."""

import contextlib
import importlib
import sys
import types
from unittest.mock import MagicMock

_ATTRS = {
    "unsloth": ("FastLanguageModel", "FastVisionModel", "is_bfloat16_supported"),
    "unsloth.chat_templates": ("get_chat_template",),
    "trl": ("SFTTrainer", "SFTConfig"),
}


@contextlib.contextmanager
def stubbed_unsloth():
    """Stub what does not import, for the block only: a stub left behind leaks into other test files."""
    stubbed = []
    try:
        for name, attrs in _ATTRS.items():
            try:
                importlib.import_module(name)
                continue
            except Exception:  # noqa: BLE001 - unusable here either way, so stub it
                pass
            module = types.ModuleType(name)
            for attr in attrs:
                setattr(module, attr, MagicMock())
            sys.modules[name] = module
            stubbed.append(name)
        yield
    finally:
        for name in stubbed:
            sys.modules.pop(name, None)
