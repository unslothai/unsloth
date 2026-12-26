# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest

_STUB = "__unsloth_stub__"  # import_fixes's stub


def require_core_model_loading():
    try:
        import transformers.core_model_loading as module
    except ImportError:
        module = None
    if module is None or getattr(module, _STUB, False):
        pytest.skip(
            "needs transformers 5 weight loading (transformers.core_model_loading)",
            allow_module_level = True,
        )
    return module
