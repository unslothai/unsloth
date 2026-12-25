# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Load a fresh `unsloth/models/_decode_graphs.py` by path, without running `unsloth/__init__.py`.

The module imports `..utils.per_layer_config` in `_call_bytes`. Loading it under a private package name
lets that relative import resolve to the real file while every other relative import still fails
the way it does for a bare file load."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_UNSLOTH = Path(__file__).resolve().parents[2] / "unsloth"
_PACKAGE = "_unsloth_by_path"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_decode_graphs(name: str):
    helper = f"{_PACKAGE}.utils.per_layer_config"
    if helper not in sys.modules:
        sys.modules[helper] = _load(helper, _UNSLOTH / "utils" / "per_layer_config.py")
    return _load(f"{_PACKAGE}.models.{name}", _UNSLOTH / "models" / "_decode_graphs.py")
