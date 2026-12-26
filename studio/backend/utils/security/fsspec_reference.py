# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import importlib.util
from pathlib import Path


def _folders():
    yield Path(__file__).resolve().parents[4] / "unsloth"
    spec = importlib.util.find_spec("unsloth")
    yield from map(Path, getattr(spec, "submodule_search_locations", None) or ())


def install() -> None:
    """By path: importing unsloth would load torch."""
    for folder in _folders():
        path = folder / "_fsspec_reference_guard.py"
        if path.is_file():
            spec = importlib.util.spec_from_file_location("_unsloth_fsspec_reference_guard", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.install()
            return
