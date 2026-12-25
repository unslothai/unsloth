# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""unsloth/_fsspec_reference_guard.py for a process that opens datasets before, or without, importing unsloth."""

import importlib.util
from pathlib import Path


def install() -> None:
    """By path: importing unsloth would load torch."""
    # studio/ and unsloth/ lie side by side in the repository and in the wheel, also where unsloth cannot be imported.
    folders = [Path(__file__).resolve().parents[4] / "unsloth"]
    spec = importlib.util.find_spec("unsloth")
    folders += map(Path, getattr(spec, "submodule_search_locations", None) or ())
    for folder in folders:
        path = folder / "_fsspec_reference_guard.py"
        if path.is_file():
            file_spec = importlib.util.spec_from_file_location(
                "_unsloth_fsspec_reference_guard", path
            )
            module = importlib.util.module_from_spec(file_spec)
            file_spec.loader.exec_module(module)
            module.install()
            return
