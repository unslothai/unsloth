# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Import `studio` from the tree this CLI runs from, not from what an older install left behind."""

import importlib.util
import sys
from pathlib import Path


def use_own_studio_package(root = None) -> bool:
    """Bind `studio` to the checkout beside this package when leftovers would hide it.

    `unsloth studio update --local` replaces the installed wheel with an editable install, but files
    Studio's setup wrote into site-packages/studio (node_modules) stay. That folder has no __init__.py,
    yet Python tries site-packages before the editable finder, so `studio` became an empty namespace
    package and every command died with "No module named 'studio.backend.utils'". True when it stepped in.
    """
    if "studio" in sys.modules:
        return False
    package = Path(root or Path(__file__).resolve().parents[1]) / "studio"
    init = package / "__init__.py"
    if not init.is_file():
        return False
    try:
        found = importlib.util.find_spec("studio")
    except (ImportError, ValueError):
        found = None
    # A regular package has an origin; only a namespace package, or nothing, is replaced.
    if found is not None and found.origin is not None:
        return False
    spec = importlib.util.spec_from_file_location(
        "studio", init, submodule_search_locations = [str(package)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["studio"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop("studio", None)
        raise
    return True
