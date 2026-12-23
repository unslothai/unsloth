# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import importlib.util
import sys
from pathlib import Path


def use_own_studio_package() -> bool:
    """Bind `studio` to the checkout unless a regular package provides it.

    An `update --local` from before #25350 left a bare site-packages/studio, which Python finds before the
    editable install. The command must start for the installer to remove it.
    """
    if "studio" in sys.modules:
        return False
    package = Path(__file__).resolve().parents[1] / "studio"
    init = package / "__init__.py"
    if not init.is_file():
        return False
    try:
        found = importlib.util.find_spec("studio")
    except (ImportError, ValueError):
        found = None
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
