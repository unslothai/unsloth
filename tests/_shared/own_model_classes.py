# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Loading a model through Unsloth puts its generated classes into transformers for the whole process."""

import importlib
import importlib.util
import sys


def _replaced(module) -> bool:
    return any(
        str(getattr(value, "__module__", "")).startswith("unsloth_compiled_module_")
        for value in vars(module).values()
        if isinstance(value, type)
    )


def use_own_model_classes(monkeypatch, model_type: str) -> None:
    """Gives a test the classes that transformers ships, also after a test that loaded such a model."""
    import transformers

    name = f"transformers.models.{model_type}.modeling_{model_type}"
    if not _replaced(importlib.import_module(name)):
        return
    package = importlib.import_module(f"transformers.models.{model_type}")
    spec = importlib.util.find_spec(name)
    own = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, own)
    spec.loader.exec_module(own)
    monkeypatch.setattr(package, f"modeling_{model_type}", own, raising = False)
    for key in own.__all__:
        for holder in (transformers, package):
            getattr(holder, key, None)  # a lazy module keeps what it is asked for first
            monkeypatch.setattr(holder, key, getattr(own, key), raising = False)
    # As on a first import: zoo's fused loss knows the classes that it patched by their names only.
    fused = sys.modules.get("unsloth_zoo.fused_losses.forward_install")
    if fused is not None and fused._INSTALL_DONE:
        others = {key: value for key, value in fused._PATCHED.items() if key not in vars(own)}
        monkeypatch.setattr(fused, "_PATCHED", others)
        fused.install_for_module(own)
    assert not _replaced(own)
