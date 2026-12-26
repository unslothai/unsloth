# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import importlib.util
import pathlib
import sys


def _import_install_manifest():
    manifest = sys.modules.get("install_manifest")
    if manifest is not None:
        return manifest
    for up in pathlib.Path(__file__).resolve().parents:
        candidate = up / "studio" / "install_manifest.py"
        if candidate.is_file():
            spec = importlib.util.spec_from_file_location("install_manifest", candidate)
            module = importlib.util.module_from_spec(spec)
            # Register first, so the installer's import finds it.
            sys.modules["install_manifest"] = module
            spec.loader.exec_module(module)
            return module
    return None


def contain_installer_venv_root(monkeypatch, tmp_path_factory) -> None:
    manifest = _import_install_manifest()
    if manifest is None:
        return
    resolved: list = []

    def _contained_root():
        if not resolved:
            resolved.append(tmp_path_factory.mktemp("installer_venv_root"))
        return resolved[0]

    monkeypatch.setattr(manifest, "venv_root", _contained_root)
