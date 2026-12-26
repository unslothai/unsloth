# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import importlib.util
import os


def _load_import_fixes():
    """Loads unsloth/import_fixes.py by path, since importing unsloth would init the GPU stack."""
    spec = importlib.util.find_spec("unsloth")
    for root in list(spec.submodule_search_locations or []) if spec else []:
        path = os.path.join(root, "import_fixes.py")
        if os.path.isfile(path):
            module_spec = importlib.util.spec_from_file_location("_unsloth_import_fixes", path)
            module = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(module)
            return module
    raise ImportError("unsloth/import_fixes.py was not found")


def install() -> None:
    """Call after sidecar joins sys.path, before from_pretrained."""
    fixes = _load_import_fixes()
    fixes.fix_transformers_untrusted_config_fields()
    fixes.fix_transformers_tokenizer_config_vocab_file_override()


def restore_torch_jit_script() -> None:
    try:
        import torch
        if not hasattr(torch.jit, "script"):
            _load_import_fixes().fix_torch_jit_script_removed()
    except Exception:  # noqa: BLE001 - only the models that need it fail, as before
        pass


def inline_install_source() -> str:
    return (
        "def _install_transformers_backports():\n"
        "    import importlib.util as _bp_util\n"
        f"    _bp_spec = _bp_util.spec_from_file_location('_studio_transformers_backports', {os.path.abspath(__file__)!r})\n"
        "    _bp_mod = _bp_util.module_from_spec(_bp_spec)\n"
        "    _bp_spec.loader.exec_module(_bp_mod)\n"
        "    _bp_mod.install()\n"
    )
