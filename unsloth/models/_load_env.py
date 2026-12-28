# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

_ATTR = "_unsloth_load_env"


def remember_load_env(model, before):
    changed = {k: (v, os.environ.get(k)) for k, v in before.items() if os.environ.get(k) != v}
    if not changed:  # nested load: the inner one already noted it
        return
    try:
        # After an adapter load, generate() runs on the model inside the returned PeftModel.
        for owner in (model, *getattr(model, "modules", tuple)()):
            if owner is model or hasattr(owner, "save_pretrained"):
                setattr(owner, _ATTR, changed)
        block_compile = sys.modules.get("unsloth.models._block_compile")
        if block_compile is not None and load_disables_compile(model):
            block_compile.patch_block_compile(model)
    except Exception:
        pass


def load_env(model, name):
    """What the model's load set, unless the user changed the variable since then; "0" when it is not set."""
    value = os.environ.get(name)
    before, own = (getattr(model, _ATTR, None) or {}).get(name, (None, None))
    return (own if value == before else value) or "0"


def load_disables_compile(model):
    return load_env(model, "UNSLOTH_COMPILE_DISABLE") in ("1", "partial")
