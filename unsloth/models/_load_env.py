# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Environment switches that a load set for its own model: they are restored after it, and the model remembers them."""

import os

_ATTR = "_unsloth_load_env"


def remember_load_env(model, before):
    changed = {k: (v, os.environ.get(k)) for k, v in before.items() if os.environ.get(k) != v}
    if changed:  # nothing changed around a load inside another one: the inner one has noted it
        try:
            setattr(model, _ATTR, changed)
        except Exception:
            pass


def load_env(model, name):
    """What the model's load set, unless the user changed the variable since then; "0" when it is not set."""
    value = os.environ.get(name)
    before, own = (getattr(model, _ATTR, None) or {}).get(name, (None, None))
    return (own if value == before else value) or "0"


def load_disables_compile(model):
    return load_env(model, "UNSLOTH_COMPILE_DISABLE") in ("1", "partial")
