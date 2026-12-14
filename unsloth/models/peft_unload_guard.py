# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Refuse PEFT merge_and_unload()/unload() on FSDP2/TP models (they drop the sharding root); exports call through."""

from __future__ import annotations

__all__ = ["refuse_peft_unload"]

_NAMES = ("merge_and_unload", "unload")
_FLAG = "_unsloth_refuses_peft_unload"


def _levels(model):
    levels, m = [], model
    while m is not None and all(m is not x for x in levels) and len(levels) < 8:
        levels.append(m)
        modules = getattr(m, "__dict__", {}).get("_modules") or {}
        m = modules.get("base_model") or modules.get("model")
    return levels


def _refused(level, name, layout, allowed, advice):
    def refused(*args, **kwargs):
        if allowed():
            if hasattr(type(level), name):
                return getattr(type(level), name)(level, *args, **kwargs)
            # PeftModel forwards via __getattr__: resolve the name on the level below.
            return type(level).__getattr__(level, name)(*args, **kwargs)
        raise RuntimeError(
            f"Unsloth: `{name}()` is not supported on a {layout} model: it drops the outer PeftModel that owns "
            "the sharding, so the returned model mixes sharded and plain weights and its next forward fails. "
            "Save a merged model with `model.save_pretrained_merged(...)` (or push_to_hub_merged), called on "
            f"every rank, which gathers the whole model first, then load it on one GPU{advice}."
        )

    setattr(refused, _FLAG, True)
    return refused


def refuse_peft_unload(
    model,
    layout,
    allowed,
    advice = "",
):
    for level in _levels(model):
        for name in _NAMES:
            current = getattr(level, name, None)
            # already overridden (this guard or another refusal): keep it.
            if not callable(current) or name in level.__dict__:
                continue
            level.__dict__[name] = _refused(level, name, layout, allowed, advice)
