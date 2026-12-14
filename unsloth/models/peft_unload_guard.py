# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""PEFT `merge_and_unload()` / `unload()` on a model sharded by native FSDP2 or tensor parallel: refused.

Both return the inner model and drop the outer PeftModel that owns the sharding state (the FSDP2 root, the
tensor parallel root and its gathered replica), so the returned model mixes plain tensors and DTensors and its
first forward crashes. Unsloth's merged exports gather the whole model first and run the merge on the writer
rank (fsdp2_gathered / tp_collective); there the call goes straight through to PEFT."""

from __future__ import annotations

__all__ = ["refuse_peft_unload"]

_NAMES = ("merge_and_unload", "unload")
_FLAG = "_unsloth_refuses_peft_unload"


def _levels(model):
    """`model` and the wrapper levels below it (PeftModel -> LoraModel -> CausalLM)."""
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
            # A forwarding wrapper (PeftModel): what its __getattr__ resolves, the level below.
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
    """Install a refusing `merge_and_unload` / `unload` on each wrapper level of `model` that has them.
    `allowed()` is True inside Unsloth's own gathered exports, where the call goes through to PEFT.
    A model without PEFT adapters gets nothing (no attribute is set)."""
    for level in _levels(model):
        for name in _NAMES:
            current = getattr(level, name, None)
            # An instance override is already there (this guard, or another Unsloth refusal): keep it.
            if not callable(current) or name in level.__dict__:
                continue
            level.__dict__[name] = _refused(level, name, layout, allowed, advice)
