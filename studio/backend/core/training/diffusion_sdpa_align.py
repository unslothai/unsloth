# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keeps inductor's SDPA mask-alignment guards from recompiling per caption length under dynamic=True."""

from __future__ import annotations

import os
import threading
from typing import Any

SDPA_ALIGN_GUARD_ENV = "UNSLOTH_DIFFUSION_SDPA_ALIGN_GUARD"
CACHE_TAG = "|unsloth_sdpa_align=unguarded"

_LOCK = threading.Lock()
# "ops": {op: original constraint} wrapped by this module; "tag": the cache_key_tag before install.
_STATE: dict[str, Any] = {}


def _kept() -> bool:
    return (os.environ.get(SDPA_ALIGN_GUARD_ENV) or "").strip().lower() in (
        "1",
        "on",
        "true",
        "yes",
    )


def internals_supported() -> bool:
    """True if torch has the internals the SDPA wrapper needs (2.4 to 2.7 do not). Never raises."""
    try:
        import inspect

        import torch._inductor.ir as ir
        import torch._inductor.lowering as lowering
        from torch._inductor.sizevars import SizeVarAllocator

        if not (
            callable(getattr(SizeVarAllocator, "guard_or_false", None))
            and callable(getattr(SizeVarAllocator, "statically_known_true", None))
        ):
            return False
        aligned = getattr(ir, "is_aligned_realized_tensor", None)
        if not callable(aligned) or "guard_or_false" not in inspect.getsource(aligned):
            return False
        return callable(getattr(lowering, "sdpa_constraint", None)) and isinstance(
            getattr(lowering, "_maybe_layout_constraints", None), dict
        )
    except Exception:  # noqa: BLE001 -- unknown internals: stay out
        return False


def _is_mod_zero(rel: Any) -> bool:
    import sympy

    if not isinstance(rel, sympy.Eq):
        return False
    for side, other in ((rel.lhs, rel.rhs), (rel.rhs, rel.lhs)):
        if other == 0 and (
            isinstance(side, sympy.Mod) or type(side).__name__ in ("Mod", "PythonMod")
        ):
            return True
    return False


def is_alignment_question(expr: Any, sizevars: Any) -> bool:
    import sympy

    try:
        rels = [expr] if isinstance(expr, sympy.core.relational.Relational) else []
        rels += [r for r in expr.atoms(sympy.core.relational.Relational) if r is not expr]
    except Exception:  # noqa: BLE001 -- not a sympy expression: not ours to answer
        return False
    has_mod = False
    for rel in rels:
        if _is_mod_zero(rel):
            has_mod = True
            continue
        try:
            decided = sizevars.statically_known_true(rel) or sizevars.statically_known_true(
                sympy.Not(rel)
            )
        except Exception:  # noqa: BLE001
            decided = False
        if not decided:
            return False
    return has_mod


def _wrap(original: Any) -> Any:
    from torch._inductor.virtualized import V

    def sdpa_constraint_unguarded_alignment(fx_node, *args, **kwargs):
        sizevars = V.graph.sizevars
        if "guard_or_false" in vars(sizevars):  # nested call: the outer one already answers
            return original(fx_node, *args, **kwargs)
        guarded = sizevars.guard_or_false

        def guard_or_false(expr):
            if is_alignment_question(expr, sizevars):
                return bool(sizevars.statically_known_true(expr))
            return guarded(expr)

        sizevars.guard_or_false = guard_or_false
        try:
            return original(fx_node, *args, **kwargs)
        finally:
            del sizevars.guard_or_false

    sdpa_constraint_unguarded_alignment._unsloth_original = original
    return sdpa_constraint_unguarded_alignment


def _cache_config():
    import torch
    cconfig = getattr(getattr(torch, "compiler", None), "config", None)
    return cconfig if cconfig is not None and hasattr(cconfig, "cache_key_tag") else None


def install_sdpa_align_without_guard() -> int:
    if _kept():
        uninstall_sdpa_align_without_guard()
        return 0
    if not internals_supported():
        return 0
    with _LOCK:
        if _STATE.get("ops"):
            return len(_STATE["ops"])
        try:
            import torch._inductor.lowering as lowering

            original = getattr(lowering, "sdpa_constraint", None)
            table = getattr(lowering, "_maybe_layout_constraints", None)
            if not callable(original) or not isinstance(table, dict):
                return 0
            wrapped = _wrap(original)
            ops = {}
            for op, constraint in list(table.items()):
                if constraint is original:
                    table[op] = wrapped
                    ops[op] = original
            if not ops:
                return 0
            _STATE["ops"] = ops
            cconfig = _cache_config()
            if cconfig is not None:
                prev = cconfig.cache_key_tag or ""
                _STATE["tag"] = prev
                if CACHE_TAG not in prev:
                    cconfig.cache_key_tag = prev + CACHE_TAG
            return len(ops)
        except Exception:  # noqa: BLE001 -- an inductor without these internals keeps its own behaviour
            return 0


def uninstall_sdpa_align_without_guard() -> int:
    with _LOCK:
        ops = _STATE.pop("ops", None) or {}
        tag = _STATE.pop("tag", None)
        restored = 0
        try:
            import torch._inductor.lowering as lowering
            table = getattr(lowering, "_maybe_layout_constraints", None)
            if isinstance(table, dict):
                for op, original in ops.items():
                    if getattr(table.get(op), "_unsloth_original", None) is original:
                        table[op] = original
                        restored += 1
        except Exception:  # noqa: BLE001
            pass
        if tag is not None:
            cconfig = _cache_config()
            if cconfig is not None and CACHE_TAG in (cconfig.cache_key_tag or ""):
                cconfig.cache_key_tag = tag
        return restored


def installed() -> bool:
    return bool(_STATE.get("ops"))
