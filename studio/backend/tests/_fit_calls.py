# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Every context fit load_model prices, so a test can check each call instead of counting call sites."""

from __future__ import annotations

import ast
import functools
import inspect
import textwrap
from typing import NamedTuple

FIT = "_fit_context_to_vram"


class FitCall(NamedTuple):
    owner: str  # innermost function holding the call
    params: tuple[str, ...]  # that function's parameters
    keywords: dict[str, str]


class Calls(NamedTuple):
    fits: list[FitCall]
    others: list[tuple[str, list[str]]]  # (name, argument sources) of every other call


def _name(call: ast.Call) -> str:
    return getattr(call.func, "attr", getattr(call.func, "id", ""))


def scan(source: str) -> Calls:
    fits: list[FitCall] = []
    others: list[tuple[str, list[str]]] = []

    def walk(node: ast.AST, owner: str, params: tuple[str, ...]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            owner = node.name
            params = tuple(arg.arg for arg in [*a.posonlyargs, *a.args, *a.kwonlyargs])
        if isinstance(node, ast.Call):
            keywords = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}
            if _name(node) == FIT:
                fits.append(FitCall(owner, params, keywords))
            else:
                others.append(
                    (_name(node), [*(ast.unparse(a) for a in node.args), *keywords.values()])
                )
        for child in ast.iter_child_nodes(node):
            walk(child, owner, params)

    walk(ast.parse(textwrap.dedent(source)), "", ())
    return Calls(fits, others)


@functools.lru_cache(maxsize = 1)
def load_model_calls() -> Calls:
    from core.inference.llama_cpp import LlamaCppBackend
    return scan(inspect.getsource(LlamaCppBackend.load_model))


def unpooled(fits: list[FitCall]) -> list[FitCall]:
    """Fits whose absolute pool budget would pay the card reserve twice."""
    want = {"budget_frac": "1.0", "pooled": "True", "total_mib": "None"}
    return [f for f in fits if any(f.keywords.get(k) != v for k, v in want.items())]


# Metal unified memory and the CPU-only host RAM fit: checkpoints live in the memory being budgeted.
HOST_FITS = {"_apple_ctx_fit", "_fit_host"}
_WHOLE_LOAD_COUNTS = {
    "_fit_ctx_checkpoints",
    "_placement_ctx_checkpoints",
    "_requested_ctx_checkpoints",
    "_effective_ctx_checkpoints",
}


def mispriced_checkpoints(calls: Calls) -> list[tuple[str, str]]:
    """Fits that charge checkpoints to the wrong memory: a host fit takes the host count, a card fit its subset's."""
    bad = []
    for fit in calls.fits:
        got = fit.keywords.get("ctx_checkpoints", "missing")
        if fit.owner in HOST_FITS:
            ok = got == "_fit_ctx_checkpoints"
        elif got in fit.params:
            # A helper handed the count: no caller may hand it the whole load's.
            callers = [args for name, args in calls.others if name == fit.owner]
            ok = bool(callers) and not any(_WHOLE_LOAD_COUNTS & set(args) for args in callers)
        else:
            ok = got.startswith("_subset_ckpts(")
        if not ok:
            bad.append((fit.owner, got))
    return bad
