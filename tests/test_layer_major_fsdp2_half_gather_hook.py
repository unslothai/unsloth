# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""FSDP2 layer-major windows and the float16 all-gather's precision pre-hook on decoder Linears.

The hook only reads autocast, so a window owns it (before: "a decoder layer has forward hooks the window cannot
reproduce" turned windows off whenever UNSLOTH_FSDP2_HALF_GATHER was on, the GPU default). A precision fallback
inside a window stops it: every micro-batch shares that window's gather, while standard accumulation would gather the
later ones in float32."""

import importlib.util
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load():
    pkg = sys.modules.get("unsloth")
    if pkg is None:
        pkg = types.ModuleType("unsloth")
        pkg.__path__ = [os.path.join(ROOT, "unsloth")]
        sys.modules["unsloth"] = pkg
    models = sys.modules.get("unsloth.models")
    if models is None:
        models = types.ModuleType("unsloth.models")
        models.__path__ = [os.path.join(ROOT, "unsloth", "models")]
        sys.modules["unsloth.models"] = models
    out = []
    for name in ("fsdp2_half_gather", "_layer_major_fsdp2"):
        full = f"unsloth.models.{name}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                full, os.path.join(ROOT, "unsloth", "models", f"{name}.py")
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[full] = module
            spec.loader.exec_module(module)
        out.append(sys.modules[full])
    return out


def _provider(lmf, half):
    provider = lmf.FSDP2LayerMajorProvider.__new__(lmf.FSDP2LayerMajorProvider)
    provider._state_ids = set()
    provider.units, provider.inputs, provider.states = [], [], []
    provider.issued, provider.resharded = set(), set()
    provider.saved = {"half": (half._STATS["precision_fallbacks"], [])}
    return provider


def test_the_precision_hook_is_owned_by_the_window():
    half, lmf = _load()
    provider = _provider(lmf, half)
    # Failing before: not owned, so the engine refused every window with float16 all-gathers on.
    assert provider.owns_hook(half._check_precision)
    assert not provider.owns_hook(lambda module, args: None)


def test_a_precision_fallback_inside_a_window_stops_it():
    pytest.importorskip("unsloth_zoo")
    from unsloth_zoo.block_swap_layer_major import LayerMajorAbort

    half, lmf = _load()
    provider = _provider(lmf, half)
    provider.forward_end(0)  # no fallback: the window goes on
    half._STATS["precision_fallbacks"] += 1
    try:
        with pytest.raises(LayerMajorAbort, match = "outside float16 autocast"):
            provider.forward_end(1)
    finally:
        half._STATS["precision_fallbacks"] -= 1
