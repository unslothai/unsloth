# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _ep_layout_runs import _run, _same_adapter, pytestmark  # noqa: E402, F401
from test_ep_nemochonk_gloo import work as nemochonk  # noqa: E402, F401


def _tensors(folder):
    from safetensors.torch import load_file

    found = {}
    for file in sorted(folder.glob("*.safetensors")):
        found.update(load_file(file))
    return found


@pytest.mark.parametrize("world, layout", [(2, "ep=2"), (4, "dp=4,ep=2"), (4, "ep=2,cp=2")])
def test_merged_model_is_that_of_one_process(nemochonk, world, layout):  # noqa: F811
    """Packed experts, trained expert LoRA; dp=4,ep=2: two processes hold each expert and only one group sends."""
    work, mode = nemochonk, "experts-merged-noaux"
    batches = 2 if "cp" in layout else world
    one, name = f"merged_one{batches}", f"merged_{layout}"
    _run(work, one, 1, accumulate = batches, mode = mode, family = "nemochonk")
    _run(work, name, world, layout, mode = mode, family = "nemochonk")
    a, b = _tensors(work / f"{one}_merged"), _tensors(work / f"{name}_merged")
    assert a.keys() == b.keys() and any("experts" in key for key in a)
    for key, value in a.items():
        assert b[key].shape == value.shape, key
        far = (b[key].double() - value.double()).norm() / value.double().norm().clamp_min(1e-30)
        assert far < 1e-3, (key, float(far))
    _same_adapter(work, name, f"{name}_after", limit = 1e-9)
