# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _tiny_own_layers  # noqa: E402
from _ep_layout_runs import (  # noqa: E402
    _PROBE,
    _fused_experts,
    _run,
    _same_adapter,
    _tokenizer,
    pytestmark,
)  # noqa: F401


@pytest.fixture(scope = "module")
def work(tmp_path_factory):
    from transformers import AutoTokenizer

    out = tmp_path_factory.mktemp("nemochonk")
    (out / "probe.py").write_text(_PROBE)
    _tokenizer(out / "tokenizer", 512)
    tokenizer = AutoTokenizer.from_pretrained(out / "tokenizer")
    _tiny_own_layers.save("nemochonk", out / "nemochonk", tokenizer, 512)
    return out


@pytest.mark.parametrize("mode", ["experts-noaux", "loaded-experts-gc-noaux"])
def test_ep_nemochonk_matches_one_process(work, mode):
    """loaded: every process keeps only its own packed experts (transformers 4.x loads them all first)."""
    one = _run(work, "one", 1, accumulate = 2, mode = "experts-noaux", family = "nemochonk")[0]
    runs = _run(work, mode, 2, "ep=2", mode = mode, family = "nemochonk")
    for got in runs:
        assert got["cut"] == ("loaded" in mode and _fused_experts())
        assert got["loss"] == pytest.approx(one["loss"], abs = 1e-4)
        stacks = {n: shape[0] for n, shape in got["frozen"].items()}
        assert stacks and set(stacks.values()) == {4}, stacks  # of 8 experts
    _same_adapter(work, "one", mode)
