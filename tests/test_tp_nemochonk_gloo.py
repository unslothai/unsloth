# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _ep_layout_runs import _run, _same_adapter, pytestmark  # noqa: E402, F401
from test_ep_nemochonk_gloo import work  # noqa: E402, F401


@pytest.mark.parametrize("mode", ["experts-noaux", "loaded-experts-gc-noaux"])
def test_tp_nemochonk_matches_one_process(work, mode):  # noqa: F811
    one = _run(work, "tp_one", 1, mode = "experts-noaux", family = "nemochonk")[0]
    for got in _run(work, f"tp_{mode}", 2, "tp=2", mode = mode, family = "nemochonk"):
        assert got["loss"] == pytest.approx(one["loss"], abs = 1e-4)
        assert got["norm"][0] == pytest.approx(one["norm"][0], rel = 1e-3)
    _same_adapter(work, "tp_one", f"tp_{mode}")
