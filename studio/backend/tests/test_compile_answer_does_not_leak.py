# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Whether torch.compile works here is asked once per process, so no test may answer it for the next one."""

from __future__ import annotations

import sys

import pytest

from core.inference import diffusion_speed

# One worker runs both cases, in this order: the first leaves its answer behind on purpose.
pytestmark = pytest.mark.xdist_group("compile_answer")


@pytest.mark.parametrize("platform, answer", [("win32", False), ("linux", True)])
def test_the_next_test_asks_again(monkeypatch, platform, answer):
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising = False)
    monkeypatch.setattr(diffusion_speed.sys, "platform", platform)
    monkeypatch.setitem(sys.modules, "triton", None)
    assert diffusion_speed.torch_compile_runtime_available() is answer
