# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm registers the memory-mapped experts, so the prompt cache leaves RAM free beside them."""

from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import _launch_plan_harness as H  # noqa: E402

pytestmark = pytest.mark.xdist_group("launch_plan_rocm_registered_ram")

MODEL = "qwen4_35b_a3b_q4kxl"
# 38 GB is left out: there Studio pins the experts instead of mapping them, which has its own prompt cache rule.
LEVELS = (24, 25, 26, 27, 28, 29, 30, 32, 34, 36, 40)


def _cells(group):
    return [
        dict(
            id = f"{group}|{MODEL}|v16|g4|r48|avail{avail}",
            group = group,
            model = MODEL,
            vram_gb = 16,
            gen = 4,
            ram_gb = 48,
            profile = "auto",
            avail_gb = avail,
        )
        for avail in LEVELS
    ]


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    linux, win, off = _cells("rocm-linux"), _cells("rocm-win"), {"UNSLOTH_ROCM_REGISTERED_RAM": "0"}
    return H.plan_variants(
        tmp_path_factory.mktemp("registered_ram"),
        [(linux, {}), (linux, off), (win, {}), (win, off)],
    )


def _split(plan):
    """[(prompt cache, the rest of the launch)] by available RAM."""
    out = []
    for row, _summary, argv in plan.values():
        i = argv.index("--cache-ram")
        out.append((int(argv[i + 1]), (argv[:i], argv[i + 2 :], row["env_added"])))
    return out


@pytest.mark.parametrize("first", [0, 2], ids = ["linux", "windows"])
def test_only_the_prompt_cache_changes(plans, first):
    on, off = _split(plans[first]), _split(plans[first + 1])
    assert [rest for _, rest in on] == [rest for _, rest in off]
    lowered = [avail for avail, a, b in zip(LEVELS, on, off) if a[0] != b[0]]
    assert lowered == [27, 28, 29, 30, 32]
    assert all(a[0] <= b[0] for a, b in zip(on, off))


# With 40 GB Windows lets llama.cpp copy the experts into RAM, which has its own, smaller prompt cache.
@pytest.mark.parametrize("first, last", [(0, 40), (2, 36)], ids = ["linux", "windows"])
def test_more_ram_never_shrinks_the_prompt_cache_of_a_mapped_load(plans, first, last):
    caches = {
        avail: cache for avail, (cache, _) in zip(LEVELS, _split(plans[first])) if avail <= last
    }
    assert list(caches.values()) == sorted(caches.values()), caches
    assert caches[last] == 8192
