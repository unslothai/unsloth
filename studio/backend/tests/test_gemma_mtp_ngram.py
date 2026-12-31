# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Gemma-4-26B on a 24 GB RTX 30 / 40 under Linux: short n-gram drafts before the MTP drafter."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _launch_plan_harness as H  # noqa: E402
from _sparse_file import extend_sparse  # noqa: E402

pytestmark = pytest.mark.xdist_group("gemma_mtp_ngram")

UD_Q2_K_XL_BYTES = 10_546_934_240
RTX4090 = {"cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"), "total_mib": 24_564, "free_mib": 23_600}
RTX3090 = {**RTX4090, "cuda_card": ("NVIDIA GeForce RTX 3090", "8.6"), "total_mib": 24_576}
NEW = {
    "rtx4090": RTX4090,
    "rtx3090": RTX3090,
    "rtx3090_less": {**RTX3090, "free_mib": 20_600},
}
AS_BEFORE = {
    "switch": {**RTX4090, "env": {"UNSLOTH_GEMMA_MTP_NGRAM": "0"}},
    "mtp_picked": {**RTX4090, "spec": "mtp"},
    "off": {**RTX4090, "spec": "off"},
    # Shorter context than the model allows: the plan counts on all memory.
    "no_memory_left_over": {**RTX3090, "free_mib": 19_000},
    "typed": {**RTX4090, "extra_args": ["--spec-type", "draft-mtp"]},
    "wsl": {**RTX4090, "wsl": True},
    "rtx5090": {
        "cuda_card": ("NVIDIA GeForce RTX 5090", "12.0"),
        "total_mib": 32_607,
        "free_mib": 31_500,
    },
}
LENGTHS = ["--spec-ngram-mod-n-match", "16", "--spec-ngram-mod-n-min", "12"]
LENGTHS += ["--spec-ngram-mod-n-max", "24"]


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    cards = {f"gmn_{name}": card for name, card in {**NEW, **AS_BEFORE}.items()}
    ids = {name: f"cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r64|{name}" for name in cards}
    ids["gmn_windows"] = "cuda-win|gemma4_26b_a4b_q4kxl|v24|g4|r64|gmn_rtx4090"
    cells, release = list(ids.values()), {"LAUNCH_PLAN_RELEASE": "1"}
    work = tmp_path_factory.mktemp("gmn")
    H.materialize(str(work / "models"))
    # The header of UD-Q4_K_XL with the size of UD-Q2_K_XL, the file that was timed.
    with open(next((work / "models").rglob("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")), "r+b") as f:
        extend_sparse(f, UD_Q2_K_XL_BYTES)
    on, off = H.plan_variants(
        work,
        [(cells, {}, release), (cells, {"UNSLOTH_GEMMA_MTP_NGRAM": "0"}, release)],
        cards,
    )
    return {name: (on[cell], off[cell]) for name, cell in ids.items()}


@pytest.mark.parametrize("name", NEW)
def test_only_the_drafts_change(plans, name):
    (on_row, _, on), (off_row, _, off) = plans[f"gmn_{name}"]
    kind, first = on.index("--spec-type") + 1, on.index(LENGTHS[0])
    assert on[kind] == "ngram-mod,draft-mtp" and on[first : first + 6] == LENGTHS
    assert [*on[:kind], "draft-mtp", *on[kind + 1 : first], *on[first + 6 :]] == off
    assert on_row["env_added"] == off_row["env_added"]
    assert H.flag(on, "-c") == "262144"


@pytest.mark.parametrize("name", [*AS_BEFORE, "windows"])
def test_every_other_launch_is_as_before(plans, name):
    (_, _, on), (_, _, off) = plans[f"gmn_{name}"]
    assert on == off and not str(H.flag(on, "--spec-type")).startswith("ngram-mod,draft-mtp")
