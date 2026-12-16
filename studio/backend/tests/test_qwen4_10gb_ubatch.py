# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Spilled Qwen4 UD-Q4_K_XL on one 10 GB PCIe 3 card keeps -ub 1024; the 12 GB cards keep the 1536 partial raise."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

Q4 = "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
IQ3 = "/m/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
GEN3_X16 = 16 * 0.985
GEN4_X16 = 16 * 1.969


@pytest.fixture
def links(monkeypatch):
    def set_links(table, pci = True):
        monkeypatch.setattr(LlamaCppBackend, "_GPU_IDS_ARE_PCI_INDICES", pci)
        monkeypatch.setattr(LlamaCppBackend, "_nvidia_host_links", staticmethod(lambda: table))

    return set_links


def _keeps(
    free_mib,
    *,
    model = Q4,
    arch = "qwen4exp",
    gpu_indices = None,
    detected = None,
    tp = False,
    env = None,
):
    return LlamaCppBackend._qwen4_10gb_keeps_ubatch_1024(
        architecture = arch,
        model_path = model,
        detected_gpus = detected if detected is not None else [(0, free_mib)],
        gpu_indices = gpu_indices,
        tensor_parallel = tp,
        env = env or {},
    )


def test_the_fleet4_rtx_3080_box_keeps_1024(links):
    # RTX 3080 10 GB, PCIe 3 x16, 9,928 MiB free: 8K prefill 1417 tok/s at 1024 vs 930 at 1536.
    links({0: GEN3_X16})
    assert _keeps(9928)
    assert _keeps(9928, gpu_indices = [0])


@pytest.mark.parametrize(
    "card, free_mib, link",
    [
        # #23732's measured cards (and the FLEET4 4070 / 2060 12 GB boxes): 1536 stays.
        ("RTX 3060 12 GB, PCIe 3 x16", 11931, GEN3_X16),
        ("RTX 3080 Ti 12 GB, PCIe 4 x16", 11910, GEN4_X16),
        ("RTX 4070 12 GB, PCIe 3 x16", 11954, GEN3_X16),
        ("RTX 2060 12 GB, PCIe 3 x16", 11847, GEN3_X16),
        ("RTX 5070 12 GB, PCIe 4 x16", 11834, GEN4_X16),
    ],
)
def test_measured_12gb_cards_keep_1536(links, card, free_mib, link):
    links({0: link})
    assert not _keeps(free_mib), card


def test_a_gen4_10gb_card_is_unmeasured_and_keeps_1536(links):
    links({0: GEN4_X16})
    assert not _keeps(9928)


def test_kill_switch_keeps_1536(links):
    links({0: GEN3_X16})
    for value in ("0", "off", "false", "no"):
        assert not _keeps(9928, env = {lc._QWEN4_10GB_UBATCH_ENV: value})
    assert _keeps(9928, env = {lc._QWEN4_10GB_UBATCH_ENV: "1"})


@pytest.mark.parametrize(
    "kw",
    [
        # UD-IQ3_XXS runs its 1536 x 3072 prompt groups on the same 3080 (measured faster): unchanged.
        dict(model = IQ3),
        dict(arch = "gemma4"),
        dict(arch = "qwen35moe"),
        dict(tp = True),
        dict(detected = [(0, 9928), (1, 9928)]),
        dict(gpu_indices = [0, 1]),
        dict(gpu_indices = [1]),
    ],
)
def test_other_plans_are_untouched(links, kw):
    links({0: GEN3_X16, 1: GEN3_X16})
    assert not _keeps(9928, **kw)


def test_an_unreadable_link_or_ordinal_ids_keep_1536(links):
    links({})
    assert not _keeps(9928)
    links({0: GEN3_X16}, pci = None)
    assert not _keeps(9928)
    links({0: GEN3_X16}, pci = False)
    assert not _keeps(9928)


def test_only_1536_is_skipped():
    assert lc._QWEN4_10GB_UBATCH_SKIP == 1536
    assert lc._QWEN4_10GB_UBATCH_SKIP in lc._MOE_SPILL_PARTIAL_N_UBATCHES
    assert min(lc._MOE_SPILL_PARTIAL_N_UBATCHES) == 1024


GOLDEN = Path(__file__).resolve().parent / "fixtures" / "launch_plan" / "golden.txt"


@pytest.mark.parametrize(
    "cell, ubatch",
    [
        # The FLEET4 RTX 3080 10 GB PCIe 3 box: back to FLEET3's 1024.
        ("cuda-linux|qwen4_35b_a3b_q4kxl|v10|g3|r64|rows_txt16", "1024"),
        ("cuda-linux|qwen4_35b_a3b_q4kxl|v10|g3|r64|rows_txt16_ub_off", "1536"),
        # Unmeasured 10 GB PCIe 4 card and the measured 3080 IQ3 prompt groups: unchanged.
        ("cuda-linux|qwen4_35b_a3b_q4kxl|v10|g4|r64|rows_txt16", "1536"),
        ("cuda-linux|qwen4_35b_a3b_iq3xxs|v10|g3|r64|rows_txt16", "1536"),
        # #23732's RTX 3060 (PCIe 3) and 3080 Ti (PCIe 4) 12 GB plans.
        ("cuda-linux|qwen4_35b_a3b_q4kxl|v12|g3|r64|rows_txt16_f11931", "1536"),
        ("cuda-linux|qwen4_35b_a3b_q4kxl|v12|g4|r64|rows_txt16_f11931", "1536"),
    ],
)
def test_golden_launch_cells(cell, ubatch):
    rows = dict(
        line.split("  ", 1)
        for line in GOLDEN.read_text().splitlines()
        if line and not line.startswith("#")
    )
    assert f" ub={ubatch} " in f" {rows[cell]} "
