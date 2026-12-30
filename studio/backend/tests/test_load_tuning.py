# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.inference import load_tuning as lt  # noqa: E402

SETUPS = (lt.QWEN4_10GB, lt.QWEN4_4090, lt.QWEN4_PICKED_Q8, lt.GEMMA_PAIR)


def _matching(**kw):
    card = kw.pop("card", "nvidia geforce rtx 4090")
    facts = dict(
        architecture = "qwen4exp",
        file_name = "qwen4-35b-a3b-ud-q4_k_xl-00001-of-00002.gguf",
        cards = [(0, 23200)],
        picked_cards = None,
        tensor_parallel = False,
        switched_off = lambda _name: False,
        backend = lambda: "cuda",
        linux_x86 = lambda: True,
        link_gbps = lambda: 31.5,
        card_named = lambda pattern: pattern.search(card) is not None,
    )
    facts = lt.SetupFacts(**{**facts, **kw})
    return [setup for setup in SETUPS if setup.matches(facts)]


TEN_GB = dict(cards = [(0, 9928)], link_gbps = lambda: lt.PCIE_3_X16_GBPS)
FREE_4090 = dict(cards = [(0, 24100)])
GEMMA = dict(architecture = "gemma4", file_name = "gemma-4-26b-a4b-it-ud-q4_k_xl.gguf")


@pytest.mark.parametrize(
    "facts, setups",
    [
        ({}, [lt.QWEN4_4090]),
        (dict(picked_cards = [0]), [lt.QWEN4_4090]),
        (dict(picked_cards = [1]), []),
        (dict(tensor_parallel = True), []),
        (dict(cards = []), []),
        (dict(cards = [(0, 23200), (1, 23200)]), []),
        (dict(cards = [(0, None)]), []),
        (dict(cards = [(0, 22 * 1024)]), []),
        (dict(cards = [(0, 23552)]), [lt.QWEN4_4090]),
        (dict(card = "nvidia rtx 4500 ada generation"), []),
        (dict(link_gbps = lambda: None), []),
        (dict(link_gbps = lambda: lt.PCIE_4_X8_GBPS), [lt.QWEN4_4090]),
        (dict(link_gbps = lambda: 7.9), []),
        (dict(linux_x86 = lambda: False), []),
        (FREE_4090, [lt.QWEN4_PICKED_Q8]),
        ({**FREE_4090, "card": "nvidia geforce rtx 3090"}, [lt.QWEN4_PICKED_Q8]),
        (TEN_GB, [lt.QWEN4_10GB]),
        ({**TEN_GB, "cards": [(0, 11264)]}, []),
        ({**TEN_GB, "link_gbps": lambda: 31.5}, []),
        ({**TEN_GB, "link_gbps": lambda: None}, []),
        (GEMMA, [lt.GEMMA_PAIR]),
        ({**GEMMA, "backend": lambda: "rocm"}, []),
        ({**GEMMA, "file_name": "gemma-4-26b-a4b-it-ud-iq3_xxs.gguf"}, []),
    ],
)
def test_the_setup_a_load_matches(facts, setups):
    assert _matching(**facts) == setups


@pytest.mark.parametrize(
    "facts, setup",
    [
        ({}, lt.QWEN4_4090),
        (FREE_4090, lt.QWEN4_PICKED_Q8),
        (TEN_GB, lt.QWEN4_10GB),
        (GEMMA, lt.GEMMA_PAIR),
    ],
)
def test_a_switch_turns_its_setting_off(facts, setup):
    assert _matching(**facts, switched_off = lambda name: name == setup.switch) == []


def test_another_model_runs_no_probe():
    def probe(*_a):
        raise AssertionError("probed the host for an unrelated model")

    probes = ("switched_off", "backend", "linux_x86", "link_gbps", "card_named")
    assert _matching(architecture = "llama", **dict.fromkeys(probes, probe)) == []


def test_only_a_setup_with_a_link_limit_reads_the_link():
    # A failed reading is not kept, so an extra one could change a later decision.
    reads = []
    assert _matching(**GEMMA, link_gbps = lambda: reads.append(1)) == [lt.GEMMA_PAIR]
    assert _matching(cards = [(0, 12000)], link_gbps = lambda: reads.append(1)) == []
    assert reads == []
