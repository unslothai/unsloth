# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One-slot Inkling 2 on one CUDA card is planned as llama.cpp runs it: no KQ mask, and a wider micro-batch's compute
buffer holds cached experts again between prompts (UNSLOTH_INKLING_ONE_SLOT_FIT=0 turns it off)."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (str(_BACKEND_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

pytestmark = pytest.mark.xdist_group("inkling_one_slot_fit")

SWITCH = "UNSLOTH_INKLING_ONE_SLOT_FIT"
CAUSAL = "LLAMA_INKLING_BANDED_CAUSAL"
OFF = {SWITCH: "0"}
BORROWS = b"%s: %s: moved %zu layers (%s) to the compute buffer, %d slots, for ubatches of up to %u tokens\n"
MIB = 1 << 20


@pytest.fixture
def lib(monkeypatch, tmp_path):
    def write(data: bytes) -> str:
        (tmp_path / "libllama.so").write_bytes(b"\0" + data + b"\0")
        monkeypatch.setattr(lc, "_llama_lib_dir", lambda _binary: tmp_path)
        lc._lib_matches.cache_clear()
        return str(tmp_path / "llama-server")

    return write


@pytest.mark.parametrize(
    "env, marker, on",
    [
        ({}, True, True),
        ({SWITCH: "1"}, True, True),
        (OFF, True, False),
        ({}, False, False),
        ({SWITCH: "1"}, False, False),
        ({CAUSAL: "1"}, True, True),
        ({CAUSAL: "0"}, True, False),
        ({CAUSAL: "yes"}, True, False),
    ],
)
def test_the_rule_needs_the_build_and_the_users_env(lib, env, marker, on):
    causal = CAUSAL.encode() if marker else b"LLAMA_INKLING_BANDED_CAUSAL_SEQS"
    assert lc._inkling2_one_slot_causal(lib(causal + b"\0" + BORROWS), env) is on
    # r14.2 keeps no mask either, but leaves the compute buffer empty between prompts.
    assert lc._inkling2_one_slot_causal(lib(causal), env) is False


def test_a_build_that_fills_the_compute_buffer_is_told_by_its_log_line(lib):
    assert lc._moe_cache_borrows_compute(lib(BORROWS)) is True
    assert lc._moe_cache_borrows_compute(lib(b"nothing")) is False
    assert lc._moe_cache_borrows_compute(None) is False


@pytest.mark.parametrize("ub", [512, 2048])
def test_one_slot_prices_no_mask(ub):
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._architecture = "inkling2_loop"
    backend._sliding_window = 1024
    backend._inkling2_banded_support = lc._Inkling2BandedSupport("cuda", banded_pos = True)
    price = lambda ctx, slots = 1, **kw: backend._inkling2_banded_pos_reserve_bytes(
        ctx, ub, n_parallel = slots, **kw
    )
    masked, slots4 = price(93440), price(93440, 4)
    full = price(93440, swa_full = True)
    backend._inkling2_one_slot = True
    # r15 on an RTX 3060 and an RTX 5070: 1,136.92 MiB at 148,992 and at 148,480 cells.
    assert price(93440) == price(148992) == LlamaCppBackend._INKLING2_BANDED_POS_BYTES_PER_UB * ub
    assert masked - price(93440) == 2 * ub * 93440
    assert price(93440, 4) == slots4
    # The sliding layers keep the mask of --swa-full.
    assert full - price(93440, swa_full = True) == 2 * ub * 93440


@pytest.mark.parametrize("cancelled", [False, True])
def test_a_plan_that_loses_the_cache_is_made_again_without_the_rule(cancelled):
    backend, seen = LlamaCppBackend.__new__(LlamaCppBackend), []
    backend._serial_load_lock, backend._cancel_event = threading.RLock(), threading.Event()

    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        seen.append(getattr(lc._INKLING_MASK_PLAN, "active", False))
        if not seen[-1]:
            if cancelled:
                self._cancel_event.set()
            raise lc._InklingMaskPlan()
        return True

    planned = lc._plan_again_with_inkling_mask(load)
    for _ in range(2):  # the next load asks for the rule again
        assert planned(backend, None) is not cancelled
        assert seen == ([False] if cancelled else [False, True]), seen
        assert lc._INKLING_MASK_PLAN.active is False
        seen.clear()


CARDS = ("v08|g4|r64", "v10|g3|r64", "v12|g3|r64", "v16|g4|r64")


def _cells(
    group,
    lib,
    cards = CARDS,
):
    return [f"{group}|inkling2_mini_q4kxl|{card}|{lib}" for card in cards]


# No expert cache on pinned experts: 16 GB of RAM, and one slot of a model that fits the card.
UNCACHED = [
    f"cuda-linux|inkling2_mini_{model}|ink_r15"
    for model in ("q4kxl|v08|g4|r16", "iq2xxs|v24|g4|r32")
]
# llama.cpp refuses the cache that the wider step leaves here (UD-Q2_K_XL on 6 GB: 1,715 MiB, minimum 2,191).
UNDER_MINIMUM = ["cuda-linux|inkling2_mini_iq2xxs|v06|g4|r64|ink_r15"]
OTHERS = [
    "cuda-linux|gemma4_26b_a4b_q4kxl|v08|g4|r64|auto",
    "cuda-linux|qwen4_35b_a3b_iq3xxs|v08|g4|r64|auto",
]


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    cells = _cells("cuda-linux", "ink_r15") + _cells("cuda-linux", "ink_r142")
    cells += _cells("cuda-win", "ink_r15", CARDS[:3])
    cells += [
        "cuda-linux|inkling2_mini_q4kxl|v08|g4|r32|ink_r15",
        *UNCACHED,
        *UNDER_MINIMUM,
        *OTHERS,
    ]
    off, on = H.plan_variants(tmp_path_factory.mktemp("ink"), [(cells, OFF), (cells, {})])
    argv = lambda res: {cid: row[2] for cid, row in res.items()}
    return argv(off), argv(on)


def _num(argv, *names):
    value = H.flag(argv, *names)
    return None if value is None else int(value)


def test_an_8_gb_card_reads_prompts_in_steps_of_2048_and_keeps_its_cache(plans):
    off, on = plans
    [cell] = _cells("cuda-linux", "ink_r15", CARDS[:1])
    assert _num(off[cell], "--ubatch-size") is None and _num(off[cell], "--fit-target") == 640
    assert _num(on[cell], "--ubatch-size") == 2048 and _num(on[cell], "--fit-target") == 672
    assert H.flag(on[cell], "--moe-cache-mib") == H.flag(off[cell], "--moe-cache-mib") == "auto"
    assert _num(on[cell], "-c") > _num(off[cell], "-c")


@pytest.mark.parametrize("card", CARDS[1:3])
def test_10_and_12_gb_cards_gain_context_and_cache(plans, card):
    off, on = plans
    [cell] = _cells("cuda-linux", "ink_r15", (card,))
    assert _num(on[cell], "--ubatch-size") == _num(off[cell], "--ubatch-size") == 2048
    assert H.flag(off[cell], "--fit-target") is None and _num(on[cell], "--fit-target") == 672
    grown = _num(on[cell], "-c") / _num(off[cell], "-c")
    assert 1.03 < grown < 1.10
    # K/V cells cost 17.4 KiB at q8_0: the 352 MiB more for the fitter cover the longer context.
    assert (_num(on[cell], "-c") - _num(off[cell], "-c")) * 17408 < 352 * MIB


def test_every_other_launch_keeps_its_plan(plans):
    off, on = plans
    for cell in [
        *_cells("cuda-linux", "ink_r15", CARDS[3:]),
        *_cells("cuda-linux", "ink_r142"),
        *UNCACHED,
        *OTHERS,
    ]:
        assert on[cell] == off[cell], cell


def test_a_cache_llama_cpp_would_refuse_keeps_the_old_plan(plans):
    off, on = plans
    [cell] = UNDER_MINIMUM
    assert H.flag(off[cell], "--moe-cache-mib") == "auto"
    assert on[cell] == off[cell]


def test_the_smallest_cache_is_llama_cpps():
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._n_experts, backend._expert_used_count = 128, 8
    backend._n_layers, backend._nextn_predict_layers = 5, 1
    backend._loop_start, backend._loop_end, backend._loop_count = 1, 3, 3
    down, wide = "ffn_down_exps.weight", "ffn_gate_up_exps.weight"
    sizes = {
        0: (256, 128),
        1: (128, 128),
        2: (128, 128),
        3: (128, 128),
        4: (64, 64),
    }  # MiB per layer
    table = {
        f"blk.{i}.{name}": mib * MIB
        for i, pair in sizes.items()
        for name, mib in zip((down, wide), pair)
    }
    table["blk.0.ffn_down_exps.scale"] = 512
    backend._gguf_tensor_table = lambda _path: table
    # Layers 1 and 2 run three times: 384 + 7 * 256 MiB, and the first layer is a group of its own.
    # The MTP block, the last one, is never cached.
    assert backend._moe_cache_min_bytes("m") == 2 * 384 * MIB * 9 * 2176 // (128 * 384)
    backend._gguf_tensor_table = lambda _path: None
    assert backend._moe_cache_min_bytes("m") == 0


def test_the_prompt_cache_keeps_its_ram(plans):
    """The experts are in host RAM either way: the wider step may only cost the sliding window's own growth."""
    off, on = plans
    cell = "cuda-linux|inkling2_mini_q4kxl|v08|g4|r32|ink_r15"
    assert _num(on[cell], "--ubatch-size") == 2048
    assert _num(on[cell], "--cache-ram") >= _num(off[cell], "--cache-ram") - 192


def test_windows_never_trades_its_cache_for_the_wider_step(plans):
    """WDDM's larger reserve leaves an 8 GB card just above the smallest cache Auto adds."""
    off, on = plans
    for cell in _cells("cuda-win", "ink_r15", CARDS[:3]):
        assert (
            H.flag(on[cell], "--moe-cache-mib") == H.flag(off[cell], "--moe-cache-mib") == "auto"
        ), cell
        assert _num(on[cell], "-c") >= _num(off[cell], "-c"), cell
        assert (_num(on[cell], "--ubatch-size") or 512) >= (
            _num(off[cell], "--ubatch-size") or 512
        ), cell
        # Only the Linux reserve was measured.
        assert (_num(on[cell], "--fit-target") or 1024) >= (
            _num(off[cell], "--fit-target") or 1024
        ), cell
