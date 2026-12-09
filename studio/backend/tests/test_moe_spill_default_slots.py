# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Default serving slots for a MoE whose weights do not fit the discrete GPUs, so its experts spill to
host RAM.

Measured with Qwen4-35B-A3B UD-Q4_K_XL (MTP, DFlash2, no drafter) and gemma-4-26B-A4B (MTP) on an RTX
5060 Ti 16 GB and an RTX 4090 24 GB, Studio's own argv per slot count, prebuilt b13075: one chat decodes
and prefills as fast at 2 slots as at 4, Qwen4 gets 12-19% more context, and 1 slot lost 4-32% on two
concurrent chats. So a default count above 2 drops to 2, before the context is sized, and the launch is
the one Studio plans for 2 slots; a count the user chose is never cut."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402
from core.inference import llama_cpp as lc  # noqa: E402

ENV = lc._MOE_SPILL_SLOTS_ENV


@pytest.mark.parametrize(
    "n, share, from_default, env, expected",
    [
        (4, 0.4, True, {}, 2),
        (8, 0.9, True, {}, 2),
        # Everything resident: the slots stay.
        (4, 1.0, True, {}, None),
        # Unpriceable share keeps the slots unless the switch is on.
        (4, None, True, {}, None),
        (4, None, True, {ENV: "on"}, 2),
        # A chosen count, or one already at or below the target.
        (4, 0.4, False, {}, None),
        (2, 0.4, True, {}, None),
        (1, 0.4, True, {}, None),
        # The switch: off keeps, a number sets the count.
        (4, 0.4, True, {ENV: "off"}, None),
        (4, 0.4, True, {ENV: "0"}, None),
        (4, 0.4, True, {ENV: "1"}, 1),
        (4, 0.4, True, {ENV: "3"}, 3),
        (4, 0.4, True, {ENV: "4"}, None),
        (4, 0.4, True, {ENV: "garbage"}, 2),
    ],
)
def test_the_spill_slot_rule(n, share, from_default, env, expected):
    got = lc._moe_spill_default_slots(n, share, slots_from_default = from_default, env = env)
    assert got == expected


def _spilled(
    tmp_path,
    monkeypatch,
    *,
    card_gb = 14,
    moe = True,
    env = None,
):
    monkeypatch.delenv(ENV, raising = False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    backend, gguf, _sidecar = placement._spilled_moe_backend(
        tmp_path, card_mib = card_gb * 1024, moe = moe
    )
    return backend, gguf


def _slots(result) -> str:
    return placement._launched(result, "--parallel")


def test_a_spilled_moe_on_default_slots_launches_two(tmp_path, monkeypatch):
    backend, gguf = _spilled(tmp_path, monkeypatch)
    result = placement._launch_default_slots(backend, gguf)
    assert _slots(result) == "2"
    assert "--kv-unified" in result["cmd"]
    assert backend._slots_cut_for_host_ram is True
    # The ask stays 4, so choosing 4 afterwards is a new load, not the one that is running.
    assert backend._requested_n_parallel == 4
    assert (
        backend._runtime_matches_intent(
            lc.GgufLoadIntent(
                model_identifier = "test",
                n_ctx = backend._requested_n_ctx,
                n_parallel = 4,
                n_parallel_from_default = False,
            ),
            None,
        )
        is False
    )


def test_a_chosen_slot_count_is_never_cut(tmp_path, monkeypatch):
    backend, gguf = _spilled(tmp_path, monkeypatch)
    result = placement._launch_auto_8k(
        backend, gguf, n_ctx = 0, n_parallel = 4, n_parallel_from_default = False
    )
    assert _slots(result) == "4"
    assert backend._slots_cut_for_host_ram is False


@pytest.mark.parametrize("flag", ["--parallel", "-np"])
def test_a_slot_count_in_the_extra_args_is_kept(tmp_path, monkeypatch, flag):
    backend, gguf = _spilled(tmp_path, monkeypatch)
    result = placement._launch_default_slots(backend, gguf, extra_args = [flag, "4"])
    assert _slots(result) == "4"


def test_the_switch_off_keeps_four(tmp_path, monkeypatch):
    backend, gguf = _spilled(tmp_path, monkeypatch, env = {ENV: "off"})
    result = placement._launch_default_slots(backend, gguf)
    assert _slots(result) == "4"
    assert backend._slots_cut_for_host_ram is False


def test_the_switch_sets_the_count(tmp_path, monkeypatch):
    backend, gguf = _spilled(tmp_path, monkeypatch, env = {ENV: "3"})
    result = placement._launch_default_slots(backend, gguf)
    assert _slots(result) == "3"


def test_a_moe_that_fits_keeps_its_slots(tmp_path, monkeypatch):
    backend, gguf = _spilled(tmp_path, monkeypatch, card_gb = 32)
    result = placement._launch_default_slots(backend, gguf)
    assert _slots(result) == "4"
    assert backend._slots_cut_for_host_ram is False


def test_a_dense_model_that_spills_keeps_its_slots(tmp_path, monkeypatch):
    backend, gguf = _spilled(tmp_path, monkeypatch, moe = False)
    result = placement._launch_default_slots(backend, gguf)
    assert _slots(result) == "4"


def test_unified_memory_keeps_its_slots(tmp_path, monkeypatch):
    backend, gguf = _spilled(tmp_path, monkeypatch)
    backend._discrete_gpu_for_expert_spill = lambda *args, **kwargs: False
    result = placement._launch_default_slots(backend, gguf)
    assert _slots(result) == "4"


def test_a_small_card_keeps_its_single_slot(tmp_path, monkeypatch):
    # The 12 GB small-card rule already serves one slot; this rule never raises it.
    backend, gguf = _spilled(tmp_path, monkeypatch, card_gb = 10)
    result = placement._launch_default_slots(backend, gguf)
    assert _slots(result) == "1"
