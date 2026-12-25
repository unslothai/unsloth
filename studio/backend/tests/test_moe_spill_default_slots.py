# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Default serving slots for a MoE whose weights do not fit the discrete GPUs, so its experts spill to
host RAM.

Measured with Qwen4-35B-A3B UD-Q4_K_XL (MTP, DFlash2, no drafter) and gemma-4-26B-A4B (MTP) on an RTX
5060 Ti 16 GB and an RTX 4090 24 GB, Studio's own argv per slot count, prebuilt b13075: one chat decodes
and prefills as fast at 2 slots as at 4, Qwen4 gets 12-19% more context, and 1 slot lost 4-32% on two
concurrent chats. So a default count above 2 drops to 2, before the context is sized, and the launch is
the one Studio plans for 2 slots; a count the user chose is never cut. "Does not fit" is the placement's
own verdict: weights that fit with no useful context beside them spill as well."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _launch_plan_harness as H  # noqa: E402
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


# Free VRAM (MiB) on a 24 GB card where the weights fit and no useful context does, so the experts spill.
_WEIGHTS_FIT_BUT_SPILL = {
    "qwen4_35b_a3b_q4kxl": (24130, 24160, 24400, 24560),
    "qwen4_35b_a3b_iq3xxs": (17080, 17200, 17500),
    "gemma4_26b_a4b_q4kxl": (17800, 17900, 18800),
    "qwen36_35b_a3b_q4kxl": (21960, 22000, 22260),
}


def _free_cells(model, frees):
    return {f: f"cuda-linux|{model}|v24|g4|r64|free_{f}" for f in frees}


def _plan(argv):
    return {
        "fit": H.flag(argv, "--fit"),
        "np": int(H.flag(argv, "--parallel", "-np")),
        "ctx": int(H.flag(argv, "-c", "--ctx-size")),
        "spec": H.flag(argv, "--spec-type"),
        "kv": H.flag(argv, "--cache-type-k", "-ctk"),
    }


def test_more_free_vram_never_gives_a_spilled_moe_a_worse_plan(tmp_path):
    cells = {m: _free_cells(m, frees) for m, frees in _WEIGHTS_FIT_BUT_SPILL.items()}
    resident = _free_cells("qwen4_35b_a3b_iq3xxs", (18000, 18400))
    ids = [c for by in (*cells.values(), resident) for c in by.values()]
    free = {f for by in (*cells.values(), resident) for f in by}
    (plans,) = H.plan_variants(
        tmp_path,
        [(ids, {})],
        profiles = {f"free_{f}": {"free_mib": f, "total_mib": 24564} for f in free},
    )
    for model, by in cells.items():
        got = [_plan(plans[c][2]) for c in by.values()]
        assert [p["fit"] for p in got] == ["on"] * len(got), (model, got)
        # Four slots only with the longer context of the four-slot plan (test_spill_edge_context).
        slots = [p["np"] for p in got]
        assert slots == sorted(slots) and slots[0] == 2 and set(slots) <= {2, 4}, (model, got)
        assert len({p["spec"] for p in got}) == 1, (model, got)
        for kv in {p["kv"] for p in got}:
            ctx = [p["ctx"] for p in got if p["kv"] == kv]
            assert ctx == sorted(ctx), (model, got)
    # A stepped KV cache that keeps a useful context on the GPU still wins, at every slot.
    for cid in resident.values():
        p = _plan(plans[cid][2])
        assert (p["fit"], p["np"]) == ("off", 4), (cid, p)
        assert p["ctx"] >= lc._REASONING_SLOT_CTX_FLOOR, (cid, p)


def test_a_full_second_card_keeps_the_slots_of_a_moe_the_first_card_holds(tmp_path):
    free = {"qwen36_35b_a3b_q4kxl": (22900, 23700), "gemma4_26b_a4b_q4kxl": (19400, 20000)}
    second = {
        "cuda-linux": "NVIDIA GeForce RTX 3060|12288|300|8.6",
        "rocm-linux": "AMD Radeon RX 7600|8176|300",
    }
    profiles = {
        f"{group}_{f}": {"free_mib": f, "total_mib": 24560, "second_gpu": gpu}
        for group, gpu in second.items()
        for by in free.values()
        for f in by
    }
    ids = [
        f"{group}|{model}|v24|g4|r64|{group}_{f}"
        for group in second
        for model, by in free.items()
        for f in by
    ]
    (plans,) = H.plan_variants(tmp_path, [(ids, {})], profiles = profiles)
    got = {cid: _plan(plans[cid][2]) for cid in ids}
    assert {cid: (p["fit"], p["np"]) for cid, p in got.items()} == dict.fromkeys(ids, ("off", 4))
