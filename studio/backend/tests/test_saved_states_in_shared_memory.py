# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto saves as many states of a chat as the memory holds, and keeps those that an edit of the last message needs."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
from core.inference import llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

MIB = 1024 * 1024


# RTX Spark (64 GB): planned MiB without the states, commit free before the start and the lowest one without states.
@pytest.mark.parametrize(
    "arch, planned, before, lowest, state_mib, states",
    [
        ("nemochonk", 44140, 53354, 7423, 54.2, 60),  # 751,872 tokens, 4 chats
        ("inkling2_loop", 47395, 53333, 6337, 171.8, 20),  # 840,448 tokens, 4 chats
        ("qwen4exp", 44485, 53385, 5160, 68.2, 32),  # 340,992 tokens, 1 chat
    ],
)
def test_the_states_that_stay_leave_windows_4_gib(
    monkeypatch, arch, planned, before, lowest, state_mib, states
):
    backend = LlamaCppBackend()
    backend._architecture = arch
    monkeypatch.setattr(lc, "_windows_host_commit_headroom_mib", lambda: before)
    all_states = int(state_mib * states * MIB)
    load = {"model_size": planned * MIB, "host_only_bytes": all_states, "gpus": []}
    kept = all_states - backend._states_past_commit_bytes(load, all_states)
    assert lowest - kept / MIB >= lc._SHARED_MEMORY_COMMIT_KEEP_MIB
    assert kept < all_states
    monkeypatch.setattr(lc, "_windows_host_commit_headroom_mib", lambda: before + 8192)
    assert backend._states_past_commit_bytes(load, all_states) == 0
    monkeypatch.setattr(lc, "_windows_host_commit_headroom_mib", lambda: None)
    assert backend._states_past_commit_bytes(load, all_states) == 0


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_spark_keeps_its_context_and_saves_fewer_states(tmp_path):
    # The page file may still grow, which Windows does too late for a server that is already saving states.
    spark = {
        **H.PROFILES["spark_win"],
        "avail_mib": 51873,
        "commit_mib": (53523, 74733),
        "pagefile_growth": 16384,
    }
    cells = {
        name: H.cell_from_id(f"cuda-win|{name}|v110|g4|r64|spark")
        for name in ("qwen4_35b_a3b_q4kxl", "inkling2_mini_q4kxl", "gemma4_26b_a4b_q4kxl")
    }
    models = str(tmp_path / "models")
    H.materialize(models)
    batches = [
        (list(cells.values()), env, {}) for env in ({}, {"UNSLOTH_SHARED_MEMORY_STATES": "0"})
    ]
    new, old = H.run_plans(batches, models, str(tmp_path), H.usable_cpus(), {"spark": spark})
    kept = {}
    for name, cell in cells.items():
        now, before = (rows[cell["id"]]["argv"] for rows in (new, old))
        for flag in ("-c", "--parallel", "--spec-type"):
            assert H.flag(now, flag) == H.flag(before, flag), name
        kept[name] = tuple(int(H.flag(argv, "--ctx-checkpoints") or 32) for argv in (before, now))
    before, now = kept["qwen4_35b_a3b_q4kxl"]
    assert before == 32 and lc._SHARED_MEMORY_STATES_MIN <= now < 32
    # These start with fewer already: with less, an edit of the last message would read more of the chat again.
    assert kept["inkling2_mini_q4kxl"] == (5, 5)
    assert kept["gemma4_26b_a4b_q4kxl"] == (4, 4)


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_without_a_gpu_a_chat_keeps_the_states_of_its_last_message(tmp_path):
    want = {  # (RAM, free MiB): (context, states per chat) before and now, 4 chats
        (32, 26624): ((65536, 2), (62720, 5)),
        (64, 32768): ((178944, 2), (152832, 5)),
        (32, 22500): ((28160, 2), (28160, 2)),  # 12 more states would leave 256 tokens
    }
    profiles = {f"free{mib}": {"avail_mib": mib, "disable_vision": True} for _, mib in want}
    cells = {(ram, mib): f"cpu-linux|qwen38_27b_q4kxl|v00|g0|r{ram}|free{mib}" for ram, mib in want}
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    old, new = H.plan_variants(
        tmp_path,
        [
            (list(cells.values()), {"UNSLOTH_STATES_FOR_EDITS": "0"}, release),
            (list(cells.values()), {}, release),
        ],
        profiles,
    )

    def facts(plan):
        assert H.flag(plan[2], "--parallel") == "4"
        return int(H.flag(plan[2], "-c")), int(H.flag(plan[2], "--ctx-checkpoints"))

    assert {k: (facts(old[c]), facts(new[c])) for k, c in cells.items()} == want


@pytest.mark.parametrize(
    "states, step_mib, chats, cache, ram_gb, want",
    [
        (2, 160, 4, 14040, 32, (8, 10200)),  # Inkling 2, 4 chats
        (4, 200, 2, 5506, 32, (8, 3906)),
        (6, 160, 4, 14040, 32, (8, 12760)),
        (2, 320, 4, 9330, 64, (5, 5490)),  # the prompt cache keeps half: 5 instead of 8
        (2, 160, 4, None, 32, (8, None)),  # llama-server's own size gives way by itself
        (2, 160, 4, None, 8, (2, None)),  # over an eighth of the RAM
        (2, 160, 4, 3477, 16, (2, 3477)),  # half of the prompt cache is less than 5 states need
        (3, 200, 2, 1319, 25, (3, 1319)),  # it would keep less than 1 GiB
        (3, 200, 2, 0, 64, (3, 0)),  # no prompt cache to take from
        (8, 160, 4, 14040, 32, (8, 14040)),
    ],
)
def test_the_prompt_cache_makes_room_for_the_states_of_the_last_message(
    monkeypatch, states, step_mib, chats, cache, ram_gb, want
):
    def run(sized = True):
        backend = LlamaCppBackend()
        monkeypatch.setattr(backend, "_host_memory_capacity_mib", lambda: ram_gb * 1024)
        flags = [] if cache is None else ["--cache-ram", str(cache)]
        backend._sized_cache_ram_flags = list(flags) if sized else []
        cmd = ["llama-server", *flags, "--ctx-checkpoints", str(states), "--port", "1"]
        kept = backend._states_for_edits(
            cmd,
            n_parallel = chats,
            checkpoint_mib = step_mib,
            checkpoint_flags = ["--ctx-checkpoints", str(states)],
            beside_default_cache = True,
        )
        now = int(H.flag(cmd, "--ctx-checkpoints")), H.flag(cmd, "--cache-ram")
        assert kept == (now[0] if now[0] != states else None)
        if sized and cache is not None:
            assert backend._sized_cache_ram_flags == ["--cache-ram", now[1]]
        return now[0], None if now[1] is None else int(now[1])

    assert run() == want
    if cache is not None:
        assert run(sized = False) == (
            states,
            cache,
        )  # a size that Studio did not choose for the free RAM
    monkeypatch.setenv(lc._STATES_FOR_EDITS_ENV, "off")
    assert run() == (states, cache)
