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
        ("qwen4exp", 44692, 53385, 5160, 68.2, 32),  # 340,992 tokens, 1 chat
        (
            "qwen4exp",
            44247,
            53297,
            5513,
            68.2,
            32,
        ),  # 324,608 tokens, 1 chat, ended at 4,082 MiB with 21 states
        (
            "qwen4exp",
            44247,
            53301,
            5500,
            68.2,
            32,
        ),  # the same again, ended at 4,000 MiB with 22 states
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


def _without_states(argv):
    own = ("--ctx-checkpoints", "--port", "--api-key-file", "--slot-save-path")
    left = [a for i, a in enumerate(argv) if a not in own and (i == 0 or argv[i - 1] not in own)]
    return [Path(a).name if a.startswith("/") else a for a in left]  # each run has its own folder


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_spark_keeps_its_context_and_saves_fewer_states(tmp_path):
    """The free memory that Studio read on a real RTX Spark (64 GB), with the released llama-server."""
    # A "*_lib" key or a release tag would put an older build in the place of the released one.
    spark = {
        **{
            k: v
            for k, v in H.PROFILES["spark_win"].items()
            if k not in ("prebuilt", "release_tag") and not k.endswith("_lib")
        },
        "avail_mib": 51327,
        "smi_free_mib": 62871,
        "commit_mib": (53150, 74733),
        # The page file may still grow, which Windows does too late for a server that is already saving states.
        "pagefile_growth": 16384,
    }
    names = (
        "qwen4_35b_a3b_q4kxl_v35",
        "nemochonk_95b_a7b_q4kxl",
        "inkling2_mini_q4kxl",
        "gemma4_26b_a4b_q4kxl",
    )
    cells = {name: H.cell_from_id(f"cuda-win|{name}|v110|g4|r64|spark") for name in names}
    # Less memory for Windows to give: with the states counted as free, this one started without mmap.
    cells["tight"] = H.cell_from_id("cuda-win|qwen4_35b_a3b_iq3xxs|v110|g4|r64|tight")
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    old, new = H.plan_variants(
        tmp_path,
        [
            (list(cells.values()), {"UNSLOTH_SHARED_MEMORY_STATES": "0"}, release),
            (list(cells.values()), {}, release),
        ],
        {"spark": spark, "tight": {**spark, "avail_mib": 55355, "commit_mib": (41516, 73708)}},
    )
    kept = {}
    for name, cell in cells.items():
        before, now = (rows[cell["id"]][2] for rows in (old, new))
        # Nothing but the number of states changes: load mode, prompt cache and context stay.
        assert _without_states(now) == _without_states(before), name
        kept[name] = tuple(int(H.flag(argv, "--ctx-checkpoints") or 32) for argv in (before, now))
    qwen4 = new[cells[names[0]]["id"]][2]
    # That PC planned 324,608 tokens: its start ended at 4,082 MiB with 21 of 32 states, so 20 leave Windows 4 GiB.
    assert abs(int(H.flag(qwen4, "-c")) - 324608) <= 512
    assert H.flag(qwen4, "--ubatch-size") == "2048" and H.flag(qwen4, "--parallel") == "1"
    assert kept[names[0]] == (32, 18)
    # These start with fewer already: with less, an edit of the last message would read more of the chat again.
    assert kept["nemochonk_95b_a7b_q4kxl"] == (15, 15)
    assert kept["inkling2_mini_q4kxl"] == (5, 5)
    assert kept["gemma4_26b_a4b_q4kxl"] == (4, 4)
    assert kept["tight"][1] < kept["tight"][0]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_the_prompt_cache_pays_beside_a_gpu_only(tmp_path):
    profiles = {
        "today": {"lib_names": []},
        "typed": {"lib_names": [], "extra_args": ("--ctx-checkpoints", "4")},
        "cpu": {"lib_names": [], "avail_mib": 50000, "disable_vision": True},
    }
    want = {  # (context, chats, states per chat, MiB of the prompt cache) before and now
        "cuda-linux|gemma4_12b_q4kxl|v24|g4|r64|today": (
            (262144, 4, 2, 9330),
            (262144, 4, 5, 5490),
        ),
        "cpu-linux|gemma4_12b_q4kxl|v00|g0|r64|cpu": ((262144, 4, 2, 8695),) * 2,
    }
    # llama-server keeps its own prompt cache there however short RAM runs, so nothing pays for more states.
    radeon = "rocm-win|gemma4_26b_a4b_q4kxl|v16|g4|r16|auto"
    cells = [*want, radeon, "cuda-linux|gemma4_12b_q4kxl|v24|g4|r64|typed"]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    old, new = H.plan_variants(
        tmp_path,
        [(cells, {"UNSLOTH_STATES_FOR_EDITS": "0"}, release), (cells, {}, release)],
        profiles,
    )

    def facts(plan):
        flags = ("-c", "--parallel", "--ctx-checkpoints", "--cache-ram")
        return tuple(int(H.flag(plan[2], flag)) for flag in flags)

    assert {k: (facts(old[c]), facts(new[c])) for k, c in zip(want, cells)} == want
    assert facts(old[cells[-1]]) == facts(new[cells[-1]])  # a typed number changes nothing
    for plan in (old[radeon][2], new[radeon][2]):
        assert H.flag(plan, "--cache-ram") is None and H.flag(plan, "--ctx-checkpoints") == "2"


@pytest.mark.parametrize(
    "states, step_mib, chats, cache, ram_gb, want",
    [
        (2, 160, 4, 14040, 32, (5, 12120)),  # Inkling 2, 4 chats
        (4, 200, 2, 5506, 32, (5, 5106)),
        (2, 160, 4, None, 32, (5, None)),  # llama-server's own size gives way by itself
        (2, 160, 4, None, 8, (2, None)),  # over an eighth of the RAM
        (2, 160, 4, 3477, 16, (2, 3477)),  # the prompt cache would lose more than half
        (3, 200, 2, 1319, 25, (3, 1319)),  # and would keep less than 1 GiB
        (3, 200, 2, 0, 64, (3, 0)),  # no prompt cache to take from
        (5, 160, 4, 14040, 32, (5, 14040)),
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
        kept = backend._cache_gives_states(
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
            # A second start after a crash drops a cache over llama-server's own size, as it did before it paid.
            dropped = backend._retry_dropped_cache_ram_flags()
            assert dropped == (["--cache-ram", now[1]] if cache > 8192 else [])
            # llama-server's own cache comes back then: the states that the larger one paid for go too.
            second = backend._without_raised_cache_ram(cmd)
            assert H.flag(second, "--cache-ram") == (None if cache > 8192 else now[1])
            assert int(H.flag(second, "--ctx-checkpoints")) == (states if cache > 8192 else now[0])
            assert second[-2:] == ["--port", "1"]
        return now[0], None if now[1] is None else int(now[1])

    assert run() == want
    if cache is not None:
        assert run(sized = False) == (
            states,
            cache,
        )  # a size that Studio did not choose for the free RAM
    monkeypatch.setenv(lc._STATES_FOR_EDITS_ENV, "off")
    assert run() == (states, cache)
