# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Rollback drafters need n_ubatch > n_max + 1 at warm-up (llama.cpp n_keep_tail assert; #22854)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend  # noqa: E402

BIN = "/fake/llama-server"
MTP3 = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]

KEEP_TAIL_ABORT = """\
llama_memory_recurrent:      ROCm0 RS buffer size =   139.62 MiB
sched_reserve: reserve took 66.56 ms, sched copies = 1
cmn          init: llama threadpool init, n_threads = 4
cmn  common_init_: warming up the model with an empty run - please wait ... (--no-warmup to disable)
D:/a/llama.cpp/llama.cpp/llama.cpp/src/llama-batch.cpp:823: GGML_ASSERT(n_ubatch > n_keep_tail) failed"""


def _value(cmd, *flags):
    values = [cmd[i + 1] for i, tok in enumerate(cmd[:-1]) if tok in flags]
    return values[-1] if values else None


@pytest.mark.parametrize(
    "args, env, want",
    [
        (MTP3, {}, 5),
        (["--spec-type", "mtp", "--spec-draft-n-max", "1"], {}, 3),
        (["--spec-type", "draft-dflash2", "--draft-max", "6"], {}, 8),
        (["--spec-type", "draft-dflash,ngram-mod", "--spec-draft-n-max", "4"], {}, 6),
        (["--spec-type", "draft-dspark"], {}, 5),
        (["--spec-type", "draft-mtp"], {"LLAMA_ARG_SPEC_DRAFT_N_MAX": "2"}, 4),
        ([], {"LLAMA_ARG_SPEC_TYPE": "draft-eagle3"}, 5),
        (["--spec-type", "draft-simple", "--spec-draft-n-max", "8"], {}, None),
        (["--spec-default"], {}, None),
        (["--spec-type", "draft-mtp", "--spec-draft-n-max", "0"], {}, None),
        ([], {}, None),
    ],
)
def test_the_floor_is_draft_depth_plus_two_for_rollback_drafters(args, env, want):
    assert lc._rs_keep_tail_batch_floor([BIN, *args], env) == want


@pytest.mark.parametrize(
    "env, caps, want",
    [
        ({"LLAMA_ARG_DRAFT_MAX": "32"}, {}, 34),
        ({"LLAMA_ARG_DRAFT_MAX": "32"}, {"spec_draft_n_max_flag": "--draft-max"}, 34),
        ({"LLAMA_ARG_DRAFT_MAX": "32"}, {"spec_draft_n_max_flag": "--spec-draft-n-max"}, 5),
        ({}, {"spec_draft_n_max_flag": "--spec-draft-n-max", "spec_draft_n_max_default": 16}, 18),
        ({"LLAMA_ARG_SPEC_DRAFT_N_MAX": "4"}, {"spec_draft_n_max_default": 16}, 6),
    ],
)
def test_an_extras_owned_drafter_floors_at_the_depth_the_build_runs(env, caps, want):
    assert lc._rs_keep_tail_batch_floor([BIN, "--spec-type", "draft-mtp"], env, caps) == want


def test_the_launch_floor_reads_the_build_default_depth():
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    caps = {
        "found": True,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
        "spec_draft_n_max_default": 16,
    }
    with patch.object(LlamaCppBackend, "probe_server_capabilities", return_value = caps):
        out = backend._rs_keep_tail_floor_argv(
            [BIN, "--spec-type", "draft-mtp", "-ub", "8"], {}, force = True
        )
    assert _value(out, "-ub") == "18"
    hidden = {"found": True, "spec_draft_n_max_flag": "--spec-draft-n-max"}
    with patch.object(LlamaCppBackend, "probe_server_capabilities", return_value = hidden):
        out = backend._rs_keep_tail_floor_argv(
            [BIN, "--spec-type", "draft-mtp", "-ub", "8"], {}, force = True
        )
    assert _value(out, "-ub") == str(LlamaCppBackend._UNKNOWN_SPEC_DRAFT_N_MAX + 2)


def test_the_reporter_launch_is_raised_to_five():
    cmd = [BIN, "--parallel", "2", "--batch-size", "2", "--flash-attn", "on", *MTP3]
    out, change = lc._raise_rs_keep_tail_batch(cmd, {})
    assert change == (2, 5, 3)
    assert _value(out, "--batch-size") == "5"
    assert lc._launched_batch_sizes(out, {}, None, causal = True) == (5, 5)
    assert [t for i, t in enumerate(out) if i != out.index("--batch-size") + 1] == [
        t for i, t in enumerate(cmd) if i != cmd.index("--batch-size") + 1
    ]


@pytest.mark.parametrize(
    "tail, want_b, want_ub",
    [
        (["-ub", "2"], "5", "5"),
        (["--ubatch-size=3"], "5", None),
        (["-ub", "0"], "5", "0"),
    ],
)
def test_small_hand_typed_sizes_are_raised(tail, want_b, want_ub):
    cmd = [BIN, "--batch-size", "2", *MTP3, *tail]
    out, change = lc._raise_rs_keep_tail_batch(cmd, {})
    assert change is not None and change[1] == 5
    assert _value(out, "--batch-size") == want_b
    if want_ub is not None:
        assert _value(out, "-ub") == want_ub
    else:
        assert "--ubatch-size=5" in out
    assert lc._launched_batch_sizes(out, {}, None, causal = True)[1] >= 5


def test_sizes_that_clear_the_floor_are_kept():
    for cmd in (
        [BIN, "--batch-size", "2", *MTP3, "-b", "8", "-ub", "6"],
        [BIN, *MTP3],
        [BIN, "--batch-size", "5", *MTP3],
        [BIN, "--batch-size", "2", "--spec-default"],
    ):
        out, change = lc._raise_rs_keep_tail_batch(cmd, {})
        assert change is None and out == cmd, cmd


def test_an_environment_only_micro_batch_is_overridden_on_the_command_line():
    out, change = lc._raise_rs_keep_tail_batch([BIN, *MTP3], {"LLAMA_ARG_UBATCH": "2"})
    assert change == (2, 5, 3)
    assert lc._launched_batch_sizes(out, {"LLAMA_ARG_UBATCH": "2"}, None, causal = True)[1] == 5


def test_the_launch_floor_needs_a_recurrent_target_unless_the_crash_showed_the_assert():
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    cmd = [BIN, "--batch-size", "2", *MTP3]
    with patch.object(LlamaCppBackend, "_rollback_state_bytes", lambda self, n = 1: 0):
        assert backend._rs_keep_tail_floor_argv(cmd, {}) == cmd
        assert _value(backend._rs_keep_tail_floor_argv(cmd, {}, force = True), "--batch-size") == "5"
    with patch.object(LlamaCppBackend, "_rollback_state_bytes", lambda self, n = 1: 1 << 20):
        assert _value(backend._rs_keep_tail_floor_argv(cmd, {}), "--batch-size") == "5"


def test_the_assert_pattern_matches_the_reporter_tail_only():
    assert lc._RS_KEEP_TAIL_ASSERT_RE.search(KEEP_TAIL_ABORT)
    assert not lc._RS_KEEP_TAIL_ASSERT_RE.search(
        "GGML_ASSERT(n_tokens_all <= cparams.n_batch) failed"
    )


def _replay(tmp_path, outcomes, extra_args):
    backend, gguf = placement._backend_non_vulkan(tmp_path, memory = [(0, 24_000, 24_576)])
    spawned = []

    def fake_popen(cmd, **kwargs):
        if not cmd or str(cmd[0]) != BIN:
            return placement._REAL_POPEN(cmd, **kwargs)
        spawned.append(list(cmd))
        rc, out = outcomes[len(spawned) - 1] if len(spawned) <= len(outcomes) else (None, "")
        return type(
            "Process",
            (),
            {
                "pid": 100 + len(spawned),
                "stdout": iter([line + "\n" for line in out.splitlines()]),
                "returncode": rc,
                "poll": lambda self: rc,
                "terminate": lambda self: None,
                "wait": lambda self, timeout = None: rc or 0,
                "kill": lambda self: None,
            },
        )()

    def health(timeout, **_kw):
        i = len(spawned)
        if i <= len(outcomes) and outcomes[i - 1][0] is not None:
            backend._stdout_lines = outcomes[i - 1][1].splitlines()
            return False
        return True

    backend._wait_for_health = health
    with patch.object(subprocess, "Popen", side_effect = fake_popen):
        try:
            backend.load_model(
                GgufLoadIntent(
                    gguf_path = str(gguf),
                    model_identifier = "test",
                    gpu_memory_mode = "manual",
                    gpu_layers = 14,
                    extra_args = extra_args,
                )
            )
        except Exception:
            pass
    return spawned


def test_the_assert_retries_at_the_raised_micro_batch_keeping_flash_kv_and_the_drafter(tmp_path):
    extras = [
        "--flash-attn",
        "on",
        "--cache-type-k",
        "q4_0",
        "--cache-type-v",
        "q4_0",
        "-b",
        "2",
        *MTP3,
    ]
    spawned = _replay(tmp_path, [(3221226505, KEEP_TAIL_ABORT)], extras)
    assert len(spawned) == 2, spawned
    first, retry = spawned
    assert lc._launched_batch_sizes(first, {}, None, causal = True)[1] == 2, first
    assert lc._launched_batch_sizes(retry, {}, None, causal = True)[1] == 5, retry
    assert _value(retry, "--flash-attn", "-fa") == "on", retry
    assert _value(retry, "--cache-type-v") == "q4_0", retry
    assert _value(retry, "--spec-type") == "draft-mtp", retry
    assert _value(retry, "--spec-draft-n-max") == "3", retry
    assert "--spec-default" not in retry, retry
