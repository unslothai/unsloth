# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""M5 Pro / Max launches with MoE experts on the CPU run Super + half the Performance cores."""

import ast
from pathlib import Path

import pytest

import core.inference.llama_cpp as lc


def _fake_sysctl(table):
    def read(name, as_str = False):
        value = table.get(name)
        if value is None:
            return None
        if as_str:
            return str(value)
        return int(value) if int(value) > 0 else None

    return read


def _chip(
    first_name,
    first,
    second_name,
    second,
    levels = 2,
):
    return {
        "hw.nperflevels": levels,
        "hw.perflevel0.name": first_name,
        "hw.perflevel0.physicalcpu": first,
        "hw.perflevel1.name": second_name,
        "hw.perflevel1.physicalcpu": second,
    }


M5_MAX = _chip("Super", 6, "Performance", 12)
M5_PRO_15 = _chip("Super", 5, "Performance", 10)
M5_PRO_18 = _chip("Super", 6, "Performance", 12)
M5_BASE = _chip("Super", 4, "Efficiency", 6)
M4_MAX = _chip("Performance", 12, "Efficiency", 4)
ONE_LEVEL_VM = {
    "hw.nperflevels": 1,
    "hw.perflevel0.name": "Performance",
    "hw.perflevel0.physicalcpu": 8,
}
UNNAMED = {"hw.nperflevels": 2, "hw.perflevel0.physicalcpu": 6, "hw.perflevel1.physicalcpu": 12}

SPILLED = ["-m", "q4.gguf", "--n-cpu-moe", "20"]
RESIDENT = ["-m", "q9b.gguf", "--fit", "on"]


@pytest.fixture
def darwin(monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "darwin")


@pytest.mark.parametrize(
    "table, expected",
    [
        (M5_MAX, 12),  # measured: +4.8-6.2% decode over 6, 18 is 2-6% slower
        (M5_PRO_15, 10),
        (M5_PRO_18, 12),
        (M5_BASE, None),  # efficiency cores never count
        (M4_MAX, None),
        (ONE_LEVEL_VM, None),
        (UNNAMED, None),
        ({}, None),
    ],
)
def test_super_plus_half_performance(darwin, table, expected):
    assert lc._apple_cpu_moe_threads(SPILLED, {}, sysctl = _fake_sysctl(table)) == expected


@pytest.mark.parametrize(
    "argv, env",
    [
        (["--cpu-moe"], {}),
        (["-ncmoe", "8"], {}),
        (["--n-cpu-moe=20"], {}),
        (["-ot", "blk\\.(1[0-9])\\.ffn_.*_exps\\.=CPU"], {}),
        (["--override-tensor=exps=CPU"], {}),
        ([], {"LLAMA_ARG_N_CPU_MOE": "20"}),
        ([], {"LLAMA_ARG_CPU_MOE": "1"}),
        ([], {"LLAMA_ARG_OVERRIDE_TENSOR": "ffn_.*_exps=CPU"}),
    ],
)
def test_cpu_expert_plans_engage(darwin, argv, env):
    assert (
        lc._apple_cpu_moe_threads(["-m", "x.gguf", *argv], env, sysctl = _fake_sysctl(M5_MAX)) == 12
    )


@pytest.mark.parametrize(
    "argv, env",
    [
        (RESIDENT, {}),
        (["--n-cpu-moe", "0"], {}),
        (["-ot", "exps=MTL0"], {}),
        (["-ot", "token_embd=CPU"], {}),  # not an expert tensor
        ([], {"LLAMA_ARG_N_CPU_MOE": "0"}),
    ],
)
def test_resident_plans_unchanged(darwin, argv, env):
    assert lc._apple_cpu_moe_threads(argv, env, sysctl = _fake_sysctl(M5_MAX)) is None


@pytest.mark.parametrize(
    "value, expected", [(None, 12), ("", 12), ("1", 12), ("0", None), (" 0 ", None)]
)
def test_default_on_with_kill_switch(darwin, value, expected):
    env = {} if value is None else {"UNSLOTH_APPLE_FAST_CORES": value}
    assert lc._apple_cpu_moe_threads(SPILLED, env, sysctl = _fake_sysctl(M5_MAX)) == expected


def test_not_macos(monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    assert lc._apple_cpu_moe_threads(SPILLED, {}, sysctl = _fake_sysctl(M5_MAX)) is None


def test_thread_cap_wins(darwin):
    read = _fake_sysctl(M5_MAX)
    assert lc._apple_cpu_moe_threads(SPILLED, {"UNSLOTH_CPU_THREADS": "8"}, sysctl = read) == 8
    assert lc._apple_cpu_moe_threads(SPILLED, {"UNSLOTH_CPU_THREADS": "64"}, sysctl = read) == 12


@pytest.mark.parametrize(
    "flag", [["-C", "0x3f"], ["--cpu-mask=0x3f"], ["--cpu-range", "0-5"], ["-Cr", "0-5"]]
)
def test_affinity_flags_keep_default(darwin, flag):
    assert lc._apple_cpu_moe_threads([*SPILLED, *flag], {}, sysctl = _fake_sysctl(M5_MAX)) is None


def test_sysctl_failure_is_none(darwin):
    assert lc._apple_cpu_moe_threads(SPILLED, {}, sysctl = lambda name, as_str = False: None) is None
    assert lc._apple_sysctl("hw.this.does.not.exist") is None


def test_launch_wiring_keeps_user_precedence():
    """Only reached with no user -t and no other chosen count (n_threads already holds UNSLOTH_CPU_THREADS), on
    Studio's argv plus the user's extras, and emitted through the --threads append a user -t skips."""
    src = Path(lc.__file__).read_text(encoding = "utf-8")
    hits = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.If) and any(
            isinstance(n, ast.Call) and getattr(n.func, "id", None) == "_apple_cpu_moe_threads"
            for n in ast.walk(node)
        ):
            call = next(
                n
                for n in ast.walk(node)
                if isinstance(n, ast.Call)
                and getattr(n.func, "id", None) == "_apple_cpu_moe_threads"
            )
            hits.append(
                (ast.unparse(node.test), ast.unparse(call.args[0]), ast.unparse(call.args[1]))
            )
    assert hits == [
        (
            "launch_threads is None and (not threads_overridden)",
            "[*cmd, *(str(a) for a in extra_args or ())]",
            "os.environ",
        )
    ]
    assert "if not threads_overridden and launch_threads is not None and launch_threads > 0:" in src
    assert "n_threads = intent.n_threads if (intent.n_threads or 0) > 0 else thread_cap" in src
