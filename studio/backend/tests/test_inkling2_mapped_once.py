# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Inkling-2 mapped MoE cache: llama.cpp prices the looped core's experts once per pass, so Studio
turns its direct-I/O reader off when the physical experts fit RAM once."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (str(_BACKEND_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import core.inference.llama_cpp as lc  # noqa: E402

MIB = 1 << 20
# Inkling-2-Mini-UD-Q4_K_XL: 15,066 MiB of routed experts in the GGUF.
EXPERTS = 15066 * MIB
ARGV = ["llama-server", "-m", "m.gguf", "--cache-ram", "2306", "--moe-cache-mib", "auto"]
# 15066 + 2306 + 3072 headroom.
EDGE_MIB = 20444


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (lc._INKLING_MAPPED_ONCE_ENV, lc._MOE_CACHE_DIRECT_IO_GUARD_ENV):
        monkeypatch.delenv(name, raising = False)


def test_fits_at_the_edge():
    assert lc._inkling_mapped_fits(ARGV, {}, EXPERTS, EDGE_MIB)
    assert lc._inkling_mapped_fits(ARGV, {}, EXPERTS, 21400)
    assert not lc._inkling_mapped_fits(ARGV, {}, EXPERTS, EDGE_MIB - 1)
    # The 18 GiB control keeps the reader.
    assert not lc._inkling_mapped_fits(ARGV, {}, EXPERTS, 18400)


def test_prompt_cache_is_charged_in_full():
    big = [*ARGV[:4], "8000", *ARGV[5:]]
    assert not lc._inkling_mapped_fits(big, {}, EXPERTS, 21400)


@pytest.mark.parametrize("avail", [None, 0])
def test_unknown_ram_or_bytes_stands_down(avail):
    assert not lc._inkling_mapped_fits(ARGV, {}, EXPERTS, avail)
    assert not lc._inkling_mapped_fits(ARGV, {}, 0, 21400)


@pytest.mark.parametrize("value", ["0", "1"])
def test_user_direct_io_wins(value):
    assert not lc._inkling_mapped_fits(ARGV, {lc._MOE_CACHE_DIRECT_IO_ENV: value}, EXPERTS, 21400)


def test_empty_user_value_reads_as_unset():
    assert lc._inkling_mapped_fits(ARGV, {lc._MOE_CACHE_DIRECT_IO_ENV: ""}, EXPERTS, 21400)


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_kill_switch(monkeypatch, value):
    monkeypatch.setenv(lc._INKLING_MAPPED_ONCE_ENV, value)
    assert not lc._inkling_mapped_fits(ARGV, {}, EXPERTS, 21400)


def test_on_by_default_and_explicit_on(monkeypatch):
    assert lc._inkling_mapped_fits(ARGV, {}, EXPERTS, 21400)
    monkeypatch.setenv(lc._INKLING_MAPPED_ONCE_ENV, "1")
    assert lc._inkling_mapped_fits(ARGV, {}, EXPERTS, 21400)


def test_guard_off_leaves_the_reader_alone():
    env = {lc._MOE_CACHE_DIRECT_IO_GUARD_ENV: "off"}
    assert not lc._inkling_mapped_fits(ARGV, env, EXPERTS, 21400)


@pytest.mark.parametrize(
    "argv,env",
    [
        (["llama-server", "--cache-ram", "2306", "--moe-cache-mib", "4096"], {}),
        (["llama-server", "--cache-ram", "2306"], {}),
        (["llama-server", "--moe-cache-mib", "auto"], {}),
        (["llama-server", "--cache-ram", "-1", "--moe-cache-mib", "auto"], {}),
        (["llama-server", "--cache-ram", "1", "--cache-ram", "2", "--moe-cache-mib", "auto"], {}),
        ([*ARGV, "-lm", "mmap"], {}),
        (ARGV, {"LLAMA_ARG_MOE_CACHE_MIB": "auto"}),
    ],
)
def test_other_plans_stand_down(argv, env):
    assert not lc._inkling_mapped_fits(argv, env, EXPERTS, 21400)


def test_override_sits_before_the_spawn_and_after_the_guard():
    import inspect

    src = inspect.getsource(lc.LlamaCppBackend)
    guard = src.index("_guard_moe_cache_direct_io(run_cmd")
    once = src.index("_inkling_mapped_fits(")
    spawn = src.index("_spawn_argv = self._device_fit_target_argv(")
    assert guard < once < spawn
    gate = src[src.rindex("if (", 0, once) : once]
    assert 'self._architecture == "inkling2_loop"' in gate
    assert "_moe_cache_on_mmap" in gate and "not extra_args" in gate
