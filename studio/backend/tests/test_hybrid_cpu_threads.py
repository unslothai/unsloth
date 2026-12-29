# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import core.inference.llama_cpp as llama_cpp
from core.inference.llama_cpp import _hybrid_cpu_default_threads, _linux_math_core_count
from core.inference.llama_server_args import args_repeat

from . import _launch_plan_harness as H
from . import test_gguf_cgroup_v1_quota_threads as _quota

RECORDED = Path(__file__).parent / "fixtures" / "cpu_topology"


def _sys(
    tmp_path,
    siblings,
    p_cpus = None,
):
    cpu, pmu = tmp_path / "cpu", tmp_path / "pmu"
    for i, group in enumerate(siblings):
        d = cpu / f"cpu{i}" / "topology"
        d.mkdir(parents = True)
        (d / "thread_siblings").write_text(f"{sum(1 << c for c in group):x}\n", encoding = "utf-8")
    (cpu / "online").write_text(f"0-{len(siblings) - 1}\n", encoding = "utf-8")
    pmu.mkdir()
    if p_cpus is not None:
        rest = sorted(set(range(len(siblings))) - set(p_cpus))
        for name, cpus in (("cpu_core", sorted(p_cpus)), ("cpu_atom", rest)):
            (pmu / name).mkdir()
            (pmu / name / "cpus").write_text(",".join(map(str, cpus)) + "\n", encoding = "utf-8")
    return cpu, pmu


def _pairs(n):
    return [(c // 2 * 2, c // 2 * 2 + 1) for c in range(2 * n)]


def _single(first, n):
    return [(c,) for c in range(first, first + n)]


HOSTS = {
    "core_ultra_9_285k": (_single(0, 24), range(8), "GenuineIntel", 8, 4),
    "core_ultra_5_245k": (_single(0, 14), range(6), "GenuineIntel", 6, 3),
    "core_ultra_7_258v": (_single(0, 8), range(4), "GenuineIntel", 4, 2),
    "p_cores_not_in_a_row": (_single(0, 20), (0, 1, 6, 7, 12, 13, 18, 19), "GenuineIntel", 8, 4),
    "i9_14900k": (_pairs(8) + _single(16, 16), range(16), "GenuineIntel", 8, 8),
    "i9_14900k_smt_off": (_single(0, 24), range(8), "GenuineIntel", 8, 4),
    "i5_12400_no_e_cores": (_pairs(6), None, "GenuineIntel", 6, 6),
    "ryzen_9950x3d": (_pairs(16), None, "AuthenticAMD", 16, 16),
    "ryzen_ai_two_kinds_of_cores": (_pairs(12), None, "AuthenticAMD", 12, 12),
    "virtual_machine_without_pmu": (_single(0, 8), None, "GenuineIntel", 8, 8),
    "arm_big_little": (_single(0, 8), None, "", 8, 8),
}


@pytest.mark.parametrize("host", HOSTS)
def test_every_p_core_counts_once(tmp_path, host):
    siblings, p_cpus, vendor, now, before = HOSTS[host]
    cpu, pmu = _sys(tmp_path, siblings, p_cpus)
    args = dict(cpu_root = cpu, vendor_id = vendor, event_source_root = pmu)
    assert _linux_math_core_count(**args, halved = False) == now
    assert _linux_math_core_count(**args) == before


def test_threads_numbered_far_apart_are_one_core(tmp_path):
    siblings = [(c % 6, c % 6 + 6) for c in range(12)] + _single(12, 8)
    cpu, pmu = _sys(tmp_path, siblings, range(12))
    args = dict(cpu_root = cpu, vendor_id = "GenuineIntel", event_source_root = pmu)
    assert _linux_math_core_count(**args, halved = False) == 6


def test_offline_threads_are_skipped(tmp_path):
    cpu, pmu = _sys(tmp_path, _pairs(8) + _single(16, 8), range(0, 16, 2))
    (cpu / "online").write_text("0,2,4,6,8,10,12,14,16-23", encoding = "utf-8")
    args = dict(cpu_root = cpu, vendor_id = "GenuineIntel", event_source_root = pmu)
    assert _linux_math_core_count(**args, halved = False) == 8


def test_the_recorded_files_of_a_core_ultra_7_265(tmp_path):
    got = json.loads((RECORDED / "core_ultra_7_265.json").read_text(encoding = "utf-8"))
    cpu, pmu = tmp_path / "cpu", tmp_path / "pmu"
    for i, mask in enumerate(got["thread_siblings"]):
        (cpu / f"cpu{i}" / "topology").mkdir(parents = True)
        (cpu / f"cpu{i}" / "topology" / "thread_siblings").write_text(mask, encoding = "utf-8")
        (cpu / f"cpu{i}" / "cpu_capacity").write_text(got["cpu_capacity"][i], encoding = "utf-8")
    (cpu / "online").write_text(got["online"], encoding = "utf-8")
    for name in ("cpu_core", "cpu_atom"):
        (pmu / name).mkdir(parents = True)
        (pmu / name / "cpus").write_text(got[name], encoding = "utf-8")
    args = dict(cpu_root = cpu, vendor_id = "GenuineIntel", event_source_root = pmu)
    assert _linux_math_core_count(**args, halved = False) == 8
    assert _linux_math_core_count(**args) == 4


def _host(
    monkeypatch,
    tmp_path,
    now,
    before,
    lib = b"",
):
    (tmp_path / "libllama-common.so").write_bytes(b"\x7fELF\0" + lib + b"\0")
    monkeypatch.delenv(llama_cpp._HYBRID_CPU_THREADS_ENV, raising = False)
    monkeypatch.setattr(llama_cpp, "_cpu_restricted", lambda: False)
    monkeypatch.setattr(llama_cpp, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(llama_cpp, "_linux_math_core_count", lambda **_kw: before)
    count = lambda halved = True: before if halved else now  # noqa: E731
    monkeypatch.setattr(llama_cpp._halved_p_cores, "__defaults__", (count,))
    return lambda: tmp_path


@pytest.mark.parametrize(
    "now, before, lib, args, want",
    [
        (8, 4, b"", None, 8),
        (8, 4, b"LLAMA_CPU_HYBRID_TOPOLOGY", None, None),
        (8, 8, b"", None, None),
        (None, None, b"", None, None),
        (8, 4, b"", ["--threads", "3"], None),
        (8, 4, b"", ["-t=3"], None),
        (8, 4, b"", ["--cpu-range", "0-3"], None),
        (8, 4, b"", ["--top-k", "3"], 8),
    ],
)
def test_studio_passes_the_count_only_where_llama_cpp_halves_it(
    monkeypatch, tmp_path, now, before, lib, args, want
):
    lib_dir = _host(monkeypatch, tmp_path, now, before, lib)
    assert _hybrid_cpu_default_threads(lib_dir, args) == want


def test_the_switch_and_other_systems_leave_llama_cpp_alone(monkeypatch, tmp_path):
    lib_dir = _host(monkeypatch, tmp_path, 8, 4)
    monkeypatch.setenv(llama_cpp._HYBRID_CPU_THREADS_ENV, "0")
    assert _hybrid_cpu_default_threads(lib_dir) is None
    monkeypatch.delenv(llama_cpp._HYBRID_CPU_THREADS_ENV)
    monkeypatch.setattr(llama_cpp, "_x86_64_linux", lambda: False)
    assert _hybrid_cpu_default_threads(lib_dir) is None


@pytest.mark.skipif(not hasattr(os, "uname_result"), reason = "the host stand-in needs os.uname")
def test_the_launch_gets_the_count(monkeypatch, tmp_path):
    host = tmp_path / "host"
    host.mkdir()
    _quota._restricted_v1_host(monkeypatch, *_quota._v1_hierarchy(host, {"/": -1}, "/"))
    monkeypatch.setattr(
        llama_cpp.os, "sched_getaffinity", lambda _pid: set(range(16)), raising = False
    )
    restricted = llama_cpp._cpu_restricted
    _host(monkeypatch, tmp_path, 8, 4)
    monkeypatch.setattr(llama_cpp, "_cpu_restricted", restricted)
    monkeypatch.setattr(llama_cpp.os, "cpu_count", lambda: 16)
    assert _quota._launched_threads(tmp_path) == "8"
    assert _quota._launched_threads(tmp_path, n_threads = 3) == "3"
    monkeypatch.setenv("UNSLOTH_CPU_THREADS", "5")
    assert _quota._launched_threads(tmp_path) == "5"
    monkeypatch.delenv("UNSLOTH_CPU_THREADS")
    assert _quota._launched_threads(tmp_path, extra_args = ["--threads", "2"]) == "2"
    for limit, want in ((2, "2"), (6, "4"), (12, "4")):
        monkeypatch.setattr(_quota.cpu_quota, "_cgroup_cpu_limit", lambda *a, n = limit, **k: n)
        assert _quota._launched_threads(tmp_path) == want
    monkeypatch.setattr(_quota.cpu_quota, "_cgroup_cpu_limit", lambda *a, **k: None)
    for cpus, want in ((range(8), "4"), (range(7, 16), "4"), (range(3), "3")):
        monkeypatch.setattr(
            llama_cpp.os, "sched_getaffinity", lambda _pid, c = cpus: set(c), raising = False
        )
        assert _quota._launched_threads(tmp_path) == want
    monkeypatch.setattr(
        llama_cpp.os, "sched_getaffinity", lambda _pid: set(range(16)), raising = False
    )
    monkeypatch.setenv(llama_cpp._HYBRID_CPU_THREADS_ENV, "0")
    assert _quota._launched_threads(tmp_path) is None


CARDS = {
    "rtx5060ti": ("v16|g4", "NVIDIA GeForce RTX 5060 Ti", "12.0", 8, 16376, 15900),
    "rtx3060": ("v12|g3", "NVIDIA GeForce RTX 3060", "8.6", 16, 12288, 11900),
}


@pytest.mark.skipif(
    not llama_cpp._x86_64_linux(), reason = "the planner reads the real host's architecture"
)
@pytest.mark.xdist_group("hybrid_cpu_threads")
def test_studios_own_count_switches_nothing_off(tmp_path):
    H.needs_fork()
    cells, profiles = [], {}
    for card, (vram_link, name, compute, width, total, free) in CARDS.items():
        host = {
            **H.PROFILES["auto"],
            "cuda_card": (name, compute),
            "width": width,
            "total_mib": total,
            "free_mib": free,
            "avail_mib": 58368,
            "cpus": 20,
            "phys": 8,
        }
        for kind, more in {
            "ht": {},
            "hybrid": {"halves": 4},
            "inherited": {"halves": 4, "env": {"LLAMA_ARG_THREADS": "20"}},
            "tb8": {"halves": 4, "extra_args": ["-tb", "8"]},
            "t5": {"halves": 4, "extra_args": ["--threads", "5"]},
        }.items():
            profiles[card + kind] = {**host, **more}
            cells.append(f"cuda-linux|qwen4_35b_a3b_q4kxl|{vram_link}|r64|{card}{kind}")
    rows = H.plan_variants(tmp_path, [(cells, {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles)[0]
    for i in range(0, len(cells), 5):
        ht, hybrid, inherited, tb8, t5 = (_plan(rows[c]) for c in cells[i : i + 5])
        assert ht[1]["LLAMA_MOE_CPU_MISS"] == "1"
        assert (ht[2], hybrid[2], t5[2]) == (None, "8", "5")
        assert hybrid[:2] == ht[:2]
        assert inherited[:2] == ht[:2]
        assert tb8[:2] == ht[:2]
        assert "LLAMA_MOE_CPU_MISS" not in t5[1]


def _plan(row):
    result, _state, argv = row
    out, skip = [], False
    for arg in argv[1:]:
        if skip:
            skip = False
        elif arg in ("-m", "--port", "--api-key", "--chat-template-file", "--threads", "-tb"):
            skip = True
        else:
            out.append(arg)
    return out, result["env_added"], H.flag(argv, "--threads")


def test_only_studios_own_count_is_not_the_users(monkeypatch, tmp_path):
    _host(monkeypatch, tmp_path, 8, 4)
    by_user = llama_cpp._threads_set_by_user
    assert not by_user(["llama-server"]) and not by_user(["llama-server", "--threads", "8"])
    assert by_user(["llama-server", "--threads", "4"]) and by_user(["llama-server", "-t=6"])
    monkeypatch.setattr(llama_cpp, "_cpu_restricted", lambda: True)
    assert by_user(["llama-server", "--threads", "8"])
    monkeypatch.setattr(llama_cpp, "_cpu_restricted", lambda: False)
    monkeypatch.setenv(llama_cpp._HYBRID_CPU_THREADS_ENV, "0")
    assert by_user(["llama-server", "--threads", "8"])


def test_the_prompt_count_follows_the_count_in_the_command():
    server = ["llama-server", "--threads", "8"]
    assert args_repeat(["-tb", "8"], server) and args_repeat(["-tb", "8"], server, 8)
    assert not args_repeat(["-tb", "4"], server, 8)
    assert not args_repeat(["-tb", "8"], [*server, "-tb", "4"], 8)


def test_a_saved_former_count_is_planned_as_auto_did_with_it(monkeypatch, tmp_path):
    lib_dir = _host(monkeypatch, tmp_path, 8, 4, b"LLAMA_CPU_HYBRID_TOPOLOGY")
    former = llama_cpp._former_auto_threads
    assert former(["-t", "4"]) == former(["--no-warmup", "--threads", "4"]) == 4
    for args in (None, ["-t", "6"], ["-t", "8"], ["-tb", "4"], ["-t", "4", "-t", "6"]):
        assert former(args) is None
    monkeypatch.setattr(llama_cpp._AS_AUTO_PLAN, "threads", 4)
    # Also where llama.cpp would count 8 by itself.
    assert _hybrid_cpu_default_threads(lib_dir) == 4
    assert llama_cpp._server_thread_count() == 4
    assert not llama_cpp._threads_set_by_user(["llama-server", "--threads", "4"])
    monkeypatch.setattr(llama_cpp._AS_AUTO_PLAN, "threads", None)
    monkeypatch.setattr(llama_cpp, "_cpu_restricted", lambda: True)
    assert former(["-t", "4"]) is None


@pytest.mark.skipif(
    not llama_cpp._x86_64_linux(), reason = "the planner reads the real host's architecture"
)
@pytest.mark.xdist_group("hybrid_cpu_threads")
def test_a_saved_former_count_keeps_autos_launch(tmp_path):
    H.needs_fork()
    host = {"cpus": 20, "phys": 8, "halves": 4, "width": 8, "avail_mib": 58368}
    profiles = {
        "auto": host,
        "saved": {**host, "extra_args": ["-t", "4"]},
        "warm": {**host, "extra_args": ["--threads", "4", "--no-warmup"]},
    }
    bases = [
        f"cuda-linux|{model}|g4|r64|"
        for model in (
            "qwen4_35b_a3b_q4kxl_v35|v12",
            "qwen4_35b_a3b_iq3xxs_v35|v8",
            "gemma4_26b_a4b_q4kxl|v8",
        )
    ]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    now, former = H.plan_variants(
        tmp_path,
        [
            ([b + name for b in bases for name in ("saved", "warm")], {}, release),
            ([b + "auto" for b in bases], {"UNSLOTH_HYBRID_CPU_THREADS": "0"}, release),
        ],
        profiles,
    )
    for base in bases:
        want = _plan(former[base + "auto"])
        for name in ("saved", "warm"):
            got = _plan(now[base + name])
            assert ([a for a in got[0] if a != "--no-warmup"], got[1]) == want[:2]
            assert got[2] == "4"
