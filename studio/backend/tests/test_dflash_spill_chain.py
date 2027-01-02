# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (str(_BACKEND_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402
from test_mtp_drafter_companion import _gguf_header  # noqa: E402

pytestmark = pytest.mark.xdist_group("dflash_ngram_chain_plan")

SWITCH = "UNSLOTH_DFLASH_SPILL_CHAIN"
CHAIN_SWITCH = "UNSLOTH_DFLASH_NGRAM_CHAIN"
MIB = 1024 * 1024
TARGET = 15_249 * MIB  # 14,225 MiB of layers plus the 1 GiB KV floor
CHAIN = "ngram-mod:24/48/64,dflash:3+md"
CHAIN_CMD = ["llama-server", "--parallel", "1", "--spec-type", "ngram-mod,draft-dflash"]


@pytest.mark.parametrize(
    "free_mib, totals_mib, backend, expected",
    [
        (11_865, [12_227], "cuda", True),
        (7_850, [8_188], "cuda", True),  # 8 GB, measured by holding the 12 GB card to it
        (7_600, [8_188], "cuda", False),  # past the measured size range
        (12_150, [12_282], "cuda", True),
        (12_300, [15_360], "cuda", False),
        (14_900, [15_360], "cuda", False),
        (15_800, [16_376], "cuda", False),  # the target fits
        (13_800, [16_376], "cuda", False),
        (11_865, [24_564], "cuda", False),
        (11_865, [12_227, 12_288], "cuda", False),
        (11_865, [], "cuda", False),
        (11_865, [0], "cuda", False),
        (11_865, [12_227], "rocm", False),
        (11_865, [12_227], "vulkan", False),
        (0, [12_227], "cuda", False),
    ],
)
def test_size_range(free_mib, totals_mib, backend, expected):
    fits = lc._dflash_spill_chain_fits(
        TARGET, free_mib * MIB, totals_mib = totals_mib, backend = backend, cores = 8
    )
    assert fits is expected


@pytest.mark.parametrize(
    "cores, expected", [(8, True), (64, True), (7, False), (2, False), (None, False)]
)
def test_needs_eight_physical_cores(cores, expected):
    fits = lc._dflash_spill_chain_fits(
        TARGET, 11_865 * MIB, totals_mib = [12_227], backend = "cuda", cores = cores
    )
    assert fits is expected


@pytest.mark.parametrize(
    "env, expected",
    [
        ({}, True),
        *[({SWITCH: raw}, True) for raw in ("", "auto", "1", "on")],
        *[({SWITCH: raw}, False) for raw in ("0", "off", "false", "no", "never", " OFF ")],
        ({CHAIN_SWITCH: "0"}, False),  # never DFlash2 alone here: it loses on copied text
        ({CHAIN_SWITCH: "1"}, True),
    ],
)
def test_the_switch_is_on_by_default(env, expected):
    assert lc._dflash_spill_chain_enabled(env) is expected


@pytest.mark.parametrize(
    "extra, env, expected",
    [
        ([], {}, ["--batch-size", "512"]),
        (["-b", "1024"], {}, []),
        (["--ubatch-size", "1024"], {}, []),
        (["--parallel", "4"], {}, []),
        (["--spec-type", "draft-dflash"], {}, []),
        (["--spec-type", "none"], {}, []),  # a retry without the drafter
        ([], {"LLAMA_ARG_BATCH": "1024"}, []),
        ([], {"LLAMA_ARG_UBATCH": "1024"}, []),
    ],
)
def test_the_batch_size_rides_the_chain_only(extra, env, expected):
    assert lc._dflash_spill_chain_batch([*CHAIN_CMD, *extra], env) == expected


@pytest.mark.parametrize(
    "kwargs, ram_mib, caps, env, expected",
    [
        ({}, 57_000, True, {}, True),
        (
            {"fitter_places": False},
            57_000,
            True,
            {},
            False,
        ),  # Manual mode or the user's own layer count
        ({}, 7_000, True, {}, False),
        ({}, None, True, {}, False),
        ({}, 57_000, False, {}, False),
        ({}, 57_000, True, {SWITCH: "0"}, False),
        ({}, 57_000, True, {"UNSLOTH_AUTO_DFLASH_ONLY_DRAFTER": "0"}, False),
    ],
)
def test_who_takes_the_sidecar(monkeypatch, tmp_path, kwargs, ram_mib, caps, env, expected):
    for name in (SWITCH, CHAIN_SWITCH, "UNSLOTH_AUTO_DFLASH", "UNSLOTH_AUTO_DFLASH_ONLY_DRAFTER"):
        monkeypatch.delenv(name, raising = False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(lc, "_host_pinned_input_bytes", lambda *_a, **_k: 0)
    monkeypatch.setattr(lc, "_spilled_decode_threads", lambda *_a, **_k: 8)
    backend = lc.LlamaCppBackend()
    for name, value in (
        ("_get_gguf_size_bytes", 14_225 * MIB),
        ("_get_gpu_memory", [(0, 11_865, 12_227)]),
        ("_get_gpu_free_memory", [(0, 11_865)]),
        ("_mtp_draft_gpu_backend", "cuda"),
        ("_available_system_memory_mib", ram_mib),
        ("probe_server_capabilities", {"fit_measures_borrowed_drafts": caps}),
    ):
        monkeypatch.setattr(backend, name, lambda *_a, _v = value, **_k: _v)
    model = _gguf_header(tmp_path / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "muse-glimmer", {})
    took = backend._auto_dflash_only_drafter_resident(model, binary = "llama-server", **kwargs)
    assert took is expected


@pytest.mark.parametrize(
    "launch_free, total, left, launch_ram, ram, expected",
    [
        (11_865, 12_227, 509, 57_000, 46_000, True),
        (12_100, 12_282, 509, 57_000, 46_000, True),  # 509 + 12,100 would read as "nearly fits"
        (
            7_000,
            8_188,
            1_024,
            57_000,
            44_000,
            False,
        ),  # 1,024 + 7,000 would read as inside the range
        (7_850, 8_188, 509, 24_000, 11_000, True),  # the server itself holds the missing RAM
        (7_850, 8_188, 509, 13_000, 1_000, False),
    ],
)
def test_a_reload_keeps_the_first_verdict(
    monkeypatch, tmp_path, launch_free, total, left, launch_ram, ram, expected
):
    for name in (SWITCH, CHAIN_SWITCH, "UNSLOTH_AUTO_DFLASH", "UNSLOTH_AUTO_DFLASH_ONLY_DRAFTER"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(lc, "_host_pinned_input_bytes", lambda *_a, **_k: 0)
    monkeypatch.setattr(lc, "_spilled_decode_threads", lambda *_a, **_k: 8)
    model = _gguf_header(tmp_path / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "muse-glimmer", {})
    backend = lc.LlamaCppBackend()

    def verdict(free, ram_mib):
        for name, value in (
            ("_get_gguf_size_bytes", 14_225 * MIB),
            ("_get_gpu_memory", [(0, free, total)]),
            ("_get_gpu_free_memory", [(0, free)]),
            ("_mtp_draft_gpu_backend", "cuda"),
            ("_available_system_memory_mib", ram_mib),
            ("probe_server_capabilities", {"fit_measures_borrowed_drafts": True}),
        ):
            monkeypatch.setattr(backend, name, lambda *_a, _v = value, **_k: _v)
        return backend._auto_dflash_only_drafter_resident(model, binary = "llama-server")

    assert verdict(launch_free, launch_ram) is expected
    monkeypatch.setattr(backend, "_process", SimpleNamespace(poll = lambda: None))
    backend._planned_vram_mib = lc._gpu_plan_mib(17_000 * MIB, [0], [(0, launch_free)])
    backend._detected_gpu_free_mib = (launch_free,)
    backend._detected_host_avail_mib = launch_ram
    assert verdict(left, ram) is expected
    monkeypatch.setattr(backend, "_process", None)


CELLS = {
    # name: (group, vram, ram, profile)
    **{
        f"{os_}_v{vram}{tag}": (f"cuda-{os_}", vram, 64, f"fit_draft{tag}")
        for os_ in ("linux", "win")
        for vram in (8, 12, 16, 24)
        for tag in ("", "_off")
    },
    **{
        name: ("cuda-linux", 12, 64, f"fit_draft_{name}")
        for name in (
            "nochain",
            "dflash",
            "nospec",
            "user_spec",
            "user_batch",
            "user_headroom",
            "user_ngl",
            "rtx5070",
            "two_cards",
            "few_cores",
            "user_threads",
            "auto_on_few_cores",
            "auto_on_off",
        )
    },
    **{
        f"ram16_v{vram}{tag}": ("cuda-linux", vram, 16, f"fit_draft{tag}")
        for vram in (8, 12)
        for tag in ("", "_off")
    },
    "t4": ("cuda-linux", 16, 64, "fit_draft_t4"),
    "16gb_busy": ("cuda-linux", 16, 64, "fit_draft_16gb_busy"),
    "8gb_desktop": ("cuda-linux", 8, 64, "fit_draft_8gb_desktop"),
    "old_build": ("cuda-linux", 12, 64, "auto"),
    "rocm": ("rocm-linux", 12, 64, "fit_draft"),
}


def _plan(tmp_path_factory, cells, env_extra):
    H.needs_fork()
    root = tmp_path_factory.mktemp("spillchain")
    models_dir = root / "models"
    rows = [
        dict(
            id = name,
            group = group,
            model = "muse_glimmer_q4kxl",
            vram_gb = vram,
            gen = 4,
            ram_gb = ram,
            profile = profile,
        )
        for name, (group, vram, ram, profile) in cells.items()
    ]
    out = {}
    for group in sorted({r["group"] for r in rows}):
        cdir = root / group
        cdir.mkdir()
        (cdir / "cells.json").write_text(
            json.dumps([r for r in rows if r["group"] == group]), encoding = "utf-8"
        )
        env = {k: v for k, v in os.environ.items() if k not in (SWITCH, CHAIN_SWITCH)}
        env["LAUNCH_PLAN_ENV"] = json.dumps(env_extra)
        H.run(
            [
                *("--group", group, "--cells", str(cdir / "cells.json")),
                *("--models", str(models_dir), "--workdir", str(cdir), "-j", "3"),
            ],
            env = env,
        )
        for cid, row in json.loads((cdir / "results.json").read_text(encoding = "utf-8")).items():
            summ = dict(kv.split("=", 1) for kv in H.summary(row, str(models_dir)).split())
            out[cid] = (H.normalize(row.get("argv") or [], str(models_dir)), summ)
            out[cid + "/env"] = row.get("env_added") or {}
    return out


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    if sys.platform != "linux":
        pytest.skip(reason = "Linux launch harness (it plans Windows cells too)")
    return _plan(tmp_path_factory, CELLS, {})


@pytest.mark.parametrize("name", ["linux_v8", "linux_v12", "rtx5070", "win_v8", "win_v12"])
def test_small_cards_draft_with_both(plans, name):
    argv, summ = plans[name]
    base_argv, base = plans[
        f"{'win' if name.startswith('win') else 'linux'}_v{8 if '8' in name else 12}_off"
    ]
    assert "dflash" not in base["spec"] and base["fit"] == "on" and base["b"] == "-"
    assert summ["spec"] == CHAIN
    assert summ["b"] == "512"
    assert argv[argv.index("--spec-draft-n-ubatch") + 1] == "64"
    for key in ("c", "np", "ub", "kv", "fit", "ft", "ngl", "mmproj"):
        assert summ[key] == base[key], key


def test_windows_keeps_the_default_free_memory_margin(plans):
    assert plans["linux_v12"][1]["ft"] == "512"
    assert plans["win_v12"][1]["ft"] == "-"  # llama.cpp's own 1024 MiB


@pytest.mark.parametrize("vram", [8, 12])
def test_little_ram_never_costs_context(plans, vram):
    summ, base = plans[f"ram16_v{vram}"][1], plans[f"ram16_v{vram}_off"][1]
    assert summ["c"] == base["c"] == "32768"
    if vram == 8:  # 16 GB of RAM cannot hold the layers the drafter moves off an 8 GB card
        assert plans["ram16_v8"] == plans["ram16_v8_off"]


@pytest.mark.parametrize("name", ["linux_v16", "linux_v24", "win_v16", "win_v24"])
def test_larger_cards_keep_their_plan(plans, name):
    assert plans[name] == plans[f"{name}_off"]


@pytest.mark.parametrize("name", ["t4", "16gb_busy", "8gb_desktop", "two_cards", "nospec", "rocm"])
def test_other_launches_do_not_chain(plans, name):
    _argv, summ = plans[name]
    assert not ("ngram-mod" in summ["spec"] and "dflash" in summ["spec"]) and summ["b"] == "-"


def test_few_cores_keep_the_plan(plans):
    assert plans["few_cores"] == plans["linux_v12_off"]
    assert plans["user_threads"][1]["spec"] == plans["linux_v12_off"][1]["spec"]
    assert plans["auto_on_few_cores"] == plans["auto_on_off"]


def test_no_dflash_alone_without_the_chain(plans):
    assert plans["nochain"] == plans["linux_v12_off"]


def test_a_build_that_cannot_size_the_drafter_keeps_its_plan(plans):
    assert plans["old_build"] == plans["linux_v12_off"]


def test_a_user_setting_wins(plans):
    assert plans["dflash"][1]["spec"] == "dflash:3+md" and plans["dflash"][1]["b"] == "-"
    assert (
        plans["user_spec"][1]["spec"].startswith("ngram-mod")
        and "--model-draft" not in plans["user_spec"][0]
    )
    assert plans["user_batch"][1]["spec"] == CHAIN and plans["user_batch"][1]["b"] == "1024"
    assert "--model-draft" not in plans["user_ngl"][0] and plans["user_ngl"][1]["ngl"] == "20"


HEADROOM = "GGML_SCHED_PREFETCH_HEADROOM_MIB"


@pytest.mark.parametrize("name", ["linux_v8", "linux_v12", "rtx5070", "win_v8", "win_v12"])
def test_the_plan_keeps_the_prompt_prefetch(plans, name):
    assert plans[f"{name}/env"][HEADROOM] == "256"


@pytest.mark.parametrize(
    "name",
    [
        "linux_v12_off",
        "linux_v16",
        "linux_v24",
        "dflash",
        "nospec",
        "user_spec",
        "user_batch",
        "old_build",
        "rocm",
        "t4",
    ],
)
def test_no_other_plan_sets_the_headroom(plans, name):
    assert HEADROOM not in plans[f"{name}/env"]


def test_a_users_headroom_wins(plans):
    assert plans["user_headroom"][1]["spec"] == CHAIN
    assert plans["user_headroom/env"].get(HEADROOM) in (None, "700")
    assert lc._dflash_spill_chain_env({HEADROOM: "700"}) is None
    assert lc._dflash_spill_chain_env({HEADROOM.lower(): "700"}) is None  # Windows ignores case
    assert lc._dflash_spill_chain_env({"A": "1"}) == {"A": "1", HEADROOM: "256"}


MUSE_12G = "cuda-linux|muse_glimmer_q4kxl|v12|g4|r64"
# 8 fast and 12 slow cores, 28 logical CPUs: i7-14700K.
HYBRID = {"phys": 8, "cores": 20, "cpus": 28}
THREADS = {
    "i7_14700k": (HYBRID, "18"),
    "i9_14900k": ({"phys": 8, "cores": 24, "cpus": 32}, "22"),
    "i9_12900k": ({"phys": 8, "cores": 16, "cpus": 24}, "14"),
    # Fewer slow cores than fast ones, six fast cores, no second thread, equal cores.
    "i7_12700k": ({"phys": 8, "cores": 12, "cpus": 20}, None),
    "i5_13600k": ({"phys": 6, "cores": 14, "cpus": 20}, None),
    "core_ultra_7_265k": ({"phys": 8, "cores": 20, "cpus": 20}, None),
    "ryzen_5950x": ({"phys": 16, "cpus": 32}, None),
    # What Auto has here too.
    "one_chat": ({**HYBRID, "n_parallel": 1}, "18"),
    "ctx_32768": ({**HYBRID, "ctx": 32_768}, "18"),
    "f16": ({**HYBRID, "kv": "f16"}, "18"),
    "seed": ({**HYBRID, "extra_args": ["--seed", "3"]}, "18"),
    "no_pictures": ({**HYBRID, "disable_vision": True}, "18"),
    # Set by hand, or not timed there.
    "ctx_16384": ({**HYBRID, "ctx": 16_384}, None),
    "q8_0": ({**HYBRID, "kv": "q8_0"}, None),
    "batch": ({**HYBRID, "n_batch": 2_048}, None),
    "typed_threads": ({**HYBRID, "extra_args": ["-t", "8"]}, None),
    "typed_batch_threads": ({**HYBRID, "extra_args": ["-tb", "8"]}, None),
    "threads_variable": ({**HYBRID, "env": {"LLAMA_ARG_THREADS": "8"}}, None),
    "drafter_by_hand": ({**HYBRID, "spec": "dflash"}, None),
    "no_drafter": ({**HYBRID, "spec": "off"}, None),
    "switched_off": ({**HYBRID, "env": {"UNSLOTH_HYBRID_CPU_THREADS": "0"}}, None),
    "wsl2": ({**HYBRID, "wsl": True}, None),
    "second_start_without_drafter": ({**HYBRID, "first_start_exits": True}, None),
}


@pytest.mark.skipif(not lc._x86_64_linux(), reason = "the planner reads the real host's architecture")
def test_slow_cores_work_too_where_layers_wait_in_ram(tmp_path):
    H.needs_fork()
    cells = {name: f"{MUSE_12G}|threads_{name}" for name in THREADS}
    cells["windows"] = f"{MUSE_12G.replace('linux', 'win')}|threads_i7_14700k"
    rows = H.plan_variants(
        tmp_path,
        [(list(cells.values()), {}, {"LAUNCH_PLAN_RELEASE": "1"})],
        {f"threads_{name}": host for name, (host, _want) in THREADS.items()},
    )[0]
    got = {name: H.flag(rows[cell][0]["argv"], "--threads") for name, cell in cells.items()}
    want = {name: count for name, (_host, count) in THREADS.items()} | {"windows": None}
    assert got == want
    assert H.flag(rows[cells["i7_14700k"]][0]["argv"], "--batch-size") == "512"


def test_a_part_of_the_cpus_keeps_the_count(monkeypatch):
    import psutil

    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    monkeypatch.setattr(lc, "_linux_math_core_count", lambda halved = True: 8)
    monkeypatch.setattr(psutil, "cpu_count", lambda logical = True: 28 if logical else 20)
    monkeypatch.setattr(lc.os, "cpu_count", lambda: 28)
    monkeypatch.setattr(lc, "_cpu_restricted", lambda: False)
    assert lc._dflash_spill_chain_threads() == ["--threads", "18"]
    monkeypatch.setattr(lc, "_cpu_restricted", lambda: True)
    assert lc._dflash_spill_chain_threads() == []
