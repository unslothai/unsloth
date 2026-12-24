# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Chain before DFlash2 stays only if the projector is unchanged and the Auto context cut is within limit, else off."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (str(_BACKEND_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

pytestmark = pytest.mark.xdist_group("dflash_ngram_chain_plan")

GROUPS = ("cuda-linux", "cuda-win", "rocm-linux", "rocm-win")
CHAIN = "ngram-mod:24/48/64,dflash:7+md"
ALONE = "dflash:7+md"
_TIGHT_CUT = 0.01  # below the 2.5% the chain costs on the cuda-linux 24 GB plan

_WRAPPER = """
import runpy, sys
sys.path.insert(0, {backend!r})
import core.inference.llama_cpp as L
L._DFLASH_NGRAM_CHAIN_MAX_CTX_CUT = {cut!r}
sys.argv = [{harness!r}] + sys.argv[1:]
runpy.run_path({harness!r}, run_name = "__main__")
"""


def _cells(group, profiles):
    return [
        dict(
            id = f"{group}|muse_glimmer_q4kxl|v24|g4|r64|{p}",
            group = group,
            model = "muse_glimmer_q4kxl",
            vram_gb = 24,
            gen = 4,
            ram_gb = 64,
            profile = p,
        )
        for p in profiles
    ]


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    root = tmp_path_factory.mktemp("chainplan")
    models_dir = root / "models"
    H.materialize(str(models_dir))
    harness = str(_TESTS_DIR / "_launch_plan_harness.py")
    wrapper = root / "tight_cut.py"
    wrapper.write_text(
        _WRAPPER.format(backend = str(_BACKEND_DIR), cut = _TIGHT_CUT, harness = harness),
        encoding = "utf-8",
    )
    arms = {
        "default": ({}, harness),
        "off": ({"UNSLOTH_DFLASH_NGRAM_CHAIN": "0"}, harness),
        "tight": ({}, str(wrapper)),
    }
    out = {}
    for arm, (env_extra, script) in arms.items():
        for group in GROUPS:
            cdir = root / f"{arm}-{group}"
            cdir.mkdir()
            cells = _cells(group, ["auto", "mmfloor", "mmfloor_off", "mmfloor_q8", "mmfloor_user"])
            (cdir / "cells.json").write_text(json.dumps(cells), encoding = "utf-8")
            env = dict(os.environ)
            env.pop("UNSLOTH_DFLASH_NGRAM_CHAIN", None)
            env["LAUNCH_PLAN_ENV"] = json.dumps(env_extra)
            res = subprocess.run(
                [
                    sys.executable,
                    script,
                    "--group",
                    group,
                    "--cells",
                    str(cdir / "cells.json"),
                    "--models",
                    str(models_dir),
                    "--workdir",
                    str(cdir),
                    "-j",
                    "4",
                ],
                capture_output = True,
                text = True,
                env = env,
                timeout = 900,
            )
            assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
            for cid, row in json.loads((cdir / "results.json").read_text(encoding = "utf-8")).items():
                argv = tuple(
                    os.path.basename(t) if os.sep in t else t
                    for t in H.normalize(row.get("argv") or [], None)
                )
                summ = dict(kv.split("=", 1) for kv in H.summary(row, str(models_dir)).split())
                out[(arm, cid)] = (argv, summ)
    return out


def _plan(plans, arm, group, profile):
    return plans[(arm, f"{group}|muse_glimmer_q4kxl|v24|g4|r64|{profile}")]


@pytest.mark.parametrize("profile", ["mmfloor", "mmfloor_off"])
def test_projector_change_stands_the_chain_down(plans, profile):
    argv, summ = _plan(plans, "default", "cuda-linux", profile)
    off_argv, off_summ = _plan(plans, "off", "cuda-linux", profile)
    assert not ("ngram-mod" in summ["spec"] and "dflash" in summ["spec"])
    assert argv == off_argv and summ == off_summ


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("profile", ["auto", "mmfloor_q8"])
def test_chain_keeps_the_projector_and_prices_its_rows(plans, group, profile):
    argv, summ = _plan(plans, "default", group, profile)
    off_argv, off_summ = _plan(plans, "off", group, profile)
    assert summ["spec"] == CHAIN and off_summ["spec"] == ALONE
    assert summ["mmproj"] == off_summ["mmproj"]
    assert ("--no-mmproj-offload" in argv) == ("--no-mmproj-offload" in off_argv)
    c, c_off = int(summ["c"]), int(off_summ["c"])
    assert c_off * (1 - 0.08) <= c < c_off


@pytest.mark.parametrize(
    "profile", ["auto", "mmfloor", "mmfloor_off", "mmfloor_q8", "mmfloor_user"]
)
def test_rocm_plans_muse_like_cuda(plans, profile):
    for arm in ("default", "off", "tight"):
        (_a, cuda), (_b, rocm) = (
            _plan(plans, arm, g, profile) for g in ("cuda-linux", "rocm-linux")
        )
        for key in ("spec", "mmproj", "np", "c", "kv", "fit"):
            assert rocm[key] == cuda[key], (arm, key)


def _measured_cost_tokens(ctx):
    """RTX 5090, native Windows: what the chain takes over DFlash2 alone, in context tokens."""
    if 568_576 <= ctx <= 587_776:
        return 0
    return 5_632 if 200_192 <= ctx <= 232_192 else 21_400


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("profile", ["auto", "mmfloor_user"])
def test_chain_is_never_priced_below_its_measured_cost(plans, group, profile):
    _argv, summ = _plan(plans, "default", group, profile)
    _argv, off = _plan(plans, "off", group, profile)
    assert summ["spec"] == CHAIN
    c = int(summ["c"])
    assert int(off["c"]) - c >= _measured_cost_tokens(c)


@pytest.mark.parametrize("profile", ["auto", "mmfloor_q8"])
def test_context_cut_past_the_limit_stands_the_chain_down(plans, profile):
    argv, summ = _plan(plans, "tight", "cuda-linux", profile)
    off_argv, off_summ = _plan(plans, "off", "cuda-linux", profile)
    assert summ["spec"] == ALONE
    assert argv == off_argv and summ == off_summ


_PICKED_WRAPPER = """
import sys
sys.path.insert(0, {tests!r})
sys.path.insert(0, {backend!r})
import _launch_plan_harness as H
H.PROFILES["picked_dflash"] = {{"spec": "dflash", "vram_used_mib": 3000}}
H.PROFILES["picked_dflash_2gpu"] = {{
    "spec": "dflash",
    "second_gpu": "NVIDIA GeForce RTX 5090|32607|31500",
    "env": {{"CUDA_VISIBLE_DEVICES": "0,1"}},
}}
sys.argv = [{harness!r}] + sys.argv[1:]
sys.exit(H.main())
"""


def _picked_plans(tmp_path, profile):
    H.needs_fork()
    models_dir = tmp_path / "models"
    H.materialize(str(models_dir))
    harness = str(_TESTS_DIR / "_launch_plan_harness.py")
    wrapper = tmp_path / "picked.py"
    wrapper.write_text(
        _PICKED_WRAPPER.format(tests = str(_TESTS_DIR), backend = str(_BACKEND_DIR), harness = harness),
        encoding = "utf-8",
    )
    # 32 GB with 3000 MiB in use: the chain is free at the full 32 GB context, and on 24 GB a picked DFlash keeps the BF16 projector, which the chain's rows would move (stands down).
    cell = dict(
        id = f"cuda-linux|muse_glimmer_q4kxl|v32|g4|r64|{profile}",
        group = "cuda-linux",
        model = "muse_glimmer_q4kxl",
        vram_gb = 32,
        gen = 4,
        ram_gb = 64,
        profile = profile,
    )
    got = {}
    for arm, env_extra in (("unset", {}), ("on", {"UNSLOTH_DFLASH_NGRAM_CHAIN": "1"})):
        cdir = tmp_path / arm
        cdir.mkdir()
        (cdir / "cells.json").write_text(json.dumps([cell]), encoding = "utf-8")
        env = dict(os.environ)
        env.pop("UNSLOTH_DFLASH_NGRAM_CHAIN", None)
        env["LAUNCH_PLAN_ENV"] = json.dumps(env_extra)
        res = subprocess.run(
            [
                sys.executable,
                str(wrapper),
                "--group",
                "cuda-linux",
                "--cells",
                str(cdir / "cells.json"),
                "--models",
                str(models_dir),
                "--workdir",
                str(cdir),
                "-j",
                "1",
            ],
            capture_output = True,
            text = True,
            env = env,
            timeout = 900,
        )
        assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
        (row,) = json.loads((cdir / "results.json").read_text(encoding = "utf-8")).values()
        got[arm] = dict(kv.split("=", 1) for kv in H.summary(row, str(models_dir)).split())
        got[arm]["argv"] = tuple(H.normalize(row.get("argv") or [], None))
    return got


def test_opt_in_chains_a_user_picked_dflash_through_the_planner(tmp_path):
    got = _picked_plans(tmp_path, "picked_dflash")
    assert got["unset"]["spec"] == ALONE
    assert got["on"]["spec"] == CHAIN
    assert int(got["on"]["c"]) < int(got["unset"]["c"])


def test_opt_in_leaves_a_multi_gpu_host_alone(tmp_path):
    got = _picked_plans(tmp_path, "picked_dflash_2gpu")
    assert got["on"] == got["unset"] and got["on"]["spec"] == ALONE
