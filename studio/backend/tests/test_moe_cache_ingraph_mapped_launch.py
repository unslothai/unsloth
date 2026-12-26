# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LLAMA_MOE_CACHE_INGRAPH_MAPPED reaches the llama-server child load_model spawns (and its text-only retry) on a
build whose libllama reads it, only for mmap-loaded MoE cache plans; without the marker the plan is unchanged."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.xdist_group("moe_cache_ingraph_mapped_launch")

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = "LLAMA_MOE_CACHE_INGRAPH_MAPPED"
R142 = {"prebuilt": True, "release_tag": "b13171-mix-036ab38", "nemochonk_rollback_lib": True}
PROFILES = {
    "imap": R142,
    "imap_none": {**R142, "extra_args": ["--load-mode", "none"]},
    "imap_off": {**R142, "env": {"UNSLOTH_MOE_CACHE_INGRAPH_MAPPED": "off"}},
    "imap_user": {**R142, "env": {ENV: "0"}},
}
CELLS = {
    "nc": ("cuda-linux", "nemochonk_95b_a7b_q4kxl", 24, 64, "imap"),
    "nc_none": ("cuda-linux", "nemochonk_95b_a7b_q4kxl", 24, 64, "imap_none"),
    "nc_off": ("cuda-linux", "nemochonk_95b_a7b_q4kxl", 24, 64, "imap_off"),
    "nc_user": ("cuda-linux", "nemochonk_95b_a7b_q4kxl", 24, 64, "imap_user"),
    # 32 GB: the NemoChonk plan keeps every expert on the card, no MoE cache.
    "nc_resident": ("cuda-linux", "nemochonk_95b_a7b_q4kxl", 96, 64, "imap"),
    "q12_iq3": ("cuda-linux", "qwen4_35b_a3b_iq3xxs", 12, 24, "imap"),
    "q12_q4": ("cuda-linux", "qwen4_35b_a3b_q4kxl", 12, 32, "imap"),
    "g12_rocm": ("rocm-linux", "gemma4_26b_a4b_q4kxl", 12, 32, "auto"),
    "g12_vk": ("vulkan-linux", "gemma4_26b_a4b_q4kxl", 12, 32, "auto"),
}
DRIVER = r"""
import json, os, sys
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, os.path.dirname(sys.argv[1]))
import _launch_plan_harness as H
spec = json.loads(sys.argv[2]); out, root = sys.argv[3], sys.argv[4]
H.PROFILES.update(spec["profiles"])
if spec["marker"]:
    for name in ("libllama.so", "llama.dll"):
        H._LIBS["base"][name] = H._LIBS["base"][name] + b"LLAMA_MOE_CACHE_INGRAPH_MAPPED\0"
models = os.path.join(root, "models")
H.materialize(models)
res = {}
by = {}
for key, (group, model, vram, ram, prof) in spec["cells"].items():
    cid = "%s|%s|v%d|g4|r%d|%s" % (group, model, vram, ram, prof)
    by.setdefault(group, []).append((key, dict(id=cid, group=group, model=model, vram_gb=vram, gen=4, ram_gb=ram, profile=prof)))
for group, items in by.items():
    wd = os.path.join(root, group)
    os.makedirs(wd)
    got = H.run_group(group, [c for _, c in items], models, wd, 1)
    for key, c in items:
        r = got[c["id"]]
        norm = lambda e: {k: v for k, v in (e or {}).items() if k != "LD_LIBRARY_PATH"}
        # The port and the API key file are drawn per launch.
        def args(a):
            a = [x.replace(root, "{root}") for x in (a or [])]
            for flag in ("--port", "--api-key-file"):
                if flag in a and a.index(flag) + 1 < len(a):
                    a[a.index(flag) + 1] = "<%s>" % flag
            return a
        res[key] = dict(
            argv=args(r.get("argv")),
            env=norm(r.get("env_added")),
            retry_argv=args(r.get("retry_argv")),
            retry_env=norm(r.get("retry_env_added")),
            error=r.get("error"),
        )
json.dump(res, open(out, "w"))
"""


def _plan(
    tmp_path,
    name,
    marker,
    retry = False,
):
    from _launch_plan_harness import needs_fork

    needs_fork()
    root = tmp_path / name
    root.mkdir()
    out = root / "res.json"
    spec = json.dumps({"marker": marker, "profiles": PROFILES, "cells": CELLS})
    env = {**os.environ, "LAUNCH_PLAN_TEXTONLY_RETRY": "1" if retry else "0"}
    r = subprocess.run(
        [sys.executable, "-c", DRIVER, HERE, spec, str(out), str(root / "w")],
        capture_output = True,
        text = True,
        timeout = 900,
        env = env,
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    with open(out) as f:
        return json.load(f)


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("imap")
    return {
        "on": _plan(tmp, "on", True),
        "stock": _plan(tmp, "stock", False),
        "retry": _plan(tmp, "retry", True, retry = True),
    }


def _moe_cache(argv):
    return "--moe-cache-mib" in argv


def test_mapped_moe_cache_launch_gets_it(plans):
    on = plans["on"]
    assert on["nc"]["argv"], on["nc"]["error"]
    assert _moe_cache(on["nc"]["argv"]) and "--load-mode" not in on["nc"]["argv"]
    assert on["nc"]["env"].get(ENV) == "1"


def test_rocm_mapped_moe_cache_is_left_alone(plans):
    # Same mmap-loaded MoE cache plan on ROCm: r14.2 has no HIP in-graph cache ops, so the switch stays off.
    r = plans["on"]["g12_rocm"]
    assert r["argv"], r["error"]
    assert _moe_cache(r["argv"]) and "--load-mode" not in r["argv"]
    assert ENV not in r["env"]


def test_qwen4_mapped_moe_cache_is_left_alone(plans):
    for key in ("q12_iq3", "q12_q4"):
        r = plans["on"][key]
        assert r["argv"], r["error"]
        assert _moe_cache(r["argv"]) and "--load-mode" not in r["argv"], key
        assert ENV not in r["env"]


def test_unmapped_or_resident_or_vulkan_is_left_alone(plans):
    on = plans["on"]
    assert on["nc_none"]["argv"] and ENV not in on["nc_none"]["env"]
    assert on["nc_resident"]["argv"] and not _moe_cache(on["nc_resident"]["argv"])
    assert ENV not in on["nc_resident"]["env"]
    assert on["g12_vk"]["argv"] and ENV not in on["g12_vk"]["env"]


def test_kill_switch_and_user_value(plans):
    on = plans["on"]
    assert ENV not in on["nc_off"]["env"]
    assert on["nc_user"]["env"].get(ENV) == "0"


def test_build_without_the_marker_is_unchanged(plans):
    on, stock = plans["on"], plans["stock"]
    for key in CELLS:
        assert ENV not in stock[key]["env"] or key == "nc_user"
        assert on[key]["argv"] == stock[key]["argv"], key
        assert {k: v for k, v in on[key]["env"].items() if k != ENV or key == "nc_user"} == stock[
            key
        ]["env"], key


def test_text_only_retry_keeps_it(plans):
    r = plans["retry"]["nc"]
    assert r["retry_argv"] and "--mmproj" not in r["retry_argv"], r["error"]
    assert r["env"].get(ENV) == "1" and r["retry_env"].get(ENV) == "1"
    none = plans["retry"]["nc_none"]
    assert none["retry_argv"] and ENV not in none["retry_env"]
