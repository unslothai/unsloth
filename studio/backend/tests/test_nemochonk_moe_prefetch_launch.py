# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LLAMA_NEMOCHONK_MOE_PREFETCH must reach the child env of a normal (not text-only retry) NemoChonk launch."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = [
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
    # One worker plans the shared launches once.
    pytest.mark.xdist_group("nemochonk_moe_prefetch_launch"),
]

_KEY = "LLAMA_NEMOCHONK_MOE_PREFETCH"
_SWITCH = "UNSLOTH_NEMOCHONK_MOE_PREFETCH"
_NC = "nemochonk_95b_a7b_q4kxl"
_PIN = b"\0LLAMA_NEMOCHONK_MOE_PREFETCH\0"
_USER_CACHE = ("--moe-cache-mib", "auto")


def _capture(root):
    import _launch_plan_harness as h

    sys.path.insert(0, h.BACKEND)
    from core.inference.llama_cpp import LlamaCppBackend

    import core.inference.llama_cpp as L

    LlamaCppBackend._find_free_port = staticmethod(lambda: 18431)
    # Record what each cell's launch hands the gate (GPU count, backend); forked cells append to one file.
    real, calls = L._nemochonk_moe_prefetch, root / "calls.jsonl"

    def _spy(cmd, env, **kw):
        with open(calls, "a") as fh:
            fh.write(json.dumps({"cell": os.environ.get("NCPF_CELL"), **kw}) + "\n")
        return real(cmd, env, **kw)

    L._nemochonk_moe_prefetch = _spy
    models = root / "models"
    h.materialize(str(models))
    cases = {
        # name: (group, model, vram, profile overrides)
        "cuda": ("cuda-linux", _NC, 12, {}),
        "cuda_txt": ("cuda-linux", _NC, 12, {"disable_vision": True}),
        "no_cache": ("cuda-linux", _NC, 8, {}),
        # NemoChonk plans no expert cache off CUDA, so these name it themselves.
        "cuda_user_cache": ("cuda-linux", _NC, 24, {"extra_args": _USER_CACHE}),
        "rocm": ("rocm-linux", _NC, 12, {"extra_args": _USER_CACHE}),
        "vulkan": ("vulkan-linux", _NC, 12, {"extra_args": _USER_CACHE}),
        # =on lifts the backend gate, which shows it is the one that closes for "rocm".
        "rocm_on": ("rocm-linux", _NC, 12, {"extra_args": _USER_CACHE, "env": {_SWITCH: "on"}}),
        "qwen4": ("cuda-linux", "qwen4_35b_a3b_q4kxl", 12, {}),
        "off": ("cuda-linux", _NC, 12, {"env": {_SWITCH: "off"}}),
        "user0": ("cuda-linux", _NC, 12, {"env": {_KEY: "0"}}),
        "user_empty": ("cuda-linux", _NC, 12, {"env": {_KEY: ""}}),
    }
    rows = {}
    base_lib = h._LIBS["base"]["libllama.so"]
    for pin in (True, False):
        h._LIBS["base"]["libllama.so"] = base_lib + (_PIN if pin else b"")
        by_group = {}
        for name, (group, model, vram, over) in cases.items():
            if not pin and name != "cuda":
                continue
            cid = name if pin else "no_pin"
            h.PROFILES[cid] = {**h.PROFILES["auto"], **over}
            h.PROFILES[cid]["env"] = {**over.get("env", {}), "NCPF_CELL": cid}
            by_group.setdefault(group, []).append(
                dict(id = cid, group = group, model = model, vram_gb = vram, ram_gb = 64, gen = 4, profile = cid)
            )
        for group, group_cells in by_group.items():
            work = root / ("pin" if pin else "nopin") / group
            work.mkdir(parents = True)
            rows.update(h.run_group(group, group_cells, str(models), str(work), jobs = 1))
    h._LIBS["base"]["libllama.so"] = base_lib
    (root / "plans.json").write_text(json.dumps(rows), encoding = "utf-8")


if __name__ == "__main__":
    _capture(Path(sys.argv[1]))


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    root = tmp_path_factory.mktemp("nemo_prefetch")
    subprocess.run([sys.executable, __file__, str(root)], check = True, timeout = 300)
    rows = json.loads((root / "plans.json").read_text())
    assert all(not row["error"] and row.get("argv") for row in rows.values()), rows
    calls = root / "calls.jsonl"
    for line in calls.read_text().splitlines() if calls.exists() else ():
        call = json.loads(line)
        rows[call.pop("cell")].setdefault("calls", []).append(call)
    return rows


def _cache(row):
    return any(a == "--moe-cache-mib" or a.startswith("--moe-cache-mib=") for a in row["argv"])


@pytest.mark.parametrize("name", ["cuda", "cuda_txt", "cuda_user_cache", "rocm_on"])
def test_single_cuda_moe_cache_launch_sets_it(plans, name):
    row = plans[name]
    assert _cache(row), row["argv"]
    assert (row.get("env_added") or {}).get(_KEY) == "1", row.get("env_added")


@pytest.mark.parametrize("name", ["no_cache", "rocm", "vulkan", "qwen4", "off", "no_pin"])
def test_gated_launches_leave_it_unset(plans, name):
    row = plans[name]
    assert _KEY not in (row.get("env_added") or {}), row.get("env_added")
    if name == "no_cache":
        assert not _cache(row), row["argv"]
    else:
        # The gate under test is the only thing that closes: the launch still carries the expert cache.
        assert _cache(row), row["argv"]


@pytest.mark.parametrize("name, value", [("user0", "0"), ("user_empty", "")])
def test_user_value_reaches_the_child_unchanged(plans, name, value):
    assert (plans[name].get("env_added") or {}).get(_KEY) == value


def test_normal_launch_passes_one_cuda_gpu(plans):
    # The spawn the user sees, not only the text-only retry, consults the gate with the real GPU count.
    assert {"architecture": "nemochonk", "backend": "cuda", "n_gpus": 1} in plans["cuda"].get(
        "calls", []
    )
    assert {c["backend"] for c in plans["rocm"].get("calls", [])} == {"rocm"}
    assert {c["backend"] for c in plans["vulkan"].get("calls", [])} == {"vulkan"}
    assert not plans["qwen4"].get("calls")


def test_unmasked_multi_gpu_launch_counts_the_detected_cards(monkeypatch, tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import core.inference.llama_cpp as L

    n = L._nemochonk_prefetch_n_gpus
    assert n((3,), [(0, 1), (1, 1)]) == 1
    assert n((), [(0, 1)]) == 0
    assert n(None, [(0, 1), (1, 1)]) == 2
    assert n(None, []) is None and n(None, None) is None
    monkeypatch.delenv(_SWITCH, raising = False)
    monkeypatch.setattr(L, "_lib_reads_env", lambda *a, **k: True)
    cmd = [str(tmp_path / "llama-server"), "--moe-cache-mib", "auto"]
    kw = dict(architecture = "nemochonk", backend = "cuda")
    env = {}
    assert not L._nemochonk_moe_prefetch(cmd, env, n_gpus = n(None, [(0, 1), (1, 1)]), **kw)
    assert _KEY not in env
    assert L._nemochonk_moe_prefetch(cmd, env, n_gpus = n(None, [(0, 1)]), **kw)
    assert env[_KEY] == "1"
