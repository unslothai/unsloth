# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A typed context must survive Auto's NemoChonk drafter/cache choice."""

import json
import re
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = [
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
    pytest.mark.xdist_group("nemochonk_fixed_cache"),
]


def _capture(root):
    import _launch_plan_harness as h

    sys.path.insert(0, h.BACKEND)
    from core.inference.llama_cpp import LlamaCppBackend

    LlamaCppBackend._find_free_port = staticmethod(lambda: 18431)

    models = root / "models"
    h.materialize(str(models))
    # The standard launch fixtures predate the rollback marker and never price Auto MTP.
    h._LIBS["base"]["libllama.so"] += (
        b"NemoChonk MTP draft context keeps its indexer cache\0"
        b"NemoChonk GDP layers roll back rejected drafts in place\0"
    )
    h.CUDA_CARDS[16] = ("NVIDIA GeForce RTX 5070 Ti", "12.0")
    key = "UNSLOTH_NEMOCHONK_FIXED_CACHE"
    base = dict(h.PROFILES["r141"], free_mib = 15933, ctx = 291328, env = {key: "1"})
    cells = []
    for name, overrides in {
        "typed": {},
        "256k": {"ctx": 262144},
        "auto": {"ctx": 0},
        "auto_unset": {"ctx": 0, "env": {}},
        "typed_off": {"env": {}, "spec": "off"},
        "256k_off": {"ctx": 262144, "env": {}, "spec": "off"},
        "unset": {"env": {}},
        "off": {"env": {key: "0"}},
        "master_off": {"env": {key: "1", "UNSLOTH_SPILL_MTP_CACHE_ALL": "0"}},
        "slow": {"width": 8, "kv": "f16"},
        "ram96": {"kv": "f16"},
        "short": {"ctx": 131072},
        "batch": {"n_batch": 2048},
        "q8": {"ctx": 524288},
        "metrics": {"extra_args": ("--metrics",)},
        "extras": {"extra_args": ("--not-known-yet",)},
    }.items():
        h.PROFILES[name] = {**base, **overrides}
        cells.append(
            dict(
                id = name,
                group = "cuda-linux",
                model = "nemochonk_95b_a7b_q4kxl",
                vram_gb = 16,
                ram_gb = 96 if name == "ram96" else 128,
                avail_gb = 92 if name == "ram96" else 120,
                gen = 3 if name == "slow" else 4,
                profile = name,
            )
        )
    rows = h.run_group("cuda-linux", cells, str(models), str(root), jobs = 1)
    (root / "plans.json").write_text(json.dumps(rows), encoding = "utf-8")


if __name__ == "__main__":
    _capture(Path(sys.argv[1]))


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    root = tmp_path_factory.mktemp("nemo_fixed")
    subprocess.run([sys.executable, __file__, str(root)], check = True, timeout = 180)
    rows = json.loads((root / "plans.json").read_text(encoding = "utf-8"))
    assert all(not row["error"] and row.get("argv") for row in rows.values()), rows
    return rows


def _norm(args):
    return [re.sub(r"llama_api_key_[0-9a-f]+", "KEY", a) for a in args]


@pytest.mark.parametrize("name, ctx", [("typed", "291328"), ("256k", "262144")])
def test_expert_cache_without_context_loss(plans, name, ctx):
    row = plans[name]
    args = row["argv"]
    assert args[args.index("-c") + 1] == ctx
    assert args[args.index("--fit-ctx") + 1] == ctx
    assert args[args.index("--parallel") + 1] == "2" and "--kv-unified" in args
    assert args[args.index("--moe-cache-mib") + 1] == "auto"
    assert args[args.index("--ubatch-size") + 1] == "2048"
    assert "--model-draft" not in args
    assert row["requested_spec_mode"] == "auto"
    assert row["spec_mtp_dropped_for_cache"] is True
    assert row["spec_fallback_reason"] == "drafter_moe_spill"


@pytest.mark.parametrize(
    "name", ["unset", "off", "master_off", "slow", "ram96", "short", "extras", "batch", "q8"]
)
def test_mtp_controls(plans, name):
    args = plans[name]["argv"]
    assert args[args.index("--spec-type") + 1] == "draft-mtp"
    assert ("--moe-cache-mib" in args) == (name == "short")


def test_a_harmless_argument_changes_nothing(plans):
    typed, metrics = (_norm(plans[name]["argv"]) for name in ("typed", "metrics"))
    assert sorted(typed) == sorted(metrics)


@pytest.mark.parametrize("name, off", [("typed", "typed_off"), ("256k", "256k_off")])
def test_typed_context_matches_spec_off(plans, name, off):
    on, ref = _norm(plans[name]["argv"]), _norm(plans[off]["argv"])
    assert on == ref, (on, ref)


def test_auto_context_is_unchanged(plans):
    assert _norm(plans["auto"]["argv"]) == _norm(plans["auto_unset"]["argv"])
    assert "--model-draft" not in plans["auto"]["argv"]
