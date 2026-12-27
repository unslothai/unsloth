# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from pathlib import Path
import sys

import pytest

pytestmark = [
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
    pytest.mark.xdist_group("gemma_resident_shared_mtp_ctx"),
]

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parent
for _p in (str(HERE), str(BACKEND)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as h  # noqa: E402

SWITCH = "UNSLOTH_GEMMA_SHARED_MTP_RESIDENT_CTX"
CHOSEN = "UNSLOTH_GEMMA_CHOSEN_MTP_CTX"
MODEL = "gemma4_26b_a4b_q4kxl"


def _capture(root: Path) -> tuple[dict, dict]:
    # "_stock" sets the kill switch; "_opt" is the default.
    off = {SWITCH: "0"}
    x4 = h.PROFILES["x4_used512"]
    cases = {
        "q8_stock": ("cuda-linux", MODEL, 23, 64, {**x4, "env": off}),
        "q8_opt": ("cuda-linux", MODEL, 23, 64, {**x4}),
        "q8_on": ("cuda-linux", MODEL, 23, 64, {**x4, "env": {SWITCH: "1"}}),
        "q8_shared_ub_off": (
            "cuda-linux",
            MODEL,
            23,
            64,
            {**x4, "env": {"UNSLOTH_GEMMA_SHARED_MTP_UBATCH": "0"}},
        ),
        "q8_shared_ub_off_stock": (
            "cuda-linux",
            MODEL,
            23,
            64,
            {**x4, "env": {**off, "UNSLOTH_GEMMA_SHARED_MTP_UBATCH": "0"}},
        ),
        "v24_used1024_stock": ("cuda-linux", MODEL, 24, 64, {"vram_used_mib": 1024, "env": off}),
        "v24_used1024_opt": ("cuda-linux", MODEL, 24, 64, {"vram_used_mib": 1024}),
        "v24_np2_stock": ("cuda-linux", MODEL, 24, 64, {"n_parallel": 2, "env": off}),
        "v24_np2_opt": ("cuda-linux", MODEL, 24, 64, {"n_parallel": 2}),
        "v24_txt_stock": ("cuda-linux", MODEL, 24, 32, {"disable_vision": True, "env": off}),
        "v24_txt_opt": ("cuda-linux", MODEL, 24, 32, {"disable_vision": True}),
        "v24_f16_stock": ("cuda-linux", MODEL, 24, 32, {"env": off}),
        "v24_f16_opt": ("cuda-linux", MODEL, 24, 32, {}),
        "v24_user_ub": (
            "cuda-linux",
            MODEL,
            23,
            64,
            {**x4, "extra_args": ["--spec-draft-n-ubatch", "256"]},
        ),
        "spill16_stock": ("cuda-linux", MODEL, 16, 64, {"env": off}),
        "spill16_opt": ("cuda-linux", MODEL, 16, 64, {}),
        "rocm24_q8_stock": ("rocm-linux", MODEL, 24, 64, {"vram_used_mib": 1024, "env": off}),
        "rocm24_q8_opt": ("rocm-linux", MODEL, 24, 64, {"vram_used_mib": 1024}),
    }
    off = {CHOSEN: "0"}
    for group in ("cuda-linux", "cuda-win", "rocm-linux", "rocm-win"):
        for name, own in {
            "auto": {},
            "mtp": {"spec": "mtp"},
            "text": {"spec": "mtp", "disable_vision": True},
            "ub": {"n_ubatch": 2048},
            "ub_text": {"n_ubatch": 2048, "disable_vision": True},
        }.items():
            own = {"n_parallel": 4, **own}
            cases[f"{group}_{name}"] = (group, MODEL, 24, 64, own)
            cases[f"{group}_{name}_off"] = (group, MODEL, 24, 64, {**own, "env": off})
    cells = {
        cid: dict(
            id = cid,
            group = group,
            model = model,
            vram_gb = vram,
            ram_gb = ram,
            gen = 4,
            profile = cid,
        )
        for cid, (group, model, vram, ram, _prof) in cases.items()
    }
    normal, retry = h.plan_variants(
        root,
        [
            (list(cells.values()), {}),
            ([cells["q8_opt"], cells["v24_np2_opt"]], {}, {"LAUNCH_PLAN_TEXTONLY_RETRY": "1"}),
        ],
        profiles = {cid: case[-1] for cid, case in cases.items()},
    )
    return (
        {cid: planned[0] for cid, planned in normal.items()},
        {cid: planned[0] for cid, planned in retry.items()},
    )


@pytest.fixture(scope = "module")
def every_plan(tmp_path_factory):
    return _capture(tmp_path_factory.mktemp("gemma_res_shared_ctx"))


@pytest.fixture(scope = "module")
def plans(every_plan):
    rows = every_plan[0]
    assert all(not r["error"] and r.get("argv") for r in rows.values()), rows
    return rows


@pytest.fixture(scope = "module")
def retry_plans(every_plan):
    rows = every_plan[1]
    assert all(not r["error"] and r.get("retry_argv") for r in rows.values()), rows
    return rows


def _info(row):
    argv = row["argv"]
    return {
        "c": int(h.flag(argv, "-c", "--ctx-size")),
        "np": h.flag(argv, "--parallel"),
        "ub": h.flag(argv, "-ub", "--ubatch-size"),
        "dnub": h.flag(argv, "--spec-draft-n-ubatch"),
        "fit": h.flag(argv, "--fit"),
        "kv_k": h.flag(argv, "-ctk", "--cache-type-k"),
        "moe": h.flag(argv, "--moe-cache-mib"),
    }


def test_default_on_and_kill_switch(plans):
    assert _info(plans["q8_opt"]) == _info(plans["q8_on"])
    assert _info(plans["q8_stock"])["c"] == 125184
    assert _info(plans["q8_stock"])["dnub"] == "1"


def test_resident_q8_kv_reclaims_stranded_assistant_compute_vram(plans):
    stock, opt = _info(plans["q8_stock"]), _info(plans["q8_opt"])
    assert stock["fit"] == opt["fit"] == "off"
    assert stock["kv_k"] == opt["kv_k"] == "q8_0"
    assert stock["dnub"] == opt["dnub"] == "1"
    assert opt["c"] - stock["c"] == 13568
    assert opt["c"] % 256 == 0


def test_display_attached_24gb_cuda_and_rocm_gain_context(plans):
    for prefix in ("v24_used1024", "rocm24_q8"):
        stock, opt = _info(plans[f"{prefix}_stock"]), _info(plans[f"{prefix}_opt"])
        assert stock["fit"] == opt["fit"] == "off"
        assert opt["dnub"] == "1"
        assert opt["c"] - stock["c"] == 16896


def test_multi_slot_and_text_only_and_f16_resident_plans(plans):
    np2_stock, np2_opt = _info(plans["v24_np2_stock"]), _info(plans["v24_np2_opt"])
    assert np2_opt["np"] == np2_opt["dnub"] == "2"
    assert np2_opt["c"] - np2_stock["c"] == 12032

    txt_stock, txt_opt = _info(plans["v24_txt_stock"]), _info(plans["v24_txt_opt"])
    assert txt_opt["fit"] == "off"
    assert txt_opt["dnub"] == "1"
    assert txt_stock["c"] == 260864 and txt_opt["c"] == 262144

    f16_stock, f16_opt = _info(plans["v24_f16_stock"]), _info(plans["v24_f16_opt"])
    assert f16_stock["dnub"] == "64" and f16_opt["dnub"] == "1"
    assert f16_opt["c"] >= f16_stock["c"]


@pytest.mark.parametrize("group", ["cuda-linux", "cuda-win", "rocm-linux", "rocm-win"])
def test_chosen_mtp_and_a_chosen_micro_batch_get_the_context_of_the_launched_drafter(plans, group):
    at = lambda name: _info(plans[f"{group}_{name}"])
    # MTP chosen by hand is the launch that Auto starts with these slots.
    assert at("mtp") == at("auto") == at("auto_off")
    assert at("mtp")["c"] - at("mtp_off")["c"] >= 19456
    # Without a projector the context would come out of the prompt cache.
    assert at("text") == at("text_off")
    # The target keeps the chosen micro-batch; only the price of the drafter follows its launch.
    assert at("ub")["ub"] == "2048" and at("ub")["dnub"] == at("ub_off")["dnub"] == "4"
    assert at("ub")["c"] - at("ub_off")["c"] >= 32000
    assert at("ub_text") == at("ub_text_off")


def test_spilled_moe_cache_and_overrides_stand_down(plans):
    # Spilled 16 GB keeps its exact -c so freed draft VRAM stays in --moe-cache-mib auto.
    assert _info(plans["spill16_stock"]) == _info(plans["spill16_opt"])
    assert _info(plans["spill16_opt"])["moe"] == "auto"

    assert _info(plans["q8_shared_ub_off"]) == _info(plans["q8_shared_ub_off_stock"])
    user_argv = plans["v24_user_ub"]["argv"]
    assert h.flag(user_argv, "--spec-draft-n-ubatch") == "256"
    assert user_argv.count("--spec-draft-n-ubatch") == 1


def test_text_only_mmproj_retry_keeps_slot_sized_draft_ubatch(retry_plans):
    for name, want_dnub in (("q8_opt", "1"), ("v24_np2_opt", "2")):
        r_argv = retry_plans[name]["retry_argv"]
        assert "--mmproj" not in r_argv
        assert h.flag(r_argv, "--spec-draft-n-ubatch") == want_dnub
        assert int(h.flag(r_argv, "-c", "--ctx-size")) == int(
            h.flag(retry_plans[name]["argv"], "-c", "--ctx-size")
        )


def test_every_library_scanned_at_most_once(plans):
    for name, row in plans.items():
        maps = row.get("scan_maps") or {}
        assert all(n == 1 for n in maps.values()), (name, maps)
