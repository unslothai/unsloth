# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as h  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

pytestmark = pytest.mark.xdist_group("test_qwen4_wide_prompt")

SWITCH = "UNSLOTH_QWEN4_WIDE_PROMPT"
SHARE, VIEW = "LLAMA_SHARE_COMPUTE_BUFFERS", "LLAMA_MTP_DRAFT_HEAD_VIEW"
B13559 = "LLAMA_MTP_DRAFT_HEAD_PRICED"
IQ3, Q4 = "qwen4_35b_a3b_iq3xxs", "qwen4_35b_a3b_q4kxl"
CAPS = {"supports_spec_draft_n_ubatch": True}


@pytest.fixture
def _lib(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "_llama_lib_dir", lambda b: tmp_path)

    def write(*names):
        (tmp_path / "libllama.so").write_bytes(b"x\0" + b"".join(n.encode() + b"\0" for n in names))

    return write


@pytest.mark.parametrize(
    "env, markers, on",
    [
        ({}, (SHARE, VIEW, B13559), True),
        ({SWITCH: "1"}, (SHARE, VIEW, B13559), True),
        ({SWITCH: "0"}, (SHARE, VIEW, B13559), False),
        ({}, (SHARE, VIEW), False),
        ({SWITCH: "1"}, (SHARE, VIEW), False),
        ({}, (SHARE, B13559), False),
        ({}, (VIEW, B13559), False),
        ({SHARE: "0"}, (SHARE, VIEW, B13559), False),
        ({SHARE: "1"}, (SHARE, VIEW, B13559), False),
        ({VIEW: "0"}, (SHARE, VIEW, B13559), False),
    ],
)
def test_supported_needs_the_build_and_an_unset_env(_lib, env, markers, on):
    _lib(*markers)
    assert lc._qwen4_wide_prompt_supported("/x/llama-server", env) is on


@pytest.mark.parametrize(
    "change, credit",
    [
        ({}, True),
        ({"_architecture": "inkling2"}, False),
        ({"_embedding_length": 4096}, False),
        ({"_moe_reduce_inplace": False}, False),
        ({"_qsa_compact": False}, False),
    ],
)
def test_credit_is_the_draft_reserve_and_the_head_copy(_lib, change, credit):
    _lib(SHARE, VIEW, B13559)
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    for name, value in {
        "_architecture": "qwen4exp",
        "_embedding_length": 2048,
        "_moe_reduce_inplace": True,
        "_qsa_compact": True,
        **change,
    }.items():
        setattr(backend, name, value)
    want = LlamaCppBackend._MTP_DRAFT_COMPUTE_BYTES + lc._QWEN4_DRAFT_HEAD_COPY_BYTES
    env: dict = {}
    got = backend._qwen4_wide_prompt_credit_bytes("/x/llama-server", CAPS, [], env)
    assert got == (want if credit else 0)
    user = ["--spec-draft-n-ubatch", "4096"]
    assert backend._qwen4_wide_prompt_credit_bytes("/x", CAPS, user, env) == 0
    assert backend._qwen4_wide_prompt_credit_bytes("/x", {}, [], env) == 0


def test_the_growth_after_the_load_is_counted_above_512():
    assert [lc._qwen4_wide_prompt_growth_mib(n) for n in (None, 256, 512)] == [0, 0, 0]
    steps = [lc._qwen4_wide_prompt_growth_mib(n) for n in (1024, 1536, 2048)]
    assert steps == sorted(steps) and steps[-1] == lc._QWEN4_WIDE_PROMPT_GROWTH_MIB


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    lib = {
        "bigub_lib": True,
        "qsa_rows": True,
        "bigub_extra": (SHARE, VIEW, B13559),
        "disable_vision": True,
    }
    off = {"env": {SWITCH: "0"}}
    cases = {
        "off": ("cuda-linux", IQ3, 24, {**lib, **off}),
        "wide": ("cuda-linux", IQ3, 24, {**lib}),
        "room_off": ("cuda-linux", IQ3, 24, {**lib, **off, "ctx": 221184}),
        "room": ("cuda-linux", IQ3, 24, {**lib, "ctx": 221184}),
        "wide_b13171": ("cuda-linux", IQ3, 24, {**lib, "bigub_extra": (SHARE, VIEW)}),
        "wide_user_ub": ("cuda-linux", IQ3, 24, {**lib, "extra_args": ["-ub", "512"]}),
        "slots_off": ("cuda-linux", IQ3, 24, {**lib, **off, "n_parallel": 2}),
        "slots_wide": ("cuda-linux", IQ3, 24, {**lib, "n_parallel": 2}),
        "fit_off": ("cuda-linux", IQ3, 24, {**lib, **off, "extra_args": ["--fit", "on"]}),
        "fit_wide": ("cuda-linux", IQ3, 24, {**lib, "extra_args": ["--fit", "on"]}),
        "margin_off": (
            "cuda-linux",
            IQ3,
            24,
            {**lib, **off, "extra_args": ["--fit-target", "2048"]},
        ),
        "margin_wide": ("cuda-linux", IQ3, 24, {**lib, "extra_args": ["--fit-target", "2048"]}),
        "kv_ram_off": ("cuda-linux", IQ3, 24, {**lib, **off, "extra_args": ["--no-kv-offload"]}),
        "kv_ram_wide": ("cuda-linux", IQ3, 24, {**lib, "extra_args": ["--no-kv-offload"]}),
        "spill_off": ("cuda-linux", Q4, 16, {**lib, **off}),
        "spill_wide": ("cuda-linux", Q4, 16, {**lib}),
        "rocm_off": ("rocm-linux", IQ3, 24, {**lib, **off}),
        "rocm_wide": ("rocm-linux", IQ3, 24, {**lib}),
    }
    cells = [
        dict(id = c, group = g, model = m, vram_gb = v, ram_gb = 64, gen = 4, profile = c)
        for c, (g, m, v, _p) in cases.items()
    ]
    (rows,) = h.plan_variants(
        tmp_path_factory.mktemp("qwen4_wide_prompt"),
        [(cells, {})],
        profiles = {c: case[-1] for c, case in cases.items()},
    )
    rows = {c: planned[0] for c, planned in rows.items()}
    assert all(not r["error"] and r.get("argv") for r in rows.values()), rows
    return rows


def _info(row):
    argv = row["argv"]
    return {
        "c": int(h.flag(argv, "-c", "--ctx-size")),
        "ub": h.flag(argv, "-ub", "--ubatch-size"),
        "draft_ub": h.flag(argv, "--spec-draft-n-ubatch"),
        "spec": h.flag(argv, "--spec-type"),
        "fit": h.flag(argv, "--fit"),
    }


def test_the_wide_prompt_keeps_the_context(plans):
    off, wide = _info(plans["off"]), _info(plans["wide"])
    assert off["spec"] == "draft-mtp" and off["fit"] == "off" and off["ub"] is None
    assert wide == {**off, "ub": "1024", "draft_ub": "512"}
    env = plans["wide"]["env_added"]
    assert env[SHARE] == env[VIEW] == "1"
    assert not {SHARE, VIEW} & set(plans["off"]["env_added"])


def test_a_slightly_shorter_context_leaves_room_for_the_widest_step(plans):
    off, room = _info(plans["room_off"]), _info(plans["room"])
    # Without the wide step a typed context still gets 1024 on a 24 GB RTX 40 card.
    assert off["c"] == 221184 and off["ub"] == "1024"
    assert room == {**off, "ub": "2048", "draft_ub": "512"}


@pytest.mark.parametrize(
    "base, case",
    [
        ("off", "wide_b13171"),
        ("slots_off", "slots_wide"),
        ("fit_off", "fit_wide"),
        ("margin_off", "margin_wide"),
        ("kv_ram_off", "kv_ram_wide"),
        ("spill_off", "spill_wide"),
        ("rocm_off", "rocm_wide"),
    ],
)
def test_every_other_plan_is_unchanged(plans, base, case):
    assert _info(plans[case]) == _info(plans[base])
    assert plans[case]["env_added"].get(VIEW) == plans[base]["env_added"].get(VIEW)


def test_a_user_micro_batch_wins(plans):
    assert _info(plans["wide_user_ub"])["ub"] == "512"
