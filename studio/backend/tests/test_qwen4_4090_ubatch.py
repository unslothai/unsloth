# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import _launch_plan_harness as H
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference import load_tuning  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

pytestmark = pytest.mark.xdist_group("qwen4_4090_ubatch")

Q4 = "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
IQ3 = "/m/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
SWITCH = "UNSLOTH_QWEN4_4090_UBATCH"


@pytest.fixture
def keeps(monkeypatch):
    def ask(
        free_mib = 23200,
        *,
        card = "NVIDIA GeForce RTX 4090",
        linux = True,
        backend = "cuda",
        link = 31.5,
        env = None,
        architecture = "qwen4exp",
        picked_q8 = False,
        **kw,
    ):
        monkeypatch.setattr(lc, "_x86_64_linux", lambda: linux)
        monkeypatch.setattr(
            LlamaCppBackend, "_cuda_device_info", staticmethod(lambda: [("", False, 0, card)])
        )
        monkeypatch.setattr(LlamaCppBackend, "_resolve_visible_physical_ids", lambda: None)
        monkeypatch.setattr(LlamaCppBackend, "_mtp_draft_gpu_backend", lambda s, b = None: backend)
        monkeypatch.setattr(
            LlamaCppBackend, "_planned_gpus_host_link", classmethod(lambda c, g: link)
        )
        plan = dict(
            model_path = Q4,
            detected_gpus = [(0, free_mib)],
            gpu_indices = None,
            tensor_parallel = False,
            binary = "llama-server",
        )
        backend_under_test = LlamaCppBackend()
        backend_under_test._architecture = architecture
        rows = backend_under_test._spill_ubatch_tuning(
            load_tuning.SPILL_TUNING,
            **{**plan, **kw},
            picked_q8 = picked_q8,
            kv_type = "q8_0" if picked_q8 else "f16",
            block_drafter = True,
            shared_assistant = lambda: False,
            slots = 1,
            ctx = 200_000,
            resident_share = 0.5,
            env = env or {},
        )
        row = load_tuning.QWEN4_PICKED_Q8 if picked_q8 else load_tuning.QWEN4_4090
        return row in rows

    return ask


def test_the_timed_sizes(keeps):
    assert keeps(23200) and keeps(23500) and keeps(23500, gpu_indices = [0])


def test_picked_8_bit_kv_keeps_it_on_an_empty_card(keeps):
    assert keeps(24100, picked_q8 = True) and not keeps(24100)
    assert not keeps(23200, picked_q8 = True)
    assert not keeps(24201, picked_q8 = True)
    assert keeps(24126, picked_q8 = True, card = "NVIDIA GeForce RTX 3090")
    assert not keeps(24100, picked_q8 = True, card = "NVIDIA RTX A5000")
    assert not keeps(24100, picked_q8 = True, env = {SWITCH: "0"})


@pytest.mark.parametrize(
    "kw",
    [
        dict(card = "NVIDIA GeForce RTX 3090"),  # timed too, no gain
        dict(card = "NVIDIA RTX 4500 Ada Generation"),
        dict(card = "NVIDIA GeForce RTX 4090 D"),
        dict(card = None),
        dict(linux = False),
        dict(backend = "vulkan"),
        dict(link = 7.9),
        dict(link = None),
        dict(free_mib = 22 * 1024),
        dict(free_mib = 23553),
        dict(model_path = IQ3),
        dict(architecture = "gemma4"),
        dict(tensor_parallel = True),
        dict(detected_gpus = [(0, 23200), (1, 23200)]),
        dict(env = {SWITCH: "0"}),
    ],
)
def test_nothing_else(keeps, kw):
    assert not keeps(**kw)


def _card(name, compute, total, free, **more):
    card = (f"NVIDIA {name}", compute)
    return {"cuda_card": card, "total_mib": total, "free_mib": free, "width": 16, **more}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    profiles = {
        "f22900": _card("GeForce RTX 4090", "8.9", 24564, 22900),
        "f23200": _card("GeForce RTX 4090", "8.9", 24564, 23200),
        "f23500": _card("GeForce RTX 4090", "8.9", 24564, 23500),
        "r3090": _card("GeForce RTX 3090", "8.6", 24576, 23200),
        "r3090_f22700": _card("GeForce RTX 3090", "8.6", 24576, 22700),
        "f22700": _card("GeForce RTX 4090", "8.9", 24564, 22700),
        "ada4500": _card("RTX 4500 Ada Generation", "8.9", 24570, 23200),
        "q8": _card("GeForce RTX 4090", "8.9", 24564, 24100, kv = "q8_0"),
        "q8_4chats": _card("GeForce RTX 4090", "8.9", 24564, 24180, kv = "q8_0"),
        "q8_3090": _card("GeForce RTX 3090", "8.6", 24576, 24126, kv = "q8_0"),
        "q4": _card("GeForce RTX 4090", "8.9", 24564, 24100, kv = "q4_0"),
        "auto": _card("GeForce RTX 4090", "8.9", 24564, 24100),
        "q8_f23200": _card("GeForce RTX 4090", "8.9", 24564, 23200, kv = "q8_0"),
        "q8_2048": _card("GeForce RTX 4090", "8.9", 24564, 24100, kv = "q8_0", n_ubatch = 2048),
    }
    cell = "cuda-{}|qwen4_35b_a3b_q4kxl|v24|g4|r64|{}"
    ids = {k: cell.format("linux", k) for k in profiles}
    ids["win"] = cell.format("win", "f23200")
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    on, off = H.plan_variants(
        tmp_path_factory.mktemp("ubatch"),
        [(list(ids.values()), {}, release), (list(ids.values()), {SWITCH: "0"}, release)],
        profiles,
    )
    return {k: (on[i], off[i]) for k, i in ids.items()}


@pytest.mark.parametrize("free, ctx", [("f23200", "183040"), ("f23500", "199936")])
def test_a_4090_with_a_desktop_keeps_the_launch_of_a_fuller_card(plans, free, ctx):
    new, old = plans[free]
    fuller = plans["f22900"][0]
    assert [H.flag(r[2], "--ubatch-size") for r in (new, old, fuller)] == ["2048", "1536", "2048"]
    assert H.flag(new[2], "-c") == H.flag(old[2], "-c") == ctx
    grows = {H.flag(r[2], f) for r in (new, fuller) for f in ("-c", "--preempt-ram")}
    assert [a for a in new[2] if a not in grows] == [a for a in fuller[2] if a not in grows]
    assert new[0]["env_added"] == fuller[0]["env_added"]


def test_picked_8_bit_kv_keeps_the_micro_batch_of_an_rtx_3090(plans):
    new, old = plans["q8_3090"]
    assert [H.flag(r[2], "--ubatch-size") for r in (new, old)] == ["2048", "1536"]
    assert int(H.flag(new[2], "-c")) >= int(H.flag(old[2], "-c"))
    env = new[0]["env_added"]
    assert env["LLAMA_MOE_PROMPT_CHAIN"] == "1"
    assert not any(k.startswith("LLAMA_KV_LEND") for k in env)


@pytest.mark.parametrize("cell", ["r3090_f22700", "f22700"])
def test_8_bit_kv_that_auto_takes_keeps_the_prompt_chain_without_lending(plans, cell):
    row = plans[cell][0]
    assert [H.flag(row[2], f) for f in ("--cache-type-k", "--ubatch-size")] == ["q8_0", "2048"]
    env = row[0]["env_added"]
    assert env["LLAMA_MOE_PROMPT_CHAIN"] == "1" and "LLAMA_KV_LEND" not in env


def test_picked_8_bit_kv_keeps_every_setting_of_the_default_launch(plans):
    (new, old), (auto, _), (typed, _) = (plans[k] for k in ("q8", "auto", "q8_2048"))
    assert [H.flag(r[2], "--ubatch-size") for r in (auto, new, old)] == ["2048", "2048", "1536"]
    assert H.flag(new[2], "-c") == H.flag(old[2], "-c") == "233728"
    assert H.flag(new[2], "--cache-type-k") == "q8_0"
    env = new[0]["env_added"]
    # This switch belongs to 8-bit K/V; Auto takes 16-bit K/V on this card.
    assert env == {**auto[0]["env_added"], "LLAMA_QSA_PROMPT_RANGE": "1"} != old[0]["env_added"]
    assert "LLAMA_MOE_PROMPT_CHAIN" in env
    assert typed[2] == new[2] and typed[0]["env_added"] == new[0]["env_added"]


def test_picked_8_bit_kv_on_a_fuller_card_is_what_auto_picks_there(plans):
    (picked, _), (auto, _) = plans["q8_f23200"], plans["f23200"]
    assert picked[2] == auto[2] and picked[0]["env_added"] == auto[0]["env_added"]


@pytest.mark.parametrize("cell", ["f22900", "r3090", "ada4500", "win", "q8_4chats", "q4"])
def test_other_launches_do_not_move(plans, cell):
    new, old = plans[cell]
    assert new[2] == old[2] and new[0]["env_added"] == old[0]["env_added"]


def test_the_untimed_cell_starts_four_chats(plans):
    assert H.flag(plans["q8_4chats"][0][2], "--parallel") == "4"


@pytest.fixture(scope = "module")
def flaky(tmp_path_factory):
    """8-bit K/V picked on an x8 link, which is read again each time, with one link reading failing."""
    H.needs_fork()
    q8 = {**_card("GeForce RTX 4090", "8.9", 24564, 24100, kv = "q8_0"), "width": 8}
    profiles = {f"read{n}": {**q8, "link_reads_fail": [n]} for n in range(7)}
    ids = {k: f"cuda-linux|qwen4_35b_a3b_q4kxl|v24|g4|r64|{k}" for k in profiles}
    (rows,) = H.plan_variants(
        tmp_path_factory.mktemp("flaky"),
        [(list(ids.values()), {}, {"LAUNCH_PLAN_RELEASE": "1"})],
        profiles,
    )
    return {k: rows[i] for k, i in ids.items()}


def test_a_failed_link_reading_does_not_undo_picked_8_bit_kv(flaky):
    # Readings count from 1, so none fails in read0. The first one is what allows 2048.
    settled = flaky["read0"]
    assert H.flag(settled[2], "--ubatch-size") == "2048"
    assert "LLAMA_MOE_PROMPT_CHAIN" in settled[0]["env_added"]
    assert H.flag(flaky["read1"][2], "--ubatch-size") == "1536"
    for n in range(2, 7):
        row = flaky[f"read{n}"]
        assert row[2] == settled[2] and row[0]["env_added"] == settled[0]["env_added"], n


@pytest.fixture(scope = "module")
def typed(tmp_path_factory):
    H.needs_fork()
    widths = {
        "auto": {},
        "typed_1536": {"n_ubatch": 1536},
        "typed_2048": {"n_ubatch": 2048},
        "extra_1536": {"extra_args": ["-ub", "1536"]},
    }
    profiles = {
        f"f{free}_{name}": _card("GeForce RTX 4090", "8.9", 24564, free, **more)
        for free in (22900, 23000, 23200, 23500)
        for name, more in widths.items()
    }
    ids = {k: f"cuda-linux|qwen4_35b_a3b_q4kxl|v24|g4|r64|{k}" for k in profiles}
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    on, off = H.plan_variants(
        tmp_path_factory.mktemp("typed"),
        [(list(ids.values()), {}, release), (list(ids.values()), {SWITCH: "0"}, release)],
        profiles,
    )
    return {k: (on[i], off[i]) for k, i in ids.items()}


@pytest.mark.parametrize("free", [23000, 23200, 23500])
def test_a_micro_batch_set_by_hand_gets_what_auto_has_with_it(typed, free):
    (new, old), (small, _), (large, _), (extra, _) = (
        typed[f"f{free}_{name}"] for name in ("auto", "typed_1536", "typed_2048", "extra_1536")
    )
    assert (H.flag(new[2], "--ubatch-size"), H.flag(old[2], "--ubatch-size")) == ("2048", "1536")
    assert small[2] == old[2] and small[0]["env_added"] == old[0]["env_added"]
    assert large[2] == new[2] and large[0]["env_added"] == new[0]["env_added"]
    assert extra[2] == old[2]
    assert extra[0]["env_added"] == old[0]["env_added"]


def test_a_smaller_micro_batch_keeps_the_context_of_auto(typed):
    auto, small = (typed[f"f22900_{name}"][0][2] for name in ("auto", "typed_1536"))
    assert (H.flag(auto, "--ubatch-size"), H.flag(small, "--ubatch-size")) == ("2048", "1536")
    assert H.flag(small, "-c") == H.flag(auto, "-c") == "165888"
