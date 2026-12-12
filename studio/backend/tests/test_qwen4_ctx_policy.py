# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

import core.inference.llama_cpp as lc


@pytest.fixture(autouse = True)
def _no_env(monkeypatch):
    monkeypatch.delenv(lc._QWEN4_CTX_POLICY_ENV, raising = False)


def test_the_kv_step_target_takes_a_per_model_cap():
    assert lc._kv_step_target_ctx(0, 1048576) == 131072
    assert lc._kv_step_target_ctx(0, 1048576, lc._QWEN4_KV_STEP_AUTO_TARGET_CTX) == 262144
    assert lc._kv_step_target_ctx(0, 65536, 262144) == 65536
    assert lc._kv_step_target_ctx(40000, 1048576, 262144) == 40000
    assert lc._kv_step_target_ctx(0, 0, 262144) == 0


def test_apple_auto_goes_past_the_agent_floor_only_for_a_measured_qwen4():
    assert lc._apple_auto_ctx_cap(False) == lc._APPLE_AUTO_CTX == 65536
    assert lc._apple_auto_ctx_cap(True) == 262144


def test_the_switch_restores_the_apple_floor(monkeypatch):
    monkeypatch.setenv(lc._QWEN4_CTX_POLICY_ENV, "off")
    assert lc._apple_auto_ctx_cap(True) == lc._APPLE_AUTO_CTX


def test_the_resident_bound_and_spill_gain():
    assert lc._QWEN4_RESIDENT_MIN_CTX == 65536
    assert lc._QWEN4_SPILL_CTX_GAIN == 2.0
    assert lc._QWEN4_CTX_POLICY_ENV == "UNSLOTH_QWEN4_CTX_POLICY"


def _pick(reach, **kw):
    return lc._kv_step_pick(lambda t: reach[t or "f16"], 262144, ("q8_0", "q4_0"), **kw)[0]


def test_f16_holding_the_old_target_is_kept():
    reach = {"f16": 225024, "q8_0": 326144, "q4_0": 400000}
    assert _pick(reach) == "q8_0"
    assert _pick(reach, f16_enough = lc._QWEN4_KV_F16_ENOUGH_CTX) is None
    assert lc._QWEN4_KV_F16_ENOUGH_CTX == 131072
    assert _pick({"f16": 155136, "q8_0": 210944, "q4_0": 274432}, f16_enough = 131072) is None


def test_f16_spilling_at_the_floor_yields_to_a_resident_q8_0():
    # 20 GB 7900 XT: f16 reached 131K only by spilling weights (7-8 tok/s); q8_0 held it on the card.
    reach = {"f16": 131072, "q8_0": 131072, "q4_0": 131072}
    spills = {"f16": True, "q8_0": False, "q4_0": False}
    spill = lambda t: spills[t or "f16"]  # noqa: E731
    assert _pick(reach, spills_at = spill, f16_enough = 131072) == "q8_0"
    spills["f16"] = False
    assert _pick(reach, spills_at = spill, f16_enough = 131072) is None


def test_the_step_never_picks_q4_0():
    assert lc._KV_STEP_TYPES == ("q8_0",)


def test_a_short_resident_plan_spills_only_to_the_cap():
    assert lc._QWEN4_SPILL_CTX_CAP == 65536 <= lc._QWEN4_RESIDENT_MIN_CTX


def test_the_spilled_mtp_floor_is_lowered_for_qwen4(monkeypatch):
    # 0.24 resident share: MTP paid on a Vulkan RX 9060 XT; 0.087 (8 GB card) still stands down.
    assert not lc._spill_mtp_below_floor(0.24)
    assert lc._spill_mtp_below_floor(0.087)
    monkeypatch.setenv(lc._QWEN4_CTX_POLICY_ENV, "off")
    assert lc._spill_mtp_below_floor(0.24)


@pytest.mark.parametrize("policy", ["auto", "off"])
def test_the_cached_spill_mtp_floor_truth_table(monkeypatch, policy):
    monkeypatch.setenv(lc._QWEN4_CTX_POLICY_ENV, policy)
    assert lc._QWEN4_CACHED_SPILL_MTP_MIN_RESIDENT_SHARE == 0.3
    assert lc._spill_mtp_below_floor(0.25, cached = True)
    assert lc._spill_mtp_below_floor(0.204, cached = True)
    assert not lc._spill_mtp_below_floor(0.316, cached = True)
    assert not lc._spill_mtp_below_floor(None, cached = True)
    assert lc._spill_mtp_below_floor(0.25) == (policy == "off")
    assert lc._spill_mtp_below_floor(0.25, cached = False) == (policy == "off")
