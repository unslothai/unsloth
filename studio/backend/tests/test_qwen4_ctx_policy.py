# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Qwen4's context-first Auto: the 262144 target, the Apple cap, and the switch that restores both."""

import pytest

import core.inference.llama_cpp as lc


@pytest.fixture(autouse = True)
def _no_env(monkeypatch):
    monkeypatch.delenv(lc._QWEN4_CTX_POLICY_ENV, raising = False)


def test_the_kv_step_target_takes_a_per_model_cap():
    assert lc._kv_step_target_ctx(0, 1048576) == 131072
    assert lc._kv_step_target_ctx(0, 1048576, lc._QWEN4_KV_STEP_AUTO_TARGET_CTX) == 262144
    # The cap never raises a shorter native window, and an explicit request wins.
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
    # A resident Qwen4 plan under 64K gives way to a spill that at least doubles it.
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
    # A spilled 24 GB card: f16 155K is kept over q8_0 211K.
    assert _pick({"f16": 155136, "q8_0": 210944, "q4_0": 274432}, f16_enough = 131072) is None


def test_the_step_never_picks_q4_0():
    # q8_0 only: the KV step's types hold no q4_0 (a user-set q4_0 is the user's).
    assert lc._KV_STEP_TYPES == ("q8_0",)


def test_a_short_resident_plan_spills_only_to_the_cap():
    assert lc._QWEN4_SPILL_CTX_CAP == 65536 <= lc._QWEN4_RESIDENT_MIN_CTX


def test_the_spilled_mtp_floor_is_lowered_for_qwen4(monkeypatch):
    # 0.24 resident share: MTP paid on a Vulkan RX 9060 XT; 0.087 (8 GB card) still stands down.
    assert not lc._spill_mtp_below_floor(0.24)
    assert lc._spill_mtp_below_floor(0.087)
    monkeypatch.setenv(lc._QWEN4_CTX_POLICY_ENV, "off")
    assert lc._spill_mtp_below_floor(0.24)
