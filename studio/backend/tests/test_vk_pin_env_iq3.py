# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Vulkan Qwen4 pin switches for UD-IQ3_XXS on a one-slot R9700 launch. No GPU or model required."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

CARD = dict(index = 0, name = "AMD Radeon AI PRO R9700 (RADV GFX1201)", type_known = True, is_igpu = False)
CMD = ["llama-server", "--device", "Vulkan0", "--parallel", "1", "--fit", "off", "-ngl", "-1"]
MTP = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
FUSIONS = {
    "GGML_VK_HC_DOWN_SILU": "1",
    "GGML_VK_QK_RMS_PAIR": "1",
    "GGML_VK_GDN_BETA_GATE": "1",
    "GGML_VK_HC_POST_NORM": "1",
}
PENDING = "GGML_VK_GDN_PENDING"
CONV_REPLAY = "GGML_VK_CONV_REPLAY"
HC_UP_PRE = "GGML_VK_HC_UP_PRE"
FIVE = {**FUSIONS, PENDING: "1"}


@pytest.fixture
def select(tmp_path):
    # A newer build carrying #673 and #681 as well: IQ3 must still get only the five.
    (tmp_path / "libggml-vulkan.so").write_bytes(
        b"\0".join(k.encode() for k in (*FUSIONS, PENDING, CONV_REPLAY, HC_UP_PRE)) + b"\0"
    )
    (tmp_path / "libllama.so.1").write_bytes(PENDING.encode() + b"\0")

    def choose(
        *,
        cmd = CMD + MTP,
        cards = (CARD,),
        env = None,
        iq3 = True,
        **switches,
    ):
        return lc._vk_pin_env(
            cmd,
            env or {},
            lib_dir = tmp_path,
            devices = cards,
            switch_env = switches,
            iq3 = iq3,
        )

    return choose


@pytest.mark.parametrize(
    "path, quant",
    [
        ("/m/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "iq3"),
        ("qwen4-35b-a3b-ud-iq3_xxs.gguf", "iq3"),
        ("/m/Qwen4-35B-A3B-UD-Q4_K_XL.gguf", "q4"),
        ("/m/Qwen4-35B-A3B-UD-IQ2_XXS.gguf", None),
        ("/m/Qwen4-35B-A3B-UD-Q3_K_XL.gguf", None),
        ("/m/Qwen4-35B-A3B-Q8_0.gguf", None),
        ("/m/Qwen4-122B-A10B-UD-IQ3_XXS.gguf", None),
        ("/m/ud-iq3_xxs/Qwen4-35B-A3B-UD-Q2_K_XL.gguf", None),
        (None, None),
        ("", None),
    ],
)
def test_quant_gate(path, quant):
    assert lc._qwen4_vk_quant(path) == quant


def test_iq3_default_on_five_only(select):
    assert select() == FIVE
    assert select(cmd = CMD + ["--spec-type", "mtp", "--spec-draft-n-max", "2"]) == FIVE


@pytest.mark.parametrize(
    "cmd",
    [
        CMD,
        CMD + ["--spec-type", "none"],
        CMD + ["--spec-type", "draft-mtp"],
        CMD + ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1"],
        CMD + ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
        CMD + ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"],
        CMD + ["--spec-type", "ngram-mod", "--spec-draft-n-max", "2"],
    ],
)
def test_iq3_only_mtp2(select, cmd):
    assert select(cmd = cmd) is None


def test_q4_unchanged_on_same_build(select):
    assert select(iq3 = False) == {**FIVE, CONV_REPLAY: "1", HC_UP_PRE: "1"}
    assert select(iq3 = False, cmd = CMD) == {**FUSIONS, HC_UP_PRE: "1"}


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_iq3_kill_switch_is_iq3_only(select, value):
    assert select(UNSLOTH_QWEN4_VK_IQ3 = value) is None
    assert select(cmd = CMD, UNSLOTH_QWEN4_VK_IQ3 = value) is None
    assert select(iq3 = False, UNSLOTH_QWEN4_VK_IQ3 = value) == {
        **FIVE,
        CONV_REPLAY: "1",
        HC_UP_PRE: "1",
    }


@pytest.mark.parametrize("value", ["1", "on", "auto", ""])
def test_iq3_switch_other_values_keep_default(select, value):
    assert select(UNSLOTH_QWEN4_VK_IQ3 = value) == FIVE


def test_iq3_kill_switch_reads_process_env(tmp_path, monkeypatch):
    (tmp_path / "libggml-vulkan.so").write_bytes(
        b"\0".join(k.encode() for k in (*FUSIONS, PENDING)) + b"\0"
    )
    (tmp_path / "libllama.so.1").write_bytes(PENDING.encode() + b"\0")

    def run():
        return lc._vk_pin_env(CMD + MTP, {}, lib_dir = tmp_path, devices = (CARD,), iq3 = True)

    monkeypatch.delenv(lc._QWEN4_VK_IQ3_ENV, raising = False)
    monkeypatch.delenv(lc._QWEN4_VK_FUSIONS_ENV, raising = False)
    assert run() == FIVE
    monkeypatch.setenv(lc._QWEN4_VK_IQ3_ENV, "0")
    assert run() is None
    monkeypatch.delenv(lc._QWEN4_VK_IQ3_ENV)
    monkeypatch.setenv(lc._QWEN4_VK_FUSIONS_ENV, "0")
    assert run() is None


@pytest.mark.parametrize("value", ["0", "off"])
def test_global_kill_switch(select, value):
    assert select(UNSLOTH_QWEN4_VK_FUSIONS = value) is None
    assert select(cmd = CMD, UNSLOTH_QWEN4_VK_FUSIONS = value) is None


@pytest.mark.parametrize("value", ["0", "off"])
def test_up_pre_and_replay_switches_do_not_matter(select, value):
    assert select(UNSLOTH_QWEN4_VK_CONV_REPLAY = value, UNSLOTH_QWEN4_VK_HC_UP_PRE = value) == FIVE


@pytest.mark.parametrize(
    "cards",
    [
        [],
        [CARD, {**CARD, "index": 1}],
        [{**CARD, "index": 1}],
        [{**CARD, "is_igpu": True}],
        [{**CARD, "type_known": False}],
        [{**CARD, "name": "AMD Radeon RX 9070 XT (RADV GFX1201)"}],
        [{**CARD, "name": "AMD Radeon AI PRO R9700"}],
    ],
)
def test_iq3_other_inventory(select, cards):
    assert select(cards = cards) is None


@pytest.mark.parametrize(
    "extra",
    [
        ["--parallel", "4"],
        ["--device", "Vulkan1"],
        ["--kv-unified"],
        ["--moe-cache-mib", "auto"],
        ["--cache-type-k", "q8_0"],
        ["--cache-type-v", "q8_0"],
        ["--spec-type", "ngram-mod"],
        ["--spec-draft-n-max", "3"],
    ],
)
def test_iq3_other_graphs(select, extra):
    assert select(cmd = CMD + MTP + extra) is None


@pytest.mark.parametrize(
    "key",
    [*FUSIONS, PENDING, CONV_REPLAY, HC_UP_PRE, "GGML_VK_DISABLE_FUSION", "GGML_BACKEND_PATH"],
)
@pytest.mark.parametrize("value", ["", "0", "1"])
def test_iq3_user_override_owns_the_group(select, key, value):
    assert select(env = {key: value}) is None


@pytest.mark.parametrize("key", ["KV_UNIFIED", "CACHE_TYPE_K", "MOE_CACHE_MIB", "SPEC_TYPE"])
def test_iq3_inherited_server_options(select, key):
    assert select(env = {"LLAMA_ARG_" + key: "1"}) is None


def test_iq3_visible_device_kept(select):
    env = {"GGML_VK_VISIBLE_DEVICES": "0"}
    assert select(env = env) == {**env, **FIVE}
    assert env == {"GGML_VK_VISIBLE_DEVICES": "0"}


def test_iq3_library_markers(select, tmp_path):
    (tmp_path / "libllama.so.1").write_bytes(b"old")
    assert select() is None
    (tmp_path / "libllama.so.1").write_bytes(PENDING.encode() + b"\0")
    assert select() == FIVE
    (tmp_path / "libggml-vulkan.so").write_bytes(b"GGML_VK_HC_DOWN_SILU\0")
    assert select() is None


def test_call_site_uses_quant_gate():
    import inspect

    src = inspect.getsource(lc)
    assert '"qwen4-35b-a3b-ud-q4_k_xl"\n' not in src
    assert 'iq3 = _qwen4_vk_quant(model_path) == "iq3"' in src
    assert "and _qwen4_vk_quant(model_path) is not None" in src
