# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Vulkan Qwen4 pin switches on a one-slot R9700 launch. No GPU or model required."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

CARD = dict(index = 0, name = "AMD Radeon AI PRO R9700 (RADV GFX1201)", type_known = True, is_igpu = False)
IGPU = dict(
    index = 1,
    name = "AMD Ryzen 7 9700X 8-Core Processor (RADV RAPHAEL_MENDOCINO)",
    type_known = True,
    is_igpu = True,
)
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


@pytest.fixture
def select(tmp_path):
    (tmp_path / "libggml-vulkan.so").write_bytes(
        b"\0".join(k.encode() for k in (*FUSIONS, PENDING)) + b"\0"
    )
    (tmp_path / "libllama.so.1").write_bytes(PENDING.encode() + b"\0")

    def choose(
        *,
        cmd = CMD + MTP,
        cards = (CARD,),
        env = None,
        switch = None,
        conv_replay_switch = None,
        hc_up_pre_switch = None,
    ):
        switch_map = {}
        if switch is not None:
            switch_map[lc._QWEN4_VK_FUSIONS_ENV] = switch
        if conv_replay_switch is not None:
            switch_map[lc._QWEN4_VK_CONV_REPLAY_ENV] = conv_replay_switch
        if hc_up_pre_switch is not None:
            switch_map[lc._QWEN4_VK_HC_UP_PRE_ENV] = hc_up_pre_switch
        return lc._vk_pin_env(
            cmd,
            env or {},
            lib_dir = tmp_path,
            devices = cards,
            switch_env = switch_map,
        )

    return choose


def test_default_on_mtp2_and_plain(select):
    assert select() == {**FUSIONS, PENDING: "1"}
    assert select(cmd = CMD) == FUSIONS
    assert select(cmd = CMD + ["--spec-type", "none"]) == FUSIONS


@pytest.mark.parametrize("switch", ["0", "off", "false"])
def test_kill_switch(select, switch):
    assert select(switch = switch) is None
    assert select(cmd = CMD, switch = switch) is None


def test_visible_device_kept_and_env_not_mutated(select):
    env = {"GGML_VK_VISIBLE_DEVICES": "1"}
    assert select(env = env) == {**env, **FUSIONS, PENDING: "1"}
    assert env == {"GGML_VK_VISIBLE_DEVICES": "1"}


def test_the_shader_folder_keeps_the_pins(select):
    env = {lc._VULKAN_KERNEL_CACHE_DIR_ENV: "/studio/cache/vulkan-kernels"}
    assert select(env = env) == {**env, **FUSIONS, PENDING: "1"}
    assert select(env = {**env, "GGML_VK_DISABLE_COOPMAT2": "1"}) is None


@pytest.mark.parametrize(
    "cards",
    [
        [],
        [CARD, {**CARD, "index": 1}],
        [CARD, {**CARD, "index": 1, "name": "NVIDIA GeForce RTX 3060"}],
        [CARD, {**IGPU, "type_known": False}],
        [CARD, {**IGPU, "is_igpu": None}],
        [{**CARD, "index": 1}],
        [{**CARD, "is_igpu": True}],
        [{**CARD, "type_known": False}],
        [{**CARD, "name": "AMD Radeon RX 7900 XTX (RADV NAVI31)"}],
        [{**CARD, "name": "AMD Radeon RX 9070 XT (RADV GFX1201)"}],
        [{**CARD, "name": "AMD Radeon AI PRO R9700"}],
    ],
)
def test_unmeasured_inventory(select, cards):
    assert select(cards = cards) is None


@pytest.mark.parametrize(
    "igpu",
    [IGPU["name"], "Intel(R) UHD Graphics 770 (ADL-S GT1)"],
)
def test_igpu_beside_the_card(select, igpu):
    other = {**IGPU, "name": igpu}
    first = (dict(other, index = 0), dict(CARD, index = 1))
    on_card = CMD + ["--device", "Vulkan1"]
    assert select(cards = (CARD, other)) == select()
    assert select(cmd = on_card + MTP, cards = first) == select()
    assert select(cmd = on_card, cards = first) == FUSIONS
    # The launch runs on the integrated GPU, over both, or on no named device.
    assert select(cards = first) is None
    assert select(cmd = CMD + ["--device", "Vulkan1,Vulkan0"], cards = first) is None
    assert select(cmd = ["llama-server", "--parallel", "1"], cards = (CARD, other)) is None


def test_card_is_matched_by_index_not_position(select):
    cards = (dict(CARD, index = 1), dict(IGPU, index = 0))
    assert select(cmd = CMD + ["--device", "Vulkan1"], cards = cards) == FUSIONS
    assert select(cmd = CMD, cards = cards) is None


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
def test_other_graphs(select, extra):
    assert select(cmd = CMD + MTP + extra) is None


@pytest.mark.parametrize("key", [*FUSIONS, PENDING, "GGML_VK_DISABLE_FUSION", "GGML_BACKEND_PATH"])
@pytest.mark.parametrize("value", ["", "0", "1"])
def test_inherited_setting_owns_the_group(select, key, value):
    assert select(env = {key: value}) is None


def test_pending_needs_libllama_support(select, tmp_path):
    (tmp_path / "libllama.so.1").write_bytes(b"old")
    assert select() is None
    assert select(cmd = CMD) == FUSIONS


def test_libllama_soname_zero(select, tmp_path):
    (tmp_path / "libllama.so.1").rename(tmp_path / "libllama.so.0")
    assert select() == {**FUSIONS, PENDING: "1"}


def test_partial_or_missing_backend(select, tmp_path):
    (tmp_path / "libggml-vulkan.so").rename(tmp_path / "libggml-vulkan.so.old")
    assert select() is None
    (tmp_path / "libggml-vulkan.so").write_bytes(b"GGML_VK_HC_DOWN_SILU\0")
    assert select() is None
    assert select(cmd = CMD) is None


@pytest.mark.parametrize("key", ["KV_UNIFIED", "CACHE_TYPE_K", "MOE_CACHE_MIB", "RPC", "SPEC_TYPE"])
def test_inherited_server_options(select, key):
    assert select(env = {"LLAMA_ARG_" + key: "1"}) is None


def test_conv_replay_added_on_mtp2_when_backend_carries_it(select, tmp_path):
    (tmp_path / "libggml-vulkan.so").write_bytes(
        b"\0".join(k.encode() for k in (*FUSIONS, PENDING, CONV_REPLAY)) + b"\0"
    )
    assert select() == {**FUSIONS, PENDING: "1", CONV_REPLAY: "1"}
    assert select(cmd = CMD) == FUSIONS
    assert select(cmd = CMD + ["--spec-type", "none"]) == FUSIONS


@pytest.mark.parametrize("switch", ["0", "off", "false"])
def test_conv_replay_kill_switch_keeps_base_five(select, tmp_path, switch):
    (tmp_path / "libggml-vulkan.so").write_bytes(
        b"\0".join(k.encode() for k in (*FUSIONS, PENDING, CONV_REPLAY)) + b"\0"
    )
    assert select(conv_replay_switch = switch) == {**FUSIONS, PENDING: "1"}
    assert select(switch = switch) is None


def test_conv_replay_kill_switch_reads_process_env(select, tmp_path, monkeypatch):
    (tmp_path / "libggml-vulkan.so").write_bytes(
        b"\0".join(k.encode() for k in (*FUSIONS, PENDING, CONV_REPLAY)) + b"\0"
    )
    monkeypatch.delenv(lc._QWEN4_VK_FUSIONS_ENV, raising = False)
    monkeypatch.delenv(lc._QWEN4_VK_CONV_REPLAY_ENV, raising = False)

    def run():
        return lc._vk_pin_env(CMD + MTP, {}, lib_dir = tmp_path, devices = (CARD,))

    assert run() == {**FUSIONS, PENDING: "1", CONV_REPLAY: "1"}
    monkeypatch.setenv(lc._QWEN4_VK_CONV_REPLAY_ENV, "0")
    assert run() == {**FUSIONS, PENDING: "1"}


@pytest.mark.parametrize("value", ["", "0", "1"])
def test_inherited_conv_replay_owns_the_group(select, tmp_path, value):
    (tmp_path / "libggml-vulkan.so").write_bytes(
        b"\0".join(k.encode() for k in (*FUSIONS, PENDING, CONV_REPLAY)) + b"\0"
    )
    assert select(env = {CONV_REPLAY: value}) is None


def test_conv_replay_requires_base_mtp2_stack(select, tmp_path):
    (tmp_path / "libggml-vulkan.so").write_bytes(
        b"\0".join(k.encode() for k in (*FUSIONS, PENDING, CONV_REPLAY)) + b"\0"
    )
    (tmp_path / "libllama.so.1").write_bytes(b"old")
    assert select() is None
    assert select(cmd = CMD) == FUSIONS
    (tmp_path / "libggml-vulkan.so").write_bytes(CONV_REPLAY.encode() + b"\0")
    (tmp_path / "libllama.so.1").write_bytes(PENDING.encode() + b"\0")
    assert select() is None


def test_hc_up_pre_added_on_plain_and_mtp2_when_backend_carries_it(select, tmp_path):
    (tmp_path / "libggml-vulkan.so").write_bytes(
        b"\0".join(k.encode() for k in (*FUSIONS, PENDING, HC_UP_PRE)) + b"\0"
    )
    assert select() == {**FUSIONS, PENDING: "1", HC_UP_PRE: "1"}
    assert select(cmd = CMD) == {**FUSIONS, HC_UP_PRE: "1"}
    assert select(cmd = CMD + ["--spec-type", "none"]) == {**FUSIONS, HC_UP_PRE: "1"}
    (tmp_path / "libggml-vulkan.so").write_bytes(
        b"\0".join(k.encode() for k in (*FUSIONS, PENDING, CONV_REPLAY, HC_UP_PRE)) + b"\0"
    )
    assert select() == {**FUSIONS, PENDING: "1", CONV_REPLAY: "1", HC_UP_PRE: "1"}
    assert select(cmd = CMD) == {**FUSIONS, HC_UP_PRE: "1"}


@pytest.mark.parametrize("switch", ["0", "off", "false"])
def test_hc_up_pre_kill_switch_keeps_other_pins(select, tmp_path, switch):
    (tmp_path / "libggml-vulkan.so").write_bytes(
        b"\0".join(k.encode() for k in (*FUSIONS, PENDING, CONV_REPLAY, HC_UP_PRE)) + b"\0"
    )
    assert select(hc_up_pre_switch = switch) == {**FUSIONS, PENDING: "1", CONV_REPLAY: "1"}
    assert select(cmd = CMD, hc_up_pre_switch = switch) == FUSIONS
    assert select(switch = switch) is None
    assert select(cmd = CMD, switch = switch) is None


def test_hc_up_pre_kill_switch_reads_process_env(select, tmp_path, monkeypatch):
    (tmp_path / "libggml-vulkan.so").write_bytes(
        b"\0".join(k.encode() for k in (*FUSIONS, PENDING, HC_UP_PRE)) + b"\0"
    )
    monkeypatch.delenv(lc._QWEN4_VK_FUSIONS_ENV, raising = False)
    monkeypatch.delenv(lc._QWEN4_VK_HC_UP_PRE_ENV, raising = False)

    def run(cmd):
        return lc._vk_pin_env(cmd, {}, lib_dir = tmp_path, devices = (CARD,))

    assert run(CMD + MTP) == {**FUSIONS, PENDING: "1", HC_UP_PRE: "1"}
    assert run(CMD) == {**FUSIONS, HC_UP_PRE: "1"}
    monkeypatch.setenv(lc._QWEN4_VK_HC_UP_PRE_ENV, "0")
    assert run(CMD + MTP) == {**FUSIONS, PENDING: "1"}
    assert run(CMD) == FUSIONS


@pytest.mark.parametrize("value", ["", "0", "1"])
def test_inherited_hc_up_pre_owns_the_group(select, tmp_path, value):
    (tmp_path / "libggml-vulkan.so").write_bytes(
        b"\0".join(k.encode() for k in (*FUSIONS, PENDING, HC_UP_PRE)) + b"\0"
    )
    assert select(env = {HC_UP_PRE: value}) is None
    assert select(cmd = CMD, env = {HC_UP_PRE: value}) is None


def test_hc_up_pre_requires_base_stack(select, tmp_path):
    (tmp_path / "libggml-vulkan.so").write_bytes(
        b"\0".join(k.encode() for k in (*FUSIONS, PENDING, HC_UP_PRE)) + b"\0"
    )
    (tmp_path / "libllama.so.1").write_bytes(b"old")
    assert select() is None
    assert select(cmd = CMD) == {**FUSIONS, HC_UP_PRE: "1"}
    (tmp_path / "libggml-vulkan.so").write_bytes(HC_UP_PRE.encode() + b"\0")
    (tmp_path / "libllama.so.1").write_bytes(PENDING.encode() + b"\0")
    assert select() is None
    assert select(cmd = CMD) is None
