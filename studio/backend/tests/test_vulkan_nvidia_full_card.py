# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""NVIDIA's Vulkan driver takes about 3 GB more for cooperative matrix 2 after a few prompts. On an RTX 5090 planned to the
last GB that memory moved to system RAM and the seventh request hung, so a nearly full card launches without it."""

from __future__ import annotations

import pytest

from core.inference.llama_cpp import LlamaCppBackend

from .test_llama_cpp_placement import _backend, _launch

GIB = 1024**3
OFF = "GGML_VK_DISABLE_COOPMAT2"
SWITCH = "UNSLOTH_VULKAN_COOPMAT2"
NVIDIA, RADEON = "NVIDIA GeForce RTX 5090", "AMD Radeon AI PRO R9700 (RADV GFX1201)"


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (OFF, SWITCH):
        monkeypatch.delenv(name, raising = False)


def _child_env(
    tmp_path,
    monkeypatch,
    *,
    names = (NVIDIA,),
    weights_gb = 27,
    igpu = False,
    vulkan = True,
):
    memory = [(i, 31 * 1024, 32 * 1024) for i in range(len(names))]
    backend, gguf = _backend(tmp_path, vulkan = vulkan, memory = memory)
    backend._get_gguf_size_bytes = lambda _path: weights_gb * GIB
    rows = [
        dict(index = i, name = n, is_igpu = igpu, free_mib = 31 * 1024, total_mib = 32 * 1024)
        for i, n in enumerate(names)
    ]
    monkeypatch.setattr(
        LlamaCppBackend,
        "_run_vulkan_probe",
        staticmethod(lambda *_a, **_kw: [dict(r) for r in rows]),
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_gguf_read_bytes", lambda *_a, **_kw: weights_gb * GIB, raising = False
    )
    return _launch(backend, gguf)["env"]


def test_a_full_nvidia_card_launches_without_cooperative_matrix_2(tmp_path, monkeypatch):
    assert _child_env(tmp_path, monkeypatch).get(OFF) == "1"


def test_a_card_with_room_keeps_it(tmp_path, monkeypatch):
    assert OFF not in _child_env(tmp_path, monkeypatch, weights_gb = 12)


@pytest.mark.parametrize("kwargs", [{"names": (RADEON,)}, {"igpu": True}, {"vulkan": False}])
def test_other_launches_are_unchanged(tmp_path, monkeypatch, kwargs):
    assert OFF not in _child_env(tmp_path, monkeypatch, **kwargs)


def test_the_user_can_keep_it_on(tmp_path, monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    assert OFF not in _child_env(tmp_path, monkeypatch)


def test_a_value_set_by_the_user_stays(tmp_path, monkeypatch):
    monkeypatch.setenv(OFF, "0")
    assert _child_env(tmp_path, monkeypatch).get(OFF) == "0"


def test_an_unread_price_counts_as_full(tmp_path, monkeypatch):
    monkeypatch.setattr(LlamaCppBackend, "_windows_launch_commit_bytes", lambda *_a, **_kw: None)
    assert _child_env(tmp_path, monkeypatch, weights_gb = 12).get(OFF) == "1"


@pytest.mark.parametrize(
    "arch, left_mib, full",
    [
        ("qwen4exp", 4800, True),
        ("qwen4exp", 5000, False),
        ("inkling2", 5000, True),
        ("inkling2", 6000, False),
    ],
)
def test_inkling_2_needs_a_larger_reserve(tmp_path, monkeypatch, arch, left_mib, full):
    backend, gguf = _backend(tmp_path, vulkan = True, memory = [(0, 31 * 1024, 32 * 1024)])
    backend._architecture = arch
    used = (31 * 1024 - left_mib) * 1024**2
    monkeypatch.setattr(
        LlamaCppBackend, "_windows_launch_commit_bytes", lambda *_a, **_kw: (0, used)
    )
    monkeypatch.setattr(LlamaCppBackend, "_gguf_tensor_scan", lambda *_a: None)
    cmd = ["llama-server", "-m", str(gguf)]
    rows = [{"index": 0, "name": NVIDIA, "is_igpu": False}]

    assert backend._vulkan_nvidia_card_is_full(cmd, {}, [(0, 31 * 1024)], rows) is full


@pytest.mark.parametrize(
    "flags, full",
    [
        ([], True),
        (["--no-mmproj-offload"], False),
        (["--no-mmproj-offload", "--mmproj-offload"], True),
    ],
)
def test_the_projector_counts_only_on_the_card(tmp_path, monkeypatch, flags, full):
    backend, gguf = _backend(tmp_path, vulkan = True, memory = [(0, 31 * 1024, 32 * 1024)])
    monkeypatch.setattr(
        LlamaCppBackend,
        "_windows_launch_commit_bytes",
        lambda *_a, **_kw: (0, (31 * 1024 - 5500) * 1024**2),
    )
    monkeypatch.setattr(LlamaCppBackend, "_gguf_tensor_scan", lambda *_a: None)
    monkeypatch.setattr(LlamaCppBackend, "_gguf_read_bytes", lambda *_a, **_kw: GIB)
    cmd = ["llama-server", "-m", str(gguf), "--mmproj", str(tmp_path / "mmproj.gguf"), *flags]
    rows = [{"index": 0, "name": NVIDIA, "is_igpu": False}]

    assert backend._vulkan_nvidia_card_is_full(cmd, {}, [(0, 31 * 1024)], rows) is full


@pytest.mark.parametrize(
    "free_gib, used_gib, flags, full",
    [
        ((31, 31), 36, [], False),
        ((31, 31), 36, ["--tensor-split", "3,1"], True),
        ((31, 31), 36, ["--split-mode", "none"], True),
        ((24, 8), 20, [], True),
        ((31, 12), 28, ["--tensor-split", "3,1"], False),
        ((31, 12), 28, ["--device", "Vulkan1,Vulkan0", "--tensor-split", "3,1"], True),
        ((31, 4), 20, ["--tensor-split", "1,0"], False),
        ((31, 4), 20, ["--device", "Vulkan0"], False),
    ],
)
def test_each_card_needs_its_own_room(tmp_path, monkeypatch, free_gib, used_gib, flags, full):
    memory = [(i, gib * 1024) for i, gib in enumerate(free_gib)]
    backend, gguf = _backend(tmp_path, vulkan = True, memory = [(*m, 32 * 1024) for m in memory])
    monkeypatch.setattr(
        LlamaCppBackend, "_windows_launch_commit_bytes", lambda *_a, **_kw: (0, used_gib * GIB)
    )
    monkeypatch.setattr(LlamaCppBackend, "_gguf_tensor_scan", lambda *_a: None)
    cmd = ["llama-server", "-m", str(gguf), *flags]
    rows = [{"index": i, "name": NVIDIA, "is_igpu": False} for i in range(len(free_gib))]

    assert backend._vulkan_nvidia_card_is_full(cmd, {}, memory, rows) is full


@pytest.mark.parametrize("layers, full", [("10", True), ("40", False)])
def test_a_partial_offload_discounts_its_share_of_the_embeddings(
    tmp_path, monkeypatch, layers, full
):
    backend, gguf = _backend(tmp_path, vulkan = True, memory = [(0, 12 * 1024, 32 * 1024)])
    backend._n_layers = backend._n_weight_layers = 40
    monkeypatch.setattr(
        LlamaCppBackend, "_windows_launch_commit_bytes", lambda *_a, **_kw: (0, 10 * GIB)
    )
    named = {"token_embd.weight": 4 * GIB, "output.weight": 4 * GIB}
    monkeypatch.setattr(LlamaCppBackend, "_gguf_tensor_scan", lambda *_a: ("qwen4exp", named, 0))
    cmd = ["llama-server", "-m", str(gguf), "-ngl", layers]
    rows = [{"index": 0, "name": NVIDIA, "is_igpu": False}]

    assert backend._vulkan_nvidia_card_is_full(cmd, {}, [(0, 12 * 1024)], rows) is full


@pytest.mark.parametrize("mode, full", [("on", True), ("off", False)])
def test_a_table_read_from_disk_is_not_discounted_twice(tmp_path, monkeypatch, mode, full):
    backend, gguf = _backend(tmp_path, vulkan = True, memory = [(0, 31 * 1024, 32 * 1024)])
    monkeypatch.setattr(
        LlamaCppBackend, "_windows_launch_commit_bytes", lambda *_a, **_kw: (0, 28 * GIB)
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        staticmethod(lambda *_a, **_kw: {"supports_lazy_mode": True}),
    )
    named = {"per_layer_token_embd.weight": 12 * GIB}
    monkeypatch.setattr(LlamaCppBackend, "_gguf_tensor_scan", lambda *_a: ("gemma4", named, 0))
    cmd = ["llama-server", "-m", str(gguf), "--lazy-mode", mode]
    rows = [{"index": 0, "name": NVIDIA, "is_igpu": False}]

    assert backend._vulkan_nvidia_card_is_full(cmd, {}, [(0, 31 * 1024)], rows) is full
