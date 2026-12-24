# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Vulkan ordinals must not be read as ROCm ids: a Ryzen iGPU is Vulkan0 and ROCm 1 beside an R9700
that is Vulkan1 and ROCm 0. No GPU required."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend as B  # noqa: E402

IGPU, CARD = 0, 1


@pytest.fixture
def host(monkeypatch):
    def make(
        *,
        vulkan = True,
        types = ((IGPU, True), (CARD, False)),
        known = True,
        rocm_apus = (1,),
    ):
        rows = [dict(index = i, is_igpu = igpu, type_known = known, name = "") for i, igpu in types]
        monkeypatch.setattr(lc, "_metal_capable_host", lambda: False)
        monkeypatch.setattr(B, "_is_vulkan_backend", staticmethod(lambda binary = None: vulkan))
        monkeypatch.setattr(B, "_run_vulkan_probe", staticmethod(lambda binary = None: rows))
        monkeypatch.setattr(B, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set(rocm_apus)))
        return B._amd_apu_wants_unified_memory

    return make


def test_the_card_is_not_shared_memory(host):
    assert host()([CARD]) is False


@pytest.mark.parametrize("pin", [[IGPU, CARD], [CARD, 2]])
def test_a_pin_that_is_not_all_discrete_keeps_the_rocm_answer(host, pin):
    assert host()(pin) is True
    backend = B.__new__(B)
    assert backend._discrete_gpu_for_expert_spill(pin, [(i, 31700) for i in pin]) is False


def test_rocm_builds_keep_their_answer(host):
    wants = host(vulkan = False)
    assert wants([1]) is True
    assert wants([0]) is False
    assert wants(None) is True


def test_a_vulkan_apu_keeps_its_answer(host):
    wants = host(types = ((0, True),), rocm_apus = (0,))
    assert wants([0]) is True


def test_an_unread_vulkan_type_keeps_the_rocm_answer(host):
    assert host(known = False)([CARD]) is True
    assert host(types = ())([CARD]) is True


def test_no_apu_never_probes_vulkan(host, monkeypatch):
    wants = host(rocm_apus = ())
    monkeypatch.setattr(
        B, "_run_vulkan_probe", staticmethod(lambda binary = None: pytest.fail("probed"))
    )
    assert wants([CARD]) is False


def test_the_card_still_counts_as_discrete_for_spilled_experts(host):
    host()
    backend = B.__new__(B)
    assert backend._discrete_gpu_for_expert_spill([CARD], [(CARD, 31700)]) is True
    assert backend._amd_apu_for_resident_ubatch([CARD], [(CARD, 31700)]) is False


@pytest.mark.parametrize("pin, priced", [([CARD], True), ([IGPU, CARD], False)])
def test_windows_commit_check_prices_only_the_card(host, monkeypatch, pin, priced):
    host()
    monkeypatch.setattr(B, "_integrated_cuda_gpu_ids", staticmethod(lambda: set()))
    backend = B.__new__(B)
    backend._gguf_read_bytes = lambda _path: 20 * 1024**3
    backend._lazy_read_host_bytes = lambda *a, **k: 0
    backend.probe_server_capabilities = lambda *a, **k: {}
    backend._unloaded_nextn_bytes = lambda _path: 0
    backend._gguf_tensor_scan = lambda _path: ("llama", {}, 0)
    backend._context_length = 4096
    cmd = ["llama-server", "-m", "model.gguf", "-c", "4096"]
    committed = backend._windows_launch_commit_bytes(cmd, [(i, 31700) for i in pin], {})
    assert (committed is not None) is priced
