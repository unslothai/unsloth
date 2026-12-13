# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm whole-module offload refused when host RAM cannot pin the denoiser it would upload every call.

RX 9060 XT (16 GB, 15 GB host), FLUX.2 klein 4B: whole-module offload pinned the text encoder, left the 7.4 GB
denoiser pageable, and every denoise GEMM then failed to load its hipBLASLt kernels (HSA out of resources) and
retried forever. The streamed plan renders. Cards whose host RAM pins both keep whole-module offload."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import core.inference.diffusion_memory as dm

GUARD_ENV = "UNSLOTH_DIFFUSION_ROCM_WHOLE_PAGEABLE_GUARD"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_diffusion_placement_monotonic import (  # noqa: E402, F401 - the autouse env fixture
    _clean_env,
    _klein_above_floor,
    _priced,
)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for env in (dm.WHOLE_MODULE_OFFLOAD_ENV, dm.WHOLE_MODULE_PER_REQUEST_ENV, GUARD_ENV,
                dm.OFFLOAD_PIN_ENV):  # fmt: skip
        monkeypatch.delenv(env, raising = False)


def _host(monkeypatch, *, rocm, available_mib, total_mib):
    monkeypatch.setattr(dm, "is_rocm_torch", lambda torch: rocm)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: available_mib)
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: total_mib)


def _plan(monkeypatch):
    flat = _klein_above_floor(monkeypatch)
    return _priced(monkeypatch, 12544, flat, steps = 4, card = "a100")


def test_the_card_prices_whole_module_offload_before_any_host_check(monkeypatch):
    _host(monkeypatch, rocm = False, available_mib = 13900, total_mib = 15386)
    _, plan = _plan(monkeypatch)
    assert plan.offload_policy == dm.OFFLOAD_MODEL


def test_a_15gb_rocm_host_streams_instead_of_uploading_a_pageable_denoiser(monkeypatch):
    _host(monkeypatch, rocm = True, available_mib = 13900, total_mib = 15386)
    refined, plan = _plan(monkeypatch)
    assert plan.offload_policy == dm.OFFLOAD_GROUP
    assert plan.estimates["whole_module_declined"] == "rocm_pageable_upload"
    assert any("cannot also hold pinned copies" in r for r in plan.reasons)
    assert len(plan.reasons) == len(refined.reasons) + 1


@pytest.mark.parametrize("available_mib, total_mib", [(28000, 30720), (120000, 131072)])
def test_rocm_hosts_that_pin_both_keep_whole_module_offload(monkeypatch, available_mib, total_mib):
    # R9700 pod (30 GB) and a Strix Halo class host
    _host(monkeypatch, rocm = True, available_mib = available_mib, total_mib = total_mib)
    _, plan = _plan(monkeypatch)
    assert plan.offload_policy == dm.OFFLOAD_MODEL
    assert "whole_module_declined" not in plan.estimates


def test_nvidia_with_the_same_small_host_keeps_whole_module_offload(monkeypatch):
    _host(monkeypatch, rocm = False, available_mib = 13900, total_mib = 15386)
    _, plan = _plan(monkeypatch)
    assert plan.offload_policy == dm.OFFLOAD_MODEL


@pytest.mark.parametrize("env, value", [("guard", "0"), ("whole", "1"), ("pin", "1")])
def test_switches_restore_whole_module_offload(monkeypatch, env, value):
    _host(monkeypatch, rocm = True, available_mib = 13900, total_mib = 15386)
    name = {"guard": GUARD_ENV, "whole": dm.WHOLE_MODULE_OFFLOAD_ENV,
            "pin": dm.OFFLOAD_PIN_ENV}[env]  # fmt: skip
    monkeypatch.setenv(name, value)
    _, plan = _plan(monkeypatch)
    assert plan.offload_policy == dm.OFFLOAD_MODEL


def test_an_unreadable_host_reading_keeps_whole_module_offload(monkeypatch):
    _host(monkeypatch, rocm = True, available_mib = None, total_mib = 15386)
    _, plan = _plan(monkeypatch)
    assert plan.offload_policy == dm.OFFLOAD_MODEL
