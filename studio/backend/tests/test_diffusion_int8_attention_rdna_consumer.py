# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import types

import pytest
import torch

from core.inference import diffusion_int8_attention as I
from core.inference import diffusion_int8_attention_dispatch as D

Q21 = "QwenImage21Transformer2DModel"


def _fake_rocm(monkeypatch, arch):
    from core.inference import rocm_bf16

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (12, 0))
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda *a, **k: types.SimpleNamespace(gcnArchName = arch)
    )
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda *a, **k: True)


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1100"])
def test_consumer_rdna_runs_the_gfx1201_head_dim_128_config(monkeypatch, arch):
    # the long-call tile is measured on gfx1201 only
    short = I.select_config(I.ROCM_KERNEL_CONFIGS["gfx1201"][128], 4301)
    _fake_rocm(monkeypatch, arch)
    assert I.device_config(0, 128) == short
    assert I.device_config(0, 64) is None
    _fake_rocm(monkeypatch, arch + ":sramecc-:xnack-")
    assert I.device_config(0, 128) == short


KLEIN = "Flux3Transformer2DModel"
ZIMAGE = "ZImageTransformer2DModel"
# Z-Image is measured on gfx1200 only.
AUTO = {"gfx1200": frozenset({Q21, KLEIN, ZIMAGE}), "gfx1100": frozenset({Q21, KLEIN})}


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1100"])
def test_consumer_rdna_linux_auto_races_only_the_measured_models(arch):
    assert D.ROCM_AUTO_DITS[(arch, "linux")] == AUTO[arch]
    # Krea-2 is unmeasured.
    assert "Krea2Transformer2DModel" not in D.ROCM_AUTO_DITS[(arch, "linux")]
    assert (arch, "win32") not in D.ROCM_AUTO_DITS


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1100"])
def test_rocm_auto_dits_reads_consumer_rdna(monkeypatch, arch):
    monkeypatch.delenv(D.ROCM_CONSUMER_KLEIN_ENV, raising = False)
    monkeypatch.setattr(I, "_gfx_arch", lambda index: arch)
    monkeypatch.setattr(D.sys, "platform", "linux")
    assert D.rocm_auto_dits(0) == AUTO[arch]
    monkeypatch.setattr(D.sys, "platform", "win32")
    assert D.rocm_auto_dits(0) == frozenset()


@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
@pytest.mark.parametrize("arch", ["gfx1200", "gfx1100"])
def test_consumer_klein_kill_switch_keeps_qwen_image_21(monkeypatch, arch, value):
    monkeypatch.setenv(D.ROCM_CONSUMER_KLEIN_ENV, value)
    monkeypatch.setattr(I, "_gfx_arch", lambda index: arch)
    monkeypatch.setattr(D.sys, "platform", "linux")
    assert D.rocm_auto_dits(0) == AUTO[arch] - {KLEIN}


def test_consumer_klein_kill_switch_leaves_the_r9700_table(monkeypatch):
    monkeypatch.setenv(D.ROCM_CONSUMER_KLEIN_ENV, "0")
    monkeypatch.setattr(I, "_gfx_arch", lambda index: "gfx1201")
    monkeypatch.setattr(D.sys, "platform", "linux")
    assert KLEIN in D.rocm_auto_dits(0)
