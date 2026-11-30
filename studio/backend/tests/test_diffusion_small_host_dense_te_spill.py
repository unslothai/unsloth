# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Small-host spill with a dense (non-hosted) text encoder: Qwen-Image-2.1 on a 12.7 GB Colab T4 with the hosted
int8 ConvRot encoder unavailable (offline, base repo only). The in-RAM int8 route was OOM-killed there (anonymous
RSS ~11.2 GB); the spill choice now counts the dense encoder's encode-time host RAM. CPU only."""

from __future__ import annotations

import pytest
import torch

import core.inference.diffusion_small_host as sh

TRANSFORMER = sh.StoredComponent("transformer", 13573, "bfloat16", 0, "diffusers")
DENSE_TE = sh.StoredComponent("text_encoder", 16718, "bfloat16", 0, "transformers", embed_mib = 1187)
VAE = sh.StoredComponent("vae", 484, "bfloat16", 0, "diffusers")
DENSE = {"transformer": TRANSFORMER, "text_encoder": DENSE_TE, "vae": VAE}
# hosted int8 encoder supplied as a pipe kwarg: the decision never sees the dense encoder
HOSTED = sh.small_host_components(DENSE, ("text_encoder",))
COLAB_TOTAL = 12977
ROOMY_DISK = 200 * 1024


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (sh.SMALL_HOST_ENV, sh.HOST_RAM_CHECK_ENV, sh.SPILL_ENV, sh.SPILL_DIR_ENV):
        monkeypatch.delenv(name, raising = False)


def _decide(
    comps,
    available,
    total = COLAB_TOTAL,
    spill_free_mib = ROOMY_DISK,
):
    return sh.decide_small_host(
        comps,
        torch.float16,
        device = "cuda",
        host_total_mib = total,
        host_available_mib = available,
        spill_free_mib = spill_free_mib,
    )


# MemAvailable at the decision in the five offline T4 arms (3 OOM-killed, 2 survived at ~11.2 GB anon)
@pytest.mark.parametrize("available", [10918, 10946, 10987, 10992, 11019, 11025])
def test_dense_encoder_on_colab_t4_spills(available):
    d = _decide(DENSE, available)
    assert d.engaged and d.refuse is None
    assert d.route_host_mib == 6786
    assert d.int8_spill
    assert d.spill_route_host_mib == 1187 + sh._SPILL_TRANSIENT_MIB


@pytest.mark.parametrize("available", [8309, 8699, 8739, 10900, 11500, 20000])
def test_hosted_encoder_decision_unchanged(available, monkeypatch):
    # factor 0 = the rule before the fix; the hosted path has no dense encoder, so nothing moves
    head = _decide(HOSTED, available)
    monkeypatch.setattr(sh, "_DENSE_TE_EMBED_FACTOR", 0, raising = False)
    base = _decide(HOSTED, available)
    assert head == base


@pytest.mark.parametrize("available", [13000, 20000, 29000, 40000])
def test_roomy_hosts_keep_the_in_ram_route(available, monkeypatch):
    head = _decide(DENSE, available)
    monkeypatch.setattr(sh, "_DENSE_TE_EMBED_FACTOR", 0, raising = False)
    assert head == _decide(DENSE, available)
    assert not head.int8_spill


def test_plenty_of_ram_does_not_engage():
    d = _decide(DENSE, 50000, total = 53000)
    assert not d.engaged and not d.int8_spill


def test_kill_switch_and_no_disk_keep_the_in_ram_route(monkeypatch):
    assert not _decide(DENSE, 10946, spill_free_mib = None).int8_spill
    assert not _decide(DENSE, 10946, spill_free_mib = 6786 + sh._SPILL_DISK_MARGIN_MIB - 1).int8_spill
    monkeypatch.setenv(sh.SPILL_ENV, "0")
    d = _decide(DENSE, 10946)
    assert not d.int8_spill and d.refuse is None
