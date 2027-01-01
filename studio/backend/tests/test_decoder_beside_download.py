# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""NVIDIA: a child builds the decoder's kernels while an image model downloads, and leaves the card to any load."""

from __future__ import annotations

import json
import os
import threading
import time
import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion as D
from core.inference import diffusion_memory, diffusion_vae_prebuild as prebuild, gpu_arbiter

REPO = "unsloth/flux-3-image-klein-FP8"
CONFIG = {
    "_class_name": "AutoencoderKLFlux2",
    "_diffusers_version": "0.42.1",
    "latent_channels": 32,
    "block_out_channels": [128, 256, 512, 512],
}


class _Child:
    def __init__(self):
        self.alive, self.kills, self.pid, self.exitcode = True, 0, 999999999, 0

    def is_alive(self):
        return self.alive

    def kill(self):
        self.kills += 1
        self.alive = False

    def join(self, _timeout = None):
        pass


def _write_config(
    root,
    config = CONFIG,
    repo = REPO,
):
    folder = root / ("models--" + repo.replace("/", "--")) / "snapshots" / "abc" / "vae"
    folder.mkdir(parents = True, exist_ok = True)
    (folder / "config.json").write_text(json.dumps(config))


@pytest.fixture
def card(monkeypatch, tmp_path):
    monkeypatch.delenv(prebuild._ENV, raising = False)
    monkeypatch.delenv(prebuild._DOWNLOAD_ENV, raising = False)
    monkeypatch.setattr(prebuild, "is_rocm_torch", lambda torch: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(D, "hub_cache_dir", lambda: str(tmp_path / "hub"))
    marker = tmp_path / "built.done"
    monkeypatch.setattr(prebuild, "_marker_path", lambda job: str(marker))
    free = [12 << 30]
    monkeypatch.setattr(diffusion_memory, "cuda_mem_get_info", lambda index: (free[0], 16 << 30))
    monkeypatch.setattr(diffusion_memory, "user_budget_reserve_bytes", lambda index, total: 0)
    jobs, child, started = [], _Child(), threading.Event()

    def spawn(job, logger):
        jobs.append(job)
        prebuild._LIVE[child] = (job["owner"], job["device"])
        started.set()
        return True

    monkeypatch.setattr(prebuild, "_spawn", spawn)
    monkeypatch.setattr(prebuild, "_LIVE", {})
    monkeypatch.setattr(prebuild, "_BUILT", set())
    yield types.SimpleNamespace(
        hub = tmp_path / "hub", marker = marker, free = free, jobs = jobs, child = child, started = started
    )
    prebuild.end_beside_download()
    _settled()


def _settled():
    end = time.monotonic() + 10
    while prebuild._WAITING and time.monotonic() < end:
        time.sleep(0.01)
    assert not prebuild._WAITING


def _start(downloading = lambda: True, others = lambda: False):
    return prebuild.build_beside_download((REPO,), torch.bfloat16, 0, downloading, others)


def test_the_child_is_described_by_the_downloaded_config(card):
    _write_config(card.hub)
    assert _start()
    assert card.started.wait(10)
    (job,) = card.jobs
    assert job["name"] == "AutoencoderKLFlux2" and job["owner"] == "download"
    assert job["dtype"] == "bfloat16" and job["shape"] == [1, 32, 64, 64]
    assert "_class_name" not in job["config"] and job["marker"] == str(card.marker)


def test_it_waits_for_the_config_and_for_the_other_kernels(card):
    busy = [True]
    _start(others = lambda: busy[0])
    time.sleep(0.7)
    _write_config(card.hub)
    time.sleep(0.7)
    assert card.jobs == []
    busy[0] = False
    assert card.started.wait(10)


@pytest.mark.parametrize("why", ["built before", "little free", "video decoder", "no download"])
def test_nothing_is_built(card, why):
    _write_config(
        card.hub,
        {**CONFIG, "_class_name": "AutoencoderKLLTX2Video"} if why == "video decoder" else CONFIG,
    )
    if why == "built before":
        card.marker.write_text("x")
    if why == "little free":
        card.free[0] = 5 << 30
    _start(downloading = lambda: why != "no download")
    time.sleep(0.8)
    assert card.jobs == []


@pytest.mark.parametrize("env", [prebuild._ENV, prebuild._DOWNLOAD_ENV])
def test_the_switches(card, monkeypatch, env):
    monkeypatch.setenv(env, "0")
    assert not _start()


def test_a_radeon_starts_nothing(card, monkeypatch):
    monkeypatch.setattr(prebuild, "is_rocm_torch", lambda torch: True)
    assert not _start()


def test_the_child_ends_with_the_download(card):
    _write_config(card.hub)
    left = [True]
    _start(downloading = lambda: left[0])
    assert card.started.wait(10)
    left[0] = False
    _settled()
    assert card.child.kills == 1


def test_any_claim_on_the_card_ends_the_child_first(card, monkeypatch):
    """The claim's own load measures the free card memory next."""
    _write_config(card.hub)
    _start()
    assert card.started.wait(10)
    monkeypatch.setattr(gpu_arbiter, "_residents", {})
    monkeypatch.setattr(gpu_arbiter, "_owner", None)
    seen = []
    gpu_arbiter.acquire_for(gpu_arbiter.CHAT, lambda: seen.append(card.child.alive))
    gpu_arbiter.release(gpu_arbiter.CHAT)
    assert seen == [False]


def test_a_finished_child_is_not_repeated_after_the_load(card, monkeypatch):
    _write_config(card.hub)
    _start()
    assert card.started.wait(10)
    card.marker.write_text("x")
    card.child.alive = False
    _settled()
    assert ("AutoencoderKLFlux2", "bfloat16", 0) in prebuild._BUILT
    monkeypatch.setattr(
        prebuild,
        "plan",
        lambda pipe: {"name": "AutoencoderKLFlux2", "dtype": "bfloat16", "device": 0},
    )
    assert not prebuild.maybe_kick(object(), types.SimpleNamespace(hit = False))
    assert len(card.jobs) == 1


def _backend_start(monkeypatch, **kwargs):
    from core.inference import diffusion_int8_attention, diffusion_int8_attention_dispatch
    from utils import torch_warmup

    calls = []
    monkeypatch.setattr(torch_warmup, "_early_media_imports_fit", lambda: True)
    monkeypatch.setattr(diffusion_int8_attention_dispatch, "enabled", lambda: True)
    monkeypatch.setattr(
        diffusion_int8_attention,
        "prebuild_beside_download",
        lambda index, name, downloading: calls.append(("attention", downloading)),
    )
    monkeypatch.setattr(
        prebuild,
        "build_beside_download",
        lambda repos, dtype, index, downloading, others, logger: calls.append(
            ("decoder", downloading)
        ),
    )
    D.DiffusionBackend()._kernels_beside_download(
        types.SimpleNamespace(transformer_class = "ZImageTransformer2DModel"),
        types.SimpleNamespace(device = "cuda", ordinal = 0, dtype = torch.bfloat16),
        lambda: True,
        (REPO,),
        **kwargs,
    )
    return calls


def test_both_kinds_of_kernels_start_with_the_download(monkeypatch):
    assert [name for name, _ in _backend_start(monkeypatch)] == ["attention", "decoder"]
    assert [name for name, _ in _backend_start(monkeypatch, int8 = False)] == ["decoder"]
    assert _backend_start(monkeypatch, speed_mode = "off") == []


def test_a_loaded_chat_model_keeps_the_card(monkeypatch):
    calls = _backend_start(monkeypatch)
    monkeypatch.setattr(gpu_arbiter, "residents", lambda: {gpu_arbiter.DIFFUSION: None})
    assert [downloading() for _, downloading in calls] == [True, True]
    monkeypatch.setattr(gpu_arbiter, "residents", lambda: {gpu_arbiter.CHAT: None})
    assert [downloading() for _, downloading in calls] == [False, False]
