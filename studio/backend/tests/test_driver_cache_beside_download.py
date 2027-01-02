# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""RTX 50 with a driver that rebuilds PyTorch's GPU code: a child does it while an image model downloads."""

from __future__ import annotations

import threading
import time
import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_driver_cache as cache
from core.inference import diffusion_probe_cache, diffusion_vae_prebuild as prebuild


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


@pytest.fixture
def card(monkeypatch, tmp_path):
    for name in (cache.ENV, prebuild._ENV, "CUDA_CACHE_DISABLE"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("CUDA_CACHE_PATH", str(tmp_path / "cuda"))
    monkeypatch.setattr(cache, "is_rocm_torch", lambda torch: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (12, 0))
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch._C, "_cuda_getDriverVersion", lambda: 13040, raising = False)
    driver = ["615.71.09"]
    monkeypatch.setattr(diffusion_probe_cache, "_driver_identity", lambda rocm: driver[0])
    jobs, child, started = [], _Child(), threading.Event()

    def spawn(
        job,
        logger,
        target = None,
    ):
        jobs.append((job, target))
        prebuild._LIVE[child] = (job["owner"], job["device"])
        started.set()
        return True

    monkeypatch.setattr(prebuild, "_spawn", spawn)
    monkeypatch.setattr(prebuild, "_LIVE", {})
    yield types.SimpleNamespace(jobs = jobs, child = child, started = started, driver = driver)
    prebuild.end_beside_download()
    _settled()


def _settled():
    end = time.monotonic() + 10
    while prebuild._WAITING and time.monotonic() < end:
        time.sleep(0.01)
    assert not prebuild._WAITING


def test_a_child_builds_while_the_model_downloads(card):
    running = cache.build_beside_download(0, lambda: True)
    assert card.started.wait(10) and running()
    ((job, target),) = card.jobs
    assert job["owner"] == "download" and job["device"] == 0
    assert target == (cache.__name__, "_child_entry")
    card.child.alive = False
    _settled()
    assert not running()


def test_a_finished_build_is_not_repeated_until_the_driver_changes(card):
    from pathlib import Path

    marker = Path(cache._marker(0))
    marker.parent.mkdir(parents = True)
    marker.write_text("")
    cache.build_beside_download(0, lambda: True)
    _settled()
    assert card.jobs == []
    card.driver[0] = "620.85.02"
    cache.build_beside_download(0, lambda: True)
    assert card.started.wait(10)


@pytest.mark.parametrize("ends", ["the load", "the download"])
def test_the_child_leaves_the_card(card, ends):
    going = [True]
    cache.build_beside_download(0, lambda: going[0])
    assert card.started.wait(10)
    if ends == "the load":
        prebuild.end_beside_download()
    else:
        going[0] = False
    _settled()
    assert card.child.kills == 1


@pytest.mark.parametrize(
    "change",
    ["older driver", "older card", "another build", "no cache", "cache off", "off", "AMD"],
)
def test_other_cards_drivers_and_builds_need_nothing(card, monkeypatch, change):
    if change == "older driver":
        monkeypatch.setattr(torch._C, "_cuda_getDriverVersion", lambda: 13020, raising = False)
    elif change == "older card":
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (8, 9))
    elif change == "another build":
        monkeypatch.setattr(torch.version, "cuda", "13.2")
    elif change == "no cache":
        monkeypatch.delenv("CUDA_CACHE_PATH")
    elif change == "cache off":
        monkeypatch.setenv("CUDA_CACHE_DISABLE", "1")
    elif change == "off":
        monkeypatch.setenv(cache.ENV, "0")
    else:
        monkeypatch.setattr(cache, "is_rocm_torch", lambda torch: True)
    assert cache.build_beside_download(0, lambda: True) is None
    assert card.jobs == []


def test_every_operation_runs(tmp_path):
    with torch.inference_mode():
        operations = cache._operations(torch, "cpu")
        failed = []
        for i, operation in enumerate(
            operations[:-5]
        ):  # the last five name attention kernels of CUDA
            try:
                operation()
            except Exception as exc:  # noqa: BLE001
                failed.append((i, repr(exc)[:200]))
        operations[-1]()
    assert failed == []


def test_the_child_leaves_its_marker(monkeypatch, tmp_path):
    def broken():
        raise RuntimeError("not on this card")

    done = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda index: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        cache, "_operations", lambda torch, device: [broken, lambda: done.append(1)]
    )
    marker = tmp_path / "cuda" / "ops" / "x.done"
    cache._child_entry({"device": 0, "marker": str(marker)})
    assert done == [1] and marker.exists()
