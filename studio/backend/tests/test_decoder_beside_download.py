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
REAL_HUB = D.hub_cache_dir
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
    monkeypatch.setattr(prebuild, "_BUILT", [])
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
    assert job["dtype"] == "bfloat16" and job["shape"] == [1, 32, 80, 80]
    assert "_class_name" not in job["config"] and job["marker"] == str(card.marker)


@pytest.mark.parametrize(
    "name, config, shape",
    [
        ("AutoencoderKLFlux2", {"latent_channels": 32}, [1, 32, 80, 80]),
        ("AutoencoderKL", {"latent_channels": 16}, [1, 16, 64, 64]),
        ("AutoencoderKLQwenImage21", {"z_dim": 64}, [1, 64, 1, 64, 64]),
    ],
)
def test_only_the_decoder_that_needs_it_gets_the_larger_latent(name, config, shape):
    assert prebuild._latent_shape(name, config) == shape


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


def test_every_caller_returns_only_when_the_child_is_gone(card):
    _write_config(card.hub)
    _start()
    assert card.started.wait(10)
    go, killing = threading.Event(), threading.Event()

    def kill():
        killing.set()
        go.wait(10)
        card.child.alive = False

    card.child.kill = kill
    alive = []
    ends = [
        threading.Thread(
            target = lambda: (prebuild.end_beside_download(), alive.append(card.child.alive))
        )
        for _ in range(2)
    ]
    for end in ends:
        end.start()
        assert killing.wait(10)
    ends[1].join(0.3)
    assert alive == []
    go.set()
    for end in ends:
        end.join(10)
    assert alive == [False, False]


def test_a_claim_during_the_start_still_finds_the_child(card, monkeypatch):
    spawn, starting, go = prebuild._spawn, threading.Event(), threading.Event()

    def slow(job, logger):
        starting.set()
        go.wait(10)
        return spawn(job, logger)

    monkeypatch.setattr(prebuild, "_spawn", slow)
    _write_config(card.hub)
    _start()
    assert starting.wait(10)
    end = threading.Thread(target = prebuild.end_beside_download)
    end.start()
    end.join(0.3)
    assert end.is_alive()
    go.set()
    end.join(10)
    assert card.jobs and not card.child.alive


def test_the_chosen_model_folder_is_searched(card, monkeypatch, tmp_path):
    from utils.hf_cache_settings import media_hub_cache

    monkeypatch.setattr(D, "hub_cache_dir", REAL_HUB)
    _write_config(tmp_path / "other" / "hub")
    with media_hub_cache(tmp_path / "other" / "hub"):
        _start()
    assert card.started.wait(10)


def test_kernels_of_an_earlier_start_get_no_helper_after_the_load(card, monkeypatch):
    _write_config(card.hub)
    card.marker.write_text("x")
    _start()
    _settled()
    (built,) = prebuild._BUILT
    monkeypatch.setattr(prebuild, "plan", lambda pipe: dict(built))
    assert not prebuild.maybe_kick(object(), types.SimpleNamespace(hit = False))
    assert card.jobs == []


def test_a_toolkit_installed_since_needs_new_kernels(monkeypatch, tmp_path):
    from torch.utils import cpp_extension

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (8, 9))
    paths = {}
    for home in (None, str(tmp_path / "cuda")):
        monkeypatch.setattr(cpp_extension, "CUDA_HOME", home)
        for owner in ("download", "video"):
            paths.setdefault(owner, set()).add(prebuild._marker_path({"owner": owner, "device": 0}))
    assert len(paths["download"]) == 2 and len(paths["video"]) == 1


def test_a_finished_child_is_not_repeated_after_the_load(card, monkeypatch):
    _write_config(card.hub)
    _start()
    assert card.started.wait(10)
    card.marker.write_text("x")
    card.child.alive = False
    _settled()
    loaded = {**card.jobs[0], "config": {**card.jobs[0]["config"], "layers_per_block": 2}}
    monkeypatch.setattr(prebuild, "plan", lambda pipe: dict(loaded))
    missed = types.SimpleNamespace(hit = False)
    assert not prebuild.maybe_kick(object(), missed)
    assert len(card.jobs) == 1
    # the same class in another size still gets its own child
    loaded["config"] = {**loaded["config"], "block_out_channels": [96, 192, 384, 384]}
    assert prebuild.maybe_kick(object(), missed)
    assert len(card.jobs) == 2


def _backend_start(
    monkeypatch,
    device = "cuda",
    **kwargs,
):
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
        types.SimpleNamespace(device = device, ordinal = 0, dtype = torch.bfloat16),
        lambda: True,
        (REPO,),
        **kwargs,
    )
    return calls


def test_both_kinds_of_kernels_start_with_the_download(monkeypatch):
    assert [name for name, _ in _backend_start(monkeypatch)] == ["attention", "decoder"]
    assert [name for name, _ in _backend_start(monkeypatch, int8 = False)] == ["decoder"]
    assert _backend_start(monkeypatch, speed_mode = "off") == []


def test_the_attention_kernels_wait_for_the_test_kernels(monkeypatch):
    from core.inference import diffusion_int8_gemm

    busy = [True]
    monkeypatch.setattr(diffusion_int8_gemm, "early_builds_running", lambda index: busy[0])
    (_, attention), _ = _backend_start(monkeypatch)
    assert attention() is None
    busy[0] = False
    assert attention() is True


@pytest.mark.parametrize("device", ["cpu", "mps", "xpu"])
def test_without_an_nvidia_card_nothing_starts(monkeypatch, device):
    assert _backend_start(monkeypatch, device = device) == []


@pytest.mark.parametrize("gone", ["cancelled", "another load"])
def test_cancel_or_another_model_ends_the_page_downloads_child(monkeypatch, tmp_path, gone):
    """The closure that the page's download hands to the helpers."""
    from core.inference import page_read_ahead, rocm_bf16

    monkeypatch.setattr(page_read_ahead, "_busy", lambda: "")
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda torch: False)
    monkeypatch.setattr(D, "_engage_imports", lambda speed: None)
    monkeypatch.setattr(D, "_kick_early_probe_prewarm", lambda fam, target: None)
    running, held = [True], []
    monkeypatch.setattr(D, "_picture_downloads", lambda repos: running[0])
    backend = D.DiffusionBackend()
    monkeypatch.setattr(backend, "_target_for_ordinal", lambda fam, ordinal: None)
    monkeypatch.setattr(
        backend,
        "_kernels_beside_download",
        lambda fam, target, downloading, *a: held.append((downloading, D.hub_cache_dir())),
    )
    backend.prepare_beside_download(None, int8 = True, repos = (REPO,), download_dir = str(tmp_path))
    ((downloading, hub),) = held
    assert hub == str(tmp_path / "hub")
    assert downloading() is True
    if gone == "cancelled":
        running[0] = False
    else:
        backend._loading = D._LoadingState(repo_id = "other/model", base_repo = "other/model")
    assert downloading() is False
    backend._loading = None


def test_a_loaded_chat_model_keeps_the_card(monkeypatch):
    calls = _backend_start(monkeypatch)
    monkeypatch.setattr(gpu_arbiter, "residents", lambda: {gpu_arbiter.DIFFUSION: None})
    assert [downloading() for _, downloading in calls] == [True, True]
    monkeypatch.setattr(gpu_arbiter, "residents", lambda: {gpu_arbiter.CHAT: None})
    assert [downloading() for _, downloading in calls] == [False, False]


_KEYS = """
import os, sys
sys.path.insert(0, os.environ["BACKEND"])
from torch._inductor import config
from triton import knobs
from triton.backends.nvidia.compiler import CUDAOptions
from core.inference import diffusion_aot_cache, diffusion_vae_prebuild
if sys.argv[1] == "load":  # what diffusion_speed does before the first decode
    config.emulate_precision_casts = True
    diffusion_aot_cache.pin_triton_libdevice()
elif sys.argv[1] == "child":
    diffusion_vae_prebuild._take_the_loads_libdevice()
print("KEY", CUDAOptions(arch = "sm120").hash())
"""


@pytest.mark.parametrize("toolkit", [True, False])
def test_the_child_keys_its_kernels_as_the_load_does(tmp_path, toolkit):
    """Box of Dec 31: a PC with a CUDA toolkit compiled every decoder kernel a second time."""
    import subprocess
    import sys
    from pathlib import Path

    pytest.importorskip("triton")
    from torch._inductor.runtime import compile_tasks

    if not callable(getattr(compile_tasks, "_set_triton_libdevice_path", None)):
        pytest.skip("this torch never switches Triton's libdevice")
    home = tmp_path / "cuda"
    lib = home / "nvvm" / "libdevice"
    lib.mkdir(parents = True)
    if toolkit:
        (lib / "libdevice.10.bc").write_bytes(b"another build")
    backend = Path(__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if k != "TRITON_LIBDEVICE_PATH"}
    env.update(BACKEND = str(backend), CUDA_HOME = str(home), PYTHONPATH = str(backend))

    def key(mode):
        # a processor build of torch looks for no toolkit by itself
        code = (
            "import os, torch, torch.utils.cpp_extension as ext\n"
            "torch.version.cuda, ext.CUDA_HOME = '13.0', os.environ['CUDA_HOME']\n"
        ) + _KEYS
        r = subprocess.run(
            [sys.executable, "-c", code, mode], env = env, cwd = backend, capture_output = True, text = True
        )
        found = [line for line in r.stdout.splitlines() if line.startswith("KEY ")]
        assert found, r.stdout[-2000:] + r.stderr[-2000:]
        return found[-1]

    assert key("child") == key("load")
    assert (key("load") != key("as Triton ships")) is toolkit
