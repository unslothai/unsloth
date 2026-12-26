# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A load on a Windows PC whose Radeon shares the RAM frees file cache pages first, and only then and only as needed."""

from __future__ import annotations

import inspect
import os
import sys
import threading
import time
import types

import pytest

from core.inference import windows_free_pages as W


@pytest.fixture
def pc(monkeypatch, tmp_path):
    """A faked PC: free pages rise when a cached file is dropped or memory is taken and given back."""
    state = types.SimpleNamespace(free = 100, available = 100_000, commit = 120_000, dropped = [], taken = [])
    monkeypatch.setattr(W.sys, "platform", "win32")
    monkeypatch.delenv(W.FREE_PAGES_ENV, raising = False)
    monkeypatch.setattr(W, "free_pages_mib", lambda: state.free)
    monkeypatch.setattr(W, "_memory_status_mib", lambda: (state.available, state.commit))
    monkeypatch.setattr(W, "_MIN_FILE_BYTES", 10)

    def drop(path):
        state.dropped.append(os.path.basename(path))
        state.free += 10_000
        return True

    def take(mib, stopped = lambda: False):
        state.taken.append(mib)
        state.free = max(state.free, mib)
        return mib

    monkeypatch.setattr(W, "drop_from_file_cache", drop)
    monkeypatch.setattr(W, "_take_and_give_back", take)
    import utils.hf_cache_settings as H

    monkeypatch.setattr(H, "active_hf_hub_cache", lambda: str(tmp_path))

    def add(
        repo,
        name,
        size = 20,
    ):
        blobs = tmp_path / ("models--" + repo.replace("/", "--")) / "blobs"
        blobs.mkdir(parents = True, exist_ok = True)
        (blobs / name).write_bytes(b"x" * size)

    state.add = add
    return state


def test_enough_free_pages_change_nothing(pc):
    pc.free = 30_000
    pc.add("other/model", "a")
    assert W.make_room(20_000, ("my/model",)) is None
    assert not pc.dropped and not pc.taken


def test_almost_enough_is_enough(pc):
    pc.free = 24_000
    assert W.make_room(20_000, ()) is None and not pc.taken
    pc.free = 23_000
    assert W.make_room(20_000, ())["taken_mib"] == 25_000


def test_files_of_other_models_go_first_and_only_as_many_as_needed(pc):
    pc.add("other/model", "big", 40)
    pc.add("other/model", "small", 30)
    pc.add("third/model", "smaller", 20)
    pc.add("my/model", "mine", 50)
    pc.add("my/model-FP8", "mine_too", 50)
    pc.add("other/model", "tiny", 5)
    pc.add("other/model", "half.incomplete", 60)
    done = W.make_room(12_000, ("My/Model",))
    assert pc.dropped == ["big", "small"] and not pc.taken
    assert done["free_after_mib"] >= done["want_mib"] == 15_000


def test_the_rest_is_taken_from_the_file_cache_and_given_back(pc):
    pc.add("other/model", "a")
    done = W.make_room(40_000, ())
    assert pc.dropped == ["a"] and pc.taken == [50_000] == [done["want_mib"]]


@pytest.mark.parametrize("field", ["available", "commit"])
def test_other_programs_keep_their_memory(pc, field):
    """Never more than what is available, less the reserve: beyond that Windows would page other programs out."""
    setattr(pc, field, 20_000)
    W.make_room(40_000, ())
    assert pc.taken == [20_000 - W._RESERVE_MIB]
    pc.taken.clear()
    pc.free = 100
    setattr(pc, field, W._RESERVE_MIB)
    assert W.make_room(40_000, ()) is None and not pc.taken


@pytest.mark.parametrize("why", ["linux", "switch", "no reading", "no need", "error"])
def test_nothing_happens(pc, monkeypatch, why):
    need = 40_000
    if why == "linux":
        monkeypatch.setattr(W.sys, "platform", "linux")
    elif why == "switch":
        monkeypatch.setenv(W.FREE_PAGES_ENV, "0")
    elif why == "no reading":
        monkeypatch.setattr(W, "free_pages_mib", lambda: None)
    elif why == "no need":
        need = None
    else:
        monkeypatch.setattr(W, "_memory_status_mib", lambda: 1 / 0)
    assert W.make_room(need, ()) is None and not pc.taken


def test_only_a_radeon_that_shares_the_ram(pc, monkeypatch):
    from core.inference import host_pinning

    plan = types.SimpleNamespace(estimates = {"resident_required_mib": 8_000})
    monkeypatch.setattr(host_pinning, "rocm_is_integrated", lambda device: False)
    assert W.make_room_for_load(plan, "cuda:0", ()) is None
    monkeypatch.setattr(host_pinning, "rocm_is_integrated", lambda device: True)
    assert W.make_room_for_load(plan, "cuda:0", ())["want_mib"] == 10_000
    pc.free = 100
    assert W.make_room_for_load(16_000.0, "cuda:0", ())["want_mib"] == 20_000
    assert W.make_room_for_load(types.SimpleNamespace(), "cuda:0", ()) is None


def test_files_of_a_model_in_use_stay_cached(pc, monkeypatch):
    """The chat server, a second slot, the Transformers chat model and the other image and video engines."""
    ns = types.SimpleNamespace
    llama = ns(is_active = True, gguf_path = "C:\\hub\\models--Chat--GGUF\\snapshots\\1\\m-Q4.gguf")
    idle = ns(is_active = False, gguf_path = "C:\\hub\\models--Old--GGUF\\snapshots\\1\\m.gguf")
    engines = {
        "llama_cpp": ns(_serving_backends_snapshot = lambda: [llama, idle]),
        "orchestrator": ns(_inference_backend = ns(active_model_name = "chat/transformers")),
        "model_slots": ns(resident = lambda: [ns(orchestrator = ns(active_model_name = "chat/second"))]),
        "sd_cpp_backend": ns(
            _sd_cpp_backend = ns(
                _state = ns(repo_id = "sd/dit", base_repo = None), loaded_repo_ids = lambda: ("sd/vae",)
            )
        ),
        "diffusion": ns(
            _diffusion_backend = ns(_state = ns(repo_id = "image/dit", base_repo = "image/base"))
        ),
        "diffusion_worker": ns(
            _worker_backend = ns(
                status = lambda: {"repo_id": "worker/dit", "base_repo": "worker/base"},
                loading_repo_ids = lambda: ("worker/next",),
            )
        ),
        "video": ns(_backend = ns(_state = None, loaded_repo_ids = lambda: 1 / 0)),
    }
    for name, module in engines.items():
        monkeypatch.setitem(sys.modules, "core.inference." + name, module)
    held = [
        "Chat/GGUF",
        "chat/transformers",
        "chat/second",
        "sd/dit",
        "sd/vae",
        "image/dit",
        "image/base",
        "worker/dit",
        "worker/base",
        "worker/next",
    ]
    for index, repo in enumerate(held):
        pc.add(repo, f"held{index}", 40)
    pc.add("old/gguf", "idle", 30)
    pc.add("other/model", "other", 20)
    W.make_room(40_000, ("my/model",))
    assert pc.dropped == ["idle", "other"]
    monkeypatch.setitem(
        sys.modules, "core.inference.video", ns()
    )  # an engine that cannot be read hides no other
    assert len(W.models_in_use()) == len(held)


def test_the_loads_own_mirror_and_hosted_files_stay_cached(pc, monkeypatch):
    """MiniMax-H3 is asked for by its upstream name and read from the mirror and the hosted INT8 repo."""
    from core.inference import video

    backend = video.VideoBackend()
    backend._loading = types.SimpleNamespace(
        repo_id = "MiniMaxAI/MiniMax-H3",
        base_repo = "MiniMaxAI/MiniMax-H3",
        asset_repos = ("hosted/encoder",),
        error = None,
    )
    monkeypatch.setattr(video, "_backend", backend)
    pc.add("unsloth/MiniMax-H3", "mirror", 40)
    pc.add("hosted/encoder", "encoder", 30)
    pc.add("other/model", "other", 20)
    W.make_room(40_000, ("MiniMaxAI/MiniMax-H3",))
    assert pc.dropped == ["other"]


def test_files_of_a_cache_without_symlinks_are_found(pc, tmp_path):
    pc.add("other/model", "blob", 40)
    snapshot = tmp_path / "models--other--model" / "snapshots" / "1" / "transformer"
    snapshot.mkdir(parents = True)
    (snapshot / "copied").write_bytes(b"x" * 30)
    (snapshot / "linked").symlink_to(tmp_path / "models--other--model" / "blobs" / "blob")
    W.make_room(40_000, ())
    assert pc.dropped == ["blob", "copied"]


def test_what_other_programs_took_meanwhile_is_left_to_them(pc, monkeypatch):
    pc.add("other/model", "a")
    readings = iter([(100_000, 100_000), (30_000, 100_000)])
    monkeypatch.setattr(W, "_memory_status_mib", lambda: next(readings))
    W.make_room(40_000, ())
    assert pc.taken == [30_000 - W._RESERVE_MIB]


def test_a_second_load_waits_for_the_first_and_can_be_stopped(pc):
    asked = []
    with W._ROOM_LOCK:
        assert W.make_room(40_000, (), None, lambda: asked.append(1) or len(asked) > 1) is None
    assert len(asked) == 2 and not pc.taken
    assert W.make_room(40_000, ())["taken_mib"] == 50_000 and not W._ROOM_LOCK.locked()


@pytest.fixture
def ram(monkeypatch):
    import weakref

    import numpy as np

    state = types.SimpleNamespace(
        held = 0, freed = 0, alive = [], threads = [], refuse_after = None, full_after = None
    )
    empty = np.empty

    def freed():
        state.held -= 1
        state.freed += 1
        state.alive.append(any(t.is_alive() for t in state.threads))

    def take(size, dtype):
        if state.held == state.full_after:
            raise MemoryError
        block = empty(size, dtype)
        state.held += 1
        weakref.finalize(block, freed)
        return block

    real = threading.Thread

    def refuse():
        raise RuntimeError("can't start new thread")

    def thread(target, args, daemon):
        late = real(target = lambda: (time.sleep(0.2), target(*args)), daemon = daemon)
        if len(state.threads) == state.refuse_after:
            late.start = refuse
        else:
            state.threads.append(late)
        return late

    monkeypatch.setattr(np, "empty", take)
    monkeypatch.setattr(W, "_BLOCK_BYTES", 1 << 20)
    monkeypatch.setattr(W, "_memory_status_mib", lambda: (100_000, 100_000))
    monkeypatch.setattr(W.threading, "Thread", thread)
    return state


def test_taken_memory_is_given_back(ram):
    assert W._take_and_give_back(32) == 32
    ram.threads.clear()
    assert ram.freed == 32 and not ram.held


def test_what_fits_is_taken_when_memory_runs_out(ram):
    ram.full_after = 5
    assert W._take_and_give_back(32) == 5
    ram.threads.clear()
    assert ram.freed == 5 and not ram.held


def test_memory_is_given_back_only_after_every_thread_ended(ram):
    """No new thread to be had: the ones already touching the memory finish before it is freed."""
    ram.refuse_after = 3
    with pytest.raises(RuntimeError, match = "new thread"):
        W._take_and_give_back(64)
    ram.threads.clear()
    assert ram.freed == 64 and not ram.held and not any(ram.alive)


def test_a_stopped_load_ends_the_step(pc, monkeypatch):
    from core.inference import host_pinning

    monkeypatch.setattr(host_pinning, "rocm_is_integrated", lambda device: True)
    for index in range(4):
        pc.add("other/model", f"f{index}", 40 - index)

    def check():
        if len(pc.dropped) >= 2:
            raise RuntimeError("Diffusion load was cancelled.")

    with pytest.raises(RuntimeError, match = "cancelled"):
        W.make_room_for_load(60_000, "cuda:0", (), None, check = check)
    assert pc.dropped == ["f0", "f1"] and not pc.taken
    pc.free = 90_000
    assert W.make_room_for_load(60_000, "cuda:0", (), None, check = check) is None


@pytest.mark.parametrize("shared", [True, False])
def test_a_minimax_h3_clip_load_makes_room_before_it_reads_weights(pc, monkeypatch, shared):
    """The real load, up to its first weights: 32 against 44 s per step for as long as the model stays loaded."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from core.inference import diffusion_prequant, host_pinning, video
    from core.inference.diffusion_memory import DeviceMemory

    class FirstWeights(Exception):
        pass

    def read(*_args, **_kwargs):
        raise FirstWeights

    pipe = types.SimpleNamespace(
        get_component_spec = lambda name: types.SimpleNamespace(
            pretrained_model_name_or_path = "MiniMaxAI/MiniMax-H3"
        ),
        update_components = lambda **kwargs: None,
        load_components = read,
    )
    diffusers = types.SimpleNamespace(
        ComponentsManager = object,
        ModularPipeline = types.SimpleNamespace(from_pretrained = lambda *a, **k: pipe),
        MiniMaxH3Transformer3DModel = object,
    )
    # The PC of the measured clips: 76.8 GiB for the card, 111 GiB of RAM available, most of it cached files.
    memory = DeviceMemory("rocm", "cuda", "unified_memory", 76_800, 78_600)
    monkeypatch.setattr(video, "settled_snapshot_device_memory", lambda target: memory)
    monkeypatch.setattr(host_pinning, "rocm_is_integrated", lambda device: shared)
    monkeypatch.setattr(
        diffusion_prequant,
        "resolve_prequant_source",
        lambda *a, **k: types.SimpleNamespace(location = "unsloth/MiniMax-H3-FP8"),
    )
    monkeypatch.setattr(diffusion_prequant, "load_prequantized_transformer", read)
    pc.available = 113_000
    pc.add("other/model", "other")
    pc.add("unsloth/MiniMax-H3", "mine")
    pc.add("unsloth/MiniMax-H3-FP8", "mine_too")
    fam = video.detect_video_family("MiniMaxAI/MiniMax-H3")
    with pytest.raises(FirstWeights):
        video.VideoBackend()._load_h3_modular_pipeline(
            diffusers = diffusers,
            torch = torch,
            fam = fam,
            repo_id = fam.base_repo,
            base = fam.base_repo,
            kind = "pipeline",
            dtype = torch.bfloat16,
            device = "cuda",
            hf_token = None,
            memory_mode = None,
            transformer_quant = "int8",
            text_encoder_quant = "int8",
            target = types.SimpleNamespace(device = "cuda", supports_model_cpu_offload = True),
            _base_fetch_repo = "unsloth/MiniMax-H3",
        )
    if not shared:
        assert not pc.dropped and not pc.taken and pc.free == 100
        return
    assert pc.dropped == ["other"]
    # The card's 58.6 GB of weights, times the step's factor.
    assert pc.free == pc.taken[0] and 65_000 < pc.free < 75_000


def test_every_image_load_asks_before_it_reads_weights():
    from core.inference import diffusion, diffusion_minimax_h3_image, video

    source = inspect.getsource(diffusion.DiffusionBackend.load_pipeline)
    assert source.index("make_room_for_load(") < source.index("start_load_prefetch(")
    # Not for the other video models: LTX-2.5 loads took 26 s longer and each clip only about 6 s less.
    assert "make_room_for_load" not in inspect.getsource(video.VideoBackend.load_pipeline)
    # MiniMax-H3 video: again for the clip's own memory, once no file is left to read.
    h3_video = inspect.getsource(video.VideoBackend._load_h3_modular_pipeline)
    assert h3_video.index("_h3_place_whole_set(pipe, device, logger)") < h3_video.index(
        "make_room()\n"
    )
    h3 = inspect.getsource(diffusion_minimax_h3_image.load_minimax_h3_image_pipeline)
    assert h3.index("make_room_for_load(") < h3.index("load_h3_image_text_encoder(")


@pytest.mark.skipif(sys.platform != "win32", reason = "Windows")
def test_on_windows(tmp_path, monkeypatch):
    before = W.free_pages_mib()
    assert before is not None and before >= 0
    available, commit = W._memory_status_mib()
    assert 0 < available and 0 < commit
    path = tmp_path / "weights.bin"
    data = os.urandom(1 << 20) * 80
    path.write_bytes(data)
    assert W.drop_from_file_cache(str(path)) and path.read_bytes() == data
    assert not W.drop_from_file_cache(str(tmp_path / "missing"))
    monkeypatch.setattr(W, "_RESERVE_MIB", 0)
    assert W._take_and_give_back(512) == 512
    calls = []
    assert W._take_and_give_back(8192, lambda: calls.append(1) or True) < 8192 and len(calls) == 1
