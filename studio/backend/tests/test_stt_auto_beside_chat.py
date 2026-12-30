# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""On Auto a voice model that does not fit beside the loaded chat model runs on the CPU (#28297)."""

import os
import sys
import types
from dataclasses import replace

import pytest

from core.inference import gpu_residency, llama_cpp
from core.inference import stt_audiocpp_sidecar as audiocpp
from core.inference import stt_ggml_sidecar as ggml
from core.inference import stt_mtmd_sidecar as mtmd
from core.inference import stt_sidecar as transformers_stt
from routes import training_vram
from test_audio_cpp_models import _gguf_bytes, _put, _snapshot, hub  # noqa: F401

_VOICE_MIB = 640


class _Process:
    pid = 4242

    def poll(self):
        return None

    def terminate(self):
        pass

    def kill(self):
        pass

    def wait(self, timeout = None):
        return 0


@pytest.fixture
def card(monkeypatch):
    """A 16 GB card that Qwen4 filled with its expert cache."""
    state = {"free": 1700, "chat": True, "loading": False, "filled": True}

    def rows():
        free = state["free"]() if callable(state["free"]) else state["free"]
        if free is None:
            return None, "probe_error"
        return {0: free if isinstance(free, dict) else {"free_mib": free}}, None

    server = types.SimpleNamespace(
        is_active = True,
        _launched_argv = ["llama-server", "--fit", "on", "--fit-target", "1728"],
        _weights_left_the_gpu = lambda: state["filled"],
        _child_gpu_physical_ids = None,
    )
    state["server"] = server
    monkeypatch.setattr(sys, "platform", "win32" if os.name == "nt" else "linux")
    monkeypatch.setattr("utils.hardware.hardware.get_parent_visible_gpu_ids", lambda: [0, 1])
    monkeypatch.setattr(gpu_residency, "_free_mib_by_gpu", rows)
    monkeypatch.setattr(llama_cpp, "_serving_backends_snapshot", lambda: [server])
    monkeypatch.setattr(
        training_vram,
        "summarize_resident_chat",
        lambda: {"any": state["chat"], "loading": state["loading"]},
    )
    monkeypatch.delenv("UNSLOTH_AUDIO_DEVICE", raising = False)
    monkeypatch.setattr("core.inference.audio_device.stt_device_default", lambda: "auto")
    return state


@pytest.fixture(params = ["audio.cpp", "whisper.cpp", "llama-server", "transformers"])
def voice(request, card, monkeypatch, tmp_path):
    """(load, sidecar, devices of the starts so far) of one engine."""
    weights = tmp_path / "voice.gguf"
    weights.write_bytes(b"0")
    os.truncate(weights, _VOICE_MIB << 20)
    started = []

    if request.param == "audio.cpp":
        folder = "Moonshine-Streaming-GGUF"
        snap = _snapshot(request.getfixturevalue("hub"))
        _put(
            snap,
            f"{folder}/moonshine-streaming-tiny-q8_0.gguf",
            _gguf_bytes(family = "moonshine_asr"),
        )

        def start(model, path, *, force_cpu, **kwargs):
            started.append("cpu" if force_cpu else "gpu")
            return types.SimpleNamespace(
                backend = "cpu" if force_cpu else "vulkan", alive = lambda: True, stop = lambda: None
            )

        monkeypatch.setattr(audiocpp, "ensure_engine_available", lambda: "audiocpp_server")
        monkeypatch.setattr(audiocpp, "runtime_runs_on_cpu", lambda: False)
        monkeypatch.setattr(audiocpp.AudioCppServer, "start", start)
        module, name = audiocpp, f"audio-cpp/audio.cpp-gguf/{folder}"
        sidecar = audiocpp.AudioCppSttSidecar()
        monkeypatch.setattr(sidecar, "_ensure_model_downloaded", lambda entry: str(weights))
    elif request.param == "transformers":
        module, name = transformers_stt, "small"
        sidecar = module.WhisperSttSidecar()
        monkeypatch.setattr(module, "ensure_stt_available", lambda **kwargs: None)
        monkeypatch.setattr(
            module,
            "_pick_device",
            lambda preference = None: (
                ("cpu", "float32") if preference == "cpu" else ("cuda", "float16")
            ),
        )
        monkeypatch.setattr(
            sidecar,
            "_ensure_model_downloaded",
            lambda *args, **kwargs: types.SimpleNamespace(path = tmp_path, is_mlx = False),
        )
        monkeypatch.setattr(
            sidecar,
            "_build_model",
            lambda path, device, *rest: started.append("cpu" if device == "cpu" else "gpu")
            or types.SimpleNamespace(close = lambda: True),
        )
    else:

        def popen(command, *args, **kwargs):
            on_cpu = "--no-gpu" in command or "--no-mmproj-offload" in command
            started.append("cpu" if on_cpu else "gpu")
            return _Process()

        if request.param == "whisper.cpp":
            module, name, sidecar = ggml, "small", ggml.GgmlSttSidecar()
            monkeypatch.setattr(module, "ensure_engine_available", lambda: "whisper-server")
            monkeypatch.setattr(module, "_whisper_server_child_env", lambda binary: {})
            monkeypatch.setattr(module, "_supports_request_path", lambda binary: False)
            monkeypatch.setattr(module, "_cached_model_path", lambda model: str(weights))
        else:
            module, name, sidecar = mtmd, "qwen3-asr-0.6b", mtmd.MtmdSttSidecar()
            monkeypatch.setattr(module, "ensure_engine_available", lambda: "llama-server")
            monkeypatch.setattr(module, "_llama_server_child_env", lambda binary: {})
            monkeypatch.setattr(
                sidecar, "_ensure_model_downloaded", lambda model: (str(weights), str(weights))
            )
            monkeypatch.setattr(sidecar, "_read_server_context", lambda *args, **kwargs: 4096)
            monkeypatch.setattr(
                llama_cpp.LlamaCppBackend, "probe_server_capabilities", lambda binary: {}
            )
        monkeypatch.setattr(module.subprocess, "Popen", popen)
        monkeypatch.setattr(module, "adopt_pid", lambda pid: None)
        monkeypatch.setattr(module, "forget_pid", lambda pid: None)
        monkeypatch.setattr(sidecar, "_wait_for_server", lambda *args, **kwargs: True)
    monkeypatch.setattr(module, "_training_active", lambda: False)
    yield (lambda device = "auto": sidecar.load(name, device = device)), sidecar, started
    sidecar.unload()


def test_auto_leaves_the_card_to_the_chat_model_that_filled_it(voice, card):
    load, sidecar, started = voice
    load()
    assert started == ["cpu"] and sidecar.yielded_gpu is True
    # Kept there: a second look would reload the voice model between two dictations.
    load()
    load(None)
    assert started == ["cpu"]


def test_a_choice_by_hand_wins(voice):
    load, sidecar, started = voice
    load("gpu")
    assert started == ["gpu"] and sidecar.yielded_gpu is False


def test_a_choice_by_hand_moves_a_voice_model_auto_kept_off_the_card(voice):
    load, sidecar, started = voice
    load()
    load("gpu")
    assert started == ["cpu", "gpu"] and sidecar.yielded_gpu is False


@pytest.mark.parametrize(
    "change",
    [
        {"chat": False},
        {"filled": False, "free": 9000},
        {"filled": False, "free": None},
        {"free": {"unified": True}},
        {"free": {"free_mib": 100, "apu_pool": True}},
        {"free": {"unified": True}, "loading": True},
    ],
    ids = ["no chat model", "room for both", "unreadable", "unified", "APU", "unified, loading"],
)
def test_auto_keeps_the_gpu(voice, card, change):
    load, sidecar, started = voice
    card.update(change)
    load()
    assert started == ["gpu"] and sidecar.yielded_gpu is False


def test_the_voice_model_being_replaced_counts_as_room(voice, card):
    load, sidecar, started = voice
    card.update(filled = False, free = lambda: 100 if sidecar.loaded_model else 9000)
    load()
    sidecar._model_id = "another"
    if hasattr(sidecar, "_model"):
        sidecar._model = types.SimpleNamespace(id = "another")
    assert sidecar.loaded_model
    load()
    assert started == ["gpu", "gpu"]


@pytest.mark.parametrize("voice", ["audio.cpp"], indirect = True)
@pytest.mark.parametrize(("timestamps", "device"), [(False, "gpu"), (True, "cpu")])
def test_the_timestamp_aligner_needs_room_too(
    voice, card, monkeypatch, tmp_path, timestamps, device
):
    _, sidecar, started = voice
    aligner = tmp_path / "aligner.gguf"
    aligner.write_bytes(b"0")
    os.truncate(aligner, _VOICE_MIB << 20)
    session = {audiocpp.QWEN3_ALIGNER.session_option: str(aligner)}
    monkeypatch.setattr(audiocpp, "_ALIGNED_FAMILIES", {"moonshine_asr"})
    monkeypatch.setattr(sidecar, "_ensure_aligner_downloaded", lambda *args: None)
    monkeypatch.setattr(
        sidecar,
        "_with_aligner",
        lambda entry: replace(entry, model_options = {"session_options": session}),
    )
    card.update(filled = False, free = 1728 + _VOICE_MIB + 1024)
    sidecar.load(
        "audio-cpp/audio.cpp-gguf/Moonshine-Streaming-GGUF",
        device = "auto",
        timestamps = timestamps,
    )
    assert started == [device]


def test_a_chat_model_still_loading_counts_as_filling_the_card(voice, card):
    load, _, started = voice
    card.update(free = 9000, filled = False, loading = True)
    load()
    assert started == ["cpu"]


def test_what_the_chat_server_keeps_free_is_not_room(voice, card):
    load, _, started = voice
    card["filled"] = False
    # Enough for the voice model alone, not beside the 1,728 MiB the server's prompt buffers grow into.
    card["free"] = 2 * _VOICE_MIB + 1024 + 1000
    load()
    assert started == ["cpu"]


def test_apple_keeps_the_gpu(card, monkeypatch, tmp_path):
    from core.inference.audio_device import stt_auto_yields_gpu

    assert stt_auto_yields_gpu("auto", tmp_path) is True
    monkeypatch.setattr(sys, "platform", "darwin")
    assert stt_auto_yields_gpu("auto", tmp_path) is False


@pytest.mark.parametrize(("chat_gpus", "device"), [((1,), "gpu"), ((0,), "cpu"), ((0, 1), "cpu")])
def test_only_a_chat_model_on_the_voice_models_own_card_counts(voice, card, chat_gpus, device):
    load, _, started = voice
    card["server"]._child_gpu_physical_ids = chat_gpus
    card["free"] = 9000
    load()
    assert started == [device]
