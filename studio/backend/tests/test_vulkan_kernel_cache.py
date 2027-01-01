# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import core.inference.llama_cpp as lc  # noqa: E402
from utils import binary_scan  # noqa: E402
from utils.paths import storage_roots  # noqa: E402

_DIR, _SWITCH = "GGML_VK_KERNEL_CACHE_DIR", "UNSLOTH_VULKAN_KERNEL_CACHE"
# The bytes around the name in real files. Windows reads the folder with _wgetenv: UTF-16, nowhere in single bytes.
_REAL = {
    "ggml-vulkan.dll": b"b\0\0\0" + _DIR.encode("utf-16-le") + b"\0\0*\0\0\0ba",
    "libggml-vulkan.so": b"x\0" + _DIR.encode() + b"\0",
}


@pytest.mark.parametrize("lib", _REAL)
@pytest.mark.parametrize(
    "env, marker, on",
    [
        ({}, True, True),
        ({_SWITCH: "1"}, True, True),
        ({_SWITCH: "0"}, True, False),
        ({_SWITCH: "off"}, True, False),
        ({}, False, False),  # an older build
        ({_DIR: "/mine"}, True, False),  # the user's own folder stays
        ({_DIR: ""}, True, False),
    ],
)
def test_the_build_and_the_user_decide(tmp_path, monkeypatch, lib, env, marker, on):
    (tmp_path / lib).write_bytes(_REAL[lib] if marker else b"x\0")
    monkeypatch.setattr(lc, "_llama_lib_dir", lambda b: tmp_path)
    monkeypatch.setattr(storage_roots, "cache_root", lambda: tmp_path / "cache")
    got = lc._vulkan_kernel_cache_dir(env, "/x/llama-server")
    assert got == (str(tmp_path / "cache" / "vulkan-kernels") if on else None)


@pytest.mark.parametrize("name, on", [(_DIR + "\0", True), (_DIR + "_OLD\0", False), (_DIR, False)])
def test_only_the_whole_name_counts_and_the_dll_is_read_once(tmp_path, monkeypatch, name, on):
    (tmp_path / "ggml-vulkan.dll").write_bytes(b"MZ" + name.encode("utf-16-le"))
    monkeypatch.setattr(lc, "_llama_lib_dir", lambda b: tmp_path)
    binary_scan.map_counts.clear()
    assert (lc._vulkan_kernel_cache_dir({}, "llama-server.exe") is not None) == on
    assert list(binary_scan.map_counts.values()) == [1]


def test_no_server_no_change():
    assert lc._vulkan_kernel_cache_dir({}, None) is None


@pytest.mark.parametrize(
    "home", ["/tmp/launch_plan_a1/vulkan-linux/home2", "/x/launch_plan_b2/home"]
)
def test_the_launch_table_names_no_folder_of_the_run(home):
    from _launch_plan_harness import summary
    row = {
        "argv": ["llama-server", "-c", "4096"],
        "env_added": {_DIR: home + "/studio/cache/vulkan-kernels"},
    }
    assert summary(row).endswith("env=%s=@HOME@/studio/cache/vulkan-kernels" % _DIR)


_RTX = "NVIDIA GeForce RTX 5090"
_RADEON = "AMD Radeon(TM) 8060S Graphics"


@pytest.mark.parametrize(
    "cards, argv, env, only",
    [
        ([(_RTX, False)], [], {}, True),
        ([(_RADEON, True)], [], {}, False),
        ([(_RTX, False), (_RADEON, True)], [], {}, True),
        ([(_RTX, False), (_RADEON, False)], [], {}, False),
        ([(_RTX, False), (_RADEON, False)], ["--device", "Vulkan0"], {}, True),
        ([(_RTX, False), (_RADEON, True)], ["--device", "Vulkan1"], {}, False),
        ([(_RTX, False), (_RADEON, True)], [], {"LLAMA_ARG_DEVICE": "Vulkan1"}, False),
        ([(_RTX, False)], ["--device", "none"], {}, False),
        ([("NVIDIA RTX Spark N1X", True)], [], {}, True),
        ([], [], {}, False),
    ],
)
def test_which_launches_use_nvidia_cards_only(cards, argv, env, only):
    devices = [dict(index = i, name = n, is_igpu = igpu) for i, (n, igpu) in enumerate(cards)]
    assert lc._vulkan_launch_is_nvidia_only(["llama-server", *argv], env, devices) == only


@pytest.mark.parametrize(
    "platform, card, on",
    [
        ("win32", _RTX, False),
        ("win32", _RADEON, True),
        ("linux", _RTX, False),
        ("linux", _RADEON, True),
    ],
)
def test_nvidia_starts_without_the_folder(tmp_path, monkeypatch, platform, card, on):
    from .test_vulkan_nvidia_full_card import _child_env

    monkeypatch.setattr(lc, "_vulkan_kernel_cache_dir", lambda env, binary: "the-folder")
    monkeypatch.setattr(sys, "platform", platform)
    if platform == "linux" and not hasattr(os, "uname"):  # the test itself runs on Windows
        uname = SimpleNamespace(release = "6.8.0", machine = "x86_64")
        monkeypatch.setattr(os, "uname", lambda: uname, raising = False)
    env = _child_env(tmp_path, monkeypatch, names = (card,), weights_gb = 12)
    assert env.get(_DIR) == ("the-folder" if on else None)


def _whisper(binary):
    from core.inference.stt_ggml_sidecar import _whisper_server_child_env
    return _whisper_server_child_env(binary)


def _launch_env(start, *patches):
    """The environment `start` gives the server it launches."""
    seen = []

    def popen(
        cmd,
        env = None,
        **_,
    ):
        seen.append(env)
        raise RuntimeError("launched")

    with pytest.MonkeyPatch.context() as patch:
        for target, name, value in patches:
            patch.setattr(target, name, value)
        patch.setattr(subprocess, "Popen", popen)
        with pytest.raises(RuntimeError, match = "launched"):
            start()
    return seen[-1]


def _dictation(binary, use_gpu = True):
    from core.inference import stt_mtmd_sidecar as mtmd
    server = mtmd.MtmdSttSidecar(keep_alive_seconds = 0)
    return _launch_env(
        lambda: server.load("qwen3-asr-0.6b", device = "gpu" if use_gpu else "cpu"),
        (mtmd, "ensure_engine_available", lambda: binary),
        (mtmd, "_training_active", lambda: False),
        (mtmd.MtmdSttSidecar, "_ensure_model_downloaded", lambda *_: ("m.gguf", "p.gguf")),
        (lc, "_llama_server_api_key_enabled", lambda: False),
    )


def _prompt_writer(binary, use_gpu = True):
    from core.inference import flux3_prompt_upsampler as writer
    from utils import process_lifetime
    return _launch_env(
        lambda: writer.PromptUpsamplerSidecar()._spawn_server(binary, __file__, None),
        (writer, "_resident_cuda_ordinal", lambda: None),
        (writer, "_accelerator_memory_mib", lambda *_: (90_000, 90_000, "cuda")),
        (writer, "_gpu_unowned", lambda: not use_gpu),
        (writer, "_vulkan_device_args", lambda *_, **__: None),
        (lc, "_llama_server_api_key_enabled", lambda: False),
        (process_lifetime, "spawn_on_lifetime_thread", lambda launch: launch()),
    )


def _embeddings(binary, use_gpu = True):
    from core.rag.embed_llama_server import LlamaServerBackend

    server = LlamaServerBackend.__new__(LlamaServerBackend)
    server._arch_gated_gpu_ids = lambda _binary: []
    return server._build_env(binary, use_gpu = use_gpu)


@pytest.mark.parametrize("server", [_whisper, _dictation, _embeddings, _prompt_writer])
@pytest.mark.parametrize("lib", _REAL)
@pytest.mark.parametrize(
    "vendors, marker, on",
    [
        ({"amd"}, True, True),
        ({"intel"}, True, True),
        (None, True, True),
        ({"nvidia"}, True, False),
        ({"nvidia", "amd"}, True, False),
        ({"amd"}, False, False),
    ],
)
def test_the_helper_servers_share_chats_folder(
    tmp_path, monkeypatch, server, lib, vendors, marker, on
):
    from utils import llama_cpp_path_settings as settings

    monkeypatch.setattr(storage_roots, "cache_root", lambda: tmp_path / "cache")
    monkeypatch.setattr(settings, "host_gpu_vendors", lambda **_: vendors)
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    monkeypatch.delenv(_DIR, raising = False)
    monkeypatch.delenv(_SWITCH, raising = False)
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"x")
    (tmp_path / lib).write_bytes(_REAL[lib] if marker else b"x\0")
    got = server(str(binary)).get(_DIR)
    assert got == (str(tmp_path / "cache" / "vulkan-kernels") if on else None)


@pytest.mark.parametrize("server", [_dictation, _embeddings, _prompt_writer])
def test_a_helper_server_on_the_cpu_gets_no_folder(tmp_path, monkeypatch, server):
    from utils import llama_cpp_path_settings as settings

    monkeypatch.setattr(lc, "_vulkan_kernel_cache_dir", lambda env, binary: "the-folder")
    monkeypatch.setattr(settings, "host_gpu_vendors", lambda **_: {"amd"})
    monkeypatch.delenv(_DIR, raising = False)
    binary = str(tmp_path / "llama-server")
    assert server(binary).get(_DIR) == "the-folder"
    assert _DIR not in server(binary, use_gpu = False)


@pytest.mark.skipif(sys.platform != "linux", reason = "reads /sys/class/drm")
@pytest.mark.parametrize("vendor, on", [("0x10de", False), ("0x1002", True)])
def test_a_card_hidden_from_cuda_still_counts(tmp_path, monkeypatch, vendor, on):
    from utils import llama_cpp_path_settings as settings

    device = tmp_path / "card0" / "device"
    device.mkdir(parents = True)
    (device / "vendor").write_text(vendor)
    monkeypatch.setattr(settings, "_DRM_ROOT", str(tmp_path))
    monkeypatch.setattr(settings.os.path, "isdir", lambda path: False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(lc, "_vulkan_kernel_cache_dir", lambda env, binary: "the-folder")
    assert (_DIR in lc.keep_vulkan_kernels({}, "llama-server")) == on


@pytest.mark.parametrize(
    "kind, backend, force_cpu, vendors, on",
    [
        ("slim", "vulkan", False, {"amd"}, True),
        ("slim", "vulkan", False, {"nvidia"}, False),
        ("slim", "vulkan", True, {"amd"}, False),
        ("slim", "cuda", False, None, False),
        (None, "vulkan", False, {"amd"}, False),
    ],
)
def test_the_audio_server_on_llama_cpps_vulkan_library_shares_chats_folder(
    tmp_path, monkeypatch, kind, backend, force_cpu, vendors, on
):
    from types import SimpleNamespace

    from core.inference import audio_cpp_server as srv
    from utils import llama_cpp_path_settings as settings

    monkeypatch.setattr(lc, "_vulkan_kernel_cache_dir", lambda env, binary: "the-folder")
    monkeypatch.setattr(settings, "host_gpu_vendors", lambda **_: vendors)
    monkeypatch.setattr(srv, "managed_audio_cpp_dir", lambda: tmp_path)
    monkeypatch.setattr(srv, "_child_home_dir", lambda: tmp_path / "home")
    monkeypatch.setattr(srv, "vulkan_amd_device", lambda binary: None)
    monkeypatch.delenv(_DIR, raising = False)
    monkeypatch.delenv("UNSLOTH_AUDIO_CPP_BACKEND", raising = False)
    (tmp_path / srv.INSTALL_RECORD).write_text(
        json.dumps({"install_kind": kind, "backend": backend}), encoding = "utf-8"
    )
    model = SimpleNamespace(id = "kokoro", family = "kokoro", server_task = "tts", model_options = {})
    env = _launch_env(
        lambda: srv.AudioCppServer._start_on(
            str(tmp_path / srv.BINARY_NAME),
            model,
            "m.gguf",
            force_cpu = force_cpu,
            cancel_event = None,
            on_process = None,
        )
    )
    assert env.get(_DIR) == ("the-folder" if on else None)
