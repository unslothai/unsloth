# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Hermetic: an sd.cpp video render on Apple Silicon whose text encoder hits a Metal unsupported-op abort is retried
once with the encoder on the CPU: MiniMax-H3 on sd-server and on a real sd-cli subprocess (a fake binary), and the
Cosmos3 restyle sd-server."""

from __future__ import annotations

import os
import stat
import sys
import threading
from pathlib import Path

import pytest

import core.inference.sd_cpp_args as sd_cpp_args
from core.inference import sd_cpp_server as srv
from core.inference import video as video_mod
from core.inference import video_minimax_h3 as h3
from core.inference.sd_cpp_args import SdCppModelFiles, build_sd_cpp_server_command
from core.inference.sd_cpp_engine import SdCppEngine
from core.inference.video import VideoBackend

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_h3_native_server import _params, _Runtime  # noqa: E402
from test_video_restyle import weights  # noqa: E402,F401

_FILES = SdCppModelFiles(
    diffusion_model = "/m/h3.gguf",
    vae = "/m/vae.safetensors",
    audio_vae = "/m/audio_vae.safetensors",
    llm = "/m/te.gguf",
)

# What ggml-metal prints when the encoder graph holds an op the device cannot run (sd.cpp exits on SIGABRT).
_METAL_ABORT_LINES = (
    "[ERROR] ggml_extend.hpp:70   - ggml_metal_op_encode_impl: error: unsupported op 'RMS_NORM'",
    "1   sd-cli   0x00000001044f8df4 ggml_abort + 156",
)
_SERVER_ABORT = (
    "sd-server connection lost during vid_gen poll (process exited, code -6)\nLast output:\n"
    + "\n".join(_METAL_ABORT_LINES)
)


@pytest.fixture
def apple_silicon(monkeypatch):
    monkeypatch.delenv("UNSLOTH_DIFFUSION_SD_CPP_METAL_TE_GPU", raising = False)
    monkeypatch.delenv(h3.H3_NATIVE_SERVER_ENV, raising = False)
    monkeypatch.setattr(sd_cpp_args, "metal_is_paravirtual", lambda: False)
    monkeypatch.setattr(sd_cpp_args, "apple_silicon_machine", lambda: True)
    monkeypatch.setattr(sd_cpp_args, "_metal_te_cpu_latched", False, raising = False)
    monkeypatch.setattr("sys.platform", "darwin")
    assert sd_cpp_args.metal_text_encoder_flags() == []
    return monkeypatch


def _metal_servers(monkeypatch, *, denoiser_aborts = False):
    """Fake sd-server processes that build the real argv; the encoder aborts unless it runs on the CPU."""
    started: list = []

    class _Srv:
        def __init__(self, binary):
            self.binary = binary
            self.alive = False
            self.cmd: list = []

        def start(
            self,
            files,
            *,
            offload = None,
            threads = None,
            env = None,
            extra_args = None,
        ):
            self.cmd = build_sd_cpp_server_command(
                self.binary,
                files,
                host = "127.0.0.1",
                port = 1,
                offload = offload,
                extra_args = extra_args,
            )
            self.alive = True
            started.append(self)

        def is_alive(self):
            return self.alive

        def stop(self):
            self.alive = False

        def vid_gen_accepts(self, features):
            return True

        def vid_gen(
            self,
            payload,
            *,
            on_step = None,
            cancel_event = None,
        ):
            if denoiser_aborts or "--clip-on-cpu" not in self.cmd:
                self.alive = False
                raise RuntimeError(_SERVER_ABORT)
            return b"AVI"

    monkeypatch.setattr(srv, "SdCppServer", _Srv)
    monkeypatch.setattr("core.inference.sd_cpp_engine.is_managed_binary", lambda b: False)
    return started


def _server_render(tmp_path):
    slot = h3.H3NativeServerSlot("/x/sd-server", _FILES, ("--offload-to-cpu",))
    out = VideoBackend._h3_native_server_render(
        None,
        _Runtime(slot),
        _params(),
        output_path = tmp_path / "out.avi",
        on_log = lambda line: None,
        cancel = threading.Event(),
    )
    return slot, out


def test_a_metal_encoder_abort_restarts_sd_server_with_the_encoder_on_the_cpu(
    apple_silicon, tmp_path
):
    started = _metal_servers(apple_silicon)
    slot, out = _server_render(tmp_path)
    assert out is not None and Path(out).read_bytes() == b"AVI"
    assert len(started) == 2
    assert "--clip-on-cpu" not in started[0].cmd and "--clip-on-cpu" in started[1].cmd
    assert slot.disabled_reason is None
    assert sd_cpp_args.metal_text_encoder_flags() == ["--clip-on-cpu"]


def test_a_second_metal_abort_leaves_sd_server_for_sd_cli_once(apple_silicon, tmp_path):
    # The abort is in the denoiser: the encoder rung runs once, then the existing one-shot fallback takes over.
    started = _metal_servers(apple_silicon, denoiser_aborts = True)
    slot, out = _server_render(tmp_path)
    assert out is None
    assert len(started) == 2
    assert slot.disabled_reason.startswith("server died")


@pytest.mark.parametrize("why", ["linux", "switch_off", "intel_mac"])
def test_no_encoder_rung_where_the_encoder_is_not_on_metal(apple_silicon, tmp_path, why):
    if why == "linux":
        apple_silicon.setattr("sys.platform", "linux")
    elif why == "switch_off":
        apple_silicon.setenv("UNSLOTH_DIFFUSION_SD_CPP_METAL_TE_GPU", "0")
    else:
        apple_silicon.setattr(sd_cpp_args, "apple_silicon_machine", lambda: False)
    started = _metal_servers(apple_silicon, denoiser_aborts = True)
    slot, out = _server_render(tmp_path)
    assert out is None and len(started) == 1
    assert slot.disabled_reason.startswith("server died")
    assert sd_cpp_args._metal_te_cpu_latched is False


def _fake_sd_cli(tmp_path: Path) -> Path:
    """An executable sd-cli that GGML_ABORTs like ggml-metal unless --clip-on-cpu is on its argv."""
    log = tmp_path / "argv.log"
    script = tmp_path / "sd-cli"
    script.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "argv = sys.argv[1:]\n"
        "if not argv or argv[0] in ('--help', '-h', '--version'):\n"
        "    print('stable-diffusion.cpp fake'); sys.exit(0)\n"
        f"open({str(log)!r}, 'a').write(' '.join(argv) + '\\n')\n"
        "if '--clip-on-cpu' not in argv:\n"
        f"    print({_METAL_ABORT_LINES[0]!r}, flush=True)\n"
        f"    print({_METAL_ABORT_LINES[1]!r}, flush=True)\n"
        "    sys.stdout.flush()\n"
        # Non-dumpable first: a piped core_pattern (apport) reads the whole core of every abort. Linux-only.
        "    try:\n"
        "        import ctypes; ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE = 0\n"
        "    except Exception:\n"
        "        pass\n"
        "    os.abort()\n"
        "open(argv[argv.index('--output') + 1], 'wb').write(b'AVI')\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


def _one_shot(tmp_path, cancel = None):
    engine = SdCppEngine(str(_fake_sd_cli(tmp_path)))
    out = tmp_path / "clip.avi"
    runtime = _Runtime(None)
    return video_mod._h3_one_shot_with_vram_retry(
        runtime,
        lambda launch: engine.generate_video(
            _FILES, _params(), output_path = str(out), offload = list(launch)
        ),
        ["--offload-to-cpu"],
        cancel or threading.Event(),
    )


@pytest.mark.skipif(os.name != "posix", reason = "the fake sd-cli is a POSIX script")
def test_a_metal_encoder_abort_reruns_sd_cli_with_the_encoder_on_the_cpu(apple_silicon, tmp_path):
    out = _one_shot(tmp_path)
    assert Path(out).read_bytes() == b"AVI"
    runs = (tmp_path / "argv.log").read_text().splitlines()
    assert len(runs) == 2
    assert "--clip-on-cpu" not in runs[0].split() and "--clip-on-cpu" in runs[1].split()


@pytest.mark.skipif(os.name != "posix", reason = "the fake sd-cli is a POSIX script")
def test_sd_cli_abort_is_raised_when_the_switch_pins_the_encoder_on_metal(apple_silicon, tmp_path):
    apple_silicon.setenv("UNSLOTH_DIFFUSION_SD_CPP_METAL_TE_GPU", "1")
    with pytest.raises(RuntimeError, match = "unsupported op"):
        _one_shot(tmp_path)
    assert len((tmp_path / "argv.log").read_text().splitlines()) == 1
    assert sd_cpp_args._metal_te_cpu_latched is False


def _restyle_runner(monkeypatch, *, denoiser_aborts = False):
    from PIL import Image

    from core.inference import video_restyle as vr

    servers: list = []

    class _Srv:
        binary = "/x/sd-server"

        def __init__(self):
            self.alive = False
            self.cmd: list = []

        def is_alive(self):
            return self.alive

        def start(
            self,
            files,
            extra_args = None,
        ):
            self.cmd = build_sd_cpp_server_command(
                self.binary, files, host = "127.0.0.1", port = 1, extra_args = extra_args
            )
            self.alive = True

        def stop(self):
            self.alive = False

        def vid_gen(
            self,
            payload,
            *,
            on_step = None,
            cancel_event = None,
        ):
            if denoiser_aborts or "--clip-on-cpu" not in self.cmd:
                self.alive = False
                raise RuntimeError(_SERVER_ABORT)
            return b"AVI"

    def factory(_model):
        servers.append(_Srv())
        return servers[-1]

    monkeypatch.setattr(vr, "server_args", lambda binary: ["--backend", "vae=cpu"])
    monkeypatch.setattr(
        "core.inference.video_minimax_h3.transcode_video_to_mp4",
        lambda path, fps: b"MP4:" + path.read_bytes(),
    )
    runner = vr.RestyleRunner(server_factory = factory)
    frames = [Image.new("RGB", (64, 48), (i * 20 % 256, 0, 0)) for i in range(5)]
    runner.run(runner.start(prompt = "red car", frames = frames, seed = 3))
    return runner.progress(), servers


def test_a_metal_encoder_abort_restarts_the_restyle_server_with_the_encoder_on_the_cpu(
    apple_silicon, weights
):
    state, servers = _restyle_runner(apple_silicon)
    assert state["phase"] == "done", state.get("error")
    assert len(servers) == 2
    assert "--clip-on-cpu" not in servers[0].cmd and "--clip-on-cpu" in servers[1].cmd


def test_a_second_restyle_abort_is_reported(apple_silicon, weights):
    state, servers = _restyle_runner(apple_silicon, denoiser_aborts = True)
    assert state["phase"] == "error" and "unsupported op" in state["error"]
    assert len(servers) == 2


def test_no_restyle_retry_off_apple_silicon(apple_silicon, weights):
    apple_silicon.setattr("sys.platform", "linux")
    state, servers = _restyle_runner(apple_silicon, denoiser_aborts = True)
    assert state["phase"] == "error" and len(servers) == 1
