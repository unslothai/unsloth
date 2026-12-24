# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An sd.cpp build that cannot start on this PC is downloaded once, not on every image or video request."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.inference import diffusion_engine_router as r
from core.inference import sd_cpp_backend as bk
from core.inference import sd_cpp_engine
from core.inference.diffusion_families import detect_family

from .test_sd_cpp_install_verify import _CLI, _SERVER, _WIN, _bundle, _refused_binary, sdmod
from .test_sd_cpp_install_verify import _starting_binary as _other_binary


def _starting() -> bytes:
    # Windows: a real .exe whose --help fails, which the H3 check reads as "cannot tell".
    return (
        _other_binary() if _WIN else b"#!/bin/sh\necho 'stable-diffusion.cpp sd-cli --ref-video'\n"
    )


def _dies() -> bytes:
    """Never starts, and prints nothing a loader refusal could be read from."""
    return b"not an executable" if _WIN else b"#!/bin/sh\nexit 127\n"


class _Host:
    """A PC with stand-in release builds; ``downloads`` lists every build fetched."""

    def __init__(self, monkeypatch):
        self.downloads: list[str] = []
        self.payload = {klass: _starting() for klass in ("cuda", "rocm", "vulkan", "cpu")}
        self.monkeypatch = monkeypatch
        self.libraries = "libs-1"

    def torch(self, backend: str) -> None:
        for module in (r, bk):
            self.monkeypatch.setattr(
                module,
                "resolve_diffusion_device_target",
                lambda: SimpleNamespace(backend = backend, device = backend),
            )
        for rung in ("_cuda_cpu_rung_applies", "_vulkan_cpu_rung_applies"):
            self.monkeypatch.setattr(bk, rung, lambda: backend == "cpu")

    def restart(self) -> None:
        """A new Studio process: only what is stored survives."""
        bk._accelerator_runtime_failures.clear()
        bk._failed_accelerator_upgrades.clear()
        bk._failed_pin_upgrades.clear()
        sdmod._INSTALLED_ACCELERATOR_MEMO.clear()

    @property
    def root(self) -> Path:
        return sdmod.default_install_dir()

    def image(
        self,
        family: str = "z-image",
        engine = "sd_cpp",
    ):
        """One image request through the engine selection; the error text, or the engine it chose."""
        try:
            return r.select_and_activate_engine(
                detect_family(family), model_kind = "gguf", engine = engine
            )
        except ValueError as exc:
            return str(exc)

    def video(self) -> str:
        from core.inference.video import VideoBackend

        def _preflight_done(*_a):
            raise RuntimeError("preflight done")

        backend = VideoBackend()
        self.monkeypatch.setattr(backend, "_h3_native_requests", _preflight_done)
        target = r.resolve_diffusion_device_target()
        self.monkeypatch.setattr(backend, "_device_target", lambda _o: target)
        with pytest.raises(RuntimeError) as info:
            backend._run_load_h3_native(
                fam = SimpleNamespace(name = "minimax-h3", base_repo = "a/b"),
                token = None,
                cancel_event = threading.Event(),
                repo_id = "a/b",
                gguf_filename = "h3-Q4_K_M.gguf",
            )
        return str(info.value)


@pytest.fixture
def host(monkeypatch):
    for name in (
        "UNSLOTH_DIFFUSION_ENGINE",
        "UNSLOTH_DIFFUSION_SD_CPP",
        "UNSLOTH_DIFFUSION_SD_CPP_DEVICE",
        "UNSLOTH_DIFFUSION_SD_CPP_INSTALL",
        "UNSLOTH_DIFFUSION_SD_CPP_VULKAN_FALLBACK",
        "SD_CLI_PATH",
        "SD_SERVER_PATH",
        "UNSLOTH_SD_CPP_PATH",
    ):
        monkeypatch.delenv(name, raising = False)
    pc = _Host(monkeypatch)
    pc.restart()
    monkeypatch.setenv("UNSLOTH_SD_CPP_TAG", "build-1")

    def _resolve(accelerator, *_a, **_k):
        klass = sdmod.accelerator_class(accelerator)
        name = f"sd-{klass}.zip"
        tag = os.environ["UNSLOTH_SD_CPP_TAG"]
        return (
            sdmod.DEFAULT_REPO,
            {"tag_name": tag, "assets": [{"name": name, "browser_download_url": name}]},
            name,
        )

    def _download(url, dest, **_k):
        klass = url.removeprefix("sd-").removesuffix(".zip")
        pc.downloads.append(klass)
        dest.write_bytes(_bundle(pc.payload[klass]))

    monkeypatch.setattr(sdmod, "_resolve_with_fallback", _resolve)
    monkeypatch.setattr(sdmod, "_download", _download)
    monkeypatch.setattr(bk, "_HOST_FINGERPRINT_MEMO", {"runtime": "13.0", "gpus": ["RTX"]})
    monkeypatch.setattr(bk, "_library_fingerprint", lambda: pc.libraries, raising = False)
    monkeypatch.setattr(bk, "_managed_tree_in_use", lambda: False)
    monkeypatch.setattr(bk, "_skip_unloadable_rocm", lambda accelerator: accelerator)
    monkeypatch.setattr(r, "_vulkan_gpu_for_cpu_torch", lambda: False)
    monkeypatch.setattr(r, "_cuda_gpu_for_cpu_torch", lambda: False)
    monkeypatch.setattr(r, "_windows_arm64_vulkan_gpu", lambda: False)
    monkeypatch.setattr(r, "mlx_selection", lambda *_a, **_k: (False, None))
    monkeypatch.setattr(r, "_activate", lambda name, _reason: name)
    monkeypatch.setattr(sd_cpp_engine, "_llama_server_binary", lambda: None)
    monkeypatch.setattr(sd_cpp_engine, "in_tree_install_root", lambda: None)
    monkeypatch.setattr(sd_cpp_engine.shutil, "which", lambda *_a, **_k: None)
    pc.torch("cuda")
    yield pc
    pc.restart()


def _requests(
    host,
    ask,
    count = 3,
) -> list[int]:
    """Downloads each of ``count`` requests caused; Studio restarts before the last one."""
    out = []
    for index in range(count):
        if index == count - 1:
            host.restart()
        before = len(host.downloads)
        ask()
        out.append(len(host.downloads) - before)
    return out


@pytest.mark.parametrize("dies", [_dies, _refused_binary])
def test_an_image_request_downloads_a_dead_cuda_build_once(host, dies):
    host.payload["cuda"] = dies()
    assert _requests(host, host.image) == [1, 0, 0]
    assert "cannot load this model here" in host.image()


def test_a_video_request_downloads_a_dead_cuda_build_once(host):
    host.payload["cuda"] = _dies()
    assert _requests(host, host.video) == [1, 0, 0]
    # It is refused before the 34 GB model download, by name.
    assert "the cuda stable-diffusion.cpp build cannot start on this PC" in host.video()


def test_images_and_video_share_the_record(host):
    host.payload["cuda"] = _dies()
    host.image()
    host.video()
    assert host.downloads == ["cuda"]


@pytest.mark.parametrize("dies", [_dies, _refused_binary])
@pytest.mark.parametrize("ask", ["image", "video"])
def test_a_dead_cpu_build_is_downloaded_once(host, dies, ask):
    host.torch("cpu")
    host.payload["cpu"] = dies()
    assert _requests(host, getattr(host, ask)) == [1, 0, 0]


@pytest.mark.parametrize("backend", ["rocm", "xpu"])
def test_a_refused_gpu_build_still_steps_down_the_ladder_at_once(host, backend):
    host.torch(backend)
    first = "rocm" if backend == "rocm" else "vulkan"
    host.payload[first] = _refused_binary()
    assert _requests(host, host.image) == [2, 0, 0]
    assert host.downloads == [first, "vulkan" if backend == "rocm" else "cpu"]
    assert host.image() == "sd_cpp"


def test_a_ladder_that_ends_on_a_dead_cpu_build_is_walked_once(host):
    host.torch("rocm")
    for klass in ("rocm", "vulkan", "cpu"):
        host.payload[klass] = _refused_binary()
    assert _requests(host, host.image) == [3, 0, 0]


def test_with_the_ladder_off_a_refused_build_is_downloaded_once(host, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_SD_CPP_VULKAN_FALLBACK", "0")
    host.torch("rocm")
    host.payload["rocm"] = _refused_binary()
    assert _requests(host, host.image) == [1, 0, 0]


def test_a_cpu_torch_steps_from_a_silent_dead_vulkan_build_to_the_cpu_one(host, monkeypatch):
    monkeypatch.setattr(r, "_vulkan_gpu_for_cpu_torch", lambda: True)
    host.torch("cpu")
    host.payload["vulkan"] = _dies()
    for _ in range(3):
        chosen = host.image()
    assert chosen == "sd_cpp"
    assert host.downloads == ["vulkan", "cpu"]


# --- a repaired PC is seen by itself ------------------------------------------------------------


def _refused_once(host, klass = "cuda"):
    host.payload[klass] = _dies()
    host.image()
    host.image()
    assert host.downloads == [klass]


def test_a_repaired_pc_runs_the_kept_build_without_a_download(host, monkeypatch):
    _refused_once(host)
    # The missing library arrives: the very same file starts now.
    monkeypatch.setattr(bk, "_probe_server_binary_runnable", lambda _b: (True, True))
    monkeypatch.setattr(sd_cpp_engine.SdCppEngine, "version", lambda _s: "sd-cli")
    assert host.image() == "sd_cpp"
    assert host.downloads == ["cuda"]
    assert bk._stored_refused_builds() == {}


def _new_engine_version(host):
    host.monkeypatch.setenv("UNSLOTH_SD_CPP_TAG", "build-2")


def _new_library(host):
    host.libraries = "libs-2"


def _new_pytorch(host):
    host.monkeypatch.setattr(bk, "_HOST_FINGERPRINT_MEMO", {"runtime": "12.8", "gpus": ["RTX"]})


def _other_cuda_line(host):
    host.monkeypatch.setattr(sd_cpp_engine, "host_cuda_runtime_major", lambda: "12")


def _settings_cleared(host):
    bk.clear_accelerator_runtime_failures()


def _folder_deleted(host):
    sdmod.shutil.rmtree(host.root)


def _a_week_later(host):
    real = bk.time.time()
    host.monkeypatch.setattr(bk.time, "time", lambda: real + 8 * 24 * 3600)


@pytest.mark.parametrize(
    "repair",
    [
        _new_engine_version,
        _new_library,
        _new_pytorch,
        _other_cuda_line,
        _settings_cleared,
        _folder_deleted,
        _a_week_later,
    ],
)
def test_a_changed_pc_downloads_the_build_again(host, monkeypatch, repair):
    monkeypatch.setattr(sd_cpp_engine, "host_cuda_runtime_major", lambda: "13")
    _refused_once(host)
    host.payload["cuda"] = _starting()
    repair(host)
    assert host.image() == "sd_cpp"
    assert host.downloads == ["cuda", "cuda"]


def test_a_library_update_also_ends_the_step_down_the_loader_caused(host):
    host.torch("xpu")
    host.payload["vulkan"] = _refused_binary()
    host.image()
    host.image()
    assert host.downloads == ["vulkan", "cpu"]
    # Still refused: the CPU build that already runs is kept, not fetched again.
    host.libraries = "libs-2"
    assert _requests(host, host.image) == [1, 0, 0]
    host.payload["vulkan"] = _starting()
    host.libraries = "libs-3"
    assert host.image() == "sd_cpp"
    assert host.downloads == ["vulkan", "cpu", "vulkan", "vulkan"]


# --- what must stay as it was ------------------------------------------------------------------


def test_a_damaged_install_is_still_repaired(host):
    host.image()
    cli, server = host.root / _CLI, host.root / _SERVER
    server.write_bytes(b"cut short")
    cli.write_bytes(b"cut short")
    assert host.image() == "sd_cpp"
    assert host.downloads == ["cuda", "cuda"]


def test_a_newer_build_that_is_refused_keeps_the_working_one_and_is_not_fetched_again(host):
    host.torch("rocm")
    host.image()
    host.payload["rocm"] = host.payload["vulkan"] = host.payload["cpu"] = _refused_binary()
    host.monkeypatch.setenv("UNSLOTH_SD_CPP_TAG", "build-2")
    del host.downloads[:]
    host.monkeypatch.setenv("UNSLOTH_DIFFUSION_SD_CPP_VULKAN_FALLBACK", "0")
    assert _requests(host, host.image) == [1, 0, 0]
    assert host.image() == "sd_cpp"


def test_an_engine_the_user_installed_is_never_touched(host, tmp_path, monkeypatch):
    own = tmp_path / "own"
    own.mkdir()
    for name in (_CLI, _SERVER):
        (own / name).write_bytes(_dies())
        (own / name).chmod(0o755)
    monkeypatch.setenv("SD_CLI_PATH", str(own / _CLI))
    monkeypatch.setenv("SD_SERVER_PATH", str(own / _SERVER))
    host.image()
    assert host.downloads == []
    assert (own / _CLI).read_bytes() == (own / _SERVER).read_bytes() == _dies()
    assert bk._stored_refused_builds() == {}


def test_a_failed_download_is_not_taken_for_a_dead_build(host, monkeypatch):
    def _offline(*_a, **_k):
        raise OSError("no network")

    with monkeypatch.context() as offline:
        offline.setattr(sdmod, "_download", _offline)
        assert "no network" in host.image()
    assert bk._stored_refused_builds() == {}
    assert host.image() == "sd_cpp"


def test_a_healthy_pc_never_scans_its_libraries(host, monkeypatch):
    monkeypatch.setattr(bk, "_library_fingerprint", lambda: pytest.fail("scanned"), raising = False)
    assert _requests(host, host.image) == [1, 0, 0]
    assert r.native_binary_installed()


# --- two loads at once -------------------------------------------------------------------------


def test_a_second_load_does_not_delete_a_build_whose_install_is_not_finished(host, monkeypatch):
    host.payload["cuda"] = _dies()
    note, seen = bk._note_if_installed_build_is_dead, []

    def _second_load_first(binary, accelerator):
        def _load():
            bk.ensure_sd_server_binary(allow_install = False, accelerator = "cuda")
            seen.append(Path(binary).is_file())

        other = threading.Thread(target = _load)
        other.start()
        other.join(60)
        note(binary, accelerator)

    monkeypatch.setattr(bk, "_note_if_installed_build_is_dead", _second_load_first)
    host.image()
    assert seen == [True]
    assert host.downloads == ["cuda"]


def test_loads_at_once_download_a_dead_build_once(host):
    host.payload["cuda"] = _dies()
    loads = [threading.Thread(target = host.image) for _ in range(4)]
    for load in loads:
        load.start()
    for load in loads:
        load.join(120)
    assert host.downloads == ["cuda"]
    assert bk._stored_refused_builds()["cuda"]["binary"]


def test_dropping_a_record_never_loses_one_written_at_the_same_time(host, monkeypatch):
    host.torch("cpu")
    host.image()
    bk._note_refused_build("cpu", "did not start")
    with bk._install_lock:  # an install that is about to note another build
        drop = threading.Thread(target = bk._forget_refused_build, args = (str(host.root / _CLI),))
        drop.start()
        drop.join(60)
        bk._note_refused_build("cuda", "did not start")
    assert set(bk._stored_refused_builds()) == {"cpu", "cuda"}
    bk._forget_refused_build(str(host.root / _CLI))
    assert set(bk._stored_refused_builds()) == {"cuda"}


# --- what counts as a library change -----------------------------------------------------------


def test_the_library_fingerprint_follows_libraries_and_nothing_else(host, tmp_path, monkeypatch):
    libs = tmp_path / "libs"
    libs.mkdir()
    monkeypatch.setattr(bk, "_on_windows", lambda: False)
    monkeypatch.setattr(sd_cpp_engine, "host_cuda_runtime_dirs", lambda _b: [str(libs)])
    monkeypatch.setenv(sd_cpp_engine._lib_path_var(), "")
    before = bk._read_library_fingerprint()
    (libs / "notes.txt").write_text("x")
    host.image()  # installs into the engine's own folder
    monkeypatch.setenv(sd_cpp_engine._lib_path_var(), str(host.root))
    assert bk._read_library_fingerprint() == before
    (libs / "libcudart.so.13").write_bytes(b"1")
    added = bk._read_library_fingerprint()
    assert added != before
    (libs / "libcudart.so.13").write_bytes(b"22")
    assert bk._read_library_fingerprint() != added


@pytest.mark.skipif(_WIN, reason = "symlinks need a privilege on Windows")
def test_a_dangling_link_does_not_hide_the_other_libraries(host, tmp_path, monkeypatch):
    for index in range(20):
        (tmp_path / f"libgone{index}.so").symlink_to(tmp_path / "nowhere")
    monkeypatch.setattr(sd_cpp_engine, "host_cuda_runtime_dirs", lambda _b: [str(tmp_path)])
    before = bk._read_library_fingerprint()
    (tmp_path / "libcudart.so.13").write_bytes(b"1")
    assert bk._read_library_fingerprint() != before
