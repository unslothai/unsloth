# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import types

import pytest

from core.inference import sd_cpp_backend as bk
from .test_sd_cpp_install_verify import (  # noqa: F401 -- fixtures
    _CLI,
    _SERVER,
    _bundle,
    _starting_binary,
    _stub_release,
    backend,
    fake_settings,
    sdmod,
)


@pytest.fixture
def radeons(monkeypatch, backend):  # noqa: F811
    import torch
    def _set(*integrated, windows = True):
        monkeypatch.setattr(torch.cuda, "device_count", lambda: len(integrated))
        monkeypatch.setattr(
            "core.inference.host_pinning.device_integrated_status",
            lambda device = None: integrated[device or 0],
        )
        monkeypatch.setattr(bk, "_on_windows", lambda: windows)
        monkeypatch.setattr(bk, "windows_hip_runtime_missing_dlls", lambda: [])
        monkeypatch.setattr(bk, "_windows_rocm_skip_logged", False)
        monkeypatch.setattr("platform.machine", lambda: "AMD64")
        for name in (
            "UNSLOTH_SD_CPP_WINDOWS_ROCM",
            "UNSLOTH_DIFFUSION_SD_CPP_VULKAN_FALLBACK",
            "UNSLOTH_SD_CPP_H3_MIRROR_VULKAN",
            "UNSLOTH_SD_CPP_REPO",
            "UNSLOTH_SD_CPP_TAG",
        ):
            monkeypatch.delenv(name, raising = False)

    return _set


@pytest.mark.parametrize(
    "integrated, windows, want",
    [
        ((True,), True, "vulkan"),
        ((True, True), True, "vulkan"),
        ((False,), True, "rocm"),
        ((None,), True, "rocm"),
        ((True, False), True, "rocm"),
        ((False, True), True, "rocm"),
        ((), True, "rocm"),
        ((True,), False, "rocm"),
    ],
)
def test_only_a_windows_pc_without_a_radeon_card_takes_vulkan(radeons, integrated, windows, want):
    radeons(*integrated, windows = windows)
    assert bk.preferred_accelerator("rocm") == want


@pytest.mark.parametrize(
    "env, value",
    [
        ("UNSLOTH_SD_CPP_WINDOWS_ROCM", "1"),
        ("UNSLOTH_DIFFUSION_SD_CPP_VULKAN_FALLBACK", "0"),
        ("UNSLOTH_SD_CPP_H3_MIRROR_VULKAN", "0"),
        ("UNSLOTH_SD_CPP_REPO", "leejet/stable-diffusion.cpp"),
        ("UNSLOTH_SD_CPP_TAG", "master-982-0518b34"),
    ],
)
def test_the_switches_keep_rocm(radeons, monkeypatch, env, value):
    radeons(True)
    monkeypatch.setenv(env, value)
    assert bk.preferred_accelerator("rocm") == "rocm"


def test_the_log_says_why_without_blaming_the_hip_sdk(radeons, monkeypatch):
    radeons(True)
    lines = []
    monkeypatch.setattr(
        bk, "logger", types.SimpleNamespace(info = lambda m, *a: lines.append(m % a if a else m))
    )
    bk.preferred_accelerator("rocm")
    bk.preferred_accelerator("rocm")
    assert len(lines) == 1 and "UNSLOTH_SD_CPP_WINDOWS_ROCM=1" in lines[0]
    assert "HIP SDK" not in lines[0]


def test_a_vulkan_build_that_cannot_run_goes_back_to_rocm_not_to_the_processor(
    radeons, monkeypatch
):
    radeons(True)
    monkeypatch.setattr(
        bk, "accelerator_runtime_failed", lambda klass, card = None: klass == "vulkan"
    )
    assert bk.preferred_accelerator("rocm") == "rocm"
    # MiniMax-H3 steps back within the same load, so this may not read as "ROCm is skipped here".
    assert bk.windows_rocm_build_skipped() is False


@pytest.mark.parametrize(
    "refused, hip, want",
    [
        (("vulkan",), True, ["vulkan", "rocm"]),
        (("vulkan", "rocm"), True, ["vulkan", "rocm", "cpu"]),
        (("vulkan",), False, ["vulkan", "cpu"]),
    ],
)
def test_a_vulkan_build_refused_while_it_is_installed_is_followed_by_rocm(
    radeons, monkeypatch, refused, hip, want
):
    radeons(True)
    monkeypatch.setattr(bk, "windows_hip_runtime_missing_dlls", lambda: [] if hip else ["x.dll"])
    monkeypatch.setattr(bk, "_note_refused_build", lambda *_a, **_k: None)
    monkeypatch.setattr(bk, "note_accelerator_runtime_failure", lambda *_a, **_k: None)
    inst, calls = bk._installer_module(), []

    def install(accelerator, **_kwargs):
        calls.append(accelerator)
        if accelerator in refused:
            raise inst.UnrunnableBuildError(
                "no vulkan-1.dll", accelerator = accelerator, asset = "x", tag = "t"
            )
        return "/opt/sd/sd-cli"

    path, used = bk._install_down_the_ladder(install, bk.preferred_accelerator("rocm"))
    assert calls == want and used == want[-1]


def test_every_native_family_asks_for_the_same_build(radeons, monkeypatch):
    from core.inference.diffusion_engine_router import image_build_accelerator
    from core.inference.diffusion_families import detect_family

    radeons(True)
    monkeypatch.setattr("platform.machine", lambda: "AMD64")
    for repo in (
        "unsloth/FLUX.2-klein-4B-GGUF",
        "unsloth/Z-Image-Turbo-GGUF",
        "unsloth/MOSS-Image-GGUF",
        "unsloth/MiniMax-H3-Image-GGUF",
    ):
        fam = detect_family(repo)
        assert fam is not None, repo
        assert image_build_accelerator("rocm", None, fam) == "vulkan", repo
    assert bk.preferred_accelerator(bk.h3_install_accelerator("rocm")) == "vulkan"


def test_an_installed_rocm_build_is_replaced_once_and_leaves_no_files(
    radeons,
    monkeypatch,
    tmp_path,
    backend,  # noqa: F811
):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "sd-home" / "studio"))
    sdmod._INSTALLED_ACCELERATOR_MEMO.clear()
    root = sdmod.default_install_dir()
    _stub_release(
        monkeypatch,
        {
            "rocm": _bundle(_starting_binary()),
            "vulkan": _bundle(_starting_binary(), "vk/"),
        },
    )
    fetched, download = [], sdmod._download

    def _download(url, dest, **kwargs):
        fetched.append(url.rsplit("/", 1)[1])
        return download(url, dest, **kwargs)

    monkeypatch.setattr(sdmod, "_download", _download)
    monkeypatch.setattr(backend, "_managed_tree_in_use", lambda: False)
    monkeypatch.setattr(backend, "is_managed_binary", lambda _b: True)
    monkeypatch.setattr(backend, "_skip_unloadable_rocm", lambda accelerator: accelerator)

    radeons(False)
    want = backend.preferred_accelerator("rocm")
    monkeypatch.setenv("UNSLOTH_SD_CPP_TAG", "")
    assert backend.ensure_sd_server_binary(accelerator = want)
    assert sdmod.read_install_record(root).get("accelerator") == "rocm"
    assert (root / _SERVER).is_file() and (root / "stable-diffusion.dll").is_file()
    (root / "amd_comgr.dll").write_bytes(b"117 MB")

    radeons(True)
    want = backend.preferred_accelerator("rocm")
    assert want == "vulkan"
    monkeypatch.setenv("UNSLOTH_SD_CPP_TAG", "")
    for _ in range(3):
        assert backend.ensure_sd_server_binary(accelerator = want) == str(root / "vk" / _SERVER)
        assert backend.ensure_sd_cpp_binary(accelerator = want) == str(root / "vk" / _CLI)
    assert ["rocm" in name for name in fetched] == [True, False], fetched
    left = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    assert left == {
        f"vk/{_CLI}",
        f"vk/{_SERVER}",
        "vk/stable-diffusion.dll",
        sdmod.OWNERSHIP_MARKER,
        sdmod.INSTALL_RECORD,
    }


def test_only_libraries_the_new_build_did_not_bring_are_removed(tmp_path):
    import os

    root = tmp_path / "sd"
    (root / "vk").mkdir(parents = True)
    for name in ("old.dll", "cudart64_13.dll", "libggml.so.0", "vk/ggml.dll", "notes.txt"):
        (root / name).write_bytes(b"old")
        os.utime(root / name, (1, 1))
    before = sdmod._library_stamps(root)
    (root / "cudart64_13.dll").write_bytes(b"new")
    sdmod._discard_superseded_libraries(root, before, ["vk/ggml.dll", "vk/sd-cli.exe"])
    left = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    assert left == {"cudart64_13.dll", "vk/ggml.dll", "notes.txt"}


def _zip(files, links = ()):
    import io
    import stat
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name in (_CLI, _SERVER):
            zf.writestr(f"vk/{name}", _starting_binary())
        for name in files:
            zf.writestr(name, b"new")
        for name, to in links:
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, to)
    return buf.getvalue()


def _old_tree(root, *names):
    import os

    root.mkdir(parents = True)
    (root / sdmod.OWNERSHIP_MARKER).touch()
    for name in (_CLI, _SERVER, *names):
        path = root / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(b"old")
        os.utime(path, (1, 1))


def _libraries(root):
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if sdmod._LIBRARY_RE.search(p.name)
    }


def test_a_library_rewritten_under_another_case_stays(monkeypatch, tmp_path):
    root = tmp_path / "sd"
    _old_tree(root, "vk/stable-diffusion.dll", "rocm.dll")
    _stub_release(monkeypatch, {"vulkan": _zip(["VK/Stable-Diffusion.DLL"])})
    sdmod.install(install_dir = root, accelerator = "vulkan")
    assert list(_libraries(root).values()) == [b"new"]
    assert (root / "VK" / "Stable-Diffusion.DLL").read_bytes() == b"new"


@pytest.mark.parametrize("step", ["_download", "_safe_extractall", "_discard_superseded_binaries"])
def test_an_install_that_fails_removes_no_library(monkeypatch, tmp_path, step):
    root = tmp_path / "sd"
    _old_tree(root, "rocm.dll", "vk/old.dll")
    _stub_release(monkeypatch, {"vulkan": _zip(["vk/new.dll"])})

    def _fail(*_a, **_k):
        raise OSError("no")

    monkeypatch.setenv("UNSLOTH_SD_CPP_VERIFY_INSTALL", "0")
    monkeypatch.setattr(sdmod, step, _fail)
    with pytest.raises(Exception, match = "no"):
        sdmod.install(install_dir = root, accelerator = "vulkan")
    assert {"rocm.dll", "vk/old.dll"} <= set(_libraries(root))


@pytest.mark.parametrize("runtime_arrives", [True, False])
def test_the_cuda_runtime_download_counts_as_new(monkeypatch, tmp_path, runtime_arrives):
    root = tmp_path / "sd"
    _old_tree(root, "cudart64_12.dll", "old.dll")
    archives = {
        "sd-master-0518b34-bin-win-cuda12-x64.zip": _zip(["vk/new.dll"]),
        "cudart-sd-bin-win-cu12-x64.zip": _zip(["cudart64_12.dll"]),
    }
    release = {
        "tag_name": "t",
        "assets": [
            {"name": n, "browser_download_url": f"https://example.invalid/{n}"} for n in archives
        ],
    }

    def _download(url, dest, **_k):
        name = url.rsplit("/", 1)[1]
        if name.startswith("cudart") and not runtime_arrives:
            raise OSError("no")
        dest.write_bytes(archives[name])

    monkeypatch.setenv("UNSLOTH_SD_CPP_TAG", "")
    monkeypatch.setattr(sdmod, "_fetch_release", lambda *_a, **_k: release)
    monkeypatch.setattr(sdmod, "_download", _download)
    monkeypatch.setattr("platform.system", lambda: "Windows")
    monkeypatch.setattr("platform.machine", lambda: "AMD64")
    if runtime_arrives:
        sdmod.install(install_dir = root, accelerator = "cuda", cuda_major = "12")
        assert _libraries(root) == {"cudart64_12.dll": b"new", "vk/new.dll": b"new"}
    else:
        with pytest.raises(sdmod.SupersededBinaryError):
            sdmod.install(install_dir = root, accelerator = "cuda", cuda_major = "12")
        assert _libraries(root)["cudart64_12.dll"] == _libraries(root)["old.dll"] == b"old"


def test_library_links_go_without_what_they_point_at(monkeypatch, tmp_path):
    root, outside = tmp_path / "sd", tmp_path / "libuser.so.1"
    outside.write_bytes(b"user")
    _old_tree(root, "vk/liba.so.1", "vk/libold.so.1")
    try:
        (root / "vk/liba.so").symlink_to("liba.so.1")
        (root / "vk/libold.so").symlink_to("libold.so.1")
        (root / "libuser.so").symlink_to(outside)
    except OSError:
        pytest.skip("this account may not make links")
    _stub_release(
        monkeypatch, {"vulkan": _zip(["vk/liba.so.2"], links = [("vk/liba.so", "liba.so.2")])}
    )
    sdmod.install(install_dir = root, accelerator = "vulkan")
    assert _libraries(root) == {"vk/liba.so.2": b"new", "vk/liba.so": b"new"}
    assert outside.read_bytes() == b"user"
