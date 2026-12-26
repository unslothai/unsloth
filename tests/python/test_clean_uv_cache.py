# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""After an update, versions that no environment has leave Studio's own uv cache. Real uv, tiny local wheels."""

import base64
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "studio" / "clean_uv_cache.py"
UV = shutil.which("uv")
needs_uv = pytest.mark.skipif(UV is None, reason = "needs uv")


@pytest.fixture
def cleaner():
    spec = importlib.util.spec_from_file_location("clean_uv_cache_under_test", HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _wheel(folder: Path, name: str, version: str) -> None:
    files = {
        f"{name}/__init__.py": f"version = {version!r}\n",
        f"{name}/native.pyd": f"{name} {version} " * 500,
        f"{name}/same.js": f"the same text in every version of {name} " * 100,
        f"{name}-{version}.dist-info/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        f"{name}-{version}.dist-info/WHEEL": "Wheel-Version: 1.0\nGenerator: t\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    record = "".join(
        f"{path},sha256={base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest()).decode().rstrip('=')},{len(text)}\n"
        for path, text in files.items()
    )
    files[f"{name}-{version}.dist-info/RECORD"] = record + f"{name}-{version}.dist-info/RECORD,,\n"
    with zipfile.ZipFile(folder / f"{name}-{version}-py3-none-any.whl", "w") as wheel:
        for path, text in files.items():
            wheel.writestr(path, text)


class Studio:
    def __init__(self, root: Path, mode: str):
        self.home, self.wheels = root / "studio", root / "wheels"
        self.cache = self.home / "cache" / "uv"
        self.venv, self.side = self.home / "unsloth_studio", self.home / ".venv_t5_530"
        self.engine = self.home / "engines" / "vllm" / "1.0" / "venv"
        self.wheels.mkdir()
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("UV_", "UNSLOTH_"))}
        self.env.update(
            UV_CACHE_DIR = str(self.cache),
            UV_LINK_MODE = mode,
            UV_OFFLINE = "1",
            UV_PYTHON = sys.executable,
        )
        for name in ("alpha", "beta"):
            for version in ("1.0", "2.0", "3.0"):
                _wheel(self.wheels, name, version)
        self.uv("venv", str(self.venv))
        self.uv("venv", str(self.engine))

    def uv(self, *arguments):
        done = subprocess.run([UV, *arguments], env = self.env, capture_output = True, text = True)
        assert done.returncode == 0, done.stderr
        return done.stderr

    def install(
        self,
        *packages,
        into = None,
        wheels = True,
    ):
        python = Path("Scripts/python.exe" if os.name == "nt" else "bin/python")
        where = (
            ["--target", str(self.side)]
            if into == self.side
            else ["--python", str((into or self.venv) / python)]
        )
        source = ["--find-links", str(self.wheels)] if wheels else []
        return self.uv("pip", "install", "--no-index", *source, *where, *packages)

    def cached(self):
        return sorted(p.name[:-10] for p in self.cache.glob("archive-v*/*/*.dist-info"))

    def clean(self, *arguments, **env):
        done = subprocess.run(
            [sys.executable, "-I", str(HELPER), "--studio-home", str(self.home), *arguments],
            env = {**self.env, **env},
            capture_output = True,
            text = True,
        )
        assert done.returncode == 0 and not done.stderr, done.stderr
        return done.stdout


@pytest.fixture(params = ["hardlink", "copy"])
def studio(tmp_path, request):
    """copy: no second link to a file, as with the clones of macOS, XFS and Btrfs."""
    made = Studio(tmp_path, request.param)
    made.install("alpha==1.0", "beta==1.0")
    made.install("beta==1.0", into = made.side)
    made.install("beta==2.0", into = made.engine)
    made.install("alpha==2.0", "beta==3.0")
    assert made.cached() == ["alpha-1.0", "alpha-2.0", "beta-1.0", "beta-2.0", "beta-3.0"]
    return made


@needs_uv
def test_only_the_version_that_nothing_has_goes(studio):
    assert "No unused entries found" in studio.uv("cache", "prune"), "uv itself keeps old versions"
    assert "removed 1 old packages" in studio.clean()
    kept = ["alpha-2.0", "beta-1.0", "beta-2.0", "beta-3.0"]
    assert studio.cached() == kept
    # uv 0.14 has one more link to each file in files-v0. It has to go too, or no space is free.
    assert not [
        p for p in studio.cache.glob("files-v*/**/*") if p.is_file() and p.stat().st_nlink == 1
    ]
    assert studio.clean() == ""
    # uv agrees that the cache is whole, and can give back the version that went.
    studio.uv("cache", "prune")
    assert studio.cached() == kept
    studio.install("alpha==1.0")
    assert studio.cached() == ["alpha-1.0", *kept]


@needs_uv
def test_installed_packages_are_not_fetched_again(studio):
    studio.clean()
    before = {p.name for p in studio.cache.glob("archive-v*/*")}
    studio.install("--reinstall", "alpha==2.0", "beta==3.0")
    assert {p.name for p in studio.cache.glob("archive-v*/*")} == before


@needs_uv
def test_a_file_linked_from_anywhere_is_kept(studio, tmp_path):
    """Windows replaces a loaded .pyd only while the cache holds a second link to it."""
    (old,) = [p for p in studio.cache.glob("archive-v*/*") if (p / "alpha-1.0.dist-info").exists()]
    os.link(old / "alpha" / "native.pyd", tmp_path / "loaded.pyd")
    assert studio.clean() == ""
    assert old.is_dir()


@needs_uv
def test_nothing_happens_while_uv_works(studio):
    with open(studio.cache / ".lock", "a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_SH)
        assert studio.clean() == ""
    assert "alpha-1.0" in studio.cached()


@needs_uv
@pytest.mark.parametrize(
    "env",
    [
        {"UV_CACHE_DIR": "elsewhere"},
        {"UV_CACHE_DIR": ""},
        {"UV_LINK_MODE": "symlink"},
        {"UNSLOTH_STUDIO_KEEP_OLD_DOWNLOADS": "1"},
    ],
    ids = ["another cache", "no cache named", "symlinks", "switched off"],
)
def test_a_cache_that_is_not_ours_to_clean(studio, env):
    if env.get("UV_CACHE_DIR"):
        # The user's own cache, with the same old package in it.
        shutil.copytree(studio.cache, studio.home.parent / "elsewhere", symlinks = True)
        env = {"UV_CACHE_DIR": str(studio.home.parent / "elsewhere")}
    assert studio.clean(**env) == ""
    assert "alpha-1.0" in studio.cached()


@needs_uv
def test_dry_run_removes_nothing(studio):
    assert "would remove 1 old" in studio.clean("--dry-run")
    assert "alpha-1.0" in studio.cached()


@needs_uv
def test_a_removal_that_stops_half_way_is_finished_next_time(studio, cleaner, monkeypatch):
    real = cleaner.shutil.rmtree

    def busy(path, *rest, **more):
        if Path(path).name == "alpha":
            raise PermissionError(13, "in use")
        real(path, *rest, **more)

    monkeypatch.setattr(cleaner.shutil, "rmtree", busy)
    assert cleaner.clean(studio.cache, [studio.home]) == (0, 0)
    monkeypatch.undo()
    assert cleaner.clean(studio.cache, [studio.home])[0] == 1
    assert "alpha-1.0" not in studio.cached()


def _archive(cache: Path, name: str, size: int) -> None:
    folder = cache / "archive-v0" / name
    (folder / f"{name}-1.0.dist-info").mkdir(parents = True)
    with open(folder / "data", "wb") as handle:
        handle.truncate(size)


def test_small_build_tools_and_a_missing_environment(cleaner, tmp_path):
    cache = tmp_path / "cache" / "uv"
    _archive(cache, "setuptools", 1000)
    _archive(cache, "nvidia_cublas_cu12", cleaner.SMALL_BYTES)
    assert cleaner.clean(cache, [tmp_path]) == (0, 0), "no environment was found: remove nothing"
    (tmp_path / "unsloth_studio" / "lib" / "x-1.0.dist-info").mkdir(parents = True)
    assert cleaner.clean(cache, [tmp_path], budget = -1) == (0, 0)
    assert cleaner.clean(cache, [tmp_path]) == (1, cleaner.SMALL_BYTES)
    assert os.listdir(cache / "archive-v0") == ["setuptools"]


def test_a_slow_search_does_not_use_up_the_time_to_remove(cleaner, tmp_path, monkeypatch):
    cache, clock = tmp_path / "cache" / "uv", [0.0]
    _archive(cache, "nvidia_cublas_cu12", cleaner.SMALL_BYTES)
    (tmp_path / "unsloth_studio" / "lib" / "x-1.0.dist-info").mkdir(parents = True)
    real = cleaner._files

    def slow(archive):
        clock[0] += 2 * cleaner.BUDGET_SECONDS
        return real(archive)

    monkeypatch.setattr(cleaner, "_files", slow)
    monkeypatch.setattr(cleaner.time, "monotonic", lambda: clock[0])
    assert cleaner.clean(cache, [tmp_path]) == (1, cleaner.SMALL_BYTES)


def test_the_file_store_of_uv_0_14(cleaner, tmp_path):
    """files-v0 links every file once more, and equal files of two versions are one file."""
    cache, site = tmp_path / "cache" / "uv", tmp_path / "unsloth_studio" / "lib"
    store = cache / "files-v0" / "ab"
    store.mkdir(parents = True)
    (site / "pkg-2.0.dist-info").mkdir(parents = True)
    versions = {}
    for version in ("1.0", "2.0"):
        versions[version] = archive = cache / "archive-v0" / version
        (archive / f"pkg-{version}.dist-info").mkdir(parents = True)
        (store / f"own-{version}").write_bytes(b"x" * 2000)
        os.link(store / f"own-{version}", archive / "own.pyd")
    (store / "shared").write_bytes(b"y" * 3000)
    for archive in versions.values():
        os.link(store / "shared", archive / "shared.pyd")
    for name in ("own.pyd", "shared.pyd"):
        os.link(versions["2.0"] / name, site / name)

    os.link(versions["1.0"] / "own.pyd", tmp_path / "loaded.pyd")
    assert cleaner.clean(cache, [tmp_path]) == (
        0,
        0,
    ), "a file that only the old version has is in use"
    (tmp_path / "loaded.pyd").unlink()
    assert cleaner.clean(cache, [tmp_path], dry_run = True) == (1, 2000)
    assert cleaner.clean(cache, [tmp_path]) == (1, 2000)
    assert sorted(os.listdir(store)) == ["own-2.0", "shared"]
    assert not versions["1.0"].exists()
    # In use, in the store and in the version that stayed.
    assert {p.name: p.stat().st_nlink for p in site.glob("*.pyd")} == {
        "own.pyd": 3,
        "shared.pyd": 3,
    }


def test_a_stop_at_any_moment_leaves_nothing_in_the_file_store(cleaner, tmp_path, monkeypatch):
    class Killed(BaseException):
        pass

    for stop in range(1, 20):
        home = tmp_path / str(stop)
        cache, site = home / "cache" / "uv", home / "unsloth_studio" / "lib"
        store = cache / "files-v0"
        store.mkdir(parents = True)
        (site / "pkg-3.0.dist-info").mkdir(parents = True)
        for version in ("1.0", "2.0"):
            archive = cache / "archive-v0" / version
            (archive / f"pkg-{version}.dist-info").mkdir(parents = True)
            (store / version).write_bytes(b"x" * 2000)
            for name in ("one.pyd", "same.pyd"):
                os.link(store / version, archive / name)
        (store / "shared").write_bytes(b"y" * 3000)
        for version in ("1.0", "2.0"):
            os.link(store / "shared", cache / "archive-v0" / version / "shared.pyd")

        calls = []

        def killed_after(real):
            def call(*arguments, **more):
                calls.append(1)
                if len(calls) >= stop:
                    raise Killed
                return real(*arguments, **more)

            return call

        with monkeypatch.context() as patch:
            for name in ("unlink", "rmdir"):
                patch.setattr(cleaner.os, name, killed_after(getattr(os, name)))
            try:
                cleaner.clean(cache, [home])
                finished = True
            except Killed:
                finished = False
        cleaner.clean(cache, [home])
        # An empty folder may stay, but no file.
        assert not [path for path in cache.glob("*-v0/**/*") if path.is_file()], stop
        if finished:
            break
    assert finished and stop > 5


@needs_uv
def test_the_step_of_the_setup_script_runs(studio, tmp_path):
    windows = os.name == "nt"
    text = (ROOT / "studio" / ("setup.ps1" if windows else "setup.sh")).read_text(
        encoding = "utf-8-sig"
    )
    step = text[text.index("# Versions that this update replaced stay") :]
    if windows:
        step = step[: step.index("# Footer")]
        python = studio.venv / "Scripts" / "python.exe"
        values = f"$ErrorActionPreference = 'Stop'\n$StudioHome = '{studio.home}'\n$_pycPython = '{python}'\n"
        script = tmp_path / "step.ps1"
        step = step.replace("$PSScriptRoot", f"'{ROOT / 'studio'}'")
        command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)]
    else:
        step = step[: step.index("# ── Footer")]
        values = f"set -euo pipefail\nSTUDIO_HOME='{studio.home}'\nVENV_DIR='{studio.venv}'\nSCRIPT_DIR='{ROOT / 'studio'}'\n_LLAMA_ONLY=0\n"
        script = tmp_path / "step.sh"
        command = ["bash", str(script)]
    script.write_text(values + step + "\necho done\n", encoding = "utf-8")
    done = subprocess.run(command, env = studio.env, capture_output = True, text = True)
    assert done.returncode == 0 and "done" in done.stdout, done.stdout + done.stderr
    assert "removed 1 old packages" in done.stdout
    assert "alpha-1.0" not in studio.cached()


def test_both_setup_scripts_run_it_last():
    for name, call in (
        ("setup.sh", '-I "$SCRIPT_DIR/clean_uv_cache.py" --studio-home "$STUDIO_HOME"'),
        ("setup.ps1", "-I $_uvcHelper --studio-home $StudioHome"),
    ):
        text = (ROOT / "studio" / name).read_text(encoding = "utf-8-sig")
        assert text.count(call) == 1
        assert text.rindex("precompile_bytecode.py") < text.index(call) < text.rindex("Footer")
