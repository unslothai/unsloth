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
from unsloth_pwsh_runner import run_pwsh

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
        for name in ("unsloth", "torch"):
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
    made.install("unsloth==1.0", "torch==1.0")
    made.install("torch==1.0", into = made.side)
    made.install("torch==2.0", into = made.engine)
    made.install("unsloth==2.0", "torch==3.0")
    assert made.cached() == ["torch-1.0", "torch-2.0", "torch-3.0", "unsloth-1.0", "unsloth-2.0"]
    return made


@needs_uv
def test_only_the_version_that_nothing_has_goes(studio):
    assert "No unused entries found" in studio.uv("cache", "prune"), "uv itself keeps old versions"
    assert "removed 1 old packages" in studio.clean()
    kept = ["torch-1.0", "torch-2.0", "torch-3.0", "unsloth-2.0"]
    assert studio.cached() == kept
    assert not [
        p for p in studio.cache.glob("files-v*/**/*") if p.is_file() and p.stat().st_nlink == 1
    ]
    assert studio.clean() == ""
    studio.uv("cache", "prune")
    assert studio.cached() == kept
    studio.install("unsloth==1.0")
    assert studio.cached() == sorted(["unsloth-1.0", *kept])


@needs_uv
def test_installed_packages_are_not_fetched_again(studio):
    studio.clean()
    before = {p.name for p in studio.cache.glob("archive-v*/*")}
    studio.install("--reinstall", "unsloth==2.0", "torch==3.0")
    assert {p.name for p in studio.cache.glob("archive-v*/*")} == before


@needs_uv
def test_an_update_that_changes_nothing_downloads_nothing(studio):
    """As the installer does: the newest version first, then the one that Studio wants."""
    for _ in range(2):
        for wanted in (("unsloth==3.0", "torch==3.0"), ("unsloth==2.0", "torch==2.0")):
            studio.install(*wanted)
        first = studio.cached()
        studio.clean()
    assert "unsloth-3.0" in first and "torch-3.0" in first and studio.cached() == first
    assert "unsloth-1.0" not in first


@needs_uv
def test_a_file_linked_from_anywhere_is_kept(studio, tmp_path):
    """Windows replaces a loaded .pyd only while the cache holds a second link to it."""
    (old,) = [
        p for p in studio.cache.glob("archive-v*/*") if (p / "unsloth-1.0.dist-info").exists()
    ]
    os.link(old / "unsloth" / "native.pyd", tmp_path / "loaded.pyd")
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
    assert "unsloth-1.0" in studio.cached()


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
        shutil.copytree(studio.cache, studio.home.parent / "elsewhere", symlinks = True)
        env = {"UV_CACHE_DIR": str(studio.home.parent / "elsewhere")}
    assert studio.clean(**env) == ""
    assert "unsloth-1.0" in studio.cached()


@needs_uv
def test_dry_run_removes_nothing(studio):
    assert "would remove 1 old" in studio.clean("--dry-run")
    assert "unsloth-1.0" in studio.cached()


@needs_uv
def test_a_removal_that_stops_half_way_is_finished_next_time(studio, cleaner, monkeypatch):
    real = cleaner.shutil.rmtree

    def busy(path, *rest, **more):
        if Path(path).name == "unsloth":
            raise PermissionError(13, "in use")
        real(path, *rest, **more)

    monkeypatch.setattr(cleaner.shutil, "rmtree", busy)
    assert cleaner.clean(studio.cache, [studio.home]) == (0, 0)
    monkeypatch.undo()
    assert cleaner.clean(studio.cache, [studio.home])[0] == 1
    assert "unsloth-1.0" not in studio.cached()


def _archive(
    cache: Path,
    name: str,
    version: str,
    pointer: str = "",
) -> None:
    folder = cache / "archive-v0" / f"{name}-{version}"
    (folder / f"{name}-{version}.dist-info").mkdir(parents = True)
    (folder / "data").write_bytes(b"x" * 1000)
    if pointer:
        link = cache / pointer / name / f"{version}-py3-none-any"
        link.parent.mkdir(parents = True, exist_ok = True)
        if os.name == "nt":
            link.write_text(f"archive-v0/{folder.name}", encoding = "utf-8")
        else:
            link.symlink_to(folder)


def _install(
    home: Path,
    *packages: str,
    environment = "unsloth_studio",
) -> Path:
    site = home / environment / "lib"
    for package in packages:
        (site / f"{package}.dist-info").mkdir(parents = True)
    return site


@pytest.mark.parametrize(
    "installed, cached, goes",
    [
        ("torch-2.11.0+cu130", "torch-2.10.0+cu130", True),
        ("torch-2.11.0+cu130", "torch-2.13.0", False),
        ("torch-2.11.0+cu130", "torch-2.11.0", False),
        ("torch-2.11.0+cu130", "torch-2.11+cu128", False),
        ("unsloth-2026.12.14", "unsloth-2026.12.9", True),
        ("unsloth-2026.12.14.post2", "unsloth-2026.12.14.post1", True),
        ("unsloth_zoo-2026.12.9", "unsloth_zoo-2026.12.8", True),
        ("nvidia_cublas-13.1.1.3", "nvidia_cublas-13.0.0.19", True),
        ("nvidia_cublas-13.1.1.3", "nvidia_cublas-13.4.3.11", False),
        # The installer takes these for a moment, or they are not PyTorch.
        ("torchao-0.17.0", "torchao-0.16.0", False),
        ("transformers-5.5.4", "transformers-5.17.0", False),
        ("transformers-5.5.4", "transformers-5.3.0", False),
        ("numpy-2.4.0", "setuptools-84.2.1", False),
        # Intel: the installer takes triton and then removes it for triton-xpu.
        ("triton_xpu-3.6.0", "triton-3.9.0", False),
    ],
)
def test_what_an_update_replaced(cleaner, tmp_path, installed, cached, goes):
    cache = tmp_path / "cache" / "uv"
    for package in (installed, cached):
        _archive(cache, *package.split("-"))
    assert cleaner.clean(cache, [tmp_path]) == (0, 0), "no environment was found: remove nothing"
    _install(tmp_path, installed)
    assert cleaner.clean(cache, [tmp_path], budget = -1) == (0, 0)
    assert cleaner.clean(cache, [tmp_path]) == ((1, 1000) if goes else (0, 0))
    assert (cache / "archive-v0" / cached).exists() != goes
    assert (cache / "archive-v0" / installed).exists()


def test_older_than_every_environment(cleaner, tmp_path):
    """The torch of an engine can be newer than the one that the installer takes for a moment."""
    cache = tmp_path / "cache" / "uv"
    for version in ("2.10.0", "2.12.0"):
        _archive(cache, "torch", version)
    _install(tmp_path, "torch-2.11.0")
    _install(tmp_path, "torch-2.13.0", environment = "engine")
    assert cleaner.clean(cache, [tmp_path])[0] == 1
    assert os.listdir(cache / "archive-v0") == ["torch-2.12.0"]


def test_the_runtime_of_the_old_torch_goes_with_it(cleaner, tmp_path):
    cache = tmp_path / "cache" / "uv"
    for name in ("nvidia_cublas_cu12", "cuda_toolkit", "rocm_sdk_core", "mkl"):
        _archive(cache, name, "12.8")
    assert cleaner.clean(cache, [tmp_path]) == (0, 0)
    _install(tmp_path, "torch-2.11.0+cu130")
    _archive(cache, "torch", "2.11.0+cu128")
    assert cleaner.clean(cache, [tmp_path]) == (0, 0), "a torch that stays may need it"
    shutil.rmtree(cache / "archive-v0" / "torch-2.11.0+cu128")
    _archive(cache, "torch", "2.10.0+cu128")
    assert cleaner.clean(cache, [tmp_path]) == (5, 5000)


@pytest.mark.parametrize("checkout", ["2026.12.14", "2026.12.17"])
def test_a_checkout_over_the_newest_release(cleaner, tmp_path, checkout):
    """`install.sh --local` takes that release each time, also when the checkout is newer."""
    cache = tmp_path / "cache" / "uv"
    site = _install(tmp_path, f"unsloth-{checkout}", f"unsloth_zoo-{checkout}")
    for name in ("unsloth", "unsloth_zoo"):
        (site / f"{name}-{checkout}.dist-info" / "direct_url.json").write_text("{}")
        _archive(cache, name, "2026.12.3", "wheels-v6/pypi")
        _archive(cache, name, "2026.12.14", "wheels-v6/pypi")
    if checkout != "2026.12.14":
        _archive(cache, "unsloth_zoo", checkout, "sdists-v9/git/a")
    assert cleaner.clean(cache, [tmp_path]) == (2, 2000)
    assert not list(cache.glob("archive-v0/*2026.12.3"))
    assert cleaner.clean(cache, [tmp_path]) == (0, 0)


def test_a_slow_search_does_not_use_up_the_time_to_remove(cleaner, tmp_path, monkeypatch):
    cache, clock = tmp_path / "cache" / "uv", [0.0]
    _archive(cache, "torch", "1.0")
    _install(tmp_path, "torch-2.0")
    real = cleaner._files

    def slow(archive):
        clock[0] += 2 * cleaner.BUDGET_SECONDS
        return real(archive)

    monkeypatch.setattr(cleaner, "_files", slow)
    monkeypatch.setattr(cleaner.time, "monotonic", lambda: clock[0])
    assert cleaner.clean(cache, [tmp_path]) == (1, 1000)


def test_the_file_store_of_uv_0_14(cleaner, tmp_path):
    """files-v0 links every file once more, and equal files of two versions are one file."""
    cache, site = tmp_path / "cache" / "uv", tmp_path / "unsloth_studio" / "lib"
    store = cache / "files-v0" / "ab"
    store.mkdir(parents = True)
    (site / "torch-2.0.dist-info").mkdir(parents = True)
    versions = {}
    for version in ("1.0", "2.0"):
        versions[version] = archive = cache / "archive-v0" / version
        (archive / f"torch-{version}.dist-info").mkdir(parents = True)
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
        (site / "torch-3.0.dist-info").mkdir(parents = True)
        for version in ("1.0", "2.0"):
            archive = cache / "archive-v0" / version
            (archive / f"torch-{version}.dist-info").mkdir(parents = True)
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
    run = run_pwsh if windows else subprocess.run
    done = run(command, env = studio.env, capture_output = True, text = True)
    assert done.returncode == 0 and "done" in done.stdout, done.stdout + done.stderr
    assert "removed 1 old packages" in done.stdout
    assert "unsloth-1.0" not in studio.cached()


def test_both_setup_scripts_run_it_last():
    for name, call in (
        ("setup.sh", '-I "$SCRIPT_DIR/clean_uv_cache.py" --studio-home "$STUDIO_HOME"'),
        ("setup.ps1", "-I $_uvcHelper --studio-home $StudioHome"),
    ):
        text = (ROOT / "studio" / name).read_text(encoding = "utf-8-sig")
        assert text.count(call) == 1
        assert text.rindex("precompile_bytecode.py") < text.index(call) < text.rindex("Footer")
