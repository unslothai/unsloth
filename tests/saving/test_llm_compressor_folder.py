# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth AI Inc. team. All rights reserved.

"""Under transformers 5 a compressed-tensors export takes llm-compressor from a folder of its own: nothing is installed into
the environment, and a failed download leaves no half of the folder behind."""

import importlib.metadata
import importlib.util
import os
import subprocess
from pathlib import Path

import pytest

from unsloth import save
from unsloth.utils import llm_compressor_folder as folder


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    for name in (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "UNSLOTH_DISABLE_LLM_COMPRESSOR_AUTOINSTALL",
        "UNSLOTH_COMPRESSED_QUANTIZE_PYTHONPATH",
        "UNSLOTH_HOME",
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(folder, "_installed_one_fits", lambda version: False)
    return tmp_path


def _fake_run(
    monkeypatch,
    code = 0,
    probe = 0,
    output = "",
):
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if "--target" in cmd:
            target = Path(cmd[cmd.index("--target") + 1])
            (target / "llmcompressor").mkdir()
            return subprocess.CompletedProcess(cmd, code, stdout = output)
        return subprocess.CompletedProcess(cmd, probe, stderr = output)

    monkeypatch.setattr(folder.subprocess, "run", run)
    return calls


def _left(home):
    parent = home / ".unsloth" / "llm-compressor"
    return sorted(os.listdir(parent)) if parent.is_dir() else []


@pytest.mark.parametrize(
    "version, release",
    [
        ("5.10.1", "llmcompressor==0.13.0"),
        ("5.17.0", "llmcompressor==0.15.0"),
        ("5.27.1", "llmcompressor==0.16.0"),
        ("5.27.1+abc", "llmcompressor==0.16.0"),
        ("5.8.1", None),
        ("5.22.0", None),
        ("5.28.0", None),
    ],
)
def test_release_for_a_transformers(version, release):
    packages = folder._packages(version)
    assert (packages and packages[0][0]) == release


def _package(place):
    """A small `llmcompressor` with the two names the export needs."""
    modifiers = place / "llmcompressor" / "modifiers"
    (modifiers / "quantization").mkdir(parents = True)
    (place / "llmcompressor" / "__init__.py").write_text("oneshot = None")
    (modifiers / "__init__.py").write_text("")
    (modifiers / "quantization" / "__init__.py").write_text("QuantizationModifier = None")


def test_a_fresh_process_imports_from_the_folder_only(tmp_path, monkeypatch):
    """With a real process: the folder has to reach it, in front of what the caller had on PYTHONPATH."""
    full, empty, callers = tmp_path / "full", tmp_path / "empty", tmp_path / "callers"
    for place in (full, empty, callers):
        place.mkdir()
    _package(full)
    (callers / "llmcompressor.py").write_text("raise ImportError('the wrong one')")
    monkeypatch.setenv("PYTHONPATH", str(callers))
    assert folder._imports(str(full)) is None
    assert "the wrong one" in folder._imports(str(empty))
    monkeypatch.delenv("PYTHONPATH")
    assert folder._imports(str(full)) is None
    (full / "llmcompressor" / "__init__.py").write_text("import no_such_module_here")
    assert "no_such_module_here" in folder._imports(str(full))


def test_a_download_is_imported_before_it_is_kept(home, monkeypatch):
    """Only the installer is replaced: it puts a small package into the folder it is given."""
    real, installs = subprocess.run, []

    def run(cmd, **kwargs):
        if "--target" not in cmd:
            return real(cmd, **kwargs)
        installs.append(cmd)
        _package(Path(cmd[cmd.index("--target") + 1]))
        return subprocess.CompletedProcess(cmd, 0, stdout = "")

    monkeypatch.setattr(folder.subprocess, "run", run)
    for _ in range(2):  # fetched, then found
        path, problem = folder.llm_compressor_folder("5.27.1")
        assert problem is None and (Path(path) / "llmcompressor").is_dir()
    assert len(installs) == 1


def test_every_package_is_an_exact_version_with_its_sha256():
    for _, _, packages in folder.RELEASES:
        for name, digest in packages + folder.WINDOWS:
            assert name.count("==") == 1 and len(digest) == 64 and int(digest, 16)


def test_the_wheels_go_into_the_folder_and_nothing_else_moves(home, monkeypatch, capsys):
    calls = _fake_run(monkeypatch)
    path, problem = folder.llm_compressor_folder("5.27.1")
    assert problem is None and _left(home) == ["0.16.0-0.21.0"]
    assert path == str(home / ".unsloth" / "llm-compressor" / "0.16.0-0.21.0")
    install = next(cmd for cmd, _ in calls if "--target" in cmd)
    for option in ("--no-deps", "--only-binary"):
        assert option in install
    assert "torch" not in " ".join(install) and "transformers" not in " ".join(install)
    said = capsys.readouterr().out
    assert said.count("\n") == 1 and "0.16.0" in said and "1 MB" in said and path in said
    calls.clear()  # the second export fetches nothing and says nothing
    assert folder.llm_compressor_folder("5.27.1", allow_download = False) == (path, None)
    assert not any("--target" in cmd for cmd, _ in calls) and not capsys.readouterr().out


@pytest.mark.parametrize("pip", [True, False])
def test_both_installers_check_the_hashes(home, monkeypatch, pip):
    calls, find_spec = _fake_run(monkeypatch), importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: (object() if pip else None) if name == "pip" else find_spec(name, *a),
    )
    monkeypatch.setattr(folder.shutil, "which", lambda name: name)
    assert folder.llm_compressor_folder("5.27.1")[1] is None
    install = next(cmd for cmd, _ in calls if "--target" in cmd)
    assert ("pip" in install[:3]) and (install[0] == "uv") is not pip
    assert ("--require-hashes" if pip else "--verify-hashes") in install


@pytest.mark.parametrize("code, probe", [(1, 0), (0, 1)])
def test_a_failed_download_leaves_nothing_and_says_what_works(home, monkeypatch, code, probe):
    _fake_run(monkeypatch, code, probe, "ERROR: Could not reach the index")
    monkeypatch.setattr(
        save, "_transformers_exceeds_llm_compressor_ceiling", lambda: (True, "5.27.1")
    )
    monkeypatch.setattr(save, "unsloth_generic_save", lambda **kwargs: pytest.fail("merged"))
    monkeypatch.chdir(home)
    with pytest.raises(RuntimeError) as error:
        save._unsloth_save_compressed_tensors(None, None, "model", "MXFP8", False, "mxfp8")
    assert "Could not reach the index" in str(error.value)
    assert save._WITHOUT_LLM_COMPRESSOR in str(error.value)
    assert _left(home) == [] and not (home / "model").exists()


@pytest.mark.parametrize("trouble", ["a file", "read-only", "full disk", "no home", "unreadable"])
def test_a_home_that_cannot_be_used_says_what_works(home, monkeypatch, trouble):
    _fake_run(monkeypatch)
    root = home / ".unsloth"
    monkeypatch.setattr(
        save, "_transformers_exceeds_llm_compressor_ceiling", lambda: (True, "5.27.1")
    )
    monkeypatch.setattr(save, "unsloth_generic_save", lambda **kwargs: pytest.fail("merged"))

    def fails(error):
        def call(*args, **kwargs):
            raise error

        return call

    with monkeypatch.context() as patch:
        if trouble == "a file":
            root.write_text("")
        elif trouble == "read-only":
            if os.name == "nt" or os.geteuid() == 0:
                pytest.skip("this user may write everywhere")
            root.mkdir()
            root.chmod(0o500)
        elif trouble == "full disk":
            patch.setattr(Path, "write_text", fails(OSError(28, "No space left on device")))
        elif trouble == "no home":
            patch.setattr(Path, "home", fails(RuntimeError("Could not determine home directory.")))
        else:
            patch.setattr(Path, "is_dir", fails(PermissionError(13, "Permission denied")))
        with pytest.raises(RuntimeError) as error:
            save._unsloth_save_compressed_tensors(None, None, "model", "MXFP8", False, "mxfp8")
    if trouble == "read-only":
        root.chmod(0o700)
    assert "0.16.0" in str(error.value) and save._WITHOUT_LLM_COMPRESSOR in str(error.value)
    assert _left(home) == []


def test_unsloth_home_moves_the_folder(home, monkeypatch):
    _fake_run(monkeypatch)
    monkeypatch.setenv("UNSLOTH_HOME", str(home / "elsewhere"))
    path, problem = folder.llm_compressor_folder("5.27.1")
    assert problem is None and path == str(home / "elsewhere" / "llm-compressor" / "0.16.0-0.21.0")
    assert not (home / ".unsloth").exists()


@pytest.mark.parametrize(
    "name", ["HF_HUB_OFFLINE", "UNSLOTH_DISABLE_LLM_COMPRESSOR_AUTOINSTALL", None]
)
def test_nothing_is_fetched_when_downloads_are_off(home, monkeypatch, name):
    calls = _fake_run(monkeypatch)
    if name:
        monkeypatch.setenv(name, "1")
    path, problem = folder.llm_compressor_folder("5.27.1", allow_download = name is not None)
    assert path is None and "0.16.0" in problem and calls == [] and _left(home) == []


@pytest.mark.parametrize(
    "pin, fits", [("transformers<=5.27.1,>=5.24.0", True), ("transformers<=5.10.1,>=5.9.0", False)]
)
def test_an_installed_release_is_used_if_it_declares_the_transformers(monkeypatch, pin, fits):
    monkeypatch.setattr(importlib.metadata, "requires", lambda name: ["torch>=2.0", pin])
    monkeypatch.setattr(folder, "_imports", lambda path: None)
    assert folder._installed_one_fits("5.27.1") is fits
    if fits:
        assert folder.llm_compressor_folder("5.27.1", allow_download = False) == ("", None)


def test_the_second_process_keeps_the_callers_pythonpath(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "mine")
    assert folder.child_pythonpath("own") == "own" + os.pathsep + "mine"
    assert folder.child_pythonpath("") == "mine"
