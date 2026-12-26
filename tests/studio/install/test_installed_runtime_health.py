# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = PACKAGE_ROOT / "studio" / "install_llama_prebuilt.py"
SPEC = importlib.util.spec_from_file_location("studio_install_llama_prebuilt", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
ILP = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ILP
SPEC.loader.exec_module(ILP)


def _installed(tmp_path: Path, *, binaries: bool = False) -> Path:
    root = tmp_path / "llama.cpp"
    host = ILP.platform_only_host()
    runtime_dir = ILP.install_runtime_dir(root, host)
    runtime_dir.mkdir(parents = True)
    (root / "UNSLOTH_PREBUILT_INFO.json").write_text(
        json.dumps({"release_tag": "b10830-mix-d5c17a0", "tag": "b10830"}) + "\n",
        encoding = "utf-8",
    )
    if binaries:
        ext = ".exe" if host.is_windows else ""
        for name in ("server", "quantize"):
            binary = runtime_dir / f"llama-{name}{ext}"
            binary.write_text("x", encoding = "utf-8")
            os.chmod(binary, 0o755)
    return root


def test_no_marker_is_not_installed_rather_than_broken(tmp_path):
    """None, not False: a user who never installed a runtime must not be repaired."""
    (tmp_path / "llama.cpp").mkdir()
    assert ILP.installed_runtime_health(tmp_path / "llama.cpp") is None
    assert ILP.installed_runtime_health(tmp_path / "nothing-here") is None


def test_a_marker_without_its_runtime_directory_is_broken(tmp_path):
    root = tmp_path / "llama.cpp"
    root.mkdir()
    (root / "UNSLOTH_PREBUILT_INFO.json").write_text("{}\n", encoding = "utf-8")
    assert ILP.installed_runtime_health(root) == (False, "llama_runtime_dir_missing")


def test_an_empty_runtime_directory_is_broken_not_healthy(tmp_path):
    root = _installed(tmp_path)
    assert ILP.installed_runtime_health(root) == (False, "llama_runtime_payload_incomplete")


def test_the_verdict_is_delegated_to_the_payload_tables(tmp_path, monkeypatch):
    root = _installed(tmp_path, binaries = True)
    monkeypatch.setattr(ILP, "_kept_install_payload_is_healthy", lambda *_: True)
    assert ILP.installed_runtime_health(root) == (True, "")


def test_the_default_root_is_the_managed_install_dir(tmp_path, monkeypatch):
    root = _installed(tmp_path)
    monkeypatch.setattr(ILP, "default_managed_llama_dir", lambda: root)
    assert ILP.installed_runtime_health() == (False, "llama_runtime_payload_incomplete")


def test_platform_only_host_agrees_with_a_detected_host_on_the_platform_facts():
    cheap = ILP.platform_only_host()
    detected = ILP.detect_host()
    for field in ("system", "is_windows", "is_linux", "is_macos", "is_x86_64", "is_arm64"):
        assert getattr(cheap, field) == getattr(detected, field), field
    assert cheap.machine == detected.machine.lower()


def test_platform_only_host_does_not_probe_for_gpus(monkeypatch):
    """detect_host() runs nvidia-smi."""

    def refuse(*args, **kwargs):
        raise AssertionError("platform_only_host must not run a subprocess")

    monkeypatch.setattr(ILP.subprocess, "run", refuse)
    monkeypatch.setattr(ILP.shutil, "which", refuse)
    host = ILP.platform_only_host()
    assert host.nvidia_smi is None
    assert host.has_usable_nvidia is False
    assert host.compute_caps == []


@pytest.mark.parametrize("broken", [OSError("denied"), RuntimeError("boom")])
def test_a_probe_that_raises_is_not_swallowed_here(tmp_path, monkeypatch, broken):
    root = _installed(tmp_path)

    def raise_it(*_):
        raise broken

    monkeypatch.setattr(ILP, "_kept_install_payload_is_healthy", raise_it)
    with pytest.raises(type(broken)):
        ILP.installed_runtime_health(root)


def test_a_quarantined_llama_server_is_caught_even_with_a_complete_payload(tmp_path, monkeypatch):
    """Payload groups name libraries only."""
    root = _installed(tmp_path, binaries = True)
    monkeypatch.setattr(ILP, "_kept_install_payload_is_healthy", lambda *_: True)
    host = ILP.platform_only_host()
    ext = ".exe" if host.is_windows else ""
    (ILP.install_runtime_dir(root, host) / f"llama-server{ext}").unlink()
    assert ILP.installed_runtime_health(root) == (False, "llama_runtime_binaries_missing")


def test_llama_quantize_is_required_because_the_setup_scripts_require_it(tmp_path, monkeypatch):
    """No stricter than the repair: _existing_install_runs demands both binaries."""
    root = _installed(tmp_path, binaries = True)
    monkeypatch.setattr(ILP, "_kept_install_payload_is_healthy", lambda *_: True)
    host = ILP.platform_only_host()
    ext = ".exe" if host.is_windows else ""
    (ILP.install_runtime_dir(root, host) / f"llama-quantize{ext}").unlink()
    assert ILP.installed_runtime_health(root) == (False, "llama_runtime_binaries_missing")


def test_an_explicit_host_overrides_the_detected_platform(tmp_path):
    root = tmp_path / "llama.cpp"
    (root / "build" / "bin" / "Release").mkdir(parents = True)
    (root / "UNSLOTH_PREBUILT_INFO.json").write_text("{}\n", encoding = "utf-8")
    windows = ILP.detect_host()
    windows = type(windows)(
        **{
            **windows.__dict__,
            "system": "Windows",
            "is_windows": True,
            "is_linux": False,
            "is_macos": False,
        }
    )
    assert ILP.installed_runtime_health(root, host = windows)[1] != "llama_runtime_dir_missing"


def test_a_marker_that_exists_but_does_not_parse_is_still_graded(tmp_path):
    root = _installed(tmp_path, binaries = True)
    (root / "UNSLOTH_PREBUILT_INFO.json").write_text('{"release_tag": "b108', encoding = "utf-8")
    assert ILP.load_prebuilt_metadata(root) is None
    assert ILP.installed_runtime_health(root) == (False, "llama_runtime_payload_incomplete")


def test_an_unparsable_marker_over_a_complete_tree_is_still_healthy(tmp_path, monkeypatch):
    """Unreadable-marker trees are kept, so calling them broken would loop repair."""
    root = _installed(tmp_path, binaries = True)
    (root / "UNSLOTH_PREBUILT_INFO.json").write_text("not json", encoding = "utf-8")
    monkeypatch.setattr(ILP, "_kept_install_payload_is_healthy", lambda *_: True)
    assert ILP.installed_runtime_health(root) == (True, "")


def test_an_absent_marker_is_still_not_installed(tmp_path):
    root = _installed(tmp_path, binaries = True)
    (root / "UNSLOTH_PREBUILT_INFO.json").unlink()
    assert ILP.installed_runtime_health(root) is None


def _windows_host():
    host = ILP.platform_only_host()
    return type(host)(
        **{
            **host.__dict__,
            "system": "Windows",
            "machine": "amd64",
            "is_windows": True,
            "is_linux": False,
            "is_macos": False,
            "is_x86_64": True,
            "is_arm64": False,
        }
    )


"""What a published Windows bundle ships, checked against
app-b10798-mix-659e406-windows-x64-cpu.zip."""
_PUBLISHED_WINDOWS_PAYLOAD = (
    "llama.dll",
    "llama-common.dll",
    "llama-server.exe",
    "llama-server-impl.dll",
    "llama-quantize.exe",
    "llama-quantize-impl.dll",
    "ggml.dll",
    "ggml-base.dll",
    "ggml-cpu-haswell.dll",
    "mtmd.dll",
)


def _windows_tree(tmp_path: Path, names, *, marker: str) -> Path:
    root = tmp_path / "llama.cpp"
    host = _windows_host()
    runtime_dir = ILP.install_runtime_dir(root, host)
    runtime_dir.mkdir(parents = True)
    for name in names:
        binary = runtime_dir / name
        binary.write_text("x", encoding = "utf-8")
        os.chmod(binary, 0o755)
    (root / "UNSLOTH_PREBUILT_INFO.json").write_text(marker, encoding = "utf-8")
    return root


def test_an_unparseable_marker_over_a_prebuilt_tree_still_owes_the_shared_payload(tmp_path):
    host = _windows_host()
    root = _windows_tree(tmp_path, _PUBLISHED_WINDOWS_PAYLOAD, marker = '{"release_tag": "b108')
    assert ILP.load_prebuilt_metadata(root) is None
    assert ILP.installed_runtime_health(root, host = host) == (True, "")

    quarantined = ILP.install_runtime_dir(root, host) / "ggml-base.dll"
    quarantined.rename(quarantined.with_suffix(".dll.quarantine"))
    assert ILP.installed_runtime_health(root, host = host) == (
        False,
        "llama_runtime_payload_incomplete",
    )


def test_an_unparseable_marker_over_a_source_build_stays_lenient(tmp_path):
    host = _windows_host()
    root = _windows_tree(
        tmp_path,
        ("llama.dll", "llama-server.exe", "llama-quantize.exe"),
        marker = "not json",
    )
    assert ILP.installed_runtime_health(root, host = host) == (True, "")
    assert ILP._tree_looks_prebuilt(root, host) is False


def test_the_windows_quantize_implementation_is_required_alongside_the_server_one(tmp_path):
    host = _windows_host()
    root = _windows_tree(
        tmp_path,
        _PUBLISHED_WINDOWS_PAYLOAD,
        marker = json.dumps({"source": "published", "tag": "b10798"}),
    )
    assert ILP.installed_runtime_health(root, host = host) == (True, "")
    (ILP.install_runtime_dir(root, host) / "llama-quantize-impl.dll").unlink()
    assert ILP.installed_runtime_health(root, host = host) == (
        False,
        "llama_runtime_payload_incomplete",
    )


def test_the_hip_backend_module_is_required_by_name_not_by_anything_hip_shaped(tmp_path):
    """ggml-hip.dll is required by name, since a '*hip*' glob matches other ROCm libraries."""
    groups = ILP.runtime_payload_health_groups(
        "windows-rocm", source_label = "published", tag = "b10798"
    )
    hip_groups = [group for group in groups if any("hip" in name for name in group)]
    assert hip_groups == [["ggml-hip*.dll"]]

    host = _windows_host()
    root = _windows_tree(
        tmp_path,
        _PUBLISHED_WINDOWS_PAYLOAD
        + ("amdhip64_7.dll", "hipblas.dll", "libhipblaslt.dll", "ggml-hip.dll"),
        marker = json.dumps({"source": "published", "tag": "b10798", "install_kind": "windows-rocm"}),
    )
    runtime_dir = ILP.install_runtime_dir(root, host)
    assert ILP._runtime_payload_has(root, host, groups) is True
    (runtime_dir / "ggml-hip.dll").unlink()
    assert (
        ILP._runtime_payload_has(root, host, groups) is False
    ), "the three remaining hip-named libraries must not stand in for the ggml backend"


def test_a_dangling_library_symlink_does_not_count_as_present(tmp_path):
    if os.name == "nt":
        pytest.skip("the shipped Windows payload has no symlink chains")
    root = _installed(tmp_path, binaries = True)
    host = ILP.platform_only_host()
    runtime_dir = ILP.install_runtime_dir(root, host)
    groups = ILP.runtime_payload_health_groups("linux-cpu")
    real = []
    for group in groups:
        stem = group[0].replace("*", "")
        target = runtime_dir / f"{stem}.0.9.8"
        target.write_text("x", encoding = "utf-8")
        soname = runtime_dir / f"{stem}.0"
        os.symlink(target.name, soname)
        os.symlink(soname.name, runtime_dir / stem)
        real.append(target)
    assert ILP._runtime_payload_has(root, host, groups) is True

    real[0].unlink()
    assert (runtime_dir / groups[0][0].replace("*", "")).is_symlink()
    assert ILP._runtime_payload_has(root, host, groups) is False


def test_a_directory_matching_a_payload_pattern_is_not_a_library(tmp_path):
    root = _installed(tmp_path, binaries = True)
    host = ILP.platform_only_host()
    groups = [["libllama.so*"]]
    (ILP.install_runtime_dir(root, host) / "libllama.so.0").mkdir()
    assert ILP._runtime_payload_has(root, host, groups) is False


@pytest.mark.parametrize("suffix", [".vir", ".quarantined", "_infected"])
def test_a_library_renamed_in_place_no_longer_satisfies_its_group(tmp_path, suffix):
    if os.name == "nt":
        pytest.skip("the Windows groups name the extension, so a suffix misses them already")
    root = _installed(tmp_path, binaries = True)
    host = ILP.platform_only_host()
    runtime_dir = ILP.install_runtime_dir(root, host)
    groups = ILP.runtime_payload_health_groups("linux-cpu")
    for group in groups:
        (runtime_dir / f"{group[0].replace('*', '')}.0").write_text("x", encoding = "utf-8")
    assert ILP._runtime_payload_has(root, host, groups) is True

    soname = runtime_dir / f"{groups[0][0].replace('*', '')}.0"
    soname.rename(soname.with_name(soname.name + suffix))
    assert ILP._runtime_payload_has(root, host, groups) is False


def test_a_renamed_library_does_not_stand_in_for_its_own_soname(tmp_path):
    if os.name == "nt":
        pytest.skip("the Windows groups name the extension, so a suffix misses them already")
    root = _installed(tmp_path, binaries = True)
    host = ILP.platform_only_host()
    runtime_dir = ILP.install_runtime_dir(root, host)
    published = ILP.runtime_payload_health_groups(
        "linux-cpu", source_label = "published", tag = "b10830"
    )
    for group in published:
        (runtime_dir / f"{group[0].replace('*', '')}.0").write_text("x", encoding = "utf-8")
    assert ILP.installed_runtime_health(root, host = host) == (True, "")

    victim = runtime_dir / "libggml-base.so.0"
    victim.rename(runtime_dir / "libggml-base.so.0.vir")
    assert ILP.installed_runtime_health(root, host = host) == (
        False,
        "llama_runtime_payload_incomplete",
    )


def test_an_entrypoint_is_still_a_file_the_loader_would_start(tmp_path):
    """Rejection is keyed on `.so` in the name; rejecting entrypoints or DLLs would loop repair."""
    for name in ("llama-server", "llama-server.exe", "ggml-base.dll", "libggml.0.dylib"):
        entry = tmp_path / name
        entry.write_text("x", encoding = "utf-8")
        assert ILP._payload_match_is_loadable(entry) is True, name


@pytest.mark.parametrize("name", ["llama-server", "libggml-base.so.0", "ggml-base.dll"])
def test_a_zero_length_file_is_not_a_payload_or_an_entrypoint(tmp_path, name):
    empty = tmp_path / name
    empty.write_text("", encoding = "utf-8")
    assert ILP._payload_match_is_loadable(empty) is False
    assert ILP._entrypoint_is_runnable(empty, ILP.platform_only_host()) is False

    empty.write_text("x", encoding = "utf-8")
    assert ILP._payload_match_is_loadable(empty) is True


def test_a_truncated_llama_server_is_broken_not_healthy(tmp_path):
    if os.name == "nt":
        host = _windows_host()
        root = _windows_tree(
            tmp_path,
            _PUBLISHED_WINDOWS_PAYLOAD,
            marker = json.dumps({"source": "published", "tag": "b10830"}),
        )
    else:
        host = _macos_host()
        root = _macos_tree(tmp_path)
    assert ILP.installed_runtime_health(root, host = host) == (True, "")

    ext = ".exe" if host.is_windows else ""
    (ILP.install_runtime_dir(root, host) / f"llama-server{ext}").write_text("", encoding = "utf-8")
    assert ILP.installed_runtime_health(root, host = host) == (
        False,
        "llama_runtime_binaries_missing",
    )


def test_a_legacy_windows_cuda_marker_still_owes_the_paired_runtime(tmp_path):
    """Any present cudart trio member means all three are owed."""
    host = _windows_host()
    trio = ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll")
    marker = json.dumps({"source": "published", "tag": "b10830", "backend": "cuda"})
    root = _windows_tree(
        tmp_path, _PUBLISHED_WINDOWS_PAYLOAD + ("ggml-cuda.dll",) + trio, marker = marker
    )
    assert ILP._kept_install_payload_is_healthy(root, host) is True

    (ILP.install_runtime_dir(root, host) / "cublasLt64_12.dll").unlink()
    assert (
        ILP._kept_install_payload_is_healthy(root, host) is False
    ), "the two remaining members must not stand in for the third"

    bare = _windows_tree(
        tmp_path / "bare", _PUBLISHED_WINDOWS_PAYLOAD + ("ggml-cuda.dll",), marker = marker
    )
    assert ILP._kept_install_payload_is_healthy(bare, host) is True


def _macos_host():
    host = ILP.platform_only_host()
    return type(host)(
        **{
            **host.__dict__,
            "system": "Darwin",
            "is_windows": False,
            "is_linux": False,
            "is_macos": True,
            "machine": "arm64",
            "is_x86_64": False,
            "is_arm64": True,
            "macos_version": (15, 5),
        }
    )


def _macos_payload(runtime_dir: Path) -> None:
    for stem, version in (
        ("libllama-common", "0.4.0"),
        ("libllama", "0.4.0"),
        ("libmtmd", "0.4.0"),
        ("libggml", "0.23.0"),
        ("libggml-base", "0.23.0"),
        ("libggml-cpu", "0.23.0"),
        ("libggml-metal", "0.23.0"),
        ("libggml-blas", "0.23.0"),
        ("libggml-rpc", "0.23.0"),
    ):
        (runtime_dir / f"{stem}.{version}.dylib").write_text("x", encoding = "utf-8")
        os.symlink(f"{stem}.{version}.dylib", runtime_dir / f"{stem}.0.dylib")
        os.symlink(f"{stem}.0.dylib", runtime_dir / f"{stem}.dylib")
    # The impl split ships UNVERSIONED plain files, no libX.0 chain.
    for stem in ("libllama-server-impl", "libllama-quantize-impl"):
        (runtime_dir / f"{stem}.dylib").write_text("x", encoding = "utf-8")


def _macos_tree(tmp_path: Path) -> Path:
    root = tmp_path / "llama.cpp"
    runtime_dir = root / "build" / "bin"
    runtime_dir.mkdir(parents = True)
    (root / "UNSLOTH_PREBUILT_INFO.json").write_text(
        json.dumps({"tag": "b10840", "release_tag": "b10840-mix-d5c17a0", "source": "published"}),
        encoding = "utf-8",
    )
    for name in ("server", "quantize"):
        binary = runtime_dir / f"llama-{name}"
        binary.write_text("x", encoding = "utf-8")
        os.chmod(binary, 0o755)
    _macos_payload(runtime_dir)
    return root


@pytest.mark.skipif(os.name == "nt", reason = "the fixture needs POSIX symlinks")
def test_a_complete_macos_payload_is_healthy(tmp_path):
    assert ILP.installed_runtime_health(_macos_tree(tmp_path), host = _macos_host()) == (True, "")


@pytest.mark.skipif(os.name == "nt", reason = "the fixture needs POSIX symlinks")
@pytest.mark.parametrize(
    "stem",
    ["libllama-common", "libllama", "libggml", "libggml-base", "libggml-cpu", "libmtmd"],
)
def test_each_essential_macos_dylib_is_required_on_its_own(tmp_path, stem):
    """The dot in each pattern keeps a sibling libggml-* from satisfying libggml."""
    root = _macos_tree(tmp_path)
    runtime_dir = root / "build" / "bin"
    for path in [p for p in runtime_dir.iterdir() if p.name.split(".")[0] == stem]:
        path.unlink()
    assert ILP.installed_runtime_health(root, host = _macos_host()) == (
        False,
        "llama_runtime_payload_incomplete",
    )


@pytest.mark.skipif(os.name == "nt", reason = "the fixture needs POSIX symlinks")
def test_losing_only_the_macos_chain_target_is_caught(tmp_path):
    root = _macos_tree(tmp_path)
    (root / "build" / "bin" / "libggml.0.23.0.dylib").unlink()
    assert ILP.installed_runtime_health(root, host = _macos_host()) == (
        False,
        "llama_runtime_payload_incomplete",
    )


@pytest.mark.skipif(os.name == "nt", reason = "the fixture needs POSIX symlinks")
def test_the_macos_accelerator_backends_are_not_required(tmp_path):
    """Over-strictness drives repair loops: a bundle may lack metal, blas, rpc."""
    root = _macos_tree(tmp_path)
    runtime_dir = root / "build" / "bin"
    for path in [
        p
        for p in runtime_dir.iterdir()
        if p.name.startswith(("libggml-metal", "libggml-blas", "libggml-rpc"))
    ]:
        path.unlink()
    assert ILP.installed_runtime_health(root, host = _macos_host()) == (True, "")


@pytest.mark.skipif(os.name == "nt", reason = "the fixture needs POSIX symlinks")
def test_losing_the_macos_install_name_link_is_caught(tmp_path):
    """dyld loads libggml.0.dylib, the middle link (Codex 3959620556)."""
    root = _macos_tree(tmp_path)
    runtime_dir = root / "build" / "bin"
    (runtime_dir / "libggml.0.dylib").unlink()
    assert (runtime_dir / "libggml.0.23.0.dylib").is_file()
    assert ILP.installed_runtime_health(root, host = _macos_host()) == (
        False,
        "llama_runtime_payload_incomplete",
    )


@pytest.mark.skipif(os.name == "nt", reason = "the fixture needs POSIX symlinks")
def test_a_bare_versionless_macos_dylib_still_satisfies_its_group(tmp_path):
    root = _macos_tree(tmp_path)
    runtime_dir = root / "build" / "bin"
    for path in [p for p in runtime_dir.iterdir() if p.name.split(".")[0] == "libggml"]:
        path.unlink()
    (runtime_dir / "libggml.dylib").write_text("x", encoding = "utf-8")
    assert ILP.installed_runtime_health(root, host = _macos_host()) == (True, "")


@pytest.mark.skipif(os.name == "nt", reason = "POSIX permission bits")
@pytest.mark.parametrize("name", ["server", "quantize"])
def test_a_runtime_binary_stripped_of_its_execute_bit_is_broken(tmp_path, name):
    root = _macos_tree(tmp_path)
    binary = root / "build" / "bin" / f"llama-{name}"
    os.chmod(binary, 0o755)
    assert ILP.installed_runtime_health(root, host = _macos_host()) == (True, "")
    os.chmod(binary, 0o644)
    assert ILP.installed_runtime_health(root, host = _macos_host()) == (
        False,
        "llama_runtime_binaries_missing",
    )


@pytest.mark.skipif(os.name == "nt", reason = "the fixture needs POSIX symlinks")
@pytest.mark.parametrize("name", ["server", "quantize"])
def test_a_directory_where_a_runtime_entrypoint_belongs_is_broken(tmp_path, name):
    """A directory passes exists() and X_OK."""
    root = _macos_tree(tmp_path)
    binary = root / "build" / "bin" / f"llama-{name}"
    binary.unlink()
    binary.mkdir()
    assert os.access(binary, os.X_OK) and binary.exists()
    assert ILP.installed_runtime_health(root, host = _macos_host()) == (
        False,
        "llama_runtime_binaries_missing",
    )
    assert not ILP._entrypoint_is_runnable(binary, _macos_host())


@pytest.mark.skipif(os.name == "nt", reason = "the root wrapper is written on POSIX only")
@pytest.mark.parametrize("name", ["server", "quantize"])
def test_an_empty_root_entrypoint_is_not_saved_by_a_healthy_build_bin(tmp_path, name):
    """An empty root wrapper keeps is_file() and X_OK, so it is still selected."""
    root = _macos_tree(tmp_path)
    wrapper = root / f"llama-{name}"
    wrapper.write_text("#!/bin/sh\n", encoding = "utf-8")
    os.chmod(wrapper, 0o755)
    assert ILP.installed_runtime_health(root, host = _macos_host()) == (True, "")

    wrapper.write_text("", encoding = "utf-8")
    os.chmod(wrapper, 0o755)
    assert ILP.installed_runtime_health(root, host = _macos_host()) == (
        False,
        "llama_runtime_binaries_missing",
    )


@pytest.mark.skipif(os.name == "nt", reason = "the execute bit is a POSIX test")
@pytest.mark.parametrize("name", ["server", "quantize"])
def test_a_root_entrypoint_the_resolver_walks_past_is_not_damage(tmp_path, name):
    """resolve_llama_server_binary skips a non-executable root wrapper."""
    root = _macos_tree(tmp_path)
    wrapper = root / f"llama-{name}"
    wrapper.write_text("#!/bin/sh\n", encoding = "utf-8")
    os.chmod(wrapper, 0o644)
    assert ILP.installed_runtime_health(root, host = _macos_host()) == (True, "")
    wrapper.unlink()
    wrapper.mkdir()
    assert ILP.installed_runtime_health(root, host = _macos_host()) == (True, "")
    wrapper.rmdir()
    # The keep decision stays strict: replacing a rotten wrapper is the installer's job.
    wrapper.write_text("#!/bin/sh\n", encoding = "utf-8")
    os.chmod(wrapper, 0o644)
    assert ILP._damaged_entrypoint(root, _macos_host()) == wrapper
    assert ILP._damaged_entrypoint(root, _macos_host(), selected_root_only = True) is None


def test_an_empty_windows_root_entrypoint_is_still_damage(tmp_path):
    """Windows has no execute bit, so an empty root .exe is selected."""
    root = _windows_tree(
        tmp_path,
        _PUBLISHED_WINDOWS_PAYLOAD,
        marker = '{"release_tag": "b10840", "source": "published"}',
    )
    (root / "llama-server.exe").write_bytes(b"")
    assert ILP.installed_runtime_health(root, host = _windows_host()) == (
        False,
        "llama_runtime_binaries_missing",
    )


def test_the_selection_rule_matches_the_resolver_the_backend_uses(tmp_path):
    """_discovery_would_select must mirror the backend's _usable_binary."""
    backend_dir = str(Path(__file__).resolve().parents[3] / "studio" / "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    from utils.llama_cpp_path_settings import _usable_binary

    candidate = tmp_path / "llama-server"
    candidate.write_text("#!/bin/sh\n", encoding = "utf-8")
    for mode, platform, host in (
        (0o755, "linux", _macos_host()),
        (0o644, "linux", _macos_host()),
    ):
        os.chmod(candidate, mode)
        assert ILP._discovery_would_select(candidate, host) == _usable_binary(
            candidate, platform = platform
        ), mode
    candidate.unlink()
    assert ILP._discovery_would_select(candidate, _macos_host()) is False
    assert _usable_binary(candidate, platform = "linux") is False


@pytest.mark.skipif(os.name == "nt", reason = "the root wrapper is written on POSIX only")
def test_a_root_entrypoint_that_is_not_there_is_not_a_pin(tmp_path):
    root = _macos_tree(tmp_path)
    assert ILP.installed_runtime_health(root, host = _macos_host()) == (True, "")

    os.symlink("build/bin/llama-server-that-went-away", root / "llama-server")
    assert not (root / "llama-server").exists()
    assert ILP.installed_runtime_health(root, host = _macos_host()) == (True, "")
