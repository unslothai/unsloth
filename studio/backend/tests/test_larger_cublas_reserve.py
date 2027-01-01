# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""cuBLAS from 13.2 on takes more video memory while Inkling 2 loads, so its measured reserve grows by that."""

import os
import sys

import _launch_plan_harness as H
import pytest

import core.inference.llama_cpp as L
import utils.prebuilt.runtime_libs as R

SWITCH = "UNSLOTH_MEASURED_RESERVE"
SONAME = "libcublas.so.13"
linux = pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")


def _wheel(
    site,
    version,
    size = None,
):
    lib = site / "nvidia" / "cu13" / "lib"
    lib.mkdir(parents = True)
    (lib / SONAME).write_bytes(b"x" * 64)
    info = site / f"nvidia_cublas-{version}.dist-info"
    info.mkdir()
    (info / "RECORD").write_text(
        f"nvidia/cu13/lib/libcublas_static.a,sha256=b,9\nnvidia/cu13/lib/{SONAME},sha256=a,{size or 64}\n"
    )
    return str(lib)


def _system(folder, version):
    folder.mkdir(parents = True)
    (folder / f"libcublas.so.{version}").write_bytes(b"y")
    try:
        os.symlink(f"libcublas.so.{version}", folder / SONAME)
    except OSError:
        pytest.skip("no symbolic links here")
    return str(folder)


@pytest.fixture
def no_host(monkeypatch):
    """Without the CUDA libraries of the computer that runs the test."""
    monkeypatch.setattr(R, "_ld_cache_entries", lambda: ())
    monkeypatch.setattr(R, "_LOADER_DEFAULT_LIB_DIRS", ())


def test_the_version_of_a_wheel_is_in_its_record(tmp_path):
    lib = _wheel(tmp_path / "site-packages", "13.1.1.3")
    other = tmp_path / "site-packages" / "nvidia_cuda_runtime-13.5.76.dist-info"
    other.mkdir()
    (other / "RECORD").write_text("nvidia/cu13/lib/libcudart.so.13,sha256=c,64\n")
    assert R.library_version(os.path.join(lib, SONAME)) == (13, 1, 1, 3)


def test_a_record_of_another_file_or_none_tells_nothing(tmp_path):
    lib = _wheel(tmp_path / "site-packages", "13.11.0.59", size = 65)
    assert R.library_version(os.path.join(lib, SONAME)) is None
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / SONAME).write_bytes(b"z")
    assert R.library_version(str(plain / SONAME)) is None
    assert R.library_version(str(tmp_path / "missing" / SONAME)) is None


def test_the_version_of_a_system_runtime_is_in_its_name(tmp_path):
    lib = _system(tmp_path / "cuda", "13.2.1.1")
    assert R.library_version(os.path.join(lib, SONAME)) == (13, 2, 1, 1)


def test_the_first_folder_of_the_search_path_counts(tmp_path, monkeypatch, no_host):
    wheel = _wheel(tmp_path / "site-packages", "13.11.0.59")
    system = _system(tmp_path / "cuda", "13.2.1.1")
    empty = tmp_path / "empty"
    empty.mkdir()

    def found(*dirs):
        path = R.loaded_library_path(SONAME, ":".join(map(str, dirs)))
        return path and R.library_version(path)

    assert found("", empty, wheel, system) == (13, 11, 0, 59)
    assert found(empty, system, wheel) == (13, 2, 1, 1)
    assert found(empty) is None and found() is None
    monkeypatch.setattr(R.platform, "machine", lambda: "x86_64")
    cached = os.path.join(system, SONAME)
    monkeypatch.setattr(R, "_ld_cache_entries", lambda: ((SONAME, "libc6,x86-64", cached),))
    assert found(empty) == (13, 2, 1, 1) and found(wheel) == (13, 11, 0, 59)
    monkeypatch.setattr(R, "_ld_cache_entries", lambda: ((SONAME, "libc6,aarch64", cached),))
    assert found(empty) is None
    monkeypatch.setattr(R, "_ld_cache_entries", lambda: None)
    monkeypatch.setattr(R, "_LOADER_DEFAULT_LIB_DIRS", (system,))
    assert found(empty) == (13, 2, 1, 1)


def test_only_a_build_that_loads_this_runtime_counts(tmp_path, monkeypatch, no_host):
    env = {"LD_LIBRARY_PATH": _wheel(tmp_path / "site-packages", "13.11.0.59")}

    def version(name, body):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "libggml-cuda.so").write_bytes(b"\0" * 64 + body + b"\0" * 64)
        (folder / "llama-server").write_bytes(b"")
        return L._cublas_version(str(folder / "llama-server"), env)

    assert version("cuda13", SONAME.encode()) == (13, 11, 0, 59)
    assert version("cuda12", b"libcublas.so.12") is None


@pytest.mark.parametrize("version", [(13, 2), (13, 2, 1, 1), (13, 11, 0, 59), (14, 0)])
def test_every_handle_of_a_newer_cublas_counts(version):
    for spec, mib in (("draft-dspark", 112), ("ngram-mod,draft-mtp", 112), ("ngram-mod", 56)):
        assert L._larger_cublas_mib(["llama-server", "--spec-type", spec], {}, version) == mib, spec
    assert L._larger_cublas_mib(["llama-server"], {}, version) == 56


@pytest.mark.parametrize("version", [None, (), (13,), (13, 0, 2, 9), (13, 1, 1, 3), (12, 9)])
def test_the_measured_or_an_unknown_cublas_adds_nothing(version):
    cmd = ["llama-server", "--spec-type", "draft-dspark"]
    assert L._larger_cublas_mib(cmd, {}, version) == 0


@pytest.mark.parametrize(
    "target, raised",
    [
        ("768", "880"),
        ("960", "1024"),
        *((t, t) for t in ("1024", "1152", "1024,1344")),
        ("768,1152,960", "880,1152,1024"),
    ],
)
def test_every_card_below_the_default_reserve_gets_more(target, raised):
    cmd = ["llama-server", "--fit", "on", "--fit-target", target, "-c", "8192"]
    want = ["llama-server", "--fit", "on", "--fit-target", raised, "-c", "8192"]
    assert L._fit_target_raised_argv(cmd, 112) == want
    assert L._fit_target_raised_argv(cmd, 0) == cmd


def test_without_a_reserve_or_with_an_unread_one_nothing_changes():
    for cmd in (["llama-server", "-c", "8192"], ["llama-server", "--fit-target", "x"]):
        assert L._fit_target_raised_argv(cmd, 112) == cmd


Q4 = "cuda-linux|inkling2_mini_q4kxl_dspark|v16|g4|r64"
Q3 = "inkling2_mini_q3kxl|v16|g4|r64"
DSPARK = "unsloth__Inkling-2-Mini-GGUF__dspark/dspark-Inkling-2-Mini-Q8_0.gguf"


def _card(**more):
    card = {"cuda_card": ("NVIDIA GeForce RTX 5080", "12.0"), "total_mib": 16303, "free_mib": 14463}
    return {**card, "hide": ("mmproj-BF16.gguf",), "more_files": (DSPARK,), **more}


# cell, card, whether a newer cuBLAS changes the launch
CELLS = {
    # No reserve below 1,024. Also lends its drafter to the Q3 file, whose own folder has none.
    "q4": (Q4, {}, False),
    "beside_a_desktop": ("cuda-linux|" + Q3, _card(), True),
    "wsl": ("cuda-linux|" + Q3, _card(wsl = True), True),
    "typed_ctx": ("cuda-linux|" + Q3, _card(extra_args = ["-c", "65536"]), True),
    "a_reserve_of_1152": ("cuda-linux|" + Q3, _card(kv = "q8_0"), False),
    "typed_reserve": ("cuda-linux|" + Q3, _card(extra_args = ["--fit-target", "640"]), False),
    "autos_reserve_typed": ("cuda-linux|" + Q3, _card(extra_args = ["--fit-target", "768"]), False),
    "reserve_variable": ("cuda-linux|" + Q3, _card(env = {"LLAMA_ARG_FIT_TARGET": "640"}), False),
    "windows": ("cuda-win|" + Q3, _card(), False),
    "vulkan": ("vulkan-linux|" + Q3, _card(), False),
    "qwen4": ("cuda-linux|qwen4_35b_a3b_q4kxl|v16|g4|r64", {}, False),
    "gemma": ("cuda-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64", {}, False),
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    ids = {k: f"{cell}|cublas_{k}" for k, (cell, _p, _w) in CELLS.items()}
    profiles = {f"cublas_{k}": p for k, (_c, p, _w) in CELLS.items()}
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    runs = H.plan_variants(
        tmp_path_factory.mktemp("cublas"),
        [
            (list(ids.values()), env, extra)
            for env, extra in (
                ({}, release),
                ({}, {**release, "LAUNCH_PLAN_CUBLAS": "13.1.1.3"}),
                ({}, {**release, "LAUNCH_PLAN_CUBLAS": "13.11.0.59"}),
                ({SWITCH: "off"}, release),
                ({SWITCH: "off"}, {**release, "LAUNCH_PLAN_CUBLAS": "13.11.0.59"}),
            )
        ],
        profiles = profiles,
    )
    return [
        {
            k: ([os.path.basename(a) for a in run[i][2]], run[i][0]["env_added"])
            for k, i in ids.items()
        }
        for run in runs
    ]


@linux
@pytest.mark.parametrize("name", CELLS)
def test_only_the_reserve_of_a_measured_launch_changes(plans, name):
    unknown, same, newer, off, off_newer = (p[name] for p in plans)
    assert same == unknown and off_newer == off
    have, want = H.flag(unknown[0], "--fit-target"), H.flag(newer[0], "--fit-target")
    if not CELLS[name][2]:
        assert newer == unknown
        return
    assert int(have) < 1024 and int(want) == min(1024, int(have) + 112)
    at = newer[0].index("--fit-target") + 1
    assert newer[0][:at] + [have] + newer[0][at + 1 :] == unknown[0] and newer[1] == unknown[1]


@linux
def test_the_restart_without_pictures_gets_it_once(tmp_path):
    H.needs_fork()
    cell, lends_its_drafter = "cuda-linux|" + Q3 + "|cublas_retry", Q4 + "|cublas_q4"
    runs = H.plan_variants(
        tmp_path,
        [
            (
                [lends_its_drafter, cell],
                {},
                {
                    "LAUNCH_PLAN_RELEASE": "1",
                    "LAUNCH_PLAN_TEXTONLY_RETRY": "1",
                    "LAUNCH_PLAN_CUBLAS": version,
                },
            )
            for version in ("13.1.1.3", "13.11.0.59")
        ],
        profiles = {"cublas_q4": {}, "cublas_retry": _card()},
    )
    for key in ("argv", "retry_argv"):
        measured, raised = (int(H.flag(run[cell][0][key], "--fit-target")) for run in runs)
        assert 640 < measured < 912 and raised == measured + 112, key
