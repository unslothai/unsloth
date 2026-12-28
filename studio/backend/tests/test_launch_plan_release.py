# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
for path in (_TESTS_DIR, os.path.join(_TESTS_DIR, "fixtures", "launch_plan")):
    if path not in sys.path:
        sys.path.insert(0, path)

import _launch_plan_harness as H  # noqa: E402
import make_release as M  # noqa: E402
from core.inference import llama_cpp as L  # noqa: E402
from core.inference import llama_server_preempt as P  # noqa: E402
from core.inference import lookup_tables as T  # noqa: E402

PC = "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|"


@pytest.fixture
def table(monkeypatch):
    monkeypatch.setenv("LAUNCH_PLAN_RELEASE", "1")


def test_only_the_tables_pcs_are_planned_with_the_release(monkeypatch, table):
    pc = H.cell_from_id(PC + "auto")
    assert H.plans_release(pc)
    assert not H.plans_release(H.cell_from_id(PC + "pin_oi_lib"))
    monkeypatch.setitem(H.PROFILES, "next_release", {"lib_names": ("LLAMA_A_LATER_SWITCH",)})
    assert H.plans_release(H.cell_from_id(PC + "next_release"))
    assert not H.plans_release({**pc, "group": "cpu-linux"})
    monkeypatch.delenv("LAUNCH_PLAN_RELEASE")
    assert not H.plans_release(pc)


def test_a_simulated_build_is_never_planned_with_the_release(table):
    built = {
        name
        for name, profile in H.PROFILES.items()
        if any(key.endswith("_lib") or key == "prebuilt" for key in profile)
    }
    assert built
    assert not [n for n in built if H.plans_release(H.cell_from_id(PC + n))]


@pytest.mark.parametrize(
    "flag, chosen, used",
    [
        ("--release", "other.json", "other.json"),
        ("--release", "0", "1"),
        ("--regen", "other.json", "1"),
    ],
)
def test_a_chosen_release_file_is_kept_except_for_the_stored_table(
    monkeypatch, tmp_path, flag, chosen, used
):
    seen = []

    def run_matrix(*_):
        seen.append(os.environ["LAUNCH_PLAN_RELEASE"])
        return {"models_dir": "", "results": {}}

    monkeypatch.setattr(H, "run_matrix", run_matrix)
    monkeypatch.setattr(H, "GOLDEN", str(tmp_path / "golden.txt"))
    monkeypatch.delenv("LAUNCH_PLAN_REAL_LIBS", raising = False)
    monkeypatch.setenv("LAUNCH_PLAN_RELEASE", chosen)
    monkeypatch.setattr(sys, "argv", ["harness", flag])
    assert H.main() == 0
    assert seen == [used]


@pytest.mark.skipif(sys.platform == "win32", reason = "the release's Linux files link to each other")
@pytest.mark.parametrize("system", sorted(M.SYSTEMS))
def test_studio_reads_the_releases_names(tmp_path, system):
    bindir = tmp_path / "release"
    H.make_release_tools(str(bindir), system)
    files = H.load_release()["systems"][system]["files"]
    assert sorted({f for f in files if not f.startswith("llama-server")}) == sorted(
        f.name for f in bindir.iterdir() if f.name[:12] != "llama-server" and f.name != "help.txt"
    )
    assert L._lib_reads_env(bindir, L._LLAMA_LIB_GLOBS, "LLAMA_KV_LEND")
    assert not L._lib_reads_env(bindir, L._LLAMA_LIB_GLOBS, "LLAMA_KV_LEN")
    needed = (bindir / "llama-server").read_bytes().split(b"\0")
    assert (b"llama.dll" if system.endswith("-win") else b"libllama-server-impl.so") in needed


@pytest.mark.parametrize(
    "cell, want",
    [
        ("cuda-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|auto", {"backend": "cuda"}),
        ("rocm-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|auto", {"rocm_gfx": "gfx1201"}),
        ("vulkan-linux|gemma4_26b_a4b_q4kxl|v16|g4|r32|auto", {"backend": "vulkan"}),
    ],
)
def test_the_install_record_names_the_cards_package(cell, want):
    cell = H.cell_from_id(cell)
    mark = H.release_marker(cell)
    assert {k: mark.get(k) for k in want} == want
    assert mark["binary_release_tag"] == H.load_release()["tag"]
    if cell["group"].startswith("cuda"):
        cc = float(H.fake_gpu(cell)[1].split("|")[3])
        assert str(int(cc * 10)) in mark["supported_sms"]


def test_names_in_keeps_variables_and_markers_only():
    data = b"\0".join(
        [
            b"",
            b"LLAMA_KV_LEND",
            b"libllama.so.1",
            b"some other text here",
            b"%s: fit ladder v1 (x)",
            b"",
        ]
    )
    wanted = list(M._patterns(["fit ladder v1"]))
    assert M.names_in(data, wanted) == {"LLAMA_KV_LEND", "libllama.so.1", "%s: fit ladder v1 (x)"}


def test_a_printable_byte_before_a_name_does_not_hide_it():
    """b13683-mix-c46bd51: a float constant that ends in "?" stands right before this name."""
    assert "LLAMA_KVU_RSROWS" in M.names_in(b"\0\xb0?LLAMA_KVU_RSROWS\0llama_kvu\0", [])


def test_a_name_a_dll_holds_in_utf_16_only_reaches_the_table(tmp_path, monkeypatch):
    name = "GGML_VK_KERNEL_CACHE_DIR"
    names = M.names_in(b"b\0\0\0" + name.encode("utf-16-le") + b"\0\0*\0\0\0ba", [])
    assert names == {"utf-16 " + name}
    files = {"ggml-vulkan.dll": None, "llama-server.exe": None}
    release = {"systems": {"vulkan-win": {"files": files}}, "help": [], "build": "1"}
    release["strings"] = [{"in": ["vulkan-win/ggml-vulkan.dll"], "has": sorted(names)}]
    monkeypatch.setattr(H, "load_release", lambda: release)
    H.make_release_tools(str(tmp_path / "bin"), "vulkan-win")
    monkeypatch.setattr(L, "_llama_lib_dir", lambda _binary: tmp_path / "bin")
    assert L._vulkan_kernel_cache_dir({}, "llama-server.exe") is not None


def test_markers_come_from_the_planner():
    found = M.markers()
    assert "fit ladder v1" in found
    for defined_elsewhere in (*P.KV_RESIDENT_SERVER_MARKERS, T.HOST_FORCED_TABLE_MARKER):
        assert defined_elsewhere.decode() in found
    assert not [m for m in found if M._VARIABLE.fullmatch(m.encode())]
