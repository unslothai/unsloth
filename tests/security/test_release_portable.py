# SPDX-License-Identifier: AGPL-3.0-only

import struct
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))

import sign_portable  # noqa: E402
from sign_wheel_binaries import is_signed  # noqa: E402


def _jobs(name):
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding = "utf-8"))["jobs"]


def test_no_job_of_the_release_waits_for_the_portable_builds():
    jobs = _jobs("release-desktop.yml")
    assert jobs["portable"]["uses"] == "./.github/workflows/release-portable.yml"
    assert jobs["portable"]["needs"] == ["prepare-version"]
    assert jobs["portable"]["with"]["publish"] == "${{ !inputs.draft }}"
    for name, job in jobs.items():
        assert "portable" not in job.get("needs", []), name
        for step in job.get("steps", []):
            assert "'Portable" not in step.get("run", ""), name


def test_the_portable_builds_pack_the_apps_of_the_same_release():
    desktop, portable = _jobs("release-desktop.yml"), _jobs("release-portable.yml")
    legs = {
        (f"Build {leg['label']}", leg["artifact"])
        for leg in desktop["build"]["strategy"]["matrix"]["include"]
    }
    made = portable["build"]["strategy"]["matrix"]["include"]
    assert {(leg["desktop"], leg["installer"]) for leg in made} <= legs
    tested = {leg["target"] for leg in portable["smoke"]["strategy"]["matrix"]["include"]}
    assert tested == {target for leg in made for target in leg["targets"].split()}


def test_only_the_last_portable_job_writes_and_it_waits_for_the_desktop_release():
    jobs = _jobs("release-portable.yml")
    writers = [n for n, j in jobs.items() if j.get("permissions", {}).get("contents") == "write"]
    assert writers == ["publish"]
    publish = jobs["publish"]
    assert (publish["if"], publish["needs"]) == ("inputs.publish", "smoke")
    names = [step.get("name") for step in publish["steps"]]
    waits = names.index("Wait until the desktop release is out")
    assert waits < names.index("Upload")
    released = _jobs("release-desktop.yml")["publish-release"]["name"]
    assert f'"{released}"' in publish["steps"][waits]["run"]
    # The archives run here, so no certificate may be in reach.
    assert "environment" not in jobs["smoke"]
    assert "secrets." not in str(jobs["smoke"])


def _program(
    folder,
    name,
    signed = False,
    seed = 0,
):
    blob = bytearray(0x200)
    blob[:2] = b"MZ"
    struct.pack_into("<I", blob, 0x3C, 0x80)
    blob[0x80:0x84] = b"PE\0\0"
    struct.pack_into("<H", blob, 0x98, 0x20B)
    struct.pack_into("<II", blob, 0x98 + 112 + 32, 0, 8 if signed else 0)
    blob[-1] = seed
    path = folder / name
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_bytes(blob)
    return path


def test_a_file_in_two_archives_is_signed_once(tmp_path, monkeypatch):
    same = [_program(tmp_path, f"{archive}/python.exe") for archive in ("vulkan", "cuda")]
    other = _program(tmp_path, "vulkan/a.pyd", seed = 1)
    kept = _program(tmp_path, "vulkan/llama-server.exe", signed = True, seed = 2)
    (tmp_path / "vulkan" / "notes.txt").write_text("MZ is not enough")
    before, calls = kept.read_bytes(), []

    def powershell(script, paths):
        calls.append(paths)
        if "$env:SIGN " in script:
            for path in paths:
                _program(path.parent, path.name, signed = True, seed = path.read_bytes()[-1])

    monkeypatch.setattr(sign_portable, "powershell", powershell)
    assert sign_portable.sign_windows([tmp_path]) == 2
    signed, checked = calls
    assert len(signed) == 2
    assert set(checked) == {*same, other, kept}
    assert all(is_signed(path.read_bytes()) for path in checked)
    assert kept.read_bytes() == before


@pytest.mark.parametrize(
    ("content", "kind"),
    [
        (struct.pack("<IIII", 0xFEEDFACF, 0, 0, 2), 2),
        (
            struct.pack(">IIIII", 0xCAFEBABE, 1, 0, 0, 32).ljust(32, b"\0")
            + struct.pack("<IIII", 0xFEEDFACF, 0, 0, 6),
            6,
        ),
        (struct.pack(">IHH", 0xCAFEBABE, 0, 61) + b"\0" * 40, None),
        (b"#!/bin/sh\n", None),
    ],
    ids = ("program", "universal library", "java class", "script"),
)
def test_what_counts_as_a_mac_program(tmp_path, content, kind):
    path = tmp_path / "file"
    path.write_bytes(content)
    assert sign_portable.mach_o_kind(path) == kind
