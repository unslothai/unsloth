# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Seatbelt grants for host paths the user approved for one launch (GHSA-725r-vx8x-fq45)."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys

import pytest

if sys.platform == "win32":
    pytest.skip("the Seatbelt profile generator is POSIX only", allow_module_level = True)

from core.inference import sandbox_macos as backend
from core.inference.os_sandbox import ToolLaunchPlan

_APPROVED_READ = "(allow file-read* file-test-existence "
_WRITE = "(allow file-write* "


@pytest.fixture
def host(monkeypatch, tmp_path):
    home = tmp_path / "home"
    state = tmp_path / "studio_state"
    runtime = tmp_path / "runtime"
    workdir = tmp_path / "session"
    private_tmp = tmp_path / "ptmp"
    data = tmp_path / "data"
    for folder in (home, state, runtime, workdir, private_tmp, data):
        folder.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(backend, "studio_state_roots", lambda: (str(state),))
    monkeypatch.setattr(backend, "model_library_roots", lambda: ())

    def render(read = (), write = ()):
        return backend.build_profile(
            workdir = str(workdir),
            private_tmp = str(private_tmp),
            runtime_paths = (str(runtime),),
            approved_read_paths = tuple(read),
            approved_write_paths = tuple(write),
        )

    return {
        "home": home,
        "state": state,
        "runtime": runtime,
        "data": data,
        "workdir": workdir,
        "render": render,
    }


def _lines_naming(profile: str, path: str) -> list[str]:
    encoded = backend._sbpl_string(str(path))
    return [line for line in profile.splitlines() if encoded in line]


def _rules_naming(profile: str, path: str) -> set[str]:
    """The (operation prefix, filter kind) pairs that name ``path``."""
    found = set()
    encoded = backend._sbpl_string(str(path))
    for line in _lines_naming(profile, path):
        operation = line.split(" (", 1)[0]
        for kind in ("literal", "subpath"):
            if f"({kind} {encoded})" in line:
                found.add((operation, kind))
    return found


def test_no_grants_leave_the_profile_unchanged(host):
    assert host["render"]() == host["render"]((), ())
    baseline = host["render"]()
    sample = host["data"] / "sales.csv"
    sample.write_text("x")
    assert not _lines_naming(baseline, sample)
    assert not _lines_naming(baseline, host["data"])


def test_an_approved_read_file_is_a_read_only_literal(host):
    target = host["data"] / "sales.csv"
    target.write_text("x")
    profile = host["render"](read = (str(target),))
    assert _rules_naming(profile, target) == {
        ("(allow file-read* file-test-existence", "literal"),
        ("(allow file-map-executable", "literal"),
    }
    # The parent gets traversal metadata only, never a listing.
    assert _rules_naming(profile, host["data"]) == {("(allow file-read-metadata", "literal")}
    assert all(not line.startswith(_WRITE) for line in _lines_naming(profile, target))


def test_an_approved_read_folder_is_a_subpath(host):
    profile = host["render"](read = (str(host["data"]),))
    assert _rules_naming(profile, host["data"]) == {
        ("(allow file-read* file-test-existence", "literal"),
        ("(allow file-read* file-test-existence", "subpath"),
        ("(allow file-map-executable", "literal"),
        ("(allow file-map-executable", "subpath"),
    }


def test_an_approved_write_grants_write_and_read_on_that_file_only(host):
    target = host["data"] / "out.txt"
    target.write_text("x")
    sibling = host["data"] / "other.txt"
    sibling.write_text("y")
    profile = host["render"](write = (str(target),))
    assert _rules_naming(profile, target) == {
        ("(allow file-read* file-test-existence", "literal"),
        ("(allow file-write*", "literal"),
    }
    # Writable, so never mapped executable.
    assert not _lines_naming(profile, sibling)
    # Lands before the runtime deny, so last-match-wins keeps that deny on top.
    lines = profile.splitlines()
    grant = next(
        i for i, line in enumerate(lines) if line.startswith(_WRITE) and str(target) in line
    )
    workdir_write = next(
        i
        for i, line in enumerate(lines)
        if line.startswith(_WRITE) and str(host["workdir"]) in line
    )
    assert grant == workdir_write + 1


def test_private_alias_spellings_are_granted_together(host, monkeypatch):
    real_exists = os.path.exists
    monkeypatch.setattr(
        os.path, "exists", lambda p: p == "/private/var/folders/ab/f.txt" or real_exists(p)
    )
    monkeypatch.setattr(os.path, "realpath", lambda p: p)
    profile = host["render"](read = ("/private/var/folders/ab/f.txt",))
    assert ("(allow file-read* file-test-existence", "literal") in _rules_naming(
        profile, "/private/var/folders/ab/f.txt"
    )
    assert ("(allow file-read* file-test-existence", "literal") in _rules_naming(
        profile, "/var/folders/ab/f.txt"
    )


@pytest.mark.parametrize("name", ["with space.csv", 'with "quote".csv', "back\\slash.csv"])
def test_awkward_names_are_quoted(host, name):
    target = host["data"] / name
    target.write_text("x")
    profile = host["render"](read = (str(target),))
    encoded = backend._sbpl_string(str(target))
    assert f"(literal {encoded})" in profile
    if '"' in name:
        assert '\\"quote\\"' in encoded


def test_a_control_character_path_is_dropped_not_raised(host):
    target = host["data"] / "bad\nname"
    target.write_text("x")
    profile = host["render"](read = (str(target),), write = (str(target),))
    assert profile == host["render"]()


@pytest.mark.parametrize("which", ["home", "home_parent", "root", "relative", "missing"])
def test_unsafe_grants_are_dropped(host, which):
    path = {
        "home": str(host["home"]),
        "home_parent": str(host["home"].parent),
        "root": "/",
        "relative": "data",
        "missing": str(host["data"] / "nope"),
    }[which]
    baseline = host["render"]()
    assert host["render"](read = (path,)) == baseline
    assert host["render"](write = (path,)) == baseline


def test_a_grant_overlapping_studio_state_is_dropped(host):
    inside = host["state"] / "auth.db"
    inside.write_text("secret")
    baseline = host["render"]()
    for path in (str(inside), str(host["state"])):
        assert host["render"](read = (path,)) == baseline
        assert host["render"](write = (path,)) == baseline


def test_a_write_grant_into_the_runtime_is_dropped_but_a_read_is_kept(host):
    target = host["runtime"] / "lib.py"
    target.write_text("x")
    assert host["render"](write = (str(target),)) == host["render"]()
    assert _rules_naming(host["render"](read = (str(target),)), target) == {
        ("(allow file-read* file-test-existence", "literal"),
        ("(allow file-map-executable", "literal"),
    }


def test_a_symlinked_grant_is_dropped(host):
    secret = host["home"] / ".ssh"
    secret.mkdir()
    link = host["data"] / "link"
    link.symlink_to(secret)
    profile = host["render"](read = (str(link),))
    assert profile == host["render"]()
    assert not _lines_naming(profile, secret)


def test_existing_denies_survive_a_grant(host):
    target = host["data"] / "sales.csv"
    target.write_text("x")
    baseline = host["render"]().splitlines()
    granted = host["render"](read = (str(target),), write = (str(target),)).splitlines()
    for line in baseline:
        if line.startswith("(deny"):
            assert line in granted


def test_prepare_passes_the_plan_grants(monkeypatch, tmp_path):
    monkeypatch.setattr(backend, "available", lambda: (True, "stubbed for this test"))
    workdir = tmp_path / "session"
    workdir.mkdir()
    target = tmp_path / "data.csv"
    target.write_text("x")
    prepared = backend.prepare(
        ToolLaunchPlan(
            argv = ("/usr/bin/true",),
            workdir = str(workdir),
            env = {},
            approved_read_paths = (str(target),),
        )
    )
    try:
        profile = prepared.argv[2]
        assert f"(literal {backend._sbpl_string(str(target))})" in profile
    finally:
        prepared.cleanup()


_darwin_only = pytest.mark.skipif(
    sys.platform != "darwin" or not os.path.exists(backend.SANDBOX_EXEC),
    reason = "needs a real macOS host: only a Darwin kernel can enforce an SBPL profile",
)


def _run(
    workdir,
    script,
    read = (),
    write = (),
):
    prepared = backend.prepare(
        ToolLaunchPlan(
            argv = ("/bin/sh", "-c", script),
            workdir = str(workdir),
            env = {"PATH": "/usr/bin:/bin"},
            approved_read_paths = tuple(read),
            approved_write_paths = tuple(write),
        )
    )
    try:
        return subprocess.run(
            prepared.argv,
            env = prepared.env,
            cwd = prepared.workdir,
            capture_output = True,
            text = True,
            timeout = 60,
            check = False,
        )
    finally:
        prepared.cleanup()


@_darwin_only
def test_live_an_approved_read_works_and_a_sibling_is_denied(tmp_path):
    workdir = tmp_path / "session"
    workdir.mkdir()
    data = os.path.realpath(tmp_path / "data")
    os.mkdir(data)
    approved = os.path.join(data, "approved.txt")
    sibling = os.path.join(data, "sibling.txt")
    with open(approved, "w") as handle:
        handle.write("APPROVED_CONTENT")
    with open(sibling, "w") as handle:
        handle.write("SIBLING_CONTENT")

    # Control: with no grant the approved file is unreadable too, so the positive case proves the grant.
    jailed = _run(workdir, f"cat {shlex.quote(approved)}")
    assert jailed.returncode != 0 and "APPROVED_CONTENT" not in jailed.stdout

    granted = _run(workdir, f"cat {shlex.quote(approved)}", read = (approved,))
    assert granted.returncode == 0, granted.stderr
    assert "APPROVED_CONTENT" in granted.stdout

    other = _run(workdir, f"cat {shlex.quote(sibling)}", read = (approved,))
    assert other.returncode != 0 and "SIBLING_CONTENT" not in other.stdout

    write = _run(workdir, f"echo X > {shlex.quote(approved)}", read = (approved,))
    assert write.returncode != 0
    with open(approved) as handle:
        assert handle.read() == "APPROVED_CONTENT"


@_darwin_only
def test_live_a_write_grant_allows_only_that_file(tmp_path):
    workdir = tmp_path / "session"
    workdir.mkdir()
    data = os.path.realpath(tmp_path / "data")
    os.mkdir(data)
    target = os.path.join(data, "out.txt")
    sibling = os.path.join(data, "other.txt")
    for path in (target, sibling):
        with open(path, "w") as handle:
            handle.write("ORIGINAL")

    result = _run(workdir, f"echo WRITTEN > {shlex.quote(target)}", write = (target,))
    assert result.returncode == 0, result.stderr
    with open(target) as handle:
        assert handle.read().strip() == "WRITTEN"

    blocked = _run(workdir, f"echo WRITTEN > {shlex.quote(sibling)}", write = (target,))
    assert blocked.returncode != 0
    with open(sibling) as handle:
        assert handle.read() == "ORIGINAL"
