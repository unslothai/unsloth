# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Runtime profile storage and approval regressions (no native launches)."""

from concurrent.futures import ThreadPoolExecutor
import sqlite3
import threading

import pytest

from storage import studio_db


KEY = "llama_runtime_profiles_v1"
EMPTY = {"schema": 1, "revision": 0, "entries": {}, "instances": {}}


@pytest.fixture
def registry_db(tmp_path, monkeypatch):
    path = tmp_path / "registry.db"

    def connect():
        conn = sqlite3.connect(path, timeout = 10)
        conn.row_factory = sqlite3.Row
        return conn

    with connect() as conn:
        conn.execute(
            "CREATE TABLE app_settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL, "
            "updated_at TEXT NOT NULL)"
        )
    conn.close()
    monkeypatch.setattr(studio_db, "get_connection", connect)
    return connect


def test_strict_registry_create_read_and_compare_and_set(registry_db):
    assert studio_db.get_app_setting_object_strict(KEY) is None
    assert studio_db.compare_and_set_app_setting_object_strict(KEY, None, EMPTY)
    assert studio_db.get_app_setting_object_strict(KEY) == EMPTY

    changed = dict(EMPTY, revision = 1)
    assert not studio_db.compare_and_set_app_setting_object_strict(KEY, None, changed)
    assert studio_db.compare_and_set_app_setting_object_strict(KEY, EMPTY, changed)
    assert not studio_db.compare_and_set_app_setting_object_strict(KEY, EMPTY, EMPTY)
    assert studio_db.get_app_setting_object_strict(KEY) == changed


@pytest.mark.parametrize(
    "raw", ["null", "[]", "1", "not-json", '{"revision":0,"revision":1}', '{"revision":NaN}']
)
def test_strict_registry_does_not_overwrite_corrupt_or_non_object_row(registry_db, raw):
    with registry_db() as conn:
        conn.execute("INSERT INTO app_settings VALUES (?, ?, ?)", (KEY, raw, "old"))
    with pytest.raises(ValueError, match = "Invalid object setting"):
        studio_db.get_app_setting_object_strict(KEY)
    with pytest.raises(ValueError, match = "Invalid object setting"):
        studio_db.compare_and_set_app_setting_object_strict(KEY, None, EMPTY)
    with registry_db() as conn:
        row = conn.execute(
            "SELECT value_json, updated_at FROM app_settings WHERE key = ?", (KEY,)
        ).fetchone()
        assert row[:] == (raw, "old")


def test_compare_and_set_distinguishes_boolean_and_integer_revision(registry_db):
    assert studio_db.compare_and_set_app_setting_object_strict(KEY, None, EMPTY)
    assert not studio_db.compare_and_set_app_setting_object_strict(
        KEY, dict(EMPTY, revision = False), dict(EMPTY, revision = 1)
    )


def test_two_writers_cannot_both_create_registry(registry_db):
    barrier = threading.Barrier(2)

    def create(label):
        barrier.wait(timeout = 5)
        return studio_db.compare_and_set_app_setting_object_strict(
            KEY, None, dict(EMPTY, label = label)
        )

    with ThreadPoolExecutor(max_workers = 2) as pool:
        results = list(pool.map(create, ["a", "b"]))
    assert sum(results) == 1
    assert studio_db.get_app_setting_object_strict(KEY)["label"] in {"a", "b"}


def _native_server(path):
    import os
    import struct
    import sys

    path.parent.mkdir(parents = True, exist_ok = True)
    if sys.platform == "win32":
        data = bytearray(256)
        data[:2] = b"MZ"
        struct.pack_into("<I", data, 60, 128)
        data[128:132] = b"PE\x00\x00"
        struct.pack_into("<HHIIIHH", data, 132, 0x8664, 1, 0, 0, 0, 0, 2)
    elif sys.platform == "darwin":
        data = b"\xcf\xfa\xed\xfe" + bytes(252)
    else:
        data = b"\x7fELF" + bytes(252)
    path.write_bytes(data)
    if os.name != "nt":
        path.chmod(0o755)
    return path


def test_local_bundle_preview_is_nonexecuting_and_pins_preferred_candidate(tmp_path, monkeypatch):
    import subprocess
    from utils import llama_cpp_path_settings as stock
    from utils import llama_runtime_profiles as profiles

    root = tmp_path / "local build"
    binary = _native_server(root / "build" / "bin" / stock.llama_server_binary_name())
    monkeypatch.setattr(
        subprocess, "Popen", lambda *a, **k: pytest.fail("native subprocess before approval")
    )
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: pytest.fail("native subprocess before approval")
    )
    result = profiles.inspect_local_bundle(str(root))
    assert result.canonical_root == str(root.resolve())
    assert result.relative_executable == binary.relative_to(root).as_posix()
    assert len(result.bundle_digest) == 64


def test_manifest_detects_same_size_same_mtime_replacement_and_new_library(tmp_path):
    import os
    from utils import llama_cpp_path_settings as stock
    from utils import llama_runtime_profiles as profiles

    root = tmp_path / "bundle"
    binary = _native_server(root / stock.llama_server_binary_name())
    first = profiles.inspect_local_bundle(str(root))
    stat = binary.stat()
    data = bytearray(binary.read_bytes())
    data[-1] ^= 1
    binary.write_bytes(data)
    os.utime(binary, ns = (stat.st_atime_ns, stat.st_mtime_ns))
    second = profiles.inspect_local_bundle(str(root))
    assert first.bundle_digest != second.bundle_digest

    (root / "ggml-vulkan.dll").write_bytes(b"native dependency")
    third = profiles.inspect_local_bundle(str(root))
    assert second.bundle_digest != third.bundle_digest
    (root / "unrelated-model.gguf").write_bytes(b"not a runtime library")
    assert profiles.inspect_local_bundle(str(root)).bundle_digest == third.bundle_digest


def test_preview_changes_when_new_preferred_candidate_is_available(tmp_path):
    from utils import llama_cpp_path_settings as stock
    from utils import llama_runtime_profiles as profiles

    root = tmp_path / "bundle"
    name = stock.llama_server_binary_name()
    _native_server(root / "build" / "bin" / name)
    old = profiles.inspect_local_bundle(str(root))
    _native_server(root / name)
    new = profiles.inspect_local_bundle(str(root))
    assert old.relative_executable != new.relative_executable
    assert old.bundle_digest != new.bundle_digest


def test_preview_rejects_non_native_wrapper_and_relative_paths(tmp_path):
    from utils import llama_cpp_path_settings as stock
    from utils import llama_runtime_profiles as profiles

    root = tmp_path / "not a build"
    root.mkdir()
    fake = root / stock.llama_server_binary_name()
    fake.write_bytes(b"#!/usr/bin/env python")
    fake.chmod(0o755)
    with pytest.raises(ValueError, match = "native"):
        profiles.inspect_local_bundle(str(root))
    with pytest.raises(ValueError, match = "absolute"):
        profiles.inspect_local_bundle("relative/folder")


def test_preview_rejects_native_dependency_leaving_approved_root(tmp_path):
    from utils import llama_cpp_path_settings as stock
    from utils import llama_runtime_profiles as profiles

    root = tmp_path / "bundle"
    _native_server(root / stock.llama_server_binary_name())
    outside = tmp_path / "outside.dll"
    outside.write_bytes(b"outside")
    try:
        (root / "ggml.dll").symlink_to(outside)
    except OSError:
        pytest.skip("Creating file links is unavailable on this host")
    with pytest.raises(ValueError, match = "outside"):
        profiles.inspect_local_bundle(str(root))
