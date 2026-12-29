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


@pytest.fixture
def signed_owner(monkeypatch):
    from utils.account_context import AccountContext, bind_account, reset_account

    monkeypatch.delenv("LLAMA_SERVER_PATH", raising = False)
    monkeypatch.delenv("UNSLOTH_LLAMA_CPP_PATH", raising = False)
    token = bind_account(AccountContext("owner", "unsloth", "owner", credential_gen = "test"))
    try:
        yield
    finally:
        reset_account(token)


def test_registry_malformed_schema_fails_closed(registry_db):
    from utils import llama_runtime_profiles as profiles

    assert profiles.read_registry() == EMPTY
    studio_db.compare_and_set_app_setting_object_strict(KEY, None, dict(EMPTY, schema = 2))
    with pytest.raises(ValueError, match = "registry"):
        profiles.read_registry()


def test_runtime_wire_id_accepts_only_default_or_canonical_uuid4():
    from utils import llama_runtime_profiles as profiles

    valid = "8bc009db-22e5-445a-a88d-c451ca7ddc72"
    assert profiles.validate_runtime_id("default") == "default"
    assert profiles.validate_runtime_id(valid) == valid
    for invalid in (None, {}, "Default", valid.upper(), " " + valid, "C:/bin", "https://a"):
        with pytest.raises(ValueError):
            profiles.validate_runtime_id(invalid)


def test_local_approval_checks_owner_before_filesystem(registry_db, monkeypatch):
    from utils import llama_runtime_profiles as profiles
    from utils.account_context import AccountContext, run_as

    monkeypatch.setattr(
        profiles,
        "inspect_local_bundle",
        lambda *_: pytest.fail("read folder without owner approval"),
    )
    service = profiles.LocalRuntimeApprovals()
    for account in (
        AccountContext("member", "member", "user", credential_gen = "test"),
        AccountContext("owner", "unsloth", "owner", credential_gen = "test", via_api_key = True),
        AccountContext("owner", "unsloth", "owner"),
    ):
        with pytest.raises(PermissionError):
            run_as(account, service.preview, "session", "path", "name", 0)


def test_local_approval_registers_only_after_exact_preview(registry_db, signed_owner, tmp_path):
    from utils import llama_cpp_path_settings as stock
    from utils import llama_runtime_profiles as profiles

    root = tmp_path / "bundle"
    _native_server(root / stock.llama_server_binary_name())
    service = profiles.LocalRuntimeApprovals()
    preview = service.preview("owner-session", str(root), "Test build", 0)
    assert profiles.read_registry()["entries"] == {}
    probes = []

    def probe(candidate):
        probes.append(candidate)
        return profiles.ProbeEvidence(state = "ready", build = 1234)

    with pytest.raises(PermissionError):
        service.confirm("other-session", preview.reference, probe)
    assert probes == []
    profile_id = service.confirm("owner-session", preview.reference, probe)
    assert probes == [preview.candidate]
    result = profiles.read_registry()
    assert result["revision"] == 1
    entry = result["entries"][profile_id]
    assert entry["kind"] == "local"
    assert entry["approval_generation"] == 1
    instance = result["instances"][entry["active_instance_id"]]
    assert instance["bundle_digest"] == preview.candidate.bundle_digest
    assert instance["last_probe"]["build"] == 1234
    with pytest.raises(RuntimeError, match = "preview"):
        service.confirm("owner-session", preview.reference, probe)
    assert len(probes) == 1


def test_approval_expires_and_rejects_changed_bundle_before_probe(
    registry_db, signed_owner, tmp_path
):
    from utils import llama_cpp_path_settings as stock
    from utils import llama_runtime_profiles as profiles

    root = tmp_path / "bundle"
    _native_server(root / stock.llama_server_binary_name())
    now = [1.0]
    service = profiles.LocalRuntimeApprovals(clock = lambda: now[0], ttl_seconds = 10)
    expired = service.preview("session", str(root), "a", 0)
    now[0] += 11
    with pytest.raises(RuntimeError, match = "preview"):
        service.confirm("session", expired.reference, lambda *_: pytest.fail("expired probe"))
    fresh = service.preview("session", str(root), "a", 0)
    (root / "ggml.dll").write_bytes(b"new dependency")
    with pytest.raises(RuntimeError, match = "changed"):
        service.confirm("session", fresh.reference, lambda *_: pytest.fail("changed bundle probe"))
    assert profiles.read_registry()["entries"] == {}


def test_approval_rechecks_after_probe_and_never_activates_changed_files(
    registry_db, signed_owner, tmp_path
):
    from utils import llama_cpp_path_settings as stock
    from utils import llama_runtime_profiles as profiles

    root = tmp_path / "bundle"
    _native_server(root / stock.llama_server_binary_name())
    service = profiles.LocalRuntimeApprovals()
    preview = service.preview("session", str(root), "a", 0)

    def probe(_candidate):
        (root / "ggml.dll").write_bytes(b"changed during probe")
        return profiles.ProbeEvidence(state = "ready")

    with pytest.raises(RuntimeError, match = "changed"):
        service.confirm("session", preview.reference, probe)
    assert profiles.read_registry()["entries"] == {}


def test_environment_pin_blocks_approval_probe(registry_db, signed_owner, tmp_path, monkeypatch):
    from utils import llama_cpp_path_settings as stock
    from utils import llama_runtime_profiles as profiles

    root = tmp_path / "bundle"
    _native_server(root / stock.llama_server_binary_name())
    service = profiles.LocalRuntimeApprovals()
    preview = service.preview("session", str(root), "a", 0)
    monkeypatch.setenv("LLAMA_SERVER_PATH", "operator-pin")
    with pytest.raises(RuntimeError, match = "environment"):
        service.confirm("session", preview.reference, lambda *_: pytest.fail("pinned probe"))
    assert profiles.read_registry()["entries"] == {}


def test_many_profiles_and_rename_unregister_do_not_copy_or_remove_bundle(
    registry_db, signed_owner, tmp_path, monkeypatch
):
    from utils import llama_cpp_path_settings as stock
    from utils import llama_runtime_profiles as profiles

    root = tmp_path / "bundle"
    binary = _native_server(root / stock.llama_server_binary_name())
    candidate = profiles.inspect_local_bundle(str(root))
    monkeypatch.setattr(profiles, "inspect_local_bundle", lambda _: candidate)
    service = profiles.LocalRuntimeApprovals()
    ids = []
    for index in range(33):
        preview = service.preview("session", str(root), f"Build {index}", index)
        ids.append(
            service.confirm(
                "session", preview.reference, lambda _: profiles.ProbeEvidence(state = "ready")
            )
        )
    before = profiles.read_registry()
    assert len(before["entries"]) == 33
    with pytest.raises(ValueError, match = "label"):
        service.preview("session", str(root), "build 0", 33)
    service.rename(ids[-1], "Renamed", 33)
    renamed = profiles.read_registry()
    assert renamed["entries"][ids[-1]]["approval_generation"] == 1
    assert renamed["entries"][ids[-1]]["label"] == "Renamed"
    service.unregister(ids[-1], 34)
    assert ids[-1] not in profiles.read_registry()["entries"]
    assert binary.is_file()


def test_registry_revision_change_during_preview_recheck_prevents_probe(
    registry_db, signed_owner, tmp_path, monkeypatch
):
    from utils import llama_cpp_path_settings as stock
    from utils import llama_runtime_profiles as profiles

    root = tmp_path / "bundle"
    _native_server(root / stock.llama_server_binary_name())
    service = profiles.LocalRuntimeApprovals()
    preview = service.preview("session", str(root), "a", 0)

    def inspect(_root):
        assert studio_db.compare_and_set_app_setting_object_strict(
            KEY, None, dict(EMPTY, revision = 1)
        )
        return preview.candidate

    monkeypatch.setattr(profiles, "inspect_local_bundle", inspect)
    with pytest.raises(RuntimeError, match = "registry changed"):
        service.confirm("session", preview.reference, lambda *_: pytest.fail("stale probe"))
    assert profiles.read_registry()["entries"] == {}


def test_failed_probe_leaves_profile_unregistered(registry_db, signed_owner, tmp_path):
    from utils import llama_cpp_path_settings as stock
    from utils import llama_runtime_profiles as profiles

    root = tmp_path / "bundle"
    _native_server(root / stock.llama_server_binary_name())
    service = profiles.LocalRuntimeApprovals()
    preview = service.preview("session", str(root), "a", 0)
    with pytest.raises(RuntimeError, match = "validation failed"):
        service.confirm(
            "session", preview.reference, lambda _: profiles.ProbeEvidence(state = "failed")
        )
    assert profiles.read_registry()["entries"] == {}


def test_local_revalidation_retains_key_but_approved_replacement_advances_generation(
    registry_db, signed_owner, tmp_path
):
    from utils import llama_cpp_path_settings as stock
    from utils import llama_runtime_profiles as profiles

    root = tmp_path / "bundle"
    _native_server(root / stock.llama_server_binary_name())
    service = profiles.LocalRuntimeApprovals()

    def probe(_):
        return profiles.ProbeEvidence(state = "ready")

    preview = service.preview("session", str(root), "a", 0)
    profile_id = service.confirm("session", preview.reference, probe)
    key = profiles.get_named_runtime_key(profile_id)
    same = service.preview("session", str(root), "a", 1, profile_id = profile_id)
    assert service.confirm("session", same.reference, probe) == profile_id
    assert profiles.get_named_runtime_key(profile_id) == key

    service.rename(profile_id, "Renamed", 2)
    assert profiles.get_named_runtime_key(profile_id) == key
    replacement = tmp_path / "new-bundle"
    _native_server(replacement / stock.llama_server_binary_name())
    newer = service.preview("session", str(replacement), "Renamed", 3, profile_id = profile_id)
    assert service.confirm("session", newer.reference, probe) == profile_id
    new_key = profiles.get_named_runtime_key(profile_id)
    assert new_key.profile_id == key.profile_id
    assert new_key.approval_generation == key.approval_generation + 1
    assert new_key.instance_id != key.instance_id
    assert new_key.canonical_root == str(replacement.resolve())
    assert root.is_dir()

    service.unregister(profile_id, 4)
    with pytest.raises(RuntimeError, match = "unavailable"):
        profiles.get_named_runtime_key(profile_id)
    assert replacement.is_dir()


def test_key_read_never_probes_and_environment_pin_prevents_named_execution(
    registry_db, signed_owner, tmp_path, monkeypatch
):
    from utils import llama_cpp_path_settings as stock
    from utils import llama_runtime_profiles as profiles

    root = tmp_path / "bundle"
    _native_server(root / stock.llama_server_binary_name())
    service = profiles.LocalRuntimeApprovals()
    preview = service.preview("session", str(root), "a", 0)
    profile_id = service.confirm(
        "session", preview.reference, lambda _: profiles.ProbeEvidence(state = "ready")
    )
    monkeypatch.setattr(
        profiles, "inspect_local_bundle", lambda *_: pytest.fail("key read must not scan files")
    )
    key = profiles.get_named_runtime_key(profile_id)
    monkeypatch.setenv("UNSLOTH_LLAMA_CPP_PATH", "stock-pin")
    with pytest.raises(RuntimeError, match = "environment"):
        profiles.get_named_runtime_key(profile_id)
    monkeypatch.setenv(stock.MANAGED_LLAMA_CPP_PATH_MARKER, "1")
    assert profiles.get_named_runtime_key(profile_id) == key


def test_edit_rejects_unknown_profile_before_folder_inspection(
    registry_db, signed_owner, monkeypatch
):
    from utils import llama_runtime_profiles as profiles

    service = profiles.LocalRuntimeApprovals()
    monkeypatch.setattr(
        profiles, "inspect_local_bundle", lambda *_: pytest.fail("unknown profile scan")
    )
    with pytest.raises(ValueError, match = "Unknown runtime"):
        service.preview(
            "session", "path", "a", 0, profile_id = "8bc009db-22e5-445a-a88d-c451ca7ddc72"
        )


@pytest.fixture
def runtime_client(registry_db, monkeypatch):
    from contextlib import nullcontext

    from fastapi import FastAPI, Request
    from fastapi.testclient import TestClient
    from auth.authentication import (
        authenticated_via_api_key,
        get_current_credential,
        get_current_subject,
    )
    from routes import llama_runtime_profiles as runtime_routes
    from utils import llama_runtime_profiles as profiles
    from utils.account_context import AccountContext, bind_account, reset_account

    app = FastAPI()

    async def subject(request: Request):
        role = request.headers.get("x-role", "owner")
        api_key = request.headers.get("x-api-key", "") == "1"
        account = AccountContext(role, role, role, credential_gen = "test", via_api_key = api_key)
        token = bind_account(account)
        try:
            yield role
        finally:
            reset_account(token)

    async def via_api(request: Request):
        return request.headers.get("x-api-key", "") == "1"

    app.dependency_overrides[get_current_subject] = subject
    app.dependency_overrides[authenticated_via_api_key] = via_api
    app.dependency_overrides[get_current_credential] = lambda: ("owner", "test")
    monkeypatch.setattr(runtime_routes, "current_credential_write", lambda _: nullcontext())
    monkeypatch.setattr(runtime_routes, "_approvals", profiles.LocalRuntimeApprovals())
    monkeypatch.setattr(runtime_routes, "RUNTIME_PROFILES_ENABLED", True)
    app.include_router(runtime_routes.owner_router, prefix = "/settings")
    app.include_router(runtime_routes.account_router, prefix = "/settings")
    with TestClient(app) as client:
        yield client


def test_private_runtime_routes_deny_managed_account_and_owner_api_key(runtime_client, monkeypatch):
    from routes import llama_runtime_profiles as runtime_routes
    monkeypatch.setattr(
        runtime_routes.profiles, "read_registry", lambda: pytest.fail("accessed private registry")
    )
    for header in ({"x-role": "user"}, {"x-api-key": "1"}):
        response = runtime_client.get("/settings/llama-runtime-profiles", headers = header)
        assert response.status_code == 403
        response = runtime_client.post(
            "/settings/llama-runtime-profiles/preview",
            headers = header,
            json = {"path": "not a folder", "label": "local", "expected_revision": 0},
        )
        assert response.status_code == 403


def test_disabled_profile_feature_has_no_public_registration_path(runtime_client, monkeypatch):
    from routes import llama_runtime_profiles as runtime_routes

    monkeypatch.setattr(runtime_routes, "RUNTIME_PROFILES_ENABLED", False)
    assert runtime_client.get("/settings/llama-runtime-options").status_code == 404
    assert runtime_client.get("/settings/llama-runtime-profiles").status_code == 404


def test_owner_preview_and_confirm_uses_exact_authenticated_session_and_sanitized_options(
    runtime_client, monkeypatch, tmp_path
):
    from routes import llama_runtime_profiles as runtime_routes
    from utils import llama_cpp_path_settings as stock
    from utils import llama_runtime_profiles as profiles

    root = tmp_path / "bundle"
    _native_server(root / stock.llama_server_binary_name())
    monkeypatch.delenv("LLAMA_SERVER_PATH", raising = False)
    monkeypatch.delenv("UNSLOTH_LLAMA_CPP_PATH", raising = False)
    calls = []
    monkeypatch.setattr(
        runtime_routes,
        "_probe_local_candidate",
        lambda candidate, **kwargs: calls.append(candidate)
        or profiles.ProbeEvidence(state = "ready"),
    )
    headers = {"Authorization": "Bearer first-test-session"}
    response = runtime_client.post(
        "/settings/llama-runtime-profiles/preview",
        headers = headers,
        json = {"path": str(root), "label": "Build", "expected_revision": 0},
    )
    assert response.status_code == 200, response.text
    ref = response.json()["reference"]
    assert "first-test-session" not in response.text
    assert calls == []
    other = runtime_client.post(
        "/settings/llama-runtime-profiles",
        headers = {"Authorization": "Bearer different-test-session"},
        json = {"reference": ref},
    )
    assert other.status_code == 403
    assert calls == []
    response = runtime_client.post(
        "/settings/llama-runtime-profiles", headers = headers, json = {"reference": ref}
    )
    assert response.status_code == 200, response.text
    assert len(calls) == 1
    profile_id = response.json()["id"]
    options = runtime_client.get("/settings/llama-runtime-options", headers = {"x-role": "user"})
    assert options.status_code == 200, options.text
    item = next(x for x in options.json()["options"] if x["id"] == profile_id)
    assert item["label"] == "Build"
    for forbidden in ("path", "canonical_root", "digest", "bundle_digest", "executable"):
        assert forbidden not in item
    assert str(root) not in options.text


def test_local_preview_cannot_register_managed_install_directory(
    registry_db, signed_owner, tmp_path, monkeypatch
):
    from utils.llama_cpp_path_settings import llama_server_binary_name
    from utils import llama_runtime_profiles as profiles
    from utils.paths import storage_roots

    studio = tmp_path / "studio"
    managed = studio / "llama-runtime-profiles" / "instances" / "mock"
    _native_server(managed / llama_server_binary_name())
    monkeypatch.setattr(storage_roots, "studio_root", lambda: studio)
    monkeypatch.setattr(
        profiles, "inspect_local_bundle", lambda *_: pytest.fail("managed path inspection")
    )
    service = profiles.LocalRuntimeApprovals()
    with pytest.raises(ValueError, match = "managed"):
        service.preview("session", str(managed), "a", 0)


def test_revoked_credential_prevents_native_probe(registry_db, signed_owner, tmp_path):
    from contextlib import contextmanager
    from utils import llama_cpp_path_settings as stock
    from utils import llama_runtime_profiles as profiles

    root = tmp_path / "bundle"
    _native_server(root / stock.llama_server_binary_name())
    service = profiles.LocalRuntimeApprovals()
    preview = service.preview("session", str(root), "a", 0)

    @contextmanager
    def denied():
        raise PermissionError("revoked")
        yield

    with pytest.raises(PermissionError):
        service.confirm(
            "session",
            preview.reference,
            lambda *_: pytest.fail("revoked credential probe"),
            credential_guard = denied,
        )
    assert profiles.read_registry()["entries"] == {}


def test_corrupt_registry_leaves_only_default_in_public_options(runtime_client, registry_db):
    with registry_db() as conn:
        conn.execute("INSERT INTO app_settings VALUES (?, ?, ?)", (KEY, "broken json", "old"))
    result = runtime_client.get("/settings/llama-runtime-options")
    assert result.status_code == 200
    assert result.json()["registry_unavailable"] is True
    assert [entry["id"] for entry in result.json()["options"]] == ["default"]
    assert "broken json" not in result.text


def _reviewed_bundle_fixture(
    tmp_path,
    monkeypatch,
    count = 12,
):
    import hashlib
    from utils import llama_runtime_profiles as p, llama_cpp_path_settings as stock

    root = tmp_path / "reviewed"
    binary = _native_server(root / stock.llama_server_binary_name())
    for i in range(count):
        (root / f"dep-{i:02}.dll").write_bytes(bytes([i]) * 37)
    (root / "notice.txt").write_text("not a native dependency")
    expected = {
        f.relative_to(root).as_posix(): (
            f.stat().st_size,
            hashlib.sha256(f.read_bytes()).hexdigest(),
        )
        for f in root.iterdir()
        if f.is_file()
    }
    monkeypatch.setattr(p, "_REVIEWED_PARALLEL_MIN_FILES", 1, raising = False)
    monkeypatch.setattr(p, "_REVIEWED_PARALLEL_MIN_BYTES", 1, raising = False)
    monkeypatch.setattr(p.os, "cpu_count", lambda: 4)
    return p, root, binary, expected


def test_reviewed_parallel_digest_order_and_native_checks_are_exact(tmp_path, monkeypatch):
    import threading, time

    p, root, binary, expected = _reviewed_bundle_fixture(tmp_path, monkeypatch)
    before = p.inspect_local_bundle(str(root))
    original = p._digest_file
    lock = threading.Lock()
    active = 0
    peak = 0
    checked = []

    def digest(r, f, cap):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            checked.append((f.name, cap))
        try:
            time.sleep(0.015 if "dep-00" in f.name else 0.005)
            return original(r, f, cap)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(p, "_digest_file", digest)
    assert p.inspect_reviewed_managed_bundle(str(root), expected) == before
    assert active == 0 and 1 < peak <= 4
    assert sorted(checked) == sorted(
        (name, size) for name, (size, sha) in expected.items() if name != "notice.txt"
    )


@pytest.mark.parametrize(
    "bad",
    ["unknown", "missing", "same_size", "oversize", "hardlink", "reparse", "during", "new_during"],
)
def test_reviewed_parallel_rejects_bad_paths_bytes_and_final_mutation(tmp_path, monkeypatch, bad):
    import os

    p, root, binary, expected = _reviewed_bundle_fixture(tmp_path, monkeypatch)
    target = root / "dep-00.dll"
    if bad == "unknown":
        (root / "foreign.dll").write_bytes(b"x")
    elif bad == "missing":
        target.unlink()
    elif bad == "same_size":
        old = target.stat()
        target.write_bytes(b"z" * old.st_size)
        os.utime(target, ns = (old.st_atime_ns, old.st_mtime_ns))
    elif bad == "oversize":
        target.write_bytes(b"z" * 100)
    elif bad == "hardlink":
        try:
            os.link(target, tmp_path / "external.dll")
        except OSError:
            pytest.skip("hardlinks unsupported")
    elif bad == "reparse":
        target.unlink()
        try:
            target.symlink_to(root / "dep-01.dll")
        except OSError:
            pytest.skip("symlinks unavailable")
    elif bad in ("during", "new_during"):
        original = p._digest_file

        def digest(r, f, cap):
            result = original(r, f, cap)
            if f == target:
                if bad == "during":
                    f.write_bytes(b"z" * result[1].st_size)
                else:
                    (root / "added.dll").write_bytes(b"x")
            return result

        monkeypatch.setattr(p, "_digest_file", digest)
    with pytest.raises(ValueError):
        p.inspect_reviewed_managed_bundle(str(root), expected)


def test_reviewed_parallel_aggregate_cap_before_reads_and_pool_failure_is_bounded(
    tmp_path, monkeypatch
):
    import threading, time

    p, root, binary, expected = _reviewed_bundle_fixture(tmp_path, monkeypatch, count = 20)
    cap = sum(size for name, (size, _) in expected.items() if name != "notice.txt")
    original = p._digest_file
    with monkeypatch.context() as m:
        m.setattr(p, "_MAX_NATIVE_BYTES", cap - 1)
        m.setattr(p, "_digest_file", lambda *_: pytest.fail("hash scheduled before aggregate cap"))
        with pytest.raises(ValueError):
            p.inspect_reviewed_managed_bundle(str(root), expected)
    lock = threading.Lock()
    active = 0
    seen = []

    def fail_first(r, f, cap):
        nonlocal active
        with lock:
            active += 1
            seen.append(f.name)
        try:
            if f.name == "dep-00.dll":
                raise ValueError("synthetic hash failure")
            time.sleep(0.05)
            return original(r, f, cap)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(p, "_digest_file", fail_first)
    with pytest.raises(ValueError, match = "synthetic hash failure"):
        p.inspect_reviewed_managed_bundle(str(root), expected)
    assert 1 <= len(seen) <= 4 and active == 0


def test_reviewed_parallel_pool_busy_and_small_use_original_serial(tmp_path, monkeypatch):
    p, root, binary, expected = _reviewed_bundle_fixture(tmp_path, monkeypatch)
    before = p.inspect_local_bundle(str(root))
    monkeypatch.setattr(
        p, "ThreadPoolExecutor", lambda *a, **k: pytest.fail("unexpected pool"), raising = False
    )
    monkeypatch.setattr(p, "_REVIEWED_PARALLEL_MIN_FILES", 1000)
    assert p.inspect_reviewed_managed_bundle(str(root), expected) == before
    monkeypatch.setattr(p, "_REVIEWED_PARALLEL_MIN_FILES", 1)
    with p._REVIEWED_HASH_POOL_GATE:
        assert p.inspect_reviewed_managed_bundle(str(root), expected) == before
    # Single-core/unknown CPU hosts must still take the genuine serial path.
    for cpu_count in (1, None):
        monkeypatch.setattr(p.os, "cpu_count", lambda: cpu_count)
        assert p.inspect_reviewed_managed_bundle(str(root), expected) == before


def test_reviewed_parallel_rejects_directory_swap_with_same_content(tmp_path, monkeypatch):
    import hashlib

    p, root, binary, expected = _reviewed_bundle_fixture(tmp_path, monkeypatch)
    directory = root / "kernels"
    directory.mkdir()
    target = directory / "kernel.co"
    target.write_bytes(b"identical kernel bytes")
    expected["kernels/kernel.co"] = (
        target.stat().st_size,
        hashlib.sha256(target.read_bytes()).hexdigest(),
    )
    original = p._digest_file

    def digest(r, f, cap):
        result = original(r, f, cap)
        if f == target:
            data = f.read_bytes()
            directory.rename(tmp_path / "original-kernels")
            directory.mkdir()
            target.write_bytes(data)
        return result

    monkeypatch.setattr(p, "_digest_file", digest)
    with pytest.raises(ValueError):
        p.inspect_reviewed_managed_bundle(str(root), expected)
    assert p._REVIEWED_HASH_POOL_GATE.acquire(blocking = False)
    p._REVIEWED_HASH_POOL_GATE.release()


def test_reviewed_parallel_preserves_zero_byte_catalog_member_digest(tmp_path, monkeypatch):
    import hashlib

    p, root, binary, expected = _reviewed_bundle_fixture(tmp_path, monkeypatch)
    (root / "empty.co").touch()
    expected["empty.co"] = (0, hashlib.sha256(b"").hexdigest())
    assert p.inspect_reviewed_managed_bundle(str(root), expected) == p.inspect_local_bundle(
        str(root)
    )


def test_bundle_inspection_does_not_require_python310_zip(tmp_path, monkeypatch):
    import builtins

    p, root, binary, expected = _reviewed_bundle_fixture(tmp_path, monkeypatch)
    before = p.inspect_local_bundle(str(root))

    def legacy_zip(*values):
        return builtins.zip(*values)

    monkeypatch.setattr(p, "zip", legacy_zip, raising = False)
    assert p.inspect_local_bundle(str(root)) == before


@pytest.mark.parametrize("extra", [False, True])
def test_bundle_scan_rejects_missing_or_extra_hash_results(tmp_path, monkeypatch, extra):
    p, root, binary, expected = _reviewed_bundle_fixture(tmp_path, monkeypatch)
    original = p._serial_bundle_digests

    def incomplete(r, ordered):
        values = list(original(r, ordered))
        return iter(values + [values[-1]] if extra else values[:-1])

    monkeypatch.setattr(p, "_serial_bundle_digests", incomplete)
    with pytest.raises(ValueError):
        p.inspect_local_bundle(str(root))


def test_reviewed_fixture_guarantees_workers_even_on_one_cpu(tmp_path, monkeypatch):
    from utils import llama_runtime_profiles as p

    monkeypatch.setattr(p.os, "cpu_count", lambda: 1)
    p, root, binary, expected = _reviewed_bundle_fixture(tmp_path, monkeypatch)
    assert p._reviewed_parallel_eligible(expected, binary.name)
    assert p.os.cpu_count() > 1
