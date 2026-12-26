# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Selected runtime planning with synthetic native headers, no probes or model loads."""
from pathlib import Path
import pytest

from test_llama_runtime_profiles import registry_db, signed_owner, _native_server
from utils import llama_runtime_profiles as profiles
from utils import llama_cpp_path_settings as stock


def _register(tmp_path, label = "Alternate"):
    root = tmp_path / label
    binary = _native_server(root / stock.llama_server_binary_name())
    approvals = profiles.LocalRuntimeApprovals()
    preview = approvals.preview("session", str(root), label, profiles.read_registry()["revision"])
    pid = approvals.confirm("session", preview.reference, lambda _: profiles.ProbeEvidence("ready", 123))
    return pid, binary


def _resolve(selected, *, finder = lambda: pytest.fail("global finder called for named runtime")):
    from utils.llama_runtime_resolution import resolve_runtime
    return resolve_runtime(selected, find_default = finder, launch_path = lambda path: path,
                           binary_revision = lambda path: (str(path), Path(path).stat().st_mtime_ns) if path else (),
                           library_dir = lambda path: Path(path).parent)


def test_named_resolves_exact_approved_binary_without_global_discovery(tmp_path, registry_db, signed_owner):
    pid, binary = _register(tmp_path)
    resolved = _resolve(pid)
    assert resolved.executable == str(binary.resolve())
    assert resolved.library_dir == str(binary.parent.resolve())
    assert resolved.key.profile_id == pid
    assert resolved.key.approval_generation == 1
    assert resolved.public_revision == _resolve(pid).public_revision
    assert str(binary) not in repr(resolved)
    assert str(binary) not in resolved.public_revision
    assert not resolved.allows_stock_recovery


def test_changed_named_bytes_and_revoked_profile_never_fall_back(tmp_path, registry_db, signed_owner):
    pid, binary = _register(tmp_path)
    data = binary.read_bytes()
    binary.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(RuntimeError, match = "changed"):
        _resolve(pid)
    binary.write_bytes(data)
    profiles.LocalRuntimeApprovals().unregister(pid, 1)
    with pytest.raises(RuntimeError, match = "unavailable"):
        _resolve(pid)


def test_named_pin_and_generation_change_during_verification_fail_closed(tmp_path, registry_db, signed_owner, monkeypatch):
    pid, binary = _register(tmp_path)
    monkeypatch.setenv("LLAMA_SERVER_PATH", "operator-pin")
    with pytest.raises(RuntimeError, match = "pin"):
        _resolve(pid)
    monkeypatch.delenv("LLAMA_SERVER_PATH")
    inspect = profiles.inspect_local_bundle
    def revoke(path):
        result = inspect(path)
        profiles.LocalRuntimeApprovals().unregister(pid, 1)
        return result
    monkeypatch.setattr(profiles, "inspect_local_bundle", revoke)
    with pytest.raises(RuntimeError, match = "unavailable|changed"):
        _resolve(pid)


def test_default_uses_stock_discovery_and_explicit_missing_state(tmp_path, monkeypatch):
    binary = _native_server(tmp_path / stock.llama_server_binary_name())
    resolved = _resolve("default", finder = lambda: str(binary))
    assert resolved.executable == str(binary)
    assert resolved.allows_stock_recovery and resolved.key.profile_id == "default"
    missing = _resolve(None, finder = lambda: None)
    assert missing.executable is None and missing.library_dir is None
    assert missing.allows_stock_recovery
    assert resolved.public_revision != missing.public_revision
