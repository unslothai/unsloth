# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Desktop drops reach the RAG ingest through a signed native path grant (#7661)."""

import base64
import hashlib
import hmac
import json
import os
import time

import pytest
from fastapi import HTTPException

from core.rag import config
import utils.native_path_leases as leases
from routes.rag import _resolve_document_upload, _save_native_path_upload
from utils.paths import rag_uploads_root

SECRET = b"n" * 32


@pytest.fixture(autouse = True)
def _lease_secret(monkeypatch):
    monkeypatch.setenv(
        leases.LEASE_SECRET_ENV,
        base64.urlsafe_b64encode(SECRET).decode("ascii").rstrip("="),
    )
    monkeypatch.setattr(leases, "_CACHED_LEASE_SECRET", None, raising = False)
    yield
    monkeypatch.setattr(leases, "_CACHED_LEASE_SECRET", None, raising = False)


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _sign(
    path,
    *,
    operation = "attach",
    path_kind = "attachment",
    identity_options = None,
    nonce = None,
    secret = SECRET,
):
    """Mint the grant Rust would sign for a dropped file."""
    st = os.stat(path)
    path_type = "directory" if os.path.isdir(path) else "file"
    now_ms = int(time.time() * 1000)
    identities = identity_options or ((st.st_dev, st.st_ino),)
    payload = {
        "version": 1,
        "operation": operation,
        "canonical_path": str(path),
        "path_kind": path_kind,
        "path_type": path_type,
        "source_kind": "drop",
        "token_id_hash": hashlib.sha256(b"path_token").hexdigest(),
        "issued_at_ms": now_ms,
        "expires_at_ms": now_ms + 120_000,
        "nonce": nonce or os.urandom(16).hex(),
        "display_label": os.path.basename(path),
        "size_bytes": st.st_size if path_type == "file" else None,
        "modified_ms": int(st.st_mtime_ns // 1_000_000) if path_type == "file" else None,
        "device_id": ":".join(format(identity[0], "x") for identity in identities),
        "file_id": ":".join(format(identity[1], "x") for identity in identities),
    }
    payload_b64 = _b64(json.dumps(payload).encode("utf-8"))
    signature = hmac.new(secret, payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64(signature)}"


def _doc(
    tmp_path,
    name = "notes.txt",
    body = "alpha bravo charlie",
):
    path = tmp_path / name
    path.write_text(body, encoding = "utf-8")
    return path


def test_signed_drop_is_copied_into_the_uploads_root(rag_home, tmp_path):
    source = _doc(tmp_path)
    stored_path, filename, content_hash = _save_native_path_upload(_sign(source))

    assert filename == "notes.txt"
    assert content_hash == hashlib.sha256(source.read_bytes()).hexdigest()
    # Copied, not referenced: ingestion must not read from wherever the user dragged from.
    assert os.path.realpath(stored_path) != os.path.realpath(source)
    with open(stored_path, encoding = "utf-8") as handle:
        assert handle.read() == "alpha bravo charlie"


def test_forged_signature_is_rejected(rag_home, tmp_path):
    source = _doc(tmp_path)
    with pytest.raises(HTTPException) as excinfo:
        _save_native_path_upload(_sign(source, secret = b"z" * 32))
    assert excinfo.value.status_code == 400


@pytest.mark.parametrize(
    "kwargs",
    [
        {"operation": "load-model"},
        {"path_kind": "model"},
    ],
)
def test_grant_for_another_purpose_is_rejected(rag_home, tmp_path, kwargs):
    source = _doc(tmp_path)
    with pytest.raises(HTTPException):
        _save_native_path_upload(_sign(source, **kwargs))


@pytest.mark.parametrize(
    ("text", "share"),
    [
        (r"\\server\share\a.pdf", True),
        (r"\\?\UNC\server\share\a.pdf", True),
        (r"C:\a.pdf", False),
        (r"\\?\C:\a.pdf", False),
        (r"\\.\pipe\a", False),
        (r"\\?\GLOBALROOT\Device\a", False),
        (r"\\?\UNC\.\pipe", False),
        (r"\\server", False),
    ],
)
def test_only_a_share_counts_as_a_network_path(text, share):
    assert leases._is_share(text) is share


@pytest.mark.parametrize(
    ("text", "wsl"),
    [
        (r"\\wsl$\Ubuntu\home\u\proj", True),
        ("\\\\wsl$\\Ubuntu\\", True),
        (r"\\wsl.localhost\Ubuntu\home\u\proj", True),
        (r"\\?\UNC\wsl$\Ubuntu\home\u\proj", True),
        (r"\\?\unc\WSL.LOCALHOST\Ubuntu\a", True),
        ("//wsl$/Ubuntu/home/u/proj", True),
        (r"\\server\share\docs", False),
        (r"\\.\UNC\wsl$\Ubuntu\a", False),
        (r"\\wsl$", False),
        (r"\\wsl$\.\a", False),
        (r"\\wsl$\..\a", False),
        (r"\\wsl$\. \home\u", False),
        (r"\\wsl$\.. \home\u", False),
        (r"\\wsl.localhost.evil\Ubuntu\a", False),
        (r"\\.\pipe\a", False),
        (r"\\?\GLOBALROOT\Device\a", False),
    ],
)
def test_only_wsl_shares_match_wsl_share_policy(monkeypatch, text, wsl):
    from pathlib import Path
    from types import SimpleNamespace

    assert leases._is_wsl_share(text) is wsl
    monkeypatch.setattr(leases, "os", SimpleNamespace(**{**vars(os), "name": "nt"}))
    if wsl:
        leases._reject_network_or_device_path(Path(text), allow_wsl_share = True)
    else:
        with pytest.raises(leases.NativePathLeaseError, match = "Network paths"):
            leases._reject_network_or_device_path(Path(text), allow_wsl_share = True)
    with pytest.raises(leases.NativePathLeaseError, match = "Network paths"):
        leases._reject_network_or_device_path(Path(text), allow_wsl_share = False)


def _sign_raw_lease(
    path,
    *,
    operation,
    path_kind,
    source_kind,
    path_type = None,
):
    now_ms = int(time.time() * 1000)
    payload = {
        "version": 1,
        "operation": operation,
        "canonical_path": path,
        "path_kind": path_kind,
        "path_type": path_type or ("directory" if path_kind == "document-folder" else "file"),
        "source_kind": source_kind,
        "token_id_hash": hashlib.sha256(b"path_token").hexdigest(),
        "issued_at_ms": now_ms,
        "expires_at_ms": now_ms + 120_000,
        "nonce": os.urandom(16).hex(),
        "display_label": "target",
        "device_id": "1",
        "file_id": "2",
    }
    payload_b64 = _b64(json.dumps(payload).encode("utf-8"))
    signature = hmac.new(SECRET, payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64(signature)}"


@pytest.mark.parametrize(
    ("path", "path_kind", "source_kind", "operation", "path_type", "error_match", "reaches_lstat"),
    [
        (
            r"\\wsl.localhost\Ubuntu\home\u\proj",
            "document-folder",
            "dialog",
            "link-documents",
            "directory",
            "no longer accessible",
            True,
        ),
        (
            r"\\wsl$\Ubuntu\proc",
            "document-folder",
            "dialog",
            "link-documents",
            "directory",
            "Device and virtual filesystem",
            False,
        ),
        (
            r"\\wsl$\Ubuntu\proc.",
            "document-folder",
            "dialog",
            "link-documents",
            "directory",
            "Device and virtual filesystem",
            False,
        ),
        (
            r"\\wsl$\Ubuntu\proc ",
            "document-folder",
            "dialog",
            "link-documents",
            "directory",
            "Device and virtual filesystem",
            False,
        ),
        (
            r"\\wsl.localhost\Ubuntu\home\..\proc.",
            "document-folder",
            "dialog",
            "link-documents",
            "directory",
            "Device and virtual filesystem",
            False,
        ),
        (
            r"\\wsl.localhost\Ubuntu\home\..\dev",
            "document-folder",
            "dialog",
            "link-documents",
            "directory",
            "Device and virtual filesystem",
            False,
        ),
        (
            r"\\wsl.localhost\Ubuntu\home\u\proj",
            "document-folder",
            "dialog",
            "link-documents",
            "file",
            "Network paths",
            False,
        ),
        (
            r"\\wsl.localhost\Ubuntu\home\u\proj",
            "document-folder",
            "drop",
            "link-documents",
            "directory",
            "Network paths",
            False,
        ),
        (r"\\wsl$\Ubuntu\m.gguf", "model", "dialog", "load-model", "file", "Network paths", False),
        (r"\\wsl$\Ubuntu\a.txt", "attachment", "dialog", "attach", "file", "Network paths", False),
        (
            r"\\wsl$\Ubuntu\d.jsonl",
            "dataset",
            "dialog",
            "dataset-import",
            "file",
            "Network paths",
            False,
        ),
        (
            r"\\server\share\docs",
            "document-folder",
            "dialog",
            "link-documents",
            "directory",
            "Network paths",
            False,
        ),
    ],
)
def test_wsl_share_lease_is_allowed_only_for_dialog_document_folders(
    monkeypatch, path, path_kind, source_kind, operation, path_type, error_match, reaches_lstat
):
    from types import SimpleNamespace

    lease = _sign_raw_lease(
        path,
        operation = operation,
        path_kind = path_kind,
        source_kind = source_kind,
        path_type = path_type,
    )
    probed = []

    def fake_lstat(target):
        probed.append(str(target))
        raise OSError("not present")

    monkeypatch.setattr(
        leases, "os", SimpleNamespace(**{**vars(os), "name": "nt", "lstat": fake_lstat})
    )
    with pytest.raises(leases.NativePathLeaseError, match = error_match):
        leases.verify_native_path_lease(lease, operation = operation)
    assert bool(probed) is reaches_lstat


@pytest.mark.parametrize(
    ("resolved_target", "error_match"),
    [
        (r"\\server\share\docs", "Network paths"),
        (r"\\wsl.localhost\Ubuntu\proc", "Device and virtual filesystem"),
    ],
)
def test_wsl_share_lease_rejects_resolved_disallowed_target(
    monkeypatch, resolved_target, error_match
):
    from pathlib import Path
    from types import SimpleNamespace

    lease = _sign_raw_lease(
        r"\\wsl.localhost\Ubuntu\home\u\proj",
        operation = "link-documents",
        path_kind = "document-folder",
        source_kind = "dialog",
        path_type = "directory",
    )
    monkeypatch.setattr(
        leases,
        "os",
        SimpleNamespace(
            **{**vars(os), "name": "nt", "lstat": lambda _p: SimpleNamespace(st_mode = 0o040755)}
        ),
    )
    monkeypatch.setattr(Path, "resolve", lambda _self, strict = False: Path(resolved_target))
    with pytest.raises(leases.NativePathLeaseError, match = error_match):
        leases.verify_native_path_lease(lease, operation = "link-documents")


@pytest.mark.skipif(os.name != "nt", reason = "network shares are a Windows path form")
def test_a_file_dropped_from_a_share_is_copied(rag_home, tmp_path):
    source = _doc(tmp_path)
    drive, rest = os.path.splitdrive(os.path.realpath(source))
    share = f"\\\\?\\UNC\\localhost\\{drive[0]}${rest}"
    if not os.path.exists(share):
        pytest.skip("this machine does not serve its drives")
    stored_path, _, _ = _save_native_path_upload(_sign(share))
    with open(stored_path, encoding = "utf-8") as handle:
        assert handle.read() == "alpha bravo charlie"
    with pytest.raises(leases.NativePathLeaseError, match = "Network paths"):
        leases.verify_native_path_lease(
            _sign(share, operation = "load-model", path_kind = "model"), operation = "load-model"
        )


def test_unsupported_extension_is_rejected(rag_home, tmp_path):
    source = _doc(tmp_path, name = "payload.exe", body = "MZ")
    with pytest.raises(HTTPException):
        _save_native_path_upload(_sign(source))


def test_empty_file_is_rejected(rag_home, tmp_path):
    source = _doc(tmp_path, body = "")
    with pytest.raises(HTTPException) as excinfo:
        _save_native_path_upload(_sign(source))
    assert excinfo.value.status_code == 400


def test_native_drop_uses_the_shared_size_limit(rag_home, tmp_path, monkeypatch):
    source = _doc(tmp_path, body = "x" * 4096)
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 1024)

    with pytest.raises(HTTPException) as excinfo:
        _save_native_path_upload(_sign(source))

    assert excinfo.value.status_code == 413
    assert list(rag_uploads_root().glob("*.txt")) == []


def test_grant_is_single_use(rag_home, tmp_path):
    source = _doc(tmp_path)
    lease = _sign(source)
    _save_native_path_upload(lease)
    with pytest.raises(HTTPException):
        _save_native_path_upload(lease)


def test_document_folder_grant_binds_identity_but_allows_content_changes(tmp_path):
    folder = tmp_path / "documents"
    folder.mkdir()
    lease = _sign(folder, operation = "link-documents", path_kind = "document-folder")
    (folder / "new.txt").write_text("new content", encoding = "utf-8")

    grant = leases.verify_native_path_lease(
        lease,
        operation = "link-documents",
        expected_kind = "document-folder",
        expected_path_type = "directory",
    )

    assert grant.canonical_path == folder

    replaced_lease = _sign(folder, operation = "link-documents", path_kind = "document-folder")
    old_folder = tmp_path / "old-documents"
    folder.rename(old_folder)
    folder.mkdir()
    with pytest.raises(leases.NativePathLeaseError, match = "changed"):
        leases.verify_native_path_lease(
            replaced_lease,
            operation = "link-documents",
            expected_kind = "document-folder",
            expected_path_type = "directory",
        )


@pytest.mark.parametrize(("uses_extended_identity", "matching_index"), [(False, 0), (True, 1)])
def test_grant_uses_the_identity_exposed_by_its_python_runtime(
    tmp_path, monkeypatch, uses_extended_identity, matching_index
):
    folder = tmp_path / "documents"
    folder.mkdir()
    current = (folder.stat().st_dev, folder.stat().st_ino)
    other = (current[0] + 1, current[1] + 1)
    accepted = [other, other]
    accepted[matching_index] = current
    lease = _sign(
        folder,
        operation = "link-documents",
        path_kind = "document-folder",
        identity_options = accepted,
    )
    rejected = [other, other]
    rejected[1 - matching_index] = current
    rejected_lease = _sign(
        folder,
        operation = "link-documents",
        path_kind = "document-folder",
        identity_options = rejected,
    )
    monkeypatch.setattr(leases, "_WINDOWS_STAT_USES_FILE_ID_INFO", uses_extended_identity)

    grant = leases.verify_native_path_lease(
        lease,
        operation = "link-documents",
        expected_kind = "document-folder",
        expected_path_type = "directory",
    )

    assert (grant.device_id, grant.file_id) == current
    with pytest.raises(leases.NativePathLeaseError, match = "changed"):
        leases.verify_native_path_lease(
            rejected_lease,
            operation = "link-documents",
            expected_kind = "document-folder",
            expected_path_type = "directory",
        )


def test_resolver_needs_one_of_file_or_lease(rag_home):
    with pytest.raises(HTTPException) as excinfo:
        _resolve_document_upload(None, None)
    assert excinfo.value.status_code == 400
