# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import base64
import hashlib
import hmac
import json
import os
import time
from pathlib import Path

import pytest
from fastapi import HTTPException

from hub.services.datasets import local
from hub.utils.paths import resolve_dataset_path
import utils.native_path_leases as leases

SECRET = b"d" * 32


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
    path: Path,
    *,
    operation = "dataset-import",
    path_kind = "dataset",
) -> str:
    stat = path.stat()
    now_ms = int(time.time() * 1000)
    payload = {
        "version": 1,
        "operation": operation,
        "canonical_path": str(path),
        "path_kind": path_kind,
        "path_type": "directory" if path.is_dir() else "file",
        "source_kind": "drop",
        "token_id_hash": hashlib.sha256(b"dataset_token").hexdigest(),
        "issued_at_ms": now_ms,
        "expires_at_ms": now_ms + 120_000,
        "nonce": os.urandom(16).hex(),
        "display_label": path.name,
        "size_bytes": None if path.is_dir() else stat.st_size,
        "modified_ms": int(stat.st_mtime_ns // 1_000_000),
    }
    payload_b64 = _b64(json.dumps(payload).encode("utf-8"))
    signature = hmac.new(
        SECRET,
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    return f"{payload_b64}.{_b64(signature)}"


def _copies(tmp_path):
    uploads = tmp_path / "uploads"
    return sorted(uploads.iterdir()) if uploads.exists() else []


def test_a_dropped_dataset_trains_where_it_is(monkeypatch, tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_text('{"text":"hello"}\n', encoding = "utf-8")
    monkeypatch.setattr(local, "DATASET_UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(local, "get_upload_limit_mb", lambda: 0)

    response = asyncio.run(local.upload_dataset_response(None, _sign(source)))

    assert Path(response.stored_path).samefile(source) and response.filename == source.name
    assert not _copies(tmp_path)
    assert resolve_dataset_path(response.stored_path).samefile(source)


def test_a_dropped_folder_trains_where_it_is(tmp_path):
    folder = tmp_path / "rows"
    folder.mkdir()
    with pytest.raises(HTTPException) as empty:
        local._native_upload_dataset_response(_sign(folder))
    assert empty.value.status_code == 400 and ".parquet" in empty.value.detail
    (folder / "a.jsonl").write_text('{"text":"hello"}\n', encoding = "utf-8")
    response = local._native_upload_dataset_response(_sign(folder))
    assert Path(response.stored_path).samefile(folder)


def test_a_managed_account_still_gets_a_copy(monkeypatch, tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_text('{"text":"hello"}\n', encoding = "utf-8")
    monkeypatch.setattr(local, "DATASET_UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(local, "is_owner_context", lambda: False)

    response = local._native_upload_dataset_response(_sign(source))

    assert [Path(response.stored_path)] == _copies(tmp_path)
    assert Path(response.stored_path).read_bytes() == source.read_bytes()


def test_a_file_to_convert_is_only_read(monkeypatch, tmp_path):
    source = tmp_path / "train.csv"
    source.write_text("a;b\n1;2\n", encoding = "utf-8")
    monkeypatch.setattr(local, "DATASET_UPLOAD_DIR", tmp_path / "uploads")

    response = local._native_upload_dataset_response(_sign(source), csv_delimiter = ";")

    assert source.read_text(encoding = "utf-8") == "a;b\n1;2\n"
    assert [Path(response.stored_path)] == _copies(tmp_path)
    assert Path(response.stored_path).read_text(encoding = "utf-8").split() == ["a,b", "1,2"]


@pytest.mark.parametrize(
    "operation,path_kind",
    [("attach", "dataset"), ("dataset-import", "attachment")],
)
def test_dataset_drop_rejects_grants_for_other_purposes(
    monkeypatch, tmp_path, operation, path_kind
):
    source = tmp_path / "train.csv"
    source.write_text("text\nhello\n", encoding = "utf-8")
    monkeypatch.setattr(local, "DATASET_UPLOAD_DIR", tmp_path / "uploads")

    with pytest.raises(HTTPException) as excinfo:
        local._native_upload_dataset_response(
            _sign(source, operation = operation, path_kind = path_kind)
        )

    assert excinfo.value.status_code == 400


def test_dataset_drop_rejects_unsupported_extensions(monkeypatch, tmp_path):
    source = tmp_path / "payload.exe"
    source.write_bytes(b"MZ")
    monkeypatch.setattr(local, "DATASET_UPLOAD_DIR", tmp_path / "uploads")

    with pytest.raises(HTTPException) as excinfo:
        local._native_upload_dataset_response(_sign(source))

    assert excinfo.value.status_code == 400
