# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The four secrets kept as ``app_secrets`` rows: made once, read again after that, one value for
every process, and a damaged row is an error, never a fresh secret."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from auth import storage

_SECRETS = {
    "api_key_pbkdf2_salt": ("_get_or_create_api_key_pbkdf2_salt", "_api_key_pbkdf2_salt_cache"),
    "studio_identity_secret": ("get_or_create_identity_secret", "_identity_secret_cache"),
    "credential_encryption_key_v1": (
        "get_or_create_credential_encryption_key",
        "_credential_encryption_key_cache",
    ),
    "preview_link_secret": ("get_or_create_preview_link_secret", "_preview_link_secret_cache"),
}
_each_secret = pytest.mark.parametrize("key, reader, cache", [(k, *v) for k, v in _SECRETS.items()])


@pytest.fixture(autouse = True)
def auth_db(tmp_path, monkeypatch):
    path = tmp_path / "auth.db"
    monkeypatch.setattr(storage, "DB_PATH", path)
    for _reader, cache in _SECRETS.values():
        monkeypatch.setattr(storage, cache, None)
    return path


def _execute(path, sql, *params):
    conn = sqlite3.connect(path)
    try:
        with conn:
            return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _rows(path):
    return dict(_execute(path, "SELECT key, value FROM app_secrets"))


@_each_secret
def test_made_once_then_read_from_the_cache_then_from_the_row(
    auth_db, monkeypatch, key, reader, cache
):
    first = getattr(storage, reader)()
    assert len(first) == 32
    assert _rows(auth_db) == {key: first.hex()}
    assert getattr(storage, cache) == first

    with monkeypatch.context() as patch:
        patch.setattr(storage, "get_connection", lambda: pytest.fail("the cache was not used"))
        assert getattr(storage, reader)() == first

    setattr(storage, cache, None)
    assert getattr(storage, reader)() == first
    assert _rows(auth_db) == {key: first.hex()}


@_each_secret
def test_a_row_written_between_the_read_and_the_insert_wins(
    auth_db, monkeypatch, key, reader, cache
):
    storage.get_connection().close()
    rival, ours = "ab" * 32, "cd" * 32

    def token_hex(_size):
        _execute(auth_db, "INSERT INTO app_secrets (key, value) VALUES (?, ?)", key, rival)
        return ours

    monkeypatch.setattr(storage.secrets, "token_hex", token_hex)
    assert getattr(storage, reader)().hex() == rival
    assert _rows(auth_db) == {key: rival}


@_each_secret
def test_a_damaged_row_is_an_error_and_is_left_alone(auth_db, key, reader, cache):
    storage.get_connection().close()
    _execute(auth_db, "INSERT INTO app_secrets (key, value) VALUES (?, ?)", key, "not hex")
    for _call in range(2):
        with pytest.raises(ValueError):
            getattr(storage, reader)()
    assert getattr(storage, cache) is None
    assert _rows(auth_db) == {key: "not hex"}


def test_only_the_encryption_key_refuses_a_short_value(auth_db):
    storage.get_connection().close()
    for key, (reader, cache) in _SECRETS.items():
        _execute(auth_db, "INSERT INTO app_secrets (key, value) VALUES (?, ?)", key, "abcd")
        if key == "credential_encryption_key_v1":
            with pytest.raises(ValueError, match = "Invalid credential encryption key"):
                getattr(storage, reader)()
            assert getattr(storage, cache) is None
        else:
            assert getattr(storage, reader)() == b"\xab\xcd"


def test_two_processes_started_together_agree(tmp_path):
    code = (
        "import sys\n"
        "from auth import storage\n"
        "print('ready', flush = True)\n"
        "sys.stdin.readline()\n"
        f"for name in {[reader for reader, _cache in _SECRETS.values()]!r}:\n"
        "    print(getattr(storage, name)().hex(), flush = True)\n"
    )
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", code],
            cwd = Path(__file__).resolve().parents[1],
            env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(tmp_path / "studio-home")},
            stdin = subprocess.PIPE,
            stdout = subprocess.PIPE,
            text = True,
        )
        for _ in range(2)
    ]
    try:
        for process in processes:
            assert process.stdout.readline().strip() == "ready"
        for process in processes:
            process.stdin.write("go\n")
            process.stdin.flush()
        answers = [process.communicate(timeout = 120)[0].split() for process in processes]
    finally:
        for process in processes:
            process.kill()
    assert [process.returncode for process in processes] == [0, 0]
    assert answers[0] == answers[1]
    assert len(set(answers[0])) == 4
