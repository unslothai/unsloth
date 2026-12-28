# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Smart App Control refuses the library of cffi or cryptography: Studio starts, and no check gets weaker."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]

REFUSE = """
import sys
from importlib.machinery import ExtensionFileLoader as Loader

refused = {name!r}
tries = []
real_create_module = Loader.create_module


def create_module(self, spec):
    if refused and (spec.name + ".").startswith(refused + "."):
        tries.append(spec.name)
        raise ImportError(
            "DLL load failed while importing " + spec.name.rpartition(".")[2]
            + ": An Application Control policy has blocked this file.",
            name = spec.name,
            path = spec.origin,
        )
    return real_create_module(self, spec)


Loader.create_module = create_module
"""

SAVE = """
import json
from auth import storage as auth
from auth.authentication import create_access_token
from storage import credential_secrets, mcp_servers_db
from utils import network_settings

auth.create_initial_user(auth.DEFAULT_ADMIN_USERNAME, "a password 1", "s" * 48)
credential_secrets.save_hf_token("hf_saved")
credential_secrets.save_provider_api_key("p1", "sk-saved")
mcp_servers_db.create_server("m1", "One", "https://a.example/mcp", '{"Authorization": "Bearer saved"}')
mcp_servers_db.create_server("local", "Local", "stdio:python server.py", is_enabled = False)
credential_secrets.upsert_secret("github_copilot_oauth", "copilot", '{"access_token": "saved"}')
credential_secrets.upsert_secret("openai_codex_oauth", "chatgpt", '{"access_token": "saved"}')
network_settings.update_network_settings(
    {"proxy_mode": "custom", "proxy_url": "http://me:secret@proxy.example:8080"}
)
print(json.dumps({"token": create_access_token(auth.DEFAULT_ADMIN_USERNAME)}))
"""

REFUSED = """
import asyncio, base64, contextlib, hashlib, hmac, json, sqlite3
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from auth import authentication, storage as auth
from core.inference import key_exchange
from routes.provider_credentials import resolve_provider_api_key_or_400
from storage import credential_secrets, mcp_servers_db
from utils import encryption_support, network_settings
from utils.encryption_support import EncryptionUnavailable
from utils.paths import studio_db_path

assert tries and not authentication.jwt.algorithms.has_crypto

SECRET, NAME = "s" * 48, auth.DEFAULT_ADMIN_USERNAME


def subject(token):
    credentials = HTTPAuthorizationCredentials(scheme = "Bearer", credentials = token)
    return asyncio.run(authentication.get_current_subject_allow_password_change(credentials))


def forged(algorithm, secret = SECRET, digest = hashlib.sha256):
    part = lambda value: base64.urlsafe_b64encode(value).rstrip(b"=").decode()
    text = part(json.dumps({"alg": algorithm, "typ": "JWT"}).encode())
    text += "." + part(json.dumps({"sub": NAME, "exp": 4102444800}).encode())
    signature = hmac.new(secret.encode(), text.encode(), digest).digest() if digest else b""
    return text + "." + part(signature)


# Nobody is signed out, and only a correct HS256 signature counts.
assert subject(TOKEN) == NAME
assert subject(authentication.create_access_token(NAME)) == NAME
assert subject(forged("HS256")) == NAME
for token in (
    forged("HS256", "t" * 48),
    forged("none", digest = None),
    forged("HS256", digest = None),
    forged("HS512", digest = hashlib.sha512),
    forged("RS256"),
    forged("ES256"),
):
    try:
        subject(token)
    except HTTPException as error:
        assert error.status_code == 401
    else:
        raise AssertionError(token)


def saved():
    with contextlib.closing(sqlite3.connect(studio_db_path())) as conn:
        return [
            conn.execute("SELECT * FROM credential_secrets").fetchall(),
            conn.execute("SELECT headers_json, url FROM mcp_servers").fetchall(),
            json.loads(conn.execute(
                "SELECT value_json FROM app_settings WHERE key = ?", (network_settings.SETTINGS_KEY,)
            ).fetchone()[0])["proxy_password"],
        ]


before = saved()
key_exchange.start_key_pair()()  # as at the start of the server
encrypted = "v1.QQ==.QQ==.QQ=="
for action in (
    key_exchange.get_public_key_pem,
    lambda: key_exchange.decrypt_api_key(encrypted),
    lambda: resolve_provider_api_key_or_400(None, encrypted),
    lambda: resolve_provider_api_key_or_400("p1", None),
    lambda: credential_secrets.save_hf_token("hf_new"),
    lambda: credential_secrets.save_hf_token_if_absent("hf_new"),
    lambda: credential_secrets.save_provider_api_key("p2", "sk-new"),
    lambda: mcp_servers_db.create_server("m2", "Two", "https://b.example/mcp", '{"X": "new"}'),
    lambda: mcp_servers_db.update_server("m1", {"url": "https://b.example/mcp"}),
    lambda: mcp_servers_db.update_server("m1", {"headers_json": None}),
    lambda: network_settings.update_network_settings({"proxy_url": "http://me:new@proxy.example:8080"}),
):
    try:
        action()
    except EncryptionUnavailable as error:
        assert "Windows blocked a library" in str(error) and "stay saved" in str(error)
    else:
        raise AssertionError(action)
assert saved() == before

# A saved key that cannot be read now still counts as saved: its connection must not move to another server.
assert credential_secrets.provider_api_key_saved("p1")
assert not credential_secrets.provider_api_key_saved("p2")
assert credential_secrets.get_hf_token_with_presence() == (None, True)
assert credential_secrets.resolve_provider_api_key("p2", None) == ""
assert mcp_servers_db.update_server("m1", {"is_enabled": False})
network_settings.update_network_settings({"proxy_mode": "none"})
assert saved() == before

# A command has an unreadable address now. It still is not for API keys, and "Local" is not listed for them.
from fastapi import FastAPI
from fastapi.testclient import TestClient
from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference import mcp_client, openai_codex_auth
from routes import github_copilot_auth, mcp_servers
from utils.api_errors import install_api_error_handlers

app = FastAPI()
install_api_error_handlers(app)
app.include_router(mcp_servers.router, prefix = "/mcp")
app.dependency_overrides[get_current_subject] = lambda: NAME
app.dependency_overrides[authenticated_via_api_key] = lambda: via_api_key
page = TestClient(app)
via_api_key = True
assert [row["id"] for row in page.get("/mcp/").json()] == ["m1"]
assert page.put("/mcp/local", json = {"is_enabled": True}).status_code == 403
assert page.delete("/mcp/local").status_code == 403
via_api_key = False
assert page.put("/mcp/m1", json = {"display_name": "New name"}).status_code == 200
for change in ({"url": "https://b.example/mcp"}, {"headers": {}}):
    answer = page.put("/mcp/m1", json = change)
    assert answer.status_code == 503 and "stay saved" in answer.json()["detail"], answer.text

# Saved sign-ins are never used as if there were none, and never removed.
for use, error in (
    (github_copilot_auth.resolve_access("copilot", None, allow_saved_key = True), EncryptionUnavailable),
    (openai_codex_auth.resolve_access("chatgpt"), openai_codex_auth.CodexAuthError),
):
    try:
        asyncio.run(use)
    except error as raised:
        assert "stay saved" in str(raised)
    else:
        raise AssertionError(error)
assert saved() == before

# Read while refused, used after Windows accepted the file: still no request without the token.
stale = mcp_servers_db.get_server("m1")
stale_network = network_settings._load()

# Windows is not asked again for every request.
count = len(tries)
credential_secrets.get_hf_token(), credential_secrets.get_provider_api_key("p1")
assert len(tries) == count

# Once Windows accepts the file, everything is there, without a restart.
refused = ""
encryption_support._refused = encryption_support._refused[0], 0.0
assert "BEGIN PUBLIC KEY" in key_exchange.get_public_key_pem()
assert credential_secrets.get_hf_token() == "hf_saved"
assert credential_secrets.resolve_provider_api_key("p1", None) == "sk-saved"
assert mcp_servers_db.get_server("m1")["headers_json"] == '{"Authorization": "Bearer saved"}'
assert network_settings._load().proxy_password == "secret"
network_settings._save(stale_network)
assert network_settings._load().proxy_password == "secret"
for use in (mcp_client.connection_headers, mcp_servers_db.require_readable):
    try:
        use(stale)
    except EncryptionUnavailable:
        pass
    else:
        raise AssertionError(use)
fresh = mcp_servers_db.get_server("m1")
assert mcp_client.connection_headers(fresh) == {"Authorization": "Bearer saved"}
assert mcp_servers_db.get_server("local")["url"] == "stdio:python server.py"
assert mcp_servers_db.update_server("m1", {"headers_json": None})
print(json.dumps({"ok": True}))
"""


def _run(code: str, home: Path) -> dict:
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd = BACKEND,
        env = {
            **os.environ,
            "UNSLOTH_STUDIO_HOME": str(home),
            "PYTHONPATH": os.pathsep.join([str(BACKEND), str(BACKEND.parents[1])]),
        },
        capture_output = True,
        text = True,
        timeout = 240,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("library", ["_cffi_backend", "cryptography"])
def test_sign_in_works_and_saved_keys_wait_untouched(library, tmp_path):
    token = _run(SAVE, tmp_path)["token"]
    code = f"TOKEN = {token!r}\n" + REFUSE.format(name = library) + REFUSED
    assert _run(code, tmp_path) == {"ok": True}


def _expires_between_two_questions(monkeypatch):
    """Windows accepts the file right after the first question."""
    from storage import credential_secrets
    from utils.encryption_support import EncryptionUnavailable

    asked = []
    cipher = credential_secrets._cipher

    def once_refused():
        asked.append(1)
        if len(asked) == 1:
            raise EncryptionUnavailable("Windows blocked a library")
        return cipher()

    monkeypatch.setattr(credential_secrets, "_cipher", once_refused)
    return credential_secrets, EncryptionUnavailable


def test_a_key_that_comes_back_in_between_is_not_taken_for_none(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    from storage import credential_secrets

    credential_secrets.save_provider_api_key("p1", "sk-saved")
    with monkeypatch.context() as patch:
        secrets, unavailable = _expires_between_two_questions(patch)
        with pytest.raises(unavailable):
            secrets.resolve_provider_api_key("p1", None)
    with monkeypatch.context() as patch:
        secrets, _ = _expires_between_two_questions(patch)
        assert secrets.provider_api_key_saved("p1")


def test_a_connection_without_a_key_reads_the_database_once(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    from storage import credential_secrets

    reads = []
    connect = credential_secrets.get_connection
    monkeypatch.setattr(credential_secrets, "get_connection", lambda: reads.append(1) or connect())
    assert credential_secrets.resolve_provider_api_key("no-key", None) == ""
    assert len(reads) == 1


def test_the_proxy_password_is_used_once_it_can_be_read(monkeypatch):
    from utils import encryption_support, network_settings

    applied = []
    monkeypatch.setattr(network_settings, "apply_again", lambda: applied.append(1))
    monkeypatch.setattr(encryption_support, "_refused", None)
    encryption_support.require_encryption()
    assert not applied
    monkeypatch.setattr(encryption_support, "_refused", ("blocked", 0.0))
    encryption_support.require_encryption()
    encryption_support.require_encryption()
    assert applied == [1]


def test_a_pyjwt_that_is_missing_is_not_hidden(monkeypatch):
    from utils.encryption_support import import_jwt

    monkeypatch.setitem(sys.modules, "jwt", None)
    with pytest.raises(ModuleNotFoundError):
        import_jwt()
    assert sys.modules.get("cryptography", True) is not None


def _refusal(name = "_cffi_backend"):
    return ImportError(
        f"DLL load failed while importing {name}: An Application Control policy has blocked this file.",
        name = name,
    )


def test_the_page_gets_the_reason():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from utils.api_errors import install_api_error_handlers
    from utils.encryption_support import EncryptionUnavailable

    app = FastAPI()
    install_api_error_handlers(app)

    @app.get("/api/key")
    @app.get("/v1/key")
    def key():
        raise EncryptionUnavailable("Windows blocked a library")

    client = TestClient(app)
    answer = client.get("/api/key")
    assert (answer.status_code, answer.json()) == (503, {"detail": "Windows blocked a library"})
    answer = client.get("/v1/key")
    assert answer.status_code == 503
    assert answer.json()["error"]["message"] == "Windows blocked a library"


def test_a_refused_mcp_app_does_not_stop_the_start_and_works_later():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from utils.lazy_asgi_app import LazyLifespanApp

    errors = [_refusal(), _refusal()]

    def build():
        if errors:
            raise errors.pop()
        inner = FastAPI()
        inner.get("/")(lambda: "works")
        return inner

    lazy = LazyLifespanApp(build, wanted_at_startup = lambda: True)
    app = FastAPI(lifespan = lazy.lifespan)
    app.mount("/mcp", lazy)
    with TestClient(app) as client:
        answer = client.get("/mcp/")
        assert answer.status_code == 503 and "_cffi_backend" in answer.json()["detail"]
        assert client.get("/mcp/").json() == "works"


def test_any_other_error_of_the_mcp_app_still_stops_the_start():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from utils.lazy_asgi_app import LazyLifespanApp

    def build():
        raise ImportError("cannot import name 'x'")

    lazy = LazyLifespanApp(build, wanted_at_startup = lambda: True)
    with pytest.raises(ImportError):
        with TestClient(FastAPI(lifespan = lazy.lifespan)):
            pass


def test_an_mcp_server_test_names_the_library():
    from core.inference.mcp_client import connection_error_detail
    for address in ("https://a.example/mcp", "stdio:python server.py"):
        assert "Windows blocked a library (_cffi_backend)" in connection_error_detail(
            _refusal(), address
        )


def test_a_server_that_cannot_start_says_what_to_do(capsys):
    import run

    @run._drops_its_marker_on_failure
    def start(error):
        raise error

    with pytest.raises(ImportError):
        start(_refusal("pydantic_core._pydantic_core"))
    said = capsys.readouterr().err
    assert "Unsloth Studio is not available: Windows blocked a library (pydantic_core." in said
    assert "try again in a few minutes" in said and "still works" not in said
    with pytest.raises(ValueError):
        start(ValueError("x"))
    assert capsys.readouterr().err == ""
