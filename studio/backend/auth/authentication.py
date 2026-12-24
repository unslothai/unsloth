# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Tuple

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.security.utils import get_authorization_scheme_param
import jwt
from starlette.concurrency import run_in_threadpool

from utils.account_context import OWNER, AccountContext, as_api_caller, bind_account

from .storage import (
    get_account,
    get_user_record,
    API_KEY_PREFIX,
    DEFAULT_ADMIN_USERNAME,
    DESKTOP_SESSION_ID,
    credential_generation,
    get_jwt_secret,
    get_user_and_secret,
    load_jwt_secret,
    save_refresh_token,
    API_KEY_ACCESS_INFERENCE,
    CLAUDE_DESKTOP_API_KEY_PURPOSE,
    STUDIO_CHAT_TOOLS_KEY_NAME,
    validate_api_key_account,
    validate_api_key_with_credential,
    verify_refresh_token,
)

ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60
REFRESH_TOKEN_EXPIRE_DAYS = 7

# internal schemes, never sent by a client: no token at all, and a token to ignore if unusable
KEYLESS_SCHEME = "Keyless"
KEYLESS_FALLBACK_SCHEME = "KeylessBearer"
_KEYLESS_CREDENTIALS = HTTPAuthorizationCredentials(
    scheme = KEYLESS_SCHEME,
    credentials = "",
)


class _RoutedCredentials(HTTPAuthorizationCredentials):
    """A bearer with the (method, path, root_path) it was sent to; credentials built anywhere else
    carry no route, so an inference only key is refused there."""

    route: Optional[Tuple[str, str, str]] = None


INFERENCE_ONLY_KEY_DETAIL = (
    "This API key is inference only: it can chat with and list the loaded models, but cannot "
    "load, unload or download models or change settings. Use a full access key from "
    "Settings > API for this."
)


def _inference_key_may_call(credentials: HTTPAuthorizationCredentials) -> bool:
    from utils.keyless_api_access import KEYLESS_SCOPE_INFERENCE, scope_covers
    route = getattr(credentials, "route", None)
    return route is not None and scope_covers(KEYLESS_SCOPE_INFERENCE, *route)


def is_keyless(credentials: Optional[HTTPAuthorizationCredentials]) -> bool:
    """True when the keyless API access setting had a hand in admitting this caller."""
    return credentials is not None and credentials.scheme in (
        KEYLESS_SCHEME,
        KEYLESS_FALLBACK_SCHEME,
    )


def _names_a_session(token: str) -> bool:
    """Subject is checked in storage (claim unverified). Expired session must not fall to keyless admin."""
    subject = _decode_subject_without_verification(token)
    return subject is not None and get_user_and_secret(subject) is not None


def bearer_names_a_session(token: str) -> bool:
    """Public form of the session check, for callers that only have the raw token."""
    return _names_a_session(token)


def bearer_is_valid_api_key(token: str) -> bool:
    """Callers must not treat an sk-unsloth key as a keyless stand-in; touch=False defers last_used_at."""
    return (
        token.startswith(API_KEY_PREFIX)
        and validate_api_key_with_credential(token, touch = False) is not None
    )


def admitted_without_credential(credentials: Optional[HTTPAuthorizationCredentials]) -> bool:
    """Keyless setting alone let this caller in; routes that outlive the setting need this stricter form."""
    if credentials is None:
        return False
    if credentials.scheme == KEYLESS_SCHEME:
        return True
    return credentials.scheme == KEYLESS_FALLBACK_SCHEME


def _request_would_use_keyless(request: Any) -> bool:
    """Classify a request before the security dependency has recorded its result."""
    from utils.keyless_api_access import (
        APPROVED_DUMMY_BEARERS,
        is_empty_bearer,
        keyless_request_allowed,
    )

    if not keyless_request_allowed(request):
        return False
    try:
        raw_headers = getattr(request, "scope", {}).get("headers") or ()
        values = [
            bytes(value).decode("latin-1")
            for name, value in raw_headers
            if bytes(name).lower() == b"authorization"
        ]
    except Exception:
        return False
    if not values:
        return True
    if len(values) != 1:
        return False
    if is_empty_bearer(values[0]):
        return True
    scheme, token = get_authorization_scheme_param(values[0])
    return scheme.lower() == "bearer" and token in APPROVED_DUMMY_BEARERS


def request_admitted_without_credential(request: Request) -> bool:
    """``admitted_without_credential`` for a caller that holds only the request. Costs a key
    validation, so ask it late: past the cheap disqualifiers, next to the effect being guarded."""
    from utils.keyless_api_access import request_was_admitted_keyless

    recorded = request_was_admitted_keyless(request)
    return _request_would_use_keyless(request) if recorded is None else recorded


def admitted_without_session(request: Any) -> bool:
    """True when keyless API access admits this request with no sign-in; shared by auth and routes."""
    from utils.keyless_api_access import request_was_admitted_keyless

    recorded = request_was_admitted_keyless(request)
    return _request_would_use_keyless(request) if recorded is None else recorded


class _BearerOrKeyless(HTTPBearer):
    """Read ``Authorization: Bearer <token>``, admitting a caller without one. When the setting is off this
    behaves exactly like ``HTTPBearer``, errors included.
    """

    async def __call__(self, request: Request) -> Optional[HTTPAuthorizationCredentials]:
        from utils.keyless_api_access import (
            APPROVED_DUMMY_BEARERS,
            is_empty_bearer,
            keyless_request_allowed,
            mark_keyless_admission,
            request_was_admitted_keyless,
        )

        raw_headers = getattr(request, "scope", {}).get("headers") or ()
        authorization = [
            bytes(value).decode("latin-1")
            for name, value in raw_headers
            if bytes(name).lower() == b"authorization"
        ]
        if len(authorization) > 1:
            mark_keyless_admission(request, False)
            raise HTTPException(
                status_code = status.HTTP_403_FORBIDDEN,
                detail = "Invalid authentication credentials",
            )
        header = authorization[0] if authorization else ""
        scheme, token = get_authorization_scheme_param(header)
        usable_bearer = bool(scheme.lower() == "bearer" and token)
        recorded = request_was_admitted_keyless(request)
        eligible = (
            await run_in_threadpool(keyless_request_allowed, request)
            if recorded is None
            else recorded
        )
        if (not authorization or is_empty_bearer(header)) and eligible:
            mark_keyless_admission(request, True)
            return _KEYLESS_CREDENTIALS
        dummy = eligible and usable_bearer and token in APPROVED_DUMMY_BEARERS
        mark_keyless_admission(request, dummy)
        if dummy:
            return HTTPAuthorizationCredentials(
                scheme = KEYLESS_FALLBACK_SCHEME,
                credentials = token,
            )
        if usable_bearer:
            asgi = getattr(request, "scope", {})
            return _RoutedCredentials(
                scheme = scheme,
                credentials = token,
                route = (asgi.get("method", ""), asgi.get("path", ""), asgi.get("root_path", "")),
            )
        return await super().__call__(request)


# scheme_name pinned so the OpenAPI securitySchemes entry keeps its published name
security = _BearerOrKeyless(scheme_name = "HTTPBearer")


def _bind_owner(*, via_api_key: bool = False) -> None:
    bind_account(as_api_caller(OWNER) if via_api_key else OWNER)


def _get_secret_for_subject(subject: str) -> str:
    secret = get_jwt_secret(subject)
    if secret is None:
        raise HTTPException(
            status_code = status.HTTP_401_UNAUTHORIZED,
            detail = "Invalid or expired token",
        )
    return secret


def _decode_claims_without_verification(token: str) -> dict:
    try:
        payload = jwt.decode(
            token,
            options = {"verify_signature": False, "verify_exp": False},
        )
    except jwt.InvalidTokenError:
        return {}
    return payload


def _decode_subject_without_verification(token: str) -> Optional[str]:
    subject = _decode_claims_without_verification(token).get("sub")
    return subject if isinstance(subject, str) else None


def _session_claim(claims: dict) -> Optional[str]:
    session_id = claims.get("sid")
    return session_id if isinstance(session_id, str) else None


async def current_session_id(request: Request) -> Optional[str]:
    """Only for routes that also authenticate the caller: the claim is not verified here."""
    _scheme, token = get_authorization_scheme_param(request.headers.get("authorization"))
    claims = _decode_claims_without_verification(token)
    if claims.get("desktop") is True:
        return DESKTOP_SESSION_ID
    return _session_claim(claims)


def create_access_token(
    subject: str,
    expires_delta: Optional[timedelta] = None,
    *,
    desktop: bool = False,
    secret: Optional[str] = None,
    session_id: Optional[str] = None,
) -> str:
    """Signed JWT for a subject; pass the verified secret so a mid-request rotation cannot sign it."""
    to_encode = {"sub": subject}
    if desktop:
        to_encode["desktop"] = True
    elif session_id is not None:
        to_encode["sid"] = session_id
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes = ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    to_encode.update({"exp": expire})
    return jwt.encode(
        to_encode,
        secret if secret is not None else _get_secret_for_subject(subject),
        algorithm = ALGORITHM,
    )


def is_desktop_access_token(token: str) -> bool:
    """Return true only for a valid desktop-issued JWT access token."""
    if token.startswith(API_KEY_PREFIX):
        return False

    subject = _decode_subject_without_verification(token)
    if subject is None:
        return False

    record = get_user_and_secret(subject)
    if record is None:
        return False

    _salt, _pwd_hash, jwt_secret, _must_change_password = record
    try:
        payload = jwt.decode(token, jwt_secret, algorithms = [ALGORITHM])
    except jwt.InvalidTokenError:
        return False

    if payload.get("sub") != subject or payload.get("desktop") is not True:
        return False
    account = get_account(subject)
    return account is not None and account.is_owner


def new_refresh_token_value() -> Tuple[str, str]:
    """A fresh opaque refresh token and its ISO expiry, not yet stored."""
    token = secrets.token_urlsafe(48)
    expires_at = datetime.now(timezone.utc) + timedelta(days = REFRESH_TOKEN_EXPIRE_DAYS)
    return token, expires_at.isoformat()


def create_refresh_token(
    subject: str,
    *,
    desktop: bool = False,
    secret: Optional[str] = None,
    session_id: Optional[str] = None,
    browser: Optional[str] = None,
    system: Optional[str] = None,
) -> str:
    """Refresh token stamped with the verified credential version, so a rotation invalidates it."""
    token, expires_at = new_refresh_token_value()
    save_refresh_token(
        token,
        subject,
        expires_at,
        is_desktop = desktop,
        secret_gen = credential_generation(secret) if secret is not None else None,
        session_id = session_id,
        browser = browser,
        system = system,
    )
    return token


def refresh_access_token(refresh_token: str) -> Tuple[Optional[str], Optional[str], bool]:
    """Issues a new access token; the refresh token is not consumed and stays valid until expiry."""
    verified = verify_refresh_token(refresh_token)
    if verified is None:
        return None, None, False
    username, is_desktop = verified
    return (
        create_access_token(subject = username, desktop = is_desktop),
        username,
        is_desktop,
    )


def reload_secret() -> None:
    """Legacy compat: reloads the signing secret, which now always comes from SQLite."""
    load_jwt_secret()


async def get_current_subject(credentials: HTTPAuthorizationCredentials = Depends(security)) -> str:
    """Validate JWT and require the password-change flow to be completed."""
    subject, _generation = await _get_current_credential(
        credentials,
        allow_password_change = False,
    )
    return subject


async def get_current_credential(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> Tuple[str, Optional[str]]:
    """As get_current_subject, but also returns the credential generation, for routes that persist a
    new credential and must not do so on behalf of one a concurrent reset has revoked."""
    return await _get_current_credential(
        credentials,
        allow_password_change = False,
    )


async def authenticated_via_api_key(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> bool:
    """True for sk-unsloth keys and keyless callers, so every API-key guard also covers keyless access."""
    if is_keyless(credentials):
        return True
    return bool(credentials and credentials.credentials.startswith(API_KEY_PREFIX))


async def credentials_for_token(
    request: Any, token: Optional[str]
) -> Optional[HTTPAuthorizationCredentials]:
    """Keyless applies to ?token= bearers the route reads; None means no credential, no keyless stand-in."""
    from utils.keyless_api_access import APPROVED_DUMMY_BEARERS, keyless_request_allowed

    if token is not None and not token.strip():
        token = None
    # Settings/listener reads hit SQLite and DNS, so keep them off the event loop.
    if token and token not in APPROVED_DUMMY_BEARERS:
        return HTTPAuthorizationCredentials(scheme = "Bearer", credentials = token)
    eligible = await run_in_threadpool(keyless_request_allowed, request)
    keyless = eligible and (token is None or token in APPROVED_DUMMY_BEARERS)
    if token:
        return HTTPAuthorizationCredentials(
            scheme = KEYLESS_FALLBACK_SCHEME if keyless else "Bearer",
            credentials = token,
        )
    return _KEYLESS_CREDENTIALS if keyless else None


async def subject_for_header_or_query_token(request: Any, token: Optional[str]) -> str:
    """The subject of the bearer in ``Authorization``, or failing that in a ``?token=`` the route
    read for itself. An ``<img src>`` and the native save command fetch without a header."""
    header = request.headers.get("authorization") or ""
    header_token = header[7:] if header.lower().startswith("bearer ") else ""
    # A blank header is the absent header, so the `?token=` such a caller sends is still owed.
    credentials = await credentials_for_token(request, header_token.strip() or token or None)
    if credentials is None:
        raise HTTPException(
            status_code = status.HTTP_401_UNAUTHORIZED,
            detail = "Missing authentication token",
        )
    return await get_current_subject(credentials)


async def authenticated_without_credential(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> bool:
    """Dependency form of ``admitted_without_credential``."""
    return admitted_without_credential(credentials)


def require_ui_session_for_local_commands(via_api_key: bool) -> None:
    """stdio MCP runs a command on the host outside the sandbox, so only a UI session may define one."""
    if via_api_key:
        raise HTTPException(
            status_code = status.HTTP_403_FORBIDDEN,
            detail = "Local (stdio) MCP servers can only be configured from the Unsloth UI, "
            "not with an API key. Use an http:// or https:// MCP server instead.",
        )


async def allow_ambient_hf_token(via_api_key: bool = Depends(authenticated_via_api_key)) -> bool:
    """API keys get no ambient HF_TOKEN fallback, so they must send their own in X-Unsloth-HF-Token."""
    return not via_api_key


async def authenticated_via_desktop_jwt(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> bool:
    """True for the local desktop app, which uses a local secret rather than the account password."""
    return await run_in_threadpool(is_desktop_access_token, credentials.credentials)


async def get_current_subject_allow_password_change(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> str:
    """Validate JWT but allow access to the password-change endpoint."""
    subject, _generation = await _get_current_credential(
        credentials,
        allow_password_change = True,
    )
    return subject


# The literal the examples ship with; pasted unedited more often than a revoked key.
API_KEY_PLACEHOLDER = f"{API_KEY_PREFIX}YOUR_KEY"


def _invalid_api_key_detail(token: str) -> str:
    """Only the placeholder key gets a specific message, so no real key's existence leaks."""
    if token == API_KEY_PLACEHOLDER:
        return (
            "This is the placeholder key from the example. Create an API key in "
            f"Unsloth Studio under Settings > API and use it in place of {API_KEY_PLACEHOLDER}."
        )
    return "Invalid or expired API key"


def _admin_credential() -> Tuple[str, Optional[str]]:
    """Resolve the local admin for a keyless caller, without the UI password gate."""
    record = get_user_and_secret(DEFAULT_ADMIN_USERNAME)
    if record is None:
        raise HTTPException(
            status_code = status.HTTP_401_UNAUTHORIZED,
            detail = "Invalid or expired token",
        )
    _salt, _pwd_hash, jwt_secret, _must_change_password = record
    return DEFAULT_ADMIN_USERNAME, credential_generation(jwt_secret)


async def _get_current_credential(
    credentials: HTTPAuthorizationCredentials, *, allow_password_change: bool
) -> Tuple[str, Optional[str]]:
    """Routes that persist credentials must bind to this generation, or a reset mid-request blesses them."""
    if credentials.scheme == KEYLESS_SCHEME:
        _bind_owner(via_api_key = True)
        return await run_in_threadpool(_admin_credential)

    if credentials.scheme == KEYLESS_FALLBACK_SCHEME:
        from utils.keyless_api_access import APPROVED_DUMMY_BEARERS

        if credentials.credentials not in APPROVED_DUMMY_BEARERS:
            raise HTTPException(
                status_code = status.HTTP_401_UNAUTHORIZED,
                detail = "Invalid authentication credentials",
            )
        _bind_owner(via_api_key = True)
        return await run_in_threadpool(_admin_credential)

    token = credentials.credentials

    if token.startswith(API_KEY_PREFIX):
        from core.inference.load_policy import policy_for_credential

        verified = await run_in_threadpool(validate_api_key_account, token)
        if verified is None:
            raise HTTPException(
                status_code = status.HTTP_401_UNAUTHORIZED,
                detail = _invalid_api_key_detail(token),
            )
        record, secret = verified
        if record.get("key_access") == API_KEY_ACCESS_INFERENCE and not _inference_key_may_call(
            credentials
        ):
            raise HTTPException(
                status_code = status.HTTP_403_FORBIDDEN, detail = INFERENCE_ONLY_KEY_DETAIL
            )
        if record.get("key_access") == API_KEY_ACCESS_INFERENCE:
            # Server-side tools (python, terminal, skill and memory writes) act on this host, as for keyless access.
            from state.tool_policy import force_disable_tools_for_request
            force_disable_tools_for_request(
                keep_web_search = record.get("key_purpose") == CLAUDE_DESKTOP_API_KEY_PURPOSE
            )
        generation = credential_generation(secret)
        # A second lookup by username would bind whoever owns that name after a delete and re-create.
        bind_account(
            AccountContext(
                record["account_id"],
                record["username"],
                record["role"],
                credential_gen = generation,
                via_api_key = True,
                load_policy = policy_for_credential(
                    internal = bool(record.get("key_internal")),
                    key_name = record.get("key_name"),
                    access = record.get("key_access"),
                ).value,
                ui_chat = bool(record.get("key_internal"))
                and record.get("key_name") == STUDIO_CHAT_TOOLS_KEY_NAME,
                key_id = record.get("key_id"),
                model_switch = bool(record.get("key_model_switch")),
            )
        )
        return record["username"], generation

    claims = _decode_claims_without_verification(token)
    subject = claims.get("sub")
    if not isinstance(subject, str):
        raise HTTPException(
            status_code = status.HTTP_401_UNAUTHORIZED,
            detail = "Invalid token payload",
        )

    record = await run_in_threadpool(get_user_record, subject, _session_claim(claims))
    if record is None or not record.get("is_active", 1) or record.get("session_revoked"):
        raise HTTPException(
            status_code = status.HTTP_401_UNAUTHORIZED,
            detail = "Invalid or expired token",
        )

    jwt_secret = record["jwt_secret"]
    must_change_password = bool(record["must_change_password"])
    try:
        payload = jwt.decode(token, jwt_secret, algorithms = [ALGORITHM])
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code = status.HTTP_401_UNAUTHORIZED,
            detail = "Invalid or expired token",
        )
    if payload.get("sub") != subject:
        raise HTTPException(
            status_code = status.HTTP_401_UNAUTHORIZED,
            detail = "Invalid token payload",
        )
    bind_account(
        AccountContext(
            record["account_id"],
            record["username"],
            record["role"],
            credential_gen = credential_generation(jwt_secret),
        )
    )
    # A managed token carrying the desktop marker gets no owner password-change bypass.
    is_desktop = payload.get("desktop") is True and record.get("role") == "owner"
    if must_change_password and not allow_password_change and not is_desktop:
        raise HTTPException(
            status_code = status.HTTP_403_FORBIDDEN,
            detail = "Password change required",
        )
    return subject, credential_generation(jwt_secret)
