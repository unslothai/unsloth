# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Re-wrap /v1/* errors in OpenAI or Anthropic envelopes; other paths keep FastAPI's detail shape"""

import logging
import math
import re
import sqlite3
from itertools import islice

from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response
from fastapi.exceptions import RequestValidationError
from fastapi.utils import is_body_allowed_for_status_code
from starlette.exceptions import HTTPException as StarletteHTTPException

from loggers.job_errors import log_job_error
from storage.db_repair import DAMAGED_DETAIL, is_corruption_error, request_check_everywhere

logger = logging.getLogger(__name__)

# Use matched route templates so filenames and dataset names never become operation labels.
_TRAINING_ACTIONS = {
    ("POST", "/start"): "training start",
    ("POST", "/stop"): "training stop",
    ("POST", "/token-preview"): "training token preview",
    ("POST", "/parallel/plan"): "training parallel plan",
    ("POST", "/diffusion/start"): "diffusion training start",
    ("POST", "/diffusion/stop"): "diffusion training stop",
    ("POST", "/diffusion/dataset"): "diffusion dataset upload",
    ("POST", "/diffusion/dataset/import-example"): "diffusion dataset import",
    ("PUT", "/diffusion/dataset/{name}/caption/{filename}"): "diffusion caption update",
    ("DELETE", "/diffusion/dataset/{name}/image/{filename}"): "diffusion dataset image deletion",
}


def _training_action(request):
    scope = request.scope
    path = scope["path"]
    root = scope.get("root_path", "").rstrip("/")
    if root and path.startswith(root + "/"):
        path = path[len(root) :]

    prefix = "/api/train"
    route = scope.get("route")
    if route is None or not path.startswith(prefix + "/"):
        return None
    # The template may be relative (new FastAPI) or prefixed; a nested /api/train/other/start must not match.
    template = route.path
    prefixed = template.startswith(prefix + "/")
    if not route.path_regex.fullmatch(path if prefixed else path[len(prefix) :]):
        return None
    return _TRAINING_ACTIONS.get((request.method, template.removeprefix(prefix)))


OPENAI_TYPE_BY_STATUS = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    409: "conflict_error",
    413: "invalid_request_error",
    422: "invalid_request_error",
    429: "rate_limit_error",
    500: "api_error",
    502: "api_error",
    503: "api_error",
}

ANTHROPIC_TYPE_BY_STATUS = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    409: "conflict_error",
    413: "request_too_large",
    422: "invalid_request_error",
    429: "rate_limit_error",
    500: "api_error",
    502: "api_error",
    503: "api_error",
    529: "overloaded_error",
}


# Failure code as ``code k=v ...``, sent in a header; the body and detail text stay unchanged.
PROBLEM_HEADER = "X-Unsloth-Problem"
_PROBLEM_TOKEN = re.compile(r"^[A-Za-z0-9_.:/-]{1,200}$")


def problem_headers(code: str, **fields) -> dict:
    """``{PROBLEM_HEADER: "code k=v"}``; a field that is unset or not a plain token is left out."""
    pairs = [
        f"{key}={value}"
        for key, value in fields.items()
        if value is not None and _PROBLEM_TOKEN.match(str(value))
    ]
    return {PROBLEM_HEADER: " ".join([code, *pairs])}


def openai_error_body(
    message,
    *,
    status = 400,
    err_type = None,
    code = None,
    param = None,
) -> dict:
    """Build an OpenAI-style error envelope, ``{"error": {"message", "type", "param", "code"}}``. ``param`` and ``code`` are always present (value may be ``None``); ``err_type`` defaults to :data:`OPENAI_TYPE_BY_STATUS` for ``status`` (``"api_error"`` fallback)."""
    return {
        "error": {
            "message": str(message),
            "type": err_type or OPENAI_TYPE_BY_STATUS.get(status, "api_error"),
            "param": param,
            "code": code,
        }
    }


def anthropic_error_body(
    message,
    *,
    status = 400,
    err_type = None,
) -> dict:
    """Build an Anthropic-style error envelope, ``{"type": "error", "request_id": None, "error": {"type", "message"}}``. ``request_id`` is a required nullable field of the spec's ErrorResponse and Unsloth has no request-id system, so it is null; ``err_type`` defaults to :data:`ANTHROPIC_TYPE_BY_STATUS` for ``status`` (``"api_error"`` fallback)."""
    return {
        "type": "error",
        "request_id": None,
        "error": {
            "type": err_type or ANTHROPIC_TYPE_BY_STATUS.get(status, "api_error"),
            "message": str(message),
        },
    }


def is_anthropic_path(path: str) -> bool:
    return path.startswith("/v1/messages")


# Jev-compatible, not OpenAI: its clients expect FastAPI's own 422 and {"detail": ...} bodies.
_NATIVE_ERROR_PATHS = frozenset({"/v1/systemone"})


def wants_api_error_envelope(path: str) -> bool:
    if path in _NATIVE_ERROR_PATHS:
        return False
    return path.startswith("/v1/") or (path.startswith("/p/") and "/v1/" in path)


def error_body_for_path(
    path,
    message,
    *,
    status,
    err_type = None,
    code = None,
    param = None,
) -> dict:
    """Dispatch to the correct envelope builder based on ``path``: Anthropic surface paths use :func:`anthropic_error_body` (``code`` and ``param`` are not part of that envelope and are ignored), all other ``/v1/*`` paths use :func:`openai_error_body`."""
    if is_anthropic_path(path):
        return anthropic_error_body(message, status = status, err_type = err_type)
    return openai_error_body(message, status = status, err_type = err_type, code = code, param = param)


def _summarize_validation_errors(errors) -> tuple:
    """Derive a readable one-line message and optional body param from ``exc.errors()``, returning ``(summary, param)``: a string like ``"messages: Field required"`` and the offending body field name when one can be extracted (the OpenAI envelope ``param``), else ``None``. Malformed-JSON bodies arrive as ``type == "json_invalid"`` and get a dedicated message."""
    if not errors:
        return "Invalid request", None

    first = errors[0]
    if first.get("type") == "json_invalid":
        return "Invalid JSON in request body", None

    loc = first.get("loc", ()) or ()
    msg = first.get("msg", "Invalid request")

    param = None
    loc_parts = [p for p in loc if p not in ("body",)]
    if loc and loc[0] == "body" and loc_parts:
        for part in loc_parts:
            if isinstance(part, str):
                param = part
                break

    label = ".".join(str(p) for p in loc_parts) if loc_parts else ".".join(str(p) for p in loc)
    summary = f"{label}: {msg}" if label else str(msg)
    return summary, param


# jsonable_encoder renders the offending "input" with o.decode(), which raises on binary and turned a 422 into a 500 whose traceback embedded the payload: one 531 KB upload logged 2.2 MB.
_MAX_ECHOED_INPUT_CHARS = 200
# A huge container of small values is as unbounded as one huge string (an array of 200k ints would have every element copied into the 422 body), so keep only enough to identify it.
_MAX_ECHOED_ITEMS = 20
_MAX_ECHOED_DEPTH = 4


def _truncate_text(value: str) -> str:
    if len(value) > _MAX_ECHOED_INPUT_CHARS:
        value = value[:_MAX_ECHOED_INPUT_CHARS] + f"... (truncated, {len(value)} chars)"
    # A JSON body may legally contain a lone surrogate, which survives parsing but cannot be UTF-8 encoded; Starlette's JSONResponse encodes with ensure_ascii = False, so echoing one turns the 422 back into a 500.
    if _LONE_SURROGATE_RE.search(value):
        value = _LONE_SURROGATE_RE.sub(lambda m: f"\\u{ord(m.group()):04x}", value)
    return value


# Digits, not characters: str() on a very large int raises above sys.get_int_max_str_digits(), and json.dumps would emit every digit otherwise.
_MAX_ECHOED_INT_DIGITS = 100
_LONE_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _summarize_int(value: int) -> object:
    if -(10**_MAX_ECHOED_INT_DIGITS) < value < 10**_MAX_ECHOED_INT_DIGITS:
        return value
    # bit_length, not str(): str() is what raises above the digit limit.
    return f"<integer with about {value.bit_length() * 3 // 10} digits>"


def _summarize_error_input(value, depth: int = 0):
    """Return a JSON-safe, size-bounded stand-in for an error's ``input`` value."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{len(bytes(value))} bytes of binary data>"
    if isinstance(value, str):
        return _truncate_text(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return _summarize_int(value)
    if isinstance(value, float) and not math.isfinite(value):
        # NaN and Infinity survive jsonable_encoder but Starlette's JSONResponse dumps with allow_nan = False, so echoing one turns the 422 into a 500.
        return repr(value)
    if isinstance(value, dict):
        if depth >= _MAX_ECHOED_DEPTH:
            return f"<dict with {len(value)} keys>"
        # islice, not a slice of items(): a 10 MB object should not be materialized into a list just to keep the first 20 entries. A key can be arbitrarily long too, so it gets the same budget as a value.
        out = {
            _truncate_text(k) if isinstance(k, str) else k: _summarize_error_input(v, depth + 1)
            for k, v in islice(value.items(), _MAX_ECHOED_ITEMS)
        }
        if len(value) > _MAX_ECHOED_ITEMS:
            out["..."] = f"({len(value) - _MAX_ECHOED_ITEMS} more keys)"
        return out
    if isinstance(value, (list, tuple)):
        if depth >= _MAX_ECHOED_DEPTH:
            return f"<sequence of {len(value)} items>"
        out = [_summarize_error_input(v, depth + 1) for v in islice(value, _MAX_ECHOED_ITEMS)]
        if len(value) > _MAX_ECHOED_ITEMS:
            out.append(f"... ({len(value) - _MAX_ECHOED_ITEMS} more items)")
        return out
    return value


# One error dictionary per rejected array element is normal for a route that validates each item, so the count itself is unbounded even when every entry is tiny.
_MAX_ECHOED_ERRORS = 20


def safe_validation_errors(errors) -> list:
    """FastAPI's ``exc.errors()`` with every ``input`` made JSON-encodable."""
    safe = []
    total = len(errors) if hasattr(errors, "__len__") else None
    for err in islice(errors, _MAX_ECHOED_ERRORS):
        if not isinstance(err, dict):
            safe.append(err)
            continue
        cleaned = dict(err)
        # A typed mapping puts the offending key straight into loc (CreateResearchRun has budgets: dict[str, int]), so loc is user-controlled and unbounded too.
        loc = cleaned.get("loc")
        if isinstance(loc, (list, tuple)):
            cleaned["loc"] = [
                _truncate_text(part) if isinstance(part, str) else part
                for part in islice(loc, _MAX_ECHOED_ITEMS)
            ]
        if "input" in cleaned:
            cleaned["input"] = _summarize_error_input(cleaned["input"])
        # A validator that quotes the submitted value reaches "msg" too (models/training.py's _parse_lr raises f"... (got {v!r})"), so a megabyte-long learning_rate would come back in full even with "input" summarized.
        if isinstance(cleaned.get("msg"), str):
            cleaned["msg"] = _truncate_text(cleaned["msg"])
        # ctx can carry the triggering exception object, which is not JSON either, and whose str() quotes the same value.
        ctx = cleaned.get("ctx")
        if isinstance(ctx, dict):
            cleaned["ctx"] = {
                k: (v if isinstance(v, (int, float, bool, type(None))) else _truncate_text(str(v)))
                for k, v in ctx.items()
            }
        safe.append(cleaned)
    if total is not None and total > _MAX_ECHOED_ERRORS:
        safe.append(
            {
                "type": "too_many_errors",
                "loc": [],
                "msg": f"... ({total - _MAX_ECHOED_ERRORS} more validation errors omitted)",
            }
        )
    return safe


def install_api_error_handlers(app) -> None:
    """Register validation + HTTPException handlers that emit ``/v1/*`` envelopes. Both are global but only transform the OpenAI/Anthropic-compatible surfaces (see :func:`wants_api_error_envelope`: the ``/v1/*`` mount and the preview ``/p/.../v1/*`` mount). Every other path reproduces FastAPI's default ``{"detail": ...}`` behavior exactly so the frontend keeps working."""

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(request, exc):
        path = request.url.path
        if operation := _training_action(request):
            # Validation input, messages and dynamic mapping keys may contain submitted data.
            types = [str(err.get("type", "invalid")) for err in islice(exc.errors(), 5)]
            log_job_error(operation, "Request validation failed: " + ", ".join(types))
        if wants_api_error_envelope(path):
            # Same sanitizing as the 422 branch: /v1 builds its message from msg, and a validator that quotes the submitted value (models/inference.py embeds an unsupported block's type with btype!r) makes msg unbounded.
            summary, param = _summarize_validation_errors(safe_validation_errors(exc.errors()))
            return JSONResponse(
                status_code = 400,
                content = error_body_for_path(path, summary, status = 400, param = param),
            )
        # Default FastAPI behavior for every other path, minus the raw input echo (see safe_validation_errors: encoding it raised and turned 422 into 500).
        return JSONResponse(
            status_code = 422,
            content = {"detail": jsonable_encoder(safe_validation_errors(exc.errors()))},
        )

    @app.exception_handler(sqlite3.DatabaseError)
    def _handle_database_error(request, exc):
        if not is_corruption_error(exc):
            raise exc
        logger.error("Damaged database on %s", request.url.path, exc_info = exc)
        request_check_everywhere()
        path = request.url.path
        content = (
            error_body_for_path(path, DAMAGED_DETAIL, status = 500)
            if wants_api_error_envelope(path)
            else {"detail": DAMAGED_DETAIL}
        )
        return JSONResponse(status_code = 500, content = content)

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(request, exc):
        path = request.url.path
        if (
            exc.status_code >= 400
            and not getattr(exc, "_unsloth_error_logged", False)
            and (operation := _training_action(request))
        ):
            detail = exc.detail.get("message") if isinstance(exc.detail, dict) else exc.detail
            log_job_error(
                operation, detail if isinstance(detail, str) else f"HTTP {exc.status_code}"
            )
        headers = getattr(exc, "headers", None)
        # Statuses like 204/304/1xx must not carry a body, mirroring FastAPI's default http_exception_handler, which returns a bodiless Response.
        if not is_body_allowed_for_status_code(exc.status_code):
            return Response(status_code = exc.status_code, headers = headers)
        if wants_api_error_envelope(path):
            detail = exc.detail
            if isinstance(detail, dict) and ("error" in detail or detail.get("type") == "error"):
                return JSONResponse(
                    status_code = exc.status_code,
                    content = detail,
                    headers = headers,
                )
            if isinstance(detail, dict):
                message = detail.get("message", detail)
                err_type = detail.get("type")
                code = detail.get("code")
                param = detail.get("param")
            else:
                message = detail
                err_type = None
                code = None
                param = None
            return JSONResponse(
                status_code = exc.status_code,
                content = error_body_for_path(
                    path,
                    message,
                    status = exc.status_code,
                    err_type = err_type,
                    code = code,
                    param = param,
                ),
                headers = headers,
            )
        # Default FastAPI behavior for every other path.
        return JSONResponse(
            status_code = exc.status_code,
            content = {"detail": exc.detail},
            headers = headers,
        )
