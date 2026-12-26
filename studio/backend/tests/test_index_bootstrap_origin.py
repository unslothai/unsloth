# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


def _build_request(
    host: str,
    origin: str | None,
    scheme: str = "http",
) -> MagicMock:
    request = MagicMock()
    request.url.scheme = scheme
    request.url.netloc = host
    request.headers = {"origin": origin} if origin is not None else {}
    return request


def test_is_same_origin_request_missing_origin_is_same_origin(monkeypatch):
    from main import _is_same_origin_request
    req = _build_request("127.0.0.1:8888", origin = None)
    assert _is_same_origin_request(req) is True


def test_is_same_origin_request_matching_origin_is_same_origin():
    from main import _is_same_origin_request
    req = _build_request("127.0.0.1:8888", origin = "http://127.0.0.1:8888")
    assert _is_same_origin_request(req) is True


def test_is_same_origin_request_evil_origin_is_cross_origin():
    from main import _is_same_origin_request
    req = _build_request("127.0.0.1:8888", origin = "https://evil.example")
    assert _is_same_origin_request(req) is False


def test_is_same_origin_request_scheme_mismatch_is_cross_origin():
    from main import _is_same_origin_request
    req = _build_request("127.0.0.1:8888", origin = "https://127.0.0.1:8888")
    assert _is_same_origin_request(req) is False


def test_is_same_origin_request_port_mismatch_is_cross_origin():
    from main import _is_same_origin_request
    req = _build_request("127.0.0.1:8888", origin = "http://127.0.0.1:5173")
    assert _is_same_origin_request(req) is False


def test_is_same_origin_request_https_default_port_stripped_on_origin():
    """RFC 6454 strips default ports on Origin, so both sides are canonicalised."""
    from main import _is_same_origin_request

    req = _build_request("example.com:443", origin = "https://example.com", scheme = "https")
    assert _is_same_origin_request(req) is True


def test_is_same_origin_request_http_default_port_stripped_on_origin():
    from main import _is_same_origin_request
    req = _build_request("example.com:80", origin = "http://example.com")
    assert _is_same_origin_request(req) is True


def test_is_same_origin_request_default_port_present_on_origin():
    from main import _is_same_origin_request
    req = _build_request("example.com", origin = "https://example.com:443", scheme = "https")
    assert _is_same_origin_request(req) is True


def test_is_same_origin_request_host_case_insensitive():
    from main import _is_same_origin_request
    req = _build_request("example.com", origin = "http://EXAMPLE.com")
    assert _is_same_origin_request(req) is True


def test_is_same_origin_request_scheme_case_insensitive():
    from main import _is_same_origin_request
    req = _build_request("example.com", origin = "HTTP://example.com")
    assert _is_same_origin_request(req) is True


def test_is_same_origin_request_null_origin_is_cross_origin():
    from main import _is_same_origin_request
    req = _build_request("example.com", origin = "null")
    assert _is_same_origin_request(req) is False


def test_is_same_origin_request_unparseable_origin_is_cross_origin():
    from main import _is_same_origin_request
    req = _build_request("example.com", origin = "not-a-url")
    assert _is_same_origin_request(req) is False


def test_is_same_origin_request_userinfo_in_netloc_ignored():
    from main import _is_same_origin_request
    req = _build_request("user:pass@example.com:80", origin = "http://example.com")
    assert _is_same_origin_request(req) is True


def test_is_same_origin_request_explicit_non_default_port_still_mismatch():
    from main import _is_same_origin_request
    req = _build_request("example.com", origin = "https://example.com:9999", scheme = "https")
    assert _is_same_origin_request(req) is False
