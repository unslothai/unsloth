# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Stdlib-only so standalone installers can import it."""

import urllib.parse
import urllib.request


class CurrentProxyHandler(urllib.request.ProxyHandler):
    def __init__(self):
        super().__init__({})

    def _open(self, req):
        proxies = urllib.request.getproxies()
        proxy = proxies.get(req.type)
        if not proxy:
            return None
        if req.host.startswith("["):
            # urllib checks [address]:port, while HTTPX needs bare IPv6 in NO_PROXY.
            host = urllib.parse.urlsplit(req.full_url).hostname
            if any(host == item.strip().lower() for item in proxies.get("no", "").split(",")):
                return None
        return self.proxy_open(req, proxy, req.type)

    http_open = https_open = _open


class AuthSafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    @staticmethod
    def _origin(url):
        parts = urllib.parse.urlsplit(url)
        scheme = parts.scheme.lower()
        try:
            port = parts.port
        except ValueError:
            # A fresh object() makes an unreadable port match no origin.
            return scheme, (parts.hostname or "").lower(), object()
        if port is None:
            port = 443 if scheme == "https" else 80
        return scheme, (parts.hostname or "").lower(), port

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old = self._origin(req.full_url)
        new = self._origin(newurl)
        if old[0] == "https" and new[0] == "http":
            return None
        result = super().redirect_request(req, fp, code, msg, headers, newurl)
        if result is not None and new != old:
            result.headers.pop("Authorization", None)
        return result


def auth_safe_open(req, timeout):
    opener = urllib.request.build_opener(CurrentProxyHandler(), AuthSafeRedirectHandler())
    return opener.open(req, timeout = timeout)
