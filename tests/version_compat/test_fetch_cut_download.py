# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""A download the server cuts short is fetched again; the error used to escape the network handling and fail the test."""

import http.server
import threading
import urllib.error
import urllib.request

import pytest

from tests.version_compat import _fetch

BODY = b"class Trainer:\n" * 4096


@pytest.fixture
def server(monkeypatch):
    """Answers with `replies` in order ("cut", "drop" or a status), then with the whole body."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.server.requests += 1
            reply = self.server.replies.pop(0) if self.server.replies else 200
            if reply == "drop":
                return
            self.send_response(reply if isinstance(reply, int) else 200)
            self.send_header("Content-Length", str(len(BODY)))
            self.end_headers()
            self.wfile.write(BODY[:1024] if reply == "cut" else BODY)

        def log_message(self, *args):
            pass

    monkeypatch.setattr(_fetch.time, "sleep", lambda seconds: None)
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.requests, httpd.replies = 0, []
    httpd.url = f"http://127.0.0.1:{httpd.server_port}/file"
    thread = threading.Thread(target = httpd.serve_forever, daemon = True)
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()
    thread.join()


@pytest.mark.parametrize("replies", [[], ["cut"], ["drop"], [503], ["cut", "drop"]])
def test_the_whole_body_arrives(server, replies):
    server.replies = list(replies)
    assert _fetch.read_url(server.url, 10) == BODY
    assert server.requests == len(replies) + 1


@pytest.mark.parametrize("reply, requests", [("cut", 3), ("drop", 3), (503, 3), (404, 1), (429, 1)])
def test_a_lasting_failure_is_a_network_error(server, reply, requests):
    server.replies = [reply] * 5
    with pytest.raises(_fetch.NETWORK_ERRORS) as caught:
        _fetch.read_url(server.url, 10)
    assert server.requests == requests
    if isinstance(reply, int):
        assert caught.value.code == reply


def test_an_unreachable_host_is_tried_once(monkeypatch):
    calls = []

    def refuses(request, timeout = None):
        calls.append(request)
        raise urllib.error.URLError("unreachable")

    monkeypatch.setattr(urllib.request, "urlopen", refuses)
    with pytest.raises(urllib.error.URLError):
        _fetch.read_url("http://example.invalid/", 1)
    assert len(calls) == 1


def test_fetch_text_skips_only_when_every_download_is_cut(server, monkeypatch):
    real = urllib.request.urlopen
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda request, timeout = None: real(server.url, timeout = timeout)
    )
    _fetch.fetch_text.cache_clear()
    server.replies = ["cut"]
    try:
        text = _fetch.fetch_text("owner/repo", "cut-once", "file.py")
    except pytest.skip.Exception as e:
        pytest.fail(f"one cut download skipped the test: {e}")
    assert text == BODY.decode()
    server.replies = ["cut"] * 3
    with pytest.raises(pytest.skip.Exception, match = "GitHub fetch failed"):
        _fetch.fetch_text("owner/repo", "cut-always", "file.py")
    _fetch.fetch_text.cache_clear()
