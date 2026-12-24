# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The AppImage test's fake backend answers a list wherever the real backend does."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import appimage_model_download_webdriver as webdriver  # noqa: E402


@pytest.fixture
def fake_backend(tmp_path, monkeypatch):
    if sys.platform != "linux":
        pytest.skip("the fake backend is Linux only, like the AppImage")
    monkeypatch.setattr(webdriver, "ART_DIR", tmp_path / "art")
    home = tmp_path / "home"
    install_id = home / ".unsloth" / "studio" / "share" / "studio_install_id"
    install_id.parent.mkdir(parents = True)
    install_id.write_text("test", encoding = "utf-8")
    webdriver._write_backend_fixture(home, tmp_path / "requests.jsonl")
    server = subprocess.Popen(
        [sys.executable, str(tmp_path / "art" / "fixture" / "backend.py"), "0"],
        env = {"HOME": str(home), "PATH": ""},
        stdout = subprocess.PIPE,
        text = True,
    )
    try:
        yield "http://127.0.0.1:" + re.search(r"TAURI_PORT=(\d+)", server.stdout.readline())[1]
    finally:
        server.kill()
        server.wait(timeout = 10)
        server.stdout.close()


def test_every_list_route_answers_a_list(fake_backend):
    routes = webdriver.backend_list_routes()
    # The menu in the message box asks for the first two on every page.
    assert {"/api/mcp/servers/", "/api/mcp/servers/connectors", "/api/providers/"} <= set(routes)
    for route in [*routes, "/api/something/else"]:
        with urllib.request.urlopen(fake_backend + route, timeout = 10) as response:
            assert isinstance(json.load(response), list) is (route in routes), route
