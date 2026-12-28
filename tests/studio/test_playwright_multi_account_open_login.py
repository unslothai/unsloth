# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest


class _Error(Exception):
    pass


class _TimeoutError(_Error):
    pass


# Real Playwright is absent on CPU jobs and other tests' stub returns functions, so supply types.
sync_api = types.SimpleNamespace(Error = _Error, TimeoutError = _TimeoutError)

DRIVER_PATH = Path(__file__).resolve().parent / "playwright_multi_account.py"
ABORTED = "Page.goto: net::ERR_ABORTED at http://127.0.0.1:8000/login"
INTERRUPTED = (
    'Page.goto: Navigation to "http://127.0.0.1:8000/login" is interrupted by another navigation'
    ' to "http://127.0.0.1:8000/login"'
)


def _driver(monkeypatch):
    fake = types.ModuleType("playwright.sync_api")
    fake.Error, fake.TimeoutError = _Error, _TimeoutError
    fake.Page, fake.expect, fake.sync_playwright = object, None, None
    package = types.ModuleType("playwright")
    package.sync_api = fake
    monkeypatch.setitem(sys.modules, "playwright", package)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", fake)
    spec = importlib.util.spec_from_file_location(
        "playwright_multi_account_under_test", DRIVER_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ScriptedPage:
    """goto outcomes: None loads /login, a str redirects, an exception raises."""

    def __init__(
        self,
        base_url: str,
        outcomes: list,
        message: str = ABORTED,
    ):
        self.base_url = base_url
        self.outcomes = list(outcomes)
        self.message = message
        self.url = f"{base_url}/chat"
        self.gotos = 0
        self.late: list = []

    def on(self, *_):
        pass

    def remove_listener(self, *_):
        pass

    def wait_for_url(self, matches, timeout):
        """late: what the redirect does while it is waited for, a path or an exception."""
        if self.late:
            late = self.late.pop(0)
            if isinstance(late, Exception):
                raise late
            self.url = f"{self.base_url}{late}"
        if not matches(self.url):
            raise sync_api.TimeoutError(f"Page.wait_for_url: Timeout {timeout}ms exceeded.")

    def evaluate(self, *_):
        return "loading"

    def goto(self, url: str):
        self.gotos += 1
        outcome = self.outcomes.pop(0)
        if outcome is None:
            self.url = url
            return
        if isinstance(outcome, str):
            self.url = f"{self.base_url}{outcome}"
            raise sync_api.Error(self.message)
        raise outcome("Page.goto: Timeout 30000ms exceeded.")


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.delenv("PW_ART_DIR", raising = False)
    return _driver(monkeypatch)


@pytest.mark.parametrize("message", [ABORTED, INTERRUPTED], ids = ["aborted", "interrupted"])
def test_a_redirect_that_already_loaded_login_is_used(driver, message):
    page = ScriptedPage(driver.BASE_URL, ["/login"], message)
    driver.open_login(page)
    assert page.gotos == 1 and page.url.endswith("/login")


@pytest.mark.parametrize("aborted_again", [False, True], ids = ["one redirect", "two redirects"])
def test_a_redirect_still_on_its_way_is_waited_for(driver, aborted_again):
    page = ScriptedPage(driver.BASE_URL, ["/chat", "/chat"], INTERRUPTED)
    page.late = [sync_api.Error(ABORTED), "/login"] if aborted_again else ["/login"]
    driver.open_login(page)
    assert page.gotos == 1 and page.url.endswith("/login")


def test_a_timeout_after_an_abort_still_gets_its_retry(driver):
    page = ScriptedPage(driver.BASE_URL, ["/chat", sync_api.TimeoutError, None])
    driver.open_login(page)
    assert page.gotos == 3 and page.url.endswith("/login")


def test_a_redirect_to_change_password_navigates_to_login(driver):
    page = ScriptedPage(driver.BASE_URL, ["/change-password", None])
    driver.open_login(page)
    assert page.gotos == 2 and page.url.endswith("/login")


@pytest.mark.parametrize(
    "outcomes",
    [
        ["/chat", "/chat"],
        [sync_api.TimeoutError, sync_api.TimeoutError],
        ["/chat", sync_api.TimeoutError, sync_api.TimeoutError],
    ],
    ids = ["two aborts", "two timeouts", "abort then two timeouts"],
)
def test_a_second_failure_of_the_same_kind_is_real(driver, outcomes):
    page = ScriptedPage(driver.BASE_URL, outcomes)
    with pytest.raises(sync_api.Error):
        driver.open_login(page)
    assert page.gotos == len(outcomes)


def test_an_error_other_than_an_abort_is_not_retried(driver):
    page = ScriptedPage(driver.BASE_URL, [sync_api.Error])
    with pytest.raises(sync_api.Error):
        driver.open_login(page)
    assert page.gotos == 1
