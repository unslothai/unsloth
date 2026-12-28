# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Skips (exit 0) unless STUDIO_E2E_OWNER_PASSWORD is set."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime, timezone
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Page, expect, sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

BASE_URL = os.environ.get("STUDIO_E2E_URL", "http://127.0.0.1:8000").rstrip("/")
OWNER_PASSWORD = os.environ.get("STUDIO_E2E_OWNER_PASSWORD")
ENGINE = os.environ.get("PW_ENGINE", "chromium")
STEP_TIMEOUT_MS = 30_000
REDIRECT_S = 5
ART_DIR = os.environ.get("PW_ART_DIR")
# Playwright words an aborted navigation either way, depending on when the other one starts.
ABORTED = ("ERR_ABORTED", "interrupted by another navigation")


def api(
    method: str,
    path: str,
    token: str | None = None,
    body: dict | None = None,
) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(BASE_URL + path, data = data, method = method)
    request.add_header("Content-Type", "application/json")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout = 60) as response:
            raw = response.read()
            return response.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as error:
        raw = error.read()
        try:
            return error.code, json.loads(raw) if raw else {}
        except ValueError:
            return error.code, {}


def is_login(url: str) -> bool:
    return urlsplit(url).path == "/login"


def redirected_to_login(page: Page) -> bool:
    deadline = time.monotonic() + REDIRECT_S
    while (left := deadline - time.monotonic()) > 0:
        try:
            page.wait_for_url(is_login, timeout = left * 1000)
            return True
        except PlaywrightTimeoutError:
            return False
        except PlaywrightError as error:  # one redirect can abort the one before it
            if not any(text in str(error) for text in ABORTED):
                raise
    return False


def open_login(page: Page) -> None:
    """The post-logout redirect can abort this navigation; aborts and timeouts each get one retry.

    After an abort the old page can still be the current one, and loaded, while the redirect is on its
    way: a retry sent then only meets that redirect again.
    """
    url = f"{BASE_URL}/login"
    aborts = timeouts = 0
    while True:
        pending: dict = {}
        on_request = lambda request: pending.__setitem__(request, request.url)
        on_done = lambda request: pending.pop(request, None)
        page.on("request", on_request)
        page.on("requestfinished", on_done)
        page.on("requestfailed", on_done)
        try:
            page.goto(url)
            return
        except PlaywrightTimeoutError:
            timeouts += 1
            if timeouts == 2:
                raise
            record_stalled_login(page, sorted(pending.values()))
        except PlaywrightError as error:
            aborts += 1
            if not any(text in str(error) for text in ABORTED) or aborts == 2:
                raise
            if redirected_to_login(page):
                return
        finally:
            page.remove_listener("request", on_request)
            page.remove_listener("requestfinished", on_done)
            page.remove_listener("requestfailed", on_done)


def record_stalled_login(page: Page, unfinished: list[str]) -> None:
    try:
        ready_state = page.evaluate("() => document.readyState")
    except PlaywrightError as error:
        ready_state = f"unreadable: {error}"
    state = {"url": page.url, "ready_state": ready_state, "unfinished_requests": unfinished}
    print(
        f"WARN: /login did not fire load in {STEP_TIMEOUT_MS} ms, retrying once: {json.dumps(state)}"
    )
    if not ART_DIR:
        return
    os.makedirs(ART_DIR, exist_ok = True)
    with open(os.path.join(ART_DIR, "login-load-timeout.json"), "w", encoding = "utf-8") as handle:
        json.dump(state, handle, indent = 2)
    try:
        page.screenshot(path = os.path.join(ART_DIR, "login-load-timeout.png"), timeout = 10_000)
    except PlaywrightError:
        pass


def login(page: Page, username: str, password: str) -> None:
    open_login(page)
    _, status = api("GET", "/api/auth/status")
    username_field = page.get_by_role("textbox", name = "Username", exact = True)
    if status.get("login_mode") == "multi":
        expect(username_field).to_be_visible(timeout = STEP_TIMEOUT_MS)
        username_field.fill(username)
    else:
        expect(username_field).to_have_count(0)
    page.locator("#password").fill(password)
    page.get_by_role("button", name = "Login", exact = True).click()


def log_out(page: Page) -> None:
    page.evaluate(
        """async () => {
            await fetch("/api/auth/logout", {
                method: "POST",
                headers: { Authorization: `Bearer ${localStorage.getItem("unsloth_auth_token")}` },
            });
            for (const key of ["unsloth_auth_token", "unsloth_auth_refresh_token",
                               "unsloth_auth_must_change_password", "unsloth_auth_session_mark"]) {
                localStorage.removeItem(key);
            }
        }"""
    )


def local(page: Page, key: str):
    return page.evaluate("key => localStorage.getItem(key)", key)


def run(page: Page, context) -> None:
    username = f"e2e_{int(time.time())}"
    managed_password = f"Managed-{int(time.time())}-password"
    status, owner_login = api(
        "POST", "/api/auth/login", body = {"username": "unsloth", "password": OWNER_PASSWORD}
    )
    assert status == 200, ("owner login", status, owner_login)
    owner_token = owner_login["access_token"]
    account_id = None
    try:
        _, initial = api("GET", "/api/auth/status")
        page.goto(f"{BASE_URL}/login")
        page.evaluate(
            """() => {
                localStorage.setItem("unsloth_locale", "en");
                localStorage.setItem("theme", "dark");
                localStorage.setItem("unsloth_e2e_private", "owner-private");
                localStorage.setItem("chat-draft:e2e", "owner-draft");
                localStorage.setItem("unsloth_chat_permission_mode", "full");
            }"""
        )
        if initial.get("login_mode") == "single":
            expect(page.locator("#username")).to_have_count(0)
        login(page, "unsloth", OWNER_PASSWORD)
        expect(page).to_have_url(re.compile(r"/chat"), timeout = STEP_TIMEOUT_MS)
        assert local(page, "unsloth_e2e_private") == "owner-private"

        status, created = api("POST", "/api/accounts", owner_token, {"username": username})
        assert status == 201, ("create account", status, created)
        account_id = created["account"]["account_id"]
        setup_code = created["setup_code"]
        assert setup_code
        expires = datetime.fromisoformat(created["setup_code_expires_at"].replace("Z", "+00:00"))
        assert expires > datetime.now(timezone.utc), expires
        _, after = api("GET", "/api/auth/status")
        assert after.get("login_mode") == "multi", after

        log_out(page)
        open_login(page)
        second_tab = context.new_page()
        second_tab.goto(f"{BASE_URL}/login")
        expect(second_tab.locator("#username")).to_be_visible(timeout = STEP_TIMEOUT_MS)
        second_tab.evaluate("() => { window.oldAccountDocument = true; }")

        # Usernames are case-insensitive at login; the setup code is the first password.
        login(page, username.upper(), setup_code)
        expect(page).to_have_url(re.compile(r"/change-password"), timeout = STEP_TIMEOUT_MS)
        assert local(page, "unsloth_e2e_private") is None
        assert local(page, "chat-draft:e2e") is None
        assert local(page, "theme") is not None, "the account switch cleared the theme"
        assert local(page, "unsloth_chat_permission_mode") != "full"
        # evaluate() raises if a reload destroys the context; wait_for_function re-runs.
        try:
            second_tab.wait_for_function(
                "() => window.oldAccountDocument === undefined", timeout = STEP_TIMEOUT_MS
            )
        except PlaywrightTimeoutError:
            raise AssertionError("the other tab never reloaded on the account switch") from None

        page.locator("#current-password").fill(setup_code)
        page.locator("#new-password").fill(managed_password)
        page.locator("#confirm-password").fill(managed_password)
        page.get_by_role("button", name = "Change password", exact = True).click()
        expect(page).to_have_url(re.compile(r"/chat"), timeout = STEP_TIMEOUT_MS)
        managed_token = local(page, "unsloth_auth_token")
        status, _ = api("GET", "/api/accounts", managed_token)
        assert status == 403, ("managed account listing", status)
        page.evaluate("() => localStorage.setItem('unsloth_settings_active_tab', 'accounts')")
        page.reload()
        expect(page.get_by_test_id("settings-tab-accounts")).to_have_count(0)
        page.evaluate("() => localStorage.setItem('unsloth_e2e_private', 'managed-private')")
        log_out(page)
        login(page, "unsloth", OWNER_PASSWORD)
        expect(page).to_have_url(re.compile(r"/chat"), timeout = STEP_TIMEOUT_MS)
        assert local(page, "unsloth_e2e_private") is None
        second_tab.close()
    finally:
        if account_id:
            status, _ = api("DELETE", f"/api/accounts/{account_id}", owner_token)
            assert status == 204, ("delete account", status)


def main() -> int:
    if not OWNER_PASSWORD:
        print("SKIP: set STUDIO_E2E_URL and STUDIO_E2E_OWNER_PASSWORD for a disposable Studio")
        return 0
    with sync_playwright() as playwright:
        browser = getattr(playwright, ENGINE).launch(headless = True)
        context = browser.new_context(viewport = {"width": 1440, "height": 900}, color_scheme = "light")
        context.set_default_timeout(STEP_TIMEOUT_MS)
        page = context.new_page()
        try:
            run(page, context)
        finally:
            browser.close()
    print("PASS: multi-account browser flow")
    return 0


if __name__ == "__main__":
    sys.exit(main())
