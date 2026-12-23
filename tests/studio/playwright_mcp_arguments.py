# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _playwright_robust import (  # noqa: E402
    chromium_launch_args,
    install_view_transition_killer,
    install_wall_clock_watchdog,
    report_failing_step,
    step_budget_s,
    wait_for_health,
    wait_until,
)


BASE = os.environ["BASE_URL"].rstrip("/")
OLD = os.environ["STUDIO_OLD_PW"]
NEW = os.environ["STUDIO_NEW_PW"]
ART = Path(os.environ.get("PW_ART_DIR", "logs/playwright-mcp-arguments"))
BROWSER = os.environ.get("STUDIO_PLAYWRIGHT_BROWSER", "chromium").lower()
CHANNEL = os.environ.get("STUDIO_PLAYWRIGHT_CHANNEL") or None
WALL_TIMEOUT_S = float(os.environ.get("STUDIO_UI_WALL_TIMEOUT_S", "420"))
SOURCE_FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "studio"
    / "backend"
    / "tests"
    / "fixtures"
    / "mcp_argument_echo_server.py"
)
MCP_PYTHON = os.environ.get("STUDIO_MCP_PYTHON", sys.executable)
STEP_BUDGET_S = step_budget_s(150)
_watchdog = None


def info(message: str) -> None:
    print(f"[mcp-ui] {message}", flush = True)


def step(name: str) -> None:
    print(f"[mcp-ui] STEP {name}", flush = True)
    if _watchdog is not None:
        _watchdog.begin_step(name, STEP_BUDGET_S)


def api(
    path: str,
    payload: dict | None = None,
    token: str | None = None,
    method: str = "POST",
) -> dict | list:
    request = urllib.request.Request(
        BASE + path,
        data = json.dumps(payload).encode() if payload is not None else None,
        headers = {
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {token}"} if token else {}),
        },
        method = method,
    )
    with urllib.request.urlopen(request, timeout = 30) as response:
        body = response.read()
        return json.loads(body) if body else {}


def authenticate() -> dict:
    try:
        session = api("/api/auth/login", {"username": "unsloth", "password": NEW})
        if not session.get("must_change_password"):
            return session
    except urllib.error.HTTPError:
        pass
    initial = api("/api/auth/login", {"username": "unsloth", "password": OLD})
    try:
        api(
            "/api/auth/change-password",
            {"current_password": OLD, "new_password": NEW},
            initial["access_token"],
        )
    except urllib.error.HTTPError as exc:
        if exc.code not in (400, 401, 403):
            raise
    return api("/api/auth/login", {"username": "unsloth", "password": NEW})


def remove_prior_test_servers(token: str) -> None:
    servers = api("/api/mcp/servers/", token = token, method = "GET")
    assert isinstance(servers, list)
    for server in servers:
        if server.get("display_name") not in (
            "Playwright argument echo",
            "Playwright imported echo",
            "Unsloth Docs",
        ):
            continue
        api(
            f"/api/mcp/servers/{server['id']}",
            token = token,
            method = "DELETE",
        )


def unload_loaded_model(token: str) -> None:
    status = api("/api/inference/status", token = token, method = "GET")
    assert isinstance(status, dict)
    loaded = status.get("model_identifier") or (status.get("loaded") or [None])[0]
    if loaded:
        api("/api/inference/unload", {"model_path": loaded}, token = token)


def open_apps_page(page):
    """Settings > Apps & skills, from the composer's one menu."""
    page.get_by_role("button", name = "Apps & skills", exact = True).click()
    page.get_by_role("menuitem", name = "Manage apps & skills").press("Enter")
    apps = page.locator("[data-connectors-page]")
    expect(apps).to_be_visible(timeout = 15_000)
    return apps


def close_settings(page) -> None:
    page.keyboard.press("Escape")
    expect(page.locator("[data-settings-dialog]")).to_have_count(0)


def row_for(page, name: str):
    row = page.locator("[data-connector-server]").filter(has_text = name)
    expect(row).to_have_count(1, timeout = 15_000)
    return row


def open_app(page, name: str):
    row_for(page, name).get_by_role("button", name = f"Open {name}").click()
    detail = page.locator("[data-connector-detail]")
    expect(detail).to_contain_text(name)
    return detail


def open_form(page, name: str):
    detail = open_app(page, name)
    detail.get_by_role("button", name = "Edit", exact = True).click()
    form = page.locator("[data-server-form]")
    expect(form).to_be_visible()
    return form


def back_to_list(page) -> None:
    page.get_by_role("button", name = "Back", exact = True).first.click()


def paste(page, text: str) -> None:
    page.get_by_role("textbox", name = "Link, command or config").fill(text)
    page.locator("[data-add-read]").click()


def assert_arguments(form, expected: list[str]) -> None:
    inputs = form.locator('[aria-label^="Argument "]')
    expect(inputs).to_have_count(len(expected))
    for index, value in enumerate(expected):
        expect(inputs.nth(index)).to_have_value(value)


def screenshot(part, name: str) -> None:
    part.screenshot(path = str(ART / f"{name}-{BROWSER}.png"))


def hold_next_request(page, pattern: str) -> list:
    held: list = []
    page.route(pattern, lambda route: held.append(route), times = 1)
    return held


def release_request(page, held: list) -> None:
    try:
        wait_until(lambda: held, timeout_s = 10, what = "the held request", interval_s = 0.02, page = page)
    except TimeoutError:
        pass
    assert len(held) == 1
    held[0].continue_()


def mcp_preset(page, name: str = "Unsloth Docs"):
    """An example server row, wherever it sits: the top list or the More submenu."""
    # While a toggle moves the row, the old and new copies can both be in the DOM.
    item = page.get_by_role("menuitem", name = name).locator("visible=true").first
    if item.count() == 0:
        page.get_by_role("menuitem", name = "More").click()
    return item


def check_connector_sign_in(page, token: str) -> None:
    step("Sign in opens the connector without disabling it for chat")
    server = api(
        "/api/mcp/servers/",
        {
            "display_name": "Playwright OAuth",
            "url": "https://example.invalid/mcp",
            "use_oauth": True,
            "oauth_flow": "web",
            "is_enabled": True,
        },
        token,
    )
    server_id = server["id"]
    try:
        page.goto(BASE + "/chat", wait_until = "domcontentloaded")
        # The + menu lists the apps by name, below Unsloth's own.
        page.get_by_role("button", name = "Tools and attachments").first.click(timeout = 30_000)
        item = page.locator(f'[data-mcp-row="{server_id}"]')
        # A selected signed-out app first deselects (chat-local); only then does a click sign in.
        expect(item).to_contain_text("Signed out", timeout = 15_000)
        item.click()
        expect(item).to_contain_text("Sign in", timeout = 15_000)
        expect(item).not_to_contain_text("Signed out")
        servers = api("/api/mcp/servers/", token = token, method = "GET")
        assert next(row for row in servers if row["id"] == server_id)["is_enabled"]
        item.click()
        detail = page.locator(f'[data-connector-detail="{server_id}"]')
        expect(detail.locator("[data-connector-sign-in-button]")).to_be_visible(timeout = 15_000)
        servers = api("/api/mcp/servers/", token = token, method = "GET")
        assert next(row for row in servers if row["id"] == server_id)["is_enabled"]
    finally:
        api(f"/api/mcp/servers/{server_id}", token = token, method = "DELETE")


def run(page, launch_log: Path, fixture: Path, token: str) -> None:
    step("open /chat with the seeded session")
    page.goto(BASE + "/hub", wait_until = "domcontentloaded")
    page.goto(BASE + "/chat", wait_until = "domcontentloaded")
    page.get_by_role("button", name = "Apps & skills", exact = True).or_(
        page.locator("#password, #new-password")
    ).first.wait_for(state = "visible", timeout = 30_000)
    if page.url.startswith(BASE + "/login") or page.url.startswith(BASE + "/change-password"):
        raise AssertionError(f"not authenticated: {page.url}")

    step("paste a config with awkward arguments")
    arguments = [
        str(fixture),
        "--flag",
        "",
        "a b",
        'quote"inside',
        "single'quote",
        "trailing\\",
        "https://example.com/value?q=a%20b",
        "  keep outer spaces  ",
    ]

    def config(name: str, args: list[str], marker: str) -> str:
        environment = {
            "UNSLOTH_MCP_ARGUMENT_MARKER": marker,
            "UNSLOTH_MCP_ARGUMENT_LOG": str(launch_log),
        }
        entry = {"command": MCP_PYTHON, "args": args, "env": environment}
        return json.dumps({"mcpServers": {name: entry}})

    apps = open_apps_page(page)
    paste(page, config("Playwright argument echo", arguments, "playwright create"))
    card = page.locator('[data-add-draft="Playwright argument echo"]')
    expect(card).to_contain_text("Runs on this computer")
    screenshot(apps, "fixed-create-filled")
    # Nothing runs until Add on the card.
    assert not launch_log.exists()
    card.locator("[data-add-submit]").click()
    detail = page.locator("[data-connector-detail]")
    expect(detail).to_be_visible(timeout = 30_000)
    expect(detail.locator("[data-connector-tool]")).to_have_count(1, timeout = 30_000)

    step("arguments persist across a reload and an edit")
    page.reload(wait_until = "domcontentloaded")
    open_apps_page(page)
    form = open_form(page, "Playwright argument echo")
    assert_arguments(form, arguments)
    screenshot(form, "fixed-edit-hydrated")
    edited = [str(fixture), "second", "", "first", "a&b", "x|y", "%TOKEN%"]
    inputs = form.locator('[aria-label^="Argument "]')
    while inputs.count() > len(edited):
        form.get_by_role("button", name = f"Remove argument {inputs.count()}").click()
    for index, value in enumerate(edited):
        form.get_by_role("textbox", name = f"Argument {index + 1}", exact = True).fill(value)
    marker = form.get_by_placeholder("Variable value").first
    expect(marker).to_have_attribute("type", "password")
    marker.fill("playwright edited")
    form.get_by_role("button", name = "Save", exact = True).click()
    expect(detail).to_be_visible(timeout = 30_000)
    detail.get_by_role("button", name = "Edit", exact = True).click()
    assert_arguments(form, edited)
    screenshot(form, "fixed-edit-persisted")
    form.get_by_role("button", name = "Cancel").click()

    step("one check launches the program once")
    check = detail.get_by_role("button", name = "Check connection")
    expect(check).to_be_enabled(timeout = 30_000)
    launches = len(launch_log.read_text(encoding = "utf-8").splitlines())
    held_refresh = hold_next_request(page, "**/api/mcp/servers/*/refresh")
    check.click(no_wait_after = True)
    expect(check).to_be_disabled()
    release_request(page, held_refresh)
    expect(check).to_be_enabled(timeout = 30_000)
    assert len(launch_log.read_text(encoding = "utf-8").splitlines()) == launches + 1

    step("a permission is chosen for the app and for one tool")
    detail.get_by_role("combobox", name = "Permission").click()
    page.get_by_role("option", name = "Always ask").click()
    tool = detail.locator("[data-connector-tool]").first
    expect(tool.get_by_role("combobox")).to_have_text("Ask")
    tool.get_by_role("combobox").click()
    page.get_by_role("option", name = "Allow", exact = True).click()
    expect(tool.get_by_role("combobox")).to_have_text("Allow")

    def saved_permissions() -> dict:
        rows = api("/api/mcp/servers/", token = token, method = "GET")
        return next(
            row["tool_permissions"]
            for row in rows
            if row["display_name"] == "Playwright argument echo"
        )

    wait_until(
        lambda: sorted(saved_permissions().values()) == ["allow", "ask"],
        timeout_s = 10,
        what = "both choices to be saved",
        interval_s = 0.2,
        page = page,
    )
    back_to_list(page)

    step("a config file is read like a paste")
    imported_arguments = ["imported", "", "with spaces", 'say "hello"']
    page.locator('[data-add-box] input[type="file"]').set_input_files(
        {
            "name": "mcp-config.json",
            "mimeType": "application/json",
            "buffer": config(
                "Playwright imported echo", [str(fixture), *imported_arguments], "playwright import"
            ).encode(),
        }
    )
    page.locator('[data-add-draft="Playwright imported echo"] [data-add-submit]').click()
    expect(detail).to_contain_text("Playwright imported echo", timeout = 30_000)
    detail.get_by_role("button", name = "Edit", exact = True).click()
    assert_arguments(form, [str(fixture), *imported_arguments])
    form.get_by_role("button", name = "Cancel").click()
    back_to_list(page)

    step("a program that is not there says so and is not saved")
    paste(page, "no-such-program-for-playwright --serve")
    card = page.locator("[data-add-draft]")
    card.locator("[data-add-submit]").click()
    expect(card.get_by_role("alert")).to_contain_text("Could not find", timeout = 30_000)
    screenshot(card, "fixed-missing-program")
    card.get_by_role("button", name = "Cancel").click()

    step("a failed decode is shown instead of an empty form that could be saved")
    page.route(
        "**/api/mcp/servers/stdio/decode",
        lambda route: route.fulfill(
            status = 500,
            content_type = "application/json",
            body = json.dumps({"detail": "forced decode failure"}),
        ),
        times = 1,
    )
    form = open_form(page, "Playwright argument echo")
    expect(form.get_by_role("alert")).to_contain_text("forced decode failure")
    expect(form.get_by_role("button", name = "Save", exact = True)).to_be_disabled()
    close_settings(page)

    step("the composer preset waits for a refresh and recovers from a list error")
    composer = page.get_by_role("button", name = "Apps & skills", exact = True)
    expect(composer).to_be_visible()
    composer.click()
    preset = mcp_preset(page)
    expect(preset).to_be_enabled()
    # Let a menu-triggered list refresh go out first, so the held GET is the preset's own.
    page.wait_for_timeout(250)
    held_list: list = []

    def hold_first_list(route):
        if route.request.method == "GET" and not held_list:
            held_list.append(route)
        else:
            route.continue_()

    writes = []
    page.on(
        "request",
        lambda request: (
            writes.append(request.method)
            if "/api/mcp/servers/" in request.url and request.method in ("POST", "PUT")
            else None
        ),
    )
    page.route("**/api/mcp/servers/", hold_first_list)
    preset.click()
    expect(preset).to_be_disabled(timeout = 10_000)
    deadline = time.monotonic() + 10
    while (not held_list or writes.count("POST") != 1) and time.monotonic() < deadline:
        page.wait_for_timeout(50)
    assert held_list and writes.count("POST") == 1
    page.get_by_role("menu").first.screenshot(
        path = str(ART / f"fixed-composer-preset-waits-for-refresh-{BROWSER}.png")
    )
    release_request(page, held_list)
    page.unroute("**/api/mcp/servers/", hold_first_list)
    # Turning it on moves the row up out of More; look it up again wherever it sits now.
    expect(mcp_preset(page)).to_be_enabled(timeout = 10_000)
    expect(mcp_preset(page).locator("svg")).to_have_count(1)
    mcp_preset(page).click()
    expect(mcp_preset(page).locator("svg")).to_have_count(0)
    servers = api("/api/mcp/servers/", token = token, method = "GET")
    assert [row["is_enabled"] for row in servers if row["display_name"] == "Unsloth Docs"] == [True]

    page.keyboard.press("Escape")
    expect(preset).to_be_hidden()
    failed_list = []

    def fail_next_list(route):
        if route.request.method == "GET" and not failed_list:
            failed_list.append(route.request.url)
            route.fulfill(status = 503, json = {"detail": "temporary list failure"})
        else:
            route.continue_()

    page.route("**/api/mcp/servers/", fail_next_list)
    with page.expect_response(lambda r: r.url.endswith("/api/mcp/servers/") and r.status == 503):
        composer.click()
    expect(mcp_preset(page)).to_be_disabled()
    page.keyboard.press("Escape")
    expect(preset).to_be_hidden()
    composer.click()
    expect(mcp_preset(page)).to_be_enabled()
    expect(mcp_preset(page).locator("svg")).to_have_count(0)
    mcp_preset(page).click()
    expect(mcp_preset(page).locator("svg")).to_have_count(1)
    assert writes == ["POST"]
    page.get_by_role("menu").first.screenshot(
        path = str(ART / f"fixed-composer-recovers-after-refresh-error-{BROWSER}.png")
    )
    page.unroute("**/api/mcp/servers/", fail_next_list)
    page.keyboard.press("Escape")
    apps = open_apps_page(page)
    row_for(page, "Unsloth Docs")
    screenshot(apps, "fixed-composer-preset-no-duplicate")

    step("remove asks first")
    detail = open_app(page, "Playwright argument echo")
    detail.get_by_role("button", name = "Remove app").click()
    confirm = page.get_by_role("alertdialog")
    expect(confirm).to_be_visible()
    confirm.get_by_role("button", name = "Delete").click()
    expect(
        page.locator("[data-connector-server]").filter(has_text = "Playwright argument echo")
    ).to_have_count(0, timeout = 15_000)

    records = [json.loads(line) for line in launch_log.read_text(encoding = "utf-8").splitlines()]
    expected_runs = [record for record in records if record["marker"] == "playwright edited"]
    assert expected_runs
    assert all(record["arguments"] == edited[1:] for record in expected_runs)
    imported_runs = [record for record in records if record["marker"] == "playwright import"]
    assert imported_runs
    assert all(
        record["arguments"] == ["imported", "", "with spaces", 'say "hello"']
        for record in imported_runs
    )


def main() -> int:
    ART.mkdir(parents = True, exist_ok = True)
    fixture_dir = ART / "fixture directory with spaces"
    fixture_dir.mkdir(parents = True, exist_ok = True)
    fixture = fixture_dir / SOURCE_FIXTURE.name
    shutil.copyfile(SOURCE_FIXTURE, fixture)
    launch_log = ART / "argument launches.jsonl"
    launch_log.unlink(missing_ok = True)
    wait_for_health(BASE, timeout = 60, info = info)
    session = authenticate()
    remove_prior_test_servers(session["access_token"])
    unload_loaded_model(session["access_token"])
    seed_js = (
        "(() => {"
        f"localStorage.setItem('unsloth_auth_token', {json.dumps(session['access_token'])});"
        f"localStorage.setItem('unsloth_refresh_token', {json.dumps(session.get('refresh_token', ''))});"
        "localStorage.setItem('unsloth_chat_mcp_enabled', 'true');"
        "})();"
    )
    global _watchdog
    _watchdog = install_wall_clock_watchdog(
        WALL_TIMEOUT_S,
        label = "mcp-arguments",
        info = info,
        total_deadline_s = WALL_TIMEOUT_S,
    )
    report_failing_step(_watchdog, label = "mcp-arguments")
    with sync_playwright() as playwright:
        if BROWSER not in ("chromium", "firefox", "webkit"):
            raise AssertionError(f"unsupported browser: {BROWSER}")
        browser_type = getattr(playwright, BROWSER)
        launch_kwargs: dict = {"headless": True}
        if BROWSER == "chromium":
            launch_kwargs["args"] = chromium_launch_args()
            if CHANNEL:
                launch_kwargs["channel"] = CHANNEL
        browser = browser_type.launch(**launch_kwargs)
        context = browser.new_context(
            viewport = {"width": 1280, "height": 900},
            reduced_motion = "reduce",
        )
        install_view_transition_killer(context)
        context.add_init_script(seed_js)
        page = context.new_page()
        page.set_default_timeout(15_000)
        try:
            run(page, launch_log, fixture, session["access_token"])
            check_connector_sign_in(page, session["access_token"])
        finally:
            page.screenshot(path = str(ART / f"fixed-final-{BROWSER}.png"), full_page = True)
            context.close()
            browser.close()
            remove_prior_test_servers(session["access_token"])
    info("PASS real stdio create, edit, import, probe, persistence, reconnect, and launch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
