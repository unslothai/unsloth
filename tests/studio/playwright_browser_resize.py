# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A page typed into beside the chat keeps its text when the window gets narrower and wide again."""

import json
import os
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from _playwright_robust import chromium_launch_args, install_view_transition_killer

BASE = os.environ["BASE_URL"]
ART = Path(os.environ.get("PW_ART_DIR", "logs/playwright-browser-resize"))
FORM = "https://resize.test/form"
TYPED = "keep this input"
WIDE = (1440, 900)
SIZES = {
    "half-screen": [WIDE, (720, 900), WIDE],
    "phone": [WIDE, (390, 844), (844, 390), (390, 844)],
    "beside-the-chat": [WIDE, (800, 900), WIDE],
}


def check_sizes(browser, session, label, sizes):
    context = browser.new_context(viewport = {"width": WIDE[0], "height": WIDE[1]}, locale = "en-US")
    install_view_transition_killer(context)
    context.add_init_script(
        f"localStorage.setItem('unsloth_auth_token', {json.dumps(session['access_token'])});"
        f"localStorage.setItem('unsloth_refresh_token', {json.dumps(session['refresh_token'])});"
    )
    page = context.new_page()
    try:
        page.route(
            "**/api/browser/fetch",
            lambda route: route.fulfill(
                headers = {
                    "Content-Type": "application/json",
                    "X-Unsloth-Browser-Kind": "html",
                },
                json = {
                    "url": FORM,
                    "base": FORM,
                    "refresh": None,
                    "html": '<title>Form</title><label>Name<input aria-label="Name"></label>',
                },
            ),
        )
        page.goto(f"{BASE}/chat", wait_until = "domcontentloaded")
        page.get_by_role("button", name = "Open side panel", exact = True).click()
        panel = page.get_by_role("region", name = "Browser", exact = True)
        address = panel.get_by_role("combobox", name = "Search or enter a URL")
        address.fill(FORM)
        address.press("Enter")
        content = panel.frame_locator('iframe[src*="/api/browser/frame"]').frame_locator("iframe")
        field = content.get_by_role("textbox", name = "Name")
        field.fill(TYPED)
        loads = []
        page.on(
            "framenavigated", lambda frame: loads.append(frame.url) if frame.parent_frame else None
        )
        cover = page.get_by_role("dialog", name = "Browser", exact = True)
        for width, height in sizes[1:]:
            page.set_viewport_size({"width": width, "height": height})
            covers = width < 768
            expect(cover).to_have_count(1 if covers else 0)
            expect(field).to_have_value(TYPED)
            # Reading the value also works in a page that is covered or see-through.
            field.click(trial = True)
            if covers:
                expect(cover).to_have_css("opacity", "1")
            box = (cover if covers else panel).bounding_box()
            assert box["x"] >= 0 and box["x"] + box["width"] <= width, box
            if width < 640:
                assert (box["width"], box["height"]) == (width, height), box
        assert not loads, f"resizing loaded the page again: {loads}"
        page.get_by_role("button", name = "Close side panel", exact = True).click()
        expect(panel).to_have_count(0)
        expect(cover).to_have_count(0)
        print(f"PASS {label}", flush = True)
    except Exception:
        page.screenshot(path = str(ART / f"{label}-failed.png"))
        raise
    finally:
        context.close()


def main():
    ART.mkdir(parents = True, exist_ok = True)
    engine = os.environ.get("STUDIO_PLAYWRIGHT_BROWSER", "chromium")
    with sync_playwright() as playwright:
        request = playwright.request.new_context(base_url = BASE)
        response = request.post(
            "/api/auth/login",
            data = {"username": "unsloth", "password": os.environ["STUDIO_NEW_PW"]},
        )
        assert response.ok, "test account login succeeds"
        session = response.json()
        request.dispose()
        options = {"args": chromium_launch_args()} if engine == "chromium" else {}
        channel = os.environ.get("STUDIO_PLAYWRIGHT_CHANNEL")
        if channel:
            options["channel"] = channel
        browser = getattr(playwright, engine).launch(**options)
        failures = []
        try:
            for label, sizes in SIZES.items():
                try:
                    check_sizes(browser, session, label, sizes)
                except Exception as error:
                    failures.append(f"{label}: {error}")
                    print(f"FAIL {failures[-1]}", flush = True)
        finally:
            browser.close()
        assert not failures, "\n".join(failures)


if __name__ == "__main__":
    main()
