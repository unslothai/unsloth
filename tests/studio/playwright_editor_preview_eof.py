# SPDX-License-Identifier: AGPL-3.0-only
"""A final frame finishing decode after EOF must not revive a disconnected preview."""

import base64
import os

from playwright.sync_api import expect, sync_playwright

from _playwright_robust import start_vite, stop_process, wait_for_smoke_page
from playwright_chat_query import BASE, BROWSER, PORT, fixture


def open_editor_preview(page):
    """Open the editor preview the way this viewport offers it.

    Since #22785 a desktop chat opens it as a browser tab, from the "New tab" menu; only a mobile chat keeps the
    header's "Editor preview" button. Either way the first attempt waits for the page to settle."""
    new_tab = page.get_by_role("button", name = "New tab", exact = True)
    header = page.get_by_role("button", name = "Editor preview", exact = True)
    new_tab.or_(header).first.wait_for(state = "visible")
    if header.count():
        header.click()
        return
    # The trigger opens the menu on hover; a click opens a blank tab instead.
    new_tab.hover()
    page.get_by_role("menuitem", name = "Editor preview").click()


def run(browser):
    context, _ = fixture(browser)
    try:
        page = context.new_page()
        page.route("**/api/models/list", lambda r: r.fulfill(json = {"models": []}))
        page.route("**/api/models/loras", lambda r: r.fulfill(json = {"loras": []}))
        page.route("**/api/inference/status", lambda r: r.fulfill(json = {"loaded": False}))
        page.route("**/api/chat/settings", lambda r: r.fulfill(json = {"settings": {}}))
        page.goto(BASE + "/chat", wait_until = "domcontentloaded")
        open_editor_preview(page)
        encoded = page.evaluate(
            """() => {
                const decode = window.createImageBitmap.bind(window);
                window.createImageBitmap = async (...args) => {
                    const bitmap = await decode(...args);
                    await new Promise(resolve => { window.releasePreviewFrame = resolve; });
                    return bitmap;
                };
                return document.createElement('canvas').toDataURL().split(',')[1];
            }"""
        )
        png = base64.b64decode(encoded)
        page.route(
            "**/api/editor-preview/sessions/blender",
            lambda route: route.fulfill(json = {"id": "fixture", "pairing": "fixture"}),
        )
        page.route(
            "**/api/editor-preview/sessions/fixture/frames",
            lambda route: route.fulfill(
                content_type = "application/octet-stream", body = len(png).to_bytes(4, "big") + png
            ),
        )
        restart = page.get_by_role("button", name = "Start preview", exact = True)
        restart.press("Enter")
        page.wait_for_function("typeof window.releasePreviewFrame === 'function'")
        status = page.locator('[role="status"][title="Disconnected"]')
        expect(status).to_be_visible()
        page.evaluate(
            """async () => {
                window.releasePreviewFrame();
                await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
            }"""
        )
        expect(status).to_be_visible(timeout = 1500)
        expect(restart).to_be_enabled()
    finally:
        context.close()


if __name__ == "__main__":
    server = None
    try:
        if "BASE_URL" not in os.environ:
            server = start_vite(PORT, preview = True)
            wait_for_smoke_page(BASE, "/assets/index-", proc = server)
        with sync_playwright() as playwright:
            browser = getattr(playwright, BROWSER).launch()
            try:
                run(browser)
            finally:
                browser.close()
    finally:
        if server is not None:
            stop_process(server)
