# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Render Monitor with two models and two distinct sets of hardware readings."""

import os
import re
from urllib.parse import parse_qs, urlparse

from playwright.sync_api import Route, expect, sync_playwright

from _playwright_robust import follow_os_reduced_motion
from playwright_image_model_footprint import BASE_URL, _api_payload, _json


def main() -> None:
    loaded = False
    origin = urlparse(BASE_URL).netloc

    def route_request(route: Route) -> None:
        parsed = urlparse(route.request.url)
        path = parsed.path
        if parsed.netloc != origin:
            _json(route, [])
        elif path == "/api/system":
            payload = _api_payload(path, {}, full_footprint = False)
            payload["cpu"].update(
                usage_percent = 64 if loaded else 17,
                temperature_c = 44,
                power_draw_w = 112 if loaded else 75,
            )
            # The system fixture shares its physical device with inference_gpu.
            payload["gpu"]["devices"][0].update(
                gpu_utilization_pct = 82 if loaded else 37,
                temperature_c = 34,
                power_draw_w = 241 if loaded else 39,
                vram_used_gb = 2,
            )
            _json(route, payload)
        elif path == "/api/system/live":
            _json(route, {"cpu": {"name": "Fixture CPU", "per_core_percent": [17, 17]}})
        elif path == "/api/inference/monitor":
            _json(
                route,
                {
                    "status": "ready",
                    "active_model": "Alpha",
                    "additional_models": [{"model": "Beta", "context_length": 4096}],
                    "context_length": 4096,
                    "active_requests": 0,
                    "entries": [],
                },
            )
        elif path == "/api/energy":
            route.fulfill(status = 404, body = "{}")
        elif path == "/api/auth/account":
            _json(route, {"account_id": "owner", "role": "owner", "via_api_key": False})
        elif path.startswith("/api/"):
            _json(route, _api_payload(path, parse_qs(parsed.query), full_footprint = False))
        else:
            route.continue_()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless = True, executable_path = os.environ.get("PW_CHROME")
        )
        try:
            context = browser.new_context(
                viewport = {"width": 1440, "height": 1200},
                locale = "en-US",
                service_workers = "block",
            )
            follow_os_reduced_motion(context)
            context.add_init_script(
                "localStorage.setItem('unsloth_auth_token', 'rendered-ui-test');"
                "localStorage.setItem('unsloth_monitor_view', 'detailed');"
            )
            context.route("**/*", route_request)
            page = context.new_page()
            page.goto(f"{BASE_URL}/monitor", wait_until = "domcontentloaded")
            models = page.get_by_role("list", name = "Generation by model")
            expect(models.get_by_role("listitem")).to_have_count(2, timeout = 30_000)
            cpu = page.get_by_test_id("monitor-cpu")
            gpu = page.get_by_test_id("monitor-gpu")
            cpu_power = page.get_by_test_id("monitor-cpu-power")
            expect(cpu_power).to_contain_text("Wh", timeout = 30_000)
            expect(gpu).to_contain_text("Wh used", timeout = 30_000)
            loaded = True
            expect(cpu).to_contain_text("112 W", timeout = 30_000)
            expect(gpu).to_contain_text("241 W", timeout = 30_000)
            page.get_by_role("button", name = "Pause", exact = True).click()
            expect(page.get_by_role("button", name = "Resume", exact = True)).to_be_visible()
            cpu_wh = cpu_power.get_by_text(re.compile(r"[0-9.]+ Wh$")).inner_text()
            gpu_wh = gpu.get_by_text(re.compile(r"[0-9.]+ Wh used$")).inner_text()
            picker = page.get_by_label("Filter monitor by model")
            picker.click()
            page.get_by_role("option", name = "Beta").click()
            expect(picker).to_have_attribute("title", "Beta")
            expect(models).to_have_count(0)
            expect(cpu_power).to_contain_text(cpu_wh)
            expect(gpu).to_contain_text(gpu_wh)
            # At the left edge the nearest reading predates the change in load.
            for card, reading in ((cpu, "17% · 75 W"), (gpu, "37% · 39 W")):
                chart = card.get_by_role("img", name = re.compile("over time$"))
                chart.hover(position = {"x": 4, "y": 10})
                expect(chart).to_contain_text(reading)
            # A paused page must retire the old readings and model choice when
            # another tab starts a session, even with the same models available.
            page.evaluate(
                """() => {
                    const key = 'unsloth_auth_session_mark';
                    localStorage.setItem(key, 'second-session');
                    window.dispatchEvent(new StorageEvent('storage', {
                        key, newValue: 'second-session', storageArea: localStorage
                    }));
                }"""
            )
            expect(cpu_power).to_have_count(0)
            expect(picker).to_have_count(0)
            page.get_by_role("button", name = "Resume", exact = True).click()
            expect(picker).to_have_attribute("title", "All models", timeout = 30_000)
            expect(models.get_by_role("listitem")).to_have_count(2)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
