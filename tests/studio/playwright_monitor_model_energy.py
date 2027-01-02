# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Exercise live energy, recorded means and peaks, and two models in Monitor."""

import os
import re
import time
from urllib.parse import parse_qs, urlparse

from playwright.sync_api import Route, expect, sync_playwright

from _playwright_robust import follow_os_reduced_motion
from playwright_image_model_footprint import BASE_URL, _api_payload, _json


def recorded_history(window_s: int) -> dict:
    now = time.time()
    if window_s < 3600:
        return {"now": now, "bucket_s": 10, "samples": []}
    averaged = window_s >= 86400
    return {
        "now": now,
        "bucket_s": 220 if averaged else 10,
        "samples": [
            {
                "t": now - (10800 if averaged else 1800),
                "cpu": 22,
                "cpu_temp": 48,
                "cpu_power": 53,
                "ram": 12,
                "decode": 8,
                "disk_read": None,
                "disk_write": None,
                "net_recv": None,
                "net_sent": None,
                "peak": {"cpu": 83, "cpu_power": 116, "ram": 18},
                "gpus": [
                    {
                        "key": "gpu:physical:0:Rendered test GPU",
                        "load": 41,
                        "vram": 3,
                        "temp": 51,
                        "power": 58,
                        "peak": {"load": 91, "vram": 6, "temp": 62, "power": 267},
                    }
                ],
            }
        ],
    }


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
        elif path == "/api/system/history/settings":
            _json(
                route,
                {
                    "enabled": True,
                    "step_s": 10,
                    "keep_days": 30,
                    "size_bytes": 2048,
                    "oldest_at": time.time() - 10800,
                },
            )
        elif path == "/api/system/history":
            _json(route, recorded_history(int(parse_qs(parsed.query)["window_s"][0])))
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
        elif path == "/api/settings/caches":
            _json(
                route,
                {
                    "caches": [],
                    "total_bytes": 0,
                    "reclaimable_bytes": 0,
                    "free_bytes": None,
                    "total_disk_bytes": None,
                },
            )
        elif path == "/api/settings/hugging-face-cache":
            _json(
                route,
                {
                    "cache_home": "C:/fixture",
                    "hub_cache": "C:/fixture/hub",
                    "xet_cache": "C:/fixture/xet",
                    "source": "default",
                    "editable": False,
                    "is_custom": False,
                    "available": False,
                    "writable": False,
                    "free_bytes": None,
                    "environment_variable": None,
                },
            )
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
                "localStorage.setItem('unsloth_auth_token', 'x.' + btoa(JSON.stringify("
                "{sub: 'unsloth', role: 'owner', exp: 9999999999})) + '.y');"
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
            gpu_power = page.get_by_test_id("monitor-gpu-power")
            electricity = page.get_by_text("Electricity cost", exact = True)
            expect(electricity).to_be_visible(timeout = 30_000)
            expect(cpu_power).to_contain_text("Live 5m", timeout = 30_000)
            expect(gpu).to_contain_text("Live 5m", timeout = 30_000)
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
            # An hour can contain both a recording and a shorter live buffer.
            windows = page.get_by_role("group", name = "Time window")
            windows.get_by_role("button", name = "1h", exact = True).click()
            expect(cpu_power).to_contain_text(cpu_wh.replace("Live 5m", "Live 15m"))
            expect(gpu).to_contain_text(gpu_wh.replace("Live 5m", "Live 15m"))
            chart = gpu.get_by_role("img", name = re.compile("over time$"))
            chart.hover(position = {"x": 4, "y": 10})
            expect(chart).to_contain_text("41% · 58 W")
            # Averages and independent maxima cannot supply an energy integral
            # or establish what the instantaneous power was at peak load.
            windows.get_by_role("button", name = "24h", exact = True).click()
            for card in (cpu_power, gpu_power, gpu):
                expect(card).not_to_contain_text("Wh")
            expect(electricity).to_be_visible()
            for card, mean, peak in (
                (cpu, "22% · 53 W", "Peak 83%"),
                (gpu, "41% · 58 W", "Peak 91%"),
                (cpu_power, "53 W", "Peak 116 W"),
                (gpu_power, "58 W", "Peak 267 W"),
            ):
                chart = card.get_by_role("img").last
                chart.hover(position = {"x": 4, "y": 10})
                expect(chart).to_contain_text(mean)
                expect(chart).to_contain_text(peak)
                expect(chart).not_to_contain_text(peak + " ·")
            windows.get_by_role("button", name = "5m", exact = True).click()
            expect(cpu_power).to_contain_text(cpu_wh)
            expect(gpu).to_contain_text(gpu_wh)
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
            floating = page.get_by_role("button", name = "Floating window", exact = True)
            floating.click()
            expect(page.get_by_test_id("floating-monitor-cpu-power")).to_contain_text("112 W")
            expect(page.get_by_test_id("floating-monitor-gpu-details")).to_contain_text("241 W")
            floating.press("Enter")
            page.get_by_role("button", name = "Set up electricity", exact = True).click()
            # The two settings control independent data sources. Do not write either.
            tracking = page.get_by_role("checkbox", name = "Track energy while Studio is open")
            recording = page.get_by_role("switch", name = "Record history in the background")
            expect(tracking).to_be_visible(timeout = 15_000)
            expect(tracking).not_to_be_checked()
            expect(recording).to_be_checked()
        finally:
            browser.close()


if __name__ == "__main__":
    main()
