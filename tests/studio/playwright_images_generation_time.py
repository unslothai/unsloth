# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from playwright.sync_api import Route, expect, sync_playwright

from _playwright_robust import library_media_item
from playwright_image_model_footprint import BASE_URL, _api_payload, _json


STORE = Path(__file__).parents[2] / "studio/frontend/src/features/create/create-store.ts"
# The app drops a choice saved by an older version, so the one saved here has the store's own.
VERSION = int(
    re.search(r"^\s+version: (\d+),$", STORE.read_text(encoding = "utf-8"), re.MULTILINE)[1]
)
SINGLE_VIEW = json.dumps({"state": {"single": {"image": True, "video": False}}, "version": VERSION})


def main() -> None:
    common = {
        "negative_prompt": None,
        "width": 1024,
        "height": 1024,
        "steps": 1,
        "guidance": 1,
        "seed": 1,
        "batch_index": 0,
        "batch_size": 1,
        "model": None,
        "created_at": 100,
        "pinned": False,
        "archived": False,
    }
    images = [
        {
            **common,
            "id": "new",
            "url": "/image-new",
            "prompt": "New image",
            "generation_seconds": 2.25,
            "generation_count": 2,
        },
        {**common, "id": "old", "url": "/image-old", "prompt": "Old image"},
    ]
    errors = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless = True, executable_path = os.environ.get("PW_CHROME")
        )
        for view in ("wall", "single"):
            context = browser.new_context(viewport = {"width": 1440, "height": 900})
            context.add_init_script(
                "localStorage.setItem('unsloth_auth_token', 'rendered-ui-test');"
            )
            if view == "single":
                context.add_init_script(
                    f"localStorage.setItem('unsloth_create_view', {json.dumps(SINGLE_VIEW)});"
                )

            def route_request(route: Route) -> None:
                parsed = urlparse(route.request.url)
                if parsed.netloc == "huggingface.co":
                    _json(route, [])
                elif parsed.path == "/api/inference/images/gallery":
                    _json(route, {"images": images, "has_more": False})
                elif parsed.path == "/api/library":
                    items = [library_media_item("image", image) for image in images]
                    _json(route, {"items": items, "folders": []})
                elif match := re.fullmatch(
                    r"/api/inference/images/gallery/(\w+)/versions", parsed.path
                ):
                    _json(route, {"images": [i for i in images if i["id"] == match[1]]})
                elif parsed.path.startswith("/api/"):
                    _json(
                        route,
                        _api_payload(parsed.path, parse_qs(parsed.query), full_footprint = False),
                    )
                else:
                    route.continue_()

            context.route("**/*", route_request)
            page = context.new_page()
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"{BASE_URL}/images", wait_until = "domcontentloaded")
            tiles = page.locator("[data-wall-id] [data-open]")
            # Images opens on the wall, or on the newest picture alone for whoever chose that.
            expect(tiles).to_have_count(2 if view == "wall" else 1, timeout = 30_000)
            expect(page.get_by_test_id("single-stage")).to_have_count(0 if view == "wall" else 1)
            recipe = page.get_by_role("button", name = "Recipe", exact = True)
            page.locator('[data-wall-id="image:new"] [data-open]').click()
            recipe.click()
            taken = page.get_by_text("2.3 s (batch of 2)")
            expect(taken).to_be_visible()
            page.keyboard.press("Escape")
            expect(taken).to_have_count(0)
            page.keyboard.press("Escape")
            expect(recipe).to_have_count(0)
            if view == "wall":
                page.locator('[data-wall-id="image:old"] [data-open]').click()
                recipe.click()
                expect(page.get_by_text("Old image", exact = True).last).to_be_visible()
                expect(page.get_by_text("Time", exact = True)).to_have_count(0)
            assert not errors, errors
            context.close()
        browser.close()
    print("PASS image generation duration and legacy gallery records")


if __name__ == "__main__":
    main()
