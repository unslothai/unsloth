# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import struct
import sys
import zlib
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _playwright_robust import (  # noqa: E402
    chromium_launch_args,
    library_media_item,
    start_vite,
    stop_process,
    wait_for_smoke_page,
)

PORT = int(os.environ.get("SMOKE_PORT", "5219"))
_EXTERNAL = os.environ.get("SMOKE_BASE_URL", "").strip().rstrip("/")
BASE = _EXTERNAL or f"http://127.0.0.1:{PORT}"
ITEMS = 300

RENDER_COUNTER = r"""
(() => {
  window.__renders = null;
  const nameOf = (fiber) => {
    const type = fiber.type;
    if (!type) return null;
    if (fiber.tag === 0 || fiber.tag === 1 || fiber.tag === 15) return type.displayName || type.name || null;
    if (fiber.tag === 11) return type.displayName || type.render?.displayName || type.render?.name || null;
    if (fiber.tag === 14) return type.displayName || type.type?.displayName || type.type?.name || null;
    return null;
  };
  const walk = (fiber, counts) => {
    // Children that were not cloned this commit were not visited by React.
    if (fiber.alternate && fiber.alternate.child === fiber.child) return;
    for (let child = fiber.child; child; child = child.sibling) {
      const name = nameOf(child);
      // PerformedWork (1) is set only on fibers whose component function ran this commit.
      if (name && child.alternate && (child.flags & 1)) counts[name] = (counts[name] || 0) + 1;
      walk(child, counts);
    }
  };
  window.__REACT_DEVTOOLS_GLOBAL_HOOK__ = {
    supportsFiber: true,
    isDisabled: false,
    renderers: new Map(),
    inject(renderer) { const id = this.renderers.size + 1; this.renderers.set(id, renderer); return id; },
    checkDCE() {},
    onScheduleFiberRoot() {},
    onCommitFiberUnmount() {},
    onPostCommitFiberRoot() {},
    onCommitFiberRoot(_id, root) {
      if (window.__renders) walk(root.current, window.__renders);
    },
  };
})();
"""


def info(message: str) -> None:
    print(f"[gallery-strip-renders] {message}", flush = True)


def _png() -> bytes:
    rows = b"".join(b"\x00" + bytes((x * 16) % 256 for x in range(8 * 3)) for _ in range(8))

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return (
            struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


PNG = _png()


def _image(i: int) -> dict:
    return {
        "id": f"img{i:05d}",
        "url": f"/api/inference/images/gallery/file/img{i:05d}.png",
        "prompt": f"prompt number {i}",
        "negative_prompt": None,
        "width": 1024,
        "height": 1024,
        "steps": 4,
        "guidance": 0.0,
        "seed": i,
        "batch_index": 0,
        "batch_size": 1,
        "model": "stabilityai/sdxl-turbo",
        "created_at": 1760000000 - i,
    }


def _video(i: int) -> dict:
    return {
        "id": f"vid{i:05d}",
        "url": f"/api/inference/video/gallery/file/vid{i:05d}.mp4",
        "prompt": f"clip {i}",
        "negative_prompt": None,
        "width": 832,
        "height": 480,
        "num_frames": 33,
        "fps": 16,
        "duration_s": 2.0,
        "steps": 4,
        "guidance": 1.0,
        "seed": i,
        "has_audio": False,
        "model": "Wan-AI/Wan2.1-T2V-1.3B",
        "created_at": 1760000000 - i,
    }


class MockApi:
    def __init__(self) -> None:
        self.images = [_image(i) for i in range(ITEMS)]
        self.videos = [_video(i) for i in range(ITEMS)]
        self.archived: set[str] = set()

    def handle(self, route) -> None:
        request = route.request
        parsed = urlparse(request.url)
        path, query = parsed.path, parse_qs(parsed.query)

        def page(items: list[dict], key: str) -> None:
            if query.get("archived", ["false"])[0] == "true":
                return self._json(route, {key: [], "has_more": False})
            offset = int(query.get("offset", ["0"])[0])
            limit = int(query.get("limit", ["50"])[0])
            chunk = items[offset : offset + limit]
            self._json(route, {key: chunk, "has_more": offset + limit < len(items)})

        if path == "/api/auth/status":
            return self._json(
                route,
                {
                    "initialized": True,
                    "requires_password_change": False,
                    "login_mode": "single",
                    "full_access": True,
                },
            )
        if path == "/api/system/hardware":
            return self._json(
                route, {"video_supported": True, "gpu": {"gpu_name": "Mock", "vram_total_gb": 24}}
            )
        if path == "/api/library/items/thumbnail":
            return route.fulfill(status = 200, content_type = "image/png", body = PNG)
        if path == "/api/library":
            items = [
                library_media_item(kind, {**record, "archived": record["id"] in self.archived})
                for kind, records in (("image", self.images), ("video", self.videos))
                for record in records
            ]
            return self._json(route, {"items": items, "folders": []})
        for prefix, items, key in (
            ("/api/inference/images/gallery", self.images, "images"),
            ("/api/inference/video/gallery", self.videos, "videos"),
        ):
            if path == prefix and request.method == "GET":
                return page(items, key)
            if path.startswith(prefix + "/") and request.method in {"PATCH", "DELETE"}:
                if request.method == "DELETE" or request.post_data_json.get("archived"):
                    self.archived.add(path.rsplit("/", 1)[1])
                return self._json(route, {})
        route.fulfill(status = 404, content_type = "application/json", body = "{}")

    @staticmethod
    def _json(route, payload: dict) -> None:
        route.fulfill(status = 200, content_type = "application/json", body = json.dumps(payload))


# Each card's menu renders about three times as the wall scrolls past; re-rendering every card per step exceeds this.
MENU_RENDER_BOUND = 4 * ITEMS
TILE = "[data-wall-id]"


def open_wall(page, route: str) -> None:
    page.goto(f"{BASE}{route}", timeout = 120_000)
    noun = "images" if route == "/images" else "videos"
    # The first visit shows a single item. Later visits remember the wall.
    show_all = page.get_by_role("button", name = f"Show all {noun}", exact = True)
    show_all.or_(page.get_by_test_id("media-wall")).first.wait_for(timeout = 120_000)
    if show_all.is_visible():
        show_all.press("Enter")
    page.wait_for_function(
        f"() => document.querySelectorAll('{TILE} img').length >= 10", timeout = 120_000
    )


def check_wall(page, api: MockApi, *, route: str, kind: str, noun: str, victim: str) -> int:
    open_wall(page, route)
    page.wait_for_timeout(1000)
    page.evaluate("() => { window.__renders = {}; window.__seen = new Set(); }")
    steps = 0
    for steps in range(1, 601):
        left = page.evaluate(
            f"""() => {{
              const wall = document.querySelector('[data-testid="media-wall"]');
              for (const tile of document.querySelectorAll('{TILE}')) window.__seen?.add(tile.dataset.wallId);
              wall.scrollTop += 200;
              return wall.scrollHeight - wall.scrollTop - wall.clientHeight;
            }}"""
        )
        page.wait_for_timeout(30)
        if left < 2:
            break
    page.wait_for_timeout(1000)
    counts, seen, mounted = page.evaluate(
        f"""() => {{
          const c = window.__renders; window.__renders = null;
          const tiles = [...document.querySelectorAll('{TILE}')];
          for (const tile of tiles) window.__seen?.add(tile.dataset.wallId);
          return [c, window.__seen?.size ?? 0, tiles.length];
        }}"""
    )
    # A reload mid-measure (vite re-optimizing dependencies) resets the counter to null.
    assert counts is not None, f"{route}: the page reloaded while it was being measured"
    menus = counts.get("GalleryItemMenu", 0)
    info(
        json.dumps(
            {
                "route": route,
                "steps": steps,
                "seen": seen,
                "mounted": mounted,
                "MediaWall": counts.get("MediaWall", 0),
                "GalleryItemMenu": menus,
            }
        )
    )
    assert seen == ITEMS, f"{route}: the wall showed {seen} of {ITEMS} items while scrolling"
    assert mounted < ITEMS, f"{route}: all {mounted} cards stay mounted"
    assert counts.get("MediaWall", 0) >= 20, f"{route}: {counts}"
    card = page.locator(f"[data-wall-id='{kind}:{victim}']")
    card.scroll_into_view_if_needed()
    card.hover()
    card.get_by_role("button", name = f"More actions for this {noun}").click()
    page.get_by_role("menuitem", name = "Delete").click()
    card.wait_for(state = "detached", timeout = 30_000)
    page.get_by_role("button", name = "Undo", exact = True).wait_for(state = "visible")
    assert api.archived == {victim}, f"{route}: the menu deleted {api.archived}, not {victim}"
    api.archived.clear()
    return menus


def main() -> int:
    proc = None
    try:
        if not _EXTERNAL:
            proc = start_vite(PORT)
            wait_for_smoke_page(f"{BASE}/images", "/src/main.tsx", proc = proc, info = info)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless = True, args = chromium_launch_args())
            try:
                api = MockApi()
                context = browser.new_context(viewport = {"width": 1280, "height": 900})
                context.add_init_script(
                    "localStorage.setItem('unsloth_auth_token','x.eyJleHAiOjk5OTk5OTk5OTl9.y');"
                    "localStorage.setItem('unsloth_auth_refresh_token','r');"
                )
                context.add_init_script(RENDER_COUNTER)
                context.route(
                    lambda url: urlparse(url).path.startswith(("/api/", "/v1/")), api.handle
                )
                page = context.new_page()
                errors: list[str] = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                # First visits let vite finish optimizing dependencies, so its reload misses the measurement.
                open_wall(page, "/images")
                open_wall(page, "/video")
                page.wait_for_timeout(2000)
                menus = {
                    "/images": check_wall(
                        page, api, route = "/images", kind = "image", noun = "image", victim = "img00297"
                    ),
                    "/video": check_wall(
                        page, api, route = "/video", kind = "video", noun = "video", victim = "vid00297"
                    ),
                }
            finally:
                browser.close()
        # Unmocked endpoints answer 404, which the app reports and moves past.
        unexpected = [error for error in errors if not error.startswith("Request failed (404)")]
        assert not unexpected, unexpected
        over = {route: count for route, count in menus.items() if count > MENU_RENDER_BOUND}
        assert not over, (
            f"card menus rendered again {over} times while the wall scrolled past {ITEMS} cards "
            f"(bound {MENU_RENDER_BOUND}): a scroll step is re-rendering every card in view"
        )
        info("ok")
        return 0
    finally:
        if proc is not None:
            stop_process(proc)


if __name__ == "__main__":
    raise SystemExit(main())
