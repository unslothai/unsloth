# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Drawings in replies: how broken ones are repaired, coloured and stopped, and the buttons on them."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _playwright_robust import (  # noqa: E402
    chromium_launch_args,
    echo_browser_errors,
    start_vite,
    stop_process,
    wait_for_smoke_page,
)

PORT = int(os.environ.get("SMOKE_PORT", "5196"))
_EXTERNAL = os.environ.get("SMOKE_BASE_URL", "").strip()
BASE = _EXTERNAL or f"http://127.0.0.1:{PORT}"
BROWSER = os.environ.get("PW_BROWSER", "chromium")

RED = "#d64545"
WHITE = "#ffffff"
LINE = "#808080"

# A runner has no graphics card, and a drawing starts still there.
GRAPHICS_CARD_INIT = "localStorage.setItem('unsloth_software_compositing', '0');"

FLOW = """Here is the way:

```svg live
<svg viewBox="0 0 640 120"><title>The way</title>
<rect x="20" y="30" width="140" height="60" rx="8" fill="var(--surface)"/>
<text x="90" y="65" text-anchor="middle">Start</text>
<path class="flow" d="M160 60H480"/>
<rect x="480" y="30" width="140" height="60" rx="8" fill="var(--surface)"/>
</svg>
```

That is all."""

OWN_COLOURS = """```svg live
<svg viewBox="0 0 100 60" width="250"><title>Card</title><rect width="100" height="60" fill="#333"/></svg>
```"""


def info(message: str) -> None:
    print(f"[live-drawing] {message}", flush = True)


class Checks:
    def __init__(self) -> None:
        self.failed = 0

    def __call__(
        self,
        what: str,
        ok: bool,
        seen: object = "",
    ) -> None:
        if ok:
            info(f"ok   {what}")
            return
        self.failed += 1
        info(f"FAIL {what}: {seen}")


def check_repairs(page: Page, check: Checks) -> None:
    def read(name: str) -> dict:
        return page.evaluate("name => window.__liveDrawing.read(name)", name)

    def pixels(
        name: str,
        *points: tuple[int, int],
        file: bool = False,
    ) -> list[str]:
        return page.evaluate(
            "([name, points, file]) => window.__liveDrawing.pixels(name, points, file)",
            [name, points, file],
        )

    for name in (
        "correct",
        "no namespace",
        "bare ampersand",
        "html entity",
        "open tags",
        "sub in a label",
        "sub in a broken label",
    ):
        seen = pixels(name, (80, 30))
        check(f"{name}: the dot after it is drawn", seen == [RED], seen)
    for name, text in (
        ("bare ampersand", "A & B"),
        ("html entity", "A\u00a0B"),
        ("sub in a label", "H2O"),
        ("sub in a broken label", "H2O & air"),
    ):
        seen = read(name)
        check(f"{name}: the label keeps its text", seen.get("text") == text, seen)
    for name in ("shape in a shape", "shape after the end"):
        check(f"{name}: told as a hidden part", read(name) == {"fault": "hiddenPart"}, read(name))
    check("no drawing: unreadable", read("no drawing") == {"fault": "unreadable"})
    check("a missing viewBox comes from the size", read("no viewBox")["viewBox"] == "0 0 200 80")
    check("without a size it is 300 by 150", read("no size")["viewBox"] == "0 0 300 150")
    widths = [read(name)["width"] for name in ("own size", "smaller size")]
    check("a size larger than its viewBox counts", widths == [500, 100], widths)

    outline, inside = pixels("correct", (50, 10), (50, 30))
    check(
        "a shape without colours is an outline",
        (outline, inside) == (LINE, WHITE),
        (outline, inside),
    )
    group = pixels("coloured group", *[(x, 30) for x in range(4, 30)])
    check("a label takes the colour of its group", RED in group, group)
    plain, own = pixels("arrowheads", (48, 13), (48, 43))
    check("an arrowhead without a colour is as the line", plain == LINE, plain)
    check("an arrowhead keeps its own colour", own == RED, own)
    check("colours of its own are noticed", read("own colours")["ownColors"] is True)
    check("the eight names are no colours of its own", read("correct")["ownColors"] is False)

    for file in (False, True):
        where = "a file" if file else "a reply"
        seen = pixels("counted shapes", (20, 30), (80, 30), file = file)
        check(
            f"in {where} the rules that count shapes still count right", seen == [RED, WHITE], seen
        )
    for name, corner in (
        ("rule for all", WHITE),
        ("own page", RED),
        ("own page, counted", RED),
        ("own accent", WHITE),
    ):
        seen = pixels(name, (2, 2), file = True)
        check(f"{name}: what is behind the drawing in a file", seen == [corner], seen)
    seen = pixels("own accent", (80, 30), file = True)
    check("a file keeps a colour that the drawing sets itself", seen == [RED], seen)


def check_motion(page: Page, check: Checks) -> None:
    moves = page.evaluate(
        "() => ['dots', 'own size'].map((name) => window.__liveDrawing.read(name).moves)"
    )
    check("dots move, and a rule against animations doesn't", moves == [True, False], moves)
    off = page.evaluate("() => window.__liveDrawing.dots(700)")
    near = [min(value, 28 - value) for value in off]
    check("dots take a second or the time in --t", all(value <= 4 for value in near), off)
    for name, seen in page.evaluate("() => window.__liveDrawing.stills()").items():
        check(f"still picture: {name}", seen["differ"] <= 60 and seen["inked"] >= 300, seen)


def check_exports(page: Page, check: Checks) -> None:
    def exported(
        text: str,
        limit: int = 4_000_000,
        cut: bool = False,
    ) -> dict:
        return page.evaluate(
            "([text, limit, cut]) => window.__liveDrawing.exported(text, limit, cut)",
            [text, limit, cut],
        )

    svg = '<svg viewBox="0 0 1600 400"><title>Wide [x]</title><rect width="1600" height="400" fill="%s"/></svg>'
    block = f"```svg live\n{svg % 'var(--bad)'}\n```"
    seen = exported(f"Look:\n{block}\nDone.")
    text = "Look:\n\n![Wide \\[x\\]](PNG)\n\nDone."
    check("an export has a picture in the drawing's place", seen["text"] == text, seen["text"])
    picture = seen["pictures"][0]
    size = (picture["type"], picture["width"], picture["height"])
    check("it is a PNG, 800 wide at most", size == ("data:image/png", 800, 200), picture)
    seen = exported(
        "```svg live\n<svg width='90' height='60'><circle cx='45' cy='30' r='20' fill='var(--bad)'/></svg>\n```"
    )
    picture = seen["pictures"][0]
    check("a small one keeps its size", (picture["width"], picture["height"]) == (90, 60), picture)
    check(
        "it stands on white",
        picture["corner"] == WHITE and picture["middle"] != WHITE,
        picture,
    )
    for where, first, rest in (("a list", "- ", "  "), ("a quote", "> ", "> ")):
        lines = block.replace("\n", f"\n{rest}")
        seen = exported(f"{first}Look:\n{rest}{lines}\n{rest}Done.")["text"]
        text = f"{first}Look:\n{rest}\n{rest}![Wide \\[x\\]](PNG)\n{rest}\n{rest}Done."
        check(f"it stays inside {where}", seen == text, seen)
    lines = block.replace("\n", "\n   ")
    seen = exported(f"1. {lines}\n2. Next")["text"]
    check("it may start a list item", seen.startswith("1. ![Wide"), seen)
    for what, args in (
        ("a drawing over the limit", (block, 1000)),
        ("a drawing that can't be shown", ("```svg live\nnothing\n```",)),
        ("the drawing a reply was cut off in", (block.removesuffix("\n```"), 4_000_000, True)),
    ):
        check(f"{what} stays code", exported(*args) == {"text": args[0], "pictures": []})


def picture_of(page: Page) -> str:
    return page.locator(".aui-live img").first.evaluate(
        """image => {
            const canvas = document.createElement("canvas");
            canvas.width = 640;
            canvas.height = 120;
            canvas.getContext("2d").drawImage(image, 0, 0, 640, 120);
            return canvas.toDataURL();
        }"""
    )


def check_writing(page: Page, check: Checks) -> None:
    page.evaluate("text => window.__liveDrawing.stream(text, 12, 60)", FLOW)
    image = page.locator(".aui-live img").first
    image.wait_for(timeout = 15_000)
    page.wait_for_function("() => document.querySelector('.aui-live img')?.src")
    image.evaluate("element => { element.dataset.first = 'yes'; }")
    check(
        "a drawing is still while it is written",
        image.get_attribute("src").startswith("data:image/png"),
    )
    page.wait_for_function("() => !window.__liveDrawing.running()", timeout = 30_000)
    page.wait_for_function(
        "() => document.querySelector('.aui-live img')?.src.startsWith('data:image/svg+xml')"
    )
    check("one picture from start to end", image.get_attribute("data-first") == "yes")
    check("it is named after its title", image.get_attribute("alt") == "The way")


def check_buttons(page: Page, check: Checks) -> None:
    page.evaluate("texts => window.__liveDrawing.seed(texts)", [FLOW, OWN_COLOURS])
    block = page.locator(".aui-live").first
    image = block.locator("img")
    image.wait_for()
    card = page.locator(".aui-live").nth(1)
    white = (
        "element => getComputedStyle(element.closest('.bg-white') ?? document.body).backgroundColor"
    )
    check(
        "colours of its own stand on a white card",
        card.locator("img").evaluate(white) == "rgb(255, 255, 255)",
    )
    check("the eight colours stand on the page", image.evaluate("e => !e.closest('.bg-white')"))
    check("a drawing at rest has no Pause", card.get_by_role("button", name = "Pause").count() == 0)
    box = card.locator("img").bounding_box()
    check("it is as large as the model wants it", (box["width"], box["height"]) == (250, 150), box)

    first = picture_of(page)
    page.wait_for_timeout(300)
    check("the dots run", picture_of(page) != first)

    block.hover()
    block.get_by_role("button", name = "Pause").click()
    canvas = block.locator("canvas:visible")
    canvas.wait_for()
    inked = canvas.evaluate(
        """element => {
            const { data } = element.getContext("2d").getImageData(0, 0, element.width, element.height);
            let count = 0;
            for (let at = 3; at < data.length; at += 4) if (data[at] > 0) count += 1;
            return count;
        }"""
    )
    check("Pause covers it with the frame it shows", inked > 1000, inked)
    block.get_by_role("button", name = "Expand").click()
    page.locator(".aui-live-view").wait_for()
    sharp = canvas.evaluate(
        "e => [e.width, Math.min(e.clientWidth, (e.clientHeight * e.width) / e.height) * devicePixelRatio]"
    )
    check("the held frame is sharp in the full window too", sharp[0] >= sharp[1] > 700, sharp)
    page.keyboard.press("Escape")
    page.locator(".aui-live-view").wait_for(state = "detached")
    block.hover()
    block.get_by_role("button", name = "Play").click()
    canvas.wait_for(state = "hidden")
    check("Play uncovers it", image.evaluate("e => getComputedStyle(e).opacity") == "1")

    before = image.get_attribute("src")
    own = card.locator("img").get_attribute("src")
    page.get_by_role("button", name = "Theme").click()
    page.wait_for_function(
        "before => document.querySelector('.aui-live img').src !== before", arg = before
    )
    check("a new theme draws it again", True)
    check("a white card stays as it is", card.locator("img").get_attribute("src") == own)
    page.get_by_role("button", name = "Theme").click()
    page.wait_for_function(
        "before => document.querySelector('.aui-live img').src === before", arg = before
    )

    block.hover()
    block.get_by_role("button", name = "More actions").click()
    page.get_by_role("menuitem", name = "Code").click()
    show = page.get_by_role("button", name = "Show drawing")
    show.wait_for()
    check("Code shows the model's text", 'class="flow"' in page.locator("pre").first.inner_text())
    show.click()
    image.wait_for()


def check_expand(page: Page, check: Checks) -> None:
    block = page.locator(".aui-live").first
    image = block.locator("img")
    view = page.locator(".aui-live-view")
    expand = block.get_by_role("button", name = "Expand")
    focused = "() => document.activeElement?.getAttribute('aria-label') ?? document.activeElement?.className"

    def raise_it() -> None:
        block.hover()
        expand.click()
        view.wait_for()

    image.evaluate("element => { element.dataset.same = 'yes'; }")
    row = page.locator("[data-role=assistant]").first
    tall = "element => Math.round(element.getBoundingClientRect().height * 10) / 10"
    height = row.evaluate(tall)
    raise_it()
    size = view.evaluate(
        "e => { const box = e.getBoundingClientRect(); return [box.left, box.top, innerWidth - box.right, innerHeight - box.bottom]; }"
    )
    check("it fills the window below the title bar", size == [0, 40, 0, 0], size)
    check("it is a dialog with the drawing's name", view.get_attribute("aria-label") == "The way")
    check("the picture isn't made again", view.locator("img").get_attribute("data-same") == "yes")
    check(
        "its place in the reply stays", row.evaluate(tall) == height, (height, row.evaluate(tall))
    )
    composer = page.locator(".aui-composer-input").first
    check("the message box is out of reach", composer.evaluate("element => element.inert") is True)

    page.evaluate("() => window.__liveDrawing.addButton()")
    check(
        "a button underneath doesn't get the keyboard",
        view.evaluate("element => element.contains(document.activeElement)"),
        page.evaluate(focused),
    )
    page.keyboard.press("Escape")
    view.wait_for(state = "detached")
    check("Esc closes it", image.is_visible())
    check("the message box is back", composer.evaluate("element => element.inert") is False)
    check(
        "the keyboard goes back to where it was",
        page.evaluate(focused) == "Expand",
        page.evaluate(focused),
    )
    check("the picture is still the same", image.get_attribute("data-same") == "yes")

    raise_it()
    view.get_by_role("button", name = "Close").click()
    view.wait_for(state = "detached")
    raise_it()
    page.get_by_role("button", name = "Other page").click()
    view.wait_for(state = "detached")
    check("another page closes it", True)
    page.get_by_role("button", name = "Other page").click()


def check_details(page: Page, check: Checks) -> None:
    broken = "```svg live\n<svg><title>Cell</title><rect><text>Hi</text></rect></svg>\n```"
    page.evaluate("texts => window.__liveDrawing.seed(texts)", [f"{FLOW}\n\n{broken}"])
    reply = page.locator("[data-role=assistant]").last
    reply.hover()
    reply.get_by_role("button", name = "More", exact = True).click()
    # The time, which opens Response details.
    page.get_by_role("menuitem").first.click()
    section = page.locator("section", has = page.get_by_role("heading", name = "Live replies"))
    section.wait_for()
    rows = section.locator("div.grid > div").all_inner_texts()
    seen = [row.split("\n") for row in rows]
    check(
        "Response details names each drawing and how it ended",
        seen == [["Allowed", "Drawings"], ["The way", "Shown"], ["Cell", "Couldn't be drawn"]],
        seen,
    )
    page.keyboard.press("Escape")


def check_less_motion(page: Page, check: Checks) -> None:
    page.emulate_media(reduced_motion = "reduce")
    page.evaluate("texts => window.__liveDrawing.seed(texts)", [FLOW])
    block = page.locator(".aui-live").first
    page.wait_for_function(
        "() => document.querySelector('.aui-live img')?.src.startsWith('data:image/png')"
    )
    block.hover()
    block.get_by_role("button", name = "Play").click()
    page.wait_for_function(
        "() => document.querySelector('.aui-live img')?.src.startsWith('data:image/svg+xml')"
    )
    check("where the system asks for less motion it starts still, and Play moves it", True)


def main() -> int:
    vite = None
    if not _EXTERNAL:
        info(f"starting vite dev server on port {PORT}")
        vite = start_vite(PORT)
    check = Checks()
    try:
        wait_for_smoke_page(
            f"{BASE}/smoke-live-drawing.html", "smoke-live-drawing-main.tsx", proc = vite, info = info
        )
        with sync_playwright() as p:
            args = chromium_launch_args() if BROWSER == "chromium" else []
            browser = getattr(p, BROWSER).launch(headless = True, args = args)
            context = browser.new_context(viewport = {"width": 1100, "height": 900})
            context.add_init_script(GRAPHICS_CARD_INIT)
            context.route(
                re.compile(rf"^{re.escape(BASE)}/api/"),
                lambda route: route.fulfill(status = 200, content_type = "application/json", body = "{}"),
            )
            page = context.new_page()
            page.set_default_timeout(15_000)
            echo_browser_errors(page, info)
            page.goto(f"{BASE}/smoke-live-drawing.html", wait_until = "domcontentloaded")
            page.wait_for_function("() => Boolean(window.__liveDrawing)", timeout = 60_000)
            check_repairs(page, check)
            check_motion(page, check)
            check_exports(page, check)
            check_writing(page, check)
            check_buttons(page, check)
            check_expand(page, check)
            check_details(page, check)
            check_less_motion(page, check)
            browser.close()
    finally:
        if vite is not None:
            stop_process(vite)
            info("vite stopped")
    info(f"{check.failed} checks failed" if check.failed else "all checks passed")
    return 1 if check.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
