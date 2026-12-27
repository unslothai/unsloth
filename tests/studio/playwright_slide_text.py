# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Every line of a slide's text must be in sight when a .pptx is opened, and text with room keeps its size.

Run after npm ci and Playwright browser installation:
    python tests/studio/playwright_slide_text.py chromium firefox
"""

from __future__ import annotations

import argparse
import io
import os
import time
import zipfile

from playwright.sync_api import sync_playwright

from _playwright_robust import start_vite, stop_process, wait_for_smoke_page

NAV_TIMEOUT_MS = 90_000
PAGE = "smoke-slide-text.html"
PT = 12700
WIDTH_PT, HEIGHT_PT = 960, 540

A = "http://schemas.openxmlformats.org/drawingml/2006/main"
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
RELS = "http://schemas.openxmlformats.org/package/2006/relationships"


def shape(
    lines,
    size,
    frame = None,
    placeholder = "",
    turn = 0,
):
    paragraphs = "".join(
        f'<a:p><a:r><a:rPr sz="{size * 100}"/><a:t>{line}</a:t></a:r></a:p>' for line in lines
    )
    place = ""
    if frame:
        x, y, w, h = (value * PT for value in frame)
        place = f'<a:xfrm rot="{turn * 60000}"><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>'
    kind = f'<p:ph type="{placeholder}"/>' if placeholder else ""
    return (
        f"<p:sp><p:nvSpPr><p:nvPr>{kind}</p:nvPr></p:nvSpPr><p:spPr>{place}</p:spPr>"
        f"<p:txBody>{paragraphs}</p:txBody></p:sp>"
    )


def points(name, count):
    return [f"{name} point {n}" for n in range(1, count + 1)]


HEADING = "A long heading that needs several lines on this slide because it says everything at once"
# Inter's Cyrillic part loads only once such text is drawn.
RUSSIAN = ["Командировка и гостиница для двух человек на одну неделю в большом городе"] * 6

LINK = "https://example.org/a-link/withalongpathandnothingtobreakitbefore/theendoftheslide"

# name: the size its text was given, and its shape
SLIDES = [
    {
        "full": (18, shape(points("Left", 12), 18, (40, 90, 400, 260))),
        "room": (18, shape(points("Right", 5), 18, (500, 90, 400, 260))),
    },
    {
        "title": (48, shape([HEADING], 48, placeholder = "title")),
        "body": (18, shape(points("Body", 30), 18, placeholder = "body")),
    },
    {
        "turned": (18, shape(points("Turned", 12), 18, (280, 140, 400, 260), turn = 90)),
        "stale frame": (18, shape(points("Note", 4), 18, (40, 20, 200, 5))),
        "link": (18, shape([LINK], 18, (700, 20, 200, 120))),
    },
    {
        "late font": (24, shape(RUSSIAN, 24, (40, 60, 500, 330))),
        "deck shrank it": (40, shape(points("Reference", 24), 40, (560, 60, 380, 420))),
    },
    {
        "turned room": (18, shape(["Side"] * 32, 18, (444, 20, 72, 960), turn = 90)),
        "turned back room": (18, shape(["Side"] * 32, 18, (444, -440, 72, 960), turn = 270)),
        "upside down": (18, shape(points("Under", 24), 18, (700, 300, 200, 200), turn = 180)),
        "turned off the side": (18, shape(points("Edge", 24), 18, (100, 200, 200, 150), turn = 90)),
    },
]


def deck() -> bytes:
    out = io.BytesIO()
    ids = "".join(f'<p:sldId id="{256 + n}" r:id="rId{n}"/>' for n in range(len(SLIDES)))
    rels = "".join(
        f'<Relationship Id="rId{n}" Type="{R}/slide" Target="slides/slide{n}.xml"/>'
        for n in range(len(SLIDES))
    )
    with zipfile.ZipFile(out, "w") as pptx:
        pptx.writestr(
            "ppt/presentation.xml",
            f'<p:presentation xmlns:p="{P}" xmlns:r="{R}"><p:sldIdLst>{ids}</p:sldIdLst>'
            f'<p:sldSz cx="{WIDTH_PT * PT}" cy="{HEIGHT_PT * PT}"/></p:presentation>',
        )
        pptx.writestr(
            "ppt/_rels/presentation.xml.rels",
            f'<Relationships xmlns="{RELS}">{rels}</Relationships>',
        )
        for n, shapes in enumerate(SLIDES):
            pptx.writestr(
                f"ppt/slides/slide{n}.xml",
                f'<p:sld xmlns:p="{P}" xmlns:a="{A}"><p:cSld><p:spTree>'
                f"{''.join(xml for _, xml in shapes.values())}</p:spTree></p:cSld></p:sld>",
            )
    return out.getvalue()


MEASURE = """async ([root, index]) => {
    const frames = () => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
    const find = (n) => [...document.querySelectorAll(`[data-index="${n}"]`)].find((slide) =>
        Boolean(slide.closest('.attachment-card-preview')) === (root === 'card'));
    for (let n = find(index) ? index : 0; n <= index; n++) {
        for (let tries = 0; tries < 200 && !find(n); tries++) await frames();
        find(n).scrollIntoView();
    }
    await frames();
    await document.fonts.ready;
    await frames();
    const face = find(index).firstElementChild.firstElementChild;
    const toPt = 960 / face.offsetWidth;
    return [...face.children].map((box) => {
        const lines = [...box.querySelectorAll('p')].flatMap((p) => {
            const text = document.createRange();
            text.selectNodeContents(p);
            return [...text.getClientRects()].map((line) => {
                let { top, bottom, left, right } = line;
                for (let around = p.parentElement; around !== face.parentElement; around = around.parentElement) {
                    if (getComputedStyle(around).overflowY === 'visible') continue;
                    const edge = around.getBoundingClientRect();
                    [top, bottom] = [Math.max(top, edge.top), Math.min(bottom, edge.bottom)];
                    [left, right] = [Math.max(left, edge.left), Math.min(right, edge.right)];
                }
                return Math.min((bottom - top) / line.height, (right - left) / line.width);
            });
        });
        const first = box.firstElementChild;
        const last = box.lastElementChild;
        return {
            text: box.innerText.split('\\n')[0],
            lines: lines.length,
            seen: lines.filter((share) => share > 0.9).length,
            size: parseFloat(getComputedStyle(first).fontSize) * toPt,
            wide: Math.max(...[...box.children].map((p) => p.scrollWidth - p.clientWidth)) * toPt,
            over: (last.offsetTop + last.offsetHeight - first.offsetTop - box.clientHeight) * toPt,
        };
    });
}"""


def slow_font(route) -> None:
    time.sleep(1)
    route.continue_()


def problems(name: str, given: int, shown: dict) -> list[str]:
    found = []
    share = shown["size"] / given
    if shown["seen"] < shown["lines"]:
        found.append(f"only {shown['seen']} of {shown['lines']} lines can be seen")
    if name.endswith("room") and abs(share - 1) > 0.01:
        found.append(f"its text went from {given} to {shown['size']:.1f} pt")
    if name in ("stale frame", "upside down") and abs(share - 0.6) > 0.01:
        found.append(f"its text is at {share:.0%}, not 60%")
    if name in ("full", "title", "turned", "late font") and shown["over"] > 4:
        found.append(f"it runs {shown['over']:.0f} pt out of its box")
    if name == "link" and shown["wide"] > 4:
        found.append(f"it is {shown['wide']:.0f} pt wider than its box")
    if share < 0.24:
        found.append(f"its text shrank to {share:.0%}")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("engines", nargs = "*", default = ["chromium"])
    args = parser.parse_args()
    port = int(os.environ.get("PW_PORT", "5448"))
    server = start_vite(port)
    failures = []
    try:
        url = f"http://127.0.0.1:{port}/{PAGE}"
        wait_for_smoke_page(url, "/smoke-slide-text-main.tsx", proc = server)
        with sync_playwright() as pw:
            for engine in args.engines:
                browser = getattr(pw, engine).launch()
                try:
                    for width in (560, 1100):
                        page = browser.new_page(viewport = {"width": width, "height": 800})
                        page.set_default_timeout(NAV_TIMEOUT_MS)
                        page.route("**/inter-cyrillic-*", slow_font)
                        page.goto(url, wait_until = "domcontentloaded", timeout = NAV_TIMEOUT_MS)
                        sizes = []
                        for opening in ("first", "second"):
                            page.locator("input[type=file]").set_input_files(
                                {
                                    "name": "deck.pptx",
                                    "mimeType": "application/zip",
                                    "buffer": deck(),
                                }
                            )
                            page.locator("[data-index]").nth(1).wait_for()
                            for root, index in [
                                ("card", 0),
                                *(("viewer", n) for n in range(len(SLIDES))),
                            ]:
                                boxes = page.evaluate(MEASURE, [root, index])
                                for (name, (given, _)), shown in zip(
                                    SLIDES[index].items(), boxes, strict = True
                                ):
                                    print(engine, width, opening, root, name, shown, flush = True)
                                    where = f"{engine} {width}px, {root}, {name}"
                                    failures += [
                                        f"{where}: {p}" for p in problems(name, given, shown)
                                    ]
                                    if name == "late font":
                                        sizes.append(round(shown["size"], 1))
                        if sizes[0] != sizes[1]:
                            failures.append(
                                f"{engine} {width}px, late font: its text is {sizes[0]} pt, "
                                f"and {sizes[1]} pt once the font is there"
                            )
                        page.close()
                finally:
                    browser.close()
    finally:
        stop_process(server)
    assert not failures, "\n".join(failures)
    print("PASS: every line in sight", flush = True)


if __name__ == "__main__":
    main()
