# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Every row of a table or chart must be in sight when a .pptx is opened, and tables that fit stay as drawn.

Run after npm ci and Playwright browser installation:
    python tests/studio/playwright_slide_tables.py chromium firefox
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
PAGE = "smoke-slide-tables.html"
PT = 12700
WIDTH_PT, HEIGHT_PT = 960, 540

A = "http://schemas.openxmlformats.org/drawingml/2006/main"
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
C = "http://schemas.openxmlformats.org/drawingml/2006/chart"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
RELS = "http://schemas.openxmlformats.org/package/2006/relationships"


def frame(height: int, body: str) -> str:
    return (
        f'<p:graphicFrame><p:xfrm><a:off x="{60 * PT}" y="{80 * PT}"/>'
        f'<a:ext cx="{600 * PT}" cy="{height * PT}"/></p:xfrm>'
        f"<a:graphic><a:graphicData>{body}</a:graphicData></a:graphic></p:graphicFrame>"
    )


def table(height: int, rows: list[list[str]], widths: list[int], row_height: int) -> str:
    grid = "".join(f'<a:gridCol w="{width * PT}"/>' for width in widths)
    body = "".join(
        f'<a:tr h="{row_height * PT}">'
        + "".join(
            f"<a:tc><a:txBody><a:p><a:r><a:t>{cell}</a:t></a:r></a:p></a:txBody></a:tc>"
            for cell in row
        )
        + "</a:tr>"
        for row in rows
    )
    return frame(height, f"<a:tbl><a:tblGrid>{grid}</a:tblGrid>{body}</a:tbl>")


def chart(title: str, values: int) -> str:
    def points(text: str) -> str:
        return "".join(f'<c:pt idx="{i}"><c:v>{text} {i + 1}</c:v></c:pt>' for i in range(values))

    return (
        f'<c:chartSpace xmlns:c="{C}" xmlns:a="{A}"><c:chart>'
        f"<c:title><c:tx><c:rich><a:p><a:r><a:t>{title}</a:t></a:r></a:p></c:rich></c:tx></c:title>"
        f"<c:plotArea><c:barChart><c:ser><c:cat><c:strRef><c:strCache>{points('Month')}</c:strCache>"
        f"</c:strRef></c:cat><c:val><c:numRef><c:numCache>{points('Sales')}</c:numCache></c:numRef>"
        "</c:val></c:ser></c:barChart></c:plotArea></c:chart></c:chartSpace>"
    )


BUDGET = [["Item", "What it pays for"]]
BUDGET += [[f"Item {n}", "Travel and hotel for two people, one week"] for n in range(1, 8)]
BUDGET += [["Total", "42,000"]]

# Inter's Cyrillic part loads only once such text is drawn.
RUSSIAN = [["Статья", "За что платим"]]
RUSSIAN += [
    [f"Статья {n}", "Командировка и гостиница для двух человек на одну неделю в большом городе"]
    for n in range(1, 8)
]
RUSSIAN += [["Итого", "42 000"]]

SLIDES = {
    "small": table(150, [["Name", "Hours"], ["Ann", "4"], ["Bo", "6"]], [300, 300], 50),
    "budget": table(200, BUDGET, [100, 500], 22),
    "taller rows": table(120, BUDGET, [100, 500], 24),
    "late font": table(230, RUSSIAN, [100, 500], 18),
    "long value": table(200, [[*row, "INV2024000123456789"] for row in BUDGET], [100, 430, 70], 22),
    "titled chart": 7,
    "long chart": 400,
}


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
        for n, shape in enumerate(SLIDES.values()):
            if isinstance(shape, int):
                pptx.writestr(f"ppt/charts/chart{n}.xml", chart("Sales by month", shape))
                pptx.writestr(
                    f"ppt/slides/_rels/slide{n}.xml.rels",
                    f'<Relationships xmlns="{RELS}"><Relationship Id="rId1" Type="{R}/chart" '
                    f'Target="../charts/chart{n}.xml"/></Relationships>',
                )
                shape = frame(300, f'<c:chart xmlns:c="{C}" r:id="rId1"/>')
            pptx.writestr(
                f"ppt/slides/slide{n}.xml",
                f'<p:sld xmlns:p="{P}" xmlns:a="{A}" xmlns:r="{R}"><p:cSld><p:spTree>{shape}'
                "</p:spTree></p:cSld></p:sld>",
            )
    return out.getvalue()


MEASURE = """async (index) => {
    const frames = () => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
    let slide;
    for (let tries = 0; tries < 200 && !slide; tries++) {
        slide = document.querySelector(`[data-index="${index}"]`);
        const last = [...document.querySelectorAll('[data-index]')].at(-1);
        if (!slide) last?.scrollIntoView();
        await frames();
    }
    const table = slide.querySelector('table');
    const box = table.parentElement;
    const face = box.parentElement.getBoundingClientRect();
    const toPt = 960 / face.width;
    const last = table.rows[table.rows.length - 1];
    const text = document.createRange();
    text.selectNodeContents(last);
    const bottom = () => (box.getBoundingClientRect().bottom - text.getBoundingClientRect().bottom) * toPt;
    const seen = bottom();
    box.scrollTop = box.scrollHeight;
    return {
        rows: table.rows.length,
        last: last.innerText.trim(),
        room: seen,
        roomScrolled: bottom(),
        scrolled: box.scrollTop > 0 && getComputedStyle(box).overflowY === 'auto',
        size: parseFloat(getComputedStyle(last.cells[0]).fontSize) * toPt,
        tableHeight: table.getBoundingClientRect().height * toPt,
        boxHeight: box.getBoundingClientRect().height * toPt,
        firstColumn: table.rows[0].cells[0].getBoundingClientRect().width * toPt,
        cut: [...table.querySelectorAll('td')].some((cell) => cell.scrollWidth > cell.clientWidth + 1),
    };
}"""


def slow_font(route) -> None:
    time.sleep(1)
    route.continue_()


def problems(name: str, shown: dict) -> list[str]:
    found = []
    visible = shown["room"] >= -1
    kept = abs(shown["size"] - 14) < 0.1
    if name == "long chart":
        if not (shown["scrolled"] and shown["roomScrolled"] >= -1):
            found.append("the last row cannot be reached")
        return found
    if not visible:
        found.append(f"the last row is {-shown['room']:.0f} pt below its box")
    if shown["scrolled"]:
        found.append("it scrolls although every row fits")
    if shown["cut"]:
        found.append("a value runs over its column")
    if name in ("small", "titled chart") and not kept:
        found.append(f"its text went from 14 to {shown['size']:.1f} pt")
    if name == "small" and abs(shown["firstColumn"] - 300) > 2:
        found.append("its columns moved")
    if name in ("small", "budget", "titled chart") and shown["boxHeight"] > 302:
        found.append("its box grew")
    if name == "taller rows" and abs(shown["boxHeight"] - 216) > 2:
        found.append(f"its box is {shown['boxHeight']:.0f} pt high, not the 216 of its rows")
    if shown["size"] < 6.9:
        found.append(f"its text is {shown['size']:.1f} pt")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("engines", nargs = "*", default = ["chromium"])
    args = parser.parse_args()
    port = int(os.environ.get("PW_PORT", "5447"))
    server = start_vite(port)
    failures = []
    try:
        url = f"http://127.0.0.1:{port}/{PAGE}"
        wait_for_smoke_page(url, "/smoke-slide-tables-main.tsx", proc = server)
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
                            page.locator("[data-index] table").first.wait_for()
                            page.wait_for_timeout(1500)
                            for index, name in enumerate(SLIDES):
                                shown = page.evaluate(MEASURE, index)
                                print(engine, width, opening, name, shown, flush = True)
                                where = f"{engine} {width}px, {name}"
                                failures += [f"{where}: {p}" for p in problems(name, shown)]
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
    print("PASS: every row in sight", flush = True)


if __name__ == "__main__":
    main()
