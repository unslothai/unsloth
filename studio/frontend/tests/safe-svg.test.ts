// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { DOMParser as XmlDomParser } from "@xmldom/xmldom";

import { safeSvg } from "../src/lib/safe-svg.ts";

const parser = new XmlDomParser() as unknown as DOMParser;
const drawing = (inside: string, attributes = "") =>
  `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 9 9"${attributes}>${inside}</svg>`;

test("a drawing keeps its picture, whatever its labels say", () => {
  for (const source of [
    drawing('<rect width="9" height="9"/><text>Conductance = 0.5 S</text>'),
    drawing('<g aria-label="Conductance = 0.5 S"><circle r="2"/></g>'),
    drawing('<text>JavaScript: 40%, &lt;script&gt; and &lt;iframe&gt; tags</text>'),
    drawing('<g data-language="javascript: 40%"/><desc>onclick = a handler</desc>'),
    drawing('<a href="https://unsloth.ai"><text>Docs</text></a><use xlink:href="#dot"/>'),
    drawing('<path d="M0 0h9"><animate attributeName="d" values="M0 0h9;M0 0h3" dur="1s"/></path>'),
  ]) {
    assert.equal(safeSvg(source, parser), source);
  }
});

test("the XML line goes, and the rest stays as it was written", () => {
  const rest = `<!DOCTYPE svg>\n${drawing("<circle r='2'/>")}\n`;
  assert.equal(safeSvg(`\n<?xml version="1.0" encoding="UTF-8"?>\n${rest}`, parser), rest);
});

test("a drawing that could run code or show another page is refused", () => {
  for (const source of [
    drawing("<script>alert(1)</script>"),
    drawing("<g><SCRIPT href='a.js'/></g>"),
    drawing('<svg:script xmlns:svg="http://www.w3.org/2000/svg">alert(1)</svg:script>'),
    drawing('<rect onclick="alert(1)"/>'),
    drawing("", ' onload = "alert(1)"'),
    drawing('<a href="javascript:alert(1)"><text>x</text></a>'),
    drawing('<a xlink:href=" JavaScript:alert(1)"><text>x</text></a>'),
    drawing('<a href="java&#10;script&#58;alert(1)"><text>x</text></a>'),
    drawing('<a><set attributeName="href" to="javascript:alert(1)"/></a>'),
    drawing('<a><animate attributeName="href" values="#a; javascript:alert(1)"/></a>'),
    drawing('<foreignObject><p xmlns="http://www.w3.org/1999/xhtml">x</p></foreignObject>'),
    drawing('<iframe xmlns="http://www.w3.org/1999/xhtml" src="https://unsloth.ai"/>'),
    drawing('<embed xmlns="http://www.w3.org/1999/xhtml" src="a.svg"/>'),
    drawing('<object xmlns="http://www.w3.org/1999/xhtml" data="a.svg"/>'),
  ]) {
    assert.equal(safeSvg(source, parser), null, source);
  }
});

test("nothing is shown for what a browser would show as a broken image", () => {
  // xmldom repairs broken XML or only logs it. Browsers answer with one of these documents.
  const broken = drawing("<text>R1 & R2</text>");
  for (const report of [
    '<parsererror xmlns="http://www.mozilla.org/newlayout/xml/parsererror.xml">not well-formed</parsererror>',
    drawing('<parsererror xmlns="http://www.w3.org/1999/xhtml">error on line 1</parsererror>'),
  ]) {
    const browser = { parseFromString: () => parser.parseFromString(report, "image/svg+xml") };
    assert.equal(safeSvg(broken, browser), null);
  }
  assert.equal(safeSvg('<svg viewBox="0 0 9 9"><circle r="2"/></svg>', parser), null);
  assert.equal(safeSvg('<circle xmlns="http://www.w3.org/2000/svg" r="2"/>', parser), null);
});
