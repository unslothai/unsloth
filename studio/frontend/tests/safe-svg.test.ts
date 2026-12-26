// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { DOMParser as XmlDomParser } from "@xmldom/xmldom";

import { safeSvg } from "../src/lib/safe-svg.ts";

const parser = new XmlDomParser() as unknown as DOMParser;
const drawing = (inside: string, attributes = "") =>
  `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 9 9"${attributes}>${inside}</svg>`;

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
