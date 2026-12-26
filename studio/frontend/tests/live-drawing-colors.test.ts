// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Which drawings get a white card. Colours in a style sheet are read by the browser, so not here. */

import assert from "node:assert/strict";
import { test } from "node:test";
import { DOMParser } from "@xmldom/xmldom";

import { needsWhite } from "../src/features/chat/live/drawing-style.ts";
import type { Drawing } from "../src/features/chat/live/drawing-svg.ts";

Object.assign(globalThis, { CSS: { supports: (_: string, word: string) => /^(?:white|black|orange)$/.test(word) } });

function onWhite(content: string): boolean {
  const source = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 300">${content}</svg>`;
  const svg = new DOMParser().parseFromString(source, "image/svg+xml").documentElement as unknown as Element;
  const drawing: Drawing = { svg, viewBox: [0, 0, 640, 300], width: 640 };
  return needsWhite(drawing);
}

test("a drawing stands on white only if a dark page would hide a part of it", () => {
  const cases: [content: string, white: boolean][] = [
    // Dark lines and text with nothing of the drawing's own behind them.
    ['<path d="M0 0h9" stroke="#222"/>', true],
    ['<text x="9" y="9" fill="black">a</text>', true],
    ['<g style="stroke: rgb(20 20 30)"><path d="M0 0h9"/></g>', true],
    // The page's text on a light box.
    ['<rect x="0" y="0" width="90" height="40" fill="#e3f2fd"/><text x="45" y="20">a</text>', true],
    ['<circle cx="50" cy="50" r="40" fill="white"/><text x="50" y="50">a</text>', true],
    // The same with a colour for the text, or with the text beside it.
    ['<rect x="0" y="0" width="90" height="40" fill="#e3f2fd"/><text x="45" y="20" fill="#123">a</text>', false],
    ['<rect x="0" y="0" width="90" height="40" fill="#e3f2fd"/><text x="120" y="20">a</text>', false],
    // A picture: dark eyes on an orange cat.
    ['<circle cx="50" cy="50" r="40" fill="orange"/><circle cx="40" cy="40" r="4" fill="#222"/>', false],
    // Studio's colours, and what a mask says about what to show.
    ['<rect width="90" height="40" fill="var(--surface)" stroke="var(--line)"/><text x="45" y="20">a</text>', false],
    ['<mask id="m"><rect width="9" height="9" fill="black"/></mask><path d="M0 0h9" mask="url(#m)"/>', false],
  ];
  for (const [content, white] of cases) assert.equal(onWhite(content), white, content);
});
