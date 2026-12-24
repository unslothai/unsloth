// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { blinkOffscreen, surface2D } from "../src/features/holiday/canvas-2d.ts";

const CHROME =
  "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36";
const HEADLESS =
  "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) HeadlessChrome/140.0.0.0 Safari/537.36";
const EDGE = `${CHROME} Edg/140.0.0.0`;
const SAFARI =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15";
const WEBKITGTK =
  "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/2.46 Safari/605.1.15";

test("Blink canvases (Chrome, headless Chrome, Edge / WebView2) draw through an OffscreenCanvas; WebKit keeps the canvas", () => {
  for (const ua of [CHROME, HEADLESS, EDGE]) assert.equal(blinkOffscreen(ua, true, true), true, ua);
  for (const ua of [SAFARI, WEBKITGTK]) assert.equal(blinkOffscreen(ua, true, true), false, ua);
  assert.equal(blinkOffscreen(CHROME, false, true), false, "no transferControlToOffscreen");
  assert.equal(blinkOffscreen(CHROME, true, false), false, "no 2D OffscreenCanvas context");
});

test("the snow and ember canvases size and draw through surface2D, not the <canvas> Chromium re-uploads every frame", () => {
  for (const file of ["snow-engine.ts", "fireside-embers.ts"]) {
    const src = readFileSync(new URL(`../src/features/holiday/${file}`, import.meta.url), "utf8");
    assert.match(src, /surface2D\(canvas\)/, `${file} no longer draws through surface2D`);
    // A 2D context taken from the canvas itself (only the snow's WebGL path may use getContext on it).
    assert.doesNotMatch(src, /canvas\.getContext\("2d"\)/, `${file} draws on the <canvas> again`);
    assert.doesNotMatch(src, /canvas\.(width|height) = /, `${file} sizes the <canvas> instead of its buffer`);
  }
});

test("a second engine on the same canvas reuses its surface instead of asking a transferred element again", () => {
  let asked = 0;
  const ctx = {};
  const canvas = {
    width: 0,
    height: 0,
    getContext: () => {
      asked += 1;
      if (asked > 1) throw new Error("InvalidStateError: control was transferred");
      return ctx;
    },
  } as unknown as HTMLCanvasElement;
  const first = surface2D(canvas);
  const second = surface2D(canvas);
  assert.ok(first && second);
  assert.equal(second, first);
  assert.equal(asked, 1);
});
