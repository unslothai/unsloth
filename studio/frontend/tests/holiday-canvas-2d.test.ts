// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  resetSoftwareCompositing,
  SOFTWARE_OVERRIDE_GLOBAL,
} from "../src/features/chat-background/software-compositing.ts";
import { blinkOffscreen, surface2D } from "../src/features/holiday/canvas-2d.ts";
import { dotPainter } from "../src/features/holiday/fireside-embers.ts";

const CHROME =
  "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36";
const HEADLESS =
  "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) HeadlessChrome/140.0.0.0 Safari/537.36";
const EDGE = `${CHROME} Edg/140.0.0.0`;
const SAFARI =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15";
const FIREFOX = "Mozilla/5.0 (X11; Linux x86_64; rv:145.0) Gecko/20100101 Firefox/145.0";
const WEBKITGTK =
  "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/2.46 Safari/605.1.15";

test("Blink canvases (Chrome, headless Chrome, Edge / WebView2) can draw through an OffscreenCanvas; WebKit keeps the canvas", () => {
  for (const ua of [CHROME, HEADLESS, EDGE]) assert.equal(blinkOffscreen(ua, true, true), true, ua);
  for (const ua of [SAFARI, WEBKITGTK]) assert.equal(blinkOffscreen(ua, true, true), false, ua);
  assert.equal(blinkOffscreen(CHROME, false, true), false, "no transferControlToOffscreen");
  assert.equal(blinkOffscreen(CHROME, true, false), false, "no 2D OffscreenCanvas context");
});

/** How a canvas was used on a page the CPU (`software`) or a GPU draws, and whether that was asked at all. */
function drawnOn(userAgent: string, software: boolean): { offscreen: boolean; handedOff: number; asked: boolean } {
  const scope = globalThis as Record<string, unknown>;
  const agent = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  Object.defineProperty(globalThis, "navigator", { value: { userAgent }, configurable: true });
  scope.OffscreenCanvasRenderingContext2D = class {};
  let asked = false;
  Object.defineProperty(globalThis, SOFTWARE_OVERRIDE_GLOBAL, {
    get: () => {
      asked = true;
      return software;
    },
    configurable: true,
  });
  resetSoftwareCompositing();
  let handedOff = 0;
  try {
    const surface = surface2D({
      getContext: () => ({}),
      transferControlToOffscreen: () => {
        handedOff += 1;
        return { getContext: () => ({}) };
      },
    } as unknown as HTMLCanvasElement);
    assert.ok(surface);
    return { offscreen: surface.offscreen, handedOff, asked };
  } finally {
    if (agent) Object.defineProperty(globalThis, "navigator", agent);
    delete scope.OffscreenCanvasRenderingContext2D;
    delete scope[SOFTWARE_OVERRIDE_GLOBAL];
    resetSoftwareCompositing();
  }
}

test("the window-wide canvas is handed off only where that saves a copy, since the hand-off keeps extra buffers", () => {
  for (const ua of [CHROME, HEADLESS, EDGE]) {
    assert.deepEqual(drawnOn(ua, true), { offscreen: true, handedOff: 1, asked: true });
    assert.deepEqual(drawnOn(ua, false), { offscreen: false, handedOff: 0, asked: true });
  }
  for (const ua of [SAFARI, WEBKITGTK, FIREFOX])
    for (const software of [true, false])
      assert.deepEqual(drawnOn(ua, software), { offscreen: false, handedOff: 0, asked: false }, ua);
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

test("an ember dot has the size, light and one-pixel edge of a filled circle", () => {
  const seen: { inner: number; outer: number; stops: [number, string][] }[] = [];
  let transform: number[] = [];
  let box: number[] = [];
  const ctx = {
    globalAlpha: 1,
    fillStyle: null as unknown,
    createRadialGradient: (x0: number, y0: number, inner: number, x1: number, y1: number, outer: number) => {
      assert.deepEqual([x0, y0, x1, y1], [0, 0, 0, 0]);
      const made = { inner, outer, stops: [] as [number, string][] };
      seen.push(made);
      return Object.assign(made, { addColorStop: (at: number, value: string) => made.stops.push([at, value]) });
    },
    setTransform: (...values: number[]) => {
      transform = values;
    },
    fillRect: (...values: number[]) => {
      box = values;
    },
  };
  const paint = dotPainter(ctx as never);
  for (const radius of [0.15, 0.3, 0.45, 0.6, 0.9, 1.2, 1.65, 3, 5.28, 9.6]) {
    paint(10, 20, radius, 0.5, 0.4);
    const { inner, outer, stops } = ctx.fillStyle as (typeof seen)[number];
    const [scale, , , scaleY, x, y] = transform;
    assert.deepEqual([scaleY, x, y], [scale, 10, 20]);
    if (radius >= 0.6) assert.equal(ctx.globalAlpha, 0.4);
    assert.ok(Math.abs(scale - 1) < 0.026 && inner >= 0 && Math.abs(outer - inner - 1) < 1e-9);
    // Full inside `inner`, then linear to nothing at `outer`: the volume of that cone stump is the light it gives.
    const light = (Math.PI / 3) * (inner * inner + inner * outer + outer * outer) * scale * scale * (ctx.globalAlpha / 0.4);
    assert.ok(Math.abs(light / (Math.PI * radius * radius) - 1) < 1e-9, `${radius}`);
    assert.equal(stops.length, 2);
    assert.match(stops[0][1], /^rgb\(255,\d+,\d+\)$/);
    assert.equal(stops[1][1], stops[0][1].replace("rgb(", "rgba(").replace(")", ",0)"));
    assert.deepEqual(box, [-outer, -outer, outer * 2, outer * 2]);
  }
});

test("hours of embers make no new gradients: each size and shade is made once", () => {
  let made = 0;
  const ctx = {
    createRadialGradient: () => {
      made += 1;
      return { addColorStop: () => {} };
    },
    setTransform: () => {},
    fillRect: () => {},
  };
  const paint = dotPainter(ctx as never);
  const frame = () => {
    for (let size = 0.6; size < 10; size *= 1.013)
      for (let age = 0; age < 1; age += 0.007) paint(0, 0, size, age, 1);
  };
  frame();
  const first = made;
  assert.ok(first < 4_000, `${first} gradients`);
  frame();
  assert.equal(made, first);
});
