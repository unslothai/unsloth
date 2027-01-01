// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { pause } from "../src/components/file-viewer/file-text.ts";
import * as geometry from "../src/features/images/edit-bar/edit-geometry.ts";
import * as imageFit from "../src/lib/image-fit.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type FakeBlob = { type: string; quality?: number; size: number };
type Drawn = { picture: unknown; redrawn: boolean };
type Tools = {
  toPng: (canvas: unknown) => Promise<string>;
  toDataUrl: (canvas: unknown) => Promise<string>;
  vanishesOnWhite: (picture: unknown) => boolean;
  flattened: (picture: unknown) => unknown;
  onWhite: (picture: unknown) => unknown;
  erasedFrom: (picture: unknown, edited: unknown, strokes: object[]) => Promise<Drawn>;
  extendedFrom: (picture: unknown, edited: unknown, box: object) => Promise<Drawn | null>;
  cutKeyBackground: (picture: unknown, edited: unknown, key: object) => Promise<Drawn | null>;
};

const page = (written: string[] = ["image/png", "image/webp", "image/jpeg"], pngSize = 9, pixel = [255, 255, 255, 255]) => {
  const filled: unknown[] = [];
  const canvas = (width = 24, height = 24) => ({
    width,
    height,
    getContext: () =>
      new Proxy({} as Record<string, unknown>, {
        get: (own, name: string) =>
          name === "getImageData"
            ? (_x: number, _y: number, w: number, h: number) => ({
                data: Uint8ClampedArray.from({ length: w * h * 4 }, (_, i) => pixel[i % 4]),
                width: w,
                height: h,
              })
            : name === "fillRect"
              ? () => filled.push(own.fillStyle)
              : (own[name] ?? (() => undefined)),
      }),
    toDataURL: () => {
      throw new Error("this stops the page");
    },
    toBlob: (done: (blob: FakeBlob) => void, type: string, quality?: number) => {
      const made = written.includes(type) ? type : "image/png";
      setImmediate(() => done({ type: made, quality, size: made === "image/png" ? pngSize : 9 }));
    },
  });
  Object.assign(globalThis, { document: { createElement: () => canvas() } });
  const blobToDataUrl = async ({ type, quality, size }: FakeBlob) => `data:${type};${type === "image/png" ? "" : quality},`.padEnd(size, "x");
  const tools = loadWithStubs<Tools>(new URL("../src/features/images/edit-bar/edit-canvas.ts", import.meta.url), {
    "@/components/file-viewer/file-text": { pause },
    "@/lib/image-fit": { ...imageFit, blobToDataUrl },
    "./edit-geometry": geometry,
  });
  return { tools, canvas, filled };
};

test("a picture is encoded beside the page, with the same formats and qualities as before", async () => {
  const { tools, canvas } = page();
  assert.equal(await tools.toPng(canvas()), "data:image/png;,");
  assert.equal(await tools.toDataUrl(canvas()), "data:image/png;,");
  const big = 31 * 1024 * 1024;
  const large = page(undefined, big);
  assert.equal(await large.tools.toDataUrl(large.canvas()), "data:image/webp;0.95,");
  const safari = page(["image/png", "image/jpeg"], big);
  assert.equal(await safari.tools.toDataUrl(safari.canvas()), "data:image/jpeg;0.95,");
});

test("the page can answer during the last step of an edit", async () => {
  const { tools, canvas } = page();
  const turnsOf = async (step: () => unknown) => {
    let [turns, running] = [0, true];
    const turn = () => {
      turns += 1;
      if (running) setImmediate(turn);
    };
    setImmediate(turn);
    assert.ok(await step());
    running = false;
    return turns;
  };
  const stroke = { color: "#000", width: 0.1, points: [{ x: 0.5, y: 0.5 }] };
  assert.ok((await turnsOf(() => tools.erasedFrom(canvas(), canvas(12, 12), [stroke]))) >= 3);
  assert.ok((await turnsOf(() => tools.extendedFrom(canvas(), canvas(12, 12), geometry.grownBox(24, 24, 2)))) >= 2);
  const [key] = geometry.KEY_COLORS;
  const backdrop = { ...key, strength: () => 100 };
  assert.ok((await turnsOf(() => tools.cutKeyBackground(canvas(), canvas(12, 12), backdrop))) >= 1);
});

test("a light logo without a background goes on black, a dark one and marks stay on white", async () => {
  const stroke = { color: "#000", width: 0.1, points: [{ x: 0.5, y: 0.5 }] };
  for (const [pixel, backdrop] of [
    [[255, 255, 255, 60], "#000"],
    [[20, 20, 20, 60], "#fff"],
    [[255, 255, 255, 0], "#fff"],
  ] as const) {
    const { tools, canvas, filled } = page(undefined, undefined, [...pixel]);
    const first = async (step: () => unknown) => {
      filled.length = 0;
      await step();
      return filled[0];
    };
    assert.equal(await first(() => tools.erasedFrom(canvas(), canvas(12, 12), [stroke])), backdrop);
    assert.equal(await first(() => tools.extendedFrom(canvas(), canvas(12, 12), geometry.grownBox(24, 24, 2))), backdrop);
    assert.equal(await first(() => tools.flattened(canvas())), backdrop);
    assert.equal(await first(() => tools.onWhite(canvas())), "#fff");
  }
});

test("a JPEG gets black behind a cut-out only where white would hide it", () => {
  for (const [pixel, hidden] of [
    [[255, 255, 255, 255], true],
    [[250, 244, 236, 60], true],
    [[215, 210, 205, 255], false],
    [[20, 20, 20, 255], false],
    [[255, 255, 255, 0], false],
  ] as const) {
    const { tools, canvas } = page(undefined, undefined, [...pixel]);
    assert.equal(tools.vanishesOnWhite(canvas()), hidden, String(pixel));
  }
  const src = readSrc("features/images/images-page.tsx");
  assert.match(src, /original\[25\] === 6 && vanishesOnWhite\(el\) \? "#000000" : "#ffffff"/);
});
