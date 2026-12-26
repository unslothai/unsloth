// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { createFontRepaint } from "../src/features/chat/letter-tile-fonts.ts";
import { readSrc } from "./helpers/kit.ts";

// The module needs Vite env, so the hash is mirrored and pinned to the source.
const src = readSrc("features/chat/api-provider-logo.tsx");
function color(name: string): { l: number; h: number } {
  let hash = 0x811c9dc5;
  for (const ch of name.toLowerCase()) {
    hash = Math.imul(hash ^ ch.charCodeAt(0), 0x01000193);
  }
  hash ^= hash >>> 16;
  hash = Math.imul(hash, 0x85ebca6b);
  hash ^= hash >>> 13;
  hash = Math.imul(hash, 0xc2b2ae35);
  hash ^= hash >>> 16;
  const h = hash >>> 0;
  return { l: 0.52 + ((h >>> 20) % 4) * 0.04, h: h % 360 };
}

test("letter tiles take a hue anywhere on the wheel, stable per name", () => {
  assert.match(src, /hash = Math\.imul\(hash, 0x85ebca6b\);/);
  assert.match(
    src,
    /const lightness = 0\.52 \+ \(\(h >>> 20\) % 4\) \* 0\.04;/,
  );
  assert.match(
    src,
    /return `oklch\(\$\{lightness\.toFixed\(2\)\} 0\.15 \$\{h % 360\}\)`;/,
  );
  const counts = new Array(6).fill(0);
  for (let i = 0; i < 600; i++) {
    const { l, h } = color(`model-${i}-GGUF`);
    counts[Math.floor(h / 60)]++;
    assert.ok(l >= 0.52 && l <= 0.64, `lightness ${l}`);
  }
  for (const c of counts) {
    assert.ok(c > 66 && c < 134, `uneven bands: ${counts.join(", ")}`);
  }
  assert.deepEqual(color("flint-GGUF"), color("FLINT-gguf"));
});

test("the tile redraws once fonts load and when it resizes", () => {
  assert.match(
    src,
    /createFontRepaint\(\(\) => \{[\s\S]*?queueTile\(canvas, true\)/,
  );
  assert.match(
    src,
    /new ResizeObserver\(\(entries\) => \{[\s\S]*?queueTile\(entry\.target/,
  );
});

test("tiles paint in one batch, reading layout before any canvas resize", () => {
  assert.match(src, /queueMicrotask\(flushTiles\)/);
  const flush = src.slice(
    src.indexOf("function flushTiles"),
    src.indexOf("function observeTileSize"),
  );
  assert.ok(flush.indexOf("offsetWidth") < flush.indexOf("canvas.width ="));
  assert.ok(
    flush.indexOf("getComputedStyle") < flush.indexOf("canvas.width ="),
  );
});

// WebKitGTK: `ready` stays resolved from the first load while a later font is still loading.
function webkitFonts(loadMs: number) {
  const asked: string[] = [];
  const fonts = {
    status: "loading" as FontFaceSetLoadStatus,
    ready: Promise.resolve() as unknown as FontFaceSet["ready"],
    load: (font: string, text?: string) => {
      asked.push(`${text}|${font}`);
      return new Promise<FontFace[]>((resolve) => {
        setTimeout(() => {
          fonts.status = "loaded";
          resolve([]);
        }, loadMs);
      });
    },
  };
  return { fonts, asked };
}

test("a font that is still loading never keeps the page from its other work", async () => {
  const { fonts, asked } = webkitFonts(20);
  const drawn = [
    { family: "Inter", letter: "M" },
    { family: "Inter", letter: "M" },
  ];
  let paints = 0;
  const paint = () => {
    paints += 1;
    assert.ok(paints < 1000, "repainting without end");
    wait(fonts, drawn);
  };
  const wait = createFontRepaint(paint);
  paint();
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(paints, 1, "no repaint before the font is there");
  await new Promise((resolve) => setTimeout(resolve, 60));
  assert.equal(paints, 2, "one repaint once it is");
  assert.deepEqual(asked, ["M|600 16px Inter"]);
});

test("a font that fails to load, or never reads as loaded, is waited for once", async () => {
  let loads = 0;
  let paints = 0;
  const fonts = {
    status: "loading" as FontFaceSetLoadStatus,
    ready: Promise.resolve() as unknown as FontFaceSet["ready"],
    load: () => {
      loads += 1;
      return Promise.reject(new Error("offline"));
    },
  };
  const paint = () => {
    paints += 1;
    assert.ok(paints < 1000, "repainting without end");
    wait(fonts, [{ family: "Inter", letter: "M" }]);
  };
  const wait = createFontRepaint(paint);
  paint();
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.deepEqual([loads, paints], [1, 2]);
});

test("tiles drawn with their font already loaded are left alone", () => {
  const wait = createFontRepaint(() => assert.fail("repainted"));
  const fonts = webkitFonts(0).fonts;
  fonts.status = "loaded";
  fonts.load = () => assert.fail("loaded");
  wait(fonts, [{ family: "Inter", letter: "M" }]);
  wait(undefined, [{ family: "Inter", letter: "M" }]);
});

test("a web view without a working fonts.load repaints when the fonts are ready, once", async () => {
  const noLoad = undefined as unknown as FontFaceSet["load"];
  const throws: FontFaceSet["load"] = () => {
    throw new Error("unsupported");
  };
  for (const load of [noLoad, throws]) {
    let ready = () => {};
    const fonts = {
      status: "loading" as FontFaceSetLoadStatus,
      ready: new Promise<void>((resolve) => {
        ready = resolve;
      }) as unknown as FontFaceSet["ready"],
      load,
    };
    let paints = 0;
    const paint = () => {
      paints += 1;
      assert.ok(paints < 1000, "repainting without end");
      wait(fonts, [{ family: "Inter", letter: "M" }]);
    };
    const wait = createFontRepaint(paint);
    paint();
    await new Promise((resolve) => setTimeout(resolve, 5));
    assert.equal(paints, 1);
    ready();
    await new Promise((resolve) => setTimeout(resolve, 5));
    assert.equal(paints, 2);
  }
});

test("the repaint also waits for the page's other fonts", async () => {
  let ready = () => {};
  const fonts = {
    status: "loading" as FontFaceSetLoadStatus,
    ready: new Promise<void>((resolve) => {
      ready = resolve;
    }) as unknown as FontFaceSet["ready"],
    load: () => Promise.resolve([]),
  };
  let paints = 0;
  const wait = createFontRepaint(() => {
    paints += 1;
  });
  wait(fonts, [{ family: "Inter", letter: "M" }]);
  await new Promise((resolve) => setTimeout(resolve, 5));
  assert.equal(paints, 0);
  ready();
  await new Promise((resolve) => setTimeout(resolve, 5));
  assert.equal(paints, 1);
});
