// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import test from "node:test";

import { pdfPictureOptions } from "../src/components/file-viewer/pdf-pictures.ts";
import { readSrc } from "./helpers/kit.ts";

const root = (...names: string[]) => ({ contains: (name: string) => names.includes(name) });

test("only WebKitGTK before 2.54 gets PDF pictures as pixels instead of transferred bitmaps", () => {
  assert.deepEqual(pdfPictureOptions(root("tauri", "render-linux", "webkit-legacy-compositor")), {
    isOffscreenCanvasSupported: false,
  });
  assert.deepEqual(pdfPictureOptions(root("tauri", "render-linux")), {});
  assert.match(readSrc("main.tsx"), /status\.legacyCompositor\) \{\s*document\.documentElement\.classList\.add\("webkit-legacy-compositor"\)/);
});

test("the PDF viewer passes the option, and PDF.js still knows it", () => {
  assert.match(readSrc("components/file-viewer/pdf-view.tsx"), /\{ \.\.\.PDF_OPTIONS, \.\.\.pdfPictureOptions\(\), worker:/);
  const pdfjs = readFileSync(createRequire(import.meta.url).resolve("pdfjs-dist/build/pdf.mjs"), "utf8");
  assert.match(pdfjs, /typeof src\.isOffscreenCanvasSupported === "boolean" \? src\.isOffscreenCanvasSupported/);
});
