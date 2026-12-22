// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import test from "node:test";
import { PDF_DATA_DIR } from "../src/lib/pdf-data-dir.ts";
import { pdfData, pdfDataFiles } from "../vite-plugin-pdf-data.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { pdfDataOptions } = await import("../src/lib/pdf-data.ts");

test("the build ships the data PDF.js asks for, at the address it is given", () => {
  const files = pdfDataFiles();
  // Fonts a Japanese and a Chinese PDF name without embedding, and the scan decoder PDF.js imports by name.
  for (const name of ["cmaps/UniJIS-UCS2-H.bcmap", "cmaps/UniGB-UCS2-H.bcmap", "wasm/openjpeg_nowasm_fallback.js"]) {
    assert.ok(existsSync(files.get(name) ?? ""), name);
  }
  const { cMapUrl, cMapPacked, wasmUrl, useWasm } = pdfDataOptions();
  assert.equal(new URL(cMapUrl).pathname, `/${PDF_DATA_DIR}/cmaps/`);
  assert.equal(new URL(wasmUrl).pathname, `/${PDF_DATA_DIR}/wasm/`);
  // Unsloth's content policy allows no WebAssembly.
  assert.deepEqual([cMapPacked, useWasm], [true, false]);
});

test("a new pdfjs-dist cannot be cached under the old version's address", () => {
  const { version } = JSON.parse(readFileSync(new URL("../node_modules/pdfjs-dist/package.json", import.meta.url), "utf8"));
  assert.equal(PDF_DATA_DIR, `assets/pdfjs-${version}`);
  assert.doesNotThrow(() => (pdfData().buildStart as () => void)());
});

test("the viewer and the attachment reader both use it", () => {
  assert.match(readSrc("components/file-viewer/pdf-view.tsx"), /\.\.\.pdfDataOptions\(\)/);
  assert.match(readSrc("features/chat/attachment-content.ts"), /getDocumentProxy\(buffer, \{ cMapUrl, cMapPacked,/);
});
