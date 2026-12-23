// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import test from "node:test";
import { PDF_DATA_DIR } from "../src/lib/pdf-data-dir.ts";
import { pdfData, pdfDataFiles } from "../vite-plugin-pdf-data.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { pdfDataOptions } = await import("../src/lib/pdf-data.ts");

test("the build ships the data PDF.js asks for, and both readers use it", () => {
  for (const name of ["cmaps/UniJIS-UCS2-H.bcmap", "cmaps/UniGB-UCS2-H.bcmap", "wasm/openjpeg_nowasm_fallback.js"]) {
    assert.ok(existsSync(pdfDataFiles().get(name) ?? ""), name);
  }
  const { cMapUrl, cMapPacked, wasmUrl, useWasm } = pdfDataOptions();
  assert.deepEqual([cMapUrl, wasmUrl].map((url) => new URL(url).pathname), [`/${PDF_DATA_DIR}/cmaps/`, `/${PDF_DATA_DIR}/wasm/`]);
  assert.deepEqual([cMapPacked, useWasm], [true, false]);
  assert.doesNotThrow(() => (pdfData().buildStart as () => void)());
  assert.match(readSrc("components/file-viewer/pdf-view.tsx"), /\.\.\.pdfDataOptions\(\)/);
  assert.match(readSrc("features/chat/attachment-content.ts"), /getDocumentProxy\(buffer, \{ cMapUrl, cMapPacked,/);
});
