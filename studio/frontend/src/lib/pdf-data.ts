// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { PDF_DATA_DIR } from "./pdf-data-dir";

/** getDocument options that let PDF.js read Asian fonts a PDF does not embed, and JPEG 2000 scans. */
export function pdfDataOptions() {
  // Absolute: PDF.js resolves these inside its worker, whose own address is /assets.
  const base = new URL(`/${PDF_DATA_DIR}/`, globalThis.location?.href ?? "http://localhost").href;
  return { cMapUrl: `${base}cmaps/`, cMapPacked: true, wasmUrl: `${base}wasm/`, useWasm: false };
}
