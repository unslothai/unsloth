// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// PDF.js reads two things from a URL at run time: the character maps of Chinese, Japanese and Korean
// fonts a PDF names without embedding, and its JPEG 2000 decoder. Without them that text and those
// scans are missing. The folder is versioned because /assets is cached for good.

import { readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { Plugin } from "vite";
import { PDF_DATA_DIR } from "./src/lib/pdf-data-dir.ts";

const SOURCE = fileURLToPath(new URL("./node_modules/pdfjs-dist", import.meta.url));

/** Path in the data folder -> file on disk. The licences ship with the files they cover. */
export function pdfDataFiles(): Map<string, string> {
  const files = new Map<string, string>();
  for (const name of readdirSync(path.join(SOURCE, "cmaps"))) {
    files.set(`cmaps/${name}`, path.join(SOURCE, "cmaps", name));
  }
  // The JavaScript decoder: Unsloth's content policy allows no WebAssembly.
  for (const name of ["openjpeg_nowasm_fallback.js", "LICENSE_OPENJPEG", "LICENSE_PDFJS_OPENJPEG"]) {
    files.set(`wasm/${name}`, path.join(SOURCE, "wasm", name));
  }
  return files;
}

export function pdfData(): Plugin {
  return {
    name: "pdf-data",
    buildStart() {
      const { version } = JSON.parse(readFileSync(path.join(SOURCE, "package.json"), "utf8")) as { version: string };
      if (!PDF_DATA_DIR.endsWith(`-${version}`)) {
        throw new Error(`src/lib/pdf-data-dir.ts names ${PDF_DATA_DIR}, but pdfjs-dist is ${version}. Update it.`);
      }
    },
    generateBundle() {
      for (const [name, file] of pdfDataFiles()) {
        this.emitFile({ type: "asset", fileName: `${PDF_DATA_DIR}/${name}`, source: readFileSync(file) });
      }
    },
    configureServer(server) {
      const files = pdfDataFiles();
      server.middlewares.use(`/${PDF_DATA_DIR}/`, (request, response, next) => {
        const file = files.get((request.url ?? "").replace(/^\/|\?.*$/g, ""));
        if (!file) return next();
        response.setHeader("Content-Type", file.endsWith(".js") ? "text/javascript" : "application/octet-stream");
        response.end(readFileSync(file));
      });
    },
  };
}
