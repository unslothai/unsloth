// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { sendsPixels } from "../src/components/file-viewer/pdf-pictures.ts";
import { readSrc } from "./helpers/kit.ts";

const NOTE = `%PDF-1.7
1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj
2 0 obj<</Type/Pages/Count 1/Kids[3 0 R]>>endobj
3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 100]/Annots[4 0 R]/Resources<</XObject<</I 5 0 R>>>>/Contents 6 0 R>>endobj
4 0 obj<</Type/Annot/Subtype/FreeText/F 4/Rect[10 10 200 40]/DA(/Helv 12 Tf 0 g)/Contents(note)>>endobj
5 0 obj<</Type/XObject/Subtype/Image/Width 2/Height 1/ColorSpace/DeviceRGB/BitsPerComponent 8/Length 6>>stream
abcdef
endstream endobj
6 0 obj<</Length 28>>stream
q 90 0 0 45 0 0 cm /I Do Q  
endstream endobj
trailer<</Root 1 0 R>>`;

async function drawn(options: { isOffscreenCanvasSupported?: boolean }) {
  const { getDocument, OPS } = await import("pdfjs-dist");
  const pdf = await getDocument({ data: new TextEncoder().encode(NOTE), verbosity: 0, ...options }).promise;
  const page = await pdf.getPage(1);
  const { fnArray, argsArray } = await page.getOperatorList();
  const id = argsArray[fnArray.indexOf(OPS.paintImageXObject)][0] as string;
  const picture = await new Promise<{ data: Uint8Array | null }>((resolve) => page.objs.get(id, resolve));
  await pdf.loadingTask.destroy();
  return { text: fnArray.includes(OPS.showText), picture: picture.data && Buffer.from(picture.data).toString() };
}

test("only WebKitGTK before 2.54 gets PDF pictures as pixels", () => {
  const root = (...names: string[]) => ({ contains: (name: string) => names.includes(name) });
  assert.equal(sendsPixels(root("tauri", "render-linux", "webkit-legacy-compositor")), true);
  assert.equal(sendsPixels(root("tauri", "render-linux")), false);
  assert.match(
    readSrc("components/file-viewer/use-pdf-worker.ts"),
    /pixels\s*\? new Worker\(new URL\("\.\/pdf-pixels\.worker\.ts"[\s\S]*options: pixels \? \{ isOffscreenCanvasSupported: false \} : \{\}/,
  );
  assert.match(readSrc("components/file-viewer/pdf-view.tsx"), /\{ \.\.\.PDF_OPTIONS, \.\.\.pdfWorker\.options, worker:/);
});

test("the worker for that engine sends pixels and still draws a note's text", async () => {
  Object.assign(globalThis, {
    DOMMatrix: class {},
    Path2D: class {},
    OffscreenCanvas: class {
      getContext = () => ({ measureText: () => ({ width: 6, fontBoundingBoxAscent: 9, fontBoundingBoxDescent: 3 }) });
    },
  });
  // @ts-expect-error The worker file has no types.
  await import("pdfjs-dist/build/pdf.worker.min.mjs");
  const pixels = { isOffscreenCanvasSupported: false };
  assert.deepEqual(await drawn(pixels), { text: false, picture: "abcdef" });
  await import("../src/components/file-viewer/pdf-pixels.worker.ts");
  assert.deepEqual(await drawn(pixels), { text: true, picture: "abcdef" });
});

test("the app knows its engine before it draws", () => {
  const main = readSrc("main.tsx");
  assert.match(main, /renderingKnown = loadGpuRendering\(\)\.then\([\s\S]*status\.legacyCompositor\) \{\s*document\.documentElement\.classList\.add\("webkit-legacy-compositor"\)/);
  assert.match(main, /Promise\.all\(\[[^\]]*renderingWait,\s*\]\)\.then\(renderApp\)/);
});
