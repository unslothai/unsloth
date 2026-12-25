// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Source-checked because the page has no DOM test harness.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";

function source(path: string): string {
  return readFileSync(
    fileURLToPath(new URL(path, import.meta.url)),
    "utf8",
  ).replace(/\r\n/g, "\n");
}

function between(text: string, start: string, end: string): string {
  const from = text.indexOf(start);
  const to = text.indexOf(end, from + start.length);
  if (from === -1 || to <= from) {
    throw new Error(`markers not found: ${start} / ${end}`);
  }
  return text.slice(from, to);
}

const page = source("../src/features/images/images-page.tsx");

test("the canvas, viewer and downloads read only the original", () => {
  assert.ok(page.includes("const selectedSrc = selected ? srcById[selected.id] : undefined;"));
  assert.ok(page.includes("void ensureSrc(selected);"));

  // The live denoise preview branch comes first while a run is in flight.
  const canvas = between(page, ") : selected && selectedSrc ? (", ") : selected ? (");
  assert.ok(canvas.includes("src={selectedSrc}"));
  assert.ok(canvas.includes("<CompareSlider before={before} after={selectedSrc}"));
  assert.ok(!canvas.includes("thumbById"));
  assert.ok(!canvas.includes("selectedThumb"));

  assert.ok(page.includes("downloadImage(image, format, srcById[image.id])"));
  // Without a cached original, the download fetches the full PNG, never a thumbnail.
  const download = between(page, "async function downloadImage(", "\n}\n");
  assert.ok(download.includes("fetchGalleryBlob(image.url)"));
  assert.ok(!download.includes("thumb"));
});

test("the thumbnail placeholder offers no action that needs the original", () => {
  const placeholder = between(page, ") : selected ? (", ') : busy === "generating" || workflow');
  assert.ok(placeholder.includes("src={selectedThumb}"));
  for (const action of ["downloadImage", "setViewing"]) {
    assert.ok(!placeholder.includes(action), action);
  }
});

test("the live denoise preview shows only the in-flight preview and offers no action on it", () => {
  assert.ok(
    page.includes(
      'busy === "generating" && livePreview ? (genStep?.preview ?? undefined) : undefined;',
    ),
  );
  const live = between(page, "{stagePreviewSrc ? (", ") : selected && selectedSrc ? (");
  assert.ok(live.includes("src={stagePreviewSrc}"));
  for (const forbidden of ["selectedSrc", "thumbById", "selectedThumb", "downloadImage", "setViewing"]) {
    assert.ok(!live.includes(forbidden), forbidden);
  }
});

test("an image picked during a run takes the stage from the live preview until the run is followed again", () => {
  assert.ok(page.includes("const stagePreviewSrc = pickedDuringRun ? undefined : livePreviewSrc;"));
  const pick = between(page, "const pickImage = useCallback((id: string) => {", "}, []);");
  assert.ok(pick.includes("galleryCache.selectedId = id;"));
  assert.ok(pick.includes("setSelectedId(id);") && pick.includes("setPickedDuringRun(true);"));
  assert.ok(page.includes("() => galleryCache.selectedId,"));
  assert.ok(page.includes("localRun.current = true;\n    setPickedDuringRun(false);"));
  assert.match(
    page,
    /pickedDuringRun &&\s*pickReleased\(\{\s*statusKnown: generateProbed && imageQueue\.polled,\s*generating: busy === "generating",\s*queueBusy: queueBusy\(imageQueue\.jobs\),/,
  );
  assert.match(page, /if \(visibleImages\[0\] && !pickedDuringRunRef\.current\) \{\s*setSelectedId\(visibleImages\[0\]\.id\);/);
  assert.ok(page.includes('if (finished.some((job) => job.status === "done")) showFinished();'));
  assert.match(page, /setGenStep\(null\);\s*refreshLoadedGallery\(\);\s*void refreshStatus\(\);/);
  const refresh = between(page, "const refreshLoadedGallery = useCallback((select?: string) => {", "}, [loadGallery, resyncWindow]);");
  assert.match(
    refresh,
    /attempt < PAGE_MAX_ATTEMPTS && refreshSeq\.current === ticket;[\s\S]*?if \(attempt > 0\) await serializeById\("image-pin", async \(\) => \{\}\);[\s\S]*?if \(await resyncWindow\(galleryCache\.images\.length, fresh\)\) \{[\s\S]*?return;/,
  );
  // An image the running batch just finished takes the stage unless the user picked another one.
  assert.match(refresh, /if \(select && loaded && !pickedDuringRunRef\.current\) \{\s*setSelectedId\(select\);/);
});
