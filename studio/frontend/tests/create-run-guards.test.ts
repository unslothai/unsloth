// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const images = readSrc("features/images/images-page.tsx");
const video = readSrc("features/video/video-page.tsx");
const between = (source: string, from: string, to: string) => {
  const start = source.indexOf(from);
  assert.ok(start >= 0, `missing: ${from}`);
  return source.slice(start, source.indexOf(to, start + from.length));
};

test("Enhance makes one picture and gives the picked number back", () => {
  const ask = between(images, "const enhanceDraft = async", "// Enter flushes");
  assert.match(
    ask,
    /setEnhanceQueued\(\{ count, batchSize: pickedBatchSize \}\);\s*setCount\(1\);\s*setBatchSize\(1\);/,
  );
  assert.match(ask, /handleGenerate\(\)\.finally\([\s\S]*enhanceQueued\.count[\s\S]*enhanceQueued\.batchSize/);
});

test("each finished run reaches the wall while the next one is made", () => {
  const loop = between(images, "for (let i = 0; i < runTotal; i++) {", "setStageView(\"paint\");");
  assert.match(loop, /mergeGenerated\(prev, visibleImages\)\);\s*showOnWall\(\);/);
  assert.match(loop, /await loadGallery\(\);\s*showOnWall\(\);/);
});

test("removing the first of several pictures keeps the others", () => {
  const remove = between(images, "const removePicture =", "const composerImages");
  assert.match(remove, /const \[next, \.\.\.rest\] = usesExtras \? referenceImages\.filter\(Boolean\) : \[\];/);
  assert.match(remove, /handleInitChange\(next \?\? null\);\s*if \(next\) setReferenceImages\(rest\);/);
});

test("Enter waits for an idea that is still being written", () => {
  for (const page of [images, video])
    assert.match(page, /const generateNow = \(\) => \{\s*if \(ideas\.writing\) return;/);
});

test("undoing a video model's settings brings the size back too", () => {
  const apply = between(video, "const applyVideoModelDefaults =", "const autoMatchSource");
  assert.match(apply, /const \[width, height\] = resolutionIntentRef\.current;/);
  assert.match(apply, /setGuidance\(before\.guidance\);\s*if \(savedSize\) showResolution\(\[width, height\]\);/);
});

test("the opened item shows the star its tile was given", () => {
  const viewer = readSrc("features/library/components/library-item-viewer.tsx");
  assert.match(viewer, /useLibraryFavoritesStore\(\(s\) => listed !== null && s\.ids\.has\(listed\.id\)\)/);
  assert.match(viewer, /listed\.favorite !== favorite \? \{ \.\.\.listed, favorite \} : listed/);
});

test("Speech and Music offer a clip the server could not save", () => {
  const audio = readSrc("features/audio/audio-page.tsx");
  const card = between(audio, "{!stageShown && pageFallbackClip?.saved === false && (", "<ToolBar");
  assert.match(card, /onDownload=\{handleDownloadFallbackClip\}/);
  assert.match(card, /onClick=\{\(\) => setFallbackClip\(null\)\}/);
});
