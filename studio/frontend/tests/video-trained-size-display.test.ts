// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import type { VideoGenerationDefaults } from "../src/features/video/api.ts";
import {
  trainedSizeValue,
  videoSizeAspect,
  videoSizeLimits,
} from "../src/features/video/video-size.ts";

// Same table as components/media-size-controls.tsx ASPECT_RATIOS.
const RATIOS: Record<string, [number, number]> = {
  "1:1": [1, 1],
  "3:2": [3, 2],
  "4:3": [4, 3],
  "16:9": [16, 9],
  "21:9": [21, 9],
};

// Cosmos3 Edge's presets (480p tier and part of the 256p tier).
const presets: Array<[number, number]> = [
  [832, 480],
  [480, 832],
  [640, 640],
  [736, 544],
  [544, 736],
  [320, 192],
];
const defaults = {
  resolution_multiple: 16,
  resolution_presets: presets,
  custom_size_min_pixels: 61440,
  custom_size_max_pixels: 399360,
  custom_size_max_aspect: 4,
} as unknown as VideoGenerationDefaults;
const limits = videoSizeLimits(defaults, presets);

test("a trained size shows the ratio it was cut to, not Custom", () => {
  assert.deepEqual(videoSizeAspect(832, 480, limits, RATIOS), { key: "16:9", portrait: false });
  assert.deepEqual(videoSizeAspect(480, 832, limits, RATIOS), { key: "16:9", portrait: true });
  assert.deepEqual(videoSizeAspect(736, 544, limits, RATIOS), { key: "4:3", portrait: false });
  assert.deepEqual(videoSizeAspect(640, 640, limits, RATIOS), { key: "1:1", portrait: false });
  // 5:3 is more than 3% from every named ratio
  assert.equal(videoSizeAspect(320, 192, limits, RATIOS).key, "custom");
});

test("an untrained size keeps the exact ratio rule", () => {
  // 816x480 is a valid custom size 1.7 (4% off 16:9): Custom, as before
  assert.equal(videoSizeAspect(816, 480, limits, RATIOS).key, "custom");
  assert.equal(videoSizeAspect(768, 432, limits, RATIOS).key, "16:9");
  assert.equal(videoSizeAspect(704, 544, limits, RATIOS).key, "custom");
});

test("the Trained sizes select shows the trained size in use", () => {
  assert.equal(trainedSizeValue([832, 480], limits), "832x480");
  assert.equal(trainedSizeValue([720, 544], limits), "");
  // Match source sizes the canvas from the keyframe, so no preset is in use
  assert.equal(trainedSizeValue([832, 480], limits, true), "");
});

test("the page wires both controls to the shown size", async () => {
  const page = await readFile(new URL("../src/features/video/video-page.tsx", import.meta.url), "utf8");
  assert.match(page, /value=\{trainedSizeValue\(videoSize, sizeLimits, sourceSized\)\}/);
  assert.doesNotMatch(page, /<Select\s+value=""\s+onValueChange=\{\(v\) => \{\s+const preset = resolutionPresets/);
  assert.equal((page.match(/matchAspect\(size\[0\], size\[1\]\)/g) ?? []).length, 0);
  assert.equal((page.match(/videoSizeAspect\([^)]*sizeLimits, ASPECT_RATIOS\)/g) ?? []).length, 4);
});

test("the page's width and height take any size, the shape following", async () => {
  const page = await readFile(new URL("../src/features/video/video-page.tsx", import.meta.url), "utf8");
  assert.match(page, /applySize\(v, shownSize\[1\]\)/);
  assert.match(page, /applySize\(shownSize\[0\], v\)/);
});
