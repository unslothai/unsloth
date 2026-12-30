// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import type { VideoGenerationDefaults } from "../src/features/video/api.ts";
import {
  defaultVideoResolution,
  familyFirstRenderResolution,
  keyframeSelectsMatchSource,
  keyframeSupport,
  matchedCanvas,
  matchedCanvasAtSize,
  nearestPresetCanvas,
  pictureShapeRefused,
  requestCanvas,
  stretchFactor,
} from "../src/features/video/keyframe-canvas.ts";

const h3: VideoGenerationDefaults = {
  steps: 30,
  guidance: 1,
  num_frames: 124,
  fps: 24,
  frame_step: 17,
  frame_offset: 5,
  duration_presets: [5, 10, 14.4],
  resolution_multiple: 32,
  resolution_presets: [[1344, 768]],
  canvas_short_edge: 768,
  canvas_max_pixels: 768 * 1344,
};

test("previews the same canvas the backend derives from a keyframe", () => {
  // The pairs the backend's own test pins.
  assert.deepEqual(matchedCanvas(1920, 1080, h3), [1344, 768]);
  assert.deepEqual(matchedCanvas(1080, 1920, h3), [768, 1344]);
  assert.deepEqual(matchedCanvas(1000, 1000, h3), [768, 768]);
  assert.deepEqual(matchedCanvas(1024, 768, h3), [1024, 768]);
});

test("reads the ratio only, so the source's own scale never matters", () => {
  assert.deepEqual(matchedCanvas(160, 90, h3), matchedCanvas(3840, 2160, h3));
});

test("previews nothing where the backend would refuse or has no rule", () => {
  assert.equal(matchedCanvas(2000, 400, h3), null);
  assert.equal(matchedCanvas(400, 2000, h3), null);
  assert.equal(matchedCanvas(0, 100, h3), null);
  assert.equal(
    matchedCanvas(1920, 1080, { ...h3, canvas_short_edge: null, canvas_max_pixels: null }),
    null,
  );
  assert.equal(matchedCanvas(1920, 1080, null), null);
});

// Image-to-video pipeline families have no aspect rule; the nearest preset is used.
const ti2v: VideoGenerationDefaults = {
  ...h3,
  resolution_presets: [
    [1280, 704],
    [704, 1280],
  ],
  canvas_short_edge: null,
  canvas_max_pixels: null,
  canvas_from_presets: true,
};
const ltx2: VideoGenerationDefaults = {
  ...ti2v,
  resolution_presets: [
    [768, 512],
    [1216, 704],
    [704, 1216],
    [512, 768],
  ],
};

test("an image-to-video family previews the preset nearest the start frame", () => {
  assert.deepEqual(matchedCanvas(1920, 1080, ti2v), [1280, 704]);
  assert.deepEqual(matchedCanvas(832, 1104, ti2v), [704, 1280]);
  assert.deepEqual(matchedCanvas(512, 512, ti2v), [1280, 704]);
  assert.deepEqual(matchedCanvas(1920, 1080, ltx2), [1216, 704]);
  assert.deepEqual(matchedCanvas(3, 2, ltx2), [768, 512]);
  assert.deepEqual(matchedCanvas(2, 3, ltx2), [512, 768]);
  assert.deepEqual(matchedCanvas(9, 16, ltx2), [704, 1216]);
  assert.deepEqual(matchedCanvas(2000, 400, ti2v), [1280, 704]);
  assert.equal(matchedCanvas(0, 100, ti2v), null);
});

test("nearestPresetCanvas ignores an empty list", () => {
  assert.equal(nearestPresetCanvas(16, 9, []), null);
});

test("keyframe support: per-frame fields win, the legacy flag covers old backends", () => {
  assert.deepEqual(
    keyframeSupport({
      supports_keyframes: false,
      supports_first_frame: true,
      supports_last_frame: false,
    }),
    { first: true, last: false },
  );
  assert.deepEqual(
    keyframeSupport({ supports_keyframes: true, supports_first_frame: true, supports_last_frame: true }),
    { first: true, last: true },
  );
  assert.deepEqual(keyframeSupport({ supports_keyframes: true }), { first: true, last: true });
  assert.deepEqual(keyframeSupport({ supports_keyframes: false }), { first: false, last: false });
  assert.deepEqual(
    keyframeSupport({ supports_keyframes: false, supports_first_frame: false, supports_last_frame: false }),
    { first: false, last: false },
  );
  assert.deepEqual(keyframeSupport(null), { first: false, last: false });
});

// LTX-2.5's rule: 704 px short edge, 1280x704 cap, 64 px units.
const ltx25: VideoGenerationDefaults = {
  ...h3,
  resolution_multiple: 64,
  resolution_presets: [[1280, 704]],
  canvas_short_edge: 704,
  canvas_max_pixels: 1280 * 704,
};

test("snapping never leaves the pixel cap, and matches the backend at its edges", () => {
  // Rounding both sides up would exceed LTX-2.5's pixel cap.
  assert.deepEqual(matchedCanvas(0.32841, 1, ltx25), [512, 1664]);
  assert.deepEqual(matchedCanvas(0.32841, 1, h3), [576, 1760]);
  assert.deepEqual(matchedCanvas(0.25, 1, ltx25), [448, 1920]);
  assert.deepEqual(matchedCanvas(3.045, 1, ltx25), [1664, 512]);
  for (const defaults of [ltx25, h3]) {
    const multiple = defaults.resolution_multiple ?? 1;
    for (let i = 2500; i <= 40000; i += 7) {
      const canvas = matchedCanvas(i / 10000, 1, defaults);
      assert.ok(canvas);
      const [width, height] = canvas;
      assert.ok(width * height <= (defaults.canvas_max_pixels ?? 0), `${i}: ${width}x${height}`);
      assert.equal(width % multiple, 0);
      assert.equal(height % multiple, 0);
    }
  }
});

const h3Page: VideoGenerationDefaults = {
  ...h3,
  keyframe_keeps_canvas: true,
  keyframe_match_source: true,
  custom_size_min_pixels: 864 * 480,
  custom_size_max_pixels: 1024 * 1024,
  custom_size_max_aspect: 4,
};

test("MiniMax-H3 takes the picture's shape at the pixel count of the chosen size", () => {
  const at480 = (w: number, h: number) => matchedCanvasAtSize(w, h, h3Page, [864, 480]);
  assert.deepEqual(at480(3024, 4032), [576, 768]); // phone, 3:4
  assert.deepEqual(at480(4032, 3024), [768, 576]);
  assert.deepEqual(at480(1080, 1920), [480, 864]);
  assert.deepEqual(at480(1000, 1000), [672, 672]);
  assert.deepEqual(at480(1920, 1080), [864, 480]);
  // The makers' canvas where the chosen size has room for it.
  assert.deepEqual(matchedCanvasAtSize(3024, 4032, h3Page, [1344, 768]), [768, 1024]);
  // Other families keep their rule.
  assert.deepEqual(matchedCanvasAtSize(1920, 1080, { ...h3, canvas_max_pixels: 1280 * 704 }, [864, 480]), matchedCanvas(1920, 1080, { ...h3, canvas_max_pixels: 1280 * 704 }));
  assert.equal(matchedCanvasAtSize(400, 2000, h3Page, [864, 480]), null);
});

test("every shape and preset gives a size the backend takes, close to the shape and the pixel count", () => {
  for (const chosen of [[864, 480], [480, 864], [960, 544], [1024, 768], [1344, 768], [1024, 1024]] as [number, number][]) {
    for (let i = 250; i <= 4000; i += 3) {
      const size = matchedCanvasAtSize(i, 1000, h3Page, chosen);
      assert.ok(size);
      const [w, h] = size;
      const area = w * h;
      assert.ok(w % 32 === 0 && h % 32 === 0 && area >= 864 * 480 && area <= 1024 * 1024, `${i} ${size}`);
      assert.ok(Math.max(w, h) / Math.min(w, h) <= 4, `${i} ${size}`);
      assert.ok(stretchFactor([i, 1000], size) < 1.09, `${i} ${size}`);
      assert.ok(area <= chosen[0] * chosen[1] * 1.12, `${i} ${size}`);
      // Adding the picture again to a restored clip changes nothing.
      if (stretchFactor([i, 1000], size) <= 1.03) assert.deepEqual(matchedCanvasAtSize(i, 1000, h3Page, size), size);
    }
  }
});

test("a picked picture selects Match source where the backend asks for it", () => {
  assert.equal(keyframeSelectsMatchSource(h3Page), true);
  assert.equal(keyframeSelectsMatchSource({ ...h3Page, keyframe_match_source: false }), false);
});

test("a family whose keyframes keep the canvas does not switch to Match source on its own", () => {
  assert.equal(keyframeSelectsMatchSource({ ...h3, keyframe_keeps_canvas: true }), false);
  assert.equal(keyframeSelectsMatchSource({ ...h3, keyframe_keeps_canvas: false }), true);
  assert.equal(keyframeSelectsMatchSource(h3), true);
  assert.equal(keyframeSelectsMatchSource(null), true);
});

test("Match source sends the matched size where an omitted size means the default canvas", () => {
  assert.deepEqual(requestCanvas(false, [1024, 768], [864, 480], true), { width: 864, height: 480 });
  assert.deepEqual(requestCanvas(true, [1024, 768], [864, 480], true), { width: 1024, height: 768 });
  assert.deepEqual(requestCanvas(true, [1024, 768], [864, 480], false), {
    width: undefined,
    height: undefined,
  });
  assert.deepEqual(requestCanvas(false, null, [1344, 768], false), { width: 1344, height: 768 });
});

test("the Default preset takes the family's default size only when it is a preset", () => {
  const presets: Array<[number, number]> = [
    [1344, 768],
    [864, 480],
  ];
  assert.deepEqual(defaultVideoResolution({ default_resolution: [864, 480] }, presets), [864, 480]);
  assert.deepEqual(defaultVideoResolution({ default_resolution: [640, 640] }, presets), [1344, 768]);
  assert.deepEqual(defaultVideoResolution({}, presets), [1344, 768]);
  assert.deepEqual(defaultVideoResolution(null, []), null);
});

test("a family's declared first-render size is used only when declared and a preset", () => {
  const presets: Array<[number, number]> = [
    [1344, 768],
    [864, 480],
  ];
  assert.deepEqual(familyFirstRenderResolution({ default_resolution: [864, 480] }, presets), [864, 480]);
  assert.equal(familyFirstRenderResolution({ default_resolution: [640, 640] }, presets), null);
  assert.equal(familyFirstRenderResolution({}, presets), null);
  assert.equal(familyFirstRenderResolution(null, presets), null);
});

test("a family that declares no first size starts at its first preset when the held size is untrained", () => {
  // Wan2.1 1.3B presets, where the page's 768x512 fallback is untrained.
  const presets: Array<[number, number]> = [
    [832, 480],
    [480, 832],
  ];
  assert.deepEqual(familyFirstRenderResolution({}, presets, [768, 512]), [832, 480]);
  assert.deepEqual(familyFirstRenderResolution(null, presets, [864, 480]), [832, 480]);
  assert.equal(familyFirstRenderResolution({}, presets, [480, 832]), null);
  assert.deepEqual(
    familyFirstRenderResolution({ default_resolution: [480, 832] }, presets, [768, 512]),
    [480, 832],
  );
  assert.equal(familyFirstRenderResolution({}, [], [768, 512]), null);
});

test("a picture too tall or too wide for LTX-2.5 sends no size, so the server refuses it instead of making a landscape clip", () => {
  for (const picture of [[1080, 4800], [2400, 400]] as const) {
    assert.equal(matchedCanvas(picture[0], picture[1], ltx25), null);
    assert.equal(pictureShapeRefused(picture, ltx25), true);
  }
  assert.deepEqual(requestCanvas(true, null, [768, 512], false), { width: undefined, height: undefined });
  assert.deepEqual(requestCanvas(false, null, [704, 1280], false), { width: 704, height: 1280 });
  assert.equal(pictureShapeRefused([1080, 1920], ltx25), false);
  // These crop or keep the chosen size, and nothing is known before the picture or the model is.
  assert.equal(pictureShapeRefused([1080, 4800], { ...ltx25, canvas_from_presets: true }), false);
  assert.equal(pictureShapeRefused([1080, 4800], { ...h3, keyframe_keeps_canvas: true }), false);
  assert.equal(pictureShapeRefused(null, ltx25), false);
  assert.equal(pictureShapeRefused([1080, 4800], null), false);
});

test("the page applies the first-render size when the family loads, behind the model-defaults gate", async () => {
  const page = await readFile(new URL("../src/features/video/video-page.tsx", import.meta.url), "utf8");
  const start = page.indexOf("const familyChanged = loadedFamily !== prevFamilyRef.current;");
  assert.ok(start >= 0);
  const effect = page.slice(start, page.indexOf("keptNumFrames(", start));
  const gate = effect.indexOf(
    "if (familyChanged && loadedFamily && applyFamilyDefault && !resolutionChosen.current) {",
  );
  assert.ok(gate >= 0, "the clip-length gate, and never over a size the user chose");
  const apply = effect.slice(gate);
  assert.match(
    apply,
    /familyFirstRenderResolution\(\s*status\?\.defaults,\s*resolutionPresets,\s*resolutionIntentRef\.current,?\s*\)/,
  );
  assert.match(apply, /showResolution\(firstSize\)/);
  // before the clip-length branch, which returns early
  assert.ok(gate < effect.indexOf("familyDefaultFrames && applyFamilyDefault"));
  const applySize = page.slice(page.indexOf("const applySize = ("), page.indexOf("const applySize = (") + 400);
  assert.match(applySize, /resolutionChosen\.current = true;/);
  const restore = page.slice(page.indexOf("const restoreSettings = useCallback("));
  assert.match(restore.slice(0, restore.indexOf("setResolutionIntent(size)")), /resolutionChosen\.current = true;/);
});
