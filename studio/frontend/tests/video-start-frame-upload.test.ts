// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

// A hidden frame must never be sent: the user cannot see what conditioned the clip.

const page = await readFile(
  new URL("../src/features/video/video-page.tsx", import.meta.url),
  "utf8",
);

function block(after: string, until: string): string {
  const start = page.indexOf(after);
  assert.ok(start >= 0, `missing: ${after}`);
  const end = page.indexOf(until, start);
  assert.ok(end > start, `missing after ${after}: ${until}`);
  return page.slice(start, end);
}

test("support is read per frame from the status, with the legacy flag as fallback", () => {
  assert.match(
    page,
    /const \{ first: supportsFirstFrame, last: supportsLastFrame \} = hosted\s*\? \{ first: hosted\.supports_first_frame, last: hosted\.supports_last_frame \}\s*: keyframeSupport\(status\);/,
  );
});

test("each dropzone renders only where its frame is supported", () => {
  const controls = block(
    'data-testid="video-keyframes"',
    "{supportsReferences && (",
  );
  const start = controls.indexOf('removeLabel="Remove start frame"');
  const end = controls.indexOf('removeLabel="Remove end frame"');
  assert.ok(start > 0 && end > 0);
  const gateBefore = (index: number) => {
    const head = controls.slice(0, index);
    return head.slice(head.lastIndexOf("{supports")).split(" ")[0];
  };
  assert.equal(gateBefore(start), "{supportsFirstFrame");
  assert.equal(gateBefore(end), "{supportsLastFrame");
  assert.match(
    controls,
    /supportsLastFrame \? "grid grid-cols-2 gap-2" : "grid gap-2"/,
  );
});

test("the section and its wording follow the loaded family", () => {
  assert.match(
    page,
    /const supportsKeyframes = supportsFirstFrame \|\| supportsLastFrame;/,
  );
  assert.match(
    page,
    /\{supportsLastFrame \? "Start and end frame" : "Start frame"\}/,
  );
});

test("the request carries each frame only where it is supported", () => {
  assert.match(
    page,
    /first_frame: supportsFirstFrame \? firstFrame \?\? undefined : undefined,/,
  );
  assert.match(
    page,
    /last_frame: supportsLastFrame \? lastFrame \?\? undefined : undefined,/,
  );
});

test("a start frame the newly loaded model cannot take is held and an end frame goes with a word", () => {
  assert.match(
    page,
    /if \(!modelKnown \|\| supportsFirstFrame \|\| !firstFrame\) return;\s*setHeldStart\(\(held\) => held \?\? \{ dataUrl: firstFrame \}\);\s*setFirstFrame\(null\);/,
  );
  assert.match(
    page,
    /if \(!modelKnown \|\| supportsLastFrame \|\| !lastFrame\) return;\s*setLastFrame\(null\);\s*toast\.info\(/,
  );
});

test("a held picture blocks every way to generate, and a restored cloud clip drops it", () => {
  // Cloud models and a clip queued behind a running one do not pass through needsModel.
  assert.match(
    page,
    /if \(heldStart && modelKnown && !supportsFirstFrame\) \{\s*toast\.error\([\s\S]{0,220}?return;\s*\}\s*if \(hosted && lastFrame/,
  );
  assert.equal(page.match(/setHeldStart\(null\);\s*setFirstFrame\(null\);\s*setLastFrame\(null\);/g)?.length, 3);
});

test("the Default preset gives the length back to the model", () => {
  assert.match(page, /if \(params === videoDefaultRecipe\) durationChosen\.current = false;/);
});

test("the 1:4 to 4:1 warning shows only where a keyframe would pick the canvas", () => {
  assert.match(page, /const shapeRefused = !hosted && pictureShapeRefused\(keyframeAspect, status\?\.defaults\);/);
  // Gone as soon as a size is picked.
  assert.match(page, /\{canvasKeyframe && shapeRefused && sourceSized && \(/);
  assert.doesNotMatch(page, /too far from square for MiniMax-H3/);
});

test("a keyframe selects Match source only where it does not keep the canvas", () => {
  assert.match(page, /const autoMatchSource = keyframeSelectsMatchSource\(status\?\.defaults\);/);
  assert.match(page, /setMatchSource\(has && autoMatchSource && !\(keepsCanvas && restoredSizeRef\.current\)\);/);
  assert.match(page, /restoredSizeRef\.current = Boolean\(conditioned && video\.width && video\.height\);/);
  // A cloud model never renders at the page's size.
  assert.match(page, /const startStretch =\s*!hosted && keepsCanvas && /);
  assert.match(page, /restoredClip\.current = null;\s*restoredSizeRef\.current = false;/);
  assert.match(page, /\(\) => requestCanvas\(sourceSized, matchedResolution, videoSize, keepsCanvas\),/);
  assert.match(page, /\.\.\.generateCanvas,/);
});

test("a picture's own shape is not kept as the size of the next clip without a picture", () => {
  assert.match(page, /const resolution = \(sourceSized && !keepsCanvas && matchedResolution\) \|\| videoSize;/);
  // A preset picked beside a picture gives the pixel count, not a stretched picture.
  assert.match(page, /setMatchSource\(\(on\) => on && keepsCanvas\);/);
});
