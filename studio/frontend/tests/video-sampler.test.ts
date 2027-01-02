// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { clipSampler, samplerToSend } from "../src/features/video/video-sampler.ts";

const page = readFileSync(new URL("../src/features/video/video-page.tsx", import.meta.url), "utf8");
const WAN = { model_kind: "gguf", model: "unsloth/Wan2.2-TI2V-5B-GGUF", gguf_filename: "Wan2.2-TI2V-5B-Q4_K_M.gguf" };
const MADE = { prompt: "a dog", seed: 7, steps: 20, guidance: 5, num_frames: 33, width: 1280, height: 704 };
const CLIP = { ...WAN, ...MADE, conditioning: "t2va", negative_prompt: null, sampler: "euler" };

test("a clip names its sampler, a Wan clip from before the entry was made with Euler", () => {
  assert.equal(clipSampler({ ...WAN, sampler: "unipc" }), "unipc");
  assert.equal(clipSampler(WAN), "euler");
  assert.equal(clipSampler({ model_kind: "gguf", model: "unsloth/LTX-2.3-GGUF" }), null);
  assert.equal(clipSampler({ model_kind: "pipeline", model: "Wan-AI/Wan2.2-TI2V-5B-Diffusers" }), null);
});

test("the same clip again keeps its sampler", () => {
  assert.equal(samplerToSend(CLIP, { ...MADE, prompt: " a dog " }), "euler");
  assert.equal(samplerToSend({ ...CLIP, sampler: undefined }, MADE), "euler");
  assert.equal(samplerToSend({ ...CLIP, sampler: "unipc" }, MADE), "unipc");
});

for (const [name, change] of Object.entries({
  prompt: { prompt: "a cat" },
  "negative prompt": { negative_prompt: "blurry" },
  seed: { seed: 8 },
  steps: { steps: 30 },
  guidance: { guidance: 4 },
  length: { num_frames: 49 },
  size: { width: 704, height: 1280 },
  "start picture": { first_frame: "data:image/png;base64,AA" },
})) {
  test(`another ${name} makes a new clip, which leaves the sampler to Studio`, () => {
    assert.equal(samplerToSend(CLIP, { ...MADE, ...change }), undefined);
  });
}

test("another flow shift makes a new clip, the default one may be left out", () => {
  const clip = { ...CLIP, flow_shift: 8 };
  assert.equal(samplerToSend(clip, MADE, 8), "euler");
  assert.equal(samplerToSend(CLIP, MADE, 8), "euler");
  assert.equal(samplerToSend(clip, { ...MADE, flow_shift: 5 }, 8), undefined);
  assert.equal(samplerToSend({ ...clip, flow_shift: 5 }, MADE, 8), undefined);
  assert.equal(samplerToSend({ ...clip, flow_shift: 5 }, { ...MADE, flow_shift: 5 }, 8), "euler");
});

test("a clip from a picture needs its picture again", () => {
  const clip = { ...CLIP, conditioning: "i2va" };
  assert.equal(samplerToSend(clip, MADE), undefined);
  assert.equal(samplerToSend(clip, { ...MADE, first_frame: "data:image/png;base64,AA" }), "euler");
  assert.equal(samplerToSend(null, MADE), undefined);
});

test("the page asks for every clip, and only with the clip's own model loaded", () => {
  // assert.ok: a failure must not print the page.
  assert.ok(page.includes("lastRestored.current = video;"));
  assert.ok(/!recipeModelToReload\(restored, restoreStatusRef\.current, ggufQuantLabel\)\) \{\s*named\.sampler = samplerToSend\(restored, named, defaultFlowShift\);/.test(page));
});
