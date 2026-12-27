// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { generatePhaseLabel, sameGenerateProgress } = await import(
  "../src/lib/media-generate-phase.ts"
);

test("each phase gets its own label next to the spinner", () => {
  assert.equal(generatePhaseLabel({ phase: "encode", step: 0, total: 8 }), "Encoding prompt…");
  assert.equal(generatePhaseLabel({ phase: "denoise", step: 0, total: 8 }), "Denoising please wait…");
  assert.equal(
    generatePhaseLabel({ phase: "denoise", step: 3, total: 8 }),
    "Denoising please wait… \u2022 Step 3/8",
  );
  assert.equal(generatePhaseLabel({ phase: "decode", step: 8, total: 8 }), "Decoding…");
  assert.equal(
    generatePhaseLabel({ phase: "decode", step: 8, total: 8 }, { hasAudio: true }),
    "Decoding video and audio…",
  );
  assert.equal(generatePhaseLabel({ phase: "export", step: 8, total: 8 }), "Encoding video…");
});

test("a missing phase (sd.cpp) reads as denoising, with the ETA when known", () => {
  const label = generatePhaseLabel({ phase: null, step: 2, total: 4, eta_seconds: 5 });
  assert.match(label, /^Denoising please wait… \u2022 Step 2\/4 · ~/);
  assert.match(
    generatePhaseLabel({ phase: "denoise", step: 2, total: 4, eta_seconds: 5, eta_without_decode: true }),
    / · ~5s, then decoding$/,
  );
});

test("a new preview re-renders even when nothing else moved", () => {
  const a = { step: 2, eta_seconds: 1, phase: "denoise", preview_seq: 1 };
  assert.equal(sameGenerateProgress(a, { ...a }), true);
  assert.equal(sameGenerateProgress(a, { ...a, preview_seq: 2 }), false);
  assert.equal(sameGenerateProgress({ step: 1, phase: "encode" }, { step: 1, phase: "denoise" }), false);
});

test("the FLUX.3 enhance phase is labelled as such, not as denoising", () => {
  assert.equal(generatePhaseLabel({ phase: "enhance", step: 0, total: 16 }), "Enhancing prompt…");
});

test("a long decode shows its part or its time, and an estimate only when there is one", () => {
  const decode = { phase: "decode", step: 8, total: 8 };
  const label = (given: object) => generatePhaseLabel({ ...decode, ...given });
  assert.equal(label({ phase_seconds: 4 }), "Decoding…");
  assert.equal(label({ phase_seconds: 200.4 }), "Decoding… \u2022 3m 20s so far");
  assert.equal(label({ phase_seconds: 3019 }), "Decoding… \u2022 50m 19s so far");
  assert.equal(label({ phase_seconds: 7260, eta_seconds: 30 }), "Decoding… \u2022 ~30s");
  assert.equal(label({ phase_seconds: 90, phase_fraction: 0.333, eta_seconds: 180 }), "Decoding… \u2022 33% · ~180s");
  // The card is narrow, so the time comes instead of "video and audio".
  assert.equal(generatePhaseLabel({ ...decode, phase_seconds: 7260 }, { hasAudio: true }), "Decoding… \u2022 2h 1m so far");
  assert.equal(sameGenerateProgress({ ...decode, phase_seconds: 7.1 }, { ...decode, phase_seconds: 7.8 }), true);
  assert.equal(sameGenerateProgress({ ...decode, phase_seconds: 7.8 }, { ...decode, phase_seconds: 8.1 }), false);
});
