// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { assetLabel } = await import("../src/features/hub/download-manager/required-assets.ts");
const { stagedEntryKey } = await import("../src/features/hub/download-manager/staged-run.ts");
const { hubPlanStepLabel } = loadWithStubs<{
  hubPlanStepLabel: (plan: unknown, entry: unknown, running: boolean) => string;
}>(new URL("../src/features/hub/download-manager/hub-plan-progress.tsx", import.meta.url), {
  "react/jsx-runtime": {},
  "zustand/react/shallow": {},
  "./download-manager-controller": {},
  "./download-presentation": {},
  "./download-progress-bar": {},
  "./required-assets": { assetLabel },
  "./staged-run": { stagedEntryKey },
});

const model = { repoId: "unsloth/Z-Image-Turbo-GGUF", files: ["z-image-turbo-Q8_0.gguf"], bytes: 7, checkpoint: true };
const companions = {
  repoId: "unsloth/Z-Image-Turbo",
  files: ["text_encoder/model.safetensors", "vae/diffusion_pytorch_model.safetensors"],
  bytes: 8,
  checkpoint: false,
};

test("the card names the running step and where it is in the plan", () => {
  const plan = { id: 1, entries: [model, companions], remaining: [model, companions] };
  assert.equal(hubPlanStepLabel(plan, model, true), "Model file · 1 of 2");
  assert.equal(hubPlanStepLabel(plan, companions, true), "Encoder & decoder · 2 of 2");
  // The second file can finish first.
  assert.equal(hubPlanStepLabel({ ...plan, remaining: [model] }, model, true), "Model file · 1 of 2");
  assert.equal(hubPlanStepLabel({ ...plan, entries: [companions] }, companions, true), "Encoder & decoder");
  assert.equal(hubPlanStepLabel(plan, model, false), "Queued");
});

test("each bar of the card is one running job's, as its downloads panel row shows it (#14061)", () => {
  const source = readSrc("features/hub/download-manager/hub-plan-progress.tsx");
  assert.match(source, /presentedProgress\(job\)/);
  assert.doesNotMatch(source, /plan\.entries\.reduce/, "a plan-wide total is back on the card");
});
