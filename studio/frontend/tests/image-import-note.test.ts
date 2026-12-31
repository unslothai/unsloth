// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { notAppliedNote } from "../src/features/images/lib/image-metadata.ts";

const BLAME = "This model or build does not support them.";

test("the note of an import blames the model or build for an entry without a reason of its own", () => {
  for (const item of ["sampler Euler", "negative prompt", "Clip skip 3", "variation seed 99 (strength 0.3)", "hires fix (Hires upscale: 2)"])
    assert.equal(notAppliedNote([item]), `Not applied: ${item}. ${BLAME}`);
  assert.equal(
    notAppliedNote(["LoRA ink (not installed)", "sampler Euler"]),
    `Not applied: LoRA ink (not installed), sampler Euler. ${BLAME}`,
  );
});

test("the note of an import blames nothing when every entry gives its reason", () => {
  const items = [
    "LoRA ink (not installed)",
    "LoRA ink.safetensors (add it by hand)",
    "LoRA ink.safetensors (strength 0.65, add it by hand)",
    "LoRA ink.safetensors (strength 0.65, load its model first)",
    "LoRA ink.safetensors (strength 0.5 for another sampler left out)",
    "LoRA b/ink (named twice, weight 0.3 left out)",
    "LoRA ink (ambiguous: 2 adapters named ink)",
    "LoRA ink weight 3 (clamped to 2)",
    "LoRA ink (over the 8 adapter limit)",
    "LoRA ink (model changed during import)",
    "LoRA ink (the installed LoRAs could not be listed)",
    "Steps 150 (clamped to 100)",
    "Fast CFG 0.5 (not available for this model)",
    "prompt emphasis ((red:1.2)) is passed as plain text",
  ];
  for (const item of items) assert.equal(notAppliedNote([item]), `Not applied: ${item}.`);
  assert.equal(notAppliedNote(items), `Not applied: ${items.join(", ")}.`);
});

test("the note of an import from a newer version asks for the update", () => {
  const update = "It was made with a newer Unsloth; update to use every setting.";
  assert.equal(notAppliedNote([], true), update);
  assert.equal(notAppliedNote(["sampler Euler"], true), `Not applied: sampler Euler. ${update}`);
});
