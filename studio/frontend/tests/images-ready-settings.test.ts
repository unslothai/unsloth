// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";
import type { GalleryImage } from "../src/features/images/api.ts";

registerBundlerResolver();
const { DEFAULT_SIZE_LIMITS } = await import("../src/features/images/image-size.ts");
const { activeTier, draftEnhancement, draftSettings, qualityTiers, sizeChanged, tierSettings } = await import("../src/features/images/lib/quality-tiers.ts");
const { upscaledSize } = await import("../src/features/images/lib/upscale-size.ts");
const { estimateSeconds } = await import("../src/features/images/lib/time-estimate.ts");
const { explainedEdit, restorableSlots } = await import("../src/features/images/lib/edit-history.ts");
const { describePrompt } = await import("../src/features/images/edit-bar/edit-geometry.ts");

const image = (fields: Partial<GalleryImage>): GalleryImage =>
  ({ id: "x", width: 512, height: 512, steps: 8, batch_size: 1, generation_seconds: 10, ...fields }) as GalleryImage;

test("Detailed is offered only where more steps help", () => {
  for (const [steps, guidance, expected] of [
    [25, 4, [13, 25, 38]],
    [16, 1, [8, 16]],
    [4, 0, [4, 4]],
  ] as const) {
    const tiers = qualityTiers({ width: 1024, height: 1024, steps, guidance }, 100);
    assert.deepEqual(tiers.map((t) => t.steps), expected);
  }
});

test("a draft is smaller at the same shape, with fewer steps only where the model has them to spare", () => {
  const full = { width: 1344, height: 768, steps: 20, guidance: 4 };
  const draft = draftSettings(full, DEFAULT_SIZE_LIMITS);
  assert.ok(draft.width * draft.height < full.width * full.height * 0.7);
  assert.ok(Math.abs(draft.width / draft.height - 1344 / 768) < 0.05);
  assert.deepEqual([draft.steps, draft.guidance], [10, 4]);
  assert.equal(draftSettings({ ...full, steps: 4 }, DEFAULT_SIZE_LIMITS).steps, 4);
});

test("Enhance restores both sides when the draft rounded them independently", () => {
  for (const [width, height] of [[1024, 800], [800, 1024], [1536, 608], [608, 1536], [2048, 1952], [1024, 1024]]) {
    const target = { width, height };
    const draft = draftSettings({ ...target, steps: 20, guidance: 4 }, DEFAULT_SIZE_LIMITS);
    const { factor, resize } = draftEnhancement(draft, target, DEFAULT_SIZE_LIMITS);
    assert.deepEqual(upscaledSize(resize ?? draft, factor), target);
    if (width === height) assert.equal(resize, undefined);
  }
});

test("a tier keeps the picked shape and reads back as the active one", () => {
  const recipe = { width: 1024, height: 1024, steps: 20, guidance: 4 };
  const tiers = qualityTiers(recipe, 100);
  const wide = { width: 1344, height: 768, steps: 20, guidance: 4 };
  assert.equal(activeTier(tiers, wide), "recommended");
  const draft = tierSettings(tiers[0], wide, DEFAULT_SIZE_LIMITS);
  assert.ok(Math.abs(draft.width / draft.height - 1344 / 768) < 0.05);
  assert.equal(activeTier(tiers, draft), "draft");
  assert.equal(activeTier(tiers, { ...wide, steps: 21 }), null);
});

test("the estimate comes from comparable images only, scaled when close and absent when far", () => {
  const plan = { width: 512, height: 512, steps: 8, batch: 1, runs: 1, workflow: "txt2img" };
  const large = { ...plan, width: 2048, height: 2048 };
  const odd = [
    image({ warmup_render: true }),
    image({ hires_scale: 2 }),
    image({ workflow: "edit" }),
  ];
  for (const [asked, history, connection, seconds] of [
    [{ ...plan, runs: 3 }, [image({})], false, 30],
    [{ ...plan, steps: 16 }, [image({})], false, 20],
    [large, [image({})], false, null],
    [large, [image({})], true, 10],
    [plan, odd, false, null],
    [{ ...plan, workflow: "edit" }, odd, false, 10],
  ] as const) {
    assert.equal(estimateSeconds(asked, [...history], connection), seconds);
  }
});

test("Restore asks for every input that was kept, in order", () => {
  assert.equal(restorableSlots(image({})), null);
  assert.deepEqual(
    restorableSlots(image({ sources: { init: { id: "a" }, mask: { key: "m" }, marks: { key: "k" }, references: [{ key: "1" }, { key: "2" }] } })),
    { init: "init", mask: "mask", marks: "marks", references: ["references-0", "references-1"] },
  );
});

test("turning a saved size on its side is a change, turning a recommended one is not", () => {
  const [wide, tall] = [{ width: 1344, height: 768 }, { width: 768, height: 1344 }];
  assert.equal(sizeChanged(wide, tall, true), true);
  assert.equal(sizeChanged(tall, tall, true), false);
  assert.equal(sizeChanged(wide, tall, false), false);
  assert.equal(sizeChanged({ width: 1024, height: 1536 }, tall, false), true);
});

test("a viewer edit needs its flattened input, even if the marks reference is missing", () => {
  const viewer = image({ sources: { init: { id: "original" }, viewer_marked: true } });
  assert.equal(restorableSlots(viewer)?.marks, "marks");
});

test("restored pins go out again only with the words that explain them", () => {
  const pins = ["Make this blue", "Make this red"].map((text, i) => ({ id: i + 1, at: { x: 0.5, y: 0.5 }, text }));
  for (const marks of [{ drawn: false, pins }, { drawn: true, pins: [] }]) {
    const edit = { instruction: describePrompt("Keep it sunny", marks) };
    assert.equal(explainedEdit(edit, edit.instruction), edit);
    assert.equal(explainedEdit(edit, edit.instruction.replace("sunny", "dark")), edit);
    const longer = { instruction: `${edit.instruction}\n\nAdd a tree` };
    assert.equal(explainedEdit(longer, longer.instruction.replace("a tree", "two trees")), longer);
    assert.equal(explainedEdit(edit, "Put a tree behind the cars"), null);
  }
  const rewritten = { instruction: "The car at pin 1 is blue." };
  assert.equal(explainedEdit(rewritten, rewritten.instruction), rewritten);
  assert.equal(explainedEdit(null, "a red kite"), null);
  assert.match(readSrc("features/images/images-page.tsx"), /const readsPins = workflow === "edit" \|\| workflow === "reference";\s*const viewerEdit = readsPins \? explainedEdit\(restoredEdit, prompt\) : null;/);
});

test("restored pins are not combined with a localized layer", () => {
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /const hasPins = explainedEdit\(viewerEdit, prompt\) !== null;\s*const localizedMode = hasPins \? null : /);
  assert.match(page, /const localizedMode = viewerEdit \? null : localizedModeFor\(pickedLocalizedMode\);/);
  assert.match(page, /value=\{localizedMode \?\? "off"\}\s*disabled=\{hasPins\}/);
});

test("a restored marked picture cannot be cropped away from its clean original", () => {
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /const cropName = \(name: string\) => \(viewerEdit \? undefined : name\);/);
  const sources = page.match(/<SourceDropzone[^]*?\/>/g)!.filter((one) => one.includes("value={initImage}"));
  assert.equal(sources.length, 6);
  for (const one of sources) assert.match(one, /cropSubject=\{cropName\(/);
});
