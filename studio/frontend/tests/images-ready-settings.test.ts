// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";
import type { GalleryImage } from "../src/features/images/api.ts";

registerBundlerResolver();
const { DEFAULT_SIZE_LIMITS } = await import("../src/features/images/image-size.ts");
const { activeTier, draftSettings, qualityTiers, tierSettings } = await import("../src/features/images/lib/quality-tiers.ts");
const { estimateSeconds } = await import("../src/features/images/lib/time-estimate.ts");
const { hasVersions, restorableSlots, versionPath } = await import("../src/features/images/lib/edit-history.ts");

const image = (fields: Partial<GalleryImage>): GalleryImage =>
  ({ id: "x", width: 512, height: 512, steps: 8, batch_size: 1, generation_seconds: 10, ...fields }) as GalleryImage;

test("Detailed is offered only where more steps help", () => {
  for (const [steps, guidance, draftSteps, expected] of [
    [25, 4, 13, ["draft", "recommended", "detailed"]],
    [16, 1, 8, ["draft", "recommended"]],
    [4, 0, 4, ["draft", "recommended"]],
  ] as const) {
    const tiers = qualityTiers({ width: 1024, height: 1024, steps, guidance }, 100);
    assert.deepEqual(tiers.map((t) => t.id), expected);
    assert.equal(tiers[0].steps, draftSteps);
  }
  assert.equal(qualityTiers({ width: 1024, height: 1024, steps: 50, guidance: 4 }, 60)[2].steps, 60);
});

test("a draft is smaller at the same shape, with fewer steps only where the model has them to spare", () => {
  const full = { width: 1344, height: 768, steps: 20, guidance: 4 };
  const draft = draftSettings(full, DEFAULT_SIZE_LIMITS);
  assert.ok(draft.width * draft.height < full.width * full.height * 0.7);
  assert.ok(Math.abs(draft.width / draft.height - 1344 / 768) < 0.05);
  assert.deepEqual([draft.steps, draft.guidance], [10, 4]);
  assert.equal(draftSettings({ ...full, steps: 4 }, DEFAULT_SIZE_LIMITS).steps, 4);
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
  const three = [12, 10, 11].map((s) => image({ generation_seconds: s }));
  const odd = [
    image({ warmup_render: true }),
    image({ hires_scale: 2 }),
    image({ workflow: "edit" }),
    image({ generation_seconds: null }),
  ];
  for (const [asked, history, connection, seconds] of [
    [{ ...plan, runs: 3 }, three, false, 33],
    [{ ...plan, steps: 16 }, [image({})], false, 20],
    [large, [image({})], false, null],
    [large, [image({})], true, 10],
    [plan, odd, false, null],
    [{ ...plan, workflow: "edit" }, odd, false, 10],
  ] as const) {
    assert.equal(estimateSeconds(asked, [...history], connection), seconds);
  }
});

test("versions link a picture to what it was edited from, in both directions", () => {
  const original = image({ id: "a" });
  const edit = image({ id: "b", sources: { init: { id: "a" } } });
  const upload = image({ id: "c", sources: { init: { key: "f00" } } });
  assert.equal(hasVersions(edit, []), true);
  assert.equal(hasVersions(original, [original, edit]), true);
  assert.equal(hasVersions(upload, [original, edit, upload]), false);
  const tree = [original, { ...edit, parent_id: "a" }, image({ id: "d", parent_id: "a" }), image({ id: "e", parent_id: "b" })];
  assert.deepEqual([...versionPath(tree, "e")].sort(), ["a", "b", "e"]);
});

test("Restore asks for every input that was kept, in order", () => {
  assert.equal(restorableSlots(image({})), null);
  assert.deepEqual(
    restorableSlots(image({ sources: { init: { id: "a" }, mask: { key: "m" }, marks: { key: "k" }, references: [{ key: "1" }, { key: "2" }] } })),
    { init: "init", mask: "mask", marks: "marks", references: ["references-0", "references-1"] },
  );
});
