// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import { offersStagePicture, stripPickShowsOnly, toolTakesStage } from "../src/features/images/lib/tool-source.ts";
import { upscaledSize } from "../src/features/images/lib/upscale-size.ts";
import { readSrc } from "./helpers/kit.ts";

test("changing tools keeps an uploaded picture, and otherwise takes the one on the stage", () => {
  const from = { open: "edit", stageId: "a", next: "inpaint", source: null } as const;
  for (const [change, takes] of [
    [{ source: { id: null, onStage: true } }, false],
    [{}, true],
    [{ source: { id: "a", onStage: false } }, false],
    [{ source: { id: "b", onStage: false } }, true],
    [{ source: { id: "b", onStage: false }, next: "edit" }, false],
    [{ next: "create" }, false],
    [{ stageId: null, next: "edit" }, false],
  ] as const)
    assert.equal(toolTakesStage({ ...from, ...change }), takes, JSON.stringify(change));
});

test("an upscale shows the size it really comes out at", () => {
  for (const [width, height, scale, expected] of [
    [512, 384, 2, { width: 1024, height: 768 }],
    [1360, 768, 2, { width: 2048, height: 1152 }],
    [1024, 1024, 4, { width: 2048, height: 2048 }],
    [2048, 1152, 2, null],
  ] as const)
    assert.deepEqual(upscaledSize({ width, height }, scale), expected);
});

test("in Reference a picked strip picture is only shown, other tools work on it", () => {
  for (const [workflow, showsOnly] of [
    ["reference", true],
    ["create", false],
    ["edit", false],
    ["transform", false],
    ["inpaint", false],
    ["extend", false],
    ["upscale", false],
  ] as const)
    assert.equal(stripPickShowsOnly(workflow), showsOnly, workflow);

  const page = readSrc("features/images/images-page.tsx");
  const show = page.slice(page.indexOf("const showItem ="), page.indexOf("const pickStripItem ="));
  assert.match(show, /const edit = editRequest\.current;\s*const claimed = \+\+previewRequest\.current;/);
  assert.match(
    show,
    /edit === editRequest\.current &&\s*claimed === previewRequest\.current &&\s*stripPickShowsOnly\(useImageWorkflowStore\.getState\(\)\.workflow\) &&\s*pickVersion\(image\)/,
  );
});

test("the picture on the stage can become the reference while a run is in progress", () => {
  const at = { hasSource: true, sourceOnStage: false, generating: true } as const;
  assert.equal(offersStagePicture({ ...at, workflow: "reference" }), true);
  assert.equal(offersStagePicture({ ...at, workflow: "reference", hasSource: false }), true);
  assert.equal(offersStagePicture({ ...at, workflow: "reference", sourceOnStage: true }), false);
  assert.equal(offersStagePicture({ ...at, workflow: "edit" }), false);
  assert.equal(offersStagePicture({ ...at, workflow: "edit", generating: false }), true);
  assert.equal(offersStagePicture({ ...at, workflow: "edit", generating: false, hasSource: false }), false);
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /const stageButton = stagePicture &&\s*offersStagePicture\(\{ workflow,/);
  // In one column with the progress card, so it never covers it.
  assert.match(
    page,
    /pointer-events-none absolute flex flex-col items-center[\s\S]*?stageButton\}<\/div>[\s\S]*?<GenerateProgressStatus/,
  );
});
