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
    [{ source: { id: null, onStage: true, aside: false } }, false],
    // Another picture is only looked at, or a run made the one on the stage.
    [{ source: { id: null, onStage: false, aside: true } }, false],
    [{ source: { id: null, onStage: false, aside: false } }, true],
    [{}, true],
    [{ source: { id: "a", onStage: false, aside: false } }, false],
    [{ source: { id: "b", onStage: false, aside: false } }, true],
    [{ source: { id: "b", onStage: false, aside: false }, next: "edit" }, false],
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

test("a picked strip picture is only shown in Reference or beside an upload, else worked on", () => {
  for (const [workflow, showsOnly] of [
    ["reference", true],
    ["create", false],
    ["edit", false],
    ["transform", false],
    ["inpaint", false],
    ["extend", false],
    ["upscale", false],
  ] as const) {
    assert.equal(stripPickShowsOnly(workflow, false), showsOnly, workflow);
    assert.equal(stripPickShowsOnly(workflow, true), true, workflow);
  }

  const page = readSrc("features/images/images-page.tsx");
  const show = page.slice(page.indexOf("const previewRecord ="), page.indexOf("const pickStripItem ="));
  assert.match(show, /const edit = editRequest\.current;\s*const claimed = \+\+previewRequest\.current;/);
  assert.match(
    show,
    /if \(edit === editRequest\.current && claimed === previewRequest\.current\) show\(image\);/,
  );
  assert.match(
    show,
    /if \(!stripPickShowsOnly\(useImageWorkflowStore\.getState\(\)\.workflow, upload\)\) return;\s*uploadAside\.current = upload;\s*pickVersion\(image\);/,
  );
  // The source's own thumbnail follows the same order.
  assert.match(show, /const showSourceAgain = \(\) => \{\s*if \(initSourceId !== null\)\s*return previewRecord\(initSourceId,/);
  // An example has its own tile in the strip, so it is not an upload.
  assert.match(page, /const holdsUpload = Boolean\(initImage\) && initSourceId === null && !onExample;/);
});

test("an uploaded picture that left the stage can be shown again, and returns when nothing else is shown", () => {
  const page = readSrc("features/images/images-page.tsx");
  assert.match(
    page,
    /const stageUpload = uploadOnStage \|\| \(initSourceId === null && selected\?\.id !== selectedId\) \|\| \(viewerEdit && initSourceId === selected\?\.id\) \? initImage : null;/,
  );
  // The live preview covers the source, so its thumbnail stays.
  assert.match(page, /const sourceOnStage =\s*!stagePreviewShown && \(stageUpload !== null \|\|/);
  assert.match(page, /onShow: at === 0 && !sourceOnStage \? showSourceAgain : undefined,/);
  assert.match(readSrc("features/create/composer-pictures.tsx"), /type="button"[\s\S]*?onClick=\{onShow\}/);
});

test("where the strip only shows pictures, the one on the stage can be used while a run is in progress", () => {
  const at = { hasSource: true, sourceOnStage: false, generating: true } as const;
  assert.equal(offersStagePicture({ ...at, pickShowsOnly: true }), true);
  assert.equal(offersStagePicture({ ...at, pickShowsOnly: true, hasSource: false }), true);
  assert.equal(offersStagePicture({ ...at, pickShowsOnly: true, sourceOnStage: true }), false);
  assert.equal(offersStagePicture({ ...at, pickShowsOnly: false }), false);
  assert.equal(offersStagePicture({ ...at, pickShowsOnly: false, generating: false }), true);
  assert.equal(offersStagePicture({ ...at, pickShowsOnly: false, generating: false, hasSource: false }), false);
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /const stageButton = stagePicture &&\s*offersStagePicture\(\{ pickShowsOnly,/);
  // In one column with the progress card, so it never covers it.
  assert.match(
    page,
    /pointer-events-none absolute flex flex-col items-center[\s\S]*?stageButton\}<\/div>[\s\S]*?<GenerateProgressStatus/,
  );
});
