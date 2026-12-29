// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import { toolTakesStage } from "../src/features/images/lib/tool-source.ts";
import { upscaledSize } from "../src/features/images/lib/upscale-size.ts";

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
