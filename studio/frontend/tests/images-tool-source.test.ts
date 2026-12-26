// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import { toolTakesStage } from "../src/features/images/lib/tool-source.ts";
import { upscaledSize } from "../src/features/images/lib/upscale-size.ts";
import { readSrc } from "./helpers/kit.ts";

test("changing tools keeps an uploaded picture, and otherwise takes the one on the stage", () => {
  const upload = { id: null, onStage: true };
  const from = { open: "edit", stageId: "a" } as const;
  assert.equal(
    toolTakesStage({ ...from, next: "inpaint", source: upload }),
    false,
  );
  assert.equal(
    toolTakesStage({ ...from, next: "inpaint", source: null }),
    true,
  );
  assert.equal(
    toolTakesStage({
      ...from,
      next: "inpaint",
      source: { id: "a", onStage: false },
    }),
    false,
    "already on it",
  );
  assert.equal(
    toolTakesStage({
      ...from,
      next: "inpaint",
      source: { id: "b", onStage: false },
    }),
    true,
    "a newer result is what the stage shows",
  );
  assert.equal(
    toolTakesStage({
      ...from,
      next: "edit",
      source: { id: "b", onStage: false },
    }),
    false,
    "pressing the open tool again changes nothing",
  );
  assert.equal(
    toolTakesStage({ ...from, next: "create", source: null }),
    false,
  );
  assert.equal(
    toolTakesStage({ ...from, stageId: null, next: "edit", source: null }),
    false,
  );
});

test("an upscale shows the size it really comes out at", () => {
  assert.deepEqual(upscaledSize({ width: 512, height: 384 }, 2), {
    width: 1024,
    height: 768,
  });
  assert.deepEqual(upscaledSize({ width: 1360, height: 768 }, 2), {
    width: 2048,
    height: 1152,
  });
  assert.deepEqual(upscaledSize({ width: 1024, height: 1024 }, 4), {
    width: 2048,
    height: 2048,
  });
  assert.equal(upscaledSize({ width: 2048, height: 1152 }, 2), null);
});

test("the form alone starts a run, so one click never makes two", () => {
  for (const page of ["images/images-page", "video/video-page"]) {
    const [arrow] =
      readSrc(`features/${page}.tsx`).match(
        /<RunArrow\s+type="submit"[\s\S]*?\/>/,
      ) ?? [];
    assert.ok(arrow, page);
    assert.doesNotMatch(arrow, /onClick/);
  }
});

test("a tool showing an example still offers the user's own picture, which replaces it", async () => {
  const { EXAMPLE_SLOTS, WORKFLOW_SLOTS } = await import(
    "../src/features/images/workflows.ts"
  );
  assert.deepEqual(Object.keys(EXAMPLE_SLOTS), Object.keys(WORKFLOW_SLOTS));
  for (const { before } of Object.values(EXAMPLE_SLOTS))
    assert.match(before, /this example, or$/);
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /onExample \? EXAMPLE_SLOTS : WORKFLOW_SLOTS/);
  assert.match(page, /const takesMoreImages = usesExtras && !onExample &&/);
});
