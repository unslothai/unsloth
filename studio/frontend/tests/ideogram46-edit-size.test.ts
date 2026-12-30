// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  editOutputSize,
  snapbackRequest,
  ideogram46SourceSize,
  matchSizeChoosable,
  matchSizeOmitted,
} from "../src/features/images/edit-conditioning.ts";

test("Ideogram 4.6 matches Image 1 on its 32 px reference grid (the backend's reference_snap_size)", () => {
  assert.deepEqual(ideogram46SourceSize(1000, 750), { width: 992, height: 736 });
  assert.deepEqual(ideogram46SourceSize(1024, 1024), { width: 1024, height: 1024 });
  assert.deepEqual(ideogram46SourceSize(8192, 4096), { width: 5792, height: 2880 });
  assert.equal(matchSizeChoosable("ideogram-4.6"), false);
  assert.equal(matchSizeChoosable("ideogram-4"), true);
});

test("Ideogram 4.6's Match Image 1 sends no size, so an equal explicit size stays explicit", () => {
  assert.equal(matchSizeOmitted("ideogram-4.6"), true);
  assert.equal(matchSizeOmitted("ideogram-4"), false);
  assert.equal(matchSizeOmitted("minimax-h3-image"), false);
});

test("a picture with a side under 256 px is enlarged to it, as the backend does", () => {
  assert.deepEqual(ideogram46SourceSize(200, 200), { width: 256, height: 256 });
  assert.deepEqual(ideogram46SourceSize(100, 300), { width: 256, height: 768 });
});

test("the panel shows the size an Ideogram 4.6 edit comes back at, not the grid it renders on", () => {
  const rendered = { width: 992, height: 736 };
  const shown = (width: number, height: number, family = "ideogram-4.6") =>
    editOutputSize("source", { width, height }, rendered, family);
  assert.deepEqual(shown(1000, 750), { width: 1000, height: 750 });
  assert.deepEqual(shown(200, 200), { width: 256, height: 256 });
  assert.deepEqual(shown(100, 300), { width: 256, height: 768 });
  assert.deepEqual(shown(1000, 750, "flux.2-klein"), rendered);
  assert.deepEqual(editOutputSize("custom", { width: 1000, height: 750 }, rendered, "ideogram-4.6"), rendered);
});

test("an edit sends the switch whenever leaving it out would do something else", () => {
  const sent = (sizing: "source" | "custom", restores: boolean, wanted: boolean) =>
    snapbackRequest(wanted, restores && sizing === "source", restores);
  assert.equal(sent("source", true, true), undefined);
  assert.equal(sent("source", true, false), false);
  // The model would restore a Custom size that equals the source's, and skip any other.
  assert.equal(sent("custom", true, false), false);
  assert.equal(sent("custom", true, true), true);
  for (const sizing of ["source", "custom"] as const) {
    assert.equal(sent(sizing, false, false), undefined);
    assert.equal(sent(sizing, false, true), true);
  }
});
