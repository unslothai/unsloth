// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A refused FP8 load leaves the record key unchanged, so a failure nonce is needed.

import assert from "node:assert/strict";
import test from "node:test";

import { reseedAction } from "../src/lib/failed-load-reseed.ts";
import { readSrc } from "./helpers/kit.ts";

test("a failed load with the old build resident reseeds from that build", () => {
  assert.equal(reseedAction({ loaded: true }, true, true), "record");
});

test("a failed load that left nothing loaded shows Auto, not the refused pick", () => {
  assert.equal(reseedAction({ loaded: false }, false, true), "auto");
});

test("a plain unload keeps the user's picks, and an unknown status changes nothing", () => {
  assert.equal(reseedAction({ loaded: false }, false, false), "none");
  assert.equal(reseedAction(null, false, true), "none");
  assert.equal(reseedAction({ loaded: true }, false, true), "none");
});

for (const [page, path] of [
  ["images", "features/images/images-page.tsx"],
  ["video", "features/video/video-page.tsx"],
] as const) {
  const src = readSrc(path);

  test(`${page}: both failure paths bump the reseed after re-reading status`, () => {
    const bumps = src.match(/void refreshStatus\(\)\.finally\(\(\) => setFailedLoadReseed\(\(n\) => n \+ 1\)\);/g) ?? [];
    // Images has a third: the cancelled question for files the new settings need.
    assert.equal(bumps.length, page === "images" ? 3 : 2, "the polled phase: error branch and the start-request catch");
    const errorBranch = src.slice(src.indexOf('if (p.phase === "error") {'));
    assert.match(errorBranch.slice(0, errorBranch.indexOf("return;")), /setFailedLoadReseed/);
    const startCatch = src.slice(src.indexOf('reportLoadFailure(err, "Failed to start load")'));
    assert.match(startCatch.slice(0, 300), /setFailedLoadReseed/);
  });

  test(`${page}: the reseed effect runs on the failure nonce and snaps every Advanced select`, () => {
    assert.match(src, /\}, \[resolvedKey, failedLoadReseed\]\);/);
    const effect = src.slice(src.indexOf("const action = reseedAction(status, record != null, afterFailedLoad);"));
    const autoBranch = effect.slice(0, effect.indexOf("return;"));
    for (const setter of ["setMemoryMode", "setAttentionBackend", "setInt8Attention"]) {
      assert.match(autoBranch, new RegExp(`${setter}\\("auto"\\)`));
    }
    assert.match(autoBranch, /reseedPrecision\(\{ transformerQuant: "auto", textEncoderQuant: "auto" \}, afterFailedLoad\)/);
  });
}
