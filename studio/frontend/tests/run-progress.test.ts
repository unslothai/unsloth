// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { createRunProgress } from "../src/lib/run-progress.ts";

test("a step reaches the listeners once, and the same step again reaches nobody", () => {
  const progress = createRunProgress<{ step: number }>();
  const seen: (number | null)[] = [];
  const stop = progress.subscribe(() => seen.push(progress.get()?.step ?? null));
  const first = { step: 1 };
  progress.set(first);
  progress.set(first);
  progress.set((previous) => previous);
  progress.set((previous) => ({ step: (previous?.step ?? 0) + 1 }));
  progress.set(null);
  progress.set(null);
  assert.deepEqual(seen, [1, 2, null]);
  stop();
  progress.set(first);
  assert.equal(seen.length, 3);
  assert.equal(progress.get(), first);
});

test("the image and video pages render for a run's first preview, not for every step", () => {
  for (const page of ["images/images-page.tsx", "video/video-page.tsx"]) {
    const source = readFileSync(new URL(`../src/features/${page}`, import.meta.url), "utf8");
    assert.ok(!/\[genStep, setGenStep\] = useState/.test(source), page);
    // Only the wall, the stop ring and the stage follow the steps; the page itself reads no more than this.
    const body = source.slice(source.search(/export (default )?function (Images|Video)Page/));
    const reads = body.match(/useRunProgress\([^)]*\)/g) ?? [];
    assert.ok(reads.every((read) => read === "useRunProgress(genProgress, hasStepPreview)"), `${page}: ${reads}`);
    assert.match(source, /<RunWall[\s\S]{0,160}progress=\{genProgress\}/, page);
    assert.match(source, /<RunStopRing progress=\{genProgress\}/, page);
  }
});
