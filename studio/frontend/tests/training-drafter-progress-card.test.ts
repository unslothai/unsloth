// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const progress = readFileSync(
  new URL(
    "../src/features/studio/sections/progress-section.tsx",
    import.meta.url,
  ),
  "utf8",
);

function between(start: string, end: string): string {
  const from = progress.indexOf(start);
  assert.ok(from >= 0, `missing ${start}`);
  const to = progress.indexOf(end, from + start.length);
  assert.ok(to > from, `missing ${end} after ${start}`);
  return progress.slice(from, to);
}

const statsGrid = () =>
  between(
    '"grid gap-x-4 gap-y-3 pt-1 sm:grid-cols-2"',
    "studio.progress.elapsed",
  );
const timingRow = () => between("studio.progress.elapsed", "<LiveGpuPanel");
const progressRow = () =>
  between('<div className="flex flex-col gap-2">', "<MilestoneCallout");

test("the drafter phase hides main-run loss, LR and grad norm but keeps Model and Method", () => {
  const grid = statsGrid();
  const guardStart = grid.indexOf("{!isDrafter && (");
  assert.ok(guardStart >= 0, "stats are not guarded for the drafter phase");
  const guardEnd = grid.indexOf("</>", guardStart);
  const guarded = grid.slice(guardStart, guardEnd);
  const always = grid.slice(guardEnd);
  for (const key of [
    "studio.progress.loss",
    "studio.progress.lr",
    "studio.progress.gradNorm",
    "studio.progress.project",
  ]) {
    assert.ok(
      guarded.includes(key),
      `${key} should be hidden while the drafter trains`,
    );
  }
  for (const key of ["studio.progress.model", "studio.progress.method"]) {
    assert.ok(
      always.includes(key),
      `${key} should stay visible while the drafter trains`,
    );
    assert.ok(
      !guarded.includes(key),
      `${key} should not be hidden while the drafter trains`,
    );
  }
});

test("Model and Method split the row in half during the drafter phase", () => {
  assert.match(
    statsGrid(),
    /!isDrafter && \(data\.projectName \? "xl:grid-cols-6" : "xl:grid-cols-5"\)/,
  );
});

test("the drafter phase keeps Elapsed but hides ETA, steps/s and tokens", () => {
  const row = timingRow();
  const guardStart = row.indexOf("{!isDrafter && (");
  assert.ok(
    guardStart > 0,
    "timing details are not guarded for the drafter phase",
  );
  assert.ok(row.slice(0, guardStart).includes("formatDuration(elapsed)"));
  const guarded = row.slice(guardStart);
  for (const key of [
    "studio.progress.eta",
    "studio.progress.stepsPerSecond",
    "studio.progress.noStepsPerSecond",
    "studio.progress.tokens",
  ]) {
    assert.ok(
      guarded.includes(key),
      `${key} should be hidden while the drafter trains`,
    );
  }
});

test("the label row above the bar stays during the drafter phase so the card keeps its height", () => {
  const row = progressRow();
  const labelRow = row.indexOf(
    '<div className="flex justify-between text-xs text-muted-foreground">',
  );
  assert.ok(
    labelRow >= 0 && labelRow < row.indexOf("<Progress"),
    "no label row above the bar",
  );
  assert.ok(
    !row.slice(0, labelRow).includes("!isDrafter"),
    "label row is hidden for the drafter",
  );
  assert.match(
    row,
    /drafterPercent !== null \? `\$\{drafterPercent\}%` : "\\u00a0"/,
  );
  assert.ok(
    !row.slice(row.indexOf("<Progress")).includes("drafterPercent}%"),
    "percentage also rendered beside the bar",
  );
});

test("a run without a token count shows no count instead of 0", () => {
  assert.match(
    timingRow(),
    /\{!!data\.currentNumTokens && \(\s*<span>\{t\("studio\.progress\.tokens"/,
  );
});

test("the phase chip matches the bordered pills next to it", () => {
  assert.match(
    progress,
    /rounded-full border border-transparent px-2\.5 py-1 text-ui-10 font-semibold \$\{phaseColors\[data\.phase\]\}/,
  );
});
