// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const tab = readFileSync(
  new URL("../src/features/benchmarks/llama-bench/llama-bench-tab.tsx", import.meta.url),
  "utf8",
);

test("llama-bench draws with the shared tiles, bar chart and log popover", () => {
  assert.match(tab, /<StatTile/);
  assert.doesNotMatch(tab, /function Tile\(/);
  assert.match(tab, /<BarChart/);
  assert.doesNotMatch(tab, /bg-primary transition-\[width\]/);
  assert.match(tab, /<LogPopover\s+text=\{log\.map\(stripAnsi\)\.join\("\\n"\)\}/);
  // While it runs, and after it failed.
  assert.match(tab, /<RunLog log=\{running\.log\} \/>/);
  assert.match(tab, /<RunLog log=\{failedLog\} \/>/);
  assert.doesNotMatch(tab, /bg-black\/80/);
});

test("Past runs shows from the first saved run, so a lone run can be deleted", () => {
  assert.match(tab, /if \(runs\.length === 0\) return null;/);
  assert.doesNotMatch(tab, /runs\.length < 2/);
});

test("Past runs waits for the run to end, so rows landing above can't push it down", () => {
  assert.match(tab, /\{!busy && <SavedRuns \/>\}/);
});

test("a run takes the setup's place, and Stop goes once chat's model is loading back", () => {
  assert.match(tab, /\{busy \? \(\s*<LlamaBenchRunning \/>/);
  assert.match(tab, /running && !restoring\s*\? \(\) => \{/);
});
