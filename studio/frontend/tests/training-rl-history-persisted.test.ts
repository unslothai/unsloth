// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A finished GRPO run's persisted RL history (`metrics.rl_history`) feeds the same RL charts as a live run. */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { parseRlHistory } from "../src/features/training/lib/training-sse-stream.ts";

test("parseRlHistory keeps finite metrics per positive step, sorted, last write wins", () => {
  const history = parseRlHistory([
    { step: 2, reward: 0.5, kl: 0.01, rewards: { exact_match: 0.5, bad: "x" } },
    { step: 1, reward: 0.25, completion_length: 120 },
    { step: 0, reward: 9 },
    { step: 3 },
    { step: "4", reward: 1 },
    null,
    { step: 2, reward: 0.75 },
    { step: 5, reward: Number.NaN, kl: 0.02 },
  ]);
  assert.deepEqual(history, [
    { step: 1, reward: 0.25, completion_length: 120 },
    { step: 2, reward: 0.75 },
    { step: 5, kl: 0.02 },
  ]);
});

test("parseRlHistory is empty for SFT runs and older backends", () => {
  assert.deepEqual(parseRlHistory(undefined), []);
  assert.deepEqual(parseRlHistory(null), []);
  assert.deepEqual(parseRlHistory([]), []);
  assert.deepEqual(parseRlHistory({ step: 1, reward: 1 }), []);
});

test("the historical run view passes the persisted RL history to the charts", () => {
  const view = readFileSync(
    new URL("../src/features/studio/historical-training-view.tsx", import.meta.url),
    "utf8",
  );
  assert.match(view, /parseRlHistory\(detail\.metrics\.rl_history\)/);
  assert.match(view, /<ChartsSection[\s\S]*rlHistory=\{rlHistory\}[\s\S]*\/>/);
});
