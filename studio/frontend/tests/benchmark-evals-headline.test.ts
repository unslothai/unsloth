// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import type { BenchmarkRunDetail } from "../src/features/benchmark/api/benchmark-api.ts";
import { runHeadline } from "../src/features/benchmark/lib/run-headline.ts";

const sample = { doc_id: 0, question: "q", target: "t", correct: true };
const run: BenchmarkRunDetail = {
  id: "r",
  task: "copa",
  model: "m",
  metrics: [{ name: "acc,none", score: 0.8 }],
  default_metric: "acc,none",
  n_samples: 100,
  created_at: "2026-01-01T00:00:00Z",
  output_path: "",
  samples: [sample, { ...sample, doc_id: 1, correct: false }],
  correct_count: 1,
  total_count: 2,
};

test("a run with its samples shows how many were correct", () => {
  assert.deepEqual(runHeadline(run, "Accuracy"), { label: "Accuracy", pct: 50, detail: "1/2" });
});

test("a run whose samples were not saved shows its stored score, not 0%", () => {
  const bare = { ...run, samples: [], correct_count: 0, total_count: 100 };
  assert.deepEqual(runHeadline(bare, "Accuracy"), { label: "acc,none", pct: 80 });
});
