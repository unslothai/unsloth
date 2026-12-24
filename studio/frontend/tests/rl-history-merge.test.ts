// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { useTrainingRuntimeStore } =
  await import("../src/features/training/stores/training-runtime-store.ts");
const { parseRlHistory, parseRlLogHistory } =
  await import("../src/features/training/lib/training-sse-stream.ts");

function status(rl: Record<string, number>[]) {
  return {
    job_id: "job-1",
    phase: "training",
    is_training_running: true,
    message: "",
    error: null,
    details: null,
    metric_history: { rl },
  } as never;
}

test("a status poll that trails SSE keeps the reward points already shown", () => {
  useTrainingRuntimeStore.setState(
    useTrainingRuntimeStore.getInitialState?.() ?? {},
    true,
  );
  useTrainingRuntimeStore.setState({
    jobId: "job-1",
    rlMetricHistory: [1, 2, 3].map((step) => ({
      step,
      values: { reward: step, "rewards/r/mean": step },
    })),
  } as never);

  useTrainingRuntimeStore
    .getState()
    .applyStatus(status([{ step: 1, reward: 1, "rewards/r/mean": 1 }]));
  assert.deepEqual(
    useTrainingRuntimeStore.getState().rlMetricHistory.map((p) => p.step),
    [1, 2, 3],
  );

  useTrainingRuntimeStore.getState().applyStatus(
    status([
      { step: 1, reward: 1, "rewards/r/mean": 1 },
      { step: 4, reward: 4, "rewards/r/mean": 4 },
    ]),
  );
  assert.deepEqual(
    useTrainingRuntimeStore.getState().rlMetricHistory.map((p) => p.step),
    [1, 2, 3, 4],
  );
});

test("rl_method metrics and objective metrics fill separate histories", () => {
  const store = useTrainingRuntimeStore;
  const reset = () =>
    store.setState({
      ...store.getInitialState(),
      jobId: "job-1",
    } as never);

  reset();
  store
    .getState()
    .applyStatus(status([{ step: 1, reward: 1, rewards: { exact_match: 1 } }] as never));
  assert.deepEqual(store.getState().rlHistory, [
    { step: 1, reward: 1, rewards: { exact_match: 1 } },
  ]);
  assert.deepEqual(store.getState().rlMetricHistory, []);

  reset();
  store
    .getState()
    .applyStatus(status([{ step: 1, reward: 1, "rewards/r/mean": 1 }]));
  assert.deepEqual(store.getState().rlHistory, []);
  assert.deepEqual(store.getState().rlMetricHistory, [
    { step: 1, values: { reward: 1, "rewards/r/mean": 1 } },
  ]);
});

test("a stored history is read by exactly one of the two parsers", () => {
  const studio = [{ step: 1, reward: 1, rewards: { exact_match: 1 } }];
  assert.equal(parseRlHistory(studio).length, 1);
  assert.deepEqual(parseRlLogHistory(studio), []);
  const trl = [
    { step: 1, reward: 0, "rewards/r/mean": null },
    { step: 2, "rewards/chosen": 0.5, "rewards/rejected": -0.5 },
  ];
  assert.deepEqual(parseRlHistory(trl), []);
  assert.deepEqual(parseRlLogHistory(trl), [
    { step: 1, values: { reward: 0, "rewards/r/mean": null } },
    { step: 2, values: { "rewards/chosen": 0.5, "rewards/rejected": -0.5 } },
  ]);
});
