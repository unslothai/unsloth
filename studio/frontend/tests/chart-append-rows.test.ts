// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  createRowAppender,
  stepsOf,
} from "../src/features/studio/sections/charts/append-rows.ts";
import { useTrainingRuntimeStore } from "../src/features/training/stores/training-runtime-store.ts";
import { readSrc } from "./helpers/kit.ts";

type Point = { step: number; value?: number };
const points = (count: number): Point[] =>
  Array.from({ length: count }, (_, index) => ({ step: index + 1, value: index }));

function counted() {
  let made = 0;
  const append = createRowAppender((point: Point) => {
    made += 1;
    return point.value === undefined ? null : { step: point.step, loss: point.value };
  });
  return { append, made: () => made };
}

test("a new step of a long run makes one chart row, not all of them again", () => {
  const { append, made } = counted();
  const history = points(20_000);
  const first = append(history);
  const before = made();
  const next = append([...history, { step: 20_001, value: 7 }]);
  assert.equal(made() - before, 1);
  assert.equal(next.length, 20_001);
  assert.equal(next[19_999], first[19_999]);
  assert.deepEqual(next.at(-1), { step: 20_001, loss: 7 });
});

test("the rows equal a full rebuild for replaced, inserted, removed and valueless points", () => {
  const { append } = counted();
  const base = points(50);
  const edits: Point[][] = [
    base,
    [...base.slice(0, 49), { step: 50, value: 99 }],
    [...base.slice(0, 20), { step: 21 }, ...base.slice(21)],
    [...base.slice(0, 10), ...base.slice(15)],
    [...base.slice(0, 30), { step: 30.5, value: 3 }, ...base.slice(30)],
    base.slice(0, 12),
    [],
    points(3),
    [...points(3), { step: 9 }],
  ];
  for (const history of edits) {
    assert.deepEqual(append(history), counted().append(history));
  }
});

test("a step without a value for a chart keeps its rows, so the chart is not drawn again", () => {
  const { append } = counted();
  const history = points(5);
  const rows = append(history);
  assert.equal(append([...history, { step: 6 }]), rows);
  assert.equal(append([...history, { step: 6 }]), rows);
});

test("the steps of all histories come in order and once", () => {
  const all = points(4);
  assert.deepEqual(stepsOf(all, all, all), [1, 2, 3, 4]);
  assert.deepEqual(stepsOf(all, [{ step: 9 }, { step: 2 }], []), [1, 2, 3, 4, 9]);
  assert.deepEqual(stepsOf([{ step: 3 }, { step: 1 }, { step: 3 }], [], []), [1, 3]);
  assert.deepEqual(stepsOf([], [{ step: 5 }], []), [5]);
  assert.deepEqual(stepsOf(all, all, points(5)), [1, 2, 3, 4, 5]);
});

test("the charts use rows that grow with the run", () => {
  const content = readSrc("features/studio/sections/charts-content.tsx");
  assert.equal(content.match(/= rlRows\(/g)?.length, 5);
  assert.match(content, /stepsOf\(/);
  assert.equal(readSrc("features/studio/sections/charts-section.tsx").match(/useState\(\w+Rows\)/g)?.length, 4);
});

test("a new step does not search or sort the whole history", () => {
  const store = useTrainingRuntimeStore;
  store.getState().resetRuntime();
  let reads = 0;
  const watched = (step: number) =>
    Object.defineProperty({ value: 1, reward: 1 }, "step", {
      enumerable: true,
      get: () => {
        reads += 1;
        return step;
      },
    }) as unknown as { step: number; value: number };
  const history = Array.from({ length: 1_000 }, (_, index) => watched(index + 1));
  store.setState({
    jobId: "job",
    currentStep: 1_000,
    lossHistory: history,
    lrHistory: history,
    gradNormHistory: history,
    rlHistory: history,
  });
  const event = { job_id: "job", loss: 2, learning_rate: 3, grad_norm: 4, rl_metrics: { reward: 5 } };
  const send = (step: number, more: object = {}) =>
    store.getState().applyProgress({ ...event, step, ...more } as Parameters<ReturnType<typeof store.getState>["applyProgress"]>[0]);
  send(1_001);
  assert.ok(reads < 20, String(reads));
  assert.deepEqual(store.getState().lossHistory.at(-1), { step: 1_001, value: 2 });
  assert.deepEqual(store.getState().rlHistory.at(-1), { step: 1_001, reward: 5 });
  send(1_001, { loss: 8, rl_metrics: { eval_reward: 6 } });
  assert.deepEqual(store.getState().rlHistory.at(-1), { step: 1_001, reward: 5, eval_reward: 6 });
  assert.deepEqual(store.getState().lossHistory.at(-1), { step: 1_001, value: 8 });
  assert.equal(store.getState().lossHistory.length, 1_001);
  store.getState().resetRuntime();
});
