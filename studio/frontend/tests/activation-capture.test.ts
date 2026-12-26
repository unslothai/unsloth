// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { computeOverlaySets } from "../src/features/studio/sections/activation-stats.ts";
import { installLocalStorageFake, registerStoreStubResolver } from "./helpers/kit.ts";
registerStoreStubResolver();
installLocalStorageFake();
const { useTrainingConfigStore: store } = await import(
  "../src/features/training/stores/training-config-store.ts"
);
const { buildTrainingStartPayload } = await import("../src/features/training/api/mappers.ts");
const { pollActivations } = await import("../src/features/training/hooks/use-activation-data.ts");

const snapshot = (step: number, values: (number | null)[] = [1]) => ({
  step,
  channels: values.map((_, i) => i),
  pinned: [],
  layers: { "0": values },
});
const settle = () => new Promise((resolve) => setTimeout(resolve, 30));

test("only runs the worker can capture ask for it", () => {
  const sent = () => buildTrainingStartPayload(store.getState(), null).enable_activation_capture;
  const base = { isAudioModel: false, isEmbeddingModel: false, modelType: "text", trainingMethod: "qlora" };
  store.setState({ ...base, enableActivationCapture: true } as never);
  assert.equal(sent(), true);
  for (const patch of [
    { isAudioModel: true },
    { isEmbeddingModel: true },
    { modelType: "embeddings" },
    { modelType: "decision" },
    { trainingMethod: "grpo" },
    { trainingMethod: "preference" },
  ]) {
    store.setState({ ...base, ...patch } as never);
    assert.equal(sent(), false, JSON.stringify(patch));
  }
});

test("a live run is polled from its last step, through a failed request, until stopped", async () => {
  const since: (number | undefined)[] = [];
  let seen: number[] = [];
  const replies = [[snapshot(0), snapshot(2)], new Error("offline"), [snapshot(4)]];
  const stop = pollActivations(
    "run",
    true,
    (records) => { seen = records.map((r) => r.step); },
    async (_run, after) => {
      since.push(after);
      const reply = replies.shift() ?? [];
      if (reply instanceof Error) throw reply;
      return reply;
    },
    1,
  );
  await settle();
  stop();
  const calls = since.length;
  await settle();
  assert.deepEqual(seen, [0, 2, 4]);
  assert.deepEqual(since.slice(0, 4), [undefined, 2, 2, 4]);
  assert.equal(since.length, calls);
});

test("a finished run is read once, and a reply after the view moved on is dropped", async () => {
  let calls = 0;
  let updates = 0;
  const fetchFn = async () => { calls += 1; return [snapshot(0)]; };
  pollActivations("run", false, () => { updates += 1; }, fetchFn, 1);
  await settle();
  assert.deepEqual([calls, updates], [1, 1]);
  pollActivations("other", true, () => { updates += 1; }, fetchFn, 1)();
  await settle();
  assert.deepEqual([calls, updates], [2, 1]);
});

test("overlays: dead never fired, onset dead stopped, constant barely moves, null is no sample", () => {
  const records = [0, 1, 2, 3, 4].map((step) =>
    snapshot(step, [0, step < 3 ? 1 : 0, 2, null, 1 + step]),
  );
  const at = (index: number) => {
    const { dead, onsetDead, constant } = computeOverlaySets(records, index);
    return [[...dead], [...onsetDead], [...constant]];
  };
  assert.deepEqual(at(4), [["0:0"], ["0:1"], ["0:2"]]);
  assert.deepEqual(at(2), [["0:0"], [], []]);

  records.push(snapshot(5, [null, null, null, null, null]));
  assert.deepEqual(at(5), [[], [], []], "a value missing now carries no overlay from older steps");
});
