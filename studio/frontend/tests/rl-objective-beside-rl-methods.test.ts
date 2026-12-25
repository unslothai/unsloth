// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { installLocalStorageFake, registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();
installLocalStorageFake();

const { parseRlHistory, parseTrlHistory } = await import(
  "../src/features/training/lib/training-sse-stream.ts"
);
const { effectiveTrainingObjective } = await import(
  "../src/features/training/lib/rl-roles.ts"
);
const { loadYamlTrainingConfig, useTrainingConfigStore } = await import(
  "../src/features/training/stores/training-config-store.ts"
);
const { LR_DEFAULT_GRPO } = await import("../src/config/training.ts");

test("each history row reaches only the charts that read its keys", () => {
  const named = { step: 1, reward: 0.5, kl: 0.1, rewards: { exact_match: 1 } };
  const trl = { step: 2, reward: 0.7, "rewards/exact_answer/mean": 1 };
  assert.deepEqual(parseRlHistory([named, trl]), [named]);
  assert.deepEqual(parseTrlHistory([named, trl]), [
    { step: 2, values: { reward: 0.7, "rewards/exact_answer/mean": 1 } },
  ]);
});

test("picking the GRPO or Preference method drops an RL objective", () => {
  const store = useTrainingConfigStore;
  for (const method of ["grpo", "preference"] as const) {
    store.setState(store.getInitialState(), true);
    store.setState({ modelType: "text", trainingMethod: "lora" });
    store.getState().setTrainingObjective("dpo");
    assert.equal(effectiveTrainingObjective(store.getState()), "dpo");
    store.getState().setTrainingMethod(method);
    assert.equal(store.getState().trainingObjective, "sft");
    store.getState().setTrainingObjective("grpo");
    assert.equal(store.getState().trainingObjective, "sft");
  }
});

test("a YAML objective refused under the GRPO method leaves GRPO's learning rate", () => {
  const store = useTrainingConfigStore;
  store.setState(store.getInitialState(), true);
  store.setState({ modelType: "text", trainingMethod: "lora" });
  store.getState().setTrainingMethod("grpo");
  const outcome = loadYamlTrainingConfig(
    {} as never,
    { trainingObjective: "dpo" },
    false,
  );
  assert.equal(outcome, "objectiveDropped");
  assert.equal(store.getState().learningRate, LR_DEFAULT_GRPO);
});
