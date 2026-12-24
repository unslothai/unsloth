// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  installLocalStorageFake,
  registerStoreStubResolver,
} from "./helpers/kit.ts";

registerStoreStubResolver();
installLocalStorageFake();

const { useTrainingConfigStore } = await import(
  "../src/features/training/stores/training-config-store.ts"
);
const { effectiveTrainingObjective } = await import(
  "../src/features/training/lib/rl-roles.ts"
);
const { LR_DEFAULT_GRPO, LR_DEFAULT_PREFERENCE } = await import(
  "../src/config/training.ts"
);

for (const objective of ["dpo", "orpo"] as const) {
  test(`GRPO's zero KL coefficient falls back to ${objective}'s default beta`, () => {
    const store = useTrainingConfigStore;
    store.getState().reset();
    store.setState({ trainingObjective: "grpo", rlBeta: 0 });
    store.getState().setTrainingObjective(objective);
    assert.equal(store.getState().trainingObjective, objective);
    assert.equal(store.getState().rlBeta, null);
  });
}

test("a positive beta carries over between objectives", () => {
  const store = useTrainingConfigStore;
  store.getState().reset();
  store.setState({ trainingObjective: "grpo", rlBeta: 0.2 });
  store.getState().setTrainingObjective("dpo");
  assert.equal(store.getState().rlBeta, 0.2);
});

for (const method of ["grpo", "preference"] as const) {
  test(`the ${method} method clears and blocks the RL objective`, () => {
    const store = useTrainingConfigStore;
    store.getState().reset();
    store.getState().setTrainingObjective("dpo");
    store.getState().setTrainingMethod(method);
    assert.equal(store.getState().trainingObjective, "sft");
    assert.equal(
      store.getState().learningRate,
      method === "grpo" ? LR_DEFAULT_GRPO : LR_DEFAULT_PREFERENCE,
    );
    store.getState().setTrainingObjective("grpo");
    assert.equal(store.getState().trainingObjective, "sft");
    // A stored objective never reaches the request next to the method's own rl_method.
    assert.equal(
      effectiveTrainingObjective({
        ...store.getState(),
        trainingObjective: "grpo",
      }),
      "sft",
    );
  });
}
