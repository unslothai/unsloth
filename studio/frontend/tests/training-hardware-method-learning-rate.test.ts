// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// When the hardware check moves a Full fine-tuning draft to LoRA or QLoRA, the run starts at the recipe's adapter
// rate, as a manual method switch would, not at the full fine-tuning rate the draft held.

import assert from "node:assert/strict";
import test from "node:test";
import {
  installLocalStorageFake,
  registerStoreStubResolver,
} from "./helpers/kit.ts";
registerStoreStubResolver();
installLocalStorageFake();
const { setAuthFetchHandler } = await import("./helpers/store-stubs/auth.ts");
const { useTrainingConfigStore: store } = await import(
  "../src/features/training/stores/training-config-store.ts"
);
const { buildTrainingStartPayload } = await import(
  "../src/features/training/api/mappers.ts"
);

let bnb4Bit = false;

setAuthFetchHandler((input) => {
  if (input === "/api/system/hardware") {
    return Response.json({
      device_backend: "cuda",
      gpu: { vram_free_gb: bnb4Bit ? 4 : 100 },
    });
  }
  return Response.json({
    id: "org/model",
    model_type: "text",
    is_vision: false,
    is_audio: false,
    is_embedding: false,
    is_lora: false,
    model_size_bytes: 1024 ** 3,
    bnb_4bit: bnb4Bit,
    config: { training: { optim: "muon", learning_rate: 1e-4 } },
  });
});

async function pickFromFull(name: string) {
  store.getState().reset();
  store.getState().setTrainingMethod("full");
  store.getState().selectTrainingModel(name, "text");
  for (let i = 0; i < 100; i++) {
    const state = store.getState();
    if (
      state.modelDefaultsAppliedFor === name &&
      !state.isLoadingModelDefaults
    ) {
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  assert.fail(`model defaults for ${name} never applied`);
}

for (const [label, fourBit, method] of [
  ["LoRA", false, "lora"],
  ["QLoRA", true, "qlora"],
] as const) {
  test(`a Full draft moved to ${label} by the hardware check starts at the recipe rate`, async () => {
    bnb4Bit = fourBit;
    await pickFromFull(`org/${method}-model`);
    const state = store.getState();
    assert.equal(state.trainingMethod, method);
    const payload = buildTrainingStartPayload(state, null);
    assert.equal(payload.optim, "muon");
    assert.equal(Number(payload.learning_rate), 1e-4);
  });
}
