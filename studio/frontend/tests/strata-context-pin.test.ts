// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Strata serves GGUF files but reports `is_gguf: false`, so its context pin must not be cleared as a non-GGUF's.

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

installLocalStorageFake();
register("./store-settings-resolver.mjs", import.meta.url);

const { useChatRuntimeStore } = await import(
  "../src/features/chat/stores/chat-runtime-store.ts"
);
const { applyActiveModelStatusToStore } = await import(
  "../src/features/chat/lib/apply-inference-status-to-store.ts"
);

const MODEL = "unsloth/Qwen4-35B-A3B-GGUF";
const VARIANT = "UD-IQ3_XXS";

function pinAfterStatus(
  pin: number | null,
  requested: number,
  { engine = "strata", checkpoint = MODEL, edited = pin } = {},
) {
  useChatRuntimeStore.setState({
    modelLoading: false,
    activeGgufVariant: VARIANT,
    customContextLength: edited,
    loadedCustomContextLength: pin,
    params: { ...useChatRuntimeStore.getState().params, checkpoint },
  });
  applyActiveModelStatusToStore(
    {
      active_model: MODEL,
      model_identifier: MODEL,
      gguf_variant: VARIANT,
      engine,
      is_gguf: false,
      requested_context_length: requested,
      context_length: requested || 131072,
      context_length_enforced: true,
    } as never,
    { previousCheckpoint: checkpoint },
  );
  return useChatRuntimeStore.getState().customContextLength;
}

test("a status update keeps the context a Strata model was loaded with", () => {
  assert.equal(pinAfterStatus(262144, 262144), 262144);
  assert.equal(pinAfterStatus(32768, 32768), 32768);
});

test("a fresh page reads the context back from a running Strata model", () => {
  assert.equal(pinAfterStatus(null, 1048576, { checkpoint: "" }), 1048576);
  assert.equal(pinAfterStatus(null, 0, { checkpoint: "" }), null);
});

test("Auto on Strata stays Auto, and another client's reload is adopted", () => {
  assert.equal(pinAfterStatus(null, 0), null);
  assert.equal(pinAfterStatus(262144, 0), null);
  assert.equal(pinAfterStatus(262144, 65536), 65536);
});

test("an unchanged status leaves a pending context edit alone", () => {
  assert.equal(pinAfterStatus(65536, 65536, { edited: 262144 }), 262144);
  // As a preset does while the model runs on Auto.
  assert.equal(pinAfterStatus(null, 0, { edited: 262144 }), 262144);
});

test("an engine that does not load GGUF files still clears the pin", () => {
  assert.equal(pinAfterStatus(262144, 262144, { engine: "vllm" }), null);
});
