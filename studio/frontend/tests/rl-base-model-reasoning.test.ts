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
const { setAuthFetchHandler } = await import("./helpers/store-stubs/auth.ts");
const { useTrainingConfigStore: store } =
  await import("../src/features/training/stores/training-config-store.ts");
const { isBaseModelName } =
  await import("../src/features/training/lib/base-model-name.ts");
const { GRPO_REASONING_SYSTEM_PROMPT, GRPO_DEFAULT_SYSTEM_PROMPT } =
  await import("../src/config/training.ts");

test("base model names are told apart from instruct ones", () => {
  for (const name of [
    "unsloth/Qwen3-4B-Base",
    "unsloth/Qwen3-4B-Base-unsloth-bnb-4bit",
    "Qwen2.5-3B-base",
    "google/gemma-3-1b-pt",
    "unsloth/gemma-3-1b-pt-unsloth-bnb-4bit",
  ]) {
    assert.ok(isBaseModelName(name), name);
  }
  for (const name of [
    "unsloth/Qwen2.5-3B-Instruct",
    "unsloth/gemma-3-1b-it",
    "org/database-llm",
    "base-org/Llama-3.2-1B-Instruct",
    null,
  ]) {
    assert.ok(!isBaseModelName(name), String(name));
  }
});

test("picking a base model turns the reasoning format on, as the notebooks do", () => {
  setAuthFetchHandler(() => new Response("{}", { status: 404 }));
  try {
    store.getState().reset();
    store.getState().setSelectedModel("unsloth/Qwen3-4B-Base");
    let state = store.getState();
    assert.equal(state.grpoReasoningFormat, true);
    assert.equal(state.grpoSystemPrompt, GRPO_REASONING_SYSTEM_PROMPT);
    // Still the user's switch for this model.
    store.getState().setGrpoReasoningFormat(false);
    store.getState().setSelectedModel("unsloth/Qwen3-4B-Base");
    assert.equal(store.getState().grpoReasoningFormat, false);
    store.getState().setSelectedModel("unsloth/Qwen2.5-3B-Instruct");
    state = store.getState();
    assert.equal(state.grpoReasoningFormat, false);
    assert.equal(state.grpoSystemPrompt, GRPO_DEFAULT_SYSTEM_PROMPT);
    store.getState().setSelectedModel("unsloth/Qwen3-4B-Base");
    store.getState().setSelectedModel("unsloth/gemma-3-1b-it");
    assert.equal(store.getState().grpoReasoningFormat, false);
  } finally {
    setAuthFetchHandler(null);
  }
});

test("the user's reasoning format choice outlives a switch between models of the same kind", () => {
  setAuthFetchHandler(() => new Response("{}", { status: 404 }));
  try {
    const state = () => store.getState();
    state().reset();
    // Unnamed base models: the user turns it on by hand.
    state().setSelectedModel("unsloth/Qwen2.5-0.5B");
    state().setGrpoReasoningFormat(true);
    state().setGrpoFormatWarmupSteps(20);
    state().setSelectedModel("unsloth/Llama-3.2-1B");
    assert.equal(state().grpoReasoningFormat, true);
    assert.equal(state().grpoFormatWarmupSteps, 20);
    state().setSelectedModel("unsloth/Qwen3-4B-Base");
    state().setGrpoReasoningFormat(false);
    state().setSelectedModel("unsloth/Qwen3-8B-Base");
    assert.equal(state().grpoReasoningFormat, false);
    // Clearing the pick in between does not carry a base model's format to an instruct one.
    state().setGrpoReasoningFormat(true);
    state().setSelectedModel(null);
    state().setSelectedModel("unsloth/gemma-3-1b-it");
    assert.equal(state().grpoReasoningFormat, false);
  } finally {
    setAuthFetchHandler(null);
  }
});

test("the reasoning format turns on the notebooks' 100-step format warm-up", () => {
  store.getState().reset();
  store.getState().setGrpoReasoningFormat(true);
  assert.equal(store.getState().grpoFormatWarmupSteps, 100);
  // The user's own count stays; switching the format off runs no warm-up.
  store.getState().setGrpoFormatWarmupSteps(30);
  store.getState().setGrpoReasoningFormat(true);
  assert.equal(store.getState().grpoFormatWarmupSteps, 30);
  store.getState().setGrpoReasoningFormat(false);
  assert.equal(store.getState().grpoFormatWarmupSteps, 0);
  // Below the warm-up's context floor it stays off rather than block Start.
  store.getState().setContextLength(1024);
  store.getState().setGrpoReasoningFormat(true);
  assert.equal(store.getState().grpoFormatWarmupSteps, 0);
});

test("turning the warm-up on raises a completion cap its answers don't fit", () => {
  store.getState().reset();
  store.getState().setContextLength(2048);
  store.getState().setRlMaxPromptLength(256);
  store.getState().setGrpoMaxCompletionLength(512);
  store.getState().setGrpoReasoningFormat(true);
  assert.equal(store.getState().grpoFormatWarmupSteps, 100);
  assert.equal(store.getState().grpoMaxCompletionLength, 1024);
  // A cap already above the floor, or none (what the prompt leaves), stays as it is.
  store.getState().setGrpoMaxCompletionLength(1500);
  store.getState().setGrpoFormatWarmupSteps(50);
  assert.equal(store.getState().grpoMaxCompletionLength, 1500);
  store.getState().setGrpoMaxCompletionLength(null);
  store.getState().setGrpoFormatWarmupSteps(80);
  assert.equal(store.getState().grpoMaxCompletionLength, null);
  // With the warm-up off the user's lower cap is left alone.
  store.getState().setGrpoFormatWarmupSteps(0);
  store.getState().setGrpoMaxCompletionLength(512);
  store.getState().setGrpoFormatWarmupSteps(0);
  assert.equal(store.getState().grpoMaxCompletionLength, 512);
});

test("a LoRA warm-up with KL beta above 0 is flagged, as its reference predates the warm-up", async () => {
  const { grpoWarmupFightsKl } = await import("../src/config/training.ts");
  const on = {
    grpoReasoningFormat: true,
    grpoFormatWarmupSteps: 100,
    rlBeta: 0.04,
    trainingMethod: "lora",
  };
  assert.equal(grpoWarmupFightsKl(on), true);
  assert.equal(grpoWarmupFightsKl({ ...on, trainingMethod: "qlora" }), true);
  // Full fine-tuning copies the reference after the warm-up; beta 0 has no KL term.
  assert.equal(grpoWarmupFightsKl({ ...on, trainingMethod: "full" }), false);
  assert.equal(grpoWarmupFightsKl({ ...on, rlBeta: 0 }), false);
  assert.equal(grpoWarmupFightsKl({ ...on, rlBeta: null }), false);
  assert.equal(grpoWarmupFightsKl({ ...on, grpoFormatWarmupSteps: 0 }), false);
  store.getState().reset();
  store.getState().setContextLength(2048);
  store.getState().setGrpoReasoningFormat(true);
  store.getState().setRlBeta(0.04);
  assert.equal(grpoWarmupFightsKl(store.getState()), store.getState().trainingMethod !== "full");
});
