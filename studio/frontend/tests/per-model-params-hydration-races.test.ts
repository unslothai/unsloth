// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Own file: the other hydration suite shares store state across tests.

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

const { store: localStorageFake, fireWindowEvent } = installLocalStorageFake();
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);

const { deepMerge, settingsHttp } = await import("./helpers/store-stubs/settings-http.ts");
const { CROSS_WINDOW_EDIT_KEY, flushPendingChatSettings, latestModelPick, useChatRuntimeStore } = await import(
  "../src/features/chat/stores/chat-runtime-store.ts"
);
const { mergeBackendRecommendedInference } = await import(
  "../src/features/chat/presets/preset-policy.ts"
);

const A = "unsloth/model-a";
const B = "unsloth/model-b";
const STATUS_CONTEXT_LENGTH = 131072;
const STATUS = {
  inference: { temperature: 0.9 },
  is_gguf: true,
  context_length: STATUS_CONTEXT_LENGTH,
} as never;

/** The store is a module singleton, so set every varied field explicitly. */
function reset(
  params: Record<string, unknown>,
  rest: Record<string, unknown> = {},
) {
  useChatRuntimeStore.setState({
    params: { ...useChatRuntimeStore.getState().params, ...params },
    rememberParamsPerModel: true,
    paramsByModel: {},
    settingsHydrated: false,
    ...rest,
  });
}

test("with the memory off, the saved shared settings still reach a new model", async () => {
  // With memory off there is no previous model, so the global set must not be suppressed.
  settingsHttp.settings = {
    rememberParamsPerModel: false,
    inferenceParams: { temperature: 0.22, systemPrompt: "shared" },
  };
  reset({ checkpoint: A }, { rememberParamsPerModel: false });
  settingsHttp.hold();
  const hydrating = useChatRuntimeStore.getState().hydratePersistedSettings();
  const s = useChatRuntimeStore.getState();
  s.setParams(
    mergeBackendRecommendedInference({
      current: { ...s.params, checkpoint: B },
      response: STATUS,
      modelId: B,
      presetSource: s.activePresetSource,
      presetEditedKeys: s.presetEditedKeys,
      loadedContextLength: STATUS_CONTEXT_LENGTH,
    }),
    { fromModelDefaults: true },
  );
  settingsHttp.release?.();
  await hydrating;

  const { params } = useChatRuntimeStore.getState();
  assert.equal(params.temperature, 0.22);
  assert.equal(params.systemPrompt, "shared");
});

test("a model that loaded mid-flight keeps its own context", async () => {
  settingsHttp.settings = {
    inferenceParams: { maxSeqLength: 131072, temperature: 0.9 },
    inferenceParamsByModel: { [B]: { temperature: 0.2 } },
  };
  reset({ checkpoint: A, maxSeqLength: 131072 });
  settingsHttp.hold();
  const hydrating = useChatRuntimeStore.getState().hydratePersistedSettings();
  const s = useChatRuntimeStore.getState();
  s.setParams(
    { ...s.params, checkpoint: B, maxSeqLength: 4096 },
    { fromModelDefaults: true, maxTokensCap: 4096 },
  );
  settingsHttp.release?.();
  await hydrating;

  const { params } = useChatRuntimeStore.getState();
  assert.equal(
    params.maxSeqLength,
    4096,
    "the loaded context survives hydration",
  );
  assert.equal(params.temperature, 0.2, "the entry still replays");
});

test("a pre-hydration edit survives on an install that has no model map", async () => {
  // Legacy settings carry only inferenceParams, no entry to replay.
  settingsHttp.settings = { inferenceParams: { temperature: 0.55 } };
  reset({ checkpoint: A });
  settingsHttp.hold();
  const hydrating = useChatRuntimeStore.getState().hydratePersistedSettings();
  const s = useChatRuntimeStore.getState();
  s.setParams({ ...s.params, temperature: 0.11 });
  settingsHttp.release?.();
  await hydrating;
  assert.equal(useChatRuntimeStore.getState().params.temperature, 0.11);

  const s2 = useChatRuntimeStore.getState();
  s2.setParams(
    mergeBackendRecommendedInference({
      current: s2.params,
      response: STATUS,
      modelId: A,
      presetSource: s2.activePresetSource,
      presetEditedKeys: s2.presetEditedKeys,
      loadedContextLength: STATUS_CONTEXT_LENGTH,
    }),
    { fromModelDefaults: true },
  );
  assert.equal(
    useChatRuntimeStore.getState().params.temperature,
    0.11,
    "the edit is not replaced by the backend recommendation",
  );
});

test("setCheckpoint clamps a replayed budget to the context it is given", () => {
  reset(
    { checkpoint: "small", maxTokens: 2048 },
    {
      settingsHydrated: true,
      rememberParamsPerModel: true,
      paramsByModel: { big: { maxTokens: 131072 } },
    },
  );
  useChatRuntimeStore
    .getState()
    .setCheckpoint("big", null, { maxTokensCap: 4096 });
  assert.equal(useChatRuntimeStore.getState().params.maxTokens, 4096);
});

test("the loaded context caps the budget even with nothing remembered", () => {
  reset(
    { checkpoint: "small", maxTokens: 32768 },
    { settingsHydrated: true, paramsByModel: {} },
  );
  useChatRuntimeStore
    .getState()
    .setCheckpoint("fresh", null, { maxTokensCap: 8192 });
  assert.equal(useChatRuntimeStore.getState().params.maxTokens, 8192);
});

test("the memory being off does not disable the loaded-context cap", () => {
  reset(
    { checkpoint: "small", maxTokens: 32768 },
    {
      settingsHydrated: true,
      rememberParamsPerModel: false,
      paramsByModel: {},
    },
  );
  useChatRuntimeStore
    .getState()
    .setCheckpoint("fresh", null, { maxTokensCap: 8192 });
  assert.equal(useChatRuntimeStore.getState().params.maxTokens, 8192);
});

test("a model left before hydration keeps the globals it was running with", async () => {
  settingsHttp.settings = {
    inferenceParams: { temperature: 0.33, systemPrompt: "A's prompt" },
  };
  reset({ checkpoint: A });
  settingsHttp.hold();
  const hydrating = useChatRuntimeStore.getState().hydratePersistedSettings();
  useChatRuntimeStore.getState().setParams(
    {
      ...useChatRuntimeStore.getState().params,
      checkpoint: B,
      temperature: 0.95,
      systemPrompt: "B's prompt",
    },
    { fromModelDefaults: true },
  );
  settingsHttp.release?.();
  await hydrating;

  useChatRuntimeStore.getState().setCheckpoint(A, null);
  const { params } = useChatRuntimeStore.getState();
  assert.equal(params.temperature, 0.33);
  assert.equal(params.systemPrompt, "A's prompt");
});

// #10671: the global set A inherits records its Max as Max.
test("a model left before hydration on Max inherits Max, not its window", async () => {
  const { REMEMBERED_MAX_TOKENS_MAX } = await import(
    "../src/features/chat/lib/per-model-params.ts"
  );
  settingsHttp.settings = { inferenceParams: { maxTokens: 30000 } };
  reset({ checkpoint: A, maxTokens: 30000 });
  settingsHttp.hold();
  const hydrating = useChatRuntimeStore.getState().hydratePersistedSettings();
  const resident = useChatRuntimeStore.getState();
  resident.setParams(
    { ...resident.params, checkpoint: A, maxTokens: 30000 },
    { fromModelDefaults: true, maxTokensCap: 30000 },
  );
  const store = useChatRuntimeStore.getState();
  store.setParams(
    { ...store.params, checkpoint: B, maxTokens: 8192 },
    { fromModelDefaults: true },
  );
  settingsHttp.release?.();
  await hydrating;

  assert.equal(
    useChatRuntimeStore.getState().paramsByModel[A]?.maxTokens,
    REMEMBERED_MAX_TOKENS_MAX,
  );
});

test("what Chat files for a model it leaves does not count as picked for that model", () => {
  const [left, next] = ["unsloth/left", "unsloth/next"];
  reset({ checkpoint: left, systemPrompt: "for all chats" }, { settingsHydrated: true });
  const chat = () => useChatRuntimeStore.getState();
  chat().setCheckpoint(next, null);
  assert.equal(chat().paramsByModel[left].systemPrompt, "for all chats");
  assert.equal(latestModelPick([left], "systemPrompt"), undefined);

  chat().setCheckpoint(left, null);
  chat().setParams({ ...chat().params, systemPrompt: "for this model", temperature: 1.1 });
  assert.equal(chat().paramsByModel[left].temperature, 1.1);
  assert.ok(latestModelPick([left], "temperature"));
  assert.equal(chat().paramsByModel[left].systemPrompt, "for this model");
  const prompt = latestModelPick([left], "systemPrompt");
  assert.ok(prompt);
  assert.equal(latestModelPick([left], "maxTokens"), undefined);

  chat().setRememberParamsPerModel(false);
  chat().setParams({ ...chat().params, maxTokens: 512 });
  assert.equal(latestModelPick([left], "maxTokens"), undefined);
  chat().setRememberedParamsForModel(left, { maxTokens: 512 });
  assert.ok(latestModelPick([left], "maxTokens")!.serial > prompt.serial);
});

test("turning memory back on snapshots the global prompt without a new model pick", () => {
  const id = "org/remember";
  reset({ checkpoint: id }, { settingsHydrated: true });
  const chat = useChatRuntimeStore.getState;
  chat().setRememberedParamsForModel(id, { systemPrompt: "picked" });
  const before = latestModelPick([id], "systemPrompt");
  chat().setRememberParamsPerModel(false);
  chat().setParams({ ...chat().params, systemPrompt: "global" });
  chat().setRememberParamsPerModel(true);
  assert.equal(chat().paramsByModel[id].systemPrompt, "global");
  assert.equal(latestModelPick([id], "systemPrompt"), before);
});

test("a delayed snapshot edit cannot outrank a newer repo pick", () => {
  const repo = "org/repo", snapshot = "/cache/snapshot";
  reset({ checkpoint: repo }, { settingsHydrated: true });
  const chat = useChatRuntimeStore.getState;
  const delayed = JSON.stringify({
    key: "inferenceParams", checkpoint: snapshot, revision: 100, nonce: 0.3,
    raw: JSON.stringify({ systemPrompt: "older" }),
  });
  localStorageFake.set(CROSS_WINDOW_EDIT_KEY, delayed);
  chat().setParams({ ...chat().params, systemPrompt: "newer" });
  fireWindowEvent("storage", { key: CROSS_WINDOW_EDIT_KEY, newValue: delayed });
  assert.equal(chat().paramsByModel[snapshot].systemPrompt, "older");
  assert.equal(chat().paramsByModel[repo].systemPrompt, "newer");
  assert.equal(latestModelPick([repo, snapshot], "systemPrompt")?.id, repo);
  assert.equal(latestModelPick([snapshot, repo], "systemPrompt")?.id, repo);
});

test("Back to Auto forgets only the saved Min P even while loading settings", async () => {
  const id = "org/auto-min-p";
  const custom = { minP: 0.8, minPMode: "custom" as const, topK: 31 };
  settingsHttp.settings = { rememberParamsPerModel: true, inferenceParamsByModel: { [id]: custom } };
  reset({ checkpoint: id, ...custom }, { paramsByModel: { [id]: custom }, loadedSampling: { minP: 0.03 } });
  settingsHttp.hold();
  const chat = useChatRuntimeStore.getState;
  const hydrating = chat().hydratePersistedSettings();
  chat().setRememberedParamsForModel(id, { minPMode: "server-default" });
  settingsHttp.release?.();
  await hydrating;
  assert.equal(chat().paramsByModel[id].minP, undefined);
  assert.equal(chat().paramsByModel[id].minPMode, "server-default");
  assert.equal(chat().paramsByModel[id].topK, 31);
  assert.equal(chat().params.minP, 0.03);
  await flushPendingChatSettings();
  const saved = settingsHttp.puts.reduce(deepMerge, settingsHttp.settings);
  assert.deepEqual((saved.inferenceParamsByModel as Record<string, unknown>)[id], {
    minPMode: "server-default", topK: 31,
  });
});

test("Back to Auto supersedes a delayed custom Min P from another window", () => {
  const id = "org/min-p-window";
  reset({ checkpoint: id, minP: 0.8, minPMode: "custom" }, { settingsHydrated: true, loadedSampling: { minP: 0 } });
  const delayed = JSON.stringify({
    key: "inferenceParams", checkpoint: id, revision: 101, nonce: 0.3,
    raw: JSON.stringify({ minP: 0.7, minPMode: "custom", topK: 45 }),
  });
  localStorageFake.set(CROSS_WINDOW_EDIT_KEY, delayed);
  const chat = useChatRuntimeStore.getState;
  chat().setRememberedParamsForModel(id, { minPMode: "server-default" });
  fireWindowEvent("storage", { key: CROSS_WINDOW_EDIT_KEY, newValue: delayed });
  assert.equal(chat().params.minP, 0);
  assert.deepEqual(chat().paramsByModel[id], { minPMode: "server-default", topK: 45 });
});

test("Auto uses the quant Chat is serving when the save completes", () => {
  const id = "unsloth/Qwen3.5-9B-GGUF";
  const chat = useChatRuntimeStore.getState;
  for (const [activeGgufVariant, expected] of [["Q4_K_M", 0], ["UD-IQ1_S", 0.01]] as const) {
    reset({ checkpoint: id, minP: 0.8, minPMode: "custom" }, {
      settingsHydrated: true, supportsReasoning: true, activeGgufVariant, loadedSampling: { minP: 0 },
    });
    chat().setRememberedParamsForModel(id, { minPMode: "server-default" });
    assert.equal(chat().params.minP, expected);
    assert.equal(chat().paramsByModel[id].minP, undefined);
  }
});
