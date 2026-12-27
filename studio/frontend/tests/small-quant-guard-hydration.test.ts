// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

const { store: localStorageFake } = installLocalStorageFake();
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);

const { settingsHttp } = await import("./helpers/store-stubs/settings-http.ts");
const { useChatRuntimeStore } = await import(
  "../src/features/chat/stores/chat-runtime-store.ts"
);

const QWEN = "unsloth/Qwen3.8-27B-GGUF";
const LARGE = { temperature: 1, topP: 0.95, topK: 20, minP: 0, repetitionPenalty: 1, presencePenalty: 0 };

async function hydrated(preset: object) {
  settingsHttp.settings = {
    rememberParamsPerModel: true,
    inferenceParamsByModel: { [QWEN]: LARGE },
    ...preset,
  };
  settingsHttp.hold();
  useChatRuntimeStore.setState({
    ...useChatRuntimeStore.getInitialState(),
    settingsHydrated: false,
  });
  const hydrating = useChatRuntimeStore.getState().hydratePersistedSettings();
  useChatRuntimeStore.getState().setCheckpoint(QWEN, "UD-IQ1_S");
  settingsHttp.release?.();
  await hydrating;
  const { minP, presencePenalty, checkpoint } = useChatRuntimeStore.getState().params;
  assert.equal(checkpoint, QWEN);
  return [minP, presencePenalty];
}

test("the restored preset decides whether a remembered row may move", async () => {
  assert.deepEqual(await hydrated({ activePreset: "Default", activePresetSource: "builtin-default" }), [0.01, 1.5]);
  const custom = {
    customPresets: [{ name: "Mine", params: LARGE }],
    activePreset: "Mine",
    activePresetSource: "custom",
  };
  assert.deepEqual(await hydrated(custom), [0, 0]);
  const edited = {
    activePreset: "Default",
    activePresetSource: "modified",
    presetEditedKeys: { minP: true, presencePenalty: true },
  };
  assert.deepEqual(await hydrated(edited), [0, 0]);
});

test("hydration reads what the user saved for the model first", async () => {
  const preset = { activePreset: "Default", activePresetSource: "builtin-default" };
  settingsHttp.savedSampling = { presence_penalty: 0 };
  assert.deepEqual(await hydrated(preset), [0.01, 0]);
  settingsHttp.savedSampling = "unavailable";
  assert.deepEqual(await hydrated(preset), [0, 0]);
  settingsHttp.savedSampling = null;
  assert.deepEqual(await hydrated(preset), [0.01, 1.5]);
});
