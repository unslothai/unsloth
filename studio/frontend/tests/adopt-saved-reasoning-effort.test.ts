// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import { installLocalStorageFake } from "./helpers/kit.ts";

const { store: storageData } = installLocalStorageFake();
storageData.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);
const { settingsHttp } = await import("./helpers/store-stubs/settings-http.ts");
const { useChatRuntimeStore } = await import("../src/features/chat/stores/chat-runtime-store.ts");
const { tryAdoptServerActiveModel } = await import("../src/features/chat/lib/apply-inference-status-to-store.ts");

const STATUS = {
  active_model: "unsloth/Qwen4-9B-GGUF",
  is_gguf: true,
  supports_reasoning: true,
  reasoning_style: "reasoning_effort",
  reasoning_effort_levels: ["low", "medium", "high"],
  reasoning_effort_default: "high",
  context_length: 8192,
} as never;

async function adoptAfterHydrating(settings: Record<string, unknown>) {
  settingsHttp.settings = settings;
  await useChatRuntimeStore.getState().hydratePersistedSettings();
  assert.equal(await tryAdoptServerActiveModel({ status: STATUS }), true);
  return useChatRuntimeStore.getState().reasoningEffort;
}

test("adopting a resident model in a fresh chat keeps the saved global effort", async () => {
  assert.equal(await adoptAfterHydrating({ reasoningEffort: "low" }), "low");
});
