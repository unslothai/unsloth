// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test, { beforeEach } from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

const browser = installLocalStorageFake();
browser.store.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./thread-sampling-resolver.mjs", import.meta.url);

const { useChatRuntimeStore } = await import(
  "../src/features/chat/stores/chat-runtime-store.ts"
);
const { buildExternalModelId } = await import(
  "../src/features/chat/external-providers.ts"
);
const { getExternalReasoningCapabilities } = await import(
  "../src/features/chat/provider-capabilities.ts"
);
const { externalModelCapabilities, withNewerChoices } = await import(
  "../src/features/chat/lib/external-model-capabilities.ts"
);

const state = () => useChatRuntimeStore.getState();

/** Selects a connected model the way the picker does and returns what it applied. */
function pick(providerType: string, modelId: string, keepsChoices = false) {
  const checkpoint = buildExternalModelId("conn", modelId);
  const { reasoningEnabled } = state();
  state().setCheckpoint(checkpoint, null);
  const patch = externalModelCapabilities({
    checkpoint,
    provider: {
      id: "conn",
      providerType,
      name: "Connection",
      baseUrl: "",
      models: [modelId],
      createdAt: 0,
      updatedAt: 0,
    },
    modelId,
    reasoning: getExternalReasoningCapabilities(providerType, modelId),
    keepsChoices,
    reasoningEnabled,
  });
  useChatRuntimeStore.setState(patch);
  return { checkpoint, patch };
}

beforeEach(() => {
  browser.store.delete("unsloth_chat_pills_by_model");
  browser.store.delete("unsloth_chat_tools_enabled");
  browser.store.delete("unsloth_chat_code_tools_enabled");
  state().applyThreadScopedSettings(null, null);
  useChatRuntimeStore.setState({ modelLoading: false, reasoningEnabled: true });
});

test("a connected model picked while a local one loads gets its own pills, not the installation's", () => {
  pick("openai", "gpt-5.5");
  state().setToolsEnabled(false);
  pick("openai", "gpt-5.2");
  state().setToolsEnabled(true);

  // The store leaves the pills alone during a load, so the pick has to get them right itself.
  useChatRuntimeStore.setState({ modelLoading: true });
  assert.equal(pick("openai", "gpt-5.5").patch.toolsEnabled, false);
  assert.equal(pick("openai", "gpt-5.2").patch.toolsEnabled, true);
});

test("an open chat's own pills win over the ones remembered for its model", () => {
  pick("openai", "gpt-5.5");
  state().setToolsEnabled(false);
  state().applyThreadScopedSettings("chat-a", { toolsEnabled: true });
  assert.equal(pick("openai", "gpt-5.5").patch.toolsEnabled, true);
});

test("a fresh Kimi pick starts with thinking and no Search; going back to it keeps the chat's", () => {
  const fresh = pick("kimi", "kimi-k2.6").patch;
  assert.deepEqual([fresh.toolsEnabled, fresh.reasoningEnabled], [false, true]);

  state().setToolsEnabled(true);
  state().setReasoningEnabled(false, { persist: false });
  const back = pick("kimi", "kimi-k2.6", true).patch;
  assert.deepEqual([back.toolsEnabled, back.reasoningEnabled], [true, false]);
  // K3 can search while it thinks, so even a fresh pick keeps the saved Search.
  assert.equal(pick("kimi", "kimi-k3").patch.toolsEnabled, true);
});

test("keeping a chat's choices takes its saved Thinking, not a flag the last model constrained", () => {
  pick("openai", "gpt-5.5");
  state().applyThreadScopedSettings("chat-a", { reasoningEnabled: false });
  useChatRuntimeStore.setState({ reasoningEnabled: true });
  assert.equal(pick("openai", "gpt-5.5").patch.reasoningEnabled, true);
  assert.equal(pick("openai", "gpt-5.5", true).patch.reasoningEnabled, false);
});

test("applying a pick again after the load stops keeps what the user changed meanwhile", () => {
  const { checkpoint, patch } = pick("openai", "gpt-5.5");
  const applied = { ...patch, reasoningEffort: "high" as const };
  state().setToolsEnabled(false);
  state().setCodeToolsEnabled(true);
  state().setReasoningEffort("low");

  const again = withNewerChoices(applied, state(), checkpoint);
  assert.equal(again.toolsEnabled, false);
  assert.equal(again.codeToolsEnabled, true);
  assert.equal(again.reasoningEffort, "low");
  assert.equal(again.supportsBuiltinWebSearch, true, "capabilities still apply");

  // The cancelled load cleared the model, and its pills and thinking with it.
  state().clearCheckpoint();
  assert.equal(withNewerChoices(applied, state(), checkpoint), applied);
});
