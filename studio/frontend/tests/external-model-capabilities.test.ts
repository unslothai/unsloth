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
const { useExternalProvidersStore } = await import(
  "../src/features/chat/stores/external-providers-store.ts"
);
const { buildExternalModelId, setProviderModelCapabilities } = await import(
  "../src/features/chat/external-providers.ts"
);
const { getExternalReasoningCapabilities } = await import(
  "../src/features/chat/provider-capabilities.ts"
);
const { externalModelCapabilities, withNewerChoices } = await import(
  "../src/features/chat/lib/external-model-capabilities.ts"
);

const state = () => useChatRuntimeStore.getState();

function pick(providerType: string, modelId: string, keepsChoices = false) {
  const checkpoint = buildExternalModelId("conn", modelId);
  state().setCheckpoint(checkpoint, null);
  const provider = {
    id: "conn",
    providerType,
    name: "Connection",
    baseUrl: "",
    models: [modelId],
    createdAt: 0,
    updatedAt: 0,
  };
  const patch = externalModelCapabilities({
    checkpoint,
    provider,
    modelId,
    reasoning: getExternalReasoningCapabilities(providerType, modelId),
    keepsChoices,
  });
  useChatRuntimeStore.setState(patch);
  return { checkpoint, patch, provider };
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
  const lease = state().beginModelLoading("loading");
  assert.ok(lease);
  const { checkpoint, patch } = pick("openai", "gpt-5.5");
  const applied = { ...patch, reasoningEffort: "high" as const };
  state().setToolsEnabled(false);
  state().setCodeToolsEnabled(true);
  state().setReasoningEffort("low");
  state().endModelLoading(lease);

  const again = withNewerChoices(applied, state(), checkpoint);
  assert.equal(again.toolsEnabled, false);
  assert.equal(again.codeToolsEnabled, true);
  assert.equal(again.reasoningEffort, "low");
  assert.equal(again.supportsBuiltinWebSearch, true, "capabilities still apply");

  state().clearCheckpoint();
  assert.equal(withNewerChoices(applied, state(), checkpoint), applied);
});

test("reselecting Kimi keeps Thinking off while Search masks the chat's preference", (t) => {
  const { providers } = useExternalProvidersStore.getState();
  t.after(() => useExternalProvidersStore.setState({ providers }));
  const { provider } = pick("kimi", "kimi-k2.6");
  useExternalProvidersStore.setState({ providers: [provider] });
  state().applyThreadScopedSettings("chat-a", { toolsEnabled: true, reasoningEnabled: true });
  const choices = () => [state().toolsEnabled, state().reasoningEnabled];
  assert.deepEqual(choices(), [true, false]);
  const lease = state().beginModelLoading("loading");
  assert.ok(lease);
  const live = state();
  const { checkpoint, patch } = pick("kimi", "kimi-k2.6", true);
  const applied = withNewerChoices(patch, live, checkpoint);
  useChatRuntimeStore.setState(applied);
  const pending = choices();
  state().endModelLoading(lease);
  useChatRuntimeStore.setState(withNewerChoices(applied, state(), checkpoint));
  assert.deepEqual(pending, [true, false]);
  assert.deepEqual(choices(), [true, false]);
});

test("finishing a local load cannot turn on a connection's Code by default", () => {
  const outgoing = buildExternalModelId("conn", "gpt-5.2");
  browser.store.set(
    "unsloth_chat_pills_by_model",
    JSON.stringify({ [outgoing]: { toolsEnabled: false } }),
  );
  pick("openai", "gpt-5.2");
  const lease = state().beginModelLoading("loading");
  assert.ok(lease);
  const { checkpoint, patch } = pick("openai", "gpt-5.5");
  assert.equal(state().codeToolsEnabled, false);
  state().endModelLoading(lease);
  assert.equal(state().codeToolsEnabled, false);
  useChatRuntimeStore.setState(withNewerChoices(patch, state(), checkpoint));
  assert.equal(state().codeToolsEnabled, false);
});

test("finishing a local load keeps a fresh Kimi pick's Thinking over remembered Search", () => {
  const target = buildExternalModelId("conn", "kimi-k2.6");
  browser.store.set(
    "unsloth_chat_pills_by_model",
    JSON.stringify({ [target]: { toolsEnabled: true, mcpEnabledForChat: true } }),
  );
  const lease = state().beginModelLoading("loading");
  assert.ok(lease);
  const { checkpoint, patch } = pick("kimi", "kimi-k2.6");
  state().endModelLoading(lease);
  useChatRuntimeStore.setState(withNewerChoices(patch, state(), checkpoint));
  assert.equal(state().toolsEnabled, false);
  assert.equal(state().reasoningEnabled, true);
  assert.equal(state().mcpEnabledForChat, true);
});

test("reapplying a pick during Deep Research keeps the tools it paused", (t) => {
  const { providers } = useExternalProvidersStore.getState();
  t.after(() => {
    useExternalProvidersStore.setState({ providers });
    setProviderModelCapabilities("openai", undefined);
  });
  setProviderModelCapabilities("openai", { "gpt-5.5": { studio_tools: true } });
  const { checkpoint, patch, provider } = pick("openai", "gpt-5.5");
  useExternalProvidersStore.setState({ providers: [provider] });
  state().setToolsEnabled(true);
  state().setCodeToolsEnabled(true);
  state().setDeepResearchEnabled(true);
  const tools = () => [state().toolsEnabled, state().codeToolsEnabled];
  assert.deepEqual(tools(), [false, false]);

  useChatRuntimeStore.setState(withNewerChoices(patch, state(), checkpoint));
  assert.equal(state().deepResearchEnabled, true);
  assert.deepEqual(tools(), [false, false]);
  state().setDeepResearchEnabled(false);
  assert.deepEqual(tools(), [true, true]);
});
