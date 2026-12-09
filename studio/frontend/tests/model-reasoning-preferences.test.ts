// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import test from "node:test";
import type { ExternalReasoningCapabilities } from "../src/features/chat/provider-capabilities.ts";
import { installLocalStorageFake } from "./helpers/kit.ts";

const { store: storageData, storage, fireWindowEvent } = installLocalStorageFake();
register("./thread-sampling-resolver.mjs", import.meta.url);
const { settingsHttp } = await import("./helpers/store-stubs/settings-http.ts");
const { threadRows } = await import("./helpers/store-stubs/chat-history-storage.ts");
const {
  createModelReasoningEffortStore,
  useModelReasoningEffortStore,
  pinnedReasoningEffort,
} = await import("../src/features/model-picker/components/model-selector/model-reasoning-effort.ts");
const {
  persistReasoningEnabled,
  pinnedReasoningEnabled,
  resolveReasoningEnabledOnLoad,
} = await import("../src/features/model-picker/components/model-selector/reasoning-enabled-pin.ts");
const { resolveExternalReasoningEffort } = await import("../src/features/chat/provider-capabilities.ts");

const KEY = "unsloth_model_reasoning_effort";
const ENABLED_KEY = "unsloth_model_reasoning_enabled";
const MODEL = "external::review::reasoning-model";
const THREAD = "review-thread";
const CAPS: ExternalReasoningCapabilities = {
  supportsReasoning: true,
  reasoningStyle: "reasoning_effort",
  reasoningAlwaysOn: false,
  supportsReasoningOff: true,
  reasoningEffortLevels: ["low", "medium", "high"],
};
type RuntimeModule = typeof import("../src/features/chat/stores/chat-runtime-store.ts");
const runtimeUrl = new URL("../src/features/chat/stores/chat-runtime-store.ts", import.meta.url).href;

// Drain the previous store copy's 400 ms debounced write, or it lands in the next test's stubs.
let previousRuntime: RuntimeModule | null = null;

async function boot(scenario: string, paired: boolean | null = true): Promise<RuntimeModule> {
  if (previousRuntime !== null) {
    await previousRuntime.flushPendingChatSettings();
    await previousRuntime.awaitThreadScopedSettingsWrite(THREAD);
    await previousRuntime.awaitStartedThreadScopedSettingsWrites();
  }
  storageData.clear();
  storageData.set("unsloth_chat_settings_imported_to_studio_db", "true");
  useModelReasoningEffortStore.getState().syncFromStorage();
  settingsHttp.settings = { rememberParamsPerModel: false, reasoningEffort: "medium" };
  settingsHttp.puts.length = 0;
  threadRows.reset();
  const runtime = await import(`${runtimeUrl}?scenario=${scenario}`) as RuntimeModule;
  const store = runtime.useChatRuntimeStore;
  await store.getState().hydratePersistedSettings();
  store.getState().setCheckpoint(MODEL, null);
  store.setState({ ...CAPS, reasoningEffort: "medium" });
  if (paired !== null) store.getState().setActiveThreadId(THREAD);
  if (paired) store.getState().applyThreadScopedSettings(THREAD, { reasoningEffort: "medium" });
  else if (paired === false) runtime.beginThreadScopedPairing(THREAD);
  settingsHttp.puts.length = 0;
  previousRuntime = runtime;
  return runtime;
}

function remotePin(runtime: RuntimeModule, effort: string | null): void {
  createModelReasoningEffortStore(storage).getState().setModelReasoningEffort(MODEL, effort);
  fireWindowEvent("storage", { key: `${KEY}::${MODEL}`, storageArea: storage });
  runtime.reconcilePinnedReasoningEffort({ checkpoint: MODEL, caps: CAPS, providerType: "openai" });
}

test("independent pin edits survive delayed storage events", () => {
  storageData.clear();
  const a = createModelReasoningEffortStore(storage);
  const b = createModelReasoningEffortStore(storage);
  a.getState().setModelReasoningEffort("model-a", "low");
  b.getState().setModelReasoningEffort("model-b", "high");
  a.getState().syncFromStorage();
  b.getState().syncFromStorage();
  const expected = { "model-a": "low", "model-b": "high" };
  assert.deepEqual(a.getState().effortByModel, expected);
  assert.deepEqual(b.getState().effortByModel, expected);
  assert.deepEqual(createModelReasoningEffortStore(storage).getState().effortByModel, expected);
});

test("clearing an unrelated pin does not erase a delayed edit", () => {
  storageData.clear();
  storageData.set(KEY, JSON.stringify({ "model-b": "medium" }));
  const a = createModelReasoningEffortStore(storage);
  const b = createModelReasoningEffortStore(storage);
  a.getState().setModelReasoningEffort("model-a", "high");
  b.getState().setModelReasoningEffort("model-b", null);
  assert.deepEqual(createModelReasoningEffortStore(storage).getState().effortByModel, { "model-a": "high" });
});

test("legacy pins load without writes and cleared pins cannot return", () => {
  storageData.clear();
  const legacy = JSON.stringify({ a: "low", b: "medium" });
  storageData.set(KEY, legacy);
  const a = createModelReasoningEffortStore(storage);
  assert.equal(storageData.size, 1);
  assert.deepEqual(a.getState().effortByModel, { a: "low", b: "medium" });
  a.getState().setModelReasoningEffort("a", null);
  const b = createModelReasoningEffortStore(storage);
  assert.deepEqual(b.getState().effortByModel, { b: "medium" });
  b.getState().setModelReasoningEffort("b", "high");
  assert.equal(storageData.get(KEY), legacy);
  assert.deepEqual(createModelReasoningEffortStore(storage).getState().effortByModel, { b: "high" });
});

test("same-model edits use the last persisted write", () => {
  storageData.clear();
  const a = createModelReasoningEffortStore(storage);
  const b = createModelReasoningEffortStore(storage);
  a.getState().setModelReasoningEffort("a", "low");
  b.getState().setModelReasoningEffort("a", "high");
  a.getState().syncFromStorage();
  assert.equal(a.getState().effortByModel.a, "high");
  a.getState().setModelReasoningEffort("a", null);
  b.getState().syncFromStorage();
  assert.deepEqual(b.getState().effortByModel, {});
});

test("malformed legacy storage does not hide newer pins", () => {
  storageData.clear();
  storageData.set(KEY, "invalid json");
  storageData.set(`${KEY}::a`, "high");
  assert.deepEqual(createModelReasoningEffortStore(storage).getState().effortByModel, { a: "high" });
});

test("unavailable storage keeps edits in memory", () => {
  const store = createModelReasoningEffortStore(null);
  store.getState().setModelReasoningEffort("a", "low");
  assert.equal(store.getState().effortByModel.a, "low");
});

test("an empty offered ladder rejects stored pins", () => {
  useModelReasoningEffortStore.setState({ effortByModel: { a: "high" } });
  assert.equal(pinnedReasoningEffort("a", []), null);
  assert.equal(pinnedReasoningEffort("a", ["high"]), "high");
});

test("restoration preserves a valid chat preference without changing selection defaults", () => {
  for (const [providerType, expected] of [["openai", "high"], ["anthropic", "high"], ["gemini", "medium"]]) {
    assert.equal(resolveExternalReasoningEffort({ caps: CAPS, providerType, current: "low" }), expected);
    assert.equal(resolveExternalReasoningEffort({ caps: CAPS, providerType, current: "low", restore: true }), "low");
    assert.equal(resolveExternalReasoningEffort({ caps: { ...CAPS, defaultEffort: "high" }, providerType, current: "low", restore: true }), "low");
  }
});

test("restoration clamps unavailable levels and ignores toggle-only pins", () => {
  assert.equal(resolveExternalReasoningEffort({ caps: { ...CAPS, reasoningEffortLevels: ["low", "high"] }, providerType: "openai", current: "medium", restore: true }), "low");
  assert.equal(resolveExternalReasoningEffort({ caps: { ...CAPS, reasoningStyle: "enable_thinking" }, providerType: "openai", current: "low", pinned: "high", restore: true }), "low");
});

test("a pin arriving during the debounce does not become the thread preference", async (t) => {
  const runtime = await boot("pending-edit");
  const store = runtime.useChatRuntimeStore;
  t.mock.timers.enable({ apis: ["setTimeout"] });
  store.getState().setReasoningEffort("low");
  t.mock.timers.tick(100);
  remotePin(runtime, "high");
  assert.equal(store.getState().reasoningEffort, "high");
  t.mock.timers.tick(300);
  await runtime.awaitStartedThreadScopedSettingsWrites();
  assert.equal(threadRows.rows.get(THREAD)?.reasoningEffort, "low");
  assert.equal(store.getState().reasoningEffort, "high");
  assert.equal(settingsHttp.puts.some((patch) => "reasoningEffort" in patch), false);
});

test("an ordinary pending edit persists without a pin", async (t) => {
  const runtime = await boot("ordinary-edit");
  t.mock.timers.enable({ apis: ["setTimeout"] });
  runtime.useChatRuntimeStore.getState().setReasoningEffort("low");
  t.mock.timers.tick(400);
  await runtime.awaitStartedThreadScopedSettingsWrites();
  assert.equal(threadRows.rows.get(THREAD)?.reasoningEffort, "low");
});

test("clearing a pin before the debounce restores the pending preference", async (t) => {
  const runtime = await boot("clear-before-save");
  const store = runtime.useChatRuntimeStore;
  t.mock.timers.enable({ apis: ["setTimeout"] });
  store.getState().setReasoningEffort("low");
  remotePin(runtime, "high");
  remotePin(runtime, null);
  assert.equal(store.getState().reasoningEffort, "low");
  t.mock.timers.tick(400);
  await runtime.awaitStartedThreadScopedSettingsWrites();
  assert.equal(threadRows.rows.get(THREAD)?.reasoningEffort, "low");
});

test("reconciliation advances the queue epoch only when effort changes", async () => {
  const runtime = await boot("queue-epoch");
  const store = runtime.useChatRuntimeStore;
  const initial = store.getState().queuedSettingsEpoch;
  remotePin(runtime, "high");
  assert.equal(store.getState().queuedSettingsEpoch, initial + 1);
  remotePin(runtime, "high");
  assert.equal(store.getState().queuedSettingsEpoch, initial + 1);
  remotePin(runtime, null);
  assert.equal(store.getState().reasoningEffort, "medium");
  assert.equal(store.getState().queuedSettingsEpoch, initial + 2);
});

// Updated for #21283: a saved thread's own reasoningEffort now outranks a per-model localStorage
// pin on switch, without modifying the stored pin; switching back to New chat restores the pin.
test("an incoming thread's saved effort wins over an existing model pin without clearing it", async () => {
  const runtime = await boot("switch-thread");
  const store = runtime.useChatRuntimeStore;
  remotePin(runtime, "high");
  store.getState().setActiveThreadId("other-thread");
  store.getState().applyThreadScopedSettings("other-thread", { reasoningEffort: "low" });
  assert.equal(store.getState().reasoningEffort, "low");
  assert.equal(pinnedReasoningEffort(MODEL, CAPS.reasoningEffortLevels), "high");
  store.getState().setActiveThreadId(null);
  store.getState().applyThreadScopedSettings(null, null);
  assert.equal(store.getState().reasoningEffort, "high");
  remotePin(runtime, null);
  assert.equal(store.getState().reasoningEffort, "medium");
});

// Updated for #21283: once pairing finishes with the thread's held edit ("low"), the thread owns
// its reasoningEffort and beats the per-model pin; leaving back to New chat restores the pin.
test("held effort edits survive a pin arriving before pairing completes", async (t) => {
  const runtime = await boot("held-edit", false);
  const store = runtime.useChatRuntimeStore;
  t.mock.timers.enable({ apis: ["setTimeout"] });
  store.getState().setReasoningEffort("low");
  remotePin(runtime, "high");
  store.getState().applyThreadScopedSettings(THREAD, { reasoningEffort: "medium" });
  t.mock.timers.tick(400);
  await runtime.awaitStartedThreadScopedSettingsWrites();
  assert.equal(threadRows.rows.get(THREAD)?.reasoningEffort, "low");
  assert.equal(store.getState().reasoningEffort, "low");
  store.getState().setActiveThreadId(null);
  store.getState().applyThreadScopedSettings(null, null);
  assert.equal(store.getState().reasoningEffort, "high");
  remotePin(runtime, null);
  assert.equal(store.getState().reasoningEffort, "medium");
});

test("leaving mid-pairing persists the requested effort rather than the pin", async () => {
  const runtime = await boot("held-leave", false);
  runtime.useChatRuntimeStore.getState().setReasoningEffort("low");
  remotePin(runtime, "high");
  runtime.useChatRuntimeStore.getState().setActiveThreadId("other-thread");
  await runtime.commitHeldThreadScopedEditsToTheirThread();
  assert.equal(threadRows.rows.get(THREAD)?.reasoningEffort, "low");
});

test("a capability downgrade releases an effort pin", async () => {
  const runtime = await boot("toggle-only");
  const store = runtime.useChatRuntimeStore;
  remotePin(runtime, "high");
  const caps = { ...CAPS, reasoningStyle: "enable_thinking" as const };
  store.setState(caps);
  runtime.reconcilePinnedReasoningEffort({ checkpoint: MODEL, caps, providerType: "openai" });
  assert.equal(store.getState().reasoningEffort, "medium");
  assert.equal(runtime.pinHoldsLiveEffort(), false);
});

test("a global effort edit survives pinning after leaving a saved chat", async () => {
  const runtime = await boot("global-after-thread");
  const store = runtime.useChatRuntimeStore;
  store.getState().setActiveThreadId(null);
  store.getState().applyThreadScopedSettings(null, null);
  store.getState().setReasoningEffort("low");
  remotePin(runtime, "high");
  remotePin(runtime, null);
  assert.equal(store.getState().reasoningEffort, "low");
});

test("reselecting a pinned level preserves the unsent chat's preference", async () => {
  const runtime = await boot("reselect-pin", null);
  const store = runtime.useChatRuntimeStore;
  store.getState().setReasoningEffort("low");
  remotePin(runtime, "high");
  store.getState().setReasoningEffort("high");
  assert.equal(pinnedReasoningEffort(MODEL, CAPS.reasoningEffortLevels), "high");
  remotePin(runtime, null);
  assert.equal(store.getState().reasoningEffort, "low");
  assert.equal(runtime.pinHoldsLiveEffort(), false);
});

test("choosing a different effort clears the pin and keeps the new preference", async () => {
  const runtime = await boot("replace-pin", null);
  const store = runtime.useChatRuntimeStore;
  remotePin(runtime, "high");
  store.getState().setReasoningEffort("low");
  assert.equal(pinnedReasoningEffort(MODEL, CAPS.reasoningEffortLevels), null);
  remotePin(runtime, null);
  assert.equal(store.getState().reasoningEffort, "low");
  assert.equal(runtime.pinHoldsLiveEffort(), false);
});

test("eject restores effort before a snapshotless chat captures its defaults", async () => {
  const runtime = await boot("eject-unsent", null);
  const store = runtime.useChatRuntimeStore;
  store.getState().setReasoningEffort("low");
  remotePin(runtime, "high");
  store.getState().clearCheckpoint();
  assert.equal(store.getState().params.checkpoint, "");
  assert.equal(store.getState().reasoningEffort, "low");
  assert.equal(runtime.pinHoldsLiveEffort(), false);
  assert.equal(pinnedReasoningEffort(MODEL, CAPS.reasoningEffortLevels), "high");
  runtime.beginThreadScopedPairing(THREAD);
  store.getState().applyThreadScopedSettings(null, null);
  store.getState().setActiveThreadId(THREAD);
  store.getState().applyThreadScopedSettings(THREAD, null);
  assert.equal(runtime.threadScopedOverride("reasoningEffort"), "low");
  store.getState().clearCheckpoint();
  assert.equal(store.getState().reasoningEffort, "low");
});

test("thinking pins survive eject and outrank the family default on reload", () => {
  storageData.clear();
  persistReasoningEnabled("qwen-32b", false);
  persistReasoningEnabled("qwen-9b", true);
  assert.equal(storageData.get(`${ENABLED_KEY}::qwen-32b`), "false");
  assert.equal(
    resolveReasoningEnabledOnLoad({
      reasoningAlwaysOn: false,
      supportsReasoning: true,
      supportsReasoningOff: true,
      pinned: pinnedReasoningEnabled("qwen-32b"),
      reloadingSameModel: false,
      previousEnabled: true,
      reasoningDefault: true,
    }),
    false,
  );
  assert.equal(
    resolveReasoningEnabledOnLoad({
      reasoningAlwaysOn: false,
      supportsReasoning: true,
      supportsReasoningOff: true,
      pinned: pinnedReasoningEnabled("qwen-9b"),
      reloadingSameModel: false,
      previousEnabled: false,
      reasoningDefault: false,
    }),
    true,
  );
  assert.equal(
    resolveReasoningEnabledOnLoad({
      reasoningAlwaysOn: true,
      supportsReasoning: true,
      supportsReasoningOff: false,
      pinned: false,
      reloadingSameModel: false,
      previousEnabled: false,
      reasoningDefault: true,
    }),
    true,
  );
  assert.equal(
    resolveReasoningEnabledOnLoad({
      reasoningAlwaysOn: false,
      supportsReasoning: true,
      supportsReasoningOff: false,
      pinned: false,
      reloadingSameModel: false,
      previousEnabled: false,
      reasoningDefault: true,
    }),
    true,
  );
  assert.equal(
    resolveReasoningEnabledOnLoad({
      reasoningAlwaysOn: false,
      supportsReasoning: true,
      supportsReasoningOff: true,
      pinned: null,
      reloadingSameModel: true,
      previousEnabled: false,
      reasoningDefault: true,
    }),
    false,
  );
  assert.equal(
    resolveReasoningEnabledOnLoad({
      reasoningAlwaysOn: false,
      supportsReasoning: true,
      supportsReasoningOff: true,
      pinned: null,
      reloadingSameModel: false,
      previousEnabled: false,
      reasoningDefault: true,
    }),
    true,
  );
});

test("a same-model reload keeps the live value over a stale pin", () => {
  for (const previousEnabled of [true, false]) {
    assert.equal(
      resolveReasoningEnabledOnLoad({
        reasoningAlwaysOn: false,
        supportsReasoning: true,
        supportsReasoningOff: true,
        pinned: !previousEnabled,
        reloadingSameModel: true,
        previousEnabled,
        reasoningDefault: true,
      }),
      previousEnabled,
    );
  }
});

test("adopting a resident model at page start does not read the thinking pin", () => {
  const source = readFileSync(
    new URL("../src/features/chat/lib/apply-inference-status-to-store.ts", import.meta.url),
    "utf8",
  );
  assert.match(
    source,
    /const pinnedThinking = options\.adoptingExistingServerModel\s*\?\s*null\s*:\s*pinnedReasoningEnabled\(checkpointId\);/,
  );
});

test("a load reads the thinking pin under the load path as well as the catalog id", () => {
  const source = readFileSync(
    new URL("../src/features/chat/hooks/use-chat-model-runtime.ts", import.meta.url),
    "utf8",
  );
  assert.match(
    source,
    /pinned:\s*pinnedReasoningEnabled\(loadPath\)\s*\?\?\s*pinnedReasoningEnabled\(modelId\),/,
  );
});

test("a reload of the resident load path counts as a same-model reload for thinking", () => {
  const source = readFileSync(
    new URL("../src/features/chat/hooks/use-chat-model-runtime.ts", import.meta.url),
    "utf8",
  );
  assert.match(
    source,
    /reloadingSameModel:\s*reloadingSameModel \|\|\s*\(previousCheckpoint === loadPath &&/,
  );
});

test("turning thinking off pins the loaded checkpoint; persist false does not", async () => {
  const runtime = await boot("thinking-pin");
  const store = runtime.useChatRuntimeStore;
  store.getState().setReasoningEnabled(false);
  assert.equal(pinnedReasoningEnabled(MODEL), false);
  assert.equal(storageData.get(`${ENABLED_KEY}::${MODEL}`), "false");
  store.getState().setReasoningEnabled(true, { persist: false });
  assert.equal(pinnedReasoningEnabled(MODEL), false);
  store.getState().setReasoningEnabled(true);
  assert.equal(pinnedReasoningEnabled(MODEL), true);
  store.getState().setReasoningEnabled(false);
  store.getState().clearCheckpoint();
  assert.equal(store.getState().reasoningEnabled, true);
  assert.equal(pinnedReasoningEnabled(MODEL), false);
  assert.equal(
    resolveReasoningEnabledOnLoad({
      reasoningAlwaysOn: false,
      supportsReasoning: true,
      supportsReasoningOff: true,
      pinned: pinnedReasoningEnabled(MODEL),
      reloadingSameModel: false,
      previousEnabled: store.getState().reasoningEnabled,
      reasoningDefault: true,
    }),
    false,
  );
});

test("eject restores the active thread's effort without persisting the pin", async (t) => {
  const runtime = await boot("eject-thread");
  const store = runtime.useChatRuntimeStore;
  t.mock.timers.enable({ apis: ["setTimeout"] });
  store.getState().setReasoningEffort("low");
  remotePin(runtime, "high");
  store.getState().clearCheckpoint();
  assert.equal(store.getState().reasoningEffort, "low");
  t.mock.timers.tick(400);
  await runtime.awaitStartedThreadScopedSettingsWrites();
  assert.equal(threadRows.rows.get(THREAD)?.reasoningEffort, "low");
  assert.equal(settingsHttp.puts.some((patch) => "reasoningEffort" in patch), false);
});

test("deleting a connection clears its selected model without changing the chat", async () => {
  const runtime = await boot("deleted-provider");
  const store = runtime.useChatRuntimeStore;
  const key = "unsloth_chat_last_external_checkpoint";
  const deletedModel = "external::removed-connection::claude-haiku-4-5";

  store.getState().setCheckpoint(deletedModel, null);
  runtime.clearDeletedProviderSelection("removed-connection");
  assert.equal(store.getState().params.checkpoint, "");
  assert.equal(storageData.has(key), false);
  assert.equal(store.getState().activeThreadId, THREAD);

  store.getState().setCheckpoint(MODEL, null);
  runtime.clearDeletedProviderSelection("removed-connection");
  assert.equal(store.getState().params.checkpoint, MODEL);
  assert.equal(storageData.get(key), MODEL);

  // This tab still shows the removed model while another tab remembers a different one.
  store.getState().setCheckpoint(deletedModel, null);
  storageData.set(key, MODEL);
  runtime.clearDeletedProviderSelection("removed-connection");
  assert.equal(store.getState().params.checkpoint, "");
  assert.equal(storageData.get(key), MODEL);
});

test("deleting the selected connection preserves another chat's tool run", async () => {
  const runtime = await boot("deleted-provider-with-active-tool");
  const store = runtime.useChatRuntimeStore;
  const otherChat = "other-chat";
  const tool = "terminal-call";
  const owner = () => {};
  const state = store.getState();

  state.setCheckpoint("external::removed-connection::claude-haiku-4-5", null);
  state.setToolStatus(otherChat, "terminal", owner);
  state.appendToolLiveOutput(tool, "in progress");
  state.setToolFullOutput("earlier-call", "completed output");
  state.setLiveCompacting(otherChat, true);

  runtime.clearDeletedProviderSelection("removed-connection");

  const after = store.getState();
  assert.equal(after.params.checkpoint, "");
  assert.equal(after.toolStatusByThreadId[otherChat]?.[0]?.owner, owner);
  assert.equal(after.toolLiveOutput[tool], "in progress");
  assert.equal(after.toolFullOutput["earlier-call"], "completed output");
  assert.equal(after.liveGenerationByThreadId[otherChat]?.compacting, true);
});

test("switching between chats isolates reasoningEnabled, reasoningEffort, preserveThinking, and fastMode across reload", async (t) => {
  const chatA = "chat-a";
  const chatB = "chat-b";
  const legacyChat = "chat-legacy";
  const runtime = await boot("per-chat-reasoning-fastmode", null);
  const store = runtime.useChatRuntimeStore;
  t.mock.timers.enable({ apis: ["setTimeout"] });
  store.setState({ preserveThinking: false, reasoningEnabled: true, reasoningEffort: "medium" });
  store.getState().setParams({ ...store.getState().params, fastMode: false }, { persist: false });

  threadRows.rows.set(chatA, {});
  threadRows.rows.set(chatB, {});
  threadRows.rows.set(legacyChat, { toolsEnabled: true });

  // Chat A: thinking off, low effort, preserveThinking true, fastMode true
  store.getState().setActiveThreadId(chatA);
  store.getState().applyThreadScopedSettings(chatA, {});
  store.getState().setReasoningEnabled(false);
  store.getState().setReasoningEffort("low");
  store.getState().setPreserveThinking(true);
  store.getState().setParams({ ...store.getState().params, fastMode: true });
  t.mock.timers.tick(400);
  await runtime.awaitStartedThreadScopedSettingsWrites();

  // Chat B: thinking on, high effort, preserveThinking false, fastMode false
  store.getState().setActiveThreadId(chatB);
  store.getState().applyThreadScopedSettings(chatB, {});
  store.getState().setReasoningEnabled(true);
  store.getState().setReasoningEffort("high");
  store.getState().setPreserveThinking(false);
  store.getState().setParams({ ...store.getState().params, fastMode: false });
  t.mock.timers.tick(400);
  await runtime.awaitStartedThreadScopedSettingsWrites();

  // Switching back to Chat A restores Chat A without leaking Chat B or overwriting global defaults.
  store.getState().setActiveThreadId(chatA);
  store.getState().applyThreadScopedSettings(chatA, threadRows.rows.get(chatA) ?? null);
  assert.equal(store.getState().reasoningEnabled, false);
  assert.equal(store.getState().reasoningEffort, "low");
  assert.equal(store.getState().preserveThinking, true);
  assert.equal(store.getState().params.fastMode, true);
  assert.equal(settingsHttp.puts.some((patch) => "preserveThinking" in patch), false);

  // Legacy thread without preserveThinking / fastMode / reasoningEffort falls back to global defaults.
  store.getState().setActiveThreadId(legacyChat);
  store.getState().applyThreadScopedSettings(legacyChat, threadRows.rows.get(legacyChat) ?? null);
  assert.equal(store.getState().reasoningEnabled, true);
  assert.equal(store.getState().reasoningEffort, "medium");
  assert.equal(store.getState().preserveThinking, false);
  assert.equal(store.getState().params.fastMode, false);

  // Simulated reload: fresh runtime instance hydrates global defaults and restores Chat A from saved row.
  await runtime.flushPendingChatSettings();
  await runtime.awaitStartedThreadScopedSettingsWrites();
  const savedRows = new Map(threadRows.rows);
  const reloaded = await import(`${runtimeUrl}?scenario=per-chat-reasoning-reload`) as RuntimeModule;
  previousRuntime = reloaded;
  threadRows.rows.clear();
  for (const [id, row] of savedRows) threadRows.rows.set(id, { ...row });
  settingsHttp.settings = {
    rememberParamsPerModel: false,
    reasoningEffort: "medium",
    reasoningEnabled: true,
    preserveThinking: false,
    inferenceParams: { fastMode: false },
  };
  await reloaded.useChatRuntimeStore.getState().hydratePersistedSettings();
  reloaded.useChatRuntimeStore.getState().setCheckpoint(MODEL, null);
  reloaded.useChatRuntimeStore.setState({ ...CAPS });
  reloaded.useChatRuntimeStore.getState().setActiveThreadId(chatA);
  reloaded.useChatRuntimeStore.getState().applyThreadScopedSettings(chatA, threadRows.rows.get(chatA) ?? null);
  assert.equal(reloaded.useChatRuntimeStore.getState().reasoningEnabled, false);
  assert.equal(reloaded.useChatRuntimeStore.getState().reasoningEffort, "low");
  assert.equal(reloaded.useChatRuntimeStore.getState().preserveThinking, true);
  assert.equal(reloaded.useChatRuntimeStore.getState().params.fastMode, true);
});

test("saved thread reasoningEffort clamps unsupported levels and beats per-model effort and thinking pins without overwriting them", async () => {
  const runtime = await boot("thread-beats-pins");
  const store = runtime.useChatRuntimeStore;

  // Persist both a per-model effort pin ("high") and a per-model thinking pin (false).
  createModelReasoningEffortStore(storage).getState().setModelReasoningEffort(MODEL, "high");
  useModelReasoningEffortStore.getState().syncFromStorage();
  persistReasoningEnabled(MODEL, false);

  // Saved thread with explicit reasoningEnabled: true and reasoningEffort: "xhigh" (clamped to "high" on ["low","medium","high"], or explicit "low" below).
  store.getState().setActiveThreadId("saved-low");
  store.getState().applyThreadScopedSettings("saved-low", {
    reasoningEnabled: true,
    reasoningEffort: "low",
  });
  assert.equal(store.getState().reasoningEnabled, true);
  assert.equal(store.getState().reasoningEffort, "low");
  assert.equal(pinnedReasoningEffort(MODEL, CAPS.reasoningEffortLevels), "high");
  assert.equal(pinnedReasoningEnabled(MODEL), false);

  // Unsupported effort on the active model ("xhigh" when only low|medium|high are offered) clamps cleanly while keeping "xhigh" on record.
  store.getState().setActiveThreadId("saved-xhigh");
  store.getState().applyThreadScopedSettings("saved-xhigh", {
    reasoningEffort: "xhigh",
  });
  assert.equal(store.getState().reasoningEffort, "high");
  assert.equal(runtime.threadScopedOverride("reasoningEffort"), "xhigh");

  // Legacy thread without saved reasoning settings still falls back to the model pins.
  store.getState().setActiveThreadId("legacy-no-reasoning");
  store.getState().applyThreadScopedSettings("legacy-no-reasoning", {
    toolsEnabled: true,
  });
  assert.equal(store.getState().reasoningEnabled, false);
  assert.equal(store.getState().reasoningEffort, "high");
});
