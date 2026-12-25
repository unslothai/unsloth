// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

const { store: localStorageFake, fireWindowEvent } = installLocalStorageFake();
localStorageFake.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);

const { settingsHttp } = await import("./helpers/store-stubs/settings-http.ts");
const { CROSS_WINDOW_EDIT_KEY, CHAT_DEEP_RESEARCH_ENABLED_KEY, CHAT_TOOLS_ENABLED_KEY, resolveToolsEnabledOnLoad, useChatRuntimeStore } = await import(
  "../src/features/chat/stores/chat-runtime-store.ts"
);

const MODEL = "unsloth/Qwen3-0.6B-GGUF";

// Single-store scenarios reuse a captured payload to simulate a fresh edit
// in another tab. The two-store race below delivers the original events as-is.
let fixtureRevision = 0;
function deliver(newValue: string | null): void {
  const edit = newValue && JSON.parse(newValue);
  if (edit?.revision) {
    const current = JSON.parse(localStorageFake.get(CROSS_WINDOW_EDIT_KEY) ?? "null");
    fixtureRevision = Math.max(fixtureRevision, current?.revision ?? 0, edit.revision) + 1;
    newValue = JSON.stringify({ ...edit, revision: fixtureRevision });
  }
  fireWindowEvent("storage", { key: CROSS_WINDOW_EDIT_KEY, newValue });
}

settingsHttp.settings = {};
useChatRuntimeStore.setState({
  params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.6 },
});
await useChatRuntimeStore.getState().hydratePersistedSettings();

test("a sampling edit here is announced to other windows", () => {
  const state = useChatRuntimeStore.getState();
  state.setParams({ ...state.params, temperature: 1.3 });
  const edit = JSON.parse(localStorageFake.get(CROSS_WINDOW_EDIT_KEY) ?? "null");
  assert.equal(edit?.checkpoint, MODEL);
  assert.equal(JSON.parse(edit?.raw).temperature, 1.3);
});

test("a temperature set in another window is what this window sends next", () => {
  deliver(
    JSON.stringify({
      key: "inferenceParams",
      raw: JSON.stringify({ temperature: 0.2 }),
      checkpoint: MODEL,
      nonce: Math.random(),
    }),
  );
  assert.equal(useChatRuntimeStore.getState().params.temperature, 0.2);
});

test("an edit made for another model leaves this window's sampling alone", () => {
  deliver(
    JSON.stringify({
      key: "inferenceParams",
      raw: JSON.stringify({ temperature: 1.9 }),
      checkpoint: "some/other-model",
      nonce: Math.random(),
    }),
  );
  assert.equal(useChatRuntimeStore.getState().params.temperature, 0.2);
});

test("turning Search off in another window turns it off here", () => {
  useChatRuntimeStore.setState({ supportsTools: true, toolsEnabled: true });
  deliver(JSON.stringify({ key: CHAT_TOOLS_ENABLED_KEY, raw: "false", nonce: Math.random() }));
  assert.equal(useChatRuntimeStore.getState().toolsEnabled, false);
});

test("remote research revokes full access and conflicting tools without echoing", () => {
  useChatRuntimeStore.setState({
    supportsTools: true, toolsEnabled: true, codeToolsEnabled: true,
    mcpEnabledForChat: true, webFetchToolsEnabled: true, deepResearchEnabled: false,
    permissionMode: "full", bypassPermissions: true, confirmToolCalls: false,
  });
  const last = localStorageFake.get(CROSS_WINDOW_EDIT_KEY);
  deliver(JSON.stringify({ key: CHAT_DEEP_RESEARCH_ENABLED_KEY, raw: "true" }));
  const state = useChatRuntimeStore.getState();
  assert.equal(state.deepResearchEnabled, true);
  assert.equal(state.permissionMode, "auto");
  assert.equal(state.bypassPermissions, false);
  assert.equal(state.confirmToolCalls, true);
  assert.deepEqual([state.toolsEnabled, state.codeToolsEnabled, state.mcpEnabledForChat,
    state.webFetchToolsEnabled], [false, false, false, true]);
  assert.equal(localStorageFake.get(CROSS_WINDOW_EDIT_KEY), last);
  deliver(JSON.stringify({ key: CHAT_TOOLS_ENABLED_KEY, raw: "true" }));
  assert.equal(useChatRuntimeStore.getState().deepResearchEnabled, false);
  assert.equal(useChatRuntimeStore.getState().toolsEnabled, true);
});

test("received preferences respect unavailable tools and ignore malformed records", () => {
  useChatRuntimeStore.setState({ supportsTools: false, toolsEnabled: false });
  deliver(JSON.stringify({ key: CHAT_TOOLS_ENABLED_KEY, raw: "true" }));
  assert.equal(useChatRuntimeStore.getState().toolsEnabled, false);
  deliver("null");
  deliver(JSON.stringify({ key: "inferenceParams", checkpoint: MODEL, raw: "null" }));
});

test("remote research cannot overwrite a chat's pinned Search choice", () => {
  useChatRuntimeStore.setState({ supportsTools: true, deepResearchEnabled: false });
  useChatRuntimeStore.getState().applyThreadScopedSettings("pinned", { toolsEnabled: true });
  assert.equal(useChatRuntimeStore.getState().toolsEnabled, true);
  deliver(JSON.stringify({ key: CHAT_TOOLS_ENABLED_KEY, raw: "false" }));
  deliver(JSON.stringify({ key: CHAT_DEEP_RESEARCH_ENABLED_KEY, raw: "true" }));
  assert.equal(useChatRuntimeStore.getState().toolsEnabled, true);
  assert.equal(useChatRuntimeStore.getState().deepResearchEnabled, false);
  useChatRuntimeStore.getState().applyThreadScopedSettings(null, null);
});

test("remote sampling survives a model defaults replay without echoing", () => {
  useChatRuntimeStore.setState({
    rememberParamsPerModel: true,
    paramsByModel: { [MODEL]: { temperature: 0.6, topP: 0.78 } },
  });
  const last = localStorageFake.get(CROSS_WINDOW_EDIT_KEY);
  deliver(JSON.stringify({ key: "inferenceParams", checkpoint: MODEL, raw: '{"temperature":0.2}' }));
  const state = useChatRuntimeStore.getState();
  assert.deepEqual(state.paramsByModel[MODEL], { temperature: 0.2, topP: 0.78 });
  assert.equal(localStorageFake.get(CROSS_WINDOW_EDIT_KEY), last);
  state.setParams({ ...state.params, temperature: 0.6 }, { fromModelDefaults: true });
  assert.equal(useChatRuntimeStore.getState().params.temperature, 0.2);
});

test("received Search and Research defaults survive navigation without changing pinned choices", () => {
  useChatRuntimeStore.setState({ supportsTools: true, toolsEnabled: true, deepResearchEnabled: false });
  const open = useChatRuntimeStore.getState().applyThreadScopedSettings;
  open("first", {});
  deliver(JSON.stringify({ key: CHAT_TOOLS_ENABLED_KEY, raw: "false" }));
  open("second", {});
  assert.equal(useChatRuntimeStore.getState().toolsEnabled, false);
  open("pinned", { toolsEnabled: true });
  deliver(JSON.stringify({ key: CHAT_DEEP_RESEARCH_ENABLED_KEY, raw: "true" }));
  assert.equal(useChatRuntimeStore.getState().toolsEnabled, true);
  assert.equal(useChatRuntimeStore.getState().deepResearchEnabled, false);
  const replay = resolveToolsEnabledOnLoad(true);
  assert.equal(replay.toolsEnabled, true);
  assert.equal(replay.deepResearchEnabled, false);
  open("third", {});
  assert.equal(useChatRuntimeStore.getState().toolsEnabled, false);
  assert.equal(useChatRuntimeStore.getState().deepResearchEnabled, true);
  open(null, null);
});

test("an inactive model receives its edit before the next defaults replay", () => {
  const other = "unsloth/other-GGUF";
  useChatRuntimeStore.setState({
    rememberParamsPerModel: true,
    paramsByModel: { [other]: { temperature: 0.6, topP: 0.9 } },
  });
  const before = useChatRuntimeStore.getState();
  const last = localStorageFake.get(CROSS_WINDOW_EDIT_KEY);
  deliver(JSON.stringify({ key: "inferenceParams", checkpoint: other, raw: '{"temperature":0.2}' }));
  const state = useChatRuntimeStore.getState();
  assert.equal(state.params, before.params);
  assert.equal(state.queuedSettingsEpoch, before.queuedSettingsEpoch);
  assert.deepEqual(state.paramsByModel[other], { temperature: 0.2, topP: 0.9 });
  assert.equal(localStorageFake.get(CROSS_WINDOW_EDIT_KEY), last);
  state.setParams({ ...state.params, checkpoint: other, temperature: 0.6 }, { fromModelDefaults: true });
  assert.equal(useChatRuntimeStore.getState().params.temperature, 0.2);
});

test("inherited Research stays off when Full Access was retained across chats", () => {
  useChatRuntimeStore.setState({
    supportsTools: true, toolsEnabled: true, deepResearchEnabled: false,
    permissionMode: "full", bypassPermissions: true, confirmToolCalls: false,
  });
  const open = useChatRuntimeStore.getState().applyThreadScopedSettings;
  open("search", { toolsEnabled: true });
  deliver(JSON.stringify({ key: CHAT_DEEP_RESEARCH_ENABLED_KEY, raw: "true" }));
  assert.equal(useChatRuntimeStore.getState().deepResearchEnabled, false);
  open("inherited", {});
  const state = useChatRuntimeStore.getState();
  assert.equal(state.permissionMode, "full");
  assert.equal(state.deepResearchEnabled, false);
  assert.equal(resolveToolsEnabledOnLoad(true).deepResearchEnabled, false);
  open(null, null);
  assert.equal(useChatRuntimeStore.getState().deepResearchEnabled, false);
});

test("inactive edits leave memory alone when per-model remembering is disabled", () => {
  useChatRuntimeStore.setState({ rememberParamsPerModel: false });
  const before = useChatRuntimeStore.getState();
  deliver(JSON.stringify({ key: "inferenceParams", checkpoint: "inactive", raw: '{"temperature":0.2}' }));
  assert.equal(useChatRuntimeStore.getState(), before);
});

test("the sender's Max intent follows the receiving model's window across a switch", () => {
  useChatRuntimeStore.setState({
    rememberParamsPerModel: true,
    paramsByModel: {},
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, maxTokens: 1024 },
  });
  const load = (checkpoint: string, cap: number) => {
    const store = useChatRuntimeStore.getState();
    store.setParams(
      { ...store.params, checkpoint, maxTokens: cap },
      { fromModelDefaults: true, maxTokensCap: cap },
    );
  };
  load(MODEL, 8192);
  const setTokens = (maxTokens: number) => {
    const store = useChatRuntimeStore.getState();
    store.setParams({ ...store.params, maxTokens });
    return localStorageFake.get(CROSS_WINDOW_EDIT_KEY) ?? null;
  };
  const fixed = setTokens(4096);
  const max = setTokens(8192);
  assert.equal(JSON.parse(JSON.parse(max!).raw).maxTokens, 8192);
  load("other", 2048);
  useChatRuntimeStore.setState({ paramsByModel: {} });
  deliver(max);
  load(MODEL, 32768);
  assert.equal(useChatRuntimeStore.getState().params.maxTokens, 32768);
  deliver(fixed);
  assert.equal(useChatRuntimeStore.getState().params.maxTokens, 4096);
  deliver(max);
  assert.equal(useChatRuntimeStore.getState().params.maxTokens, 32768);
});

test("a preset reset clears even unmoved overrides and keeps unrelated memory", () => {
  useChatRuntimeStore.setState({
    rememberParamsPerModel: true,
    paramsByModel: { [MODEL]: { temperature: 0.6, topP: 0.75, fastMode: true } },
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.6, topP: 0.75 },
  });
  const sender = useChatRuntimeStore.getState();
  sender.setParams({ ...sender.params }, { fromPreset: true });
  const reset = localStorageFake.get(CROSS_WINDOW_EDIT_KEY) ?? null;
  useChatRuntimeStore.setState({
    paramsByModel: { [MODEL]: { temperature: 0.2, topP: 0.5, fastMode: true } },
    params: { ...sender.params, temperature: 0.2 },
  });
  deliver(reset);
  const state = useChatRuntimeStore.getState();
  assert.equal(state.params.temperature, 0.6);
  assert.deepEqual(state.paramsByModel[MODEL], { fastMode: true });
  state.setParams({ ...state.params, temperature: 1 }, { fromModelDefaults: true });
  assert.equal(useChatRuntimeStore.getState().params.temperature, 1);
  assert.equal(localStorageFake.get(CROSS_WINDOW_EDIT_KEY), reset);
});

test("hydration keeps the sender's fixed cap when the receiver's slider is clamped", async () => {
  const id = "unsloth/other-window";
  useChatRuntimeStore.setState({
    settingsHydrated: false, rememberParamsPerModel: true, paramsByModel: {},
    params: { ...useChatRuntimeStore.getState().params, checkpoint: id, maxTokens: 1024 },
  });
  const load = (cap: number) => {
    const state = useChatRuntimeStore.getState();
    state.setParams({ ...state.params, maxTokens: cap }, { fromModelDefaults: true, maxTokensCap: cap });
  };
  load(8192);
  settingsHttp.settings = { inferenceParamsByModel: { [id]: { maxTokens: 2048, topP: 0.81 } } };
  settingsHttp.hold();
  const hydrate = useChatRuntimeStore.getState().hydratePersistedSettings();
  deliver(JSON.stringify({
    key: "inferenceParams", checkpoint: id, raw: '{"maxTokens":16384}', rememberedMaxTokens: 16384,
  }));
  settingsHttp.release?.();
  await hydrate;
  const state = useChatRuntimeStore.getState();
  assert.equal(state.params.maxTokens, 8192);
  assert.equal(state.paramsByModel[id]?.maxTokens, 16384);
  assert.equal(state.paramsByModel[id]?.topP, 0.81);
  load(32768);
  assert.equal(useChatRuntimeStore.getState().params.maxTokens, 16384);
});

test("remote custom sampling survives a status refresh until Default is selected", async () => {
  const { mergeBackendRecommendedInference } = await import(
    "../src/features/chat/presets/preset-policy.ts"
  );
  const poll = () => {
    const state = useChatRuntimeStore.getState();
    state.setParams(
      mergeBackendRecommendedInference({
        current: state.params,
        response: { inference: { temperature: 0.6 }, is_gguf: true, context_length: 8192 },
        modelId: MODEL,
        presetSource: state.activePresetSource,
        presetEditedKeys: state.presetEditedKeys,
        loadedContextLength: 8192,
      }),
      { fromModelDefaults: true, maxTokensCap: 8192 },
    );
  };
  useChatRuntimeStore.setState({
    rememberParamsPerModel: true, paramsByModel: {},
    activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.6 },
  });
  const receiver = useChatRuntimeStore.getState();
  receiver.setParams({ ...receiver.params, temperature: 0.2 }, { fromPreset: true, pinsSampling: true });
  const custom = localStorageFake.get(CROSS_WINDOW_EDIT_KEY) ?? null;
  useChatRuntimeStore.getState().setParams(receiver.params, { fromPreset: true, pinsSampling: false });
  const reset = localStorageFake.get(CROSS_WINDOW_EDIT_KEY) ?? null;
  useChatRuntimeStore.setState(receiver);
  deliver(custom);
  poll();
  assert.equal(useChatRuntimeStore.getState().params.temperature, 0.2);
  assert.equal(useChatRuntimeStore.getState().paramsByModel[MODEL]?.temperature, undefined);
  deliver(reset);
  poll();
  assert.equal(useChatRuntimeStore.getState().params.temperature, 0.6);
  assert.equal(useChatRuntimeStore.getState().activePresetSource, "builtin-default");
});

test("remote slider holds and releases survive polling without model memory", async () => {
  const { mergeBackendRecommendedInference } = await import(
    "../src/features/chat/presets/preset-policy.ts"
  );
  useChatRuntimeStore.setState({
    rememberParamsPerModel: false, paramsByModel: {},
    activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.6 },
  });
  const receiver = useChatRuntimeStore.getState();
  receiver.setActivePresetSource("modified", "temperature");
  receiver.setParams({ ...receiver.params, temperature: 0.2 });
  const edit = localStorageFake.get(CROSS_WINDOW_EDIT_KEY) ?? null;
  receiver.setActivePresetSource("builtin-default");
  receiver.setParams(receiver.params);
  const release = localStorageFake.get(CROSS_WINDOW_EDIT_KEY) ?? null;
  useChatRuntimeStore.setState(receiver);
  const poll = () => {
    const state = useChatRuntimeStore.getState();
    state.setParams(
      mergeBackendRecommendedInference({
        current: state.params,
        response: { inference: { temperature: 0.9, top_p: 0.7 }, is_gguf: true },
        modelId: MODEL,
        presetSource: state.activePresetSource,
        presetEditedKeys: state.presetEditedKeys,
        loadedContextLength: 8192,
      }),
      { fromModelDefaults: true, maxTokensCap: 8192 },
    );
    return useChatRuntimeStore.getState();
  };
  deliver(edit);
  const after = poll();
  assert.equal(after.params.temperature, 0.2);
  assert.equal(after.params.topP, 0.7);
  assert.deepEqual(after.paramsByModel, {});
  deliver(release);
  assert.equal(poll().params.temperature, 0.9);
});

test("returning the last slider to Default also releases earlier restored sliders", () => {
  useChatRuntimeStore.setState({
    rememberParamsPerModel: false, activePreset: "Default",
    activePresetSource: "builtin-default", presetEditedKeys: [],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.6, topP: 0.9 },
  });
  const receiver = useChatRuntimeStore.getState();
  const events: string[] = [];
  for (const [key, value, source] of [
    ["temperature", 0.2, "modified"],
    ["topP", 0.7, "modified"],
    ["temperature", 0.6, "modified"],
    ["topP", 0.9, "builtin-default"],
  ] as const) {
    const state = useChatRuntimeStore.getState();
    state.setActivePresetSource(source, key);
    state.setParams({ ...state.params, [key]: value });
    events.push(localStorageFake.get(CROSS_WINDOW_EDIT_KEY)!);
  }
  useChatRuntimeStore.setState(receiver);
  for (const event of events.slice(0, 3)) deliver(event);
  assert.deepEqual(useChatRuntimeStore.getState().presetEditedKeys, ["temperature", "topP"]);
  deliver(events[3]);
  assert.deepEqual(useChatRuntimeStore.getState().presetEditedKeys, []);
  assert.equal(useChatRuntimeStore.getState().activePresetSource, "builtin-default");
});

test("a preset in a saved chat shares its Max Tokens hold without pinning its temperature", () => {
  const state = useChatRuntimeStore.getState();
  state.setActiveThreadId("preset-chat");
  state.applyThreadScopedSettings("preset-chat", { temperature: 0.4 });
  const sender = useChatRuntimeStore.getState();
  sender.setParams({ ...sender.params, temperature: 0.2, maxTokens: 2048 }, {
    fromPreset: true, pinsSampling: true,
  });
  const event = localStorageFake.get(CROSS_WINDOW_EDIT_KEY)!;
  sender.applyThreadScopedSettings(null, null);
  sender.setActiveThreadId(null);
  useChatRuntimeStore.setState({
    activePresetSource: "builtin-default", presetEditedKeys: [],
    params: { ...state.params, temperature: 0.6, maxTokens: 8192 },
  });
  deliver(event);
  const after = useChatRuntimeStore.getState();
  assert.equal(after.params.temperature, 0.6);
  assert.equal(after.params.maxTokens, 2048);
  assert.deepEqual(after.presetEditedKeys, ["maxTokens"]);
});

test("a pending chat edit and a newer received default both survive stale hydration", async () => {
  const { beginThreadScopedPairing } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  useChatRuntimeStore.setState({
    settingsHydrated: false, rememberParamsPerModel: false, paramsByModel: {},
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.6 },
  });
  settingsHttp.settings = { rememberParamsPerModel: false, inferenceParams: { temperature: 0.6 } };
  settingsHttp.hold();
  const hydrate = useChatRuntimeStore.getState().hydratePersistedSettings();
  const state = useChatRuntimeStore.getState();
  state.setActiveThreadId("pairing");
  beginThreadScopedPairing("pairing");
  state.setParams({ ...state.params, temperature: 1.2 });
  deliver(JSON.stringify({ key: "inferenceParams", checkpoint: MODEL, raw: '{"temperature":0.2}' }));
  settingsHttp.release?.();
  await hydrate;
  state.applyThreadScopedSettings("pairing", {});
  assert.equal(useChatRuntimeStore.getState().params.temperature, 1.2);
  state.setActiveThreadId("next");
  state.applyThreadScopedSettings("next", {});
  assert.equal(useChatRuntimeStore.getState().params.temperature, 0.2);
  state.applyThreadScopedSettings(null, null);
});

test("an edit before a switch does not fence the next model's remembered temperature", async () => {
  const other = "unsloth/other-before-hydration";
  useChatRuntimeStore.setState({
    settingsHydrated: false, rememberParamsPerModel: true, paramsByModel: {},
    activeThreadId: null,
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.6 },
  });
  settingsHttp.settings = {
    rememberParamsPerModel: true, inferenceParams: { temperature: 0.5 },
    inferenceParamsByModel: { [other]: { temperature: 1 } },
  };
  settingsHttp.hold();
  const hydrate = useChatRuntimeStore.getState().hydratePersistedSettings();
  deliver(JSON.stringify({ key: "inferenceParams", checkpoint: MODEL, raw: '{"temperature":0.2}' }));
  const state = useChatRuntimeStore.getState();
  state.setParams({ ...state.params, checkpoint: other, temperature: 0.6 }, { fromModelDefaults: true });
  settingsHttp.release?.();
  await hydrate;
  const after = useChatRuntimeStore.getState();
  assert.equal(after.params.temperature, 1);
  assert.equal(after.paramsByModel[MODEL]?.temperature, 0.2);
});

test("the sampling footer releases both moved and unchanged recommendations", () => {
  useChatRuntimeStore.setState({
    rememberParamsPerModel: false, activePreset: "Default", activePresetSource: "modified",
    presetEditedKeys: ["temperature", "topP", "topK"],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.2, topP: 0.9 },
  });
  const receiver = useChatRuntimeStore.getState();
  receiver.setParams({ ...receiver.params, temperature: 0.6, topP: 0.9 });
  const numbers = localStorageFake.get(CROSS_WINDOW_EDIT_KEY)!;
  receiver.releasePresetEditedKeys(["temperature", "topP"]);
  const release = localStorageFake.get(CROSS_WINDOW_EDIT_KEY)!;
  useChatRuntimeStore.setState(receiver);
  deliver(numbers);
  deliver(release);
  const state = useChatRuntimeStore.getState();
  assert.equal(state.params.temperature, 0.6);
  assert.deepEqual(state.presetEditedKeys, ["topK"]);
  assert.equal(localStorageFake.get(CROSS_WINDOW_EDIT_KEY), release);
});

test("a custom preset's numeric limit stays fixed at the sender's context size", async () => {
  const { mergeBackendRecommendedInference } = await import(
    "../src/features/chat/presets/preset-policy.ts"
  );
  useChatRuntimeStore.setState({
    rememberParamsPerModel: true, paramsByModel: {},
    activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, maxTokens: 1024 },
  });
  const state = useChatRuntimeStore.getState();
  state.setParams(state.params, { fromModelDefaults: true, maxTokensCap: 8192 });
  state.setParams({ ...state.params, maxTokens: 8192 }, { fromPreset: true, pinsSampling: true });
  const preset = localStorageFake.get(CROSS_WINDOW_EDIT_KEY)!;
  assert.equal(JSON.parse(preset).rememberedMaxTokens, 8192);
  state.setParams({ ...state.params, maxTokens: 32768 }, { fromModelDefaults: true, maxTokensCap: 32768 });
  deliver(preset);
  const after = useChatRuntimeStore.getState();
  assert.equal(after.params.maxTokens, 8192);
  const replay = mergeBackendRecommendedInference({
    current: after.params,
    response: { is_gguf: true, context_length: 32768 },
    modelId: MODEL,
    presetSource: after.activePresetSource,
    presetEditedKeys: after.presetEditedKeys,
    loadedContextLength: 32768,
  });
  assert.equal(replay.maxTokens, 8192);
});

test("a later remote slider value displaces queued writes but keeps unrelated edits", async () => {
  const { flushPendingChatSettings } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  await flushPendingChatSettings();
  settingsHttp.puts.length = 0;
  useChatRuntimeStore.setState({
    rememberParamsPerModel: true, paramsByModel: {},
    activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.6, topP: 0.9 },
  });
  const state = useChatRuntimeStore.getState();
  state.setParams({ ...state.params, temperature: 0.8 });
  deliver(JSON.stringify({ key: "inferenceParams", checkpoint: MODEL, raw: '{"temperature":0.2}' }));
  const after = useChatRuntimeStore.getState();
  after.setParams({ ...after.params, topP: 0.7 });
  await flushPendingChatSettings();
  assert.ok(settingsHttp.puts.length);
  for (const put of settingsHttp.puts) {
    const global = put.inferenceParams as Record<string, unknown> | undefined;
    const memory = put.inferenceParamsByModel as Record<string, Record<string, unknown>> | undefined;
    assert.equal(global?.temperature, undefined);
    assert.equal(memory?.[MODEL]?.temperature, undefined);
  }
  assert.equal((settingsHttp.puts.at(-1)?.inferenceParams as Record<string, unknown>).topP, 0.7);
  assert.equal(useChatRuntimeStore.getState().paramsByModel[MODEL]?.temperature, 0.2);
});

test("a received preset that shares only Max Tokens leaves no model cap after switching", () => {
  const id = "unsloth/only-max";
  useChatRuntimeStore.setState({
    rememberParamsPerModel: true, paramsByModel: {},
    activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: id, maxTokens: 8192 },
  });
  deliver(JSON.stringify({
    key: "inferenceParams", checkpoint: id, raw: '{"maxTokens":2048}',
    forgetKeys: ["maxTokens"], samplingHolds: { maxTokens: true }, rememberedMaxTokens: 2048,
  }));
  const state = useChatRuntimeStore.getState();
  assert.equal(state.params.maxTokens, 2048);
  state.setParams({ ...state.params, checkpoint: MODEL }, { fromModelDefaults: true });
  assert.equal(useChatRuntimeStore.getState().paramsByModel[id]?.maxTokens, undefined);
});

test("remote edits to a selected custom preset survive switching to a fresh model", () => {
  const params = { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.4 };
  useChatRuntimeStore.setState({
    rememberParamsPerModel: true, paramsByModel: {}, customPresets: [{ name: "Mine", params }],
    activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
  });
  const state = useChatRuntimeStore.getState();
  state.setParams(params, { fromPreset: true, pinsSampling: true });
  state.setActivePreset("Mine");
  state.setActivePresetSource("custom");
  deliver(JSON.stringify({
    key: "inferenceParams", checkpoint: MODEL, raw: '{"temperature":0.2}',
    samplingHolds: { temperature: true },
  }));
  const after = useChatRuntimeStore.getState();
  assert.equal(after.params.temperature, 0.2);
  after.setParams({ ...after.params, checkpoint: "model/fresh" }, { fromModelDefaults: true });
  assert.equal(useChatRuntimeStore.getState().params.temperature, 0.2);
  assert.equal(after.activePresetSource, "modified");
  assert.ok(after.presetEditedKeys.includes("temperature"));
});

test("a click overriding model memory is announced even when it matches the cached default", () => {
  localStorageFake.set(CHAT_TOOLS_ENABLED_KEY, "false");
  localStorageFake.delete(CROSS_WINDOW_EDIT_KEY);
  useChatRuntimeStore.setState({ supportsTools: true, toolsEnabled: true });
  const state = useChatRuntimeStore.getState();
  state.setToolsEnabled(false);
  const event = localStorageFake.get(CROSS_WINDOW_EDIT_KEY);
  const edit = JSON.parse(event ?? "null");
  assert.equal(edit?.key, CHAT_TOOLS_ENABLED_KEY);
  assert.equal(edit?.raw, "false");
  state.setToolsEnabled(false);
  assert.equal(localStorageFake.get(CROSS_WINDOW_EDIT_KEY), event);
});

test("an inactive model receives the preset on load, before defaults can replace it", () => {
  for (const route of ["local", "compare"]) {
    const id = "preset/" + route;
    useChatRuntimeStore.setState({
      rememberParamsPerModel: true, paramsByModel: { [id]: { temperature: 0.9 } },
      activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
      params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.7 },
    });
    deliver(JSON.stringify({
      key: "inferenceParams", checkpoint: id, raw: '{"temperature":0.2,"topP":0.5}',
      forgetKeys: ["temperature", "topP"], samplingHolds: { temperature: true, topP: true },
    }));
    deliver(JSON.stringify({
      key: "inferenceParams", checkpoint: id, raw: '{"topP":0.8}', samplingHolds: { topP: true },
    }));
    const before = useChatRuntimeStore.getState();
    assert.equal(before.params.temperature, 0.7);
    assert.equal(before.activePresetSource, "builtin-default");
    if (route === "local") {
      before.setParams({ ...before.params, checkpoint: id, temperature: 0.6 }, { fromModelDefaults: true });
    } else {
      before.setCheckpoint(id, null);
    }
    const after = useChatRuntimeStore.getState();
    assert.equal(after.params.temperature, 0.2);
    assert.equal(after.params.topP, 0.8);
    assert.equal(after.activePresetSource, "modified");
    assert.ok(after.presetEditedKeys.includes("temperature"));
    after.setCheckpoint("preset/fresh-" + route, null);
    assert.equal(useChatRuntimeStore.getState().params.topP, 0.8);
    assert.equal(useChatRuntimeStore.getState().paramsByModel[id]?.temperature, undefined);
  }
});

test("remote Search mirrors Kimi thinking without overriding a chat's own choice", async () => {
  const { useExternalProvidersStore } = await import("../src/features/chat/stores/external-providers-store.ts");
  useExternalProvidersStore.getState().setProviders([{
    id: "kimi", providerType: "kimi", name: "Kimi", baseUrl: "https://api.moonshot.ai/v1",
    models: ["kimi-k2.5"], createdAt: 0, updatedAt: 0,
  }]);
  useChatRuntimeStore.setState({
    params: { ...useChatRuntimeStore.getState().params, checkpoint: "external::kimi::kimi-k2.5" },
    supportsBuiltinWebSearch: true, toolsEnabled: false, reasoningEnabled: true,
  });
  const search = (enabled: boolean) => {
    deliver(JSON.stringify({ key: CHAT_TOOLS_ENABLED_KEY, raw: String(enabled) }));
    const state = useChatRuntimeStore.getState();
    return [state.toolsEnabled, state.reasoningEnabled];
  };
  assert.deepEqual(search(true), [true, false]);
  assert.deepEqual(search(false), [false, true]);
  const open = useChatRuntimeStore.getState().applyThreadScopedSettings;
  open("thinking", { reasoningEnabled: true });
  assert.deepEqual(search(true), [false, true]);
  open("no-thinking", { reasoningEnabled: false });
  assert.deepEqual(search(false), [false, false]);
  open(null, null);
  useChatRuntimeStore.setState({ supportsTools: true, reasoningEnabled: true, deepResearchEnabled: true });
  assert.deepEqual(search(true), [true, false], "Search picked over Research");
  useExternalProvidersStore.setState({ providers: [] });
});

test("a model visited under a received preset does not acquire its sampling as overrides", () => {
  const other = "preset/visited";
  useChatRuntimeStore.setState({
    rememberParamsPerModel: true, paramsByModel: {},
    activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.6 },
  });
  const pick = (temperature: number, pins: boolean) => deliver(JSON.stringify({
    key: "inferenceParams", checkpoint: MODEL, raw: JSON.stringify({ temperature }),
    forgetKeys: ["temperature"], samplingHolds: { temperature: pins },
  }));
  const load = (checkpoint: string) => {
    const state = useChatRuntimeStore.getState();
    state.setParams({ ...state.params, checkpoint }, { fromModelDefaults: true });
    return useChatRuntimeStore.getState();
  };
  pick(0.2, true);
  assert.equal(load(other).params.temperature, 0.2);
  assert.equal(load(MODEL).paramsByModel[other]?.temperature, undefined);
  pick(0.6, false);
  assert.equal(load(other).params.temperature, 0.6);
});

test("consuming a deferred preset fences a stale hydration response", async () => {
  const id = "preset/late-hydration";
  useChatRuntimeStore.setState({
    settingsHydrated: false, rememberParamsPerModel: true, paramsByModel: {},
    activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.6 },
  });
  settingsHttp.settings = {
    rememberParamsPerModel: true, inferenceParams: { temperature: 0.6 },
    inferenceParamsByModel: { [id]: { temperature: 0.9, topP: 0.7 } },
  };
  settingsHttp.hold();
  const hydrate = useChatRuntimeStore.getState().hydratePersistedSettings();
  deliver(JSON.stringify({
    key: "inferenceParams", checkpoint: id, raw: '{"temperature":0.2}',
    forgetKeys: ["temperature"], samplingHolds: { temperature: true },
  }));
  const state = useChatRuntimeStore.getState();
  state.setParams({ ...state.params, checkpoint: id }, { fromModelDefaults: true });
  settingsHttp.release?.();
  await hydrate;
  const after = useChatRuntimeStore.getState();
  assert.equal(after.params.temperature, 0.2);
  assert.equal(after.params.topP, 0.7);
  assert.equal(after.paramsByModel[id]?.temperature, undefined);
  assert.ok(after.presetEditedKeys.includes("temperature"));
});

test("a newer preset selection supersedes one waiting for a different model", () => {
  for (const source of ["local", "remote"]) {
    const id = "preset/superseded-" + source;
    const params = { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.4 };
    useChatRuntimeStore.setState({
      rememberParamsPerModel: true, paramsByModel: {}, params,
      activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
      customPresets: [{ name: "Latest", params }],
    });
    const pick = (checkpoint: string, temperature: number) => deliver(JSON.stringify({
      key: "inferenceParams", checkpoint, raw: JSON.stringify({ temperature }),
      forgetKeys: ["temperature"], samplingHolds: { temperature: true },
    }));
    pick(id, 0.2);
    const state = useChatRuntimeStore.getState();
    if (source === "local") {
      state.setParams(params, { fromPreset: true, pinsSampling: true });
      state.setActivePreset("Latest");
      state.setActivePresetSource("custom");
    } else {
      pick(MODEL, 0.4);
    }
    state.setParams({ ...params, checkpoint: id, temperature: 0.6 }, { fromModelDefaults: true });
    const after = useChatRuntimeStore.getState();
    assert.equal(after.params.temperature, 0.4);
    if (source === "local") assert.equal(after.activePresetSource, "custom");
  }
});

test("Default in a saved chat releases every hold without sending chat sampling", () => {
  const state = useChatRuntimeStore.getState();
  state.setActiveThreadId("default-chat");
  state.applyThreadScopedSettings("default-chat", { temperature: 0.4 });
  const sender = useChatRuntimeStore.getState();
  sender.setParams({ ...sender.params, temperature: 0.6 }, { fromPreset: true, pinsSampling: false });
  const event = localStorageFake.get(CROSS_WINDOW_EDIT_KEY)!;
  assert.equal(JSON.parse(JSON.parse(event).raw).temperature, undefined);
  sender.applyThreadScopedSettings(null, null);
  sender.setActiveThreadId(null);
  useChatRuntimeStore.setState({
    activePreset: "Default", activePresetSource: "modified", presetEditedKeys: ["temperature", "maxTokens"],
    params: { ...state.params, temperature: 0.2 },
  });
  deliver(event);
  const after = useChatRuntimeStore.getState();
  assert.equal(after.params.temperature, 0.2);
  assert.deepEqual(after.presetEditedKeys, []);
  assert.equal(after.activePresetSource, "builtin-default");
});

test("remote MCP toggles reconcile the local limit without overwriting the sender's cap", async () => {
  const { CHAT_MCP_ENABLED_KEY, flushPendingChatSettings, UNLIMITED_TOOL_CALLS } = await import(
    "../src/features/chat/stores/chat-runtime-store.ts"
  );
  useChatRuntimeStore.setState({ mcpEnabledForChat: false, maxToolCallsPerMessage: 50 });
  await flushPendingChatSettings();
  settingsHttp.puts.length = 0;
  localStorageFake.set("unsloth_max_tool_calls_before_mcp", "5");
  deliver(JSON.stringify({ key: CHAT_MCP_ENABLED_KEY, raw: "true" }));
  assert.equal(useChatRuntimeStore.getState().maxToolCallsPerMessage, UNLIMITED_TOOL_CALLS);
  await flushPendingChatSettings();
  assert.equal(localStorageFake.get("unsloth_max_tool_calls_before_mcp"), "5");
  localStorageFake.set("unsloth_max_tool_calls_before_mcp", "");
  deliver(JSON.stringify({ key: CHAT_MCP_ENABLED_KEY, raw: "false" }));
  assert.equal(useChatRuntimeStore.getState().maxToolCallsPerMessage, 5);
  await flushPendingChatSettings();
  for (const put of settingsHttp.puts) assert.equal(put.maxToolCallsPerMessage, undefined);
});

test("a pending MCP click survives remote defaults and conflicting Research", async () => {
  const { CHAT_MCP_ENABLED_KEY, beginThreadScopedPairing } = await import(
    "../src/features/chat/stores/chat-runtime-store.ts"
  );
  const state = useChatRuntimeStore.getState();
  state.setActiveThreadId("mcp-pending");
  beginThreadScopedPairing("mcp-pending");
  state.setMcpEnabledForChat(true);
  deliver(JSON.stringify({ key: CHAT_MCP_ENABLED_KEY, raw: "false" }));
  assert.equal(useChatRuntimeStore.getState().mcpEnabledForChat, true);
  deliver(JSON.stringify({ key: CHAT_DEEP_RESEARCH_ENABLED_KEY, raw: "true" }));
  assert.equal(useChatRuntimeStore.getState().mcpEnabledForChat, true);
  state.applyThreadScopedSettings("mcp-pending", {});
  assert.equal(useChatRuntimeStore.getState().mcpEnabledForChat, true);
  state.setActiveThreadId(null);
  state.applyThreadScopedSettings(null, null);
});

test("temporary loads leave the visible preset and the pending model's choice alone", () => {
  for (const route of ["local", "compare"]) {
    const id = "preset/background-" + route;
    const params = { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.4 };
    useChatRuntimeStore.setState({
      rememberParamsPerModel: true, paramsByModel: {}, params,
      activePreset: "Visible", activePresetSource: "custom", receivedPreset: null,
      customPresets: [{ name: "Visible", params }], presetEditedKeys: [],
    });
    deliver(JSON.stringify({
      key: "inferenceParams", checkpoint: id, raw: '{"temperature":0.2}',
      forgetKeys: ["temperature"], samplingHolds: { temperature: true },
    }));
    const state = useChatRuntimeStore.getState();
    const options = { persist: false, trackQueuedSettings: false };
    if (route === "local") state.setParams({ ...params, checkpoint: id }, { ...options, fromModelDefaults: true });
    else state.setCheckpoint(id, null, options);
    const background = useChatRuntimeStore.getState();
    assert.equal(background.activePreset, "Visible");
    assert.equal(background.receivedPreset, null);
    state.setCheckpoint(MODEL, null, options);
    state.setCheckpoint(id, null);
    assert.equal(useChatRuntimeStore.getState().params.temperature, 0.2);
  }
});

test("concurrent slider edits keep the latest value and preserve independent queued writes", async () => {
  const { flushPendingChatSettings } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  await flushPendingChatSettings();
  const original = { window, document, localStorage };
  const runtime = new URL("../src/features/chat/stores/chat-runtime-store.ts", import.meta.url);
  const tab = installLocalStorageFake();
  Object.assign(globalThis, { localStorage: original.localStorage });
  Object.assign(window, { localStorage: original.localStorage });
  try {
    const other: typeof import("../src/features/chat/stores/chat-runtime-store.ts") =
      await import(runtime.href + "?second-slider-tab");
    const a = useChatRuntimeStore;
    const b = other.useChatRuntimeStore;
    for (const store of [a, b]) {
      store.setState({
        settingsHydrated: true, rememberParamsPerModel: true, paramsByModel: {},
        activePresetSource: "modified", presetEditedKeys: ["temperature", "topP"],
        params: { ...store.getState().params, checkpoint: MODEL, temperature: 0.6, topP: 0.9 },
      });
    }
    settingsHttp.puts.length = 0;
    a.getState().setParams({ ...a.getState().params, temperature: 0.2, topP: 0.7 });
    const first = localStorageFake.get(CROSS_WINDOW_EDIT_KEY)!;
    b.getState().setParams({ ...b.getState().params, temperature: 0.8 });
    const second = localStorageFake.get(CROSS_WINDOW_EDIT_KEY)!;
    fireWindowEvent("storage", { key: CROSS_WINDOW_EDIT_KEY, newValue: second });
    tab.fireWindowEvent("storage", { key: CROSS_WINDOW_EDIT_KEY, newValue: first });
    await flushPendingChatSettings();
    await other.flushPendingChatSettings();
    for (const store of [a, b]) {
      assert.equal(store.getState().params.temperature, 0.8);
      assert.equal(store.getState().params.topP, 0.7);
      assert.equal(store.getState().paramsByModel[MODEL]?.temperature, 0.8);
    }
    const writes = settingsHttp.puts.map((put) => put.inferenceParams as Record<string, unknown> | undefined);
    assert.deepEqual(writes.map((row) => row?.temperature).filter((v) => v !== undefined), [0.8]);
    assert.deepEqual(writes.map((row) => row?.topP).filter((v) => v !== undefined), [0.7]);
  } finally {
    Object.assign(globalThis, original);
  }
});

test("a delayed preset for another model cannot replace the later selection", () => {
  const id = "preset/delayed-order";
  const params = { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.4 };
  useChatRuntimeStore.setState({
    rememberParamsPerModel: true, paramsByModel: { [id]: { temperature: 0.9 } }, params,
    activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
    customPresets: [{ name: "Latest", params }],
  });
  const state = useChatRuntimeStore.getState();
  state.setParams(params, { fromPreset: true, pinsSampling: true });
  state.setActivePreset("Latest");
  state.setActivePresetSource("custom");
  const latest = JSON.parse(localStorageFake.get(CROSS_WINDOW_EDIT_KEY)!);
  const old = {
    key: "inferenceParams", checkpoint: id, raw: '{"temperature":0.2}',
    forgetKeys: ["temperature"], samplingHolds: { temperature: true },
    revision: latest.revision - 1, nonce: 0.1,
  };
  fireWindowEvent("storage", { key: CROSS_WINDOW_EDIT_KEY, newValue: JSON.stringify(old) });
  state.setParams({ ...params, checkpoint: id, temperature: 0.6 }, { fromModelDefaults: true });
  const after = useChatRuntimeStore.getState();
  assert.equal(after.params.temperature, 0.4);
  assert.equal(after.activePreset, "Latest");
  assert.equal(after.activePresetSource, "custom");
});

test("remote MCP off retires a queued automatic lift but preserves a hand-picked cap", async () => {
  const { CHAT_MCP_ENABLED_KEY, flushPendingChatSettings } = await import(
    "../src/features/chat/stores/chat-runtime-store.ts"
  );
  for (const manual of [false, true]) {
    const state = useChatRuntimeStore.getState();
    state.setMcpEnabledForChat(false);
    state.setMaxToolCallsPerMessage(5);
    await flushPendingChatSettings();
    settingsHttp.puts.length = 0;
    state.setMcpEnabledForChat(true);
    if (manual) state.setMaxToolCallsPerMessage(21);
    deliver(JSON.stringify({ key: CHAT_MCP_ENABLED_KEY, raw: "false" }));
    await flushPendingChatSettings();
    assert.equal(useChatRuntimeStore.getState().maxToolCallsPerMessage, manual ? 21 : 5);
    const caps = settingsHttp.puts.map((put) => put.maxToolCallsPerMessage).filter((v) => v !== undefined);
    assert.deepEqual(caps, manual ? [21] : []);
  }
});

test("an inactive model's newer edit cannot remove the current model's sampling hold", async () => {
  const { mergeBackendRecommendedInference } = await import(
    "../src/features/chat/presets/preset-policy.ts"
  );
  useChatRuntimeStore.setState({
    rememberParamsPerModel: false, paramsByModel: {}, receivedPreset: null,
    activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.6 },
  });
  const publish = (checkpoint: string, revision: number) => fireWindowEvent("storage", {
    key: CROSS_WINDOW_EDIT_KEY, newValue: JSON.stringify({
      key: "inferenceParams", checkpoint, raw: '{"temperature":0.2}',
      samplingHolds: { temperature: true }, revision, nonce: 0.5,
    }),
  });
  publish("order/other", 10002);
  publish(MODEL, 10001);
  const state = useChatRuntimeStore.getState();
  assert.equal(state.params.temperature, 0.2);
  const refreshed = mergeBackendRecommendedInference({
    current: state.params, response: { inference: { temperature: 0.6 }, is_gguf: true },
    modelId: MODEL, presetSource: state.activePresetSource,
    presetEditedKeys: state.presetEditedKeys, loadedContextLength: 8192,
  });
  assert.equal(refreshed.temperature, 0.2);
});

test("incognito suppresses Research locally without broadcasting a user edit", () => {
  useChatRuntimeStore.setState({
    incognito: false, supportsTools: true, permissionMode: "auto", deepResearchEnabled: true,
  });
  localStorageFake.set(CHAT_DEEP_RESEARCH_ENABLED_KEY, "true");
  const last = localStorageFake.get(CROSS_WINDOW_EDIT_KEY);
  useChatRuntimeStore.getState().setIncognito(true);
  assert.equal(useChatRuntimeStore.getState().deepResearchEnabled, false);
  assert.equal(localStorageFake.get(CROSS_WINDOW_EDIT_KEY), last);
  useChatRuntimeStore.getState().setIncognito(false);
});

test("an older Research cycle cannot disable or cancel a newer Search click", async () => {
  const { flushPendingChatSettings } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  await flushPendingChatSettings();
  const original = { window, document, localStorage };
  const runtime = new URL("../src/features/chat/stores/chat-runtime-store.ts", import.meta.url);
  const tab = installLocalStorageFake();
  Object.assign(globalThis, { localStorage: original.localStorage });
  Object.assign(window, { localStorage: original.localStorage });
  try {
    const other: typeof import("../src/features/chat/stores/chat-runtime-store.ts") =
      await import(runtime.href + "?second-search-tab");
    settingsHttp.settings = {};
    await other.useChatRuntimeStore.getState().hydratePersistedSettings();
    const a = useChatRuntimeStore;
    const b = other.useChatRuntimeStore;
    for (const store of [a, b]) {
      store.setState({
        settingsHydrated: true, supportsTools: true, incognito: false,
        deepResearchEnabled: false, toolsEnabled: false, permissionMode: "auto",
        params: { ...store.getState().params, checkpoint: MODEL },
      });
    }
    settingsHttp.puts.length = 0;
    const delayed: string[] = [];
    const write = original.localStorage.setItem;
    original.localStorage.setItem = (key, value) => {
      write(key, value);
      if (key === CROSS_WINDOW_EDIT_KEY) delayed.push(value);
    };
    try {
      a.getState().setDeepResearchEnabled(true);
      a.getState().setDeepResearchEnabled(false);
    } finally {
      original.localStorage.setItem = write;
    }
    b.getState().setToolsEnabled(true);
    fireWindowEvent("storage", { key: CROSS_WINDOW_EDIT_KEY, newValue: localStorageFake.get(CROSS_WINDOW_EDIT_KEY) });
    for (const newValue of delayed) tab.fireWindowEvent("storage", { key: CROSS_WINDOW_EDIT_KEY, newValue });
    await flushPendingChatSettings();
    await other.flushPendingChatSettings();
    assert.ok(delayed.length >= 2);
    for (const store of [a, b]) {
      assert.equal(store.getState().toolsEnabled, true);
      assert.equal(store.getState().deepResearchEnabled, false);
    }
    assert.ok(settingsHttp.puts.some((put) => put.toolsEnabled === true));
  } finally {
    Object.assign(globalThis, original);
  }
});

test("a clamped received limit follows the window only up to the fixed value without memory", () => {
  useChatRuntimeStore.setState({
    rememberParamsPerModel: false, paramsByModel: {}, receivedPreset: null,
    activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, maxTokens: 8192 },
  });
  const windowSize = (maxTokensCap: number) => {
    const state = useChatRuntimeStore.getState();
    state.setParams(state.params, { fromModelDefaults: true, maxTokensCap });
    return useChatRuntimeStore.getState().params.maxTokens;
  };
  windowSize(8192);
  deliver(JSON.stringify({
    key: "inferenceParams", checkpoint: MODEL, raw: '{"maxTokens":16384}',
    rememberedMaxTokens: 16384, samplingHolds: { maxTokens: true },
  }));
  assert.equal(useChatRuntimeStore.getState().params.maxTokens, 8192);
  assert.equal(windowSize(32768), 16384);
  assert.equal(windowSize(4096), 4096);
  useChatRuntimeStore.getState().setCheckpoint(MODEL, null, { maxTokensCap: 32768 });
  const after = useChatRuntimeStore.getState();
  assert.equal(after.params.maxTokens, 16384);
  assert.deepEqual(after.paramsByModel, {});
  after.setParams({ ...after.params, maxTokens: 1024 });
  assert.equal(windowSize(32768), 1024);
});

test("a preset's fixed limit survives clamping without becoming a model override", () => {
  useChatRuntimeStore.setState({
    rememberParamsPerModel: true, paramsByModel: { [MODEL]: { maxTokens: 4096 } },
    activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, maxTokens: 8192 },
  });
  const load = (maxTokensCap: number) => {
    const state = useChatRuntimeStore.getState();
    state.setParams(state.params, { fromModelDefaults: true, maxTokensCap });
    return useChatRuntimeStore.getState().params.maxTokens;
  };
  load(8192);
  deliver(JSON.stringify({
    key: "inferenceParams", checkpoint: MODEL, raw: '{"maxTokens":16384}',
    forgetKeys: ["maxTokens"], samplingHolds: { maxTokens: true }, rememberedMaxTokens: 16384,
  }));
  assert.equal(useChatRuntimeStore.getState().params.maxTokens, 8192);
  assert.equal(load(32768), 16384);
  assert.equal(useChatRuntimeStore.getState().paramsByModel[MODEL]?.maxTokens, undefined);
});

test("a slider edit during initial settings load is announced and outranks delayed notifications", async () => {
  const { flushPendingChatSettings } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  await flushPendingChatSettings();
  settingsHttp.puts.length = 0;
  useChatRuntimeStore.setState({
    settingsHydrated: false, rememberParamsPerModel: true, paramsByModel: {}, receivedPreset: null,
    activePreset: "Default", activePresetSource: "modified", presetEditedKeys: ["temperature"],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.6 },
  });
  settingsHttp.settings = { rememberParamsPerModel: true, inferenceParams: { temperature: 0.6 } };
  settingsHttp.hold();
  const state = useChatRuntimeStore.getState();
  const hydrate = state.hydratePersistedSettings();
  const older = JSON.stringify({
    key: "inferenceParams", checkpoint: MODEL, raw: '{"temperature":0.2}',
    samplingHolds: { temperature: true }, revision: 20000, nonce: 0.3,
  });
  localStorageFake.set(CROSS_WINDOW_EDIT_KEY, older);
  state.setParams({ ...state.params, temperature: 0.8 });
  const edit = JSON.parse(localStorageFake.get(CROSS_WINDOW_EDIT_KEY)!);
  fireWindowEvent("storage", { key: CROSS_WINDOW_EDIT_KEY, newValue: older });
  settingsHttp.release?.();
  await hydrate;
  await flushPendingChatSettings();
  assert.equal(JSON.parse(edit.raw).temperature, 0.8);
  assert.equal(useChatRuntimeStore.getState().params.temperature, 0.8);
  assert.equal(useChatRuntimeStore.getState().paramsByModel[MODEL]?.temperature, 0.8);
  assert.ok(settingsHttp.puts.some((put) => (put.inferenceParams as {temperature?: number})?.temperature === 0.8));
});

test("external window changes project a received limit without echoing the smaller cap", async () => {
  const { useExternalProvidersStore } = await import("../src/features/chat/stores/external-providers-store.ts");
  const { learnServedWindows } = await import("../src/features/chat/served-windows.ts");
  const { buildExternalModelId } = await import("../src/features/chat/external-providers.ts");
  const { flushPendingChatSettings } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  const model = "Qwen/Qwen3-32B";
  for (const remember of [true, false]) {
    const connection = { id: "external-cap-" + remember, baseUrl: "http://gpu:8000/v1" };
    const checkpoint = buildExternalModelId(connection.id, model);
    useExternalProvidersStore.setState({ providers: [{
      ...connection, providerType: "vllm", name: "vLLM", models: [model], createdAt: 0, updatedAt: 0,
    }] });
    const learn = (context_length: number) => learnServedWindows(connection, [{ id: model, context_length }]);
    learn(8192);
    useChatRuntimeStore.setState({
      rememberParamsPerModel: remember, paramsByModel: {}, receivedPreset: null,
      activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
      params: { ...useChatRuntimeStore.getState().params, checkpoint, maxTokens: 4096 },
    });
    await flushPendingChatSettings();
    settingsHttp.puts.length = 0;
    const before = localStorageFake.get(CROSS_WINDOW_EDIT_KEY);
    deliver(JSON.stringify({
      key: "inferenceParams", checkpoint, raw: '{"maxTokens":16384}',
      rememberedMaxTokens: 16384, samplingHolds: { maxTokens: true },
    }));
    assert.equal(useChatRuntimeStore.getState().params.maxTokens, 8192);
    learn(32768);
    assert.equal(useChatRuntimeStore.getState().params.maxTokens, 16384);
    learn(4096);
    assert.equal(useChatRuntimeStore.getState().params.maxTokens, 4096);
    learn(65536);
    assert.equal(useChatRuntimeStore.getState().params.maxTokens, 16384);
    assert.equal(useChatRuntimeStore.getState().paramsByModel[checkpoint]?.maxTokens, remember ? 16384 : undefined);
    await flushPendingChatSettings();
    assert.equal(localStorageFake.get(CROSS_WINDOW_EDIT_KEY), before);
    assert.equal(settingsHttp.puts.length, 0);
    learn(8192);
    const clamped = useChatRuntimeStore.getState();
    clamped.setParams({ ...clamped.params, topP: remember ? 0.81 : 0.82 });
    learn(32768);
    assert.equal(useChatRuntimeStore.getState().params.maxTokens, 16384);
    if (remember) assert.equal(useChatRuntimeStore.getState().paramsByModel[checkpoint]?.maxTokens, 16384);
  }
  useExternalProvidersStore.setState({ providers: [] });
});

test("remote Fast Mode leaves inherited preset values out of the next model's memory", async () => {
  const { flushPendingChatSettings } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  await flushPendingChatSettings();
  settingsHttp.puts.length = 0;
  const fresh = "preset/fast-mode";
  useChatRuntimeStore.setState({
    rememberParamsPerModel: true, paramsByModel: {}, receivedPreset: null,
    activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.6, fastMode: false },
  });
  deliver(JSON.stringify({
    key: "inferenceParams", checkpoint: MODEL, raw: '{"temperature":0.2,"maxTokens":2048}',
    forgetKeys: ["temperature", "maxTokens"], samplingHolds: { temperature: true, maxTokens: true },
  }));
  deliver(JSON.stringify({
    key: "inferenceParams", checkpoint: MODEL, raw: '{"fastMode":true}', samplingHolds: {},
  }));
  const state = useChatRuntimeStore.getState();
  assert.equal(state.params.fastMode, true);
  state.setCheckpoint(fresh, null);
  state.setCheckpoint(MODEL, null);
  await flushPendingChatSettings();
  assert.equal(useChatRuntimeStore.getState().paramsByModel[fresh], undefined);
  for (const put of settingsHttp.puts) {
    assert.equal((put.inferenceParamsByModel as Record<string, unknown> | undefined)?.[fresh], undefined);
  }
});

test("intermediate window sizes never save the projected token limit", async () => {
  const { flushPendingChatSettings } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  await flushPendingChatSettings();
  settingsHttp.puts.length = 0;
  useChatRuntimeStore.setState({
    rememberParamsPerModel: false, paramsByModel: {}, receivedPreset: null,
    activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, maxTokens: 8192 },
  });
  const state = useChatRuntimeStore.getState();
  state.setParams(state.params, { fromModelDefaults: true, maxTokensCap: 8192 });
  deliver(JSON.stringify({
    key: "inferenceParams", checkpoint: MODEL, raw: '{"maxTokens":16384}',
    rememberedMaxTokens: 16384, samplingHolds: { maxTokens: true },
  }));
  state.setParams(state.params, { fromModelDefaults: true, maxTokensCap: 12288 });
  assert.equal(useChatRuntimeStore.getState().params.maxTokens, 12288);
  await flushPendingChatSettings();
  state.setCheckpoint(MODEL, null, { maxTokensCap: 14336 });
  assert.equal(useChatRuntimeStore.getState().params.maxTokens, 14336);
  await flushPendingChatSettings();
  for (const put of settingsHttp.puts) {
    assert.equal((put.inferenceParams as Record<string, unknown> | undefined)?.maxTokens, undefined);
  }
});

test("a local Fast Mode edit keeps received preset ownership until a preset field changes", () => {
  useChatRuntimeStore.setState({
    rememberParamsPerModel: true, paramsByModel: {}, receivedPreset: null,
    activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.6, fastMode: false },
  });
  deliver(JSON.stringify({
    key: "inferenceParams", checkpoint: MODEL, raw: '{"temperature":0.2}',
    forgetKeys: ["temperature"], samplingHolds: { temperature: true },
  }));
  const state = useChatRuntimeStore.getState();
  state.setActivePresetSource("modified");
  state.setParams({ ...state.params, fastMode: true });
  state.setCheckpoint("preset/local-fast", null);
  state.setCheckpoint(MODEL, null);
  const after = useChatRuntimeStore.getState();
  assert.equal(after.paramsByModel["preset/local-fast"], undefined);
  assert.equal(after.receivedPreset?.temperature, 0.2);
  after.setActivePresetSource("modified");
  after.setParams({ ...after.params, systemPrompt: "Local edit" });
  assert.equal(useChatRuntimeStore.getState().receivedPreset, null);
});

test("connected-model saves outrank delayed Run settings notifications", async () => {
  const { flushPendingChatSettings } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  await flushPendingChatSettings();
  settingsHttp.puts.length = 0;
  const checkpoint = "external::test::connected";
  useChatRuntimeStore.setState({
    rememberParamsPerModel: true, paramsByModel: {},
    params: { ...useChatRuntimeStore.getState().params, checkpoint, systemPrompt: "Before" },
  });
  const older = JSON.stringify({
    key: "inferenceParams", checkpoint, raw: '{"systemPrompt":"Old","maxTokens":1024}',
    revision: 30000, nonce: 0.6,
  });
  localStorageFake.set(CROSS_WINDOW_EDIT_KEY, older);
  useChatRuntimeStore.getState().setRememberedParamsForModel(checkpoint, { systemPrompt: "New", maxTokens: 4096 });
  fireWindowEvent("storage", { key: CROSS_WINDOW_EDIT_KEY, newValue: older });
  await flushPendingChatSettings();
  const after = useChatRuntimeStore.getState();
  assert.equal(after.params.systemPrompt, "New");
  assert.equal(after.params.maxTokens, 4096);
  assert.equal(after.paramsByModel[checkpoint]?.systemPrompt, "New");
  const rows = settingsHttp.puts.map((put) => put.inferenceParamsByModel as Record<string, {systemPrompt?: string}>);
  assert.ok(rows.some((row) => row?.[checkpoint]?.systemPrompt === "New"));
});

test("releasing an unchanged slider orders the recommendation ahead of a delayed value", () => {
  useChatRuntimeStore.setState({
    rememberParamsPerModel: false, paramsByModel: {}, receivedPreset: null,
    activePreset: "Default", activePresetSource: "modified", presetEditedKeys: ["temperature"],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.6 },
  });
  const older = JSON.stringify({
    key: "inferenceParams", checkpoint: MODEL, raw: '{"temperature":0.2}',
    samplingHolds: { temperature: true }, revision: 40000, nonce: 0.7,
  });
  localStorageFake.set(CROSS_WINDOW_EDIT_KEY, older);
  useChatRuntimeStore.getState().releasePresetEditedKeys(["temperature"]);
  const reset = JSON.parse(localStorageFake.get(CROSS_WINDOW_EDIT_KEY)!);
  fireWindowEvent("storage", { key: CROSS_WINDOW_EDIT_KEY, newValue: older });
  assert.equal(useChatRuntimeStore.getState().params.temperature, 0.6);
  assert.deepEqual(useChatRuntimeStore.getState().presetEditedKeys, []);
  assert.equal(JSON.parse(reset.raw).temperature, 0.6);
});

test("another model's Search click updates defaults without overriding a remembered opt-out", () => {
  const other = "model/opted-out";
  useChatRuntimeStore.setState({
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL },
    supportsTools: true, toolsEnabled: false, deepResearchEnabled: false,
  });
  const state = useChatRuntimeStore.getState();
  state.setCheckpoint(other, null);
  state.setToolsEnabled(false);
  state.setCheckpoint(MODEL, null);
  state.setToolsEnabled(true);
  const event = localStorageFake.get(CROSS_WINDOW_EDIT_KEY)!;
  state.setCheckpoint(other, null);
  assert.equal(useChatRuntimeStore.getState().toolsEnabled, false);
  deliver(event);
  assert.equal(useChatRuntimeStore.getState().toolsEnabled, false);
  assert.equal(localStorageFake.get(CHAT_TOOLS_ENABLED_KEY), "true");
  state.setCheckpoint("model/without-memory", null);
  assert.equal(useChatRuntimeStore.getState().toolsEnabled, true);
});

test("staging and rolling back a load excludes its context length from Run edits", () => {
  useChatRuntimeStore.setState({
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, maxSeqLength: 32768, temperature: 0.6 },
  });
  const before = localStorageFake.get(CROSS_WINDOW_EDIT_KEY);
  const state = useChatRuntimeStore.getState();
  state.setParams({ ...state.params, maxSeqLength: 8192 });
  assert.equal(localStorageFake.get(CROSS_WINDOW_EDIT_KEY), before);
  state.setParams({ ...state.params, temperature: 0.2 });
  const edit = JSON.parse(localStorageFake.get(CROSS_WINDOW_EDIT_KEY)!);
  assert.deepEqual(JSON.parse(edit.raw), { temperature: 0.2 });
  deliver(JSON.stringify({ key: "inferenceParams", checkpoint: MODEL, raw: '{"maxSeqLength":8192}' }));
  assert.equal(useChatRuntimeStore.getState().params.maxSeqLength, 32768);
});

test("external Max follows a growing server window while a literal preset cap does not", async () => {
  const { useExternalProvidersStore } = await import("../src/features/chat/stores/external-providers-store.ts");
  const { learnServedWindows } = await import("../src/features/chat/served-windows.ts");
  const { buildExternalModelId } = await import("../src/features/chat/external-providers.ts");
  const model = "Qwen/Qwen3-32B";
  const connection = { id: "external-max", baseUrl: "http://gpu:8000/v1" };
  const checkpoint = buildExternalModelId(connection.id, model);
  useExternalProvidersStore.setState({ providers: [{
    ...connection, providerType: "vllm", name: "vLLM", models: [model], createdAt: 0, updatedAt: 0,
  }] });
  const learn = (context_length: number) => learnServedWindows(connection, [{ id: model, context_length }]);
  for (const preset of [false, true]) {
    learn(8192);
    useChatRuntimeStore.setState({
      rememberParamsPerModel: true, paramsByModel: {}, receivedPreset: null,
      activePreset: "Default", activePresetSource: "modified", presetEditedKeys: ["maxTokens"],
      params: { ...useChatRuntimeStore.getState().params, checkpoint, maxTokens: 4096 },
    });
    const receiver = useChatRuntimeStore.getState();
    receiver.setParams({ ...receiver.params, maxTokens: 8192 }, { fromPreset: preset, pinsSampling: preset });
    const event = localStorageFake.get(CROSS_WINDOW_EDIT_KEY)!;
    useChatRuntimeStore.setState(receiver);
    deliver(event);
    learn(32768);
    assert.equal(useChatRuntimeStore.getState().params.maxTokens, preset ? 8192 : 32768);
  }
  useExternalProvidersStore.setState({ providers: [] });
});

test("Think recommendations stay local while a manual edit is still announced", async () => {
  const { applyQwenThinkingParams } = await import("../src/features/chat/utils/qwen-params.ts");
  useChatRuntimeStore.setState({
    rememberParamsPerModel: true, paramsByModel: {}, receivedPreset: null,
    activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: MODEL, temperature: 0.6, topP: 0.95 },
  });
  const before = localStorageFake.get(CROSS_WINDOW_EDIT_KEY);
  applyQwenThinkingParams(false);
  const state = useChatRuntimeStore.getState();
  assert.equal(state.params.temperature, 0.7);
  assert.equal(state.params.topP, 0.8);
  assert.equal(localStorageFake.get(CROSS_WINDOW_EDIT_KEY), before);
  state.setParams({ ...state.params, temperature: 0.3 });
  assert.equal(JSON.parse(JSON.parse(localStorageFake.get(CROSS_WINDOW_EDIT_KEY)!).raw).temperature, 0.3);
});

test("returning to an external model resolves received Max against its served window", async () => {
  const { useExternalProvidersStore } = await import("../src/features/chat/stores/external-providers-store.ts");
  const { learnServedWindows } = await import("../src/features/chat/served-windows.ts");
  const { buildExternalModelId } = await import("../src/features/chat/external-providers.ts");
  const connection = { id: "replay-max", baseUrl: "http://gpu:8000/v1" };
  const model = "Qwen/Qwen3-32B";
  const checkpoint = buildExternalModelId(connection.id, model);
  useExternalProvidersStore.setState({ providers: [{
    ...connection, providerType: "vllm", name: "vLLM", models: [model], createdAt: 0, updatedAt: 0,
  }] });
  try {
    learnServedWindows(connection, [{ id: model, context_length: 8192 }]);
    useChatRuntimeStore.setState({
      rememberParamsPerModel: true, paramsByModel: { [MODEL]: { maxTokens: 4096 } }, receivedPreset: null,
      activePreset: "Default", activePresetSource: "modified", presetEditedKeys: ["maxTokens"],
      params: { ...useChatRuntimeStore.getState().params, checkpoint, maxTokens: 4096 },
    });
    const receiver = useChatRuntimeStore.getState();
    receiver.setParams({ ...receiver.params, maxTokens: 8192 });
    const edit = localStorageFake.get(CROSS_WINDOW_EDIT_KEY)!;
    const { REMEMBERED_MAX_TOKENS_MAX } = await import("../src/features/chat/lib/per-model-params.ts");
    assert.equal(JSON.parse(edit).rememberedMaxTokens, REMEMBERED_MAX_TOKENS_MAX);
    useChatRuntimeStore.setState(receiver);
    deliver(edit);
    receiver.setCheckpoint(MODEL, null);
    assert.equal(useChatRuntimeStore.getState().params.maxTokens, 4096);
    receiver.setCheckpoint(checkpoint, null);
    assert.equal(useChatRuntimeStore.getState().params.maxTokens, 8192);
    learnServedWindows(connection, [{ id: model, context_length: 16384 }]);
    assert.equal(useChatRuntimeStore.getState().params.maxTokens, 16384);
  } finally {
    useExternalProvidersStore.setState({ providers: [] });
  }
});

test("a received preset's fixed limit survives switching from an external model at Max", async () => {
  const { useExternalProvidersStore } = await import("../src/features/chat/stores/external-providers-store.ts");
  const { learnServedWindows } = await import("../src/features/chat/served-windows.ts");
  const { buildExternalModelId } = await import("../src/features/chat/external-providers.ts");
  const connection = { id: "external-deferred-cap", baseUrl: "http://gpu:8000/v1" };
  const [a, b] = ["Qwen/Qwen3-8B", "Qwen/Qwen3-32B"].map((model) => buildExternalModelId(connection.id, model));
  useExternalProvidersStore.setState({ providers: [{
    ...connection, providerType: "vllm", name: "vLLM", models: ["Qwen/Qwen3-8B", "Qwen/Qwen3-32B"],
    createdAt: 0, updatedAt: 0,
  }] });
  learnServedWindows(connection, [
    { id: "Qwen/Qwen3-8B", context_length: 8192 }, { id: "Qwen/Qwen3-32B", context_length: 8192 },
  ]);
  useChatRuntimeStore.setState({
    rememberParamsPerModel: true, paramsByModel: {}, receivedPreset: null,
    activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: b, maxTokens: 8192 },
  });
  deliver(JSON.stringify({
    key: "inferenceParams", checkpoint: a, raw: '{"maxTokens":4096}',
    forgetKeys: ["maxTokens"], samplingHolds: { maxTokens: true },
  }));
  useChatRuntimeStore.getState().setCheckpoint(a, null);
  assert.equal(useChatRuntimeStore.getState().params.maxTokens, 4096);
  useExternalProvidersStore.setState({ providers: [] });
});

test("received preset limits survive an unrelated edit and an external Max switch", async () => {
  const { useExternalProvidersStore } = await import("../src/features/chat/stores/external-providers-store.ts");
  const { learnServedWindows } = await import("../src/features/chat/served-windows.ts");
  const { buildExternalModelId } = await import("../src/features/chat/external-providers.ts");
  const connection = { id: "external-active-preset", baseUrl: "http://gpu:8000/v1" };
  const models = ["Qwen/Qwen3-8B", "Qwen/Qwen3-32B"];
  const [a, b] = models.map((model) => buildExternalModelId(connection.id, model));
  useExternalProvidersStore.setState({ providers: [{
    ...connection, providerType: "vllm", name: "vLLM", models, createdAt: 0, updatedAt: 0,
  }] });
  const learn = (sizeA: number, sizeB: number) => learnServedWindows(connection, [
    { id: models[0], context_length: sizeA }, { id: models[1], context_length: sizeB },
  ]);
  const start = () => useChatRuntimeStore.setState({
    rememberParamsPerModel: true, paramsByModel: {}, receivedPreset: null,
    activePreset: "Default", activePresetSource: "builtin-default", presetEditedKeys: [],
    params: { ...useChatRuntimeStore.getState().params, checkpoint: a, maxTokens: 4096, temperature: 0.6 },
  });
  const receive = (maxTokens: number) => deliver(JSON.stringify({
    key: "inferenceParams", checkpoint: a, raw: JSON.stringify({ maxTokens }),
    forgetKeys: ["maxTokens"], samplingHolds: { maxTokens: true },
  }));

  learn(8192, 32768);
  start();
  receive(16384);
  const edited = useChatRuntimeStore.getState();
  edited.setParams({ ...edited.params, temperature: 0.3 });
  learn(32768, 32768);
  assert.equal(useChatRuntimeStore.getState().params.maxTokens, 16384);

  learn(8192, 32768);
  start();
  receive(8192);
  assert.equal(useChatRuntimeStore.getState().params.maxTokens, 8192);
  useChatRuntimeStore.getState().setCheckpoint(b, null);
  assert.equal(useChatRuntimeStore.getState().params.maxTokens, 8192);

  learn(8192, 32768);
  start();
  receive(8192);
  const unrelated = useChatRuntimeStore.getState();
  unrelated.setParams({ ...unrelated.params, temperature: 0.4 });
  assert.equal(useChatRuntimeStore.getState().receivedPreset, null);
  useChatRuntimeStore.getState().setCheckpoint(b, null);
  assert.equal(useChatRuntimeStore.getState().params.maxTokens, 8192);
  useExternalProvidersStore.setState({ providers: [] });
});

test("another tab changes the MCP default without switching off draft apps", async () => {
  const { CHAT_MCP_ENABLED_KEY } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  const state = useChatRuntimeStore.getState;
  state().setActiveThreadId(null);
  state().applyThreadScopedSettings(null, null);
  const checkpoint = "draft-with-telegram";
  useChatRuntimeStore.setState({ params: { ...state().params, checkpoint } });
  state().selectMcpServers(["telegram"]);
  localStorageFake.set(CHAT_MCP_ENABLED_KEY, "false");
  localStorageFake.set("unsloth_chat_pills_by_model", JSON.stringify({ [checkpoint]: { mcpEnabledForChat: false } }));
  deliver(JSON.stringify({ key: CHAT_MCP_ENABLED_KEY, raw: "false", checkpoint, revision: Number.MAX_SAFE_INTEGER - 1, nonce: 1 }));
  assert.equal(state().mcpEnabledForChat, true);
  assert.deepEqual(state().mcpChatServerIds, ["telegram"]);
  state().resetDraftChatSettings();
  assert.equal(state().mcpEnabledForChat, false);
});

test("apps picked in another tab reach an untouched New chat as that list, not every app", async () => {
  const { CHAT_MCP_ENABLED_KEY } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  const state = useChatRuntimeStore.getState;
  state().setActiveThreadId(null);
  state().applyThreadScopedSettings(null, null);
  state().resetDraftChatSettings();
  localStorageFake.set("unsloth_chat_mcp_server_ids", JSON.stringify(["notion"]));
  localStorageFake.set(CHAT_MCP_ENABLED_KEY, "true");
  deliver(JSON.stringify({
    key: CHAT_MCP_ENABLED_KEY, raw: "true", checkpoint: state().params.checkpoint,
    revision: Number.MAX_SAFE_INTEGER - 1, nonce: 2,
  }));
  assert.equal(state().mcpEnabledForChat, true);
  assert.deepEqual(state().mcpChatServerIds, ["notion"]);
});

test("MCP switched off in another tab keeps an app list this tab has not sent yet", async () => {
  const { CHAT_MCP_ENABLED_KEY, flushPendingChatSettings } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  const state = useChatRuntimeStore.getState;
  await flushPendingChatSettings();
  settingsHttp.puts.length = 0;
  state().selectMcpServers(["telegram", "notion"]);
  deliver(JSON.stringify({ key: CHAT_MCP_ENABLED_KEY, raw: "false" }));
  await flushPendingChatSettings();
  const sent = Object.assign({}, ...settingsHttp.puts);
  assert.deepEqual(sent.mcpChatServerIds, ["telegram", "notion"]);
  assert.equal(sent.mcpEnabledForChat, undefined);
});

test("turning MCP on tells other tabs when only this model had it off", async () => {
  const { CHAT_MCP_ENABLED_KEY } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  const state = useChatRuntimeStore.getState;
  state().setMcpEnabledForChat(true);
  useChatRuntimeStore.setState({ mcpEnabledForChat: false });
  assert.equal(localStorageFake.get(CHAT_MCP_ENABLED_KEY), "true");
  localStorageFake.delete(CROSS_WINDOW_EDIT_KEY);
  state().setMcpEnabledForChat(true);
  assert.equal(JSON.parse(localStorageFake.get(CROSS_WINDOW_EDIT_KEY) ?? "null")?.key, CHAT_MCP_ENABLED_KEY);
});

test("the last app unchecked in another tab outlives settings that were still loading", async () => {
  const { CHAT_MCP_ENABLED_KEY, flushPendingChatSettings } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  const state = useChatRuntimeStore.getState;
  state().setActiveThreadId(null);
  state().applyThreadScopedSettings(null, null);
  state().resetDraftChatSettings();
  await flushPendingChatSettings();
  settingsHttp.settings = { mcpEnabledForChat: true, mcpChatServerIds: ["telegram"] };
  useChatRuntimeStore.setState({ settingsHydrated: false });
  settingsHttp.hold();
  const hydrate = state().hydratePersistedSettings();
  localStorageFake.set("unsloth_chat_mcp_server_ids", "[]");
  localStorageFake.set(CHAT_MCP_ENABLED_KEY, "false");
  deliver(JSON.stringify({ key: CHAT_MCP_ENABLED_KEY, raw: "false" }));
  settingsHttp.release?.();
  settingsHttp.gate = null;
  await hydrate;
  assert.equal(localStorageFake.get("unsloth_chat_mcp_server_ids"), "[]");
  assert.equal(state().mcpChatServerIds, undefined);
});

test("a New chat whose model keeps MCP off still gets the apps picked in another tab", async () => {
  const { CHAT_MCP_ENABLED_KEY } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  const state = useChatRuntimeStore.getState;
  localStorageFake.set("unsloth_chat_mcp_server_ids", JSON.stringify(["telegram"]));
  state().setActiveThreadId(null);
  state().applyThreadScopedSettings(null, null);
  localStorageFake.set("unsloth_chat_pills_by_model", JSON.stringify({ quiet: { mcpEnabledForChat: false } }));
  useChatRuntimeStore.setState({ params: { ...state().params, checkpoint: "quiet" }, mcpEnabledForChat: false });
  state().resetDraftChatSettings();
  localStorageFake.set("unsloth_chat_mcp_server_ids", JSON.stringify(["notion"]));
  localStorageFake.set(CHAT_MCP_ENABLED_KEY, "true");
  deliver(JSON.stringify({ key: CHAT_MCP_ENABLED_KEY, raw: "true", checkpoint: "another-model" }));
  assert.equal(state().mcpEnabledForChat, false);
  state().setMcpEnabledForChat(true);
  assert.deepEqual(state().mcpChatServerIds, ["notion"]);
  assert.equal(localStorageFake.get("unsloth_chat_mcp_server_ids"), JSON.stringify(["notion"]));
});

test("an MCP edit from another tab brings its own app list", async () => {
  const { CHAT_MCP_ENABLED_KEY } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  const state = useChatRuntimeStore.getState;
  localStorageFake.delete(CROSS_WINDOW_EDIT_KEY);
  state().selectMcpServers(["notion", "docs"]);
  const sent = JSON.parse(localStorageFake.get(CROSS_WINDOW_EDIT_KEY) ?? "{}");
  assert.equal(sent.apps, JSON.stringify(["notion", "docs"]));
  state().resetDraftChatSettings();
  localStorageFake.set("unsloth_chat_mcp_server_ids", JSON.stringify(["older"]));
  deliver(JSON.stringify({ key: CHAT_MCP_ENABLED_KEY, raw: "true", apps: JSON.stringify(["linear"]) }));
  assert.deepEqual(state().mcpChatServerIds, ["linear"]);
  assert.equal(localStorageFake.get("unsloth_chat_mcp_server_ids"), JSON.stringify(["linear"]));
});

test("MCP turned on in another tab before either tab loaded the app list keeps that list", async () => {
  const { CHAT_MCP_ENABLED_KEY, flushPendingChatSettings } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  const state = useChatRuntimeStore.getState;
  localStorageFake.set("unsloth_chat_mcp_server_ids", "[]");
  localStorageFake.set(CHAT_MCP_ENABLED_KEY, "false");
  state().setActiveThreadId(null);
  state().applyThreadScopedSettings(null, null);
  state().resetDraftChatSettings();
  await flushPendingChatSettings();
  localStorageFake.delete("unsloth_chat_mcp_server_ids");
  settingsHttp.settings = { mcpEnabledForChat: false, mcpChatServerIds: ["telegram"] };
  useChatRuntimeStore.setState({ settingsHydrated: false });
  settingsHttp.hold();
  const hydrate = state().hydratePersistedSettings();
  deliver(JSON.stringify({ key: CHAT_MCP_ENABLED_KEY, raw: "true", apps: null }));
  settingsHttp.release?.();
  settingsHttp.gate = null;
  await hydrate;
  assert.equal(state().mcpEnabledForChat, true);
  assert.deepEqual(state().mcpChatServerIds, ["telegram"]);
});
