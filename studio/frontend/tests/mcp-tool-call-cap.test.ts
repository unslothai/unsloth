// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test, { type TestContext } from "node:test";
import type * as chatRuntime from "../src/features/chat/stores/chat-runtime-store.ts";
import { installLocalStorageFake } from "./helpers/kit.ts";

const { store: storage } = installLocalStorageFake();
register("./thread-sampling-resolver.mjs", import.meta.url);

const { settingsHttp } = await import("./helpers/store-stubs/settings-http.ts");
const { threadRows } = await import(
  "./helpers/store-stubs/chat-history-storage.ts"
);
const { useExternalProvidersStore } = await import(
  "../src/features/chat/stores/external-providers-store.ts"
);
type RuntimeModule = typeof chatRuntime;
const runtimeUrl = new URL(
  "../src/features/chat/stores/chat-runtime-store.ts",
  import.meta.url,
).href;
const MAX = 9999;

async function boot(t: TestContext): Promise<RuntimeModule> {
  storage.clear();
  storage.set("unsloth_chat_settings_imported_to_studio_db", "true");
  settingsHttp.settings = { rememberParamsPerModel: false };
  settingsHttp.puts.length = 0;
  threadRows.reset();
  useExternalProvidersStore.setState({ providers: [] });
  const runtime = (await import(
    `${runtimeUrl}?scenario=${encodeURIComponent(t.name)}`
  )) as RuntimeModule;
  t.after(() => runtime.flushPendingChatSettings());
  const store = runtime.useChatRuntimeStore;
  await store.getState().hydratePersistedSettings();
  store.setState({ supportsTools: true });
  return runtime;
}

function cap(runtime: RuntimeModule): number {
  return runtime.useChatRuntimeStore.getState().maxToolCallsPerMessage;
}

test("the default is no limit on tool calls per message", async (t) => {
  const runtime = await boot(t);
  assert.equal(runtime.DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE, MAX);
  assert.equal(cap(runtime), MAX);
});

test("turning MCP on lifts the cap to Max and turning it off restores it", async (t) => {
  const runtime = await boot(t);
  const state = () => runtime.useChatRuntimeStore.getState();
  state().setMaxToolCallsPerMessage(12);
  state().setMcpEnabledForChat(true);
  assert.equal(cap(runtime), MAX);
  await runtime.flushPendingChatSettings();
  assert.equal(settingsHttp.puts.at(-1)?.maxToolCallsPerMessage, MAX); // saved like a slider move
  state().setMcpEnabledForChat(true); // already on: must not overwrite the saved 12
  state().setMcpEnabledForChat(false);
  assert.equal(cap(runtime), 12);
  await runtime.flushPendingChatSettings();
  assert.equal(settingsHttp.puts.at(-1)?.maxToolCallsPerMessage, 12);
});

test("a value picked while MCP is on survives turning MCP off", async (t) => {
  const runtime = await boot(t);
  const state = () => runtime.useChatRuntimeStore.getState();
  state().setMcpEnabledForChat(true);
  assert.equal(cap(runtime), MAX);
  state().setMaxToolCallsPerMessage(30);
  state().setMcpEnabledForChat(false);
  assert.equal(cap(runtime), 30);
});

test("Max picked by hand while MCP is on stays after turning MCP off", async (t) => {
  const runtime = await boot(t);
  const state = () => runtime.useChatRuntimeStore.getState();
  state().setMaxToolCallsPerMessage(12);
  state().setMcpEnabledForChat(true);
  state().setMaxToolCallsPerMessage(30);
  state().setMaxToolCallsPerMessage(MAX);
  state().setMcpEnabledForChat(false);
  assert.equal(cap(runtime), MAX);
});

test("Off and Max are restored as they were", async (t) => {
  const runtime = await boot(t);
  const state = () => runtime.useChatRuntimeStore.getState();
  state().setMaxToolCallsPerMessage(0);
  state().setMcpEnabledForChat(true);
  assert.equal(cap(runtime), MAX);
  state().setMcpEnabledForChat(false);
  assert.equal(cap(runtime), 0);
  state().setMaxToolCallsPerMessage(MAX);
  state().setMcpEnabledForChat(true);
  state().setMcpEnabledForChat(false);
  assert.equal(cap(runtime), MAX);
});

test("Deep Research switching MCP off restores the cap", async (t) => {
  const runtime = await boot(t);
  const state = () => runtime.useChatRuntimeStore.getState();
  state().setMaxToolCallsPerMessage(12);
  state().setMcpEnabledForChat(true);
  assert.equal(cap(runtime), MAX);
  state().setDeepResearchEnabled(true);
  assert.equal(state().mcpEnabledForChat, false);
  assert.equal(cap(runtime), 12);
});

test("switching to a chat with MCP off restores the cap, and back lifts it", async (t) => {
  const runtime = await boot(t);
  const state = () => runtime.useChatRuntimeStore.getState();
  state().setMaxToolCallsPerMessage(12);
  state().setActiveThreadId("mcp-chat");
  state().applyThreadScopedSettings("mcp-chat", null);
  await runtime.awaitThreadScopedSettingsWrite("mcp-chat");
  state().setMcpEnabledForChat(true);
  assert.equal(cap(runtime), MAX);
  await runtime.awaitThreadScopedSettingsWrite("mcp-chat");
  state().setActiveThreadId("plain-chat");
  state().applyThreadScopedSettings("plain-chat", {
    mcpEnabledForChat: false,
  } as never);
  assert.equal(state().mcpEnabledForChat, false);
  assert.equal(cap(runtime), 12);
  state().setActiveThreadId("mcp-chat");
  state().applyThreadScopedSettings("mcp-chat", {
    mcpEnabledForChat: true,
  } as never);
  assert.equal(state().mcpEnabledForChat, true);
  assert.equal(cap(runtime), MAX);
});

test("after a reload with MCP's Max saved, a chat with MCP off gets the old cap back", async (t) => {
  const first = await boot(t);
  const before = () => first.useChatRuntimeStore.getState();
  before().setMaxToolCallsPerMessage(12);
  before().setActiveThreadId("mcp-chat");
  before().applyThreadScopedSettings("mcp-chat", null);
  before().setMcpEnabledForChat(true);
  await first.flushPendingChatSettings();
  assert.equal(settingsHttp.puts.at(-1)?.maxToolCallsPerMessage, MAX);

  settingsHttp.settings = { ...settingsHttp.settings, maxToolCallsPerMessage: MAX };
  const reloaded = (await import(
    `${runtimeUrl}?scenario=${encodeURIComponent(`${t.name} reload`)}`
  )) as RuntimeModule;
  t.after(() => reloaded.flushPendingChatSettings());
  const state = () => reloaded.useChatRuntimeStore.getState();
  await state().hydratePersistedSettings();
  state().setActiveThreadId("plain-chat");
  state().applyThreadScopedSettings("plain-chat", {
    mcpEnabledForChat: false,
  } as never);
  assert.equal(cap(reloaded), 12);
  state().setActiveThreadId("mcp-chat");
  state().applyThreadScopedSettings("mcp-chat", {
    mcpEnabledForChat: true,
  } as never);
  assert.equal(cap(reloaded), MAX);
});

test("chats opened before settings hydrate still get the cap reconciled", async (t) => {
  await boot(t);
  for (const [mcpChat, saved] of [
    [false, MAX],
    [true, MAX],
    [true, 12],
  ] as const) {
    // Max on the server with the pre-MCP 12 in this browser, or a plain 12.
    settingsHttp.settings = { rememberParamsPerModel: false, maxToolCallsPerMessage: saved };
    storage.set("unsloth_max_tool_calls_before_mcp", saved === MAX ? "12" : "");
    const reloaded = (await import(
      `${runtimeUrl}?scenario=${encodeURIComponent(`${t.name} ${mcpChat} ${saved}`)}`
    )) as RuntimeModule;
    t.after(() => reloaded.flushPendingChatSettings());
    const state = () => reloaded.useChatRuntimeStore.getState();
    state().setActiveThreadId("chat");
    state().applyThreadScopedSettings("chat", {
      mcpEnabledForChat: mcpChat,
    } as never);
    await state().hydratePersistedSettings();
    assert.equal(cap(reloaded), mcpChat ? MAX : 12);
  }
});

test("a cap picked while MCP is on survives a reload", async (t) => {
  const first = await boot(t);
  const before = () => first.useChatRuntimeStore.getState();
  before().setActiveThreadId("mcp-chat");
  before().applyThreadScopedSettings("mcp-chat", null);
  before().setMcpEnabledForChat(true);
  before().setMaxToolCallsPerMessage(10);
  await first.flushPendingChatSettings();

  settingsHttp.settings = { ...settingsHttp.settings, maxToolCallsPerMessage: 10 };
  settingsHttp.puts.length = 0;
  const reloaded = (await import(
    `${runtimeUrl}?scenario=${encodeURIComponent(`${t.name} reload`)}`
  )) as RuntimeModule;
  t.after(() => reloaded.flushPendingChatSettings());
  const state = () => reloaded.useChatRuntimeStore.getState();
  state().setActiveThreadId("mcp-chat");
  state().applyThreadScopedSettings("mcp-chat", {
    mcpEnabledForChat: true,
  } as never);
  await state().hydratePersistedSettings();
  assert.equal(cap(reloaded), 10);
  await reloaded.flushPendingChatSettings();
  assert.ok(settingsHttp.puts.every((put) => put.maxToolCallsPerMessage !== MAX));
});

test("a cap picked while MCP is on survives a switch to another chat and back", async (t) => {
  const runtime = await boot(t);
  const state = () => runtime.useChatRuntimeStore.getState();
  state().setActiveThreadId("mcp-chat");
  state().applyThreadScopedSettings("mcp-chat", null);
  state().setMcpEnabledForChat(true);
  state().setMaxToolCallsPerMessage(10);
  await runtime.awaitThreadScopedSettingsWrite("mcp-chat");
  state().setActiveThreadId("plain-chat");
  state().applyThreadScopedSettings("plain-chat", {
    mcpEnabledForChat: false,
  } as never);
  assert.equal(cap(runtime), 10);
  state().setActiveThreadId("mcp-chat");
  state().applyThreadScopedSettings("mcp-chat", {
    mcpEnabledForChat: true,
  } as never);
  assert.equal(cap(runtime), 10);
});

test("turning MCP off and on again lifts a cap picked while it was on", async (t) => {
  const runtime = await boot(t);
  const state = () => runtime.useChatRuntimeStore.getState();
  state().setMcpEnabledForChat(true);
  state().setMaxToolCallsPerMessage(10);
  state().setMcpEnabledForChat(false);
  assert.equal(cap(runtime), 10);
  state().setMcpEnabledForChat(true);
  assert.equal(cap(runtime), MAX);
  state().setMcpEnabledForChat(false);
  assert.equal(cap(runtime), 10);
});

function openNewChat(runtime: RuntimeModule): void {
  const state = runtime.useChatRuntimeStore.getState();
  state.setActiveThreadId(null);
  state.applyThreadScopedSettings(null, null);
}

function apps(runtime: RuntimeModule): [boolean, string[] | undefined] {
  const state = runtime.useChatRuntimeStore.getState();
  return [state.mcpEnabledForChat, state.mcpChatServerIds];
}

test("apps picked in an open chat start the next new chat, until MCP is turned off", async (t) => {
  const runtime = await boot(t);
  const state = () => runtime.useChatRuntimeStore.getState();
  state().setActiveThreadId("chat-a");
  state().applyThreadScopedSettings("chat-a", { mcpEnabledForChat: false });
  state().selectMcpServers(["telegram", "notion"]);
  openNewChat(runtime);
  assert.deepEqual(apps(runtime), [true, ["telegram", "notion"]]);
  state().setMcpEnabledForChat(false);
  state().resetDraftChatSettings();
  assert.deepEqual(apps(runtime), [false, ["telegram", "notion"]]);
});

test("apps picked on the New chat page survive a reload and reach another browser", async (t) => {
  let runtime = await boot(t);
  runtime.useChatRuntimeStore.getState().includeMcpServer("telegram");
  await runtime.flushPendingChatSettings();
  const saved = Object.assign({}, ...settingsHttp.puts);
  assert.deepEqual(saved.mcpChatServerIds, ["telegram"]);
  assert.equal(saved.mcpEnabledForChat, true);
  for (const browser of ["same", "other"]) {
    if (browser === "other") storage.clear();
    storage.set("unsloth_chat_settings_imported_to_studio_db", "true");
    settingsHttp.settings = { ...saved, rememberParamsPerModel: false };
    runtime = (await import(`${runtimeUrl}?reload=${browser}`)) as RuntimeModule;
    await runtime.useChatRuntimeStore.getState().hydratePersistedSettings();
    assert.deepEqual(apps(runtime), [true, ["telegram"]], browser);
  }
});

test("an app picked in an open chat replaces a saved Deep research default", async (t) => {
  const runtime = await boot(t);
  const state = () => runtime.useChatRuntimeStore.getState();
  state().setDeepResearchEnabled(true);
  state().setActiveThreadId("chat-a");
  state().applyThreadScopedSettings("chat-a", { mcpEnabledForChat: false, deepResearchEnabled: false });
  state().selectMcpServers(["telegram"]);
  await runtime.flushPendingChatSettings();
  const saved = Object.assign({}, ...settingsHttp.puts);
  assert.equal(saved.deepResearchEnabled, false);
  openNewChat(runtime);
  assert.equal(state().deepResearchEnabled, false);
  assert.deepEqual(apps(runtime), [true, ["telegram"]]);
});

test("a chat saved with its own MCP switch and no app list keeps every enabled app", async (t) => {
  const runtime = await boot(t);
  const state = () => runtime.useChatRuntimeStore.getState();
  state().selectMcpServers(["telegram"]);
  for (const mcpEnabledForChat of [true, false]) {
    state().setActiveThreadId("older");
    state().applyThreadScopedSettings("older", { mcpEnabledForChat });
    assert.deepEqual(apps(runtime), [mcpEnabledForChat, undefined]);
  }
});

test("turning MCP on for every app replaces a narrower default", async (t) => {
  const runtime = await boot(t);
  const state = () => runtime.useChatRuntimeStore.getState();
  state().selectMcpServers(["telegram"]);
  state().setActiveThreadId("older");
  state().applyThreadScopedSettings("older", { mcpEnabledForChat: false });
  state().setMcpEnabledForChat(true);
  openNewChat(runtime);
  assert.deepEqual(apps(runtime), [true, undefined]);
});

test("a temporary chat starts with the default apps but never changes them", async (t) => {
  const runtime = await boot(t);
  const state = () => runtime.useChatRuntimeStore.getState();
  state().selectMcpServers(["telegram"]);
  state().resetDraftChatSettings();
  state().setIncognito(true);
  assert.deepEqual(apps(runtime), [true, ["telegram"]]);
  state().selectMcpServers(["discord"]);
  state().setMcpEnabledForChat(false);
  state().setIncognito(false);
  state().resetDraftChatSettings();
  assert.deepEqual(apps(runtime), [true, ["telegram"]]);
});

test("MCP turned on while settings load keeps the saved app list", async (t) => {
  storage.clear();
  storage.set("unsloth_chat_settings_imported_to_studio_db", "true");
  settingsHttp.settings = { mcpEnabledForChat: false, mcpChatServerIds: ["telegram"], rememberParamsPerModel: false };
  settingsHttp.puts.length = 0;
  settingsHttp.hold();
  const runtime = (await import(`${runtimeUrl}?scenario=on-while-loading`)) as RuntimeModule;
  t.after(() => runtime.flushPendingChatSettings());
  const hydration = runtime.useChatRuntimeStore.getState().hydratePersistedSettings();
  runtime.useChatRuntimeStore.getState().setMcpEnabledForChat(true);
  settingsHttp.release?.();
  settingsHttp.gate = null;
  await hydration;
  assert.deepEqual(apps(runtime), [true, ["telegram"]]);
  await runtime.flushPendingChatSettings();
  const sent = Object.assign({}, ...settingsHttp.puts);
  assert.equal(sent.mcpEnabledForChat, true);
  assert.equal(sent.mcpChatServerIds, undefined);
});

test("MCP switched off in a temporary chat stays off when settings finish loading", async (t) => {
  storage.clear();
  storage.set("unsloth_chat_settings_imported_to_studio_db", "true");
  settingsHttp.settings = { mcpEnabledForChat: true, rememberParamsPerModel: false };
  settingsHttp.hold();
  const runtime = (await import(`${runtimeUrl}?scenario=temporary-off`)) as RuntimeModule;
  t.after(() => runtime.flushPendingChatSettings());
  const state = () => runtime.useChatRuntimeStore.getState();
  storage.set("unsloth_chat_pills_by_model", JSON.stringify({ model: { mcpEnabledForChat: true } }));
  runtime.useChatRuntimeStore.setState({ params: { ...state().params, checkpoint: "model" } });
  state().setIncognito(true);
  const hydration = state().hydratePersistedSettings();
  state().setMcpEnabledForChat(false);
  settingsHttp.release?.();
  settingsHttp.gate = null;
  await hydration;
  assert.equal(state().mcpEnabledForChat, false);
  assert.equal(storage.get("unsloth_chat_mcp_enabled"), "true");
});

test("a temporary chat replaced while settings load does not hold back the saved default", async (t) => {
  storage.clear();
  storage.set("unsloth_chat_settings_imported_to_studio_db", "true");
  settingsHttp.settings = { mcpEnabledForChat: true, rememberParamsPerModel: false };
  settingsHttp.hold();
  const runtime = (await import(`${runtimeUrl}?scenario=temporary-replaced`)) as RuntimeModule;
  t.after(() => runtime.flushPendingChatSettings());
  const state = () => runtime.useChatRuntimeStore.getState();
  state().setIncognito(true);
  const hydration = state().hydratePersistedSettings();
  state().selectMcpServers(["telegram"]);
  state().resetDraftChatSettings();
  settingsHttp.release?.();
  settingsHttp.gate = null;
  await hydration;
  assert.deepEqual(apps(runtime), [true, undefined]);
});

test("an app picked in a temporary chat leaves a model's Deep research memory alone", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  const remembered = JSON.stringify({ model: { deepResearchEnabled: true } });
  storage.set("unsloth_chat_pills_by_model", remembered);
  store.setState({ params: { ...store.getState().params, checkpoint: "model" } });
  store.getState().setIncognito(true);
  store.getState().selectMcpServers(["telegram"]);
  store.getState().setMcpEnabledForChat(true);
  assert.equal(storage.get("unsloth_chat_pills_by_model"), remembered);
});

test("default apps do not override what a model remembers about MCP", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  store.getState().selectMcpServers(["telegram"]);
  store.getState().resetDraftChatSettings();
  storage.set("unsloth_chat_pills_by_model", JSON.stringify({ quiet: { mcpEnabledForChat: false } }));
  store.setState({ params: { ...store.getState().params, checkpoint: "quiet" } });
  assert.equal(store.getState().mcpEnabledForChat, false);
});

test("the first app selected in a draft follows the chat it creates, not other saved chats", async (t) => {
  const runtime = await boot(t);
  const state = () => runtime.useChatRuntimeStore.getState();
  state().selectMcpServers(["telegram"]);
  assert.equal(state().mcpEnabledForChat, true);
  state().setActiveThreadId("draft", { draftMaterialized: true });
  state().applyThreadScopedSettings("draft", null);
  await runtime.awaitThreadScopedSettingsWrite("draft");
  const saved = threadRows.rows.get("draft");
  assert.deepEqual(saved?.mcpChatServerIds, ["telegram"]);
  assert.equal(saved?.mcpEnabledForChat, true);
  state().setActiveThreadId("other");
  state().applyThreadScopedSettings("other", { mcpEnabledForChat: false });
  assert.equal(state().mcpChatServerIds, undefined);
  assert.equal(state().mcpEnabledForChat, false);
  state().setActiveThreadId("draft");
  state().applyThreadScopedSettings("draft", saved as never);
  assert.deepEqual(state().mcpChatServerIds, ["telegram"]);
  state().selectMcpServers([]);
  await runtime.awaitThreadScopedSettingsWrite("draft");
  assert.deepEqual(threadRows.rows.get("draft")?.mcpChatServerIds, []);
  state().includeMcpServer("blender");
  assert.deepEqual(state().mcpChatServerIds, ["blender"]);
  state().includeMcpServer("unity");
  assert.deepEqual(state().mcpChatServerIds, ["blender", "unity"]);
});

test("an app picked while the new chat is still pairing keeps MCP on after leaving it", async (t) => {
  const runtime = await boot(t);
  const state = () => runtime.useChatRuntimeStore.getState();
  state().setActiveThreadId("draft", { draftMaterialized: true });
  runtime.beginThreadScopedPairing("draft");
  state().selectMcpServers(["telegram"]);
  state().setActiveThreadId("other");
  assert.equal(state().mcpEnabledForChat, true);
  await runtime.commitHeldThreadScopedEditsToTheirThread();
  await runtime.awaitThreadScopedSettingsWrite("draft");
  const saved = threadRows.rows.get("draft");
  assert.deepEqual(saved?.mcpChatServerIds, ["telegram"]);
  assert.equal(saved?.mcpEnabledForChat, true);
});

test("apps picked in an unsent draft start the next new chat", async (t) => {
  const runtime = await boot(t);
  const state = () => runtime.useChatRuntimeStore.getState();
  state().selectMcpServers(["telegram"]);
  state().setActiveThreadId("existing");
  state().applyThreadScopedSettings("existing", { mcpEnabledForChat: false });
  openNewChat(runtime);
  assert.deepEqual(apps(runtime), [true, ["telegram"]]);
});

test("replacing a draft keeps its apps as the default, no longer as a pick", async (t) => {
  const runtime = await boot(t);
  const state = () => runtime.useChatRuntimeStore.getState();
  state().includeMcpServer("telegram");
  const picked = state().mcpChatServerIds;
  state().resetDraftChatSettings();
  assert.deepEqual(apps(runtime), [true, ["telegram"]]);
  assert.notEqual(state().mcpChatServerIds, picked);
});

test("a draft app selection survives the initial settings response and becomes the default", async (t) => {
  storage.clear();
  storage.set("unsloth_chat_settings_imported_to_studio_db", "true");
  settingsHttp.settings = { mcpEnabledForChat: false, deepResearchEnabled: true, rememberParamsPerModel: false };
  settingsHttp.hold();
  const runtime = await import(`${runtimeUrl}?draft-before-hydration`) as RuntimeModule;
  t.after(() => runtime.flushPendingChatSettings());
  const state = () => runtime.useChatRuntimeStore.getState();
  runtime.useChatRuntimeStore.setState({ supportsTools: true });
  const hydration = state().hydratePersistedSettings();
  state().includeMcpServer("telegram");
  settingsHttp.release?.();
  settingsHttp.gate = null;
  await hydration;
  assert.equal(state().mcpEnabledForChat, true);
  assert.deepEqual(state().mcpChatServerIds, ["telegram"]);
  assert.equal(state().deepResearchEnabled, false);
  state().resetDraftChatSettings();
  assert.equal(state().deepResearchEnabled, false);
  assert.deepEqual(apps(runtime), [true, ["telegram"]]);
  await runtime.flushPendingChatSettings();
  assert.deepEqual(settingsHttp.puts.at(-1)?.mcpChatServerIds, ["telegram"]);
});

test("finishing a model load keeps the draft selection over remembered pills", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  const state = store.getState;
  const remembered = JSON.stringify({ model: { mcpEnabledForChat: false, deepResearchEnabled: true } });
  storage.set("unsloth_chat_pills_by_model", remembered);
  store.setState({ params: { ...state().params, checkpoint: "model" }, modelLoading: true });
  state().includeMcpServer("docs");
  store.setState({ modelLoading: false });
  assert.equal(state().mcpEnabledForChat, true);
  assert.equal(state().deepResearchEnabled, false);
  assert.deepEqual(JSON.parse(storage.get("unsloth_chat_pills_by_model") ?? ""), {
    model: { mcpEnabledForChat: true, deepResearchEnabled: false },
  });
});

test("pending app selection follows a first send but never a different chat or draft", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  const state = store.getState;
  const draft = state().mcpChatEpoch;
  state().setActiveThreadId("first", { draftMaterialized: true });
  state().applyThreadScopedSettings("first", null);
  assert.equal(state().mcpChatEpoch, draft);
  state().includeMcpServer("docs");
  assert.deepEqual(state().mcpChatServerIds, ["docs"]);
  state().setActiveThreadId("second");
  assert.notEqual(state().mcpChatEpoch, draft);
  state().setActiveThreadId(null);
  const next = state().mcpChatEpoch;
  state().resetDraftChatSettings();
  assert.notEqual(state().mcpChatEpoch, next);
});

test("later Research and MCP edits supersede pending app restores", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  const { loadWithStubs } = await import("./helpers/module-stubs.ts");
  const { setMcpEnabledForChat } = loadWithStubs<typeof import("../src/features/chat/mcp-chat-selection.ts")>(
    new URL("../src/features/chat/mcp-chat-selection.ts", import.meta.url),
    {
      sonner: { toast: { error: assert.fail } },
      "./stores/chat-runtime-store": { useChatRuntimeStore: store },
      "./api/chat-api": {},
      "./api/chat-adapter": { resolveProjectId: async () => null, mcpServerScope: () => ({}) },
      "./api/mcp-servers-api": { listMcpServers: async () => [{ id: "docs", is_enabled: true }] },
    },
  );
  store.getState().selectMcpServers([]);
  const pending = setMcpEnabledForChat(true);
  store.getState().setDeepResearchEnabled(true);
  assert.equal(await pending, false);
  assert.equal(store.getState().deepResearchEnabled, true);
  assert.deepEqual(store.getState().mcpChatServerIds, []);

  const another = setMcpEnabledForChat(true);
  store.getState().setMcpEnabledForChat(false);
  assert.equal(await another, false);
  assert.equal(store.getState().mcpEnabledForChat, false);
});

test("an app edit while pairing an existing chat outlives the older saved default", async (t) => {
  storage.clear();
  storage.set("unsloth_chat_settings_imported_to_studio_db", "true");
  settingsHttp.settings = { mcpEnabledForChat: false, rememberParamsPerModel: false };
  settingsHttp.hold();
  const runtime = await import(`${runtimeUrl}?scenario=pair-apps`) as RuntimeModule;
  t.after(() => runtime.flushPendingChatSettings());
  const store = runtime.useChatRuntimeStore;
  const state = store.getState;
  store.setState({ supportsTools: true, mcpEnabledForChat: true });
  const hydration = state().hydratePersistedSettings();
  state().setActiveThreadId("paired");
  runtime.beginThreadScopedPairing("paired");
  state().selectMcpServers(["docs"]);
  settingsHttp.release?.();
  settingsHttp.gate = null;
  await hydration;
  state().applyThreadScopedSettings("paired", { mcpEnabledForChat: true });
  assert.equal(state().mcpEnabledForChat, true);
  assert.deepEqual(state().mcpChatServerIds, ["docs"]);
  openNewChat(runtime);
  assert.deepEqual(apps(runtime), [true, ["docs"]]);
});

test("app selection fits the inference limit and never drops an earlier app for a later one", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  const ids = Array.from({ length: 65 }, (_, i) => String(i));
  store.getState().selectMcpServers(ids);
  assert.deepEqual(store.getState().mcpChatServerIds, ids.slice(0, 64));
  assert.equal(store.getState().includeMcpServer("extra"), false);
  assert.deepEqual(store.getState().mcpChatServerIds, ids.slice(0, 64));
});

test("leaving an incognito chat without stored settings restores the app default", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  const state = store.getState;
  state().setIncognito(true);
  state().selectMcpServers(["docs"]);
  state().setActiveThreadId("temporary", { draftMaterialized: true });
  assert.equal(state().mcpEnabledForChat, true);
  state().setActiveThreadId(null);
  state().applyThreadScopedSettings(null, null);
  assert.equal(state().mcpEnabledForChat, false);
  assert.equal(state().mcpChatServerIds, undefined);
});

async function chatSelection(
  store: RuntimeModule["useChatRuntimeStore"],
  limits: { project?: string[]; assistant?: string[]; onProjectRead?: () => void; off?: string[] } = {},
) {
  const { loadWithStubs } = await import("./helpers/module-stubs.ts");
  return loadWithStubs<typeof import("../src/features/chat/mcp-chat-selection.ts")>(
    new URL("../src/features/chat/mcp-chat-selection.ts", import.meta.url),
    {
      sonner: { toast: { error: assert.fail } },
      "./stores/chat-runtime-store": { useChatRuntimeStore: store },
      "./api/chat-api": {
        getChatProject: async () => {
          limits.onProjectRead?.();
          return { mcpServerIds: limits.project };
        },
      },
      "./api/chat-adapter": {
        resolveProjectId: async () => (limits.project ? "project" : null),
        mcpServerScope: () => (limits.assistant ? { mcp_server_ids: limits.assistant } : {}),
      },
      "./api/mcp-servers-api": {
        listMcpServers: async () =>
          ["notion", "fs", "weather", "elsewhere"].map((id) => ({ id, is_enabled: !limits.off?.includes(id) })),
      },
    },
  );
}

test("a server switched on from a chat joins the apps that chat already picked", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  const { addMcpServersToChat } = await chatSelection(store);
  store.getState().selectMcpServers(["notion"]);
  await addMcpServersToChat(["fs"], store.getState().mcpChatEpoch);
  assert.deepEqual(store.getState().mcpChatServerIds, ["notion", "fs"]);
  await addMcpServersToChat(["fs", "weather"], store.getState().mcpChatEpoch);
  assert.deepEqual(store.getState().mcpChatServerIds, ["notion", "fs", "weather"]);
});

test("a chat that uses every enabled server keeps doing so when one is switched on", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  const { addMcpServersToChat } = await chatSelection(store);
  store.getState().setMcpEnabledForChat(true);
  await addMcpServersToChat(["fs"], store.getState().mcpChatEpoch);
  assert.equal(store.getState().mcpChatServerIds, undefined);
  assert.equal(store.getState().mcpEnabledForChat, true);
});

test("a server switched on from a chat never widens its project or assistant apps", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  const limited = await chatSelection(store, { project: ["notion", "fs", "weather"], assistant: ["notion", "fs"] });
  store.getState().selectMcpServers(["notion"]);
  await limited.addMcpServersToChat(["elsewhere", "weather", "fs"], store.getState().mcpChatEpoch);
  assert.deepEqual(store.getState().mcpChatServerIds, ["notion", "fs"]);
});

test("a server switched on elsewhere or for a chat since left is not added", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  const state = store.getState;
  state().selectMcpServers(["notion"]);
  const plain = await chatSelection(store);
  await plain.addMcpServersToChat(["fs"], null);
  await plain.addMcpServersToChat(["fs"], state().mcpChatEpoch - 1);
  assert.deepEqual(state().mcpChatServerIds, ["notion"]);
  const leaving = await chatSelection(store, {
    project: ["notion", "fs"],
    onProjectRead: () => state().setMcpEnabledForChat(false),
  });
  await leaving.addMcpServersToChat(["fs"], state().mcpChatEpoch);
  assert.deepEqual(state().mcpChatServerIds, ["notion"]);
});

test("a server switched off again while the chat's project loads is not added", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  const off: string[] = [];
  const { addMcpServersToChat } = await chatSelection(store, {
    project: ["notion", "fs"],
    off,
    onProjectRead: () => void off.push("fs"),
  });
  await addMcpServersToChat(["fs"], store.getState().mcpChatEpoch);
  assert.equal(store.getState().mcpEnabledForChat, false);
  assert.equal(store.getState().mcpChatServerIds, undefined);
  await addMcpServersToChat(["notion", "fs"], store.getState().mcpChatEpoch);
  assert.deepEqual(store.getState().mcpChatServerIds, ["notion"]);
});

test("an app unchecked while the chat's project loads stays unchecked", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  for (const left of [["notion"], []]) {
    store.getState().selectMcpServers([...left, "fs"]);
    const { addMcpServersToChat } = await chatSelection(store, { project: ["notion", "fs"] });
    const adding = addMcpServersToChat(["fs"], store.getState().mcpChatEpoch);
    store.getState().selectMcpServers(left);
    await adding;
    assert.deepEqual(store.getState().mcpChatServerIds, left);
    assert.equal(store.getState().mcpEnabledForChat, left.length > 0);
  }
});

test("a server switched on from a full chat leaves its apps as they were", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  const { addMcpServersToChat } = await chatSelection(store);
  const ids = Array.from({ length: 64 }, (_, i) => String(i));
  store.getState().selectMcpServers(ids);
  await addMcpServersToChat(["fs", "weather"], store.getState().mcpChatEpoch);
  assert.deepEqual(store.getState().mcpChatServerIds, ids);
});

async function projectApps(
  t: TestContext,
  store: RuntimeModule["useChatRuntimeStore"],
  projects: Record<string, string[] | null>,
) {
  const { loadWithStubs } = await import("./helpers/module-stubs.ts");
  const gate = { hold: undefined as Promise<void> | undefined };
  const { settleProjectApps, watchProjectApps } = loadWithStubs<typeof import("../src/features/chat/api/project-apps.ts")>(
    new URL("../src/features/chat/api/project-apps.ts", import.meta.url),
    {
      "../stores/chat-runtime-store": { useChatRuntimeStore: store },
      "./chat-api": {
        CHAT_PROJECTS_UPDATED_EVENT: "projects",
        getChatProject: async (id: string) => {
          const mcpServerIds = structuredClone(projects[id]);
          await gate.hold;
          return { mcpServerIds };
        },
      },
    },
  );
  t.after(watchProjectApps());
  return { gate, settle: settleProjectApps };
}

const chatApps = ({ getState }: RuntimeModule["useChatRuntimeStore"]) => [
  getState().mcpEnabledForChat,
  getState().mcpChatServerIds,
];

test("a new chat starts with its project's own apps, and other chats keep MCP off", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  const { settle } = await projectApps(t, store, { tickets: ["freescout"], code: ["github", "docs"], none: [], plain: null });
  const open = async (id: string | null) => {
    store.getState().setActiveProjectId(id);
    store.getState().resetDraftChatSettings();
    await settle();
    return chatApps(store);
  };
  assert.deepEqual(await open("tickets"), [true, ["freescout"]]);
  assert.deepEqual(await open("code"), [true, ["github", "docs"]]);
  assert.deepEqual(await open("code"), [true, ["github", "docs"]]);
  assert.deepEqual(await open("none"), [false, []]);
  assert.deepEqual(await open("plain"), [false, undefined]);
  assert.deepEqual(await open("tickets"), [true, ["freescout"]]);
  assert.deepEqual(await open(null), [false, undefined]);
});

test("apps changed in a chat of such a project are not the default elsewhere", async (t) => {
  const runtime = await boot(t);
  const { useChatRuntimeStore: store } = runtime;
  const { settle } = await projectApps(t, store, { code: ["github", "docs"] });
  const state = store.getState;
  state().selectMcpServers(["mail"]);
  state().setActiveProjectId("code");
  state().resetDraftChatSettings();
  await settle();
  state().setActiveThreadId("first", { draftMaterialized: true });
  state().applyThreadScopedSettings("first", null);
  assert.deepEqual(chatApps(store), [true, ["github", "docs"]]);
  state().selectMcpServers(["docs"]);
  state().setMcpEnabledForChat(false);
  await runtime.awaitThreadScopedSettingsWrite("first");
  state().setActiveThreadId(null);
  state().applyThreadScopedSettings(null, null);
  assert.deepEqual(chatApps(store), [true, ["github", "docs"]]);
  state().setActiveProjectId(null);
  state().resetDraftChatSettings();
  assert.deepEqual(chatApps(store), [true, ["mail"]]);
  await runtime.flushPendingChatSettings();
  assert.deepEqual(settingsHttp.puts.at(-1)?.mcpChatServerIds, ["mail"]);
});

test("a message sent before the project is read still gets its apps, a saved chat does not", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  const { gate, settle } = await projectApps(t, store, { code: ["github"] });
  const state = store.getState;
  let release = () => {};
  gate.hold = new Promise((resolve) => (release = resolve));
  state().setActiveProjectId("code");
  state().setActiveThreadId("quick", { draftMaterialized: true });
  state().applyThreadScopedSettings("quick", null);
  release();
  await settle();
  assert.deepEqual(chatApps(store), [true, ["github"]]);
  state().setActiveProjectId(null);
  state().setActiveThreadId("saved");
  state().applyThreadScopedSettings("saved", { mcpEnabledForChat: false });
  state().setActiveProjectId("code");
  await settle();
  assert.deepEqual(chatApps(store), [false, undefined]);
});

test("a draft follows an edit of its project's apps until apps are picked in it", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  const state = store.getState;
  state().setActiveProjectId("code");
  const edit = (ids: string[] | null) => state().setProjectMcpServers("code", ids, state().mcpChatEpoch);
  edit(["github"]);
  edit(["github", "docs"]);
  assert.deepEqual(chatApps(store), [true, ["github", "docs"]]);
  edit(null);
  assert.deepEqual(chatApps(store), [false, undefined]);
  edit(["github", "docs"]);
  state().selectMcpServers(["docs"]);
  edit(["github", "docs", "mail"]);
  assert.deepEqual(chatApps(store), [true, ["docs"]]);
});

test("MCP turned off in a project's new chat stays off when the project is read again", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  const { settle } = await projectApps(t, store, { code: ["github"] });
  store.getState().setActiveProjectId("code");
  await settle();
  store.getState().setMcpEnabledForChat(false);
  await settle();
  assert.deepEqual(chatApps(store), [false, ["github"]]);
});

test("MCP or Research set while the project is still being read is kept", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  const { gate, settle } = await projectApps(t, store, { code: ["github"], plain: null });
  const state = store.getState;
  const during = async (edit: () => void) => {
    state().setActiveProjectId(null);
    state().resetDraftChatSettings();
    state().setMcpEnabledForChat(true);
    let release = () => {};
    gate.hold = new Promise((resolve) => (release = resolve));
    state().setActiveProjectId("code");
    state().resetDraftChatSettings();
    edit();
    release();
    await settle();
  };
  await during(() => state().setMcpEnabledForChat(false));
  assert.equal(state().mcpEnabledForChat, false);
  state().resetDraftChatSettings();
  assert.deepEqual(chatApps(store), [true, ["github"]]);
  await during(() => state().setDeepResearchEnabled(true));
  assert.equal(state().deepResearchEnabled, true);
  assert.equal(state().mcpEnabledForChat, false);
  await during(() => {});
  assert.deepEqual(chatApps(store), [true, ["github"]]);
});

test("MCP set while the project is being read becomes the default only if the project has no apps of its own", async (t) => {
  const { useChatRuntimeStore: store, flushPendingChatSettings } = await boot(t);
  const { gate, settle } = await projectApps(t, store, { code: ["github"], plain: null });
  const state = store.getState;
  for (const [project, on] of [["code", true], ["plain", false]] as const) {
    state().setMcpEnabledForChat(true);
    let release = () => {};
    gate.hold = new Promise((resolve) => (release = resolve));
    state().setActiveProjectId(project);
    state().resetDraftChatSettings();
    state().setMcpEnabledForChat(false);
    release();
    await settle();
    state().setActiveProjectId(null);
    state().resetDraftChatSettings();
    await flushPendingChatSettings();
    assert.equal(state().mcpEnabledForChat, on, project);
    assert.equal(storage.get("unsloth_chat_mcp_enabled"), String(on), project);
  }
});

test("Research turned on after MCP while the project is being read stays the default", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  const { gate, settle } = await projectApps(t, store, { plain: null });
  const state = store.getState;
  const saved = () => ["mcp", "deep_research"].map((key) => storage.get(`unsloth_chat_${key}_enabled`));
  for (const research of [true, false]) {
    let release = () => {};
    gate.hold = new Promise((resolve) => (release = resolve));
    state().setActiveProjectId("plain");
    state().resetDraftChatSettings();
    if (!research) state().setDeepResearchEnabled(true);
    state().setMcpEnabledForChat(true);
    if (research) state().setDeepResearchEnabled(true);
    release();
    await settle();
    assert.deepEqual(saved(), ["true", String(research)]);
    state().setActiveProjectId(null);
    state().resetDraftChatSettings();
    state().setMcpEnabledForChat(false);
  }
});

test("MCP set while the project is being read is remembered for the model it was set on", async (t) => {
  const { useChatRuntimeStore: store } = await boot(t);
  const { gate, settle } = await projectApps(t, store, { plain: null });
  const state = store.getState;
  const use = (checkpoint: string) => store.setState({ params: { ...state().params, checkpoint } });
  let release = () => {};
  gate.hold = new Promise((resolve) => (release = resolve));
  use("org/a");
  state().setActiveProjectId("plain");
  state().setMcpEnabledForChat(true);
  use("org/b");
  release();
  await settle();
  const pills = JSON.parse(storage.get("unsloth_chat_pills_by_model") ?? "{}");
  assert.equal(pills["org/a"]?.mcpEnabledForChat, true);
  assert.equal(pills["org/b"], undefined);
});
