// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register, stripTypeScriptTypes } from "node:module";
import test from "node:test";

import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

const browser = installLocalStorageFake();
browser.store.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./thread-sampling-resolver.mjs", import.meta.url);
const { settingsHttp } = await import("./helpers/store-stubs/settings-http.ts");
const { threadRows } = await import("./helpers/store-stubs/chat-history-storage.ts");
const { createChatModelSelectionPersistence } = await import("../src/features/chat/utils/chat-model-selection-persistence.ts");
const STORE = new URL("../src/features/chat/stores/chat-runtime-store.ts", import.meta.url).href;

const PRIVATE = "private words";
const settle = () => new Promise((resolve) => setTimeout(resolve, 900));

async function open(scenario: string) {
  settingsHttp.settings = {
    rememberParamsPerModel: false,
    permissionMode: "auto",
    inferenceParams: { systemPrompt: "house rules", temperature: 0.6 },
  };
  settingsHttp.puts.length = 0;
  threadRows.reset();
  const mod = await import(`${STORE}?scenario=${scenario}`);
  const state = () => mod.useChatRuntimeStore.getState();
  await state().hydratePersistedSettings();
  settingsHttp.puts.length = 0;
  state().setIncognito(true);
  await settle();
  settingsHttp.puts.length = 0;
  const edit = () => {
    state().setParams({ ...state().params, systemPrompt: PRIVATE, temperature: 0.2 });
    state().setPermissionMode("ask");
    state().setReasoningEnabled(false);
  };
  const shown = () => [
    state().params.systemPrompt, state().params.temperature, state().permissionMode, state().reasoningEnabled,
  ];
  const send = (id: string) => {
    state().setActiveThreadId(id, { draftMaterialized: true, fromDraft: true });
    state().applyThreadScopedSettings(null, null);
    state().applyThreadScopedSettings(id, mod.takeTemporaryChatSettings?.(id) ?? null, { temporary: true });
  };
  const newChat = () => {
    state().setActiveThreadId(null);
    state().setIncognito(false);
    mod.forgetUnsentTemporaryChat?.();
    state().applyThreadScopedSettings(null, null);
  };
  return { mod, state, edit, shown, send, newChat };
}

const DEFAULTS = ["house rules", 0.6, "auto", true];
const OWN = [PRIVATE, 0.2, "ask", false];
const sent = () => JSON.stringify([settingsHttp.puts, threadRows.writes, [...browser.store]]);

test("settings changed before a temporary chat's first message stay in that chat", async () => {
  const chat = await open("temporary-before-first-message");
  chat.edit();
  await settle();
  assert.deepEqual(chat.shown(), OWN);
  assert.ok(!sent().includes(PRIVATE), "the defaults received a temporary chat's prompt");
  chat.send("t1");
  assert.deepEqual(chat.shown(), OWN);
  chat.newChat();
  await settle();
  assert.deepEqual(chat.shown(), DEFAULTS);
  assert.ok(!sent().includes(PRIVATE));
});

test("settings changed after a temporary chat's first message stay in that chat", async () => {
  const chat = await open("temporary-after-first-message");
  chat.send("t2");
  chat.edit();
  browser.fireWindowEvent("pagehide", {});
  await settle();
  assert.deepEqual(chat.shown(), OWN);
  chat.newChat();
  assert.deepEqual(chat.shown(), DEFAULTS);
  assert.ok(!sent().includes(PRIVATE), "a temporary chat's prompt left the page");
});

test("turning temporary chat off drops what was set for it", async () => {
  const chat = await open("temporary-turned-off");
  chat.edit();
  chat.newChat();
  await settle();
  assert.deepEqual(chat.shown(), DEFAULTS);
});

test("a new default permission level outlives an unsent temporary chat", async () => {
  const chat = await open("temporary-new-default");
  chat.state().setDefaultPermissionMode("ask");
  chat.newChat();
  assert.equal(chat.state().permissionMode, "ask");
});

test("a saved temporary chat takes its settings along, and later edits reach its row", async () => {
  const chat = await open("temporary-saved");
  chat.edit();
  chat.send("t3");
  chat.mod.saveTemporaryChatSettings("t3");
  chat.state().setParams({ ...chat.state().params, temperature: 0.9 });
  await settle();
  const row = threadRows.rows.get("t3");
  assert.deepEqual([row?.systemPrompt, row?.temperature, row?.permissionMode], [PRIVATE, 0.9, "ask"]);
  chat.newChat();
  assert.deepEqual(chat.shown(), DEFAULTS);
});

test("a character's own settings win over what was set for an unsent temporary chat", async () => {
  const chat = await open("temporary-character");
  chat.edit();
  chat.state().applyThreadScopedSettings(null, null);
  assert.deepEqual(chat.mod.takeTemporaryChatSettings("t4", { temperature: 1.1 }), { temperature: 1.1 });
  assert.equal(chat.mod.takeTemporaryChatSettings("t5"), undefined);
});

const editTemperature = (chat: Awaited<ReturnType<typeof open>>, temperature: number) => {
  chat.state().setParams({ ...chat.state().params, temperature });
  chat.state().setActivePresetSource("modified", "temperature");
};

test("a discarded temporary draft does not mark the next one's temperature as edited", async () => {
  const chat = await open("temporary-discarded-edit");
  editTemperature(chat, 0.2);
  assert.ok(chat.mod.chatSamplingKeys({ temperature: 0.2 }).includes("temperature"));
  chat.newChat();
  chat.state().setActivePresetSource("builtin-default");
  chat.state().setIncognito(true);
  chat.state().setParams({ ...chat.state().params, systemPrompt: PRIVATE });
  assert.ok(chat.mod.ownsUnsentTemporaryChat());
  assert.deepEqual(chat.mod.chatSamplingKeys({ temperature: 0.6 }), []);

  editTemperature(chat, 0.3);
  const reloaded = await open("temporary-discarded-edit-reloaded");
  reloaded.state().setActivePresetSource("builtin-default");
  reloaded.state().setParams({ ...reloaded.state().params, systemPrompt: PRIVATE });
  assert.deepEqual(reloaded.mod.chatSamplingKeys({ temperature: 0.6 }), []);
});

test("a temperature edited before the first message stays marked once sent, saved and reopened", async () => {
  const chat = await open("temporary-edit-moves");
  editTemperature(chat, 0.2);
  chat.send("t6");
  const marked = () => chat.mod.chatSamplingKeys({ temperature: 0.2 }).includes("temperature");
  assert.ok(marked());
  chat.mod.saveTemporaryChatSettings("t6");
  await settle();
  chat.newChat();
  chat.state().setActiveThreadId("t6");
  chat.state().applyThreadScopedSettings("t6", threadRows.rows.get("t6"));
  assert.ok(marked());
});

const RESEARCH_KEY = "unsloth_chat_deep_research_enabled";

async function launchTemporary(scenario: string, saved: Record<string, unknown>) {
  settingsHttp.settings = saved;
  settingsHttp.puts.length = 0;
  threadRows.reset();
  browser.store.set(RESEARCH_KEY, String(saved.deepResearchEnabled));
  const mod = await import(`${STORE}?scenario=${scenario}`);
  mod.useChatRuntimeStore.getState().setIncognito(true);
  return { mod, state: () => mod.useChatRuntimeStore.getState() };
}

test("launching into a temporary chat saves nothing, before or after the settings load", async () => {
  const { state } = await launchTemporary("temporary-launch", { deepResearchEnabled: true });
  browser.fireWindowEvent("pagehide", {});
  await settle();
  assert.deepEqual(settingsHttp.puts, [], "a save went out before the server was read");
  await state().hydratePersistedSettings();
  await settle();
  assert.deepEqual(settingsHttp.puts.filter((put) => "deepResearchEnabled" in put), []);
  assert.equal(state().deepResearchEnabled, false, "Research came on in a temporary chat");
  assert.equal(browser.store.get(RESEARCH_KEY), "true");
});

test("Deep Research goes back to its saved choice once the chat is no longer temporary", async () => {
  for (const saved of [true, false]) {
    const { state } = await launchTemporary(`temporary-research-${saved}`, { deepResearchEnabled: saved });
    await state().hydratePersistedSettings();
    state().setIncognito(false);
    assert.equal(state().deepResearchEnabled, saved);
  }
  const { state } = await launchTemporary("temporary-research-full", { deepResearchEnabled: true });
  await state().hydratePersistedSettings();
  state().setPermissionMode("full");
  state().setIncognito(false);
  assert.equal(state().deepResearchEnabled, false, "not on under Full access");
  state().setPermissionMode("auto");
});

test("Deep Research stays off after a temporary chat while Create image is on", async () => {
  const { useCreateImageStore } = await import("../src/features/chat/stores/create-image-store.ts");
  try {
    for (const edited of [false, true]) {
      const { mod, state } = await launchTemporary(`temporary-research-image-${edited}`, { deepResearchEnabled: true });
      await state().hydratePersistedSettings();
      useCreateImageStore.getState().setEnabled(true);
      if (edited) state().setParams({ ...state().params, systemPrompt: PRIVATE });
      assert.equal(mod.ownsUnsentTemporaryChat(), edited);
      state().setIncognito(false);
      mod.forgetUnsentTemporaryChat();
      state().applyThreadScopedSettings(null, null);
      assert.equal(state().deepResearchEnabled, false);
      assert.equal(useCreateImageStore.getState().enabled, true);
      assert.equal(browser.store.get(RESEARCH_KEY), "true");
    }
  } finally {
    useCreateImageStore.getState().setEnabled(false);
  }
});

test("loading a model does not turn Deep Research on over Create image", async () => {
  const { useCreateImageStore } = await import("../src/features/chat/stores/create-image-store.ts");
  const PILLS = "unsloth_chat_pills_by_model";
  assert.match(readSrc("features/chat/stores/chat-runtime-store.ts"), new RegExp(`MODEL_PILLS_KEY\\s*=\\s*"${PILLS}"`));
  try {
    const { mod, state } = await launchTemporary("research-load-image", { deepResearchEnabled: true });
    await state().hydratePersistedSettings();
    useCreateImageStore.getState().setEnabled(true);
    state().setIncognito(false);
    state().applyThreadScopedSettings(null, null);
    assert.equal(mod.resolveToolsEnabledOnLoad(true).deepResearchEnabled, false);
    assert.equal(browser.store.get(RESEARCH_KEY), "true", "the saved choice is kept");

    // The pills a model remembers are a default too.
    state().setParams({ ...state().params, checkpoint: "org/remembers" });
    browser.store.set(PILLS, JSON.stringify({ "org/remembers": { deepResearchEnabled: true } }));
    assert.equal(mod.resolveToolsEnabledOnLoad(true).deepResearchEnabled, false);
    state().applyThreadScopedSettings(null, null);
    assert.equal(state().deepResearchEnabled, false);

    // A chat that has Research as its own keeps it.
    state().setActiveThreadId("own-research");
    state().applyThreadScopedSettings("own-research", { deepResearchEnabled: true });
    assert.equal(mod.resolveToolsEnabledOnLoad(true).deepResearchEnabled, true);

    state().setActiveThreadId(null);
    state().applyThreadScopedSettings(null, null);
    useCreateImageStore.getState().setEnabled(false);
    assert.equal(mod.resolveToolsEnabledOnLoad(true).deepResearchEnabled, true);
  } finally {
    useCreateImageStore.getState().setEnabled(false);
    browser.store.delete(PILLS);
  }
});

test("no way back to the defaults turns Deep Research on over Create image", async () => {
  const { useCreateImageStore } = await import("../src/features/chat/stores/create-image-store.ts");
  try {
    // The settings answer after the chat has stopped being temporary.
    const late = await launchTemporary("research-late-settings", { deepResearchEnabled: true });
    useCreateImageStore.getState().setEnabled(true);
    late.state().setIncognito(false);
    await late.state().hydratePersistedSettings();
    assert.equal(late.state().deepResearchEnabled, false, "settings load");
    late.state().clearCheckpoint();
    assert.equal(late.state().deepResearchEnabled, false, "unload");
    assert.equal(browser.store.get(RESEARCH_KEY), "true", "the saved choice is kept");

    // A page opened again with both saved.
    const again = await import(`${STORE}?scenario=research-image-reload`);
    assert.equal(again.useChatRuntimeStore.getState().deepResearchEnabled, false, "first paint");
  } finally {
    useCreateImageStore.getState().setEnabled(false);
  }
  const plain = await import(`${STORE}?scenario=research-plain-reload`);
  assert.equal(plain.useChatRuntimeStore.getState().deepResearchEnabled, true);
});

test("a saved temporary chat keeps Deep Research off when the default has it on", async () => {
  const { mod, state } = await launchTemporary("temporary-research-saved", { deepResearchEnabled: true });
  await state().hydratePersistedSettings();
  state().setActiveThreadId("t7", { draftMaterialized: true, fromDraft: true });
  state().applyThreadScopedSettings("t7", null, { temporary: true });
  assert.equal(mod.temporaryChatSettingsForRow("t7")?.deepResearchEnabled, false);
  mod.saveTemporaryChatSettings("t7");
  state().setIncognito(false);
  await settle();
  assert.equal(state().deepResearchEnabled, false);
  assert.equal(threadRows.rows.get("t7")?.deepResearchEnabled, false);
  state().setActiveThreadId(null);
  state().applyThreadScopedSettings(null, null);
  assert.equal(state().deepResearchEnabled, true, "new chats lost the default");
});

const provider = readSrc("features/chat/runtime-provider.tsx");
const persistSource = stripTypeScriptTypes(
  provider
    .slice(
      provider.indexOf("export async function persistTemporaryThread("),
      provider.indexOf("function createStudioDbAdapter("),
    )
    .replace("export ", ""),
);

function persistWith(mod: Record<string, unknown>, ensureThreadRecord: (record: Record<string, unknown>) => Promise<void>) {
  const events: string[] = [];
  const persistChatModelSelection = createChatModelSelectionPersistence(async () => undefined, async () => undefined);
  const temporaryThreadCreation = new Map<string, Record<string, unknown>>();
  const scope = {
    ensureThreadRecord,
    unmarkThreadIncognito: () => events.push("saved"),
    markThreadIncognito: () => events.push("temporary"),
    temporaryThreadCreation,
    persistChatModelSelection,
    keepTemporaryChat: () => {},
    temporaryCharacterChatRecord: () => null,
    threadScopedSettingsSnapshot: mod.threadScopedSettingsSnapshot,
    temporaryChatSettingsForRow: mod.temporaryChatSettingsForRow,
    saveTemporaryChatSettings: mod.saveTemporaryChatSettings,
    getAuthSessionEpoch: () => 0,
    parentsFirst: (items: unknown[]) => items,
    syncStoredChatMessages: async () => events.push("messages"),
    savedAttachmentOriginals: () => new Map(),
  };
  const persist = new Function(...Object.keys(scope), `${persistSource}\nreturn persistTemporaryThread;`)(
    ...Object.values(scope),
  ) as (args: object) => Promise<unknown>;
  const save = (threadId: string) => persist({ threadId, modelType: "base", messages: [] });
  return { events, save, persistChatModelSelection, temporaryThreadCreation };
}

test("a temporary chat is created with its settings, and stays temporary to retry when that fails", async () => {
  const chat = await open("temporary-save-fails");
  chat.edit();
  chat.send("t7");
  chat.state().setChatAutoCompactPercent(55);
  const records: Record<string, unknown>[] = [];
  let down = true;
  const { events, save } = persistWith(chat.mod, async (record) => {
    if (down) throw new Error("offline");
    records.push(record);
  });
  await assert.rejects(save("t7"), /offline/);
  assert.deepEqual(events, ["saved", "temporary"]);
  down = false;
  threadRows.failNext = true;
  await save("t7");
  await settle();
  const settings = records[0]?.settings as Record<string, unknown> | undefined;
  assert.deepEqual(
    [settings?.systemPrompt, settings?.temperature, settings?.permissionMode, settings?.reasoningEnabled,
      settings?.autoCompactPercent],
    [...OWN, 55],
  );
});

test("a saved temporary chat belongs to the model it last used, not to the one it started on", async () => {
  const cloud = "external::openai::gpt-6-luna";
  const chat = await open("temporary-save-model");
  chat.send("t8");
  const records: Record<string, unknown>[] = [];
  const { save, persistChatModelSelection, temporaryThreadCreation } = persistWith(chat.mod, async (record) => {
    records.push(record);
  });
  temporaryThreadCreation.set("t8", { modelId: cloud, modelGgufVariant: null, createdAt: 1 });
  await save("t8");
  temporaryThreadCreation.set("t8", { modelId: cloud, modelGgufVariant: null, createdAt: 1 });
  await persistChatModelSelection("t8", "unsloth/Qwen3-0.6B-GGUF", "Q4_K_M");
  await save("t8");
  assert.deepEqual(
    records.map((record) => [record.modelId, record.modelGgufVariant]),
    [[cloud, null], ["unsloth/Qwen3-0.6B-GGUF", "Q4_K_M"]],
  );
});

const switchFrom = provider.indexOf("function ThreadNewChatSwitch({");
const switchSource = stripTypeScriptTypes(provider.slice(switchFrom, provider.indexOf("\n}\n", switchFrom) + 2));

function newChatSwitch(
  store: unknown,
  activeNonce: string | null,
  nonceThread: { nonce: string; threadId: string } | null = null,
  ended: unknown[] = [],
  arrives = async () => {},
) {
  const threads = { isLoading: false, mainThreadId: "local" };
  const scope = {
    useAui: () => ({
      composer: () => ({ clearAttachments: async () => undefined }),
      threadListItem: () => ({ getState: () => ({}) }),
      threads: () => ({
        getState: () => threads,
        switchToNewThread: arrives,
        switchToThread: async () => undefined,
        __internal_getAssistantRuntime: () => ({
          threads: { getItemById: (remoteId: string) => ({ getState: () => ({ remoteId }) }) },
        }),
      }),
    }),
    useAuiState: (select: (state: object) => unknown) => select({ threads }),
    useChatRuntimeStore: store,
    useChatActive: () => true,
    useEffect: (effect: () => void) => effect(),
    requestTemporaryPromptQueueStop: () => {},
    endTemporaryChat: (id: unknown) => ended.push(id),
    isChatThreadDeleted: () => false,
    takeCarriedDraft: () => false,
    takeServerForNewChat: () => null,
    isCarriedDraftChat: () => false,
    isQueryDraftId: () => false,
    awaitsTemporaryCharacterChat: () => false,
    NEW_CHAT_DRAFT_ID: "__new__",
    composerDraftKey: String,
    keepDraftFiles: async () => {},
    openTemporaryCharacterChat: async () => {},
    refreshContextUsage: async () => {},
    MAX_PENDING_SAVED_THREAD_SWITCHES: 8,
  };
  const Switch = new Function(...Object.keys(scope), `${switchSource}\nreturn ThreadNewChatSwitch;`)(
    ...Object.values(scope),
  ) as (props: object) => null;
  const newThreadSwitchStateRef = {
    current: {
      activeNonce, hasSwitched: true, attempt: 1, draftAttempt: 1,
      pendingSavedThreadIds: [], nonceThread, landedAttempt: 1,
    },
  };
  return (nonce: string) => Switch({ nonce, paused: false, newThreadSwitchStateRef });
}

for (const from of ["n1", null]) {
  test(`New Chat from an edited temporary draft at ${from ? "/chat?new=" : "/chat"} starts the next one on the defaults`, async () => {
    const chat = await open(`temporary-new-chat-${from}`);
    const store = Object.assign(() => undefined, { getState: chat.state });
    const show = newChatSwitch(store, from);
    chat.edit();
    const { temporaryChatDraft, takeTemporaryChatDraft } = await import("../src/features/chat/utils/temporary-chat-draft.ts");
    const epoch = chat.state().draftEpoch;
    const first = temporaryChatDraft(epoch);
    if (from) {
      show(from);
      chat.state().setActiveThreadId(null);
      chat.state().setIncognito(true);
      show(from);
      await settle();
      assert.equal(temporaryChatDraft(chat.state().draftEpoch), first);
      assert.deepEqual(chat.shown(), OWN, "a re-render or a visit to another page is not a new draft");
    }
    chat.state().setActiveThreadId(null);
    chat.state().setIncognito(true);
    show("n2");
    const next = chat.state().draftEpoch;
    assert.deepEqual(takeTemporaryChatDraft(next), {});
    const second = temporaryChatDraft(next);
    assert.notEqual(second, first);
    assert.deepEqual(takeTemporaryChatDraft(epoch), {});
    assert.deepEqual(takeTemporaryChatDraft(next), { temporary_chat_draft: second });
    assert.deepEqual(chat.shown(), DEFAULTS);
    chat.send("t9");
    await settle();
    assert.deepEqual(chat.shown(), DEFAULTS);
    assert.ok(!sent().includes(PRIVATE));
  });
}

test("New Chat from a normal unsent chat keeps what was set, since that is now the default", async () => {
  const chat = await open("normal-new-chat");
  chat.newChat();
  const show = newChatSwitch(Object.assign(() => undefined, { getState: chat.state }), "n1");
  chat.edit();
  show("n2");
  assert.deepEqual(chat.shown(), OWN);
});

for (const name of ["ActiveThreadSync", "NonceThreadResumeRestore"]) {
  test(`${name} gives a temporary chat its settings back after a visit to another page`, async () => {
    const chat = await open(`temporary-visit-${name}`);
    chat.send("t10");
    chat.edit();
    const from = provider.indexOf(`function ${name}({`);
    const source = stripTypeScriptTypes(provider.slice(from, provider.indexOf("\n}\n", from) + 2));
    const runtime = { threads: { getItemById: () => ({ getState: () => ({ remoteId: "t10" }) }) } };
    const aui = { threads: () => ({ __internal_getAssistantRuntime: () => runtime }) };
    const ref = { current: true };
    let last: unknown[] = [];
    let chatActive = true;
    const scope = {
      useAui: () => aui,
      useAuiState: (select: (state: object) => unknown) => select({ threads: { mainThreadId: "t10" } }),
      useChatActive: () => chatActive,
      useChatRuntimeStore: Object.assign((select: (state: unknown) => unknown) => select(chat.state()), {
        getState: chat.state,
      }),
      useRef: () => ref,
      useEffect: (effect: () => void, deps: unknown[]) => {
        const changed = deps.some((dep, i) => dep !== last[i]);
        last = deps;
        if (changed) effect();
      },
      isChatThreadDeleted: () => false,
    };
    const Restore = new Function(...Object.keys(scope), `${source}\nreturn ${name};`)(
      ...Object.values(scope),
    ) as (props: { enabled: boolean }) => null;
    Restore({ enabled: true });
    chatActive = false;
    Restore({ enabled: true });
    chat.newChat();
    assert.notDeepEqual(chat.shown(), OWN);
    chatActive = true;
    Restore({ enabled: true });
    assert.equal(chat.state().activeThreadId, "t10");
    chat.state().applyThreadScopedSettings("t10", chat.mod.takeTemporaryChatSettings("t10"), { temporary: true });
    assert.deepEqual(chat.shown(), OWN);
  });
}

test("Back from another chat gives a temporary chat its settings back", async () => {
  const chat = await open("temporary-back-from-another-chat");
  const store = Object.assign(() => undefined, { getState: chat.state });
  chat.send("t11");
  chat.edit();
  chat.newChat();
  newChatSwitch(store, null, { nonce: "n1", threadId: "t11" })("n1");
  await settle();
  assert.equal(chat.state().activeThreadId, "t11");
  chat.state().applyThreadScopedSettings("t11", chat.mod.takeTemporaryChatSettings("t11"), { temporary: true });
  assert.deepEqual(chat.shown(), OWN);
});

test("a chat ends when another new chat replaces it, not while Back can still open it or the switch failed", async () => {
  const chat = await open("temporary-ends");
  const store = Object.assign(() => undefined, { getState: chat.state });
  const own = { nonce: "n1", threadId: "t12" };
  const ends = async (from: string | null, nonceThread: typeof own | null, to: string, arrives?: () => Promise<void>) => {
    const ended: unknown[] = [];
    newChatSwitch(store, from, nonceThread, ended, arrives)(to);
    assert.deepEqual(ended, []);
    await settle();
    return ended.filter(Boolean);
  };
  assert.deepEqual(await ends(null, own, "n1"), [], "Back");
  assert.deepEqual(await ends("n1", own, "n2"), ["t12", "local"]);
  assert.deepEqual(await ends(null, null, "n3"), ["local"]);
  assert.deepEqual(await ends("n1", { nonce: "n1", threadId: "local" }, "n2"), ["local"], "once");
  assert.deepEqual(await ends("n1", own, "n2", () => Promise.reject(new Error("offline"))), []);
});

test("opening a saved chat ends the temporary one, unless that failed or Back can still open it", async () => {
  const from = provider.indexOf("function ThreadAutoSwitch({");
  const source = stripTypeScriptTypes(provider.slice(from, provider.indexOf("\n}\n", from) + 2));
  const ends = async (nonceThread: object | null, arrives = async () => {}) => {
    const ended: unknown[] = [];
    const scope = {
      useAui: () => ({ threads: () => ({ switchToThread: arrives }) }),
      useAuiState: (select: (state: object) => unknown) =>
        select({ threads: { isLoading: false, mainThreadId: "t14" } }),
      useChatActive: () => false,
      useEffect: (effect: () => void) => effect(),
      requestTemporaryPromptQueueStop: () => {},
      endTemporaryChat: (id: unknown) => ended.push(id),
      useChatRuntimeStore: { getState: () => ({ setActiveThreadId: () => {} }) },
      MAX_PENDING_SAVED_THREAD_SWITCHES: 8,
    };
    const Switch = new Function(...Object.keys(scope), `${source}\nreturn ThreadAutoSwitch;`)(...Object.values(scope));
    Switch({
      threadId: "saved",
      paused: false,
      newThreadSwitchStateRef: { current: { attempt: 1, pendingSavedThreadIds: [], nonceThread } },
    });
    assert.deepEqual(ended, []);
    await new Promise((resolve) => setTimeout(resolve));
    return ended;
  };
  assert.deepEqual(await ends(null), ["t14"]);
  assert.deepEqual(await ends({ nonce: "n1", threadId: "t14" }), []);
  assert.deepEqual(await ends(null, () => Promise.reject(new Error("offline"))), []);
});
