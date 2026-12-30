// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import ts from "./helpers/typescript.mjs";

const { store: storage } = installLocalStorageFake();
storage.set("unsloth_chat_settings_imported_to_studio_db", "true");
register("./store-settings-resolver.mjs", import.meta.url);

const { chatModelLoadedTarget, chatModelSelectableId, resolveChatModelSwitchTarget, stepConnectedModelInLocalChat } = await import("../src/features/chat/components/chat-model-notice-switch.ts");
const { useChatRuntimeStore, withChatOwnedSettings } = await import("../src/features/chat/stores/chat-runtime-store.ts");

const LOCAL = "unsloth/Qwen3-0.6B-GGUF";
const CLOUD = "external::openai::gpt-6-luna";
const REMEMBERED = "unsloth_chat_last_external_checkpoint";
const page = readSrc("features/chat/chat-page.tsx");
const step = (checkpoint: string, onDevice: boolean, listed: boolean, left = "") =>
  stepConnectedModelInLocalChat({ checkpoint, left, onDevice, listed });

test("a chat held with a local model leaves the connected model another chat used", () => {
  assert.deepEqual(step(CLOUD, true, true), { checkpoint: "", left: CLOUD });
  assert.deepEqual(step(CLOUD, true, false), { checkpoint: "", left: CLOUD });
  assert.equal(step(LOCAL, true, true).checkpoint, LOCAL, "a local model may answer for another");
  assert.equal(step("", true, true).checkpoint, "");
});

test("a chat whose model is gone stays on the connected model, as a send without one could start a download", () => {
  assert.deepEqual(step(CLOUD, false, true), { checkpoint: CLOUD, left: "" });
});

test("while the models on this computer are not listed yet, the chat leaves and comes back only if its model is gone", () => {
  const waiting = step(CLOUD, false, false);
  assert.deepEqual(waiting, { checkpoint: "", left: CLOUD });
  assert.deepEqual(step(waiting.checkpoint, false, false, waiting.left), waiting, "a list that never comes changes nothing");
  assert.deepEqual(step(waiting.checkpoint, true, true, waiting.left), waiting);
  assert.deepEqual(step(waiting.checkpoint, false, true, waiting.left), { checkpoint: CLOUD, left: "" });
  assert.deepEqual(step(LOCAL, false, true), { checkpoint: LOCAL, left: "" }, "a load clears `left`, so its model stays");
});

test("leaving keeps the chat's own choices through resident model adoption", async () => {
  const { applyActiveModelStatusToStore } = await import("../src/features/chat/lib/apply-inference-status-to-store.ts");
  const store = () => useChatRuntimeStore.getState();
  store().setCheckpoint(CLOUD, null);
  useChatRuntimeStore.setState({ activeThreadId: "chat", chatOwnsModel: true });
  store().applyThreadScopedSettings("chat", { reasoningEnabled: false, toolsEnabled: true, codeToolsEnabled: false });
  const own = withChatOwnedSettings(store());
  store().clearCheckpoint({ persist: false, preserveChatRuns: true });
  assert.equal(store().reasoningEnabled, true, "clearing alone forgets the chat's Thinking");
  assert.deepEqual([own.reasoningEnabled, own.toolsEnabled, own.codeToolsEnabled], [false, true, false]);
  assert.equal(store().newChatModel.modelId, CLOUD);
  assert.equal(storage.get(REMEMBERED), CLOUD);
  useChatRuntimeStore.setState({ reasoningEnabled: own.reasoningEnabled });
  const resident = "unsloth/Qwen3-8B";
  store().setCheckpoint(resident, null);
  applyActiveModelStatusToStore(
    { active_model: resident, supports_reasoning: true, loaded: [resident], loading: [] } as never,
    { previousCheckpoint: "", adoptingExistingServerModel: true },
  );
  assert.equal(store().reasoningEnabled, false);
  assert.equal(withChatOwnedSettings(store()).reasoningEnabled, false);
});

test("a model that the server lets go and loads again keeps the chat's Thinking", async () => {
  const { applyActiveModelStatusToStore } = await import("../src/features/chat/lib/apply-inference-status-to-store.ts");
  const store = () => useChatRuntimeStore.getState();
  const thinkingAfter = (chat: string, model: string, saved: { reasoningEnabled?: boolean }) => {
    const adopt = () => {
      store().setCheckpoint(model, "UD-Q4_K_XL");
      applyActiveModelStatusToStore(
        { active_model: model, gguf_variant: "UD-Q4_K_XL", is_gguf: true, supports_reasoning: true, loaded: [model], loading: [] } as never,
        { previousCheckpoint: "", adoptingExistingServerModel: true },
      );
    };
    store().setCheckpoint("", null);
    useChatRuntimeStore.setState({ activeThreadId: chat, reasoningEnabled: true });
    adopt();
    store().applyThreadScopedSettings(chat, saved);
    store().clearCheckpoint(); // an engine update, a crash or an image model
    adopt();
    assert.equal(withChatOwnedSettings(store()).reasoningEnabled, store().reasoningEnabled);
    return store().reasoningEnabled;
  };
  const small = "unsloth/Qwen3.5-2B-GGUF";
  assert.equal(thinkingAfter("small-off", small, { reasoningEnabled: false }), false);
  assert.equal(thinkingAfter("small-default", small, {}), false, "up to 9B Thinking is off by default");
  assert.equal(thinkingAfter("small-on", small, { reasoningEnabled: true }), true);
  assert.equal(thinkingAfter("large-off", "unsloth/Qwen3.8-27B-GGUF", { reasoningEnabled: false }), false);
});

test("a chat saved without a Thinking choice takes the loaded model's default when it is opened", async () => {
  const { applyActiveModelStatusToStore } = await import("../src/features/chat/lib/apply-inference-status-to-store.ts");
  const store = () => useChatRuntimeStore.getState();
  const opened = (model: string, saved: { reasoningEnabled?: boolean }) => {
    store().setCheckpoint(CLOUD, null);
    useChatRuntimeStore.setState({ activeThreadId: "cloud", reasoningEnabled: true });
    store().applyThreadScopedSettings("cloud", { reasoningEnabled: true });
    const chat = `${model}-${saved.reasoningEnabled}`;
    useChatRuntimeStore.setState({ activeThreadId: chat });
    store().clearCheckpoint({ persist: false, preserveChatRuns: true });
    store().setCheckpoint(model, "UD-Q4_K_XL");
    applyActiveModelStatusToStore(
      { active_model: model, gguf_variant: "UD-Q4_K_XL", is_gguf: true, supports_reasoning: true, loaded: [model], loading: [] } as never,
      { previousCheckpoint: "", adoptingExistingServerModel: true },
    );
    store().applyThreadScopedSettings(chat, { toolsEnabled: true, ...saved });
    return store().reasoningEnabled;
  };
  const small = "unsloth/Qwen3.5-2B-GGUF";
  const large = "unsloth/Qwen3.8-27B-GGUF";
  assert.deepEqual([opened(small, {}), opened(large, {})], [false, true]);
  assert.deepEqual([opened(small, { reasoningEnabled: true }), opened(large, { reasoningEnabled: false })], [true, false]);
});

test("clearing the model never becomes the chat's saved Thinking", async () => {
  const { applyActiveModelStatusToStore } = await import("../src/features/chat/lib/apply-inference-status-to-store.ts");
  const { beginThreadScopedPairing, sendThreadScopedSettingsBeacon, CHAT_REASONING_ENABLED_KEY } = await import("../src/features/chat/stores/chat-runtime-store.ts");
  const store = () => useChatRuntimeStore.getState();
  const model = "unsloth/Qwen3.5-2B-GGUF";
  const adopt = (extra = {}) => {
    store().setCheckpoint(model, "UD-Q4_K_XL");
    applyActiveModelStatusToStore(
      { active_model: model, gguf_variant: "UD-Q4_K_XL", is_gguf: true, supports_reasoning: true, loaded: [model], loading: [], ...extra } as never,
      { previousCheckpoint: "", adoptingExistingServerModel: true },
    );
  };
  const open = (chat: string, saved: { reasoningEnabled?: boolean }) => {
    store().setCheckpoint("", null);
    useChatRuntimeStore.setState({ activeThreadId: chat });
    adopt();
    store().applyThreadScopedSettings(chat, { toolsEnabled: false, ...saved });
  };
  const realFetch = globalThis.fetch;
  globalThis.fetch = (async () => new Response("{}", { status: 503 })) as typeof fetch;
  // The write that a page reload or another edit causes.
  const save = async (chat: string) => {
    await sendThreadScopedSettingsBeacon(chat, null);
    const { settingsPatch, settingsDefaults } = JSON.parse(storage.get("unsloth_chat_thread_settings_replay") ?? "{}")[chat];
    return settingsPatch.reasoningEnabled ?? settingsDefaults.reasoningEnabled;
  };
  const check = (name: string, got: unknown, want: unknown) => {
    if (got !== want) wrong.push(`${name}: ${got}, not ${want}`);
  };
  const wrong: string[] = [];
  try {
    open("saved-off", { reasoningEnabled: false });
    store().clearCheckpoint();
    check("saved off, written without a model", await save("saved-off"), false);
    adopt();
    check("saved off, loaded again", store().reasoningEnabled, false);

    open("unsaved", {});
    store().clearCheckpoint();
    check("never chosen, written without a model", await save("unsaved"), undefined);
    adopt();
    check("never chosen, loaded again", store().reasoningEnabled, false);

    open("just-off", { reasoningEnabled: true });
    store().setReasoningEnabled(false);
    store().clearCheckpoint();
    check("turned off just before, written without a model", await save("just-off"), false);
    adopt();
    check("turned off just before, loaded again", store().reasoningEnabled, false);

    open("just-on", { reasoningEnabled: false });
    store().clearCheckpoint();
    store().setReasoningEnabled(true);
    adopt();
    check("turned on without a model, loaded again", store().reasoningEnabled, true);
    check("turned on without a model, written", await save("just-on"), true);

    open("always-on", { reasoningEnabled: false });
    store().clearCheckpoint();
    adopt({ reasoning_always_on: true });
    check("a model that always thinks", store().reasoningEnabled, true);
    check("a model that always thinks, written", await save("always-on"), false);

    for (const [chat, turnOffFirst] of [["held-then-cleared", true], ["held-while-cleared", false]] as const) {
      open(`before-${chat}`, { reasoningEnabled: true });
      useChatRuntimeStore.setState({ activeThreadId: chat });
      beginThreadScopedPairing(chat);
      if (turnOffFirst) store().setReasoningEnabled(false);
      store().clearCheckpoint();
      if (!turnOffFirst) store().setReasoningEnabled(false);
      store().applyThreadScopedSettings(chat, { reasoningEnabled: true });
      check(`${chat}, written`, await save(chat), false);
      adopt();
      check(`${chat}, loaded again`, store().reasoningEnabled, false);
    }

    for (const preference of ["true", "false"]) {
      storage.set(CHAT_REASONING_ENABLED_KEY, preference);
      for (const own of [true, false]) {
        const chat = `own-${own}-preference-${preference}`;
        open(chat, { reasoningEnabled: own });
        store().clearCheckpoint();
        adopt();
        check(chat, store().reasoningEnabled, own);
      }
    }
    open("preference-off", {});
    store().clearCheckpoint();
    adopt();
    check("only the preference is off", store().reasoningEnabled, false);
  } finally {
    storage.delete(CHAT_REASONING_ENABLED_KEY);
    globalThis.fetch = realFetch;
  }
  assert.deepEqual(wrong, []);
});

function slice(from: string, to: string): string {
  const start = page.indexOf(from);
  assert.ok(start > 0, from);
  return page.slice(start, page.indexOf(to, start));
}

type OpenedChat = {
  listed: boolean;
  onDevice: string[];
  loading: boolean;
  npuModels?: { model_path: string; downloaded: boolean }[] | null;
  npuStatus?: { supported: boolean; ready: boolean; state: string };
};

function openedChat(first: OpenedChat, served = "", modelId = LOCAL) {
  const effects = slice("const npuUnavailable =", "\n\n  const inventoryRefreshStartedRef");
  const store = { params: { checkpoint: CLOUD }, loadedModels: [], clearCheckpoint: () => (store.params.checkpoint = "") };
  const picks = { current: 0 };
  const seen: { deps: unknown[]; stop?: () => void }[] = [];
  let slot = 0;
  let ids = new Set<string>();
  const refs = {
    leaveConnectedModelRef: { current: () => undefined },
    leftConnectedModelRef: { current: "" },
    restoreNewChatModelRef: { current: () => undefined },
    picksAtOpenRef: { current: 0 },
    userPickCountRef: picks,
  };
  const render = async ({ listed, onDevice, loading, npuModels = null, npuStatus }: OpenedChat) => {
    if (onDevice.join() !== [...ids].join()) ids = new Set(onDevice);
    slot = 0;
    const scope = {
      ...refs,
      useEffect: (run: () => (() => void) | undefined, deps: unknown[]) => {
        const last = seen[slot];
        if (!last || deps.some((dep, i) => dep !== last.deps[i])) {
          last?.stop?.();
          seen[slot] = { deps, stop: run() };
        }
        slot += 1;
      },
      useChatRuntimeStore: { getState: () => store, setState: () => undefined },
      isExternalModelId: (id: string) => id.startsWith("external::"),
      isNpuModelId: (id: string) => id.startsWith("lemonade:"),
      npuModels,
      npuStatus,
      chatModelLoadedTarget,
      chatModelSelectableId,
      resolveChatModelSwitchTarget,
      stepConnectedModelInLocalChat,
      withChatOwnedSettings: () => ({}),
      persistChatModelSelection: { whenSettled: async () => undefined },
      getStoredChatThread: async () => ({ modelId }),
      onlyOwnModelsAnswer: async () => false,
      handleCheckpointChange: select,
      refresh,
      noticeOpenKey: "chat",
      modelOperationInProgress: loading,
      onDeviceListed: listed,
      onDeviceModelIds: ids,
    };
    new Function(...Object.keys(scope), effects)(...Object.values(scope));
    await new Promise((resolve) => setTimeout(resolve, 0));
    return store.params.checkpoint;
  };
  const select = (id: string) => (store.params.checkpoint = id);
  const refresh = async () => {
    if (served) store.params.checkpoint = served;
  };
  const pick = (id: string) => {
    picks.current += 1;
    store.params.checkpoint = id;
  };
  return { opened: render(first), render, pick, select: select };
}

test("a changed NPU listing alone restores the connection unless the user picked a model", async () => {
  const id = "lemonade:own";
  const lists = { listed: true, onDevice: [], loading: false };
  const present = [{ model_path: id, downloaded: true }];
  const gone = { ...lists, npuModels: [{ model_path: id, downloaded: false }] };
  assert.equal(await openedChat(gone, "", id).opened, CLOUD);
  assert.equal(await openedChat({ ...lists, npuModels: [] }, "", id).opened, CLOUD);
  for (const [supported, state] of [[false, "idle"], [true, "idle"], [true, "failed"]] as const) {
    const imported = openedChat(lists, "", id);
    assert.equal(await imported.opened, "");
    const npuStatus = { supported, state, ready: false };
    if (supported) {
      assert.equal(await imported.render({ ...lists, npuStatus: { ...npuStatus, state: "validating" } }), "");
    }
    assert.equal(await imported.render({ ...lists, npuStatus }), CLOUD);
    assert.equal(await imported.render({ ...lists, npuStatus: { supported: true, state: "idle", ready: true } }), "");
  }
  for (const npuModels of [null, present]) {
    const chat = openedChat({ ...lists, npuModels }, "", id);
    assert.equal(await chat.opened, "");
    assert.equal(await chat.render({ ...lists, npuModels: present }), "");
    assert.equal(await chat.render(gone), CLOUD);
    assert.equal(await chat.render({ ...lists, npuModels: [] }), CLOUD);
  }
  const picked = openedChat(lists, "", id);
  await picked.opened;
  picked.pick(LOCAL);
  assert.equal(await picked.render(gone), LOCAL);
});

test("a chat opened on an outdated list gets its connected model back once the new list lacks its own", async () => {
  const old = { listed: true, onDevice: [LOCAL], loading: false };
  const now = { ...old, onDevice: [] };
  const never = openedChat({ ...now, listed: false });
  assert.equal(await never.opened, "");
  assert.equal(await never.render(now), CLOUD, "a list read for the first time");

  const gone = openedChat(old);
  assert.equal(await gone.opened, "");
  assert.equal(await gone.render(now), CLOUD);

  const kept = openedChat(old);
  await kept.opened;
  assert.equal(await kept.render({ ...old, onDevice: [LOCAL, "other/model"] }), "");

  for (const id of ["external::openai::other", "other/model"]) {
    const picked = openedChat(old);
    await picked.opened;
    picked.pick(id);
    assert.equal(await picked.render(now), id, "a model picked by hand stays");
  }

  const loaded = openedChat(old);
  await loaded.opened;
  await loaded.render({ ...old, loading: true });
  loaded.select("other/model");
  assert.equal(await loaded.render({ ...now, loading: false }), "other/model", "a loaded model stays");
  loaded.select("");
  assert.equal(await loaded.render({ ...now, onDevice: ["other/model"] }), "", "a load ends the way back");
});

test("another local model that was running all along does not keep the connected model from coming back", async () => {
  const lists = { listed: false, onDevice: [], loading: false };
  const adopted = openedChat(lists, "other/model");
  assert.equal(await adopted.opened, "other/model");
  assert.equal(await adopted.render({ ...lists, listed: true }), CLOUD);

  const picked = openedChat(lists, "other/model");
  await picked.opened;
  picked.pick("other/model");
  assert.equal(await picked.render({ ...lists, listed: true }), "other/model");

  const loaded = openedChat(lists, "other/model");
  await loaded.opened;
  await loaded.render({ ...lists, loading: true });
  assert.equal(await loaded.render({ ...lists, listed: true }), "other/model");
});

test("a model that loads after its download stays selected, though its chat was saved or opened again meanwhile", () => {
  const DOWNLOADED = "unsloth/downloaded-GGUF";
  const callback = (from: string, to: string) =>
    ts.transpileModule(`return ${slice(from, to)};`, {
      compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
    }).outputText;
  const autoLoad = callback("(pending: PendingHubAutoLoad) => {\n      const store", ",\n    [stageOrLoad, readModelLoadEpochs]");
  const autoSwitch = callback("(target: ChatModelSwitchTarget, stillWanted: () => boolean) => {", ",\n    [handleCheckpointChange, loraModels, noticeOpenKey]");
  const chat = (picksAtOpen: number) => {
    const store = { params: { checkpoint: CLOUD }, activeGgufVariant: null };
    const scope = {
      useChatRuntimeStore: { getState: () => store },
      hubAutoLoadStillWanted: (pending: { wanted: boolean }) => pending.wanted,
      readModelLoadEpochs: () => ({ intent: 0 }),
      stageOrLoad: ({ id }: { id: string }) => (store.params.checkpoint = id),
      userPickCountRef: { current: 1 },
      picksAtOpenRef: { current: picksAtOpen },
      localPicksInFlightRef: { current: 0 },
      leaveConnectedModelRef: { current: () => undefined },
      persistChatModelSelection: { isPending: () => false },
      isExternalModelId: (id: string) => id.startsWith("external::"),
      chatModelSwitchMeta: () => undefined,
      handleCheckpointChange: (id: string, meta: { stillWanted: () => boolean }) => {
        if (meta.stillWanted()) store.params.checkpoint = id;
      },
      loraModels: [],
      noticeOpenKey: "chat",
    };
    const make = (source: string) => new Function(...Object.keys(scope), source)(...Object.values(scope));
    return { scope, store, downloaded: make(autoLoad), backToOwn: make(autoSwitch) };
  };
  const { store, downloaded, backToOwn } = chat(1);
  downloaded({ selection: { id: DOWNLOADED }, wanted: true });
  backToOwn({ modelId: CLOUD }, () => true);
  assert.equal(store.params.checkpoint, DOWNLOADED);

  const later = chat(1);
  later.downloaded({ selection: { id: DOWNLOADED }, wanted: false });
  assert.equal(later.store.params.checkpoint, CLOUD, "a pick made by hand during the download wins");
  later.store.params.checkpoint = "other/model";
  later.backToOwn({ modelId: CLOUD }, () => true);
  assert.equal(later.store.params.checkpoint, CLOUD, "opened without a pick, it goes back to its own model");

  const openedSince = chat(1);
  openedSince.downloaded({ selection: { id: DOWNLOADED }, wanted: true });
  openedSince.scope.picksAtOpenRef.current = openedSince.scope.userPickCountRef.current;
  openedSince.backToOwn({ modelId: CLOUD }, () => true);
  assert.equal(openedSince.store.params.checkpoint, CLOUD, "so does a chat opened while it loads");
});

test("a New chat that gets saved keeps the pick made in it, a chat opened after a pick has none", () => {
  const effect = slice("useLayoutEffect(() => {\n    if (noticeOpenKey && shownDraftRef", "  useLayoutEffect(() => {\n    leftConnectedModelRef");
  const picksAtOpen = (shown: { threadId: string | null } | null, noticeOpenKey: string | null) => {
    const scope = {
      useLayoutEffect: (run: () => void) => run(),
      shownDraftRef: { current: shown },
      picksAtOpenRef: { current: 0 },
      userPickCountRef: { current: 1 },
      noticeOpenKey,
    };
    new Function(...Object.keys(scope), effect)(...Object.values(scope));
    return scope.picksAtOpenRef.current;
  };
  assert.equal(picksAtOpen({ threadId: "chat" }, "chat"), 0, "saved");
  assert.equal(picksAtOpen({ threadId: "chat" }, "other"), 1);
  assert.equal(picksAtOpen({ threadId: null }, "chat"), 1, "opened again later");
  assert.equal(picksAtOpen({ threadId: null }, null), 1, "New chat");
});

test("opening a saved chat checks its model again when the lists arrive, and never after a pick", () => {
  const leave = slice("leaveConnectedModelRef.current = (own) => {", "[handleCheckpointChange, onDeviceListed");
  assert.match(leave, /store\.clearCheckpoint\(\{ persist: false, preserveChatRuns: true \}\);/);
  assert.doesNotMatch(leave, /selectModel|stageOrLoad|persistChatModelSelection\(/);
  const opened = slice("const asOpened = () => open", "const inventoryRefreshStartedRef");
  assert.match(opened, /userPickCountRef\.current === picksAtOpenRef\.current;/);
  assert.ok(
    opened.indexOf("persistChatModelSelection.whenSettled(noticeOpenKey)") < opened.indexOf("getStoredChatThread(noticeOpenKey)"),
    "a pick still being saved is this chat's model",
  );
  assert.match(opened, /if \(!thread \|\| !asOpened\(\)\) return;[\s\S]*leaveConnectedModelRef\.current\(own\);/);
  assert.match(page, /if \(modelOperationInProgress\) leftConnectedModelRef\.current = "";/);
  assert.match(slice("const handleAutoSwitchToChatModel", "\n  );\n"), /if \(wanted\(\)\) leaveConnectedModelRef\.current\(target\);/);
});

test("a chat whose assistants all have a model of their own is left alone", async () => {
  const cast = {
    own: { id: "own", model: { id: CLOUD } },
    local: { id: "local", model: { id: LOCAL } },
    plain: { id: "plain", model: null },
  };
  const scene = (...ids: string[]) => ({ cast: ids });
  const scenes: Record<string, { cast: string[] } | null> = {
    alone: scene("own"),
    both: scene("own", "local"),
    mixed: scene("own", "plain"),
    plain: scene("plain"),
    ordinary: null,
  };
  const { onlyOwnModelsAnswer } = loadWithStubs<typeof import("../src/features/characters/own-models-only.ts")>(
    new URL("../src/features/characters/own-models-only.ts", import.meta.url),
    {
      "./answering-model": {
        ownAnsweringModel: (character: { model: unknown }, runtime: { params: { checkpoint: string } }) => {
          assert.equal(runtime.params.checkpoint, "", "the picked model must not hide an assistant's own");
          return character.model;
        },
      },
      "./chat-gate": { isCharacterChat: (id: string) => () => id !== "unknown" },
      "./chat-runtime": {
        loadParticipants: async ({ cast: ids }: { cast: (keyof typeof cast)[] }) => ({ cast: ids.map((id) => cast[id]) }),
      },
      "./speaker-model": { useFailedSpeakerModels: { getState: () => ({ failed: new Set() }) } },
      "./store": { useCharactersStore: { getState: () => ({ loadScene: async (id: string) => scenes[id] }) } },
    },
  );
  const answers = Object.fromEntries(
    await Promise.all([...Object.keys(scenes), "unknown"].map(async (id) => [id, await onlyOwnModelsAnswer(id, [])])),
  );
  assert.deepEqual(answers, { alone: true, both: true, mixed: false, plain: false, ordinary: false, unknown: false });
});
