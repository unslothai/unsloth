// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import * as zustand from "zustand";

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

test("leaving keeps the chat's own choices and the model New chat opens on", () => {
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
});

function slice(from: string, to: string): string {
  const start = page.indexOf(from);
  assert.ok(start > 0, from);
  return page.slice(start, page.indexOf(to, start));
}

test("a chat whose NPU model is known to be deleted stays on the connected model", () => {
  const { useNpuCatalogStore, npuModelGone } = loadWithStubs<typeof import("../src/features/npu/npu-catalog-store.ts")>(
    new URL("../src/features/npu/npu-catalog-store.ts", import.meta.url),
    {
      zustand,
      "@/features/auth/account-session": {},
      "@/lib/downloads-activity": { reportDownloadsActive: () => undefined },
      "@/lib/toast": {},
      "./api": {},
      "./display-name": {},
      "./npu-download-mirror": {},
    },
  );
  const source = slice("leaveConnectedModelRef.current = (own) => {", "\n  }, [handleCheckpointChange, onDeviceListed");
  const open = (models: { model_path: string; downloaded: boolean }[] | null) => {
    useNpuCatalogStore.setState({ models: models as never });
    const store = { params: { checkpoint: CLOUD }, loadedModels: [], clearCheckpoint: () => (store.params.checkpoint = "") };
    const scope = {
      leaveConnectedModelRef: { current: (_own: { modelId: string }) => undefined as void },
      leftConnectedModelRef: { current: "" },
      useChatRuntimeStore: { getState: () => store, setState: () => undefined },
      isExternalModelId: (id: string) => id.startsWith("external::"),
      isNpuModelId: (id: string) => id.startsWith("lemonade:"),
      npuModelGone,
      chatModelLoadedTarget: () => null,
      chatModelSelectableId: () => null,
      stepConnectedModelInLocalChat,
      withChatOwnedSettings: () => ({}),
      onDeviceModelIds: new Set(),
      onDeviceListed: true,
      refresh: async () => undefined,
    };
    new Function(...Object.keys(scope), source)(...Object.values(scope));
    scope.leaveConnectedModelRef.current({ modelId: "lemonade:own" });
    return store.params.checkpoint;
  };
  assert.equal(open(null), "", "an unknown list leaves, as before");
  assert.equal(open([{ model_path: "lemonade:own", downloaded: true }]), "");
  assert.equal(open([{ model_path: "lemonade:own", downloaded: false }]), CLOUD);
  assert.equal(open([]), CLOUD);
});

type OpenedChat = { listed: boolean; onDevice: string[]; loading: boolean; npuModels?: string[] | null };

function openedChat(first: OpenedChat, served = "", own = LOCAL) {
  const effects = slice("useEffect(() => {\n    leaveConnectedModelRef.current = (own)", "\n\n  const inventoryRefreshStartedRef");
  const store = { params: { checkpoint: CLOUD }, loadedModels: [], clearCheckpoint: () => (store.params.checkpoint = "") };
  const picks = { current: 0 };
  const seen: { deps: unknown[]; stop?: () => void }[] = [];
  let slot = 0;
  let ids = new Set<string>();
  let npuList: string[] | null = null;
  const refs = {
    leaveConnectedModelRef: { current: () => undefined },
    leftConnectedModelRef: { current: "" },
    restoreNewChatModelRef: { current: () => undefined },
    picksAtOpenRef: { current: 0 },
    userPickCountRef: picks,
  };
  const render = async ({ listed, onDevice, loading, npuModels = null }: OpenedChat) => {
    if (onDevice.join() !== [...ids].join()) ids = new Set(onDevice);
    npuList = npuModels;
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
      npuModelGone: (id: string) => npuList !== null && !npuList.includes(id),
      npuModels,
      chatModelLoadedTarget,
      chatModelSelectableId,
      resolveChatModelSwitchTarget,
      stepConnectedModelInLocalChat,
      withChatOwnedSettings: () => ({}),
      persistChatModelSelection: { whenSettled: async () => undefined },
      getStoredChatThread: async () => ({ modelId: own }),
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

test("a chat whose NPU model turns out to be deleted gets its connected model back, unless one was picked by hand", async () => {
  const unknown = { listed: true, onDevice: [], loading: false, npuModels: null };
  const gone = { ...unknown, npuModels: [] };
  const open = () => openedChat(unknown, "", "lemonade:own");
  const chat = open();
  assert.equal(await chat.opened, "");
  assert.equal(await chat.render({ ...unknown, npuModels: ["lemonade:own"] }), "");
  assert.equal(await chat.render(gone), CLOUD);
  assert.equal(await chat.render({ ...unknown, npuModels: [] }), CLOUD, "the same list once more changes nothing");

  const picked = open();
  await picked.opened;
  picked.pick("other/model");
  assert.equal(await picked.render(gone), "other/model");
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
  const effect = slice("useLayoutEffect(() => {\n    // Saving a New chat", "  useLayoutEffect(() => {\n    leftConnectedModelRef");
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
  assert.match(opened, /\[noticeOpenKey, modelOperationInProgress, onDeviceListed, onDeviceModelIds, npuModels\]/);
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
