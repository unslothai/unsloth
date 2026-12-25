// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import ts from "@typescript/typescript6";
import * as zustand from "zustand";

import type { TemporaryCharacterChat } from "../src/features/characters/api.ts";
import {
  applyScenePatch,
  queueTemporaryCharacterChat,
  scenePatchOf,
  takeTemporaryCharacterChat,
} from "../src/features/characters/temporary-chat.ts";
import { mergeCharacters } from "../src/features/characters/meta.ts";
import type { ChatScene } from "../src/features/characters/types.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const scene = (ids: string[], extra: Partial<ChatScene> = {}): ChatScene => ({
  threadId: "t",
  personaId: null,
  settings: {},
  cast: ids.map((characterId, position) => ({ characterId, position, muted: false })),
  ...extra,
});

test("a queued chat opens once, and only in the new chat it was made for", () => {
  const chat = { headId: "h" } as TemporaryCharacterChat;
  queueTemporaryCharacterChat("n1", chat);
  assert.equal(takeTemporaryCharacterChat("other"), null);
  assert.equal(takeTemporaryCharacterChat("n1"), chat);
  assert.equal(takeTemporaryCharacterChat("n1"), null);
});

test("scene edits follow the server's rules: null clears, the author's note merges, a lone member speaks", () => {
  let next = applyScenePatch(scene(["ann"]), {
    settings: { scenario: "A train.", authorsNote: { text: "Brief." } },
    personaId: "me",
  });
  next = applyScenePatch(next, { settings: { scenario: null, authorsNote: { depth: 2 } } });
  assert.deepEqual(next.settings, { authorsNote: { text: "Brief.", depth: 2 } });
  assert.equal(next.personaId, "me");
  next = applyScenePatch(next, { add: ["bo", "ann"], mute: { ann: true, gone: true } });
  assert.deepEqual(next.cast.map((m) => [m.characterId, m.position, m.muted]), [["ann", 0, true], ["bo", 1, false]]);
  next = applyScenePatch(next, { remove: ["bo"] });
  assert.deepEqual(next.cast, [{ characterId: "ann", position: 0, muted: false }]);
});

test("a cast too large to save is refused while the chat is still temporary", () => {
  const ids = Array.from({ length: 16 }, (_, i) => `c${i}`);
  assert.throws(() => applyScenePatch(scene(ids), { add: ["one-more"] }), /up to 16/);
});

test("the edit that saves a scene rebuilds it on an empty chat, and again changes nothing", () => {
  const kept = scene(["ann", "bo"], { personaId: "me", settings: { view: "stage" } });
  kept.cast[1].muted = true;
  const once = applyScenePatch(scene([]), scenePatchOf(kept));
  assert.deepEqual(once, kept);
  assert.deepEqual(applyScenePatch(once, scenePatchOf(kept)), kept);
});

test("a retried save drops members, order and settings an earlier attempt stored", () => {
  const stored = scene(["ann", "bo"], { settings: { scenario: "A train.", view: "stage" } });
  for (const ids of [["bo", "cy"], ["bo", "ann"]]) {
    const edited = scene(ids, { settings: { view: "novel" } });
    assert.deepEqual(applyScenePatch(stored, scenePatchOf(edited, stored)), edited);
  }
});

test("a retried save resets the parts of the author's note that are no longer set", () => {
  const stored = scene(["ann"], { settings: { authorsNote: { text: "Old.", depth: 2 } } });
  const saved = (authorsNote: object) =>
    applyScenePatch(stored, scenePatchOf(scene(["ann"], { settings: { authorsNote } }), stored)).settings.authorsNote;
  assert.deepEqual(saved({ depth: 3 }), { text: "", depth: 3 });
  assert.deepEqual(saved({ text: "New." }), { text: "New.", depth: 4 });
});

test("a character deleted in another tab leaves an open temporary chat", async () => {
  let list = [{ id: "ann", name: "Ann" }, { id: "bo", name: "Bo" }];
  const { useCharactersStore } = loadWithStubs<{ useCharactersStore: Store }>(
    new URL("../src/features/characters/store.ts", import.meta.url),
    {
      zustand,
      "@/features/auth": { AUTH_SESSION_CLEARED_EVENT: "cleared" },
      "./api": { listCharactersSince: () => Promise.resolve({ characters: list, etag: null }) },
      "./meta": { mergeCharacters },
      "./temporary-chat": { applyScenePatch },
    },
  );
  const store = () => useCharactersStore.getState();
  await store().refresh();
  store().setTemporaryScene(scene(["ann", "bo"]), {});
  await store().refresh();
  assert.deepEqual(store().scenes.t, scene(["ann", "bo"]));
  list = list.slice(1);
  await store().refresh();
  assert.deepEqual(store().scenes.t?.cast.map((m) => m.characterId), ["bo"]);
});

type Store = {
  setState: (state: object) => void;
  getState: () => {
    refresh: () => Promise<void>;
    scenes: Record<string, ChatScene | null>;
    chatIndex: Record<string, string[]>;
    temporaryChats: Record<string, unknown>;
    loadScene: (id: string, force?: boolean) => Promise<ChatScene | null>;
    patchScene: (id: string, patch: object) => Promise<ChatScene>;
    setScene: (scene: ChatScene) => void;
    setTemporaryScene: (scene: ChatScene, settings: object) => void;
  };
};

test("a temporary chat's scene never reaches the server, and leaves memory-only mode when saved", async () => {
  const calls: string[] = [];
  const request = (name: string) => (id: string) => {
    calls.push(`${name} ${id}`);
    return Promise.resolve(scene(["ann"], { threadId: id }));
  };
  const { useCharactersStore } = loadWithStubs<{ useCharactersStore: Store }>(
    new URL("../src/features/characters/store.ts", import.meta.url),
    {
      zustand,
      "@/features/auth": { AUTH_SESSION_CLEARED_EVENT: "cleared" },
      "./api": { getChatScene: request("GET"), updateChatScene: request("PUT") },
      "./meta": {},
      "./temporary-chat": { applyScenePatch },
    },
  );
  const store = () => useCharactersStore.getState();
  store().setTemporaryScene(scene(["ann"]), { toolsEnabled: false });
  await store().patchScene("t", { settings: { view: "novel" } });
  assert.equal((await store().loadScene("t", true))?.settings.view, "novel");
  assert.deepEqual(calls, []);
  assert.deepEqual(store().chatIndex, {});

  store().setScene(scene(["ann"]));
  assert.deepEqual(store().temporaryChats, {});
  assert.deepEqual(store().chatIndex, { t: ["ann"] });
  await store().patchScene("t", { settings: { view: "chat" } });
  assert.deepEqual(calls, ["PUT t"]);
});

for (const edited of [false, true]) {
  test(`a save ${edited ? "keeps and stores a scene edited meanwhile" : "stores the scene once"}`, async () => {
    let server: ChatScene | null = null;
    let writes = 0;
    const api = {
      getChatScene: () => Promise.resolve(server),
      updateChatScene: (threadId: string, patch: object) => {
        writes += 1;
        server = applyScenePatch(server ?? scene([], { threadId }), patch);
        return Promise.resolve(server);
      },
      listCharactersSince: () => Promise.resolve({ characters: [], etag: null }),
    };
    const { useCharactersStore } = loadWithStubs<{ useCharactersStore: Store }>(
      new URL("../src/features/characters/store.ts", import.meta.url),
      {
        zustand,
        "@/features/auth": { AUTH_SESSION_CLEARED_EVENT: "cleared" },
        "./api": api,
        "./meta": {},
        "./temporary-chat": { applyScenePatch },
      },
    );
    const { temporaryCharacterChatRecord } = loadWithStubs<{
      temporaryCharacterChatRecord: (id: string) => {
        saveScene: () => Promise<ChatScene>;
        saved: (stored: ChatScene) => void;
      } | null;
    }>(new URL("../src/features/characters/chat-runtime.ts", import.meta.url), {
      "@/i18n": {},
      "./api": api,
      "./chat-title": { castNames: () => [], castTitle: () => "Ann" },
      "./chat-gate": {},
      "./meta": {},
      "./persona": {},
      "./prompt/build": {},
      "./preferences-store": {},
      "./prompt/round": {},
      "./store": { useCharactersStore },
      "./temporary-chat": { scenePatchOf },
    });
    const store = () => useCharactersStore.getState();
    // The picked persona has been deleted since; the server would refuse its id.
    useCharactersStore.setState({ personas: [{ id: "kept" }], personasStatus: "ready" });
    store().setTemporaryScene(scene(["ann", "bo"], { personaId: "gone", settings: { scenario: "A train." } }), {});
    const record = temporaryCharacterChatRecord("t")!;
    const stored = await record.saveScene();
    if (edited) await store().patchScene("t", { remove: ["ann"], settings: { scenario: null } });
    record.saved(stored);
    await new Promise((resolve) => setTimeout(resolve, 0));
    const expected = edited ? scene(["bo"]) : scene(["ann", "bo"], { settings: { scenario: "A train." } });
    assert.deepEqual(server, expected);
    assert.deepEqual(store().scenes.t, expected);
    assert.deepEqual(store().temporaryChats, {});
    assert.equal(writes, edited ? 2 : 1);
  });
}

test("a retried save updates the chat row the failed one created; other callers leave it alone", async () => {
  const provider = readSrc("features/chat/runtime-provider.tsx");
  const source = provider.slice(provider.indexOf("export async function ensureThreadRecord("), provider.indexOf("/** Parents before children"));
  const { outputText } = ts.transpileModule(source.replace("export ", ""), { compilerOptions: { target: ts.ScriptTarget.ES2022 } });
  const updates: unknown[] = [];
  const deps = {
    isChatThreadDeleted: () => false,
    useChatRuntimeStore: { getState: () => ({ incognito: false, params: {}, activeGgufVariant: null }) },
    getStoredChatThread: () => Promise.resolve({ id: "t" }),
    updateStoredChatThread: (...args: unknown[]) => Promise.resolve(updates.push(args)),
  };
  const ensure = new Function(...Object.keys(deps), `${outputText}; return ensureThreadRecord;`)(...Object.values(deps));
  await ensure({ threadId: "t", modelType: "base", incognito: false });
  assert.deepEqual(updates, []);
  const latest = { title: "Bo", settings: { toolsEnabled: true } };
  await ensure({ threadId: "t", modelType: "base", incognito: false, ...latest });
  assert.deepEqual(updates, [["t", latest]]);
});

test("characters picked in a temporary chat stay temporary", () => {
  const picker = readSrc("features/characters/chat/start-picker.tsx");
  assert.match(picker, /if \(useChatRuntimeStore\.getState\(\)\.incognito\) \{\s*void open\(ids, \{ temporary: true \}\);\s*return;/);
});

test("the opening is imported only after the thread is tagged temporary and has its scene", () => {
  const provider = readSrc("features/chat/runtime-provider.tsx");
  const body = provider.slice(provider.indexOf("async function openTemporaryCharacterChat("), provider.indexOf("function ThreadNewChatSwitch("));
  const order = ["setIncognito(true)", ".initialize()", "isCurrent()", ".setTemporaryScene(", ".import({", ".setActiveThreadId("];
  const at = order.map((step) => body.indexOf(step, body.indexOf("try {")));
  assert.ok(at.every((index) => index > 0), String(at));
  assert.deepEqual(at, [...at].sort((a, b) => a - b));
});

test("a save stores the characters before the messages, inside the same rollback", () => {
  const provider = readSrc("features/chat/runtime-provider.tsx");
  const body = provider.slice(provider.indexOf("export async function persistTemporaryThread("), provider.indexOf("function createStudioDbAdapter("));
  const at = ["try {", "await ensureThreadRecord(", "await character.saveScene()", "await syncStoredChatMessages(", "character.saved(scene)", "} catch (error)"].map((step) => body.indexOf(step));
  assert.ok(at.every((index) => index > 0), String(at));
  assert.deepEqual(at, [...at].sort((a, b) => a - b));
});
