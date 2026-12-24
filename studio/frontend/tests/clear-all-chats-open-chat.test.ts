// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Search = { thread?: string; compare?: string; project?: string; new?: string };

const dataTab = readSrc("features/settings/tabs/data-tab.tsx");
function between(from: string, to: string): string {
  const start = dataTab.indexOf(from);
  const end = dataTab.indexOf(to, start);
  assert.ok(start > 0 && end > start, from);
  return stripTypeScriptTypes(dataTab.slice(start, end + to.length));
}
const clearHandler = `${between("const openChatId = useRouterState({", "\n  });")}
${between("const handleClear = async () => {", "\n  };")}
return handleClear();`;

const threads = [
  { id: "single" },
  { id: "in-project", projectId: "p" },
  { id: "left", pairId: "pair" },
  { id: "right", pairId: "pair" },
];

async function clearFromSettings(
  search: Search,
  {
    path = "/chat",
    storeThreadId = null as string | null,
    failed = [] as string[],
    broken = false,
    temporaryByDefault = false,
  } = {},
) {
  let activeThreadId = storeThreadId;
  let temporary = false;
  let opened: Search | null = null;
  const named = new Proxy({}, { get: () => () => ({}) });
  const { clearAllChatsWithToast } = loadWithStubs<{ clearAllChatsWithToast: unknown }>(
    new URL("../src/features/chat/utils/clear-all-chats-toast.ts", import.meta.url),
    {
      sonner: { toast: { success() {}, warning() {}, error() {} } },
      "@/i18n": { translate: (key: string) => key },
      "./offer-kept-sandbox-files": { offerToDeleteKeptSandboxes() {} },
      "../stores/bookmarked-turns-store": {
        useBookmarkedTurnsStore: { getState: () => ({ forgetThreads() {} }) },
      },
      "../stores/chat-preferences-store": {
        useChatPreferencesStore: {
          getState: () => ({ temporaryChatByDefault: temporaryByDefault }),
        },
      },
      "../stores/chat-runtime-store": {
        useChatRuntimeStore: {
          getState: () => ({
            runningByThreadId: {},
            cancelByThreadId: {},
            serverCancelByThreadId: {},
            setActiveThreadId: (id: string | null) => {
              activeThreadId = id;
            },
            setIncognito: (on: boolean) => {
              temporary = on;
            },
          }),
        },
      },
      "../stores/pinned-chats-store": {
        usePinnedChatsStore: { getState: () => ({ pinnedIds: [], setPinned() {} }) },
      },
      "./chat-history-storage": {
        countStoredChats: async () => failed.length,
        listStoredChatThreads: async () => threads,
        clearStoredChats: async () => {
          if (broken) throw new Error("clear failed");
          return {
            backend: "cleared",
            legacy: failed.length ? "failed" : "cleared",
            deletedThreadIds: threads.map(({ id }) => id).filter((id) => !failed.includes(id)),
            failedThreadIds: failed,
            sandboxesKept: [],
          };
        },
      },
      "./composer-draft": named,
      "./prompt-queue-boundary": named,
      "./stop-chat-thread": named,
    },
    { relativePassthrough: true },
  );
  const bindings = {
    useRouterState: ({ select }: { select: (state: object) => unknown }) =>
      select({ location: { pathname: path, search } }),
    storeThreadId,
    clearAllChatsWithToast,
    deleteFilesOnClear: false,
    count: 3,
    navigate: (to: { search: Search }) => {
      opened = to.search;
    },
    setClearing() {},
    setCount() {},
    setConfirmOpen() {},
    refreshLibraryStorage() {},
  };
  await new Function(...Object.keys(bindings), clearHandler)(...Object.values(bindings));
  return { opened: opened as Search | null, activeThreadId, temporary };
}

for (const [name, search, storeThreadId] of [
  ["a saved chat", { thread: "single" }, "single"],
  ["a chat saved a moment ago", { new: "draft" }, "single"],
  ["a project chat", { project: "p", thread: "in-project" }, "in-project"],
  ["a Compare", { compare: "pair" }, null],
] as [string, Search, string | null][])
  test(`clearing all chats in Settings opens a new chat in place of ${name}`, async () => {
    const { opened, activeThreadId } = await clearFromSettings(search, { storeThreadId });
    assert.ok(opened?.new);
    assert.deepEqual(Object.keys(opened), ["new"]);
    assert.notEqual(opened.new, search.new);
    assert.equal(activeThreadId, null);
  });

test("the new chat starts temporary when new chats do", async () => {
  const { opened, temporary } = await clearFromSettings(
    { thread: "single" },
    { temporaryByDefault: true },
  );
  assert.ok(opened?.new);
  assert.equal(temporary, true);
});

test("a chat that was not cleared stays open", async () => {
  for (const [search, options] of [
    [{ new: "draft" }, {}],
    [{ new: "draft" }, { storeThreadId: "temporary" }],
    [{ compare: "unsent" }, {}],
    [{ project: "p" }, {}],
    [{ thread: "single" }, { broken: true }],
    [{ thread: "single" }, { failed: ["single"] }],
    [{ compare: "pair" }, { failed: ["left", "right"] }],
    [{}, { path: "/hub", storeThreadId: "single" }],
  ] as [Search, object][]) {
    const { opened } = await clearFromSettings(search, options);
    assert.equal(opened, null, JSON.stringify([search, options]));
  }
});

test("a Compare that lost one side opens a new chat", async () => {
  const { opened } = await clearFromSettings({ compare: "pair" }, { failed: ["right"] });
  assert.ok(opened?.new);
});
