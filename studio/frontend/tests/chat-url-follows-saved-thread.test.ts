// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";
import { editorPreviewScope } from "../src/features/chat/editor-preview/chat-scope.ts";
import { readSrc } from "./helpers/kit.ts";

const page = readSrc("features/chat/chat-page.tsx");
const start = page.indexOf("const unroutedThreadId =");
const endMarker = "}, [active, incognito, navigate, unroutedThreadId, view, nativeAttachmentTargetKey]);";
const end = page.indexOf(endMarker, start);

type Search = Record<string, string | undefined>;
type Navigation = {
  to: string;
  search: (prev: Search) => Search;
  replace?: boolean;
};

function openChat({
  view,
  search,
  active = true,
  incognito = false,
  activeThreadId = null,
  newChatShownId = null,
  projectChatShownId = null,
  stored = [],
}: {
  view: Record<string, string | undefined>;
  search: Search;
  active?: boolean;
  incognito?: boolean;
  activeThreadId?: string | null;
  newChatShownId?: string | null;
  projectChatShownId?: string | null;
  stored?: string[];
}) {
  assert.ok(
    start >= 0 && end > start,
    "chat page routes a saved chat to its thread URL",
  );
  const messages = new Set(stored);
  const listeners = new Set<(detail: { thread?: { id: string }; savedMessageThreadId?: string }) => void>();
  const preview = { current: editorPreviewScope(null, search.new, null, false) };
  const scopes = new Map<string, string>();
  const navigations: Navigation[] = [];
  let cleanup: (() => void) | undefined;
  const run = new Function(
    "previewScopeRef",
    "nativeAttachmentScopesByThread",
    "nativeAttachmentTargetKey",
    "view",
    "search",
    "active",
    "incognito",
    "activeThreadId",
    "newChatShownId",
    "projectChatShownId",
    "navigate",
    "batchCountChatMessages",
    "subscribeChatHistoryUpdated",
    "useEffect",
    stripTypeScriptTypes(page.slice(start, end + endMarker.length)),
  );
  run(
    preview,
    { current: scopes },
    `single:${view.newThreadNonce ?? "new"}`,
    view,
    search,
    active,
    incognito,
    activeThreadId,
    newChatShownId,
    projectChatShownId,
    (navigation: Navigation) => navigations.push(navigation),
    async (ids: string[]) => new Map(ids.map((id) => [id, messages.has(id) ? 1 : 0])),
    (listener: (detail: { thread?: { id: string }; savedMessageThreadId?: string }) => void) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    (effect: () => (() => void) | undefined) => {
      cleanup = effect();
    },
  );
  return {
    preview,
    scopes,
    navigations,
    createRow(id: string) {
      for (const listener of listeners) listener({ thread: { id } });
    },
    save(id: string) {
      messages.add(id);
      for (const listener of listeners) listener({ savedMessageThreadId: id });
    },
    leave: () => cleanup?.(),
  };
}

const settle = () => new Promise((resolve) => setImmediate(resolve));

test("a new chat's URL becomes its thread once the first message is saved", async () => {
  const chat = openChat({
    view: { mode: "single", newThreadNonce: "n1" },
    search: { new: "n1" },
    newChatShownId: "t1",
    stored: ["t1"],
  });
  await settle();
  assert.equal(chat.navigations.length, 1);
  const [navigation] = chat.navigations;
  assert.equal(navigation.to, "/chat");
  assert.equal(navigation.replace, true);
  assert.deepEqual(navigation.search({ new: "n1" }), {
    new: undefined,
    thread: "t1",
  });
});

test("the first chat on a bare /chat gets its thread URL when it is saved", async () => {
  const chat = openChat({
    view: { mode: "single" },
    search: {},
    activeThreadId: "t3",
  });
  await settle();
  assert.equal(chat.navigations.length, 0);
  chat.save("other");
  assert.equal(chat.navigations.length, 0);
  chat.save("t3");
  chat.save("t3");
  await settle();
  assert.equal(chat.navigations.length, 1);
  assert.deepEqual(chat.navigations[0].search({}), {
    new: undefined,
    thread: "t3",
  });
  assert.equal(chat.navigations[0].replace, true);
});

test("a project chat keeps its project in the thread URL", async () => {
  const chat = openChat({
    view: { mode: "project", projectId: "p1" },
    search: { project: "p1" },
    projectChatShownId: "t2",
    stored: ["t2"],
  });
  await settle();
  assert.equal(chat.navigations.length, 1);
  assert.deepEqual(chat.navigations[0].search({ project: "p1" }), {
    project: "p1",
    new: undefined,
    thread: "t2",
  });
});

test("unsaved, temporary, hidden and already routed chats keep their URL", async () => {
  const cases = [
    openChat({ view: { mode: "single" }, search: {}, activeThreadId: "temp" }),
    openChat({
      view: { mode: "single", newThreadNonce: "n2" },
      search: { new: "n2" },
      activeThreadId: "previous",
      stored: ["previous"],
    }),
    openChat({
      view: { mode: "single", newThreadNonce: "n3" },
      search: { new: "n3" },
      active: false,
      newChatShownId: "t4",
      stored: ["t4"],
    }),
    openChat({
      view: { mode: "single", threadId: "t5" },
      search: { thread: "t5" },
      activeThreadId: "t5",
      stored: ["t5"],
    }),
    openChat({
      view: { mode: "compare", pairId: "c1" },
      search: { compare: "c1" },
      activeThreadId: "t6",
      stored: ["t6"],
    }),
  ];
  await settle();
  for (const chat of cases) {
    assert.equal(chat.navigations.length, 0);
  }
});

test("leaving the chat before its first save stops the URL update", async () => {
  const chat = openChat({
    view: { mode: "single" },
    search: {},
    activeThreadId: "t7",
  });
  chat.leave();
  chat.save("t7");
  await settle();
  assert.equal(chat.navigations.length, 0);
});

test("the saved thread consumes native drops still registering for its draft", () => {
  const chat = openChat({
    view: { mode: "single", newThreadNonce: "draft" },
    search: { new: "draft" },
    newChatShownId: "saved",
  });
  chat.save("other");
  assert.equal(chat.scopes.size, 0);
  chat.save("saved");
  assert.equal(chat.scopes.get("saved"), "single:draft");
  chat.leave();
});

test("the first confirmed local ID keeps the editor preview paired", () => {
  for (const nonce of [undefined, "draft"]) {
    const id = "__LOCALID_saved";
    const chat = openChat({
      view: { mode: "single", newThreadNonce: nonce },
      search: { new: nonce },
      activeThreadId: id,
      newChatShownId: nonce ? id : null,
    });
    const key = chat.preview.current.key;
    chat.save("other");
    assert.equal(chat.preview.current.threadId, null);
    chat.save(id);
    assert.equal(chat.preview.current.threadId, id);
    assert.equal(editorPreviewScope(chat.preview.current, undefined, id, true).key, key);
    assert.notEqual(editorPreviewScope(chat.preview.current, undefined, "other", true).key, key);
    chat.leave();
  }
});

test("a temporary export routes only after uploads and message sync succeed", async () => {
  const draft = {
    view: { mode: "single", newThreadNonce: "temporary" },
    search: { new: "temporary" },
    newChatShownId: "__LOCALID_temp",
  };
  const pending = openChat({ ...draft, incognito: true });
  pending.save(draft.newChatShownId);
  await settle();
  assert.equal(pending.navigations.length, 0);
  pending.leave();

  const stored = [draft.newChatShownId];
  const retry = openChat({ ...draft, stored, incognito: true });
  await settle();
  assert.equal(retry.navigations.length, 0);
  retry.leave();

  const saved = openChat({ ...draft, stored, incognito: false });
  await settle();
  assert.equal(saved.navigations.length, 1);
  assert.equal(saved.navigations[0].search(draft.search).thread, draft.newChatShownId);
  saved.leave();
});

test("a Code Execution container row leaves an unsent draft on bare /chat", async () => {
  const chat = openChat({
    view: { mode: "single" },
    search: {},
    activeThreadId: "container",
  });
  chat.createRow("container");
  await settle();
  assert.equal(chat.navigations.length, 0);
  chat.save("other");
  assert.equal(chat.navigations.length, 0);
  chat.save("container");
  assert.equal(chat.navigations.length, 1);
  chat.leave();
});
