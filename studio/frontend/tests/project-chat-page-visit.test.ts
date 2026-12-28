// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

type Search = { thread?: string; compare?: string; new?: string; project?: string };
type State = { activeProjectId: string | null; activeThreadId: string | null };
type Effect = { deps: unknown[]; cleanup?: () => void };

const page = readSrc("features/chat/chat-page.tsx");
const start = page.indexOf("const leftChat = useRef");
const end = page.indexOf("const view = useMemo<ChatView>", start);
assert.ok(start > 0 && end > start);
const projectEffects = stripTypeScriptTypes(page.slice(start, end));

const root = readSrc("app/routes/__root.tsx");
const rootStart = root.indexOf("if (isChatRoute) return;\n    const chatRuntime");
const leaveChat = `${stripTypeScriptTypes(
  `function leave() {${root.slice(rootStart, root.indexOf("}, [isChatRoute]);", rootStart))}}`,
)}\nleave();`;

function openChat(search: Search, rows: Record<string, string | null>) {
  let state = {
    activeProjectId: null,
    activeThreadId: null,
    runningByThreadId: {} as Record<string, boolean>,
  } as State & { runningByThreadId: Record<string, boolean> };
  const listeners = new Set<(now: State, before: State) => void>();
  const set = (next: Partial<typeof state>) => {
    const before = state;
    state = { ...state, ...next };
    for (const listener of [...listeners]) listener(state, before);
  };
  const store = {
    getState: () => ({
      ...state,
      setActiveProjectId: (activeProjectId: string | null) => set({ activeProjectId }),
      setActiveThreadId: (activeThreadId: string | null) => set({ activeThreadId }),
      setIncognito: () => {},
    }),
    subscribe: (listener: (now: State, before: State) => void) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
  let shown: string | null = search.project ?? null;
  let active = true;
  const effects: Effect[] = [];
  const refs: { current: unknown }[] = [];

  const render = () => {
    let effectAt = 0;
    let refAt = 0;
    const due: (() => void)[] = [];
    const useEffect = (run: () => (() => void) | undefined, deps: unknown[]) => {
      const at = effectAt++;
      const last = effects[at];
      if (last && deps.every((dep, i) => Object.is(dep, last.deps[i]))) return;
      due.push(() => {
        last?.cleanup?.();
        effects[at] = { deps, cleanup: undefined };
      });
      due.push(() => {
        effects[at].cleanup = run() ?? undefined;
      });
    };
    const useRef = (value: unknown) => (refs[refAt++] ??= { current: value });
    new Function(
      "useEffect",
      "useRef",
      "search",
      "active",
      "navigate",
      "setCurrentProjectId",
      "useChatRuntimeStore",
      "getStoredChatThread",
      "listStoredChatThreads",
      projectEffects,
    )(
      useEffect,
      useRef,
      search,
      active,
      navigate,
      (id: string | null) => {
        shown = id;
      },
      store,
      async (id: string) => (id in rows ? { id, projectId: rows[id] } : undefined),
      async ({ pairId }: { pairId: string }) =>
        pairId in rows ? [{ id: "pane", projectId: rows[pairId] }] : [],
    );
    for (let i = 0; i < due.length; i += 2) due[i]();
    for (let i = 1; i < due.length; i += 2) due[i]();
  };
  function navigate(target: { search: Search }) {
    search = target.search;
    render();
  }
  const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

  render();
  return {
    rows,
    set,
    settle,
    leave() {
      active = false;
      render();
      new Function("isChatRoute", "useChatRuntimeStore", "newChatsStartTemporary", leaveChat)(
        false,
        store,
        () => false,
      );
    },
    comeBack(to: Search = search) {
      active = true;
      search = to;
      render();
      if (to.thread) set({ activeThreadId: to.thread });
      return settle();
    },
    read: () => ({ shown, newChatsIn: state.activeProjectId, search }),
  };
}

const visits: [string, Search, string | null][] = [
  ["a project chat", { project: "a", thread: "t" }, "t"],
  ["a project chat opened by its own link", { thread: "t" }, "t"],
  ["a Compare in a project", { project: "a", compare: "pair" }, null],
  ["an unsent Compare in a project", { project: "a", compare: "unsent" }, null],
  ["a project's page", { project: "a" }, null],
];
for (const [name, search, activeThreadId] of visits)
  test(`${name} keeps its project after a visit to another page`, async () => {
    const chat = openChat(search, { t: "a", pair: "a" });
    await chat.settle();
    chat.set({ activeThreadId });
    for (let visit = 0; visit < 2; visit += 1) {
      chat.leave();
      await chat.comeBack({ ...search });
      assert.deepEqual(chat.read(), { shown: "a", newChatsIn: "a", search });
    }
  });

test("leaving a project chat takes new chats out of the project until it is open again", async () => {
  const chat = openChat({ project: "a", thread: "t" }, { t: "a" });
  await chat.settle();
  chat.set({ activeThreadId: "t" });
  chat.leave();
  assert.equal(chat.read().newChatsIn, null);
});

test("a chat still replying keeps its project throughout", async () => {
  const chat = openChat({ project: "a", thread: "t" }, { t: "a" });
  await chat.settle();
  chat.set({ activeThreadId: "t", runningByThreadId: { t: true } } as Partial<State>);
  chat.leave();
  assert.equal(chat.read().newChatsIn, "a");
  await chat.comeBack();
  assert.deepEqual([chat.read().shown, chat.read().newChatsIn], ["a", "a"]);
});

test("coming back somewhere else follows the new address", async () => {
  for (const [to, project] of [
    [{ new: "x" }, null],
    [{}, null],
    [{ project: "b" }, "b"],
    [{ thread: "other" }, null],
  ] as [Search, string | null][]) {
    const chat = openChat({ project: "a", thread: "t" }, { t: "a", other: null });
    await chat.settle();
    chat.set({ activeThreadId: "t" });
    chat.leave();
    await chat.comeBack(to);
    assert.deepEqual([chat.read().shown, chat.read().newChatsIn], [project, project]);
  }
});

test("opening another chat from another page never shows the project left behind", async () => {
  for (const [to, first] of [
    [{ thread: "other" }, null],
    [{ compare: "plain" }, null],
    [{ thread: "t" }, "a"],
  ] as [Search, string | null][]) {
    const chat = openChat({ thread: "t" }, { t: "a", other: null, plain: null });
    await chat.settle();
    chat.set({ activeThreadId: "t" });
    chat.leave();
    const settled = chat.comeBack(to);
    assert.equal(chat.read().shown, first);
    await settled;
    assert.equal(chat.read().shown, first);
  }
});

test("a chat moved during the visit comes back in the project it moved to", async () => {
  for (const moved of ["b", null]) {
    const chat = openChat({ project: "a", thread: "t" }, { t: "a" });
    await chat.settle();
    chat.set({ activeThreadId: "t" });
    chat.leave();
    chat.rows.t = moved;
    await chat.comeBack();
    assert.deepEqual([chat.read().shown, chat.read().newChatsIn], [moved, moved]);
    assert.equal(chat.read().search.project ?? null, moved);
  }
});

test("moving the open chat still updates the page and its address", async () => {
  const chat = openChat({ project: "a", thread: "t" }, { t: "a" });
  await chat.settle();
  chat.set({ activeThreadId: "t" });
  chat.rows.t = "b";
  chat.set({ activeProjectId: "b" });
  await chat.settle();
  assert.deepEqual(chat.read(), {
    shown: "b",
    newChatsIn: "b",
    search: { project: "b", thread: "t" },
  });
});

test("a project lists its chats without reading what is in them", () => {
  const from = page.indexOf("function ProjectLanding({");
  const landing = page.slice(from, page.indexOf("\nfunction ", from + 1));
  assert.match(landing, /\{formatProjectChatDate\(item\.createdAt\)\}/);
  assert.doesNotMatch(landing, /ChatMessages/);
});
