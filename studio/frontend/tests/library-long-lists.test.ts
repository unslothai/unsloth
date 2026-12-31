// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as zustand from "zustand";

import { keepUnchanged } from "../src/lib/keep-unchanged.ts";
import { settleEach, takeTurns } from "../src/lib/settle-each.ts";
import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";
import { loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

installLocalStorageFake();
const library = (path: string) => new URL(`../src/features/library/${path}`, import.meta.url);

type Item = { id: string; name: string; favorite: boolean; audio: { model: string } };
const item = (id: string, name = id): Item => ({ id, name, favorite: false, audio: { model: "m" } });

test("objects that are the same already are not turned into text to compare them", () => {
  let written = 0;
  const same = { id: "a", toJSON: () => ++written };
  const rows = [same];
  assert.equal(keepUnchanged([same], rows), rows);
  assert.equal(written, 0);
});

test("a refresh keeps the object of every file that did not change", async () => {
  const answers = [
    [item("a"), item("b"), item("c")],
    [item("a"), item("b"), item("c")],
    [item("a"), item("b", "renamed"), item("c")],
    [item("c"), item("a")],
  ];
  const { useLibraryStore } = loadWithStubs<{
    useLibraryStore: zustand.StoreApi<{ items: Item[]; folders: object[]; refresh: () => Promise<void> }>;
  }>(library("store.ts"), {
    zustand,
    "@/features/auth": { AUTH_SESSION_CLEARED_EVENT: "signed-out", getAuthSessionEpoch: () => 0 },
    "@/features/chat": {},
    "@/features/model-picker": {},
    "@/i18n": {},
    "@/lib/gallery-flags": {},
    "@/lib/keep-unchanged": { keepUnchanged },
    "@/lib/settle-each": { settleEach, takeTurns },
    "@/lib/object-url-cache": {},
    "./api": {
      errorMessage: String,
      getLibrary: async () => ({ items: answers.shift(), folders: [{ id: "f", name: "F" }] }),
    },
    "./audio-playback": {},
    "./favorites-store": {
      useLibraryFavoritesStore: {
        getState: () => ({ begin: () => ({}), adopt: (_: unknown, ids: unknown) => ids }),
      },
    },
  });
  const refresh = async () => {
    await useLibraryStore.getState().refresh();
    return useLibraryStore.getState();
  };
  const first = await refresh();
  const same = await refresh();
  assert.equal(same.items, first.items);
  assert.equal(same.folders, first.folders);

  const renamed = await refresh();
  assert.equal(renamed.items[0], first.items[0]);
  assert.equal(renamed.items[1].name, "renamed");
  assert.equal(renamed.items[2], first.items[2]);

  const fewer = await refresh();
  assert.deepEqual(fewer.items.map((entry) => entry.id), ["c", "a"]);
  assert.equal(fewer.items[0], first.items[2]);
});

test("cards near the window are built at once, the others in order, a few in each idle moment, each list by itself", () => {
  const turns: (() => void)[] = [];
  const observers: { root: unknown; seen: Set<unknown>; report: (targets: unknown[]) => void }[] = [];
  Object.assign(globalThis, {
    window: Object.assign(globalThis.window ?? {}, { innerHeight: 900 }),
    getComputedStyle: (element: { overflowY?: string }) => ({ overflowY: element.overflowY ?? "visible" }),
    IntersectionObserver: class {
      root: unknown;
      seen = new Set<unknown>();
      report: (targets: unknown[]) => void;
      constructor(callback: (entries: object[]) => void, options: { root: unknown }) {
        this.root = options.root;
        this.report = (targets) => callback(targets.map((target) => ({ isIntersecting: true, target })));
        observers.push(this);
      }
      observe(target: unknown) {
        this.seen.add(target);
      }
      unobserve(target: unknown) {
        this.seen.delete(target);
      }
      disconnect() {
        this.seen.clear();
      }
    },
  });
  const { buildLater, buildBeside, buildEnd } = loadWithStubs<{
    buildLater: (element: object, order: number, show: (stage: string) => void, turn?: string | null) => () => void;
    buildBeside: (element: object) => void;
    buildEnd: (list: object) => void;
  }>(new URL("../src/lib/build-later.ts", import.meta.url), {
    react: { startTransition: (run: () => void) => run() },
    "react-dom": { flushSync: (run: () => void) => run() },
    "./schedule-idle-task": {
      scheduleQuietIdleTask: (run: () => void) => {
        turns.push(run);
        return () => turns.splice(turns.indexOf(run), 1);
      },
    },
  });
  const built: number[] = [];
  type Card = { parentElement: { parentElement: object }; getBoundingClientRect: () => object };
  const at = (top: number) => () => ({ top, bottom: top + 200 });
  const list = () => {
    const self = {
      overflowY: "auto",
      parentElement: null,
      contains: (element: Card) => element.parentElement.parentElement === self,
    };
    return self;
  };
  const scroller = list();
  const card = (): Card => ({ parentElement: { parentElement: scroller }, getBoundingClientRect: at(5000) });
  const cards = Array.from({ length: 80 }, card);
  const order = (index: number) => (index % 2 === 0 ? index / 2 : 40 + (index - 1) / 2);
  const leave = cards.map((each, index) => buildLater(each, order(index), () => built.push(order(index))));
  assert.equal(observers.length, 1);
  assert.equal(observers[0].root, scroller);
  assert.equal(turns.length, 1);

  const shown = [cards[1], cards[3]];
  observers[0].report(shown);
  assert.deepEqual(built, [40, 41]);
  leave[0]();

  turns.shift()?.();
  assert.deepEqual(built.slice(2), Array.from({ length: 36 }, (_, index) => index + 1));
  while (turns.length > 0) turns.shift()?.();
  assert.equal(built.length, 79);
  assert.equal(new Set(built).size, 79);
  assert.equal(observers[0].seen.size, 0);

  buildLater(cards[0], 0, () => built.push(-1))();
  assert.equal(turns.length, 0);
  assert.equal(built.length, 79);

  built.length = 0;
  const rows = Array.from({ length: 100 }, card);
  const texts: number[] = [];
  const row = (index: number) => (stage: string) => void (stage === "text" ? texts : built).push(index);
  rows.forEach((each, index) => buildLater(each, index, row(index), "text"));
  while (turns.length > 0) turns.shift()?.();
  assert.deepEqual([texts.length, built.length], [100, 0], "idle time gives rows their text; they are built once near");
  observers.at(-1)?.report([rows[30]]);
  assert.deepEqual(built, [30]);

  buildLater({ ...card(), getBoundingClientRect: at(300) }, 500, () => built.push(500));
  assert.deepEqual(built.splice(1), [500], "a card on screen is there before the paint");

  const measured: string[] = [];
  const inPart = (partTop: number, name: string) => ({
    parentElement: {
      parentElement: scroller,
      checkVisibility: () => true,
      getBoundingClientRect: at(partTop),
    },
    checkVisibility: () => false,
    getBoundingClientRect: () => {
      measured.push(name);
      return at(300)();
    },
  });
  buildLater(inPart(5000, "far"), 501, () => built.push(501), null)();
  buildLater(inPart(100, "near"), 502, () => built.push(502));
  assert.deepEqual(measured, ["near"], "a row in a far part the browser skips is not laid out to find its place");
  assert.deepEqual(built.splice(1), [502]);

  const over = list();
  const above = Array.from({ length: 30 }, (_, index) => {
    const each: Card = { ...card(), parentElement: { parentElement: over } };
    buildLater(each, index, () => built.push(1000 + index), null);
    return each;
  });
  assert.equal(observers.at(-1)?.root, over, "a list that opens over a waiting one has its own scroller");
  observers.at(-1)?.report([above[2]]);
  buildBeside({ previousElementSibling: null, nextElementSibling: rows[31] });
  assert.equal(built.pop(), 31, "the next row is there for a held arrow key");
  buildEnd(scroller);
  assert.deepEqual(built.slice(1), [1002, ...Array.from({ length: 60 }, (_, index) => index + 40)]);
});

test("callers that ask for the chat list at the same moment share one answer, later ones ask again", async () => {
  const asked: string[] = [];
  const { listChatThreads } = loadWithStubs<{
    listChatThreads: (args?: { includeArchived?: boolean }) => Promise<{ id: string }[]>;
  }>(
    new URL("../src/features/chat/api/chat-api.ts", import.meta.url),
    new Proxy(
      {
        "@/features/auth": {
          authFetch: async (url: string) => {
            asked.push(url);
            return { ok: true, status: 200, json: async () => ({ threads: [{ id: `answer ${asked.length}` }] }) };
          },
        },
        "../utils/openapi-support": { readAdvertisedPatchGuards: () => null },
      } as Record<string, unknown>,
      { has: () => true, get: (stubs, name: string) => stubs[name] ?? {} },
    ),
  );
  const all = { includeArchived: true };
  const [first, second, other] = await Promise.all([
    listChatThreads(all),
    listChatThreads(all),
    listChatThreads(),
  ]);
  assert.deepEqual(asked, ["/api/chat/threads?include_archived=true", "/api/chat/threads"]);
  assert.deepEqual(first, second);
  assert.notEqual(first, second);
  assert.equal(other.length, 1);
  await listChatThreads(all);
  assert.equal(asked.length, 3);
});

function providerReact(context: { value: unknown }) {
  const slots: { value: unknown; deps?: unknown[] }[] = [];
  let at = 0;
  const slot = (first: () => unknown) => (slots[at++] ??= { value: first() });
  const changed = (entry: { deps?: unknown[] }, deps: unknown[]) => {
    const same = entry.deps?.every((dep, index) => Object.is(dep, deps[index]));
    entry.deps = deps;
    return !same;
  };
  return {
    startRender: () => {
      at = 0;
    },
    createContext: () => ({ Provider: "Provider" }),
    useContext: () => context.value,
    useState: (first: () => unknown) => [slot(first).value],
    useRef: (current: unknown) => slot(() => ({ current })).value,
    useLayoutEffect: (run: () => void, deps: unknown[]) => {
      if (changed(slot(() => undefined), deps)) run();
    },
    useMemo: (make: () => unknown, deps: unknown[]) => {
      const entry = slot(() => undefined);
      if (changed(entry, deps)) entry.value = make();
      return entry.value;
    },
    useSyncExternalStore: (subscribe: (listener: () => void) => void, read: () => unknown) => {
      let last = read();
      subscribe(() => {
        if (read() !== last) {
          last = read();
          redraws.push(last);
        }
      });
      return last;
    },
  };
}
const redraws: unknown[] = [];

test("a click on a card redraws that card, not the ones beside it", () => {
  const context: { value: unknown } = { value: null };
  const react = providerReact(context);
  const { CardSelectionProvider, useCardSelection } = loadWithStubs<{
    CardSelectionProvider: (props: { value: object }) => { props: { value: unknown } };
    useCardSelection: (key: string) => { selected: boolean; selecting: boolean; toggle: (range?: boolean) => void } | null;
  }>(library("components/card-selection.tsx"), { react, "react/jsx-runtime": stubJsxRuntime() });
  assert.equal(useCardSelection("a"), null);

  const toggled: unknown[] = [];
  const select = (name: string, ...keys: string[]) => {
    react.startRender();
    const value = { selection: new Set(keys), toggle: (...args: unknown[]) => toggled.push([name, ...args]) };
    context.value = CardSelectionProvider({ value }).props.value;
  };
  select("first", "a");
  const a = useCardSelection("a");
  const b = useCardSelection("b");
  assert.deepEqual([a?.selected, a?.selecting, b?.selected, b?.selecting], [true, true, false, true]);
  redraws.length = 0;
  select("second", "a", "c");
  assert.deepEqual(redraws, []);
  select("third", "a", "b");
  assert.deepEqual(redraws, [true]);
  a?.toggle(true);
  assert.deepEqual(toggled, [["third", "a", true]]);
});

const steadyActions = (react: object) =>
  loadWithStubs<object>(new URL("../src/hooks/use-steady-actions.ts", import.meta.url), { react });

test("chat rows keep one set of actions until their data changes, and it runs the newest ones", () => {
  const react = providerReact({ value: null });
  const own: Record<string, unknown> = {
    react: { ...react, memo: (component: unknown) => component },
    "react/jsx-runtime": stubJsxRuntime(),
    "@/hooks/use-steady-actions": steadyActions(react),
  };
  const nothing = new Proxy({}, { has: () => true, get: () => () => "" });
  const { ChatsActionsProvider } = loadWithStubs<{
    ChatsActionsProvider: (props: { value: object; clock: string }) => {
      props: {
        value: { pinned: Set<string>; open: (chat: string) => void };
        children: { props: { value: string } };
      };
    };
  }>(
    library("chats/chats-items.tsx"),
    new Proxy(own, { has: () => true, get: (stubs, name: string) => stubs[name] ?? nothing }),
  );
  const opened: string[] = [];
  const pinned = new Set(["a"]);
  let dates = "";
  const provide = (name: string, pins: Set<string>, clock = "12:00") => {
    react.startRender();
    const value = { pinned: pins, dateField: "modified", open: (chat: string) => opened.push(`${name} ${chat}`) };
    const { props } = ChatsActionsProvider({ value, clock });
    dates = props.children.props.value;
    return props.value;
  };
  const first = provide("first", pinned);
  assert.equal(provide("second", pinned), first, "a typed letter or a click elsewhere on the page");
  first.open("chat");
  assert.deepEqual(opened, ["second chat"]);
  assert.equal(provide("second", pinned, "12:01"), first, "a new minute");
  assert.equal(dates, "12:01", "the dates follow the minute");

  const pinnedMore = new Set(["a", "b"]);
  const changed = provide("third", pinnedMore);
  assert.notEqual(changed, first);
  assert.equal(changed.pinned, pinnedMore);
  provide("fourth", pinnedMore);
  first.open("chat");
  assert.equal(opened.at(-1), "fourth chat", "a row that was not drawn again runs the newest action too");
});

test("a chat history event that changed nothing keeps the list, and one changed chat keeps the others", async () => {
  type Thread = { id: string; title: string; createdAt: number; archived?: boolean };
  const thread = (id: string, title = id, archived = false): Thread => ({ id, title, createdAt: 1, archived });
  const answers = [
    [thread("a"), thread("b"), thread("z", "z", true)],
    [thread("a"), thread("b"), thread("z", "z", true)],
    [thread("a"), thread("b", "renamed"), thread("z", "z", true)],
  ];
  let state: unknown;
  const effects: (() => void)[] = [];
  const listeners: (() => void)[] = [];
  const timeout = globalThis.setTimeout;
  const windowBefore = globalThis.window;
  Object.assign(globalThis, { window: { addEventListener: (_: string, run: () => void) => listeners.push(run) } });
  const nothing = new Proxy({}, { has: () => true, get: () => () => undefined });
  const own: Record<string, unknown> = {
    react: {
      useEffect: (run: () => void) => void effects.push(run),
      useState: (first: unknown) =>
        typeof first === "object"
          ? [(state ??= first), (next: (before: unknown) => unknown) => (state = next(state))]
          : [first, () => undefined],
    },
    "@/lib/keep-unchanged": { keepUnchanged },
    "../api/chat-api": { CHAT_HISTORY_UPDATED_EVENT: "chat-history" },
    "../utils/chat-history-storage": { listStoredChatThreads: async () => answers.shift() },
    "../utils/repair-legacy-chat-titles": { repairLegacyChatTitles: async () => undefined },
  };
  const { useChatSidebarItems: sidebarItems } = loadWithStubs<{
    useChatSidebarItems: (options: object) => { items: Thread[]; archivedItems: Thread[] };
  }>(
    new URL("../src/features/chat/hooks/use-chat-sidebar-items.ts", import.meta.url),
    new Proxy(own, { has: () => true, get: (stubs, name: string) => stubs[name] ?? nothing }),
  );
  const read = () => sidebarItems({ requireMessages: false });
  const settle = () => new Promise((resolve) => timeout(resolve, 350));
  try {
    read();
    effects[0]();
    await settle();
    const first = read();
    assert.deepEqual(first.items.map((chat) => chat.id), ["a", "b"]);
    const before = state;
    listeners[0]();
    await settle();
    assert.equal(state, before, "nothing to draw again");
    listeners[0]();
    await settle();
    const renamed = read();
    assert.equal(renamed.items[1].title, "renamed");
    assert.equal(renamed.items[0], first.items[0]);
    assert.equal(renamed.archivedItems, first.archivedItems);
  } finally {
    Object.assign(globalThis, { window: windowBefore });
  }
});

test("cards keep one set of actions while the page redraws, and it runs the newest ones", () => {
  const react = providerReact({ value: null });
  const { LibraryActionsProvider } = loadWithStubs<{
    LibraryActionsProvider: (props: { value: object }) => {
      props: { value: { folders: object[]; openItem: (entry: string) => void } };
    };
  }>(library("actions-context.tsx"), {
    react,
    "react/jsx-runtime": stubJsxRuntime(),
    "@/hooks/use-steady-actions": steadyActions(react),
  });
  const opened: string[] = [];
  const folders: object[] = [];
  const provide = (name: string, list: object[]) => {
    react.startRender();
    const value = { folders: list, openItem: (entry: string) => opened.push(`${name} ${entry}`) };
    return LibraryActionsProvider({ value }).props.value;
  };
  const first = provide("first", folders);
  assert.equal(provide("second", folders), first);
  first.openItem("file");
  assert.deepEqual(opened, ["second file"]);
  const moved = provide("third", [{}]);
  assert.notEqual(moved, first);
  assert.equal(moved.folders.length, 1);
});

test("ticking a card or opening a tab does not go through every other card again", () => {
  const page = readSrc("features/library/library-page.tsx");
  assert.match(page, /const itemsGrid = useMemo\(/);
  assert.match(page, /\[visibleItems, pictureGrid, day\]/);
  assert.match(page, /const selectedTargets = useMemo\(/);
  assert.match(page, /const selectedFiles = useMemo\(/);
  assert.match(page, /useLibrarySettingsStore\(useShallow\(\(s\) => \(\{ \.\.\.s, lastTab: null \}\)\)\)/);
  const list = readSrc("features/library/components/library-list.tsx");
  assert.match(list, /const ItemRow = memo\(/);
  assert.match(list, /day=\{day\}/, "a row drawn yesterday is dated again");
});

test("a letter typed in a note copies the text only where a document is drawn from it", () => {
  const preview = readSrc("features/library/components/library-preview.tsx");
  assert.match(preview, /const documentDraft = body === "document" \? draft : null;/);
  assert.match(preview, /new Blob\(\[documentDraft\]\)/);
  assert.doesNotMatch(preview, /new Blob\(\[draft\]\)/);
});
