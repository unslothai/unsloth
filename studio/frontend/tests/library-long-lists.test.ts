// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as zustand from "zustand";

import { installLocalStorageFake } from "./helpers/kit.ts";
import { loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

installLocalStorageFake();
const library = (path: string) => new URL(`../src/features/library/${path}`, import.meta.url);

type Item = { id: string; name: string; favorite: boolean; audio: { model: string } };
const item = (id: string, name = id): Item => ({ id, name, favorite: false, audio: { model: "m" } });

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
    "@/lib/object-url-cache": {},
    "./api": {
      errorMessage: String,
      getLibrary: async () => ({ items: answers.shift(), folders: [{ id: "f", name: "F" }] }),
    },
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

test("cards near the window are built at once, the others in order, a few in each idle moment", () => {
  const turns: (() => void)[] = [];
  const observers: { root: unknown; seen: Set<unknown>; report: (targets: unknown[]) => void }[] = [];
  Object.assign(globalThis, {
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
  const { buildLater } = loadWithStubs<{
    buildLater: (element: object, order: number, build: () => void) => () => void;
  }>(library("build-later.ts"), {
    react: { startTransition: (run: () => void) => run() },
    "@/lib/schedule-idle-task": {
      scheduleQuietIdleTask: (run: () => void) => {
        turns.push(run);
        return () => turns.splice(turns.indexOf(run), 1);
      },
    },
  });
  const built: number[] = [];
  const scroller = { overflowY: "auto", parentElement: null };
  const cards = Array.from({ length: 30 }, () => ({ parentElement: { parentElement: scroller } }));
  // Columns are filled one after the other, so cards do not arrive in the order they are shown.
  const order = (index: number) => (index % 2 === 0 ? index / 2 : 15 + (index - 1) / 2);
  const leave = cards.map((card, index) => buildLater(card, order(index), () => built.push(order(index))));
  assert.equal(observers.length, 1);
  assert.equal(observers[0].root, scroller);
  assert.equal(turns.length, 1);

  const shown = [cards[1], cards[3]];
  observers[0].report(shown);
  assert.deepEqual(built, [15, 16]);
  leave[0]();

  turns.shift()?.();
  assert.deepEqual(built.slice(2), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
  while (turns.length > 0) turns.shift()?.();
  assert.equal(built.length, 29);
  assert.equal(new Set(built).size, 29);
  assert.equal(observers[0].seen.size, 0);

  buildLater(cards[0], 0, () => built.push(-1))();
  assert.equal(turns.length, 0);
  assert.equal(built.length, 29);
});

/** Runs a component's hooks in plain objects: enough for providers, which only hold and hand on a value. */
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

test("cards keep one set of actions while the page redraws, and it runs the newest ones", () => {
  const react = providerReact({ value: null });
  const { LibraryActionsProvider } = loadWithStubs<{
    LibraryActionsProvider: (props: { value: object }) => {
      props: { value: { folders: object[]; openItem: (entry: string) => void } };
    };
  }>(library("actions-context.tsx"), { react, "react/jsx-runtime": stubJsxRuntime() });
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
