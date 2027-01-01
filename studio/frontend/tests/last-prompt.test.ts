// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import * as accounts from "../src/lib/account-transition.ts";
import {
  BROWSER_ACCOUNT_KEY,
  transitionBrowserAccount,
} from "../src/lib/account-transition.ts";
import type * as KeptPrompts from "../src/hooks/use-kept-prompts.ts";
import { readLastPrompt, saveLastPrompt } from "../src/lib/last-prompt.ts";
import { open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

function withStorage(storage: unknown, run: () => void) {
  const prev = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  Object.defineProperty(globalThis, "localStorage", { value: storage, configurable: true });
  try {
    run();
  } finally {
    if (prev) Object.defineProperty(globalThis, "localStorage", prev);
    else delete (globalThis as { localStorage?: unknown }).localStorage;
  }
}

function memoryStorage() {
  const store = new Map<string, string>();
  return {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => void store.set(k, v),
  };
}

test("the last prompt survives a reload, per page and workflow", () => {
  withStorage(memoryStorage(), () => {
    assert.equal(readLastPrompt("images:edit"), "");
    saveLastPrompt("images:edit", "make it blue");
    assert.equal(readLastPrompt("images:edit"), "make it blue");
    assert.equal(readLastPrompt("images:create"), "");
  });
});

test("unavailable storage reads as nothing saved", () => {
  const broken = {
    getItem: () => {
      throw new Error("denied");
    },
    setItem: () => {
      throw new Error("denied");
    },
  };
  withStorage(broken, () => {
    saveLastPrompt("video", "x");
    assert.equal(readLastPrompt("video"), "");
  });
});

function accountBrowser(account: string) {
  const data = new Map([[BROWSER_ACCOUNT_KEY, account]]);
  const localStorage = {
    get length() {
      return data.size;
    },
    key: (index: number) => [...data.keys()][index] ?? null,
    getItem: (key: string) => data.get(key) ?? null,
    setItem: (key: string, value: string) => void data.set(key, value),
    removeItem: (key: string) => void data.delete(key),
  } as unknown as Storage;
  const browser = {
    localStorage,
    sessionStorage: { length: 0, key: () => null, removeItem: () => {} },
    indexedDB: {
      deleteDatabase: () => {
        const request = {} as IDBOpenDBRequest;
        queueMicrotask(() => request.onsuccess?.call(request, {} as IDBVersionChangeEvent));
        return request;
      },
    },
    location: { replace: () => {} },
  } as unknown as Window;
  return { browser, localStorage };
}

test("another account signing in does not see the previous account's prompts", async () => {
  const { browser, localStorage } = accountBrowser("alice");
  withStorage(localStorage, () => {
    saveLastPrompt("images:create", "alice's prompt");
    saveLastPrompt("images:draft:create", "alice's next prompt");
  });
  await transitionBrowserAccount("bob", "/images", () => {}, browser);
  withStorage(localStorage, () => {
    assert.equal(readLastPrompt("images:create"), "");
    assert.equal(readLastPrompt("images:draft:create", "never saved"), "never saved");
  });
});

test("the same account signing in again keeps its prompts", async () => {
  const { browser, localStorage } = accountBrowser("alice");
  withStorage(localStorage, () => saveLastPrompt("video", "alice's clip"));
  await transitionBrowserAccount("alice", "/video", () => {}, browser);
  withStorage(localStorage, () => {
    assert.equal(readLastPrompt("video"), "alice's clip");
  });
});

function openPage(start: Record<string, string>) {
  const timers = new Map<number, () => void>();
  const leaving = new Set<() => void>();
  let writes = 0;
  const window = {
    localStorage,
    setTimeout: (run: () => void, ms: number) => {
      assert.equal(ms, 400);
      timers.set(timers.size + 1, run);
      return timers.size;
    },
    clearTimeout: (id: number) => void timers.set(id, () => {}),
    addEventListener: (event: string, run: () => void) => {
      assert.equal(event, "pagehide");
      leaving.add(run);
    },
    removeEventListener: (_: string, run: () => void) => leaving.delete(run),
  };
  const { useKeptPrompts } = loadWithStubs<typeof KeptPrompts>(
    new URL("../src/hooks/use-kept-prompts.ts", import.meta.url),
    {
      react,
      "@/lib/account-transition": accounts,
      "@/lib/last-prompt": {
        saveLastPrompt: (key: string, text: string) => {
          writes++;
          saveLastPrompt(key, text);
        },
      },
    },
  );
  let prompts = start;
  let writing = false;
  const page = open(() => useKeptPrompts("images:draft:", prompts, writing));
  const shown = async () => {
    Object.assign(globalThis, { window });
    await page.settle();
  };
  return {
    shown,
    show: async (next: Record<string, string>, ideas = false) => {
      prompts = { ...prompts, ...next };
      writing = ideas;
      await shown();
    },
    after: () => {
      for (const run of timers.values()) run();
      timers.clear();
    },
    hide: () => {
      for (const run of leaving) run();
    },
    close: page.close,
    writes: () => writes,
  };
}

function withPageStorage(run: () => Promise<void>, storage: unknown = memoryStorage()) {
  return async () => {
    const prev = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
    Object.defineProperty(globalThis, "localStorage", { value: storage, configurable: true });
    try {
      await run();
    } finally {
      if (prev) Object.defineProperty(globalThis, "localStorage", prev);
      else delete (globalThis as { localStorage?: unknown }).localStorage;
    }
  };
}

const draft = (id: string) => readLastPrompt(`images:draft:${id}`, "never saved");

test("typed text is kept once it rests or the page closes, and a cleared box stays cleared", withPageStorage(async () => {
  const page = openPage({ create: "drawn", edit: "" });
  await page.shown();
  for (const text of ["a", "a r", "a red", "a red house"]) await page.show({ create: text });
  assert.equal(page.writes(), 0, "nothing is written while typing");
  page.after();
  assert.equal(draft("create"), "a red house");
  assert.equal(draft("edit"), "never saved");
  assert.equal(page.writes(), 1);
  await page.show({ create: "" });
  page.hide();
  assert.equal(draft("create"), "");
  page.hide();
  assert.equal(page.writes(), 2);
}));

test("an untouched tab leaves what another tab kept", withPageStorage(async () => {
  const idle = openPage({ create: "old" });
  await idle.shown();
  const used = openPage({ create: "old" });
  await used.shown();
  await used.show({ create: "new" });
  used.hide();
  idle.after();
  idle.hide();
  assert.equal(draft("create"), "new");
}));

test("text that Ideas is writing is kept only when it is finished", withPageStorage(async () => {
  const page = openPage({ create: "" });
  await page.shown();
  await page.show({ create: "my words" });
  await page.show({}, true);
  assert.equal(draft("create"), "my words", "the words it starts from are safe at once");
  await page.show({ create: "A hou" }, true);
  page.after();
  page.hide();
  assert.equal(draft("create"), "my words");
  await page.show({ create: "A house at dusk" }, false);
  page.after();
  assert.equal(draft("create"), "A house at dusk");
}));

test("text typed just before another account signs in is not written back", async () => {
  for (const leave of ["after", "hide", "close"] as const) {
    const { browser, localStorage } = accountBrowser("alice");
    await withPageStorage(async () => {
      const page = openPage({ create: "" });
      await page.shown();
      await page.show({ create: "alice's words" });
      await transitionBrowserAccount("bob", "/images", () => {}, browser);
      page[leave]();
      assert.equal(draft("create"), "never saved", leave);
    }, localStorage)();
  }
});

test("text that is stored while the switch still deletes databases does not stay", async () => {
  const { browser, localStorage } = accountBrowser("alice");
  await withPageStorage(async () => {
    const page = openPage({ create: "" });
    await page.shown();
    await page.show({ create: "alice's words" });
    const switched = transitionBrowserAccount("bob", "/images", () => {}, browser, () => Promise.resolve());
    const { deleteDatabase } = browser.indexedDB;
    browser.indexedDB.deleteDatabase = (name) => {
      page.hide();
      return deleteDatabase(name);
    };
    await switched;
    assert.equal(draft("create"), "never saved");
  }, localStorage)();
});
