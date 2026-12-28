// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { createContext, runInContext } from "node:vm";

import { readText } from "./helpers/kit.ts";

const SCRIPT = readText("../public/missing-files-boot.js");

/** One load of the page in a tab whose session storage is `stored`. */
function load(stored: Map<string, string>) {
  const listeners = new Map<string, (event: unknown) => void>();
  const page = { reloads: 0, inUse: () => {} };
  runInContext(
    SCRIPT,
    createContext({
      addEventListener: (type: string, run: (event: unknown) => void) => listeners.set(type, run),
      setTimeout: (done: () => void) => {
        page.inUse = done;
      },
      sessionStorage: {
        getItem: (key: string) => stored.get(key) ?? null,
        setItem: (key: string, value: string) => void stored.set(key, value),
        removeItem: (key: string) => void stored.delete(key),
      },
      location: { reload: () => void page.reloads++ },
    }),
  );
  const send = (type: string, target?: object) => {
    let handled = false;
    listeners.get(type)?.({ target, preventDefault: () => (handled = true) });
    return handled;
  };
  return {
    page,
    loseLazyPart: () => send("vite:preloadError"),
    loseAppFile: () => send("error", { type: "module" }),
    send,
  };
}

test("the page loads it before the app", () => {
  const html = readText("../index.html");
  assert.ok(html.indexOf('src="/missing-files-boot.js"') > 0);
  assert.ok(html.indexOf('src="/missing-files-boot.js"') < html.indexOf('type="module"'));
});

test("files lost at the start load the page once more, however many are lost", () => {
  for (const first of ["loseLazyPart", "loseAppFile"] as const) {
    const tab = load(new Map());
    assert.deepEqual([tab[first](), tab.loseLazyPart(), tab.page.reloads], [true, true, 1]);
  }
});

test("a lost stylesheet of the app loads the page once more", () => {
  const tab = load(new Map());
  assert.deepEqual([tab.send("error", { rel: "stylesheet" }), tab.page.reloads], [true, 1]);
});

test("a slow reload keeps the mark, so it stays the only one", () => {
  const stored = new Map<string, string>();
  const tab = load(stored);
  tab.loseAppFile();
  tab.page.inUse();
  assert.equal(stored.size, 1);
});

test("a page someone types in is not reloaded", () => {
  const tab = load(new Map());
  tab.send("input");
  assert.deepEqual([tab.loseLazyPart(), tab.page.reloads], [false, 0]);
});

test("files lost because the page is being left do not reload it", () => {
  const stored = new Map<string, string>();
  const tab = load(stored);
  tab.send("beforeunload");
  assert.deepEqual([tab.loseLazyPart(), tab.loseAppFile(), tab.page.reloads], [false, false, 0]);
  assert.equal(stored.size, 0);
});

test("a file that is missing for good does not reload the page again", () => {
  const stored = new Map<string, string>();
  load(stored).loseAppFile();
  const again = load(stored);
  assert.deepEqual([again.loseAppFile(), again.loseLazyPart(), again.page.reloads], [false, false, 0]);
  again.page.inUse();
  assert.equal(stored.size, 0);
});

test("a page in use, an error in code and a script of a browser extension reload nothing", () => {
  const tab = load(new Map());
  for (const target of [undefined, {}, { type: "" }, { rel: "modulepreload" }]) tab.send("error", target);
  tab.page.inUse();
  assert.deepEqual([tab.loseLazyPart(), tab.loseAppFile(), tab.page.reloads], [false, false, 0]);
});
