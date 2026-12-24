// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { reloadOnceForMissingFiles } from "../src/lib/reload-missing-files.ts";

/** One load of the page in a tab whose session storage is `stored`. */
function load(stored: Map<string, string>) {
  const page = Object.assign(new EventTarget(), {
    reloads: 0,
    started: () => {},
    setTimeout: (done: () => void) => {
      page.started = done;
    },
    sessionStorage: {
      getItem: (key: string) => stored.get(key) ?? null,
      setItem: (key: string, value: string) => void stored.set(key, value),
      removeItem: (key: string) => void stored.delete(key),
    },
    location: { reload: () => void page.reloads++ },
  });
  reloadOnceForMissingFiles(page as unknown as Window);
  const lose = () => !page.dispatchEvent(new Event("vite:preloadError", { cancelable: true }));
  return { page, lose };
}

test("files lost at the start load the page once more, however many are lost", () => {
  const { page, lose } = load(new Map());
  assert.deepEqual([lose(), lose(), page.reloads], [true, true, 1]);
});

test("a file that is missing for good does not reload the page again", () => {
  const stored = new Map<string, string>();
  load(stored).lose();
  const { page, lose } = load(stored);
  assert.deepEqual([lose(), page.reloads], [false, 0]);
  page.started();
  assert.equal(stored.size, 0);
});

test("a page in use is never reloaded", () => {
  const { page, lose } = load(new Map());
  page.started();
  assert.deepEqual([lose(), page.reloads], [false, 0]);
});
