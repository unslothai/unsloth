// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

test("sidebar sections and folders retain independent collapse choices on reload", async (t) => {
  const entries = new Map<string, string>();
  const storageListeners: ((event: { key: string }) => void)[] = [];
  const previous = Object.getOwnPropertyDescriptor(globalThis, "window");
  Object.defineProperty(globalThis, "window", {
    configurable: true,
    value: {
      localStorage: {
        getItem: (key: string) => entries.get(key) ?? null,
        setItem: (key: string, value: string) => entries.set(key, value),
        removeItem: (key: string) => entries.delete(key),
      },
      addEventListener: (type: string, fn: (event: { key: string }) => void) => {
        if (type === "storage") storageListeners.push(fn);
      },
    },
  });
  t.after(() => {
    if (previous) Object.defineProperty(globalThis, "window", previous);
    else Reflect.deleteProperty(globalThis, "window");
  });
  const storeUrl = "../src/features/chat/stores/sidebar-collapse-store.ts";
  const { useSidebarCollapseStore: store } = await import(storeUrl) as typeof import(
    "../src/features/chat/stores/sidebar-collapse-store.ts"
  );

  assert.deepEqual(store.getState().collapsedKeys, []);
  const { setOpen } = store.getState();
  for (const key of ["recents", "projects", "project:demo", "section:demo"]) {
    setOpen(key, false);
  }
  setOpen("projects", true);
  setOpen("project:demo", false);

  const { useSidebarCollapseStore: reloaded } = await import(storeUrl + "?reload") as typeof import(
    "../src/features/chat/stores/sidebar-collapse-store.ts"
  );
  assert.deepEqual(reloaded.getState().collapsedKeys, ["recents", "project:demo", "section:demo"]);

  // Another window's write rehydrates this one, so a stale copy cannot overwrite it.
  entries.set("unsloth_sidebar_collapse", '{"state":{"collapsedKeys":["runs"]},"version":0}');
  for (const fn of storageListeners) fn({ key: "unsloth_sidebar_collapse" });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.deepEqual(store.getState().collapsedKeys, ["runs"]);

  reloaded.persist.clearStorage();
  await reloaded.persist.rehydrate();
  assert.deepEqual(reloaded.getState().collapsedKeys, []);
});

test("Reset all local preferences clears sidebar collapse choices", () => {
  const source = readFileSync(new URL("../src/features/settings/tabs/general-tab.tsx", import.meta.url), "utf8");
  const start = source.indexOf("const PREFS_KEYS");
  assert.ok(source.slice(start, source.indexOf("];", start)).includes('"unsloth_sidebar_collapse"'));
});
