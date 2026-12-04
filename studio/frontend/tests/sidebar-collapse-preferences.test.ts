// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

test("sidebar sections and folders retain independent collapse choices on reload", async (t) => {
  const entries = new Map<string, string>();
  const previous = Object.getOwnPropertyDescriptor(globalThis, "window");
  Object.defineProperty(globalThis, "window", {
    configurable: true,
    value: {
      localStorage: {
        getItem: (key: string) => entries.get(key) ?? null,
        setItem: (key: string, value: string) => entries.set(key, value),
        removeItem: (key: string) => entries.delete(key),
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

  // A cleared preference returns to the expanded default.
  reloaded.persist.clearStorage();
  await reloaded.persist.rehydrate();
  assert.deepEqual(reloaded.getState().collapsedKeys, []);
});
