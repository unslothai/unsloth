// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

type ApiBase = typeof import("../src/lib/api-base.ts");

async function inWindow(label: string, port: string | null) {
  const stored = new Map(port ? [["unsloth_desktop_port", port]] : []);
  const listeners: ((event: { key: string }) => void)[] = [];
  const globals = globalThis as Record<string, unknown>;
  globals.window = {
    location: { protocol: "tauri:", href: "tauri://localhost/chat" },
    __TAURI_INTERNALS__: { metadata: { currentWebview: { label } } },
    addEventListener: (
      _type: string,
      listener: (event: { key: string }) => void,
    ) => listeners.push(listener),
  };
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: (key: string) => stored.get(key) ?? null,
      setItem: (key: string, value: string) => void stored.set(key, value),
    },
  });
  const api = (await import(`../src/lib/api-base.ts?${label}`)) as ApiBase;
  return {
    api,
    stored,
    changed: () => {
      for (const listener of listeners)
        listener({ key: "unsloth_desktop_port" });
    },
  };
}

test("the main window is the desktop shell and leaves the backend's port for the others", async () => {
  const { api, stored } = await inWindow("main", null);
  assert.deepEqual(
    [api.isTauri, api.isChatWindow, api.inDesktopApp],
    [true, false, true],
  );
  api.setApiBase(8890);
  assert.equal(stored.get("unsloth_desktop_port"), "8890");
});

test("a chat window is the web app on that port, and follows it when the backend moves", async () => {
  const { api, stored, changed } = await inWindow("chat-1", "8890");
  assert.deepEqual(
    [api.isTauri, api.isChatWindow, api.inDesktopApp],
    [false, true, true],
  );
  assert.equal(api.getApiBase(), "http://127.0.0.1:8890");
  stored.set("unsloth_desktop_port", "8891");
  changed();
  assert.equal(api.getApiBase(), "http://127.0.0.1:8891");
});
