// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

type ApiBase = typeof import("../src/lib/api-base.ts");

async function inWindow(label: string, stored: Map<string, string>) {
  let changed = () => {};
  const globals = globalThis as Record<string, unknown>;
  globals.window = {
    location: { protocol: "tauri:", href: "tauri://localhost/chat" },
    __TAURI_INTERNALS__: { metadata: { currentWebview: { label } } },
    addEventListener: (_type: string, listener: (event: { key: string }) => void) => {
      changed = () => listener({ key: "unsloth_desktop_port" });
    },
  };
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: (key: string) => stored.get(key) ?? null,
      setItem: (key: string, value: string) => void stored.set(key, value),
    },
  });
  const api = (await import(`../src/lib/api-base.ts?${label}`)) as ApiBase;
  return { api, changed: () => changed() };
}

test("a chat window is the web app on the main window's backend port, and follows it", async () => {
  const stored = new Map<string, string>();
  const main = await inWindow("main", stored);
  main.api.setApiBase(8890);
  const { api, changed } = await inWindow("chat-1", stored);
  assert.deepEqual(
    [main.api.isTauri, main.api.isChatWindow, api.isTauri, api.isChatWindow, api.inDesktopApp],
    [true, false, false, true, true],
  );
  assert.equal(api.getApiBase(), "http://127.0.0.1:8890");
  main.api.setApiBase(8891);
  changed();
  assert.equal(api.getApiBase(), "http://127.0.0.1:8891");
});
