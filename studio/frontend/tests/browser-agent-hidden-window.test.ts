// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

// The desktop app, before api-base.ts looks for it.
const page = { hidden: false, documentElement: { classList: { contains: () => false } }, querySelectorAll: () => [{}] };
const nothing = () => undefined;
const saved = new Map<string, string>();
Object.assign(globalThis, {
  document: page,
  getComputedStyle: () => ({ getPropertyValue: () => "" }),
  matchMedia: () => ({ matches: false }),
  localStorage: { getItem: (k: string) => saved.get(k) ?? null, setItem: (k: string, v: string) => void saved.set(k, v), removeItem: (k: string) => void saved.delete(k) },
  window: Object.assign(globalThis, { __TAURI_INTERNALS__: {}, addEventListener: nothing, removeEventListener: nothing, location: { href: "http://tauri.localhost/" } }),
});
register("./helpers/browser-executor-resolver.mjs", import.meta.url);
const { runBrowserAction } = await import("../src/features/browser/agent/executor.ts");
const { useBrowserStore } = await import("../src/features/browser/store.ts");

const globals = globalThis as Record<string, unknown>;
let next = 0;

async function act(op: string, fields: Record<string, unknown> = {}): Promise<{ of: string[]; error?: string }> {
  const of: string[] = [];
  let error: string | undefined;
  globals.__shots = of;
  globals.__authFetch = async (_url: string, init: { body: string }) => {
    error = JSON.parse(init.body).result.error;
    return new Response(null, { status: 200 });
  };
  await runBrowserAction(
    { id: `h${next++}`, sessionId: "s", op, direction: "down", policy: { allowedDomains: ["example.com"], blockedDomains: [] }, ...fields },
    { runKey: "r", userText: "open https://example.com/" },
  );
  return { of, error };
}

useBrowserStore.subscribe(({ tabs }) => {
  for (const tab of tabs) if (tab.loading) queueMicrotask(() => useBrowserStore.getState().updateTab(tab.id, { loading: false }));
});

test("the agent captures a web page itself while the window is minimised, and the panel while it is on screen", async () => {
  globals.__native = true;
  globals.__callNative = async () => ({ installed: true, result: { ok: true, text: "x", links: [], requests: 0, quietMs: 1000 } });
  assert.equal((await act("navigate", { url: "https://example.com/" })).error, undefined);
  assert.deepEqual((await act("screenshot")).of, ["panel"]);
  page.hidden = true;
  assert.deepEqual((await act("screenshot")).of, ["page"]);
});

test("a file opened in the tab of a web page is captured in the panel while the window is minimised", async () => {
  page.hidden = true;
  const { tabs, activeTabId } = useBrowserStore.getState();
  const tab = tabs.find(({ id }) => id === activeTabId)!;
  useBrowserStore.getState().updateTab(tab.id, { history: [{ kind: "file", name: "a.txt", fileId: "none" }], index: 0 } as never);
  assert.deepEqual((await act("screenshot")).of, ["panel"]);
});
