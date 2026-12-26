// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import test from "node:test";

type Handler = (event: { payload: boolean }) => void;
const app = {
  heard: new Set<Handler>(),
  answer: (_covered: boolean): void => undefined,
};
const g = globalThis as Record<string, unknown>;
g.__app = app;
const js = (code: string) => `data:text/javascript,${encodeURIComponent(code)}`;
const STUBS: Record<string, string> = {
  "@/lib/api-base": js("export const isTauri = true;"),
  "@tauri-apps/api/event": js(
    "export const listen = async (_, fn) => { __app.heard.add(fn); return () => __app.heard.delete(fn); };",
  ),
  "@tauri-apps/api/core": js(
    "export const invoke = () => new Promise((resolve) => { __app.answer = resolve; });",
  ),
};
registerHooks({
  resolve: (specifier, context, next) =>
    specifier in STUBS
      ? { url: STUBS[specifier], shortCircuit: true }
      : next(specifier, context),
});
Object.defineProperty(globalThis, "navigator", {
  configurable: true,
  value: { userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64)" },
});
g.document = {
  addEventListener: () => undefined,
  removeEventListener: () => undefined,
};

const { followWindowCover } = await import(
  "../src/features/holiday/window-cover.ts"
);
const { holidayHeld } = await import("../src/features/holiday/hold.ts");
const settle = () => new Promise((resolve) => setTimeout(resolve, 20));
const tell = (payload: boolean) => {
  for (const fn of app.heard) {
    fn({ payload });
  }
};

test("a page that loads while covered holds until the window is in sight, and never after it stops following", async () => {
  const stop = followWindowCover();
  await settle();
  app.answer(true);
  await settle();
  assert.equal(holidayHeld(), true);
  tell(false);
  assert.equal(holidayHeld(), false);
  tell(true);
  assert.equal(holidayHeld(), true);
  stop();
  assert.equal(holidayHeld(), false);
  assert.equal(app.heard.size, 0);
});

test("an answer older than the last event does not hold a window that is in sight again", async () => {
  const stop = followWindowCover();
  await settle();
  tell(false);
  app.answer(true);
  await settle();
  assert.equal(holidayHeld(), false);
  stop();
});
