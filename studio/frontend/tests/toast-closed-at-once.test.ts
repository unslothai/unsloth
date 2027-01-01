// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { after } from "node:test";

import { toast as direct } from "sonner";

import { createSsrServer } from "./helpers/vite-ssr.ts";

let waiting: (() => void)[] = [];
Object.assign(globalThis, {
  requestAnimationFrame: (callback: () => void) => waiting.push(callback),
  cancelAnimationFrame: () => undefined,
});
const frame = () => {
  const due = waiting;
  waiting = [];
  for (const callback of due) callback();
};

const server = await createSsrServer();
after(() => server.close());
const { toast } = (await server.ssrLoadModule("/src/lib/toast.ts")) as typeof import("../src/lib/toast.ts");

const timers = () => new Promise((resolve) => setTimeout(resolve, 5));

for (const [name, api] of [["lib/toast", toast], ["sonner itself", direct]] as const) {
  const open = (id: string) => api("Preparing", { id, duration: Infinity });

  test(`${name}: a toast whose close came before it was on the page is closed again`, async () => {
    const id = `${name} early`;
    open(id);
    api.dismiss(id);
    frame();
    frame();
    waiting = [];
    await timers();
    assert.equal(waiting.length, 1);
  });

  test(`${name}: a toast whose close is still to come is closed only once`, async () => {
    const id = `${name} in time`;
    open(id);
    api.dismiss(id);
    frame();
    waiting = [];
    await timers();
    assert.equal(waiting.length, 0);
  });

  test(`${name}: a toast opened again under the same id stays open`, async () => {
    const id = `${name} again`;
    open(id);
    api.dismiss(id);
    frame();
    frame();
    open(id);
    waiting = [];
    await timers();
    assert.equal(waiting.length, 0);
    assert.ok(api.getToasts().some((shown) => shown.id === id));
  });
}
