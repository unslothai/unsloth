// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { after } from "node:test";

import { toast as direct } from "sonner";

import { createSsrServer } from "./helpers/vite-ssr.ts";

const asked: string[] = [];
let frame = 0;
Object.assign(globalThis, {
  requestAnimationFrame: () => {
    asked.push("close");
    frame += 1;
    return frame;
  },
  cancelAnimationFrame: () => undefined,
});

const server = await createSsrServer();
after(() => server.close());
const { toast } = (await server.ssrLoadModule("/src/lib/toast.ts")) as typeof import("../src/lib/toast.ts");

const timers = () => new Promise((resolve) => setTimeout(resolve, 5));

for (const [name, api] of [["lib/toast", toast], ["sonner itself", direct]] as const) {
  test(`${name}: a toast closed as soon as it opens is closed again once it is there`, async () => {
    asked.length = 0;
    api("Preparing", { id: name, duration: Infinity });
    // Sonner puts the toast on the page with a timer started here.
    setTimeout(() => asked.push("on the page"));
    api.dismiss(name);
    await timers();
    assert.deepEqual(asked, ["close", "on the page", "close"]);
  });

  test(`${name}: a toast opened again under the same id stays open`, async () => {
    api("Loading", { id: `${name} again`, duration: Infinity });
    api.dismiss(`${name} again`);
    api("Loading", { id: `${name} again`, duration: Infinity });
    asked.length = 0;
    await timers();
    assert.deepEqual(asked, []);
    assert.ok(api.getToasts().some((shown) => shown.id === `${name} again`));
  });
}
