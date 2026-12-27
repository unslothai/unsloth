// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

test("a page may ask once a second, and only just after a click or key press in it", () => {
  const { mayAsk } = loadWithStubs<{ mayAsk: (frame: object | null) => boolean }>(
    new URL("../src/features/chat/live/message-box.ts", import.meta.url),
    { react: {}, "@assistant-ui/react": {}, "../runtime-provider": {} },
  );
  const [frame, other] = [{}, {}];
  let time = 0;
  const document = { activeElement: frame };
  const navigator: { userActivation?: { isActive: boolean } } = { userActivation: { isActive: true } };
  const real = { navigator: globalThis.navigator, now: performance.now };
  const set = (name: string, value: unknown) => Object.defineProperty(globalThis, name, { value, configurable: true });
  set("document", document);
  set("navigator", navigator);
  performance.now = () => time;
  try {
    assert.deepEqual([mayAsk(frame), mayAsk(frame)], [true, false]);
    time = 1000;
    assert.equal(mayAsk(frame), true);
    document.activeElement = other;
    time = 5000;
    assert.deepEqual([mayAsk(frame), mayAsk(null)], [false, false], "the keyboard is elsewhere");
    for (const userActivation of [{ isActive: false }, undefined]) {
      navigator.userActivation = userActivation;
      assert.equal(mayAsk(other), false, "nobody clicked, or this browser can't say");
    }
  } finally {
    set("navigator", real.navigator);
    performance.now = real.now;
  }
});
