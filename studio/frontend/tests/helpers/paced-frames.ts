// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TestContext } from "node:test";

export const page = new EventTarget();
for (const name of ["window", "document"]) {
  Object.defineProperty(globalThis, name, { value: page, configurable: true, writable: true });
}

export function stubFrames(t: TestContext) {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  let clock = 0;
  let frames: (() => void)[] = [];
  let posted: (() => void)[] = [];
  t.mock.method(performance, "now", () => clock);
  const stubs = {
    requestAnimationFrame: (callback: () => void) => frames.push(callback),
    MessageChannel: class {
      port1 = { onmessage: () => {}, close() {} };
      port2 = { postMessage: () => posted.push(() => this.port1.onmessage()) };
    },
  };
  for (const [name, value] of Object.entries(stubs)) {
    const own = Object.getOwnPropertyDescriptor(globalThis, name);
    Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
    t.after(() => {
      if (own) Object.defineProperty(globalThis, name, own);
      else Reflect.deleteProperty(globalThis, name);
    });
  }
  const wait = (ms: number) => {
    clock += ms;
    t.mock.timers.tick(ms);
  };
  return {
    wait,
    paint(ms: number) {
      const due = frames;
      frames = [];
      for (const callback of due) callback();
      clock += ms;
      const done = posted;
      posted = [];
      for (const message of done) message();
      t.mock.timers.tick(ms);
    },
  };
}
