// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

const stub = `
  export const isTauri = true, apiUrl = String, cropTargets = () => null, hasNativeView = () => false;
  export const inPicture = (take) => take();
  export const whenNativeViewShown = async () => true, requestFrameSnapshot = async () => null;
  export const currentEntry = () => ({ kind: "file" });
  export const callNative = async (command) => { globalThis.captured.push(command); return new ArrayBuffer(1); };
`;
const hook = `
  const stub = ${JSON.stringify(`data:text/javascript,${encodeURIComponent(stub)}`)};
  export const resolve = (specifier, context, next) =>
    context.parentURL?.includes("/browser/capture.ts") ? { url: stub, shortCircuit: true } : next(specifier, context);
`;
register(`data:text/javascript,${encodeURIComponent(hook)}`);

const box = { left: 0, top: 0, right: 400, bottom: 300, width: 400, height: 300 };
const element = { getBoundingClientRect: () => box, contains: () => false } as never;
const nothing = () => undefined;
const page = {
  hidden: false,
  createElement: () => ({ remove: nothing }),
  head: { appendChild: nothing },
  querySelectorAll: (): { getBoundingClientRect: () => typeof box }[] => [],
};
let framesCome = true;
let asked = 0;
const captured: string[] = [];
Object.assign(globalThis, {
  captured,
  window: { innerWidth: 400, visualViewport: { width: 400 } },
  document: page,
  requestAnimationFrame: (callback: () => void) => {
    asked += 1;
    if (framesCome) setTimeout(callback, 0);
    return asked;
  },
});
const { screenshotPage } = await import("../src/features/browser/capture.ts");

async function shoot(limitMs: number): Promise<string> {
  captured.length = 0;
  asked = 0;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const limit = new Promise<string>((resolve) => {
    timer = setTimeout(() => resolve("still waiting"), limitMs);
  });
  const shot = screenshotPage({ id: "tab" } as never, element).then(() => "taken");
  const first = await Promise.race([shot, limit]);
  clearTimeout(timer);
  return first;
}

test("a minimised window gets no frames, and its page is captured at once", async () => {
  page.hidden = true;
  framesCome = false;
  page.querySelectorAll = () => [{ getBoundingClientRect: () => box }];
  assert.equal(await shoot(500), "taken");
  assert.deepEqual(captured, ["browser_capture"]);
  assert.equal(asked, 0);
});

test("a window minimised while a screenshot waits for a frame does not hold it up", async () => {
  page.hidden = false;
  framesCome = false;
  page.querySelectorAll = () => [];
  assert.equal(await shoot(8000), "taken");
  assert.deepEqual(captured, ["browser_capture"]);
});

test("a window on screen is captured after its frames, once the overlays are gone", async () => {
  page.hidden = false;
  framesCome = true;
  let looks = 0;
  page.querySelectorAll = () => (looks++ < 3 ? [{ getBoundingClientRect: () => box }] : []);
  assert.equal(await shoot(2000), "taken");
  // Three covered looks, two frames to settle, two with the toolbars hidden.
  assert.equal(asked, 7);
});
