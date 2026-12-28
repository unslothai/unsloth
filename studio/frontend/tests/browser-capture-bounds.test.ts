// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

const stub = `
  export const inPicture = (take) => take();
  export const isTauri = true, apiUrl = String, cropTargets = () => null, hasNativeView = () => false;
  export const whenNativeViewShown = async () => true, requestFrameSnapshot = async () => null;
  export const currentEntry = () => ({ kind: "file" });
  export const callNative = async (command, args) => { globalThis.captured = { command, args }; return new ArrayBuffer(1); };
`;
const hook = `
  const stub = ${JSON.stringify(`data:text/javascript,${encodeURIComponent(stub)}`)};
  export const resolve = (specifier, context, next) =>
    context.parentURL?.includes("/browser/capture.ts") ? { url: stub, shortCircuit: true } : next(specifier, context);
`;
register(`data:text/javascript,${encodeURIComponent(hook)}`);

// A 1920px window at 110% interface zoom: 1745.45 CSS px wide, which innerWidth reports as 1745.
const width = 1920 / 1.1;
const panel = { left: width - 380, top: 80, right: width, bottom: 900, width: 380, height: 820 };
const nothing = () => undefined;
Object.assign(globalThis, {
  window: { innerWidth: Math.floor(width), visualViewport: { width } },
  document: {
    createElement: () => ({ remove: nothing }),
    head: { appendChild: nothing },
    querySelectorAll: () => [],
  },
  requestAnimationFrame: (callback: () => void) => setTimeout(callback, 0),
});

const { screenshotPage } = await import("../src/features/browser/capture.ts");

test("a file's screenshot is cropped inside the window when its width isn't a whole number", async () => {
  await screenshotPage({ id: "tab" } as never, { getBoundingClientRect: () => panel } as never);
  const { command, args } = (globalThis as unknown as { captured: { command: string; args: { bounds: Record<string, number> } } }).captured;
  assert.equal(command, "browser_capture");
  const { x, width: shot, viewportWidth } = args.bounds;
  assert.equal(Math.round(((x + shot) * 1920) / viewportWidth), 1920);
});
