// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { createContainer } from "./helpers/small-dom.ts";
import * as react from "react";
import * as jsxRuntime from "react/jsx-runtime";
import { createRoot } from "react-dom/client";
import * as canvasConsole from "../src/features/chat/artifacts/canvas-console.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Props = Record<string, unknown>;
const listeners = new Map<string, Set<(event: unknown) => void>>();
const frames: (() => void)[] = [];
Object.assign(globalThis.window, {
  devicePixelRatio: 1,
  addEventListener: (type: string, listener: (event: unknown) => void) =>
    listeners.set(type, (listeners.get(type) ?? new Set()).add(listener)),
  removeEventListener: (type: string, listener: (event: unknown) => void) => listeners.get(type)?.delete(listener),
  requestAnimationFrame: (draw: () => void) => frames.push(draw),
  cancelAnimationFrame: () => undefined,
});

const standIns = (own: object) =>
  new Proxy(own, {
    get: (target, name: string) =>
      name in target
        ? target[name as keyof typeof target]
        : /^[A-Z]/.test(name)
          ? ({ children }: { children?: react.ReactNode }) => children ?? null
          : // An awaited module is not a promise.
            name === "then"
            ? undefined
            : () => undefined,
  });
const t = (key: string) => key;
const load = <T>(path: string, own: Record<string, object>) =>
  loadWithStubs<T>(
    new URL(`../src/${path}`, import.meta.url),
    new Proxy<Record<string, object>>(
      { react, "react/jsx-runtime": jsxRuntime, "@/i18n": { useT: () => t, useLocale: () => "en" }, ...own },
      { has: () => true, get: (known, name: string) => standIns(known[name] ?? {}) },
    ),
  );
const settle = (change: () => void) =>
  react.act(async () => {
    change();
    await new Promise((resolve) => setTimeout(resolve, 5));
  });

test("a new line in a full canvas console draws only itself", async () => {
  let drawn = 0;
  const { ArtifactHtmlFrame } = load<{ ArtifactHtmlFrame: react.FC<Props> }>("features/chat/artifacts/html-frame.tsx", {
    "./canvas-console": { ...canvasConsole, canvasStack: () => (drawn++, "") },
    "./types": { hashArtifactCode: () => "v" },
    "@/features/settings/stores/settings-dialog-store": { useSettingsDialogStore: () => undefined },
  });
  const container = createContainer();
  const root = createRoot(container as never);
  await settle(() => root.render(react.createElement(ArtifactHtmlFrame, { code: "x", title: "x", consoleOpen: true })));
  const log = (from: number, to: number) =>
    settle(() => {
      for (let i = from; i < to; i++)
        for (const listener of listeners.get("message") ?? [])
          listener({ origin: "null", data: { type: "unsloth:artifact-console", v: "v", level: "log", text: `line ${i};` } });
      for (const draw of frames.splice(0)) draw();
    });
  await log(0, canvasConsole.CANVAS_CONSOLE_ENTRIES_TRACKED);
  drawn = 0;
  await log(200, 201);
  assert.equal(drawn, 1);
  assert.match(container.textContent, /line 200;$/);
  assert.doesNotMatch(container.textContent, /line 0;/);
  await settle(() => root.unmount());
});

test("a hidden editor preview decodes no frames, and shows the newest one when it comes back", async () => {
  const drawn: number[] = [];
  let send: (frame: number) => void = () => undefined;
  let end = () => {};
  let watch = () => {};
  const { EditorPreviewPanel } = load<{ EditorPreviewPanel: react.FC<Props> }>("features/chat/editor-preview/editor-preview-panel.tsx", {
    "@/features/auth": { authFetch: async () => ({ ok: true, body: {}, json: async () => ({ id: "s", pairing: "p" }) }) },
    "@/components/ui/button": { Button: (props: Props) => ((start = (props.children as unknown[])?.includes?.("Start preview") ? (props.onClick as () => void) : start), null) },
    "./frame-stream": {
      readFrames: (_: unknown, onFrame: (frame: Uint8Array) => void) => {
        send = (frame) => onFrame(Uint8Array.of(frame));
        return new Promise<void>((resolve) => {
          end = resolve;
        });
      },
    },
  });
  let start: () => void = () => undefined;
  Object.assign(globalThis, {
    createImageBitmap: async (blob: Blob) => ({ width: 1, height: 1, frame: new Uint8Array(await blob.arrayBuffer())[0], close() {} }),
  });
  Object.assign(globalThis.window, { location: { hostname: "localhost" }, setInterval: (check: () => void) => (watch = check, 0), clearInterval() {}, setTimeout, clearTimeout });
  Object.assign(globalThis.document, { addEventListener() {}, removeEventListener() {} });
  const container = createContainer();
  const make = container.ownerDocument as unknown as { createElement: (name: string) => object };
  const { createElement } = make;
  make.createElement = (name) =>
    name === "canvas"
      ? Object.assign(createElement(name), {
          getContext() {
            return { canvas: this, transferFromImageBitmap: (bitmap: { frame: number }) => drawn.push(bitmap.frame) };
          },
        })
      : createElement(name);
  const root = createRoot(container as never);
  const show = (shown: boolean) => settle(() => root.render(react.createElement(EditorPreviewPanel, { shown })));
  const frame = async (number: number) => {
    await settle(() => send(number));
    for (const draw of frames.splice(0)) await settle(draw);
  };
  await show(true);
  await settle(start);
  await frame(1);
  assert.deepEqual(drawn, [1]);
  await show(false);
  await frame(2);
  await frame(3);
  assert.deepEqual(drawn, [1]);
  await show(true);
  for (const draw of frames.splice(0)) await settle(draw);
  assert.deepEqual(drawn, [1, 3]);
  await show(false);
  await frame(4);
  const { now } = performance;
  performance.now = () => now.call(performance) + 5000;
  try {
    await settle(() => watch());
    assert.match(container.textContent, /Waiting for frames/);
    await show(true);
    for (const draw of frames.splice(0)) await settle(draw);
    assert.deepEqual(drawn, [1, 3, 4]);
    assert.match(container.textContent, /Waiting for frames/, "a frame held since before the pause does not make the preview live");
  } finally {
    performance.now = now;
  }
  await frame(5);
  await show(false);
  let decoded = 0;
  const decode = globalThis.createImageBitmap;
  globalThis.createImageBitmap = (async (blob: Blob) => {
    // Slower than the stream: the next frame is in before this one is ready.
    if (++decoded < 20) send(6);
    return decode(blob);
  }) as typeof createImageBitmap;
  performance.now = () => now.call(performance) + 10_000;
  try {
    await frame(6);
    assert.equal(decoded, 1, "frames that come faster than they decode are held as well");
  } finally {
    performance.now = now;
    globalThis.createImageBitmap = decode;
  }
  performance.now = () => now.call(performance) + 20_000;
  await settle(() => send(7));
  performance.now = now;
  // Frame 7 waits for the next animation frame, frame 8 is held.
  await settle(() => send(8));
  await settle(end);
  assert.deepEqual(drawn, [1, 3, 4, 5, 6, 8], "the last frame of a session that ended while hidden");
  make.createElement = createElement;
  await settle(() => root.unmount());
});
