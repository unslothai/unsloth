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
