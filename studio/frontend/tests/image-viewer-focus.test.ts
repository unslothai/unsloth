// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { type StubElement, loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

type Props = Record<string, unknown> & { children?: unknown };

function find(node: unknown, type: unknown): Props | null {
  if (Array.isArray(node)) {
    for (const child of node) {
      const hit = find(child, type);
      if (hit) return hit;
    }
    return null;
  }
  if (!node || typeof node !== "object") return null;
  const { type: own, props } = node as StubElement;
  return own === type ? (props as Props) : find((props as Props | undefined)?.children, type);
}

const parts = () => new Proxy({}, { get: (_, part) => `Dialog.${String(part)}` });
const anything = () =>
  new Proxy({}, { get: (_, name) => (name === "__esModule" ? undefined : String(name)), has: () => true });

function loadViewer() {
  const state: Record<string, unknown> = {};
  const viewer = loadWithStubs<{
    ImageViewer: () => unknown;
    useImageViewerStore: { getState: () => { open: boolean } };
    openImageViewer: (images: unknown[]) => void;
  }>(
    new URL("../src/components/image-viewer.tsx", import.meta.url),
    new Proxy(
      {
        react: {
          useEffect: () => undefined,
          useLayoutEffect: () => undefined,
          useRef: (current: unknown) => ({ current }),
          useState: (value: unknown) => [value, () => undefined],
        },
        "react/jsx-runtime": stubJsxRuntime(),
        "radix-ui": { Dialog: parts() },
        "@tanstack/react-router": { useRouterState: () => "/" },
        "@/i18n": { useT: () => (key: string) => key, useLocale: () => "en" },
        "@/lib/utils": { cn: (...classes: unknown[]) => classes.join(" ") },
        zustand: {
          create: (init: (set: unknown, get: unknown) => object) => {
            const get = () => state;
            const set = (next: object) => Object.assign(state, next);
            Object.assign(state, init(set, get));
            return Object.assign((select: (s: object) => unknown) => select(state), {
              getState: get,
              setState: set,
            });
          },
        },
      } as Record<string, unknown>,
      { has: () => true, get: (stubs, name) => stubs[name as string] ?? anything() },
    ),
  );
  return viewer;
}

function closeWith(activeAfterClose: "body" | "composer", ring = false): string[] {
  const focused: string[] = [];
  const el = (name: string) => ({
    focus: (options: { focusVisible: boolean }) =>
      focused.push(options.focusVisible ? `${name} with ring` : name),
    matches: () => ring,
  });
  const body = el("body");
  const doc = { body, activeElement: el("opener") as object };
  const previous = Object.getOwnPropertyDescriptor(globalThis, "document");
  Object.defineProperty(globalThis, "document", { value: doc, configurable: true });
  try {
    const content = find(loadViewer().ImageViewer(), "Dialog.Content");
    assert.ok(content);
    (content.onOpenAutoFocus as (event: object) => void)({ preventDefault() {}, currentTarget: { focus() {} } });
    doc.activeElement = activeAfterClose === "body" ? body : el("composer");
    let prevented = false;
    (content.onCloseAutoFocus as (event: object) => void)({
      preventDefault: () => {
        prevented = true;
      },
    });
    assert.equal(prevented, true);
  } finally {
    if (previous) Object.defineProperty(globalThis, "document", previous);
    else Reflect.deleteProperty(globalThis, "document");
  }
  return focused;
}

test("closing the viewer returns focus to the element that opened it", () => {
  assert.deepEqual(closeWith("body"), ["opener"]);
  assert.deepEqual(closeWith("body", true), ["opener with ring"]);
});

test("closing the viewer leaves focus where a toast's action already moved it", () => {
  assert.deepEqual(closeWith("composer"), []);
});

test("Escape on a toolbar tooltip closes the viewer", () => {
  const viewer = loadViewer();
  viewer.openImageViewer([{ key: "a", title: "A", fileName: "a.png", load: async () => new Blob() }]);
  const body = find(viewer.ImageViewer(), "Dialog.Content")?.children as StubElement;
  const tree = (body.type as () => unknown)();
  const roundButton = (function findFn(node: unknown): StubElement | null {
    if (Array.isArray(node)) return node.map(findFn).find(Boolean) ?? null;
    if (!node || typeof node !== "object") return null;
    const element = node as StubElement;
    if (typeof element.type === "function" && element.props.label === "imageViewer.close") return element;
    return findFn(element.props?.children);
  })(tree);
  assert.ok(roundButton);
  const tooltip = find((roundButton.type as (p: object) => unknown)(roundButton.props), "TooltipContent");
  assert.ok(tooltip?.onEscapeKeyDown, "Escape stops at the tooltip");
  assert.equal(viewer.useImageViewerStore.getState().open, true);
  (tooltip.onEscapeKeyDown as () => void)();
  assert.equal(viewer.useImageViewerStore.getState().open, false);
});
