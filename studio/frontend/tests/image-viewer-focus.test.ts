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

const anything = () =>
  new Proxy({}, { get: (_, name) => (name === "__esModule" ? undefined : String(name)), has: () => true });
const withDefaults = (stubs: Record<string, unknown>) =>
  new Proxy(stubs, { has: () => true, get: (own, name) => own[name as string] ?? anything() });

const react = {
  lazy: () => null,
  useContext: () => null,
  useEffect: () => undefined,
  useRef: (current: unknown) => ({ current }),
  useState: (value: unknown) => [typeof value === "function" ? value() : value, () => undefined],
};

function dialogContent(): Props {
  const { MediaViewer } = loadWithStubs<{ MediaViewer: (props: object) => unknown }>(
    new URL("../src/components/media-viewer.tsx", import.meta.url),
    withDefaults({
      react,
      "react/jsx-runtime": stubJsxRuntime(),
      "@/i18n": { useT: () => (key: string) => key, useLocale: () => "en" },
      "@/features/images/edit-bar/edit-session": {
        useEditSession: (select: (state: object) => unknown) => select({ mode: null, shrink: 1 }),
      },
      "@/lib/utils": { cn: (...classes: unknown[]) => classes.join(" ") },
      "./project-submenu": { useProjectSubmenu: () => ({ submenu: null, dialog: null }) },
    }),
  );
  const content = find(
    MediaViewer({ open: true, title: "A", media: true, noun: "image", actions: {}, children: null }),
    "DialogContent",
  );
  assert.ok(content);
  return content;
}

function closeWith(activeAfterClose: "body" | "composer", ring = false): string[] {
  const focused: string[] = [];
  class Element {
    isConnected = true;
    name: string;
    constructor(name: string) {
      this.name = name;
    }
    focus(options: { focusVisible: boolean }) {
      focused.push(options.focusVisible ? `${this.name} with ring` : this.name);
    }
    matches() {
      return ring;
    }
  }
  const body = new Element("body");
  const doc = { body, activeElement: new Element("opener") };
  const previous = ["document", "HTMLElement"].map((name) => [name, Object.getOwnPropertyDescriptor(globalThis, name)] as const);
  Object.defineProperty(globalThis, "document", { value: doc, configurable: true });
  Object.defineProperty(globalThis, "HTMLElement", { value: Element, configurable: true });
  try {
    const content = dialogContent();
    (content.onOpenAutoFocus as () => void)();
    doc.activeElement = activeAfterClose === "body" ? body : new Element("composer");
    let prevented = false;
    (content.onCloseAutoFocus as (event: object) => void)({
      preventDefault: () => {
        prevented = true;
      },
    });
    assert.equal(prevented, true);
  } finally {
    for (const [name, descriptor] of previous) {
      if (descriptor) Object.defineProperty(globalThis, name, descriptor);
      else Reflect.deleteProperty(globalThis, name);
    }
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

type Picture = { key: string };
type Viewer = {
  images: Picture[];
  index: number;
  open: boolean;
  show: (images: Picture[], index?: number) => void;
  close: () => void;
  step: (delta: 1 | -1) => void;
  pick: (key: string) => void;
  add: (key: string, image: Picture) => void;
  extend: (images: Picture[]) => void;
  drop: (key: string) => void;
};

function viewerStore(): Viewer {
  const state = {} as Viewer;
  loadWithStubs(
    new URL("../src/components/image-viewer.tsx", import.meta.url),
    withDefaults({
      react,
      "react/jsx-runtime": stubJsxRuntime(),
      zustand: {
        create: (init: (set: unknown, get: unknown) => object) => {
          Object.assign(state, init((next: object) => Object.assign(state, next), () => state));
          return Object.assign(() => undefined, { getState: () => state });
        },
      },
    }),
  );
  return state;
}

const shown = (state: Viewer) => [state.images[state.index]?.key, state.images.map((image) => image.key).join("")];

const list = (names: string) => [...names].map((key) => ({ key }));

test("a long chat and finished edits join the list without moving off the open picture", () => {
  const state = viewerStore();
  state.show(list("cd"));
  const [open] = state.images;
  state.extend(list("abcd"));
  assert.deepEqual(shown(state), ["c", "abcd"]);
  assert.equal(state.images[2], open, "the same object, or it would load again");
  state.add("a", { key: "A" });
  assert.deepEqual(shown(state), ["c", "aAbcd"]);
  state.add("c", { key: "C" });
  state.extend(list("abcde"));
  assert.deepEqual(shown(state), ["C", "aAbcCde"]);
  state.show([{ key: "image:g1", galleryId: "g1" } as Picture]);
  state.add("g1", { key: "n" });
  assert.deepEqual(state.images.at(-1), { key: "n", madeFrom: "image:g1" });
});

test("removing the open picture shows its neighbour, and removing the last closes the viewer", () => {
  const state = viewerStore();
  state.show(list("ab"), 1);
  state.drop("b");
  assert.deepEqual(shown(state), ["a", "a"]);
  state.drop("a");
  assert.equal(state.open, false);
});

test("opening a picture again shows the edits made of it, until they are deleted", () => {
  const state = viewerStore();
  state.show(list("ab"));
  state.add("a", { key: "A" });
  state.add("A", { key: "Z" });
  state.close();
  state.show(list("ab"), 1);
  assert.deepEqual(shown(state), ["b", "aAZb"]);
  state.drop("Z");
  state.show(list("ca"), 1);
  assert.deepEqual(shown(state), ["a", "caA"]);
  state.show(list("b"));
  assert.deepEqual(shown(state), ["b", "b"]);
});

test("a picture opens at its own place among the chat's, once each", () => {
  const { withOwnImages } = loadWithStubs<{ withOwnImages: (session: Picture[], own: Picture[]) => Picture[] }>(
    new URL("../src/components/assistant-ui/session-images.ts", import.meta.url),
    withDefaults({ react }),
  );
  const keys = (session: string, own: string) =>
    withOwnImages(list(session), list(own)).map((image) => image.key).join("");
  assert.deepEqual([keys("abcab", "b"), keys("axd", "xyz"), keys("ab", "q")], ["abc", "axyzd", "abq"]);
});
