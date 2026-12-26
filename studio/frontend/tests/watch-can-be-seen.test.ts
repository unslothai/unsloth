// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { afterEach, beforeEach } from "node:test";
import { watchCanBeSeen } from "../src/lib/watch-can-be-seen.ts";

const globals = [
  "document",
  "window",
  "IntersectionObserver",
  "ResizeObserver",
] as const;
const saved = new Map<string, PropertyDescriptor | undefined>();
let page: EventTarget & { hidden: boolean };
let view: EventTarget & { innerHeight: number };
let resized: () => void;
let intersect: (isIntersecting: boolean) => void;
let rect: { top: number; bottom: number; width: number };
let calls: boolean[];
let stop: () => void;

function setGlobal(name: string, value: unknown) {
  Object.defineProperty(globalThis, name, {
    configurable: true,
    writable: true,
    value,
  });
}

beforeEach(() => {
  for (const name of globals) {
    saved.set(name, Object.getOwnPropertyDescriptor(globalThis, name));
  }
  page = Object.assign(new EventTarget(), { hidden: false });
  view = Object.assign(new EventTarget(), { innerHeight: 800 });
  setGlobal("document", page);
  setGlobal("window", view);
  setGlobal(
    "IntersectionObserver",
    class {
      constructor(callback: (entries: { isIntersecting: boolean }[]) => void) {
        intersect = (isIntersecting) => callback([{ isIntersecting }]);
      }
      observe() {}
      disconnect() {}
    },
  );
  setGlobal(
    "ResizeObserver",
    class {
      constructor(callback: () => void) {
        resized = callback;
      }
      observe() {}
      disconnect() {}
    },
  );
  rect = { top: 2000, bottom: 2200, width: 600 };
  calls = [];
  stop = watchCanBeSeen(
    { getBoundingClientRect: () => rect } as HTMLElement,
    (next) => calls.push(next),
  );
});

afterEach(() => {
  stop();
  for (const [name, descriptor] of saved) {
    if (descriptor) Object.defineProperty(globalThis, name, descriptor);
    else Reflect.deleteProperty(globalThis, name);
  }
});

const show = (hidden: boolean) => {
  page.hidden = hidden;
  page.dispatchEvent(new Event("visibilitychange"));
};

test("a jump into view is reported by the scroll itself, before the observer", () => {
  intersect(false);
  page.dispatchEvent(new Event("scroll"));
  assert.deepEqual(calls, [false]);
  rect = { top: 700, bottom: 900, width: 600 };
  page.dispatchEvent(new Event("scroll"));
  assert.deepEqual(calls, [false, true]);
  intersect(true);
  assert.deepEqual(calls, [false, true]);
});

test("a larger window shows it at once", () => {
  intersect(false);
  view.innerHeight = 2100;
  view.dispatchEvent(new Event("resize"));
  assert.deepEqual(calls, [false, true]);
});

test("a hidden window, and one that comes back with the element in view", () => {
  show(true);
  show(false);
  assert.deepEqual(calls, [false, true]);
  intersect(false);
  show(true);
  rect = { top: 100, bottom: 300, width: 600 };
  page.dispatchEvent(new Event("scroll"));
  assert.deepEqual(calls, [false, true, false]);
  show(false);
  assert.deepEqual(calls, [false, true, false, true]);
});

test("printing shows it, and leaves it as it was", () => {
  intersect(false);
  view.dispatchEvent(new Event("beforeprint"));
  assert.deepEqual(calls, [false, true]);
  view.dispatchEvent(new Event("afterprint"));
  assert.deepEqual(calls, [false, true, false]);
});

test("an element that is not displayed is not shown by a scroll", () => {
  intersect(false);
  rect = { top: 0, bottom: 0, width: 0 };
  page.dispatchEvent(new Event("scroll"));
  assert.deepEqual(calls, [false]);
});

test("a hidden page that is shown again is reported by its new size", () => {
  intersect(false);
  rect = { top: 100, bottom: 300, width: 600 };
  resized();
  assert.deepEqual(calls, [false, true]);
});

test("nothing is reported after the cleanup", () => {
  intersect(false);
  stop();
  rect = { top: 100, bottom: 300, width: 600 };
  page.dispatchEvent(new Event("scroll"));
  view.dispatchEvent(new Event("resize"));
  view.dispatchEvent(new Event("beforeprint"));
  show(false);
  assert.deepEqual(calls, [false]);
});
