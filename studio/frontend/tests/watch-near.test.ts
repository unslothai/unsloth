// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { watchNear } from "../src/hooks/watch-near.ts";

type Box = { top: number; bottom: number; width: number };
type Fake = Element & { box: Box; overflowY: string };
const element = (box: Partial<Box>, parentElement: Fake | null = null, overflowY = "visible") => {
  const full = { top: 0, bottom: 100, width: 100, ...box };
  return { box: full, overflowY, parentElement, scrollTop: 0, clientHeight: 1000, getBoundingClientRect: () => full, contains(node: unknown) { return node === this; } } as unknown as Fake;
};

let held: Fake | null = null;
let selected: (() => void) | null = null;
let now = 10_000;
let timers: (() => void)[] = [];
let cross: (entries: { target: Element; isIntersecting: boolean; boundingClientRect: Partial<Box> }[]) => void = () => undefined;
let options: IntersectionObserverInit | undefined;
let live = 0;

Object.assign(globalThis, {
  window: globalThis,
  getComputedStyle: (node: Fake) => node,
  document: {
    getSelection: () => ({ anchorNode: held, focusNode: held }),
    addEventListener: (_: string, listener: () => void) => { selected = listener; },
    removeEventListener: () => { selected = null; },
  },
  setTimeout: (run: () => void) => timers.push(run),
  clearTimeout: () => { timers = []; },
  IntersectionObserver: class {
    constructor(callback: typeof cross, init: IntersectionObserverInit) { cross = callback; options = init; live++; }
    observe() {}
    unobserve() {}
    disconnect() { live--; }
  },
});
Object.defineProperty(globalThis, "performance", { value: { now: () => now } });

const scroller = element({ bottom: 1000 }, null, "auto");
const sideways = element({ bottom: 9000 }, scroller, "hidden");
const move = (target: Element, isIntersecting: boolean, width = 100) => cross([{ target, isIntersecting, boundingClientRect: { width } }]);

test("an element is near within one viewport of its own scroller, told at once and on each change", () => {
  const [watch, told] = [watchNear(), [] as string[]];
  const stops = [["near", 1900], ["far", 2100]].map(([name, top]) => watch(element({ top: Number(top), bottom: Number(top) + 100 }, sideways), (near) => told.push(`${name} ${near}`)));
  assert.deepEqual(told, ["near true", "far false"]);
  assert.equal(options?.root, scroller);
  for (const stop of stops) stop();
  assert.equal(live, 0);
});

test("a hidden view stays as it was left", () => {
  const [watch, told, row] = [watchNear(), [] as boolean[], element({}, scroller)];
  const stop = watch(row, (near) => told.push(near));
  move(row, false, 0);
  assert.deepEqual(told, [true]);
  stop();
});

test("a row holding an end of the selection is redrawn only once the selection leaves it", () => {
  const [watch, told, row] = [watchNear(), [] as boolean[], element({}, scroller)];
  const stop = watch(row, (near) => told.push(near));
  held = row;
  move(row, false);
  assert.deepEqual(told, [true]);
  held = null;
  selected?.();
  assert.deepEqual(told, [true, false]);
  assert.equal(selected, null);
  stop();
});

test("nothing is told while the view flies past; where it stops is", () => {
  const [watch, told] = [watchNear(), [] as string[]];
  const [passed, reached] = ["passed", "reached"].map((name) => {
    const row = element({ top: 5000, bottom: 5100 }, scroller);
    watch(row, (near) => told.push(`${name} ${near}`));
    return row;
  });
  told.length = 0;
  now += 10_000;
  move(passed, false);
  told.length = 0;
  now += 16;
  scroller.scrollTop += 400;
  move(passed, true);
  move(passed, false);
  move(reached, true);
  assert.deepEqual(told, []);
  now += 100;
  scroller.scrollTop += 5;
  timers.splice(0).forEach((run) => run());
  assert.deepEqual(told, ["passed false", "reached true"]);
});
