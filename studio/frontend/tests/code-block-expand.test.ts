// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { exceedsFoldCap, setCodeBlockExpanded, unpinBar, watchPinned } from "../src/components/assistant-ui/code-block-expand.ts";
import { part } from "./helpers/chat-host.ts";
import { readSrc } from "./helpers/kit.ts";

const CODE = 3000;
const BOX = 500;
const BAR = 30;
const PIN = 50;

function chat({ blockAt, scrolled = 0, inner = 0, open = false }: { blockAt: number; scrolled?: number; inner?: number; open?: boolean }) {
  const viewport = {
    top: scrolled,
    overflowY: "auto",
    parentElement: null,
    scrollBy({ top, behavior }: { top: number; behavior: string }) {
      assert.equal(behavior, "instant", "the chat scrolls smoothly by default, which would show the jump");
      viewport.top = Math.max(0, viewport.top + top);
    },
  };
  const wrapper = {
    parentElement: { overflowY: "visible", parentElement: viewport },
    toggleAttribute: (_name: string, on: boolean) => {
      open = on;
      if (on) inner = 0;
    },
    querySelector: () => body,
  };
  const blockTop = () => blockAt - viewport.top;
  const height = () => BAR + (open ? CODE : BOX);
  const barTop = () => Math.min(Math.max(blockTop(), PIN), Math.max(blockTop(), blockTop() + height() - BAR));
  const at = (top: () => number) => ({ getBoundingClientRect: () => ({ top: top() }) });
  const body = {
    ...at(() => blockTop() + BAR),
    get scrollTop() {
      return inner;
    },
    set scrollTop(value: number) {
      inner = open ? 0 : Math.min(Math.max(0, value), CODE - BOX);
    },
  };
  const actions = { ...at(blockTop), parentElement: wrapper, firstElementChild: at(barTop) };
  Object.assign(globalThis, { getComputedStyle: (node: { overflowY: string }) => node });
  return {
    toggle: (on: boolean) => setCodeBlockExpanded(actions as unknown as HTMLElement, on),
    firstLine: () => blockTop() + BAR - inner,
    barTop,
    blockTop,
  };
}

test("Expand opens downwards, and every line stays where it was", () => {
  const top = chat({ blockAt: 400, scrolled: 100 });
  const line = top.firstLine();
  top.toggle(true);
  assert.equal(top.firstLine(), line);
  assert.equal(top.blockTop(), 300);

  const inside = chat({ blockAt: 400, scrolled: 100, inner: 900 });
  const read = inside.firstLine();
  inside.toggle(true);
  assert.equal(inside.firstLine(), read);
  assert.equal(inside.barTop(), PIN);
});

test("Collapse keeps the bar under the pointer and the same lines in the box", () => {
  const { toggle, barTop, firstLine } = chat({ blockAt: 400, scrolled: 1500, open: true });
  const [bar, line] = [barTop(), firstLine()];
  assert.equal(bar, PIN);
  toggle(false);
  assert.equal(barTop(), bar);
  assert.equal(firstLine(), line);
});

test("a finished block stops the chat following its end, one still being written does not", () => {
  const button = part(readSrc("components/assistant-ui/markdown-text.tsx"), "aria-expanded={expanded}", "</button>");
  assert.match(button, /if \(!disabled\) detachFromBottom\(\);\s*if \(actionsRef\.current\) setCodeBlockExpanded\(actionsRef\.current, next\);/);
});

test("the bar of a code block follows the chat's scroll on screen", () => {
  const css = part(readSrc("index.css"), "/* Clip, not auto:", "@supports selector(::-webkit-scrollbar)");
  assert.match(css, /@media screen \{\s*\.aui-thread-root \[data-streamdown="code-block"\] \{\s*overflow: clip;/);
  assert.match(css, /\[data-streamdown="code-block-header"\] \{\s*position: sticky;/);
  assert.match(css, /\[data-code-block-actions="pinned"\] > div \{\s*position: sticky;/);
});

test("code blocks start open, and only one taller than the folded box can be collapsed", () => {
  assert.match(readSrc("components/assistant-ui/markdown-text.tsx"), /useState\(\(\) => remembered\?\.expanded \?\? true\);/);
  Object.assign(globalThis, { getComputedStyle: () => ({ getPropertyValue: () => "512px" }) });
  const exceeds = (scrollHeight: number) => exceedsFoldCap({ scrollHeight, clientHeight: scrollHeight } as HTMLElement);
  assert.deepEqual([exceeds(2600), exceeds(60)], [true, false]);
});

test("closing under a pinned bar leaves the bar in place, and an unpinned one does not scroll", () => {
  const moves: number[] = [];
  const at = (top: number) => ({ getBoundingClientRect: () => ({ top }) });
  const viewport = { overflowY: "auto", scrollBy: ({ top }: { top: number }) => moves.push(top) };
  Object.assign(globalThis, { getComputedStyle: (node: { overflowY: string }) => node });
  const block = (top: number) => ({ ...at(top), parentElement: viewport }) as unknown as HTMLElement;
  unpinBar(block(-890), at(86) as unknown as Element);
  unpinBar(block(210), at(210) as unknown as Element);
  assert.deepEqual(moves, [-976]);
});

test("over a wallpaper the text under a stuck bar is masked, a step ahead while scrolling, until a jump below", async () => {
  const globals = globalThis as Record<string, unknown>;
  const saved = [globals.IntersectionObserver, globals.getComputedStyle, globals.document];
  let see!: (entries: unknown[]) => void;
  globals.IntersectionObserver = class {
    constructor(callback: typeof see) {
      see = callback;
    }
    observe() {}
    disconnect() {}
  };
  globals.getComputedStyle = (node: unknown) => node;
  globals.document = { documentElement: { dataset: {} } };
  let onScroll: (() => void) | undefined;
  const scroller = {
    overflowY: "auto",
    scrollTop: 100,
    addEventListener: (_type: string, listener: () => void) => void (onScroll = listener),
    removeEventListener: () => void (onScroll = undefined),
  };
  let wallpaper: object | null = {};
  const bar = {
    parentElement: scroller,
    getBoundingClientRect: () => ({ top: 44, bottom: 68 }),
    closest: (selector: string) => (selector.includes("wallpaper") ? wallpaper : null),
  };
  let covered = false;
  let cut = "";
  const box = {
    getBoundingClientRect: () => ({ top: 168 - scroller.scrollTop }),
    toggleAttribute: (_name: string, on: boolean) => void (covered = on),
    style: { setProperty: (_name: string, value: string) => void (cut = value) },
  };
  const at = (top: number, intersectionRatio: number) => ({ intersectionRatio, boundingClientRect: { top }, rootBounds: { top: 45 } });
  const seen: unknown[] = [];
  try {
    const stop = watchPinned(bar as unknown as HTMLElement, () => [box as unknown as HTMLElement], (pinned) => seen.push(pinned));
    scroller.scrollTop = 300;
    see([at(44, 0.96)]);
    assert.deepEqual([covered, cut], [true, "200px"]);
    scroller.scrollTop = 340;
    onScroll?.();
    assert.equal(cut, "280px");
    await new Promise((resolve) => setTimeout(resolve, 130));
    assert.equal(cut, "240px");
    wallpaper = null;
    onScroll?.();
    assert.equal(covered, false);
    see([at(20, 0.4)]);
    see([at(-900, 0), at(5000, 1)]);
    assert.deepEqual(seen, ["held", "passing", null]);
    assert.equal(onScroll, undefined);
    stop();
  } finally {
    [globals.IntersectionObserver, globals.getComputedStyle, globals.document] = saved;
  }
});
