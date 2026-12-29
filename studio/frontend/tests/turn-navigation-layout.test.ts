// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { messageJumpInset } from "../src/components/assistant-ui/message-jump.ts";
import { railFade, railMaxHeight } from "../src/components/assistant-ui/turn-rail-fit.ts";
import { readSrc } from "./helpers/kit.ts";

test("file jumps clear the current pane's header fade while ordinary jumps keep the viewport padding", () => {
  function viewportWithFade(fadeClass: string, fadeBottom: number): HTMLElement {
    const fade = {
      matches: (selector: string) => selector.split(/,\s*/).includes(fadeClass),
      getBoundingClientRect: () => ({ bottom: fadeBottom }),
    };
    return {
      closest: (selector: string) =>
        selector === "[data-thread-scroll-host]" ? { children: [fade] } : null,
      getBoundingClientRect: () => ({ top: 100 }),
    } as unknown as HTMLElement;
  }

  const view = globalThis as { getComputedStyle?: typeof getComputedStyle };
  const saved = view.getComputedStyle;
  view.getComputedStyle = () => ({ paddingTop: "16px" }) as CSSStyleDeclaration;
  try {
    const chat = viewportWithFade(".chat-header-fade", 172);
    assert.equal(messageJumpInset(chat, false), 16);
    assert.equal(messageJumpInset(chat, true), 72);
    assert.equal(messageJumpInset(viewportWithFade(".compare-pane-fade", 124), true), 24);
    assert.equal(messageJumpInset(viewportWithFade(".compare-pane-fade", 108), true), 16);
    assert.equal(messageJumpInset(viewportWithFade(".unrelated-overlay", 172), true), 16);
  } finally {
    if (saved) view.getComputedStyle = saved;
    else delete view.getComputedStyle;
  }
});

test("the turn rail sits in the left gutter and its dashes grow rightwards", () => {
  const source = readSrc("components/assistant-ui/turn-navigation.tsx");
  assert.match(source, /aui-turn-navigator-gutter @container\/turn-gutter absolute top-0 h-0/);
  assert.match(source, /left: "calc\(-1 \* var\(--rail-edge, 0px\)\)"/);
  assert.match(source, /w-6 origin-left scale-x-\[0\.333\]/);
  assert.match(source, /absolute top-0 left-\[-0\.5rem\] flex w-9/);
  assert.match(source, /left: `calc\(\$\{preview\.left\}px \+ 2px\)`/);
  assert.match(source, /opacity-0[^"]*hover:opacity-100 focus-within:opacity-100 @min-\[2\.25rem\]\/turn-gutter:opacity-100/);
});

test("scrolling restyles no rail markers: no colour transition, no inherited fade properties", () => {
  const source = readSrc("components/assistant-ui/turn-navigation.tsx");
  // Tailwind's scale-x-* sets `scale`, which a `transform` transition does not animate.
  assert.match(source, /rounded-full transition-\[scale\] duration-150/);
  assert.doesNotMatch(source, /transition-\[[^\]]*(?:background-color|transform)/);
  assert.doesNotMatch(source, /--rail-fade-/);
  assert.match(source, /setProperty\("mask-image", next\)/);
});

test("turn navigation is on by default and stays off once turned off", async () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  // Every chat has it, character and assistant chats included, right before the messages.
  assert.match(
    thread,
    /\n\s*<TurnNavigator viewportRef=\{viewportElRef\} \/>\s*\{\/\* Drop-in for ThreadPrimitive\.Messages/,
  );
  const prefs = readSrc("features/chat/stores/chat-preferences-store.ts");
  assert.match(prefs, /showTurnNavigation: true,/);
  assert.match(prefs, /showTurnNavigation: saved\?\.showTurnNavigation !== false,/);
});

test("the agent has no rail and no Bookmark, but search can still jump to a message", () => {
  const source = readSrc("components/assistant-ui/turn-navigation.tsx");
  assert.match(source, /return !useInClawThread\(\) && enabled;/);
  assert.match(source, /jumpListeners\.add\(listener\);[\s\S]*return enabled \? <TurnRailGate/);
});

test("the visual novel view keeps the rail above the composer's fade and refits it as the composer grows", () => {
  const css = readSrc("index.css");
  assert.match(
    css,
    /\.character-novel-dialogue \.aui-turn-navigator-anchor \{\n\s*top: calc\(50% - \(var\(--thread-header-offset, 1rem\) \+ var\(--novel-dock\)\) \/ 2\);/,
  );
  assert.match(css, /\.character-novel-dialogue \.aui-turn-navigator-gutter \{\n\s*height: var\(--novel-dock\);/);
  const source = readSrc("components/assistant-ui/turn-navigation.tsx");
  assert.match(source, /const gutter = anchorRef\.current\?\.firstElementChild;\n\s*if \(gutter\) \{\n\s*resize\.observe\(gutter\);/);
});

test("a tall draft in a short panel still leaves room for the rail", () => {
  const ROW = 8;
  const PADDING = 8;
  assert.equal(railMaxHeight(430, 430), 764);
  assert.equal(railMaxHeight(430, 192), 288);
  let previous = Number.POSITIVE_INFINITY;
  for (const half of [125, 58, 47, 36, 25]) {
    const height = railMaxHeight(half, half + 200);
    assert.ok(height >= PADDING + ROW, `${half}px leaves ${height}px`);
    assert.ok(height <= half * 2);
    assert.ok(height < previous);
    previous = height;
  }
  assert.equal(railMaxHeight(-10, 200), 0);
});

test("the rail's end fades never cover a short rail", () => {
  assert.equal(railFade(500, 328), 24);
  assert.equal(railFade(10, 328), 10);
  assert.equal(railFade(-4, 328), 0);
  for (const height of [16, 28, 60]) assert.ok(railFade(500, height) * 2 <= height / 2);
});

test("Bookmark is offered only once the rail shows, from the rail's own turn minimum", () => {
  const source = readSrc("components/assistant-ui/turn-navigation.tsx");
  const item = source.slice(source.indexOf("const BookmarkTurnMenuItemInner"));
  assert.match(item, /threadTurns\(thread\.messages\)\.openerIds\.length >= MIN_NAVIGATOR_TURNS/);
  assert.match(item, /if \(!railShown \|\| !turnBookmark\) \{\n\s*return null;/);
  assert.match(source, /if \(openerIds\.length < MIN_NAVIGATOR_TURNS\) \{\n\s*return null;/);
});
