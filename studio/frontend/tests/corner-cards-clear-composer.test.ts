// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  COMPOSER_CLEARANCE_VAR,
  cornerInsetScope,
  cornerInsets,
  watchComposerClearance,
} from "../src/lib/toast-offset.ts";
import { open } from "./helpers/component-view.ts";
import { createShell } from "./helpers/create-shell.ts";
import { readSrc } from "./helpers/kit.ts";

type Box = { left: number; top: number; width: number; height: number };

/** Page layout: corner rail, composer 16px off bottom. */
function page(t: { after: (fn: () => void) => void }, width: number, height = 900, menu = false) {
  const observers: (() => void)[] = [];
  const globals = globalThis as unknown as Record<string, unknown>;
  const saved = ["window", "ResizeObserver", "getComputedStyle"].map(
    (name) => [name, globals[name]] as const,
  );
  globals.window = {
    innerWidth: width,
    innerHeight: height,
    addEventListener() {},
    removeEventListener() {},
  };
  globals.ResizeObserver = class {
    constructor(callback: () => void) {
      observers.push(callback);
    }
    observe() {}
    disconnect() {}
  };
  globals.getComputedStyle = (card: { position?: string }) => ({
    position: card.position ?? "static",
  });
  const cards: Record<string, unknown>[] = [];
  const rail = {
    dataset: { overlayRail: "" },
    style: { setProperty() {}, removeProperty() {} },
    children: cards,
    getBoundingClientRect: () => ({ left: 0 }),
  };
  const release = cornerInsetScope(rail as unknown as HTMLElement);
  const box: Box = { left: 0, top: 0, width: 0, height: 0 };
  const composer = {
    parentElement: null,
    addEventListener() {},
    removeEventListener() {},
    getBoundingClientRect: () => ({
      ...box,
      right: box.left + box.width,
      bottom: box.top + box.height,
    }),
  };
  let stop: (() => void) | undefined;
  t.after(() => {
    stop?.();
    release?.();
    for (const [name, value] of saved) globals[name] = value;
  });
  return {
    /** Rail cards top-down, right edges 16px from window. */
    show(...sizes: [cardWidth: number, cardHeight: number, position?: string][]) {
      let top = 0;
      cards.splice(0);
      for (const [cardWidth, cardHeight, position] of sizes) {
        cards.push({
          offsetWidth: cardWidth,
          offsetHeight: cardHeight,
          offsetLeft: width - 16 - cardWidth,
          offsetTop: top,
          position,
        });
        top += cardHeight + 8;
      }
      for (const callback of observers) callback();
    },
    composer(left: number, composerWidth: number, composerHeight = 102, top?: number) {
      Object.assign(box, {
        left,
        width: composerWidth,
        height: composerHeight,
        top: top ?? height - 16 - composerHeight,
      });
      if (stop) for (const callback of observers) callback();
      else stop = watchComposerClearance(composer as unknown as HTMLElement, 1, menu);
    },
    hidden: () => (rail.style as { visibility?: string }).visibility === "hidden",
    lift: () => Number.parseFloat(cornerInsets.style.getPropertyValue(COMPOSER_CLEARANCE_VAR)) || 0,
    /** Pixels from lowest card to composer. */
    gap: () => box.top - (height - 16 - page.lift()),
  } as const;
}
page.lift = () =>
  Number.parseFloat(cornerInsets.style.getPropertyValue(COMPOSER_CLEARANCE_VAR)) || 0;

const NOTICE = [448, 147] as [number, number];
const PILL = [44, 44] as [number, number];

for (const [name, width, left, composerWidth] of [
  ["a phone", 390, 20, 350],
  ["1,024 wide", 1024, 300, 704],
  ["1,280 wide", 1280, 412, 736],
  ["1,400 wide, as in the report", 1400, 464, 743],
  ["1,920 wide", 1920, 732, 736],
] as const) {
  test(`the update notice stays above the chat input: ${name}`, (t) => {
    const at = page(t, width);
    at.composer(left, composerWidth);
    at.show(width < 480 ? [width - 32, 147] : NOTICE);
    const overlaps = left + composerWidth > width - 16 - NOTICE[0];
    assert.equal(at.lift() > 0, overlaps);
    if (overlaps) assert.ok(at.gap() >= 8, `${at.gap()}px`);
    // Long input grows up, lifting the notice.
    at.composer(left, composerWidth, 320);
    if (overlaps) assert.ok(at.gap() >= 8, `${at.gap()}px`);
  });
}

test("the notice goes back to the corner when the sidebar or a wider window makes room", (t) => {
  const at = page(t, 1700);
  at.composer(622, 736);
  at.show(NOTICE);
  assert.ok(at.lift() > 0);
  at.composer(482, 736);
  assert.equal(at.lift(), 0);
});

test("a card that does not reach the chat input stays in the corner", (t) => {
  const at = page(t, 1400);
  at.composer(464, 743);
  at.show(PILL);
  assert.equal(at.lift(), 0);
  at.show(NOTICE, PILL);
  assert.ok(at.lift() > 0);
  // Dragged away by user: unstacked.
  at.show([400, 300, "fixed"], PILL);
  assert.equal(at.lift(), 0);
  at.show();
  assert.equal(at.lift(), 0);
});

test("a chat input in the middle of the page does not lift the notice", (t) => {
  const at = page(t, 1400);
  at.composer(464, 743, 102, 400);
  at.show(NOTICE);
  assert.equal(at.lift(), 0);
  at.show([448, 480]);
  assert.ok(at.lift() > 0);
});

test("each menu of the Create prompt bar moves the corner cards out of its way", () => {
  assert.match(readSrc("features/create/add-menu.tsx"), /create-pill-menu[^"]*"\s*>\s*<ClearCornerCards of="\.create-pill-menu" \/>/);
  assert.match(readSrc("features/create/composer.tsx"), /<ClearCornerCards of="\.create-popover" \/>/);
});

test("the corner cards make room for what plays a clip", () => {
  for (const [file, player] of [
    ["features/audio/simple/player.tsx", "simple-player"],
    ["features/audio/records/now-playing.tsx", "now-playing"],
  ]) {
    const source = readSrc(file);
    assert.ok(source.includes(`<ClearCornerCards of=".${player}" />`));
    assert.match(source, new RegExp(`<section[^>]*className="${player} `));
  }
});

for (const [width, height, left, top, waits] of [
  [1024, 768, 544, 178, true],
  [1440, 900, 742, 310, false],
] as const) {
  test(`a card ${waits ? "waits" : "stands"} above the open menu at ${width} wide`, (t) => {
    const at = page(t, width, height, true);
    at.show(NOTICE);
    at.composer(left, 480, 456, top);
    assert.equal(at.hidden(), waits);
  });
}

test("the update card moves above what stands at the foot of the large view", async () => {
  const { load } = createShell({
    "@/features/interface-zoom": { registerZoomScope: () => undefined },
    "@/features/images/edit-bar/edit-session": { useEditSession: () => undefined },
    "./project-submenu": { useProjectSubmenu: () => ({}) },
  });
  const { MediaViewer } = load<{ MediaViewer: (props: Record<string, unknown>) => unknown }>("../../components/media-viewer.tsx");
  const view = open(MediaViewer, () => ({ open: true, title: "Cat", noun: "image", media: true, variant: "lightbox", actions: {}, footer: "Use prompt" }));
  await view.settle();
  const [foot] = view.find("div", { "data-viewer-footer": "" });
  assert.deepEqual(foot.props.children[0], { type: "ClearCornerCards", props: { of: "[data-viewer-footer]" }, key: undefined });
  assert.match(readSrc("features/images/edit-bar/image-edit-bar.tsx"), /data-edit-bar=""[^>]*>\s*<ClearCornerCards of="\[data-edit-bar\]" \/>/);
});
