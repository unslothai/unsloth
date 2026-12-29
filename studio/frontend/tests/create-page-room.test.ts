// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { viewerPlace } from "../src/features/create/viewer-place-math.ts";
import { open } from "./helpers/component-view.ts";
import { createShell } from "./helpers/create-shell.ts";
import { readSrc } from "./helpers/kit.ts";

const { view, store, load } = createShell();
const { migrateCreateView, panelShown } = store;
const now = () => panelShown(view.getState());

test("a page seen for the first time opens on one large picture, and on the wall once that was chosen", () => {
  assert.deepEqual(view.getState().single, { image: true, video: true });
  view.getState().setSingle("image", false);
  assert.deepEqual(view.getState().single, { image: false, video: true });
});

test("what an older version stored unasked is dropped once; what was chosen stays", () => {
  const old = { panelOpen: false, single: { image: false, video: false }, toolMenu: "closed", tileHeight: 300 };
  assert.deepEqual(migrateCreateView(old, 3), { toolMenu: "closed", tileHeight: 300 });
  assert.deepEqual(migrateCreateView({ ...old, panelOpen: true }, 3), { toolMenu: "closed", tileHeight: 300, panelOpen: true });
  assert.deepEqual(migrateCreateView(old, 2), { toolMenu: "closed" });
  assert.deepEqual(migrateCreateView(undefined, 0), {});
  assert.match(readSrc("features/create/create-store.ts"), /version: 4,\s*migrate: migrateCreateView,/);
});

test("the settings stand open on a wide page until they are closed, and stay as they were left", () => {
  const { setPanelRoom, setPanelOpen } = view.getState();
  setPanelRoom("beside");
  assert.equal(now(), false);
  setPanelRoom("wide");
  assert.equal(now(), true);
  setPanelOpen(false);
  assert.equal(now(), false);
  setPanelOpen(true);
  setPanelRoom("beside");
  assert.equal(now(), true);
});

test("a narrow window starts with the settings shut and says nothing about a wide one", () => {
  const { setPanelRoom, setPanelOpen } = view.getState();
  setPanelOpen(true);
  setPanelRoom("over");
  assert.equal(now(), false);
  setPanelOpen(true);
  assert.equal(now(), true);
  setPanelOpen(false);
  assert.equal(view.getState().panelOpen, true);
  setPanelRoom("wide");
  assert.equal(now(), true);
});

function composer() {
  const box = { scrollHeight: 200, scrollTop: 90, focus: () => undefined };
  const { ComposerPrompt } = load<{ ComposerPrompt: (props: object) => unknown }>("composer.tsx");
  const styles = { paddingTop: "5px", paddingBottom: "11px", lineHeight: "24px" };
  Object.assign(globalThis, { getComputedStyle: () => styles, document: { hasFocus: () => true } });
  let text = "";
  const page = open(ComposerPrompt, () => ({ save: { text, kind: "image" }, children: null }));
  const frame = () => page.find("div").find(({ props }) => "data-prompt-size" in props)!.props;
  const settle = async () => {
    await page.settle();
    frame().ref.current ??= { querySelector: () => box };
    text = "A lighthouse at dusk, and much more";
    await page.settle();
  };
  const leave = (relatedTarget: unknown = null) =>
    frame().onBlur({ currentTarget: { contains: (node: unknown) => node === "inside" }, relatedTarget });
  return { box, frame, settle, leave, button: () => page.find("TooltipIconButton")[0]?.props };
}

test("the prompt grows while it is written in and goes back when the page is used", async () => {
  const { box, frame, settle, leave } = composer();
  await settle();
  assert.equal(frame()["data-prompt-size"], "rest");
  frame().onFocus({ target: "a button beside it" });
  await settle();
  assert.equal(frame()["data-prompt-size"], "rest");
  frame().onFocus({ target: box });
  await settle();
  assert.equal(frame()["data-prompt-size"], "writing");
  leave("inside");
  await settle();
  assert.equal(frame()["data-prompt-size"], "writing");
  Object.assign(document, { hasFocus: () => false });
  leave();
  await settle();
  assert.equal(frame()["data-prompt-size"], "writing");
  Object.assign(document, { hasFocus: () => true });
  leave();
  await settle();
  assert.equal(frame()["data-prompt-size"], "rest");
  assert.equal(box.scrollTop, 0);
  frame().onInput({ target: box });
  await settle();
  view.getState().startRun("image");
  await settle();
  assert.equal(frame()["data-prompt-size"], "rest");
});

test("a long prompt can be opened tall, and Escape closes that first", async () => {
  const { frame, settle, button } = composer();
  await settle();
  assert.equal(button().tooltip, "chatComposer.expand");
  button().onClick();
  await settle();
  assert.equal(frame()["data-prompt-size"], "tall");
  assert.equal(button()["aria-expanded"], true);
  const event = { key: "Escape", defaultPrevented: false, preventDefault: () => (event.defaultPrevented = true), stopPropagation: () => undefined };
  frame().onKeyDown(event);
  await settle();
  assert.equal(event.defaultPrevented, true);
  assert.equal(frame()["data-prompt-size"], "writing");
});

test("the page keeps room for one line of prompt, whatever is written", () => {
  const dock = readSrc("features/create/create-layout.tsx");
  const paint = /const paint = \(\) => \{([\s\S]*?)\n {4}\};/.exec(dock)?.[1].replace("<HTMLElement>", "");
  const room = (height: number) => {
    const set: Record<string, string> = {};
    const box = { offsetHeight: height };
    new Function("dock", "stage", "getComputedStyle", paint!)(
      { offsetHeight: 84 + height, querySelector: () => box },
      { style: { setProperty: (name: string, value: string) => (set[name] = value) } },
      () => ({ minHeight: "42px" }),
    );
    assert.equal(set["--create-dock-top"], `${84 + height}px`);
    return set["--create-dock-height"];
  };
  assert.deepEqual([42, 64, 112, 480].map(room), ["126px", "126px", "126px", "126px"]);
});

test("an opened picture has its prompt where the page's is and its thumbnails where the strip is", () => {
  const box = (left: number, width: number, bottom = 1080) => ({ left, width, right: left + width, bottom });
  const at = viewerPlace(box(280, 1304), box(452, 960), 12, { width: 1920, height: 1080 });
  assert.deepEqual(at?.bar, { left: 452, width: 960, bottom: 12 });
  assert.equal(at?.rail, 1920 - 1584 + 18);
  assert.equal(at!.left + (1920 - at!.right), 2 * (280 + 652));
  assert.equal(viewerPlace(box(0, 390, 800), box(8, 374, 800), 8, { width: 390, height: 800 }), null);
  const noPrompt = viewerPlace(box(280, 1640), box(0, 0, 0), 0, { width: 1920, height: 1080 });
  assert.deepEqual(noPrompt?.bar, { left: 690, width: 820, bottom: 16 });
});
