// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { viewerPlace } from "../src/features/create/viewer-place-math.ts";
import { open } from "./helpers/component-view.ts";
import { createShell } from "./helpers/create-shell.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { view, store, load } = createShell();
const { migrateCreateView, panelShown } = store;
const now = () => panelShown(view.getState());

test("the pages open on the wall, and on one large picture only where that was chosen", () => {
  assert.deepEqual(view.getState().single, { image: false, video: false });
  view.getState().setSingle("image", true);
  assert.deepEqual(view.getState().single, { image: true, video: false });
});

test("what a release stored is kept; what version 4 turned on for everyone is not", () => {
  const old = { panelOpen: false, single: { image: true, video: false }, toolMenu: "closed", tileHeight: 300 };
  const { panelOpen: _, ...chosen } = old;
  assert.deepEqual(migrateCreateView(old, 3), chosen);
  assert.deepEqual(migrateCreateView({ ...old, panelOpen: true }, 3), { ...chosen, panelOpen: true });
  assert.equal("tileHeight" in migrateCreateView(old, 2), false);
  assert.deepEqual(migrateCreateView(undefined, 0), {});
  assert.deepEqual(
    migrateCreateView({ ...old, toolMenu: "hidden", audioToolMenu: "hidden", stripHidden: true }, 4),
    { panelOpen: false, tileHeight: 300 },
  );
});

test("the view and closed settings chosen after the update are kept by the next visit", async () => {
  const stored = new Map<string, string>();
  const localStorage = {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => void stored.set(key, value),
    removeItem: (key: string) => void stored.delete(key),
  };
  Object.assign(globalThis, { localStorage, window: { localStorage } });
  const real = {
    react: {},
    zustand: await import("zustand"),
    "zustand/middleware": await import("zustand/middleware"),
    "@/lib/strip-selection": await import("../src/lib/strip-selection.ts"),
    "./wall-sort": await import("../src/features/create/wall-sort.ts"),
  };
  const visit = () =>
    loadWithStubs<typeof store>(new URL("../src/features/create/create-store.ts", import.meta.url), real).useCreateView.getState();
  const seen = () => {
    const { single, panelOpen } = visit();
    return { single, panelOpen };
  };
  const key = "unsloth_create_view";
  stored.set(key, JSON.stringify({ state: { single: { image: true, video: true }, panelOpen: null }, version: 4 }));
  assert.deepEqual(seen(), { single: { image: false, video: false }, panelOpen: null });
  assert.equal(visit().rounded, true);
  const page = visit();
  page.setSingle("image", true);
  page.setPanelOpen(false);
  page.setRounded(false);
  for (const _ of [1, 2]) assert.deepEqual(seen(), { single: { image: true, video: false }, panelOpen: false });
  assert.equal(visit().rounded, false);
  assert.equal(JSON.parse(stored.get(key)!).version, 5);
});

test("the settings open by themselves from a page 1920px wide", () => {
  assert.match(readSrc("features/create/create-layout.tsx"), /const WIDE_REM = 120;/);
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
  const heard: Record<string, () => void> = {};
  const window = {
    addEventListener: (name: string, run: () => void) => void (heard[name] = run),
    removeEventListener: () => undefined,
    setTimeout,
    clearTimeout,
  };
  Object.assign(globalThis, { window, getComputedStyle: () => styles, document: { hasFocus: () => true } });
  let text = "";
  const page = open(ComposerPrompt, () => ({ text, children: null }));
  const frame = () => page.find("div").find(({ props }) => "data-prompt-size" in props)!.props;
  const settle = async () => {
    await page.settle();
    frame().ref.current ??= { querySelector: () => box };
    text = "A lighthouse at dusk, and much more";
    await page.settle();
  };
  const leave = (relatedTarget: unknown = null) =>
    frame().onBlur({ currentTarget: { contains: (node: unknown) => node === "inside" }, relatedTarget });
  return { box, frame, settle, leave, heard, button: () => page.find("TooltipIconButton")[0]?.props };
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

test("the prompt keeps its size while something is pressed, until a second click could no longer follow", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { box, frame, settle, leave, heard } = composer();
  await settle();
  const size = async () => {
    await settle();
    return frame()["data-prompt-size"];
  };
  heard.pointerdown();
  frame().onFocus({ target: box });
  assert.equal(await size(), "rest");
  heard.pointerup();
  t.mock.timers.tick(200);
  heard.pointerdown();
  t.mock.timers.tick(1000);
  assert.equal(await size(), "rest");
  heard.pointerup();
  t.mock.timers.tick(300);
  assert.equal(await size(), "writing");
  heard.pointerdown();
  leave();
  assert.equal(await size(), "writing");
  heard.pointercancel();
  t.mock.timers.tick(300);
  assert.equal(await size(), "rest");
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

test("a short prompt has the whole width: nothing sits beside it", async () => {
  const { box, settle, button } = composer();
  box.scrollHeight = 40;
  await settle();
  assert.equal(button(), undefined);
  assert.match(readSrc("features/create/ideas.tsx"), /\{prompt\.trim\(\) && \(\s*<SaveThisPrompt text=\{prompt\} kind=\{saveAs\} \/>/);
});

test("the page keeps room for one line of prompt, whatever is written; thumbnails it would cover end above it", () => {
  const dock = readSrc("features/create/create-layout.tsx");
  const paint = /const paint = \(\) => \{([\s\S]*?)\n {4}\};/.exec(dock)?.[1].replace("<HTMLElement>", "");
  const heights = (height: number, page: number) => {
    const set: Record<string, string> = {};
    const box = { offsetHeight: height };
    const read = (size: number) => {
      assert.deepEqual(set, {}, "a read after a write lays the whole page out again");
      return size;
    };
    new Function("dock", "stage", "getComputedStyle", "STRIP_ROOM", "uiSpaceScale", paint!)(
      { get offsetHeight() { return read(84 + height); }, get offsetWidth() { return read(756); }, querySelector: () => box },
      { get clientWidth() { return read(page); }, style: { setProperty: (name: string, value: string) => (set[name] = value) } },
      () => ({ minHeight: "42px" }),
      100,
      1,
    );
    return [set["--create-dock-height"], set["--create-dock-top"], set["--create-strip-bottom"]];
  };
  for (const height of [42, 64, 112, 480]) {
    assert.deepEqual(heights(height, 804), ["126px", `${84 + height}px`, `${92 + height}px`]);
    assert.deepEqual(heights(height, 1304), ["126px", `${84 + height}px`, "0px"]);
  }
});

test("an opened picture, its prompt and its thumbnails go by the window, not by the page beside the settings", () => {
  const at = viewerPlace(1920);
  assert.deepEqual(at?.bar, { left: 628, width: 664, bottom: 16 });
  assert.deepEqual([at?.side, at?.rail, at?.arrow], [166, 18, 98]);
  const small = viewerPlace(800)!;
  assert.equal(small.bar.left + small.bar.width / 2, 400);
  assert.ok(small.bar.left + small.bar.width <= 800 - small.rail - 80, "the prompt ends before the thumbnails");
  assert.equal(viewerPlace(390), null);
  assert.equal(viewerPlace(600, 0.8), null, "a phone's thumbnails are a strip below at any interface size");
  assert.ok(viewerPlace(640, 0.8));
  const large = viewerPlace(1920, 4 / 3)!;
  assert.ok(large.arrow >= large.rail + 80 * (4 / 3) - 1, "the next arrow clears larger thumbnails");
});
