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
const { placedLeft } = load<typeof import("../src/components/media-zoom.tsx")>("../../components/media-zoom.tsx");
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

test("the wall and closed settings chosen after the update are kept by the next visit", async () => {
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
  stored.set(key, JSON.stringify({ state: { single: { image: false, video: false }, panelOpen: false }, version: 3 }));
  assert.deepEqual(seen(), { single: { image: true, video: true }, panelOpen: null });
  const page = visit();
  page.setSingle("image", false);
  page.setPanelOpen(false);
  for (const _ of [1, 2]) assert.deepEqual(seen(), { single: { image: false, video: true }, panelOpen: false });
  assert.equal(JSON.parse(stored.get(key)!).version, 4);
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

test("an opened picture has its prompt where the page's is and its thumbnails where the strip is", () => {
  const box = (left: number, width: number, bottom = 1080) => ({ left, width, right: left + width, bottom });
  const at = viewerPlace(box(280, 1304), box(452, 960), 12, { width: 1920, height: 1080 });
  assert.deepEqual(at?.bar, { left: 452, width: 960, bottom: 12 });
  assert.equal(at?.rail, 1920 - 1584 + 18);
  assert.equal(at?.railBottom, 0);
  assert.equal(viewerPlace(box(280, 804, 768), box(304, 756, 768), 12, { width: 1366, height: 768 })?.railBottom, 76);
  assert.equal(at?.middle, 280 + 652);
  const room = { top: 0, bottom: 0, left: at!.left, right: at!.right, middle: at!.middle };
  assert.equal(placedLeft(600, 1920, room), 932 - 300);
  assert.equal(placedLeft(1000, 1920, room), 1920 - at!.right - 1000);
  assert.equal(placedLeft(600, 1920, { ...room, left: 0, right: 0, middle: undefined }), 660);
  assert.equal(viewerPlace(box(0, 390, 800), box(8, 374, 800), 8, { width: 390, height: 800 }), null);
  const noPrompt = viewerPlace(box(280, 1640), box(0, 0, 0), 0, { width: 1920, height: 1080 });
  assert.deepEqual(noPrompt?.bar, { left: 690, width: 820, bottom: 16 });
});
