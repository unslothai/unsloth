// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import test from "node:test";

import { blurInsideClosingDialog } from "../src/lib/closing-dialog-focus.ts";
import {
  PINNED_POINTER_EVENTS,
  pinPointerListenerRegions,
} from "../src/lib/pointer-listener-pin.ts";
import { relayoutUnderScrollbar, scrollbarRelayoutRef } from "../src/lib/scrollbar-relayout.ts";
import { dropViewportStyle, selectViewportStyle, VIEWPORT_CSS } from "../vite-plugin-select-style.ts";
import { readSrc, readText } from "./helpers/kit.ts";

function rule(css: string, selector: string): string {
  const at = css.indexOf(`${selector} {`);
  assert.ok(at >= 0, `missing rule ${selector}`);
  return css.slice(at, css.indexOf("}", at) + 1);
}

test("react-remove-scroll resolves to the listener-free scroll lock, and only the bare specifier", () => {
  const config = readText("../vite.config.ts");
  assert.match(
    config,
    /find: \/\^react-remove-scroll\$\/,\s*replacement: path\.resolve\(__dirname, "\.\/src\/lib\/remove-scroll\.tsx"\)/,
  );
  // An unanchored alias would swallow the library's own UI import.
  assert.match(readSrc("lib/remove-scroll.tsx"), /from "react-remove-scroll\/UI"/);
});

test("the scroll lock keeps the body counter and adds no listeners or stylesheets", () => {
  const source = readSrc("lib/remove-scroll.tsx").replace(/\/\*[\s\S]*?\*\//g, "");
  assert.match(source, /data-scroll-locked/);
  assert.doesNotMatch(source, /addEventListener|createElement\(|<style|styleSingleton/);
  assert.match(source, /export const RemoveScroll\b/);
  // JSX skips the library's defaultProps, so set Radix's defaults.
  assert.match(source, /enabled = true, removeScrollBar = true, inert = false/);
  assert.match(source, /classNames: RemoveScrollUI\.classNames/);
});

test("the lock's body styles are static, with what react-remove-scroll-bar injected", () => {
  const lock = rule(readSrc("index.css"), "body[data-scroll-locked]");
  for (const declaration of [
    "overflow: hidden !important;",
    "overscroll-behavior: contain;",
    "position: relative !important;",
    "margin-right: 0 !important;",
  ]) {
    assert.ok(lock.includes(declaration), `body[data-scroll-locked] lost ${declaration}`);
  }
});

test("on screen <body> already has the lock's overflow and position, so a lock toggle is a no-op", () => {
  const css = readSrc("index.css");
  assert.match(
    css,
    /@media screen \{\s*body \{\s*overflow: hidden;\s*position: relative;\s*\}\s*\}/,
  );
  const lock = rule(css, "body[data-scroll-locked]");
  assert.ok(lock.includes("overflow: hidden !important;") && lock.includes("position: relative !important;"));
});

test("#root is never the first or last child of <body>, so portals and focus guards leave its styles alone", () => {
  const body = /<body>([\s\S]*)<\/body>/.exec(readText("../index.html").replace(/<!--[\s\S]*?-->/g, ""));
  assert.ok(body, "index.html lost its <body>");
  // The build moves the script to <head>, so it does not count as a neighbour.
  const tags = body[1].replace(/<script[\s\S]*?<\/script>/g, "").match(/<[a-z]+[^>]*>/g);
  assert.deepEqual(tags, ["<template>", '<div id="root">', "<template>"]);
});

test("the login and change-password pages scroll in their own <main>, now that <body> never does", () => {
  const hiddenRouteMain = /<main className="([^"]*--studio-hidden-route-top-inset[^"]*)"/.exec(
    readSrc("app/routes/__root.tsx"),
  );
  assert.ok(hiddenRouteMain, "the hidden-navbar <main> is gone");
  const classes = hiddenRouteMain[1].split(" ");
  assert.ok(classes.includes("h-dvh") && classes.includes("overflow-y-auto"), hiddenRouteMain[1]);
});

test("document pointer listeners are pinned once per type, before the app mounts", () => {
  const added: [string, unknown][] = [];
  const target = {
    addEventListener(type: string, listener: unknown) {
      added.push([type, listener]);
    },
  };
  pinPointerListenerRegions(target);
  pinPointerListenerRegions(target);
  assert.deepEqual(
    [...new Set(added.map(([type]) => type))].sort(),
    [...PINNED_POINTER_EVENTS].sort(),
  );
  assert.equal(new Set(added.map(([, listener]) => listener)).size, 1);
  for (const type of ["pointermove", "pointerleave", "pointerout", "pointerdown", "pointerup"]) {
    assert.ok((PINNED_POINTER_EVENTS as readonly string[]).includes(type), type);
  }
  const main = readSrc("main.tsx");
  assert.match(main, /pinPointerListenerRegions\(document\);/);
  assert.ok(main.indexOf("pinPointerListenerRegions(document)") < main.indexOf("root.render("));
});

function dialog(state: string, role = "dialog", holds = true) {
  return {
    getAttribute: (name: string) => (name === "data-state" ? state : null),
    matches: (selector: string) => selector.includes(`[role="${role}"]`),
    contains: () => holds,
  };
}

test("a closing dialog gives up focus when its exit animation starts", () => {
  let blurred = 0;
  const active = { blur: () => void blurred++ };
  assert.equal(blurInsideClosingDialog(dialog("closed"), active), true);
  assert.equal(blurInsideClosingDialog(dialog("closed", "alertdialog"), active), true);
  assert.equal(blurred, 2);
  assert.equal(blurInsideClosingDialog(dialog("open"), active), false);
  assert.equal(blurInsideClosingDialog(dialog("closed", "menu"), active), false);
  assert.equal(blurInsideClosingDialog(dialog("closed", "dialog", false), active), false);
  assert.equal(blurInsideClosingDialog(null, active), false);
  assert.equal(blurInsideClosingDialog(dialog("closed"), null), false);
  assert.equal(blurred, 2);
  assert.match(readSrc("main.tsx"), /watchClosingDialogFocus\(document\);/);
});

test("the side pane sits under the same modal cover as the thread", () => {
  const css = readSrc("index.css");
  const selector =
    "[data-modal-lock-region] .chat-artifact-pop-surface .side-pane-lock-cover::after,\n\t[data-modal-lock-region].chat-artifact-pop-surface .side-pane-lock-cover::after";
  const cover = rule(css, selector);
  // will-change makes a layer, or Chromium's compositor scrolls the pane beneath.
  for (const declaration of ['content: "";', "position: absolute;", "inset: 0;", "pointer-events: auto;", "will-change: transform;"]) {
    assert.ok(cover.includes(declaration), `side pane cover lost ${declaration}`);
  }
  const z = Number(/z-index: (\d+);/.exec(cover)?.[1]);
  assert.ok(z > 0 && z < 50, `cover z-index ${z} must sit under the z-50 portaled layers`);
  assert.match(rule(css, '.chat-artifact-pop-surface[data-artifact-surface-visible="true"]'), /pointer-events: auto;/);
  // An :is() subject restyled the thread, so pane roots take a static class.
  assert.match(readSrc("features/browser/browser-panel.tsx"), /"side-pane-lock-cover relative flex h-full min-h-0 flex-col overflow-hidden/);
  assert.match(readSrc("features/chat/components/research-activity-panel.tsx"), /"relative flex min-h-0 flex-col[\s\S]{0,120}variant === "panel" && "side-pane-lock-cover"/);
});

test("pointer-events-auto restorations go inert in a lower modal layer, not in the page", () => {
  const css = readSrc("index.css");
  const lower =
    ':is([role="dialog"], [role="alertdialog"], [role="menu"], [role="listbox"])[data-modal-lock-lower] .pointer-events-auto:not([data-radix-popper-content-wrapper] *)';
  assert.match(rule(css, lower), /pointer-events: none !important;/);
  assert.match(readSrc("features/chat/components/skills-section.tsx"), /className="pointer-events-auto absolute inset-0/);
  // No page-wide rule: dialogs portaled into the page host live comboboxes.
  assert.doesNotMatch(css, /\[data-slot="sidebar-inset"\] \.pointer-events-auto/);
  const not =
    ':not(.aui-thread-root *):not([role="dialog"] *):not([role="alertdialog"] *):not([data-radix-popper-content-wrapper] *):not(.modal-pe-live):not(.modal-pe-live *)';
  const page = `[data-modal-lock-region] :is(.pointer-events-auto, .sidebar-row-action)${not},\n\t:is([data-modal-lock-region], [data-modal-lock-path]):is(.pointer-events-auto, .sidebar-row-action)${not}`;
  assert.match(rule(css, page), /pointer-events: none !important;/);
  const live: Array<[string, RegExp]> = [
    ["components/tauri/window-titlebar.tsx", /"modal-pe-live pointer-events-none absolute inset-x-0 top-0 z-\[70\]/],
    ["components/tauri/startup-screen.tsx", /"pointer-events-auto modal-pe-live fixed inset-0 z-\[9999\]"/],
    ["components/ui/sonner.tsx", /toast: "cn-toast modal-pe-live pointer-events-auto glass-card"/],
    ["components/ui/combobox.tsx", /"isolate z-\[120\] modal-pe-live pointer-events-auto"/],
    ["features/interface-zoom/components/interface-zoom.tsx", /"modal-pe-live interface-zoom-position pointer-events-auto/],
    ["app/provider.tsx", /data-tauri-drag-region=\{true\}[\s\S]{0,80}"pointer-events-auto modal-pe-live /],
    ["features/hub/download-manager/download-manager-panel.tsx", /"hub-download-fab pointer-events-auto modal-pe-live glass-card"/],
    ["features/hub/download-manager/download-manager-panel.tsx", /"hub-download-panel pointer-events-auto modal-pe-live /],
  ];
  for (const [file, re] of live) assert.match(readSrc(file), re, file);
  assert.equal(readSrc("app/provider.tsx").match(/data-testid="overlay-rail"\s+data-overlay-rail=""/g)?.length, 2);
  assert.equal(readSrc("components/tauri/window-titlebar.tsx").match(/"pointer-events-auto fixed /g), null);
});

test("the select viewport's stylesheet is static, not mounted and removed with every menu", () => {
  const path = createRequire(import.meta.url).resolve("@radix-ui/react-select").replace(/index\.js$/, "index.mjs");
  const library = readFileSync(path, "utf8");
  const code = dropViewportStyle(library);
  assert.ok(code, "Radix Select changed its <style>: update vite-plugin-select-style.ts and index.css");
  assert.doesNotMatch(code, /"style",\s*\{/);
  assert.match(code, /"data-radix-select-viewport": ""/);
  // A library that differs in any way keeps its own <style>.
  assert.equal(dropViewportStyle(code), null);
  assert.equal(dropViewportStyle(library.replace("scrollbar-width:none", "scrollbar-width:thin")), null);
  assert.equal(dropViewportStyle(library + library), null);
  const flat = (text: string) => text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\s+|;(?=\s*\})/g, "");
  assert.ok(flat(readSrc("index.css")).includes(flat(VIEWPORT_CSS)), "index.css lost the rules Radix Select had");
  const { filter } = selectViewportStyle().transform as { filter: { id: RegExp } };
  for (const id of [path, path.replaceAll("/", "\\"), `${path}?v=1`]) assert.match(id, filter.id);
  assert.equal(readText("../vite.config.ts").match(/selectViewportStyle\(\)/g)?.length, 2);
});

test("select rows that WebKit left under a new scrollbar are laid out again, and no others", () => {
  const scroller = ([offsetWidth, clientWidth, scrollWidth]: readonly number[]) => {
    const writes: string[] = [];
    const style = { set paddingRight(value: string) { writes.push(value); } };
    return { writes, element: { offsetWidth, clientWidth, scrollWidth, style } as unknown as HTMLElement };
  };
  for (const [sizes, writes] of [
    [[241, 233, 241], ["1px", ""]],
    [[241, 233, 233], []],
    [[241, 241, 300], []],
  ] as const) {
    const { element, writes: made } = scroller(sizes);
    relayoutUnderScrollbar(element);
    assert.deepEqual(made, writes, sizes.join());
  }
  assert.equal(scrollbarRelayoutRef(null), undefined);
  assert.match(readSrc("components/ui/select.tsx"), /<SelectPrimitive\.Viewport\s+ref=\{scrollbarRelayoutRef\}/);
});
