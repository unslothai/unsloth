// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, readText, registerBundlerResolver } from "./helpers/kit.ts";

Object.defineProperty(globalThis, "navigator", {
  configurable: true,
  value: { platform: "Win32", userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64)" },
});

const MENUS = readSrc("components/tauri/titlebar-menus.tsx");
const APP_MENU = readText("../../src-tauri/src/app_menu.rs");
const MAIN_RS = readText("../../src-tauri/src/main.rs");

const all = (source: string, pattern: RegExp) => [...source.matchAll(pattern)].map((m) => m[1]);

test("Windows and Linux offer every action of the macOS menus", () => {
  const native = all(APP_MENU, /Row::Action\(\s*"([a-z-]+)"/g).filter(
    // Settings pages are one click away in the dialog Settings… opens.
    (action) => !action.startsWith("settings-"),
  );
  const drawn = all(MENUS, /\{ action: "([a-z-]+)"/g).filter((action) => action !== "settings-about");
  assert.deepEqual([...drawn].sort(), [...native].sort());
});

test("the shell commands the menus call exist off macOS", () => {
  for (const command of ["quit_app", "paste_into_main_window"]) {
    // \s+ spans the CRLF of a Windows checkout.
    assert.match(
      APP_MENU,
      new RegExp(
        String.raw`#\[cfg\(not\(target_os = "macos"\)\)\]\s+#\[tauri::command\]\s+pub fn ${command}\(`,
      ),
    );
    assert.ok(MAIN_RS.includes(`app_menu::${command},`), command);
  }
  assert.match(MENUS, /invoke\("quit_app"\)/);
  assert.match(readSrc("lib/desktop-edit-commands.ts"), /invoke\("paste_into_main_window"\)/);
});

test("chords print as Ctrl and follow the user's shortcuts", async () => {
  registerBundlerResolver();
  const { menuShortcutLabels } = await import("../src/app/app-menu-chords.ts");
  const labels = menuShortcutLabels({});
  assert.equal(labels["new-chat"], "Ctrl+N");
  assert.equal(labels["toggle-side-panel"], "Ctrl+Alt+B");
  assert.equal(labels["go-chat"], "Ctrl+Shift+1", "the macOS Ctrl+1 is not bound here");
  assert.equal(labels["log-out"], null);
  assert.equal(menuShortcutLabels({ toggleSidebar: { primary: "Mod+KeyJ" } } as never)["toggle-sidebar"], "Ctrl+J");
  assert.equal(menuShortcutLabels({ findInPage: { primary: "Mod+KeyO" } } as never)["open-folder"], null);
});

test("Edit items are enabled only when they would do something", async () => {
  const { canEdit } = await import("../src/lib/desktop-edit-commands.ts");
  const target = (editable: boolean, selected: boolean) => ({ element: null, range: null, editable, selected });
  const enabled = (editable: boolean, selected: boolean) =>
    (["undo", "redo", "cut", "copy", "paste", "delete", "selectAll"] as const).filter((c) =>
      canEdit(c, target(editable, selected)),
    );
  assert.deepEqual(enabled(false, false), ["selectAll"]);
  assert.deepEqual(enabled(false, true), ["copy", "selectAll"]);
  // execCommand("delete") with only a caret would eat the character before it.
  assert.deepEqual(enabled(true, false), ["undo", "redo", "paste", "selectAll"]);
  assert.deepEqual(enabled(true, true), ["undo", "redo", "cut", "copy", "paste", "delete", "selectAll"]);
});

test("a menu used over a dialog does not dismiss it", () => {
  assert.equal(MENUS.match(/data-window-chrome=""/g)?.length, 2, "the bar and its popups");
  assert.match(readSrc("components/ui/dialog.tsx"), /closest\?\.\("\[data-window-chrome\]/);
});

test("Ctrl+W in the browser panel closes its tab, not the window, and keeps the focus there", () => {
  const panel = readSrc("features/browser/browser-panel.tsx");
  const handler = panel.slice(panel.indexOf("menuKeyPressed(event.nativeEvent, CLOSE_CHORD)"));
  assert.match(
    handler,
    /^[^}]*?event\.preventDefault\(\);[\s\S]*?closeTab\(activeTabId\);[\s\S]*?\[aria-selected="true"\]'\)\?\.focus\(\)/,
  );
});

test("the full screen title bar hides again after a menu closes", () => {
  assert.match(MENUS, /run\?\.\(\);\s*onClosed\?\.\(\);/);
  assert.match(
    readSrc("components/tauri/window-titlebar.tsx"),
    /<TitlebarMenus onClosed=\{fullscreen \? scheduleHide : undefined\} \/>/,
  );
});

test("only Chat's New chat button moves to the edge when the sidebar is collapsed", () => {
  const provider = readSrc("app/provider.tsx");
  const chrome = provider.slice(provider.indexOf("const CUSTOM_CHROME_STYLE = {"));
  assert.match(chrome, /"--studio-collapsed-chat-controls-inset": "12px"/);
  assert.match(chrome, /"--studio-collapsed-new-chat-inset": "4px"/);
  assert.doesNotMatch(readSrc("features/create/create-layout.tsx"), /collapsed-new-chat-inset/);
});
