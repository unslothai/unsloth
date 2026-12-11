// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { readSrc } from "./helpers/kit.ts";

test("the editor preview is a browser tab, opened once per chat", () => {
  assert.match(readSrc("features/browser/store.ts"), /export type InternalPage = "history" \| "downloads" \| "bookmarks" \| "editor";/);
  assert.match(readSrc("features/browser/internal-pages.tsx"), /if \(page === "editor"\) return <EditorPage tabId=\{tabId\} \/>;/);
  // A reload brings the tab back like the other internal pages.
  assert.match(readSrc("features/browser/tab-session.ts"), /\["history", "downloads", "bookmarks", "editor"\] satisfies InternalPage\[\]/);
  const toggle = readSrc("features/browser/editor-preview-tab.ts");
  assert.match(toggle, /if \(state\.open && front && isEditorPreviewTab\(front\)\) \{\s*state\.closeTab\(front\.id\);/);
  assert.match(toggle, /state\.openInternal\("editor"\);/);
  // Keyed on what the tab shows now: a tab that moved on to a page is not closed as the preview.
  assert.match(toggle, /return entry\.kind === "internal" && entry\.page === "editor";/);
});

test("a running editor preview survives the browser's tab eviction", () => {
  // Unmounting ends the live session, so the editor tab is kept mounted like a typed draft.
  assert.match(
    readSrc("features/browser/browser-panel.tsx"),
    /const kept = new Set\(\s*tabs\.filter\(\(tab\) => tab\.typedAt !== undefined \|\| isEditorPreviewTab\(tab\)\)\.map\(\(tab\) => tab\.id\),\s*\);[\s\S]*?index >= recent\.length - MAX_MOUNTED_TABS \|\| kept\.has\(id\)/,
  );
});

test("the browser menu, its chord and the new tab card open the editor tab", () => {
  const menu = readSrc("features/browser/browser-toggle.tsx");
  assert.match(menu, /useShortcut\(\s*"toggleEditorPreview",[\s\S]*?toggleEditorPreviewTab\(\);[\s\S]*?\{ enabled: active \},/);
  assert.match(menu, /toggleEditorPreviewTab\(\);\s*\}\}\s*>\s*<HugeiconsIcon icon=\{ThreeDViewIcon\}/);
  assert.doesNotMatch(menu, /setFloating|newTabFloating/);
  assert.match(readSrc("features/browser/new-tab-page.tsx"), /onClick=\{\(\) => useBrowserStore\.getState\(\)\.openInternal\("editor"\)\}/);
});

test("off mobile the chat header has no editor preview button of its own", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  assert.match(page, /\{view\.mode === "single" && isMobile \? \(\s*<Tooltip>\s*<TooltipPrimitive\.Trigger asChild=\{true\}>\s*<button\s*type="button"\s*aria-label="Editor preview"/);
  assert.match(page, /if \(isMobile\) setEditorPreviewOpen\(true\);\s*else useBrowserStore\.getState\(\)\.openInternal\("editor"\);/);
});

test("the browser's own menu lists the editor tab beside its other pages", () => {
  assert.match(
    readSrc("features/browser/browser-panel.tsx"),
    /store\.openInternal\("history"\)\}>\s*\{t\("browser\.pages\.history"\)\}\s*<\/DropdownMenuItem>\s*<DropdownMenuItem onSelect=\{\(\) => store\.openInternal\("editor"\)\}>/,
  );
});
