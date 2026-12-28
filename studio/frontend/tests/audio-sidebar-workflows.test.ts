// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const SIDEBAR = readSrc("components/app-sidebar.tsx");

function block(source: string, start: string, end: string): string {
  const from = source.indexOf(start);
  assert.notEqual(from, -1, `missing ${start}`);
  const to = source.indexOf(end, from + start.length);
  assert.notEqual(to, -1, `missing ${end} after ${start}`);
  return source.slice(from, to);
}

test("Audio is a plain row: its page has the tools beside it, so no menu opens on the way past", () => {
  const more = block(SIDEBAR, "{overflowNavIds.map((id) => {", "<MoreMenuItem");
  assert.match(more, /if \(id === "images"\) \{/);
  assert.match(more, /<ImagesMoreSubmenu\s+key=\{id\}\s+\{\.\.\.submenu\}\s+onPick=\{pickImagesWorkflow\}/);
  assert.match(more, /disabled: rowState\.disabled,/);
  assert.match(more, /\.\.\.sidebarSubmenuOffsets,/);
  assert.match(more, /\.\.\.moreHover\.content,/);
  assert.doesNotMatch(SIDEBAR, /AUDIO_WORKFLOWS|pickAudioWorkflow|commitWorkflow/);
  const resolves =
    SIDEBAR.match(/const rowState = resolveNavRowState\(row\);/g) ?? [];
  assert.equal(resolves.length, 2);
});

test("clicking Images in More opens the page, and the open page keeps the row out of More", () => {
  const submenu = block(
    SIDEBAR,
    "function MediaMoreSubmenu<",
    "function ImagesMoreSubmenu(",
  );
  assert.match(
    submenu,
    /onClick=\{\(event\) => \{\s*if \(disabled\) return;\s*event\.preventDefault\(\);\s*onOpen\(\);\s*\}\}/,
  );
  assert.doesNotMatch(submenu, /onKeyDown/);

  const more = block(SIDEBAR, "{overflowNavIds.map((id) => {", "<MoreMenuItem");
  assert.match(
    more,
    /onOpen: \(\) => \{\s*setMoreOpen\(false\);\s*row\.onClick\(\);\s*\},/,
  );
  assert.match(
    SIDEBAR,
    /audio: \{[\s\S]*?onClick: \(\) => \{\s*useCreateView\.getState\(\)\.setFavorites\(false\);\s*navigateFromRow\(\{ to: "\/audio" \}\);\s*closeMobileIfOpen\(\);\s*\}/,
  );

  assert.match(
    SIDEBAR,
    /const \{ inline: inlineNavIds, overflow: overflowNavIds \} = placeNavRows\(\s*sidebarNav\.map\(\(item\) => \(\{ id: item\.id, pinned: navRowPinned\(item\) \}\)\),\s*(?:\/\/[^\n]*\s*)?\(\["audio", "images", "video"\] as const\)\.find\(onPage\) \?\? null,\s*\);/,
  );
});

test("Audio is still unpinned by default", () => {
  const store = readSrc("features/settings/stores/appearance-custom-store.ts");
  assert.match(
    store,
    /SIDEBAR_NAV_DEFAULT_PINNED[^=]*= \{[^}]*\n\s*audio: false,/,
  );
});
