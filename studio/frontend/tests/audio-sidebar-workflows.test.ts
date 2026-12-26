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

test("the Images, Video and Audio rows only open their page, whose own menu has the tools", () => {
  assert.doesNotMatch(SIDEBAR, /NavDisclosure|WorkflowList|Show workflows/);
  const rows = block(SIDEBAR, "{inlineNavIds.map((id) => {", "{showHolidayRow");
  assert.match(rows, /active=\{row\.active\}/);
  assert.doesNotMatch(rows, /overlay/);
});

test("a flyout's Audio pick reaches the page as a request", () => {
  const pick = block(SIDEBAR, "const pickAudioWorkflow =", "};");
  assert.match(
    pick,
    /useAudioWorkspaceStore\.getState\(\)\.requestWorkflow\(workflowId\);/,
  );
  assert.match(pick, /navigate\(\{ to: "\/audio" \}\);/);
  assert.match(pick, /closeMobileIfOpen\(\);/);
  assert.doesNotMatch(SIDEBAR, /commitWorkflow/);
});

test("More opens Audio's workflows in a submenu that keeps the flyout open on the way in", () => {
  const more = block(SIDEBAR, "{overflowNavIds.map((id) => {", "<MoreMenuItem");
  assert.match(more, /if \(id === "images" \|\| id === "audio"\) \{/);
  assert.match(
    more,
    /<AudioMoreSubmenu\s+key=\{id\}\s+\{\.\.\.submenu\}\s+onPick=\{pickAudioWorkflow\}/,
  );
  assert.match(more, /disabled: rowState\.disabled,/);
  assert.match(more, /\.\.\.sidebarSubmenuOffsets,/);
  assert.match(more, /\.\.\.moreHover\.content,/);
  const resolves =
    SIDEBAR.match(/const rowState = resolveNavRowState\(row\);/g) ?? [];
  assert.equal(resolves.length, 2);

  const submenu = block(
    SIDEBAR,
    "function MediaMoreSubmenu<",
    "function ImagesMoreSubmenu(",
  );
  assert.match(submenu, /<DropdownMenuSubTrigger/);
  assert.match(
    submenu,
    /className=\{cn\("gap-2\.5", active && "bg-accent\/60"\)\}/,
  );
  assert.match(submenu, /<DropdownMenuSubContent \{\.\.\.contentProps\}/);
  assert.match(submenu, /tabs\.map/);
  assert.match(submenu, /onSelect=\{\(\) => onPick\(tab\.id\)\}/);
  assert.match(submenu, /current === tab\.id && "bg-accent\/60"/);
  assert.doesNotMatch(submenu, /max-h/);

  const audio = block(
    SIDEBAR,
    "function AudioMoreSubmenu(",
    "export function AppSidebar()",
  );
  assert.match(audio, /tabs=\{AUDIO_WORKFLOWS\}/);
  assert.match(
    audio,
    /const current = props\.active \? \(requested \?\? workflow\) : null;/,
  );
  assert.match(audio, /enabled=\{audioWorkflowAlwaysEnabled\}/);
});

test("clicking Audio in More opens the page, and the open page keeps the row out of More", () => {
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
    /audio: \{[\s\S]*?onClick: \(\) => \{\s*navigateFromRow\(\{ to: "\/audio" \}\);\s*closeMobileIfOpen\(\);\s*\}/,
  );

  assert.match(
    SIDEBAR,
    /const \{ inline: inlineNavIds, overflow: overflowNavIds \} = placeNavRows\(\s*sidebarNav\.map\(\(item\) => \(\{ id: item\.id, pinned: navRowPinned\(item\) \}\)\),\s*\(\["audio", "images", "video"\] as const\)\.find\(\(id\) => navRows\[id\]\.active\) \?\? null,\s*\);/,
  );
});

test("a nav row's New pill sits beside its label", () => {
  const item = block(
    SIDEBAR,
    "function NavItem(",
    "const WORKFLOW_UNAVAILABLE",
  );
  assert.match(
    item,
    /<span className=\{cn\(NAV_TAG, "group-data-\[collapsible=icon\]:hidden"\)\}>\{badge\}/,
  );
  const more = block(
    SIDEBAR,
    "{overflowNavIds.map((id) => {",
    "<DropdownMenuSeparator",
  );
  assert.match(more, /badge: row\.badge,/);
  assert.match(more, /badge=\{row\.badge\}/);
});

test("Audio is still unpinned by default", () => {
  const store = readSrc("features/settings/stores/appearance-custom-store.ts");
  assert.match(
    store,
    /SIDEBAR_NAV_DEFAULT_PINNED[^=]*= \{[^}]*\n\s*audio: false,/,
  );
});
