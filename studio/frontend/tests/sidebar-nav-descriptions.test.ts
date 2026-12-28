// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const sidebar = readSrc("components/app-sidebar.tsx");
const en = readSrc("i18n/locales/en.ts");

test("Images, Video, Audio and Export say what they are for", () => {
  for (const id of ["images", "video", "audio", "export"]) {
    assert.match(
      sidebar,
      new RegExp(`label: t\\("shell\\.navigation\\.${id}"\\),\\s*(?:badge: t\\("shell\\.navigation\\.newBadge"\\),\\s*)?description: t\\("shell\\.navigation\\.${id}Description"\\),`),
      id,
    );
    assert.match(en, new RegExp(`${id}Description: "[^"]+",`), id);
  }
});

test("the expanded row shows the description unless a disabled or checking hint owns the tooltip", () => {
  assert.match(
    sidebar,
    /tooltip=\{\s*rowState\.tooltip \?\?\s*\(sidebarRowsLabelled \? row\.description : undefined\)\s*\}/,
  );
});

test("More shows it too, left of a submenu trigger so the workflows stay clear", () => {
  assert.match(sidebar, /if \(!description \|\| hint\) return children;/);
  assert.match(sidebar, /<MoreItemDescription description=\{description\} hint=\{tooltip\} side="right">\s*<DropdownMenuItem/);
  assert.match(sidebar, /<MoreItemDescription\s+description=\{description\}\s+hint=\{tooltip\}\s+side="left"\s*>\s*<DropdownMenuSubTrigger/);
});
