// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { readSrc } from "./helpers/kit.ts";

const PAGE = readSrc("features/browser/new-tab-page.tsx");

test("a recent page's three-dot menu matches its right-click menu", () => {
  const row = PAGE.slice(PAGE.indexOf("function RecentPage("), PAGE.indexOf("function SectionTitle("));
  assert.match(row, /const groups = useLinkActions\(item\.url, tabId\);/);
  assert.match(row, /<MenuRow icon=\{TrashIcon\} onSelect=\{onRemove\}>/);
  assert.match(row, /<DropdownMenuItem onSelect=\{onRemove\}>/);
  assert.match(
    readSrc("features/browser/link-context-menu.tsx"),
    /const groups = useLinkActions\(url \?\? "", tabId\);/,
  );
});

test("removing a recent takes every visit to that page", () => {
  assert.match(PAGE, /onRemove=\{\(\) => removeFromHistory\(item\.url\)\}/);
  assert.match(PAGE, /history\.filter\(\(item\) => item\.url === url\)\.map\(\(item\) => item\.id\)/);
});
