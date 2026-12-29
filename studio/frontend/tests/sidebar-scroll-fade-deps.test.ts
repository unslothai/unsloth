// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrcAsync } from "./helpers/kit.ts";

// onScroll misses row changes that never render AppSidebar.

test("the bottom fade re-measures off the list's size, not its row inputs", async () => {
  const source = await readSrcAsync("components/app-sidebar.tsx");
  assert.equal(/Recompute bottom-fade on mount/.test(source), false);
  assert.equal(/window\.addEventListener\("resize"/.test(source), false);
  assert.match(source, /observer\.observe\(el\);/);
  assert.match(source, /for \(const section of el\.children\) observer\.observe\(section\);/);
  assert.match(source, /sections\.observe\(el, \{ childList: true \}\);/);
  assert.match(source, /if \(node instanceof Element\) observer\.unobserve\(node\);/);
  assert.match(source, /if \(node instanceof Element\) observer\.observe\(node\);/);
  assert.match(source, /observer\.observe\(node\);\s*\}\s*\}\s*syncFade\(el\);/);
  assert.match(source, /measureScrollRail\(el\);\s*syncFade\(el\);/);
  assert.match(source, /if \(node && scrollRef\.current\) syncFade\(scrollRef\.current\);/);
  assert.match(source, /ref=\{attachFade\}/);
  assert.match(source, /"opacity-0 data-\[visible=true\]:opacity-100"/);
  assert.equal(/data-visible=/.test(source), false);
});
