// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrcAsync } from "./helpers/kit.ts";

// The mobile drawer spans most of a phone's width, so a flyout opening to its right is clipped.
test("the More flyout opens below its row in the mobile drawer and stays on screen", async () => {
  const source = await readSrcAsync("components/app-sidebar.tsx");
  const open = source.indexOf("ref={moreContentRef}");
  assert.ok(open > 0, "could not find the More flyout");
  const tag = source.slice(open, source.indexOf("\n                    >\n", open));

  assert.match(tag, /\sside=\{isMobile \? "bottom" : "right"\}/);
  assert.match(tag, /\scollisionPadding=\{\d+\}/);
  assert.match(tag, /max-w-\[min\([^\]]*100vw[^\]]*\)\]/);
});
