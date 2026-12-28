// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

test("the classic scrollbar's width is published, and cleared for overlay scrollbars", () => {
  const lib = readSrc("lib/overlay-scrollbar.ts");
  assert.match(lib, /const classic = probe\.offsetWidth - probe\.clientWidth;/);
  assert.match(
    lib,
    /if \(classic > 0\) \{\s*root\.style\.setProperty\(CLASSIC_SCROLLBAR_WIDTH_VAR, `\$\{classic\}px`\);\s*\} else \{\s*root\.style\.removeProperty\(CLASSIC_SCROLLBAR_WIDTH_VAR\);/,
  );
});
