// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

test("the sidebar and account menu editors share one box and row geometry", () => {
  for (const file of [
    "features/settings/components/sidebar-nav-customizer.tsx",
    "features/settings/components/sidebar-menu-customizer.tsx",
  ]) {
    const src = readSrc(file);
    assert.match(src, /className="flex flex-col rounded-\[22px\] border border-border\/70 p-2\.5"/, file);
    // Fixed and movable rows step their icon in by the same amount, so every icon sits on one edge.
    assert.match(src, /<HugeiconsIcon icon=\{icon\} strokeWidth=\{1\.75\} className="ml-2 size-4" \/>/, file);
    assert.match(src, /className="ml-2 size-4 text-foreground\/80"/, file);
  }
  assert.match(
    readSrc("features/holiday/holiday-settings-row.tsx"),
    /className="ml-2 size-4 text-foreground\/80"/,
  );
});
