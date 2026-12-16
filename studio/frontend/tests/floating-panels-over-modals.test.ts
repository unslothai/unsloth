// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const read = (path: string) =>
  readFileSync(new URL(path, import.meta.url), "utf8");

test("floating monitors stay usable while Settings or another modal is open", () => {
  for (const path of [
    "../src/components/floating-monitor.tsx",
    "../src/features/api-monitor/api-monitor-overlay.tsx",
  ]) {
    const source = read(path);
    assert.match(source, /pointer-events-auto modal-pe-live absolute/, path);
    assert.match(source, /data-floating-panel=""/, path);
  }
  for (const path of [
    "../src/components/ui/dialog.tsx",
    "../src/components/ui/sheet.tsx",
  ]) {
    assert.match(
      read(path),
      /\[data-overlay-rail\], \[data-floating-panel\]"\)/,
      path,
    );
  }
});
