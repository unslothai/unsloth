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

test("update cards on the corner rail stay clickable while Settings or another modal is open", () => {
  // Without modal-pe-live the modal lock forces the cards' pointer-events-auto off, so a click
  // falls through to the dialog overlay and closes Settings.
  const provider = read("../src/app/provider.tsx");
  const rails = provider.match(/className="pointer-events-none modal-pe-live fixed bottom-0 right-0 [^"]*"\s+data-testid="overlay-rail"/g) ?? [];
  assert.equal(rails.length, 2);
  assert.match(read("../src/index.css"), /:not\(\.modal-pe-live\):not\(\.modal-pe-live \*\)/);
});
