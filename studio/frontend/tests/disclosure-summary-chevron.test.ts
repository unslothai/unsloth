// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const SRC = fileURLToPath(new URL("../src/", import.meta.url));

function* sources(dir: string): Generator<string> {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) yield* sources(path);
    else if (path.endsWith(".tsx")) yield path;
  }
}

test("no summary shows the browser's triangle: DisclosureSummary or a hidden marker", () => {
  const bare: string[] = [];
  for (const path of sources(SRC)) {
    for (const match of readFileSync(path, "utf8").matchAll(
      /<summary\b[^>]*>/g,
    )) {
      if (!/list-none[\s\S]*details-marker\]:hidden/.test(match[0]))
        bare.push(`${path.slice(SRC.length)}: ${match[0]}`);
    }
  }
  assert.deepEqual(bare, []);
});
