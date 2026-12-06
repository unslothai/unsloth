// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A long run / checkpoint name pushed "loss: 0.8193" and the run date out of the Export dropdowns.

import assert from "node:assert/strict";
import test from "node:test";

import { readText } from "./helpers/kit.ts";

const page = readText("../src/features/export/export-page.tsx");

test("the checkpoint row truncates the name and keeps the loss", () => {
  assert.match(
    page,
    /<span className="min-w-0 truncate">\s*\{cp\.display_name\}\s*<\/span>/,
  );
  assert.match(page, /<span className="shrink-0 text-muted-foreground text-xs">\s*loss:/);
  assert.match(page, /`\$\{cp\.display_name\} · loss: \$\{cp\.loss\.toFixed\(4\)\}`/);
});

test("the training run row truncates the name and keeps the checkpoint count", () => {
  assert.match(page, /<span className="min-w-0 truncate">\s*\{displayName\}\s*<\/span>/);
  assert.match(
    page,
    /<span className="shrink-0 text-muted-foreground text-xs">\s*\{countLabel\}/,
  );
  assert.match(page, /title=\{\[displayName, countLabel, timeStr\]/);
});
