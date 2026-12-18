// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

const page = readSrc("features/chat/chat-page.tsx");

function section(from: string, to: string): string {
  const start = page.indexOf(from);
  assert.ok(start >= 0, `missing: ${from}`);
  const end = page.indexOf(to, start);
  assert.ok(end > start, `missing after ${from}: ${to}`);
  return page.slice(start, end);
}

const onComplete = section(
  "onComplete: (variant) => {",
  "onError: (variant) => {",
);

test("a download that finishes while Chat is hidden holds its load instead of dropping it", () => {
  assert.match(
    onComplete,
    /if \(!active\) \{\s*readyHubAutoLoadRef\.current = pending;\s*return;\s*\}/,
  );
  assert.doesNotMatch(onComplete, /!active \|\|/);
  assert.match(onComplete, /runHubAutoLoad\(pending\);/);
});

test("the held load runs once Chat is back on the chat that picked it", () => {
  const effect = section(
    "const ready = readyHubAutoLoadRef.current;",
    "useRepoDownload({",
  );
  // Chat clears the open chat while hidden and restores it a render after `active` returns.
  assert.match(
    effect,
    /if \(!active \|\| !ready \|\| ready\.contextKey !== chatContextKey\) return;/,
  );
  assert.match(effect, /readyHubAutoLoadRef\.current = null;\s*runHubAutoLoad\(ready\);/);
  assert.match(effect, /\[active, chatContextKey, runHubAutoLoad\]/);
});

test("the held load still refuses a model that changed while Chat was hidden", () => {
  const run = section(
    "const runHubAutoLoad = useCallback(",
    "const ready = readyHubAutoLoadRef.current;",
  );
  assert.match(run, /normalizeModelRef\(pending\.originCheckpoint\) !==/);
  assert.match(run, /pending\.originGgufVariant !== store\.activeGgufVariant/);
});

test("a new pick discards a held load, but opening a chat does not", () => {
  assert.match(
    page,
    /setPendingHubAutoLoad\(null\);\s*\/\/[^\n]*\n\s*if \(!meta\?\.adoptOnly\) readyHubAutoLoadRef\.current = null;/,
  );
});
