// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const RUNTIME = readSrc("features/chat/runtime-provider.tsx");

function slice(from: string, to: string): string {
  const start = RUNTIME.indexOf(from);
  assert.ok(start !== -1, `not found: ${from}`);
  const end = RUNTIME.indexOf(to, start + from.length);
  assert.ok(end !== -1, `not found: ${to}`);
  return RUNTIME.slice(start, end);
}

test("a settled append stops blocking remote deletions right away", () => {
  const track = slice("function trackHistoryAppend(", "\n}");
  assert.match(
    track,
    /const cleanup = \(\) => \{\s*if \(pendingHistoryAppendByMessageId\.get\(messageId\) === write\) \{\s*unsettledHistoryAppendIds\.delete\(messageId\);/,
  );
  const recover = slice("const recoverCurrentThread = ", "const unsubscribeWake");
  assert.doesNotMatch(recover, /pendingHistoryAppendByMessageId/);
  assert.equal((recover.match(/unsettledHistoryAppendIds\.has\(/g) ?? []).length, 2);
});

test("only a message that reached the server counts as confirmed", () => {
  const append = slice("const persisted = !isThreadIncognito(remoteId);", "return trackHistoryAppend(");
  assert.match(append, /await saveStoredChatMessage\(/);
  assert.match(append, /if \(persisted\) rememberConfirmed\(remoteId, \[message\.id\]\);/);
});

test("saving a temporary chat confirms the messages it wrote", () => {
  const persist = slice("export async function persistTemporaryThread(", "temporaryThreadCreation.delete(threadId);");
  assert.match(
    persist,
    /await syncStoredChatMessages\(threadId, records, \{ pruneMissing: false \}\);\s*rememberConfirmed\(threadId, records\.map\(\(\{ id \}\) => id\)\);/,
  );
});
