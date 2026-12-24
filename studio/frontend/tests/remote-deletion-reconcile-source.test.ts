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

test("deletion checks read confirmations from the network layer", () => {
  const recover = slice("const recoverCurrentThread = ", "const unsubscribeWake");
  assert.match(recover, /const confirmedAtRead = confirmedChatMessageIds\(remoteId\);/);
  assert.doesNotMatch(RUNTIME, /rememberConfirmed/);
});

test("a reconcile that removes the message being read aloud stops the reading", () => {
  const recover = slice("const recoverCurrentThread = ", "const unsubscribeWake");
  assert.match(
    recover,
    /if \(applied\) \{[\s\S]*?speech\?\.messageId;[\s\S]*?thread\.stopSpeaking\(\);/,
  );
});

test("a recovery skipped by the append barrier does not supersede an in-flight read", () => {
  const recover = slice("const recoverCurrentThread = ", "const unsubscribeWake");
  const barrier = recover.indexOf("return Promise.resolve(false);");
  const begin = recover.indexOf("beginSavedHistoryReconciliation(remoteId)");
  assert.ok(barrier !== -1 && begin !== -1);
  assert.ok(barrier < begin, "the generation must start after the append barrier");
});
