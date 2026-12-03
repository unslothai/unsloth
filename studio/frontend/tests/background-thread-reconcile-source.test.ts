// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const RUNTIME = readSrc("features/chat/runtime-provider.tsx");

const OWNS_VISIBLE =
  /aui\.threads\(\)\.getState\(\)\.mainThreadId ===\s*aui\.threadListItem\(\)\.getState\(\)\.id/;
const RECOVER_GATE = /if \(!remoteId \|\| !ownsVisibleThread\(\)\) return;/;
const AFTER_READ_GATE =
  /remoteId !== remoteId\) \{\s*return true;\s*\}\s*(?:\/\/[^\n]*\n\s*)?if \(!ownsVisibleThread\(\)\) return false;/;
const IDLE_GATE =
  /isIdle: \(\) => \{\s*if \(!ownsVisibleThread\(\)\) return false;/;
const PUBLISH_GATE =
  /listItem\.remoteId !== threadId \|\|\s*listItem\.id !== view\.threads\(\)\.getState\(\)\.mainThreadId\s*\)\s*continue;/;

function slice(from: string, to: string): string {
  const start = RUNTIME.indexOf(from);
  assert.ok(start !== -1, `not found: ${from}`);
  const end = RUNTIME.indexOf(to, start + from.length);
  assert.ok(end !== -1, `not found: ${to}`);
  return RUNTIME.slice(start, end);
}

// Every thread's runtime hook runs these, but aui.thread() there is the chat on screen.
test("only the visible thread's hook reconciles saved history into the view", () => {
  assert.match(
    slice("const ownsVisibleThread = ", "const unsubscribeWake"),
    OWNS_VISIBLE,
  );
  assert.match(
    slice("const recoverCurrentThread = ", "let parentsAtRead"),
    RECOVER_GATE,
  );
});

test("a chat switched away from during the read does not reconcile into the new one", () => {
  assert.match(
    slice("const recoverCurrentThread = ", "const unsubscribeWake"),
    AFTER_READ_GATE,
  );
});

test("a hidden thread's remote change waits until it is shown", () => {
  assert.match(
    slice("const unwatchRemote = watchRemoteHistory(", "onThreadChanged:"),
    IDLE_GATE,
  );
});

test("generation recovery publishes only into the view showing that thread", () => {
  assert.match(
    slice("for (const view of views) {", "view.thread().import("),
    PUBLISH_GATE,
  );
});
