// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  breakdownInScope,
  contextBreakdownKey,
  contextBreakdownScope,
} from "../src/features/chat/utils/context-breakdown-key.ts";

const state = (thread: string, checkpoint = "m", epoch = 0) => ({
  params: { checkpoint },
  activeThreadId: thread,
  queuedSettingsEpoch: epoch,
});

test("a cached /context split belongs to the chat, model and settings that counted it", () => {
  const scope = contextBreakdownScope(state("a"));
  const key = contextBreakdownKey(scope, "sig1");
  assert.ok(breakdownInScope(key, scope));
  assert.equal(breakdownInScope(key, contextBreakdownScope(state("b"))), false);
  assert.equal(breakdownInScope(key, contextBreakdownScope(state("a", "other"))), false);
  assert.equal(breakdownInScope(key, contextBreakdownScope(state("a", "m", 1))), false);
  assert.equal(breakdownInScope(null, scope), false);
  assert.notEqual(key, contextBreakdownKey(scope, "sig2"));
});
