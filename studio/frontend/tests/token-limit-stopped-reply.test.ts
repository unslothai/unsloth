// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  continueStoppedReply,
  offerStoppedReply,
} from "../src/features/token-limit/stopped-reply.ts";

test("the extra reply goes to the chat it was asked for in, never to a guess", () => {
  const went: string[] = [];
  const withdrawMain = offerStoppedReply("main", () => went.push("main"));
  const withdrawSide = offerStoppedReply("side", () => went.push("side"));
  assert.equal(continueStoppedReply("main"), true);
  assert.equal(continueStoppedReply("another"), false);
  assert.equal(continueStoppedReply(), false);
  withdrawMain();
  assert.equal(continueStoppedReply(), true);
  withdrawSide();
  assert.equal(continueStoppedReply(), false);
  assert.deepEqual(went, ["main", "side"]);
});
