// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  REASONING_PREFIX_WARN_TOKENS,
  reasoningChangeRewritesPrefix,
  reasoningOptionKey,
  shouldConfirmReasoningChange,
} from "../src/features/chat/lib/reasoning-prefix.ts";

// What the backend probe returns for Unsloth's Qwen3.8 template: off and medium share a prefix.
const QWEN38 = { off: 0, low: 1, medium: 0, high: 2, xhigh: 2 };
const LONG = REASONING_PREFIX_WARN_TOKENS;

test("option key is off when thinking is disabled, else the level", () => {
  assert.equal(reasoningOptionKey({ enabled: false, effort: "high" }), "off");
  assert.equal(reasoningOptionKey({ enabled: true, effort: "high" }), "high");
});

test("medium to high rewrites the prefix, medium to off does not", () => {
  const medium = { enabled: true, effort: "medium" };
  assert.equal(reasoningChangeRewritesPrefix(QWEN38, medium, { enabled: true, effort: "high" }), true);
  assert.equal(reasoningChangeRewritesPrefix(QWEN38, medium, { enabled: false, effort: "medium" }), false);
  assert.equal(reasoningChangeRewritesPrefix(QWEN38, { enabled: true, effort: "high" }, { enabled: true, effort: "xhigh" }), false);
});

test("no groups or an unknown level never asks", () => {
  const medium = { enabled: true, effort: "medium" };
  assert.equal(shouldConfirmReasoningChange(null, medium, { enabled: true, effort: "high" }, LONG), false);
  assert.equal(shouldConfirmReasoningChange(QWEN38, medium, { enabled: true, effort: "max" }, LONG), false);
});

test("a short chat changes without asking", () => {
  const medium = { enabled: true, effort: "medium" };
  const high = { enabled: true, effort: "high" };
  assert.equal(shouldConfirmReasoningChange(QWEN38, medium, high, LONG - 1), false);
  assert.equal(shouldConfirmReasoningChange(QWEN38, medium, high, LONG), true);
});

test("a plain on/off switch keys enabled as on", () => {
  const gemma4 = { off: 0, on: 1 };
  assert.equal(reasoningOptionKey({ enabled: true, effort: "medium" }, gemma4), "on");
  assert.equal(
    shouldConfirmReasoningChange(
      gemma4,
      { enabled: true, effort: "medium" },
      { enabled: false, effort: "medium" },
      LONG,
    ),
    true,
  );
});
