// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { contextUsageReasoningKey } from "../src/features/chat/utils/context-usage-reasoning.ts";
import {
  REASONING_PREFIX_WARN_TOKENS,
  reasoningChangeRewritesPrefix,
  reasoningOptionKey,
  reasoningPrefixNotice,
  shouldWarnReasoningChange,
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
  assert.equal(
    reasoningChangeRewritesPrefix(QWEN38, medium, {
      enabled: true,
      effort: "high",
    }),
    true,
  );
  assert.equal(
    reasoningChangeRewritesPrefix(QWEN38, medium, {
      enabled: false,
      effort: "medium",
    }),
    false,
  );
  assert.equal(
    reasoningChangeRewritesPrefix(
      QWEN38,
      { enabled: true, effort: "high" },
      { enabled: true, effort: "xhigh" },
    ),
    false,
  );
});

test("no groups or an unknown level never warn", () => {
  const medium = { enabled: true, effort: "medium" };
  assert.equal(
    shouldWarnReasoningChange(
      null,
      medium,
      { enabled: true, effort: "high" },
      LONG,
    ),
    false,
  );
  assert.equal(
    shouldWarnReasoningChange(
      QWEN38,
      medium,
      { enabled: true, effort: "max" },
      LONG,
    ),
    false,
  );
});

test("a short chat changes silently", () => {
  const medium = { enabled: true, effort: "medium" };
  const high = { enabled: true, effort: "high" };
  assert.equal(
    shouldWarnReasoningChange(QWEN38, medium, high, LONG - 1),
    false,
  );
  assert.equal(shouldWarnReasoningChange(QWEN38, medium, high, LONG), true);
});

test("a plain on/off switch keys enabled as on", () => {
  const gemma4 = { off: 0, on: 1 };
  assert.equal(
    reasoningOptionKey({ enabled: true, effort: "medium" }, gemma4),
    "on",
  );
  assert.equal(
    shouldWarnReasoningChange(
      gemma4,
      { enabled: true, effort: "medium" },
      { enabled: false, effort: "medium" },
      LONG,
    ),
    true,
  );
});

const lastReply = {
  totalTokens: 35612,
  reasoningKey: contextUsageReasoningKey({
    enable_thinking: true,
    reasoning_effort: "medium",
  }),
  reasoningCacheRef: "a".repeat(64),
};
const high = { enabled: true, effort: "high" };

test("High then Low still restores the setting actually sent, and undo clears the warning", () => {
  for (const effort of ["high", "low"]) {
    assert.deepEqual(
      reasoningPrefixNotice(QWEN38, lastReply, { enabled: true, effort }, null),
      {
        from: "medium",
        to: effort,
        tokens: 35612,
        reference: lastReply.reasoningCacheRef,
      },
    );
  }
  assert.equal(
    reasoningPrefixNotice(
      QWEN38,
      lastReply,
      { enabled: true, effort: "medium" },
      null,
    ),
    null,
  );
  assert.equal(
    reasoningPrefixNotice(
      QWEN38,
      lastReply,
      { enabled: false, effort: "high" },
      null,
    ),
    null,
  );
});

test("tool loops use context length, not the sum of previous passes", () => {
  const short = { ...lastReply, contextTokens: LONG - 1 };
  assert.equal(reasoningPrefixNotice(QWEN38, short, high, null), null);
  const boundary = { ...lastReply, contextTokens: LONG };
  assert.equal(
    reasoningPrefixNotice(QWEN38, boundary, high, null)?.tokens,
    LONG,
  );
});

test("no generation or unusable metadata cannot propose a restore", () => {
  assert.equal(reasoningPrefixNotice(QWEN38, undefined, high, null), null);
  for (const reasoningKey of [
    "",
    "{}",
    "null",
    "[true]",
    '[true,"unknown",false]',
    '[true,"constructor",false]',
  ]) {
    assert.equal(
      reasoningPrefixNotice(QWEN38, { ...lastReply, reasoningKey }, high, null),
      null,
    );
  }
  assert.equal(
    reasoningPrefixNotice(
      QWEN38,
      { ...lastReply, totalTokens: Infinity },
      high,
      null,
    ),
    null,
  );
});

test("earlier replies without a cache handle fall back to the template estimate", () => {
  const old = { ...lastReply, reasoningCacheRef: undefined };
  assert.equal(reasoningPrefixNotice(QWEN38, old, high, null)?.reference, null);
  assert.equal(
    reasoningPrefixNotice(
      QWEN38,
      { ...old, reasoningCacheRef: "bad" },
      high,
      null,
    )?.reference,
    null,
  );
});

test("toggle and effort-only templates restore the actual previous mode", () => {
  const toggle = {
    ...lastReply,
    reasoningKey: contextUsageReasoningKey({ enable_thinking: false }),
  };
  assert.equal(
    reasoningPrefixNotice({ on: 1, off: 0 }, toggle, high, null)?.from,
    "off",
  );
  const effortOnly = {
    ...lastReply,
    reasoningKey: contextUsageReasoningKey({ reasoning_effort: "low" }),
  };
  assert.equal(
    reasoningPrefixNotice(QWEN38, effortOnly, high, null)?.from,
    "low",
  );
  const implicit = { ...lastReply, reasoningKey: contextUsageReasoningKey({}) };
  assert.equal(
    reasoningPrefixNotice(QWEN38, implicit, high, "medium")?.from,
    "medium",
  );
  assert.equal(reasoningPrefixNotice(QWEN38, implicit, high, null), null);
});
