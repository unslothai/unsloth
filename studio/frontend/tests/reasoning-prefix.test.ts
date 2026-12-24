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
  replayedThoughtTokens,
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
        preserve: null,
        whole: true,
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

// Qwen3.8 drops past thoughts from the prompt once Preserve thinking is off.
const QWEN38_PRESERVE = { ...QWEN38, preserve_off: 0, preserve_on: 1 };
const question = { role: "user", content: [{ type: "text", text: "q" }] };
const reply = (promptTokens: number, thought = "t") => ({
  role: "assistant",
  content: [
    { type: "reasoning", text: thought },
    { type: "text", text: "a" },
  ],
  metadata: { custom: { contextUsage: { promptTokens } } },
});
const preserved = (reasoning_effort: string) => ({
  totalTokens: 13140,
  reasoningKey: contextUsageReasoningKey({
    enable_thinking: true,
    reasoning_effort,
    preserve_thinking: true,
  }),
});
const chat = [question, reply(2583), question, reply(9000)];

test("turning Thinking off with Preserve thinking warns within one prefix group", () => {
  assert.deepEqual(
    reasoningPrefixNotice(
      QWEN38_PRESERVE,
      preserved("medium"),
      { enabled: false, effort: "medium", preserve: false },
      null,
      chat,
    ),
    {
      from: "medium",
      to: "off",
      preserve: true,
      whole: false,
      tokens: 10557,
      reference: null,
    },
  );
});

test("going back to the level alone keeps the notice until Preserve thinking is back", () => {
  const back = (preserve: boolean) =>
    reasoningPrefixNotice(
      QWEN38_PRESERVE,
      preserved("high"),
      { enabled: true, effort: "high", preserve },
      null,
      chat,
    );
  const notice = back(false);
  assert.equal(notice?.from, "high");
  assert.equal(notice?.to, "high");
  assert.equal(notice?.preserve, true);
  assert.equal(notice?.whole, false);
  assert.equal(back(true), null);
});

test("Preserve thinking is silent where it rewrites little or nothing", () => {
  const off = { enabled: false, effort: "medium", preserve: false };
  const notice = (groups: Record<string, number>, messages: typeof chat) =>
    reasoningPrefixNotice(groups, preserved("medium"), off, null, messages);
  // The template replays the same text either way.
  assert.equal(notice(QWEN38, chat), null);
  // A long opening document stays cached.
  assert.equal(
    notice(QWEN38_PRESERVE, [question, reply(9000), question, reply(12000)]),
    null,
  );
  // No thought has been replayed yet.
  assert.equal(notice(QWEN38_PRESERVE, [question, reply(100)]), null);
  assert.equal(
    notice(QWEN38_PRESERVE, [question, reply(100, ""), question, reply(200)]),
    null,
  );
});

test("replayed thoughts count from the first reply that has one", () => {
  assert.equal(replayedThoughtTokens(chat, 13140), 13140 - 2583);
  assert.equal(
    replayedThoughtTokens([question, reply(100, ""), ...chat], 13140),
    13140 - 2583,
  );
  // Compaction can leave the chat shorter than an early prompt.
  assert.equal(replayedThoughtTokens(chat, 2000), 0);
});
