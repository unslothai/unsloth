// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { enText } from "./helpers/en-text.ts";

import { deriveContextUsageBar } from "../src/features/chat/lib/context-usage-bar-state.ts";
import type { MessageRecord } from "../src/features/chat/types.ts";
import { audioPlayerTag } from "../src/features/chat/utils/audio-player-tag.ts";
import {
  estimateContextUsage,
  estimateMessagesTokenCount,
} from "../src/features/chat/utils/estimate-chat-tokens.ts";

function record(
  id: string,
  role: MessageRecord["role"],
  text: string,
  createdAt: number,
  parentId?: string,
): MessageRecord {
  return {
    id,
    threadId: "t",
    role,
    content: [{ type: "text", text }] as MessageRecord["content"],
    createdAt,
    ...(parentId ? { parentId } : {}),
  };
}

const formatCount = new Intl.NumberFormat().format;

test("text length over four, at least one token", () => {
  assert.equal(estimateMessagesTokenCount([record("1", "user", "a".repeat(3600), 1)]), 900);
  assert.equal(estimateMessagesTokenCount([record("1", "user", "hi", 1)]), 1);
});

test("an empty or textless chat has no estimate", () => {
  assert.equal(estimateMessagesTokenCount([]), null);
  assert.equal(estimateMessagesTokenCount(null), null);
  assert.equal(estimateContextUsage([record("1", "user", "", 1)]), null);
});

test("only the selected branch is counted", () => {
  const messages = [
    record("1", "user", "a".repeat(40), 100),
    record("2", "assistant", "b".repeat(400), 200, "1"),
    record("3", "assistant", "c".repeat(80), 300, "1"),
    record("4", "user", "d".repeat(40), 400, "3"),
  ];
  assert.equal(estimateMessagesTokenCount(messages), 40);
});

test("the estimate is flagged so a count replaces it", () => {
  assert.deepEqual(estimateContextUsage([record("1", "user", "a".repeat(400), 1)]), {
    promptTokens: 100,
    completionTokens: 0,
    totalTokens: 100,
    cachedTokens: 0,
    estimated: true,
  });
});

test("an estimate without a window reads as approximate tokens", () => {
  const state = deriveContextUsageBar({
    used: 4100,
    total: null,
    promptTokens: 4100,
    completionTokens: 0,
    estimated: true,
  }, enText);
  assert.ok(state);
  assert.equal(state.face, "~4.1k tokens");
  assert.equal(state.compactFace, "~4.1k");
  assert.equal(state.totalRowValue, `~${formatCount(4100)}`);
  assert.equal(state.percent, null);
  assert.equal(state.hasUsageDetails, false);
});

test("an estimate against a window gives a ratio but no limit advice", () => {
  const state = deriveContextUsageBar({ used: 30000, total: 32768, estimated: true }, enText);
  assert.ok(state);
  assert.equal(state.face, "~30.0k / 32.8k");
  assert.equal(state.percent, (30000 / 32768) * 100);
  assert.equal(state.advice, "none");
  const exact = deriveContextUsageBar({ used: 30000, total: 32768 }, enText);
  assert.equal(exact?.advice, "stops-at-limit");
});

test("a tool call Studio ran counts its arguments and the result the model read", () => {
  const reply = (part: Record<string, unknown>): MessageRecord => ({
    id: "2",
    threadId: "t",
    role: "assistant",
    content: [part, { type: "text", text: "a".repeat(40) }] as unknown as MessageRecord["content"],
    createdAt: 2,
  });
  const call = { type: "tool-call", toolCallId: "c1", toolName: "python", argsText: "b".repeat(40) };
  const local = { source: "local", round_id: 1 };
  assert.equal(estimateMessagesTokenCount([reply({ ...call, provenance: local, result: "c".repeat(320) })]), 100);
  assert.equal(
    estimateMessagesTokenCount([reply({ ...call, provenance: local, result: { text: "c".repeat(320), images: [{ data: "d".repeat(4000) }] } })]),
    100,
  );
  assert.equal(estimateMessagesTokenCount([reply({ ...call, provenance: local, result: { rows: ["d".repeat(4000)] } })]), 20);
  assert.equal(estimateMessagesTokenCount([reply({ ...call, result: "c".repeat(320) })]), 10);
});

test("a retrieval result's source map feeds the citation card, not the model, so it is not counted", () => {
  const map = JSON.stringify([{ chunkId: "c1", filename: "a.pdf", text: "c".repeat(400) }]);
  const reply = (result: string): MessageRecord => ({
    id: "2",
    threadId: "t",
    role: "assistant",
    content: [
      { type: "tool-call", toolCallId: "c1", toolName: "search_knowledge_base", args: {}, argsText: "", result, provenance: { source: "local", round_id: 1 } },
    ] as unknown as MessageRecord["content"],
    createdAt: 2,
  });
  assert.equal(estimateMessagesTokenCount([reply(`${"c".repeat(400)}\n__RAG_SOURCES__:${map}`)]), 100);
  assert.equal(estimateMessagesTokenCount([reply("c".repeat(400))]), 100);
});

test("a spoken reply's audio is played, not read by the model, so it is not counted", () => {
  const reply: MessageRecord = {
    id: "2",
    threadId: "t",
    role: "assistant",
    content: [
      { type: "text", text: "a".repeat(40) },
      { type: "text", text: audioPlayerTag("A".repeat(64_000)) },
    ],
    createdAt: 2,
  };
  assert.equal(estimateMessagesTokenCount([reply]), 10);
});
