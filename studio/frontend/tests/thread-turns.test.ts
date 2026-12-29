// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  threadTurns,
  turnNumberAt,
  turnOpenerIdAt,
} from "../src/components/assistant-ui/thread-turns.ts";

const thread = [
  { id: "greeting", role: "assistant" },
  { id: "u1", role: "user" },
  { id: "a1", role: "assistant" },
  { id: "u2", role: "user" },
  { id: "u3", role: "user" },
  { id: "a3", role: "assistant" },
  { id: "a3-more", role: "assistant" },
];

test("each user message opens a turn and its replies share it", () => {
  assert.deepEqual(
    thread.map((_, index) => turnNumberAt(thread, index)),
    [0, 1, 1, 2, 3, 3, 3],
  );
  assert.deepEqual(threadTurns(thread).openerIds, ["u1", "u2", "u3"]);
});

test("a reply resolves to the user message that opened its turn", () => {
  assert.equal(turnOpenerIdAt(thread, 0), undefined);
  assert.equal(turnOpenerIdAt(thread, 1), "u1");
  assert.equal(turnOpenerIdAt(thread, 2), "u1");
  assert.equal(turnOpenerIdAt(thread, 6), "u3");
});

test("one pass per message array, and a streamed reply keeps the signature", () => {
  assert.equal(threadTurns(thread), threadTurns(thread));
  const streamed = [...thread, { id: "a3-step", role: "assistant" }];
  assert.notEqual(threadTurns(streamed), threadTurns(thread));
  assert.equal(threadTurns(streamed).signature, threadTurns(thread).signature);
  const switched = [...thread.slice(0, 4), { id: "u3-edit", role: "user" }];
  assert.notEqual(
    threadTurns(switched).signature,
    threadTurns(thread).signature,
  );
});

test("a character chat's hidden turns open no turn; their replies stay with the visible message", () => {
  const roleplay = (meta: object) => ({ custom: { roleplay: meta } });
  const chat = [
    { id: "opening", role: "user", metadata: roleplay({ kind: "opening" }) },
    { id: "greeting", role: "assistant" },
    { id: "u1", role: "user", metadata: roleplay({ plan: ["a", "b"] }) },
    { id: "a1", role: "assistant" },
    { id: "ask-b", role: "user", metadata: roleplay({ kind: "turn", speakerId: "b" }) },
    { id: "b1", role: "assistant" },
    { id: "u2", role: "user" },
  ];
  assert.deepEqual(threadTurns(chat).openerIds, ["u1", "u2"]);
  assert.equal(turnOpenerIdAt(chat, 1), undefined);
  assert.equal(turnOpenerIdAt(chat, 5), "u1");
});
