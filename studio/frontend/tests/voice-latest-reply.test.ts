// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { latestReplySettled, latestReplyText, replyAfter } from "../src/features/chat/voice/latest-reply.ts";
import { audioPlayerTag } from "../src/features/chat/utils/audio-player-tag.ts";

const user = { role: "user", content: [{ type: "text", text: "hi" }] };
const reply = (text: string, status: string) => ({
  role: "assistant",
  content: [{ type: "reasoning", text: "hm" }, { type: "text", text }],
  status: { type: status },
});

test("a reply still catching up with its finished run is not settled", () => {
  assert.equal(latestReplySettled([user, reply("A spider", "running")]), false);
  assert.equal(latestReplySettled([user, reply("A spider has eight legs.", "complete")]), true);
  assert.equal(latestReplySettled([user, reply("A spider", "incomplete")]), true);
  assert.equal(latestReplySettled([user, reply("Old.", "complete"), user]), false);
});

test("a turn whose reply is not in yet never speaks the one before it", () => {
  assert.equal(latestReplyText([user, reply("Old.", "complete"), user]), "");
  assert.equal(latestReplyText([user, reply("New.", "running")]), "New.");
  assert.equal(latestReplyText([]), "");
});

test("a clip the model spoke itself is never read out as text", () => {
  const spoken = {
    role: "assistant",
    content: [
      { type: "text", text: "Eight legs." },
      { type: "text", text: audioPlayerTag("UklGRg==") },
    ],
  };
  assert.equal(latestReplyText([user, spoken]), "Eight legs.");
});

test("the engine closes the stream only once the reply settled", () => {
  const engine = readFileSync(
    new URL("../src/features/chat/voice/voice-engine.tsx", import.meta.url),
    "utf8",
  );
  const close = engine.slice(engine.indexOf("const closeReply = () => {"));
  assert.ok(close.indexOf("latestReplySettled(") < close.indexOf("endStreamRef.current(replyAfter(text,"));
  assert.match(engine, /if \(isThreadRunning\) \{\s*cancelReplySettle\(\);/);
});

test("a continued reply speaks only what it adds", () => {
  assert.equal(replyAfter("One. Two is", "One. Two"), " is");
  assert.equal(replyAfter("One. Two", "One. Two"), "");
  assert.equal(replyAfter("A new reply.", ""), "A new reply.");
  assert.equal(replyAfter("Rewritten.", "One. Two"), "Rewritten.");
});
