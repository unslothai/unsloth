// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { playedOffset } from "../src/features/chat/voice/heard-cut.ts";
import { latestReplySettled, latestReplyText, reopenedFence, replyAfter } from "../src/features/chat/voice/latest-reply.ts";
import { speakableReply, splitSpoken } from "../src/features/chat/voice/speech-text.ts";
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
  const settled = close.indexOf("latestReplySettled(");
  assert.ok(settled > 0 && settled < close.indexOf("endStreamRef.current(replyAfter(text,"));
  // A run blinking back on with nothing new leaves the close pending; a real one cancels it before it opens its stream.
  const run = engine.slice(engine.indexOf("    if (isThreadRunning) {\n"));
  const cancel = run.indexOf("cancelReplySettle();");
  assert.ok(run.indexOf("runFlickerRef.current = true;") < cancel);
  assert.ok(cancel < run.indexOf("beginStreamRef.current()"));
});

test("a continued reply speaks only what it adds", () => {
  assert.equal(replyAfter("One. Two is", "One. Two"), " is");
  assert.equal(replyAfter("One. Two", "One. Two"), "");
  assert.equal(replyAfter("A new reply.", ""), "A new reply.");
  assert.equal(replyAfter("Rewritten.", "One. Two"), "Rewritten.");
  // Cut inside a code block: the rest of the code stays unread and the prose after it is spoken.
  assert.equal(
    speakableReply(replyAfter("Run:\n```py\na = 1\nb = 2\n```\nDone.", "Run:\n```py\na = 1\n")).trim(),
    "Done.",
  );
});

test("a reply continued inside a code block is cut where it was heard", () => {
  const spoken = "Run:\n```py\na = 1\n";
  const reply = `${spoken}b = 2\n\`\`\`\nDone here. And more.`;
  const [first] = splitSpoken(replyAfter(reply, spoken));
  const log = [{ entries: [{ source: 0, from: first.start, to: first.end, chars: 10 }], start: 0, duration: 1 }];
  const base = spoken.length - reopenedFence(spoken).length;
  assert.equal(reply.slice(0, playedOffset(log, 1, base)).trimEnd(), reply.slice(0, reply.indexOf(" And more.")));
  assert.equal(reopenedFence("Run:\n```py\na = 1\n```\n"), "");
});
