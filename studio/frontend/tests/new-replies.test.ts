// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  isAutomaticRunStart,
  markAutomaticRunStart,
} from "../src/components/assistant-ui/automatic-run-start.ts";
import {
  answerStarts,
  type ReadMark,
  markRead,
  newReplies,
} from "../src/components/assistant-ui/new-replies.ts";

const newReplyCount = (
  mark: ReadMark,
  messages: Parameters<typeof newReplies>[1],
) => newReplies(mark, messages).length;
const text = (value: string) => ({ type: "text", text: value });
const thinking = { type: "reasoning", text: "hm" };
const search = { type: "tool-call", toolName: "web_search", result: "ok" };

type Part = {
  type: string;
  text?: string;
  toolName?: string;
  result?: unknown;
};
const reply = (id: string, content: Part[], at = 100, status = "running") => ({
  id,
  role: "assistant",
  createdAt: new Date(at),
  status: { type: status },
  content,
});
const user = (id: string, at = 100) => ({
  id,
  role: "user",
  createdAt: new Date(at),
  content: [text("question")],
});

test("a reply already being read when the reader scrolls up is not new", () => {
  const mark = markRead("t", [user("u1"), reply("a1", [text("Once")])], 200);
  assert.equal(
    newReplyCount(mark, [user("u1"), reply("a1", [text("Once upon a time")])]),
    0,
  );
  assert.equal(
    newReplyCount(mark, [
      user("u1"),
      reply("a1", [text("Once upon a time")], 100, "complete"),
    ]),
    0,
  );
});

test("thinking and tool steps are not a reply until answer text arrives", () => {
  const mark = markRead("t", [user("u1"), reply("a1", [])], 200);
  assert.equal(newReplyCount(mark, [user("u1"), reply("a1", [thinking])]), 0);
  assert.equal(
    newReplyCount(mark, [
      user("u1"),
      reply("a1", [thinking, search, text("\n")]),
    ]),
    0,
  );
  assert.equal(
    newReplyCount(mark, [
      user("u1"),
      reply("a1", [thinking, search, text("Here")]),
    ]),
    1,
  );
});

test("an answer after more tool steps is new even when the opening line was read", () => {
  const mark = markRead(
    "t",
    [reply("a1", [text("Let me look."), search])],
    200,
  );
  assert.equal(
    newReplyCount(mark, [reply("a1", [text("Let me look."), search])]),
    0,
  );
  assert.equal(
    newReplyCount(mark, [
      reply("a1", [text("Let me look."), search, text("Found it.")]),
    ]),
    1,
  );
});

test("queued prompts add up, and stopped or failed replies count only when they said something", () => {
  const before = [user("u1"), reply("a1", [text("Hi")], 100, "complete")];
  const mark = markRead("t", before, 200);
  const after = [
    ...before,
    user("u2", 210),
    reply("a2", [text("Two")], 210, "complete"),
    user("u3", 220),
    reply("a3", [thinking], 220, "incomplete"),
    user("u4", 230),
    reply("a4", [text("Four, cut sh")], 230, "incomplete"),
  ];
  assert.equal(newReplyCount(mark, after), 2);
});

test("a finished reply made only of tool output is a reply", () => {
  const mark = markRead("t", [user("u1")], 200);
  const image = {
    type: "tool-call",
    toolName: "image_generation",
    result: "ok",
  };
  assert.equal(newReplyCount(mark, [user("u1"), reply("a1", [image], 210)]), 0);
  assert.equal(
    newReplyCount(mark, [user("u1"), reply("a1", [image], 210, "complete")]),
    1,
  );
});

test("switching to an older branch adds no new replies", () => {
  const mark = markRead("t", [user("u1"), reply("a1", [text("Hi")])], 200);
  const branch = [
    user("u1b"),
    reply("a1b", [text("Old")]),
    user("u2b"),
    reply("a2b", [text("Older")]),
  ];
  assert.equal(newReplyCount(mark, branch), 0);
});

test("a cut reply that continues under a new id is not new", () => {
  const mark = markRead("t", [user("u1"), reply("a1", [text("Once")])], 200);
  const continued = reply("a1b", [text("Once upon a time")], 210);
  assert.equal(newReplyCount(mark, [user("u1"), continued]), 0);
});

test("a reply scrolled into view stops counting, the ones after it do not", () => {
  const mark = markRead("t", [user("u1")], 200);
  const messages = [
    user("u1"),
    reply("a1", [text("One")], 210, "complete"),
    user("u2", 220),
    reply("a2", [text("Two")], 220, "complete"),
  ];
  assert.deepEqual(newReplies(mark, messages), [3, 1]);
  const seen = markRead("t", messages.slice(0, 2), mark.at);
  assert.deepEqual(newReplies(seen, messages), [3]);
});

test("an automatic run is marked only while it starts", async () => {
  markAutomaticRunStart("t");
  assert.equal(isAutomaticRunStart("t"), true);
  await new Promise((resolve) => setTimeout(resolve, 5));
  assert.equal(isAutomaticRunStart("t"), false);
});

test("only a question that was shown starts an answer", () => {
  const asked = (result: string) => [{ type: "tool-call", toolName: "ask_user", result }];
  assert.deepEqual(answerStarts({ id: "a", role: "assistant", content: asked("Asked the user: Which?") }), [0]);
  assert.deepEqual(answerStarts({ id: "a", role: "assistant", content: asked("This question was not shown: x") }), []);
});
