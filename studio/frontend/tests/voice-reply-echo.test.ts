// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  answersClosingQuestion,
  isReplyEcho,
} from "../src/features/chat/voice/turn-complete.ts";

const reply =
  "I can't \"hear\" you in the literal sense, but I can see your message. What's on your mind?";

test("a run of the reply's words is an echo", () => {
  assert.equal(isReplyEcho("What's on your mind", reply), true);
  assert.equal(isReplyEcho("see your message. What's on", reply), true);
});

test("the user's own words are not", () => {
  assert.equal(isReplyEcho("what's the weather like", reply), false);
  assert.equal(isReplyEcho("", reply), false);
  assert.equal(isReplyEcho("hello", ""), false);
});

test("a one-word command the reply also says is still the user's", () => {
  const long =
    "Sure. You can stop the server any time. Yes, it keeps your chats.";
  assert.equal(isReplyEcho("Stop.", long), false);
  assert.equal(isReplyEcho("yes", long), false);
  assert.equal(isReplyEcho("stop the server", long), true);
  assert.equal(isReplyEcho("Sure.", long), true);
});

test("a word is matched whole, not inside a longer one", () => {
  const reply = "They can help again with skipping to the next step.";
  assert.equal(isReplyEcho("Hey.", reply), false);
  assert.equal(isReplyEcho("Skip.", reply), false);
  assert.equal(isReplyEcho("can help", reply), true);
  assert.equal(isReplyEcho("an help", reply), false);
});

test("an answer picked from the reply's closing question is the user's, not echo", () => {
  const reply =
    "I can write it either way. Which language should I use, Python or JavaScript?";
  assert.equal(isReplyEcho("Python", reply), false);
  assert.equal(isReplyEcho("javascript please", reply), false);
  assert.equal(isReplyEcho("I can write it either way", reply), true);
  assert.equal(isReplyEcho("either way", "I can write it either way."), true);
});

test("a noise word that answers the reply's closing question is the user's answer", () => {
  assert.equal(
    answersClosingQuestion("you", "Who should do it, you or me?"),
    true,
  );
  assert.equal(
    answersClosingQuestion("thank you", "Here is your summary."),
    false,
  );
  assert.equal(
    answersClosingQuestion("bye", "Anything else I can help with?"),
    false,
  );
});

test("only the reply's played text can echo, so talking over an unspoken line is a barge", async () => {
  const { playedOffset } = await import("../src/features/chat/voice/heard-cut.ts");
  const text = "The capital is Paris. It sits on the Seine. Want more facts?";
  const first = text.indexOf(" It");
  const second = text.indexOf(" Want");
  const log = [
    { entries: [{ source: 0, from: 0, to: first, chars: first }], start: 10, duration: 1.5 },
    { entries: [{ source: 1, from: first, to: second, chars: second - first }], start: 11.5, duration: 1.5 },
  ];
  const played = (at: number) => text.slice(0, playedOffset(log, at, 0));
  assert.equal(played(9), "");
  assert.equal(played(10.2), "The capital is Paris.");
  assert.equal(isReplyEcho("it sits on the seine", played(10.2)), false);
  assert.equal(isReplyEcho("it sits on the seine", played(11.6)), true);
  assert.equal(isReplyEcho("want more facts", played(11.6)), false);
});

test("the engine matches echoes against the played text, not the whole reply", async () => {
  const { readFileSync } = await import("node:fs");
  const engine = readFileSync(new URL("../src/features/chat/voice/voice-engine.tsx", import.meta.url), "utf8");
  assert.match(engine, /registerVoiceReplyText\(\(\) => \{[\s\S]{0,300}playedOffset\(/);
});
