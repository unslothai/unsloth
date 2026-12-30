// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  askUserChosen,
  askUserOptions,
  askUserShown,
  askUserSkipped,
  awaitsUserAnswer,
  markAskUserLiteralReply,
  takeAskUserLiteralReply,
} from "../src/features/chat/utils/ask-user.ts";

test("options are normalized like the backend does", () => {
  assert.deepEqual(askUserOptions(["React", "react", " Vue "]), [
    "React",
    "Vue",
  ]);
  assert.deepEqual(askUserOptions('["A", "B"]'), ["A", "B"]);
  assert.deepEqual(askUserOptions("1. Yes\n2. No"), ["Yes", "No"]);
  assert.deepEqual(askUserOptions("Small | Large"), ["Small", "Large"]);
  assert.deepEqual(
    askUserOptions([{ label: "X" }, { text: "Y" }, null, true]),
    ["X", "Y"],
  );
  assert.deepEqual(askUserOptions(["a", "b", "c", "d", "e"]), [
    "a",
    "b",
    "c",
    "d",
  ]);
  assert.deepEqual(askUserOptions(7), []);
  assert.deepEqual(askUserOptions(undefined), []);
});

test("long options are kept whole", () => {
  const shared = "Optimistic sync: ".concat("changes save locally first. ".repeat(5));
  const options = [`${shared}Last write wins.`, `${shared}Conflicts are merged by hand.`];
  assert.ok(shared.length > 120);
  assert.deepEqual(askUserOptions(options), options);
  assert.equal(askUserChosen(options, options[1]), 1);
});

test("an answer saved when options were cut at 120 characters still marks its option", () => {
  const long = `${"a".repeat(118)}\u{1F600} tail that used to be cut`;
  const options = ["Short", long];
  assert.equal(askUserChosen(options, `${"a".repeat(118)}\u{1F600}`), 1);
  assert.equal(askUserChosen(options, "a".repeat(118)), -1);
});

test("only a shown question is interactive", () => {
  assert.equal(askUserShown("Asked the user: Which? Options: A; B."), true);
  assert.equal(
    askUserShown("Error: ask_user needs a short question for the user."),
    false,
  );
  assert.equal(
    askUserShown(
      "Unsloth did not show this question because one was already asked.",
    ),
    false,
  );
  assert.equal(askUserShown(undefined), false);
});

test("a queued assignment waits for a person only after a successful question", () => {
  const part = { type: "tool-call", toolName: "ask_user", result: "Asked the user: Which?" };
  const message = { role: "assistant", content: [part] };
  assert.ok(awaitsUserAnswer(message));
  assert.equal(awaitsUserAnswer({ ...message, role: "user" }), false);
  assert.equal(awaitsUserAnswer({ ...message, content: [{ ...part, result: "Error" }] }), false);
  assert.equal(awaitsUserAnswer({ ...message, content: [{ ...part, toolName: "bash" }] }), false);
});

test("the user's reply marks the matching option", () => {
  const options = ["React", "Vue"];
  assert.equal(askUserChosen(options, " vue "), 1);
  assert.equal(askUserChosen(options, "Something else"), -1);
  assert.equal(askUserChosen(options, null), -1);
});

test("only interactive chats can opt into follow-up questions", () => {
  const adapter = readFileSync(
    new URL("../src/features/chat/api/chat-adapter.ts", import.meta.url),
    "utf8",
  );
  assert.equal(
    adapter.match(/\.\.\.askUserTool\(true, \{ threadId, messages, remember: false \}\),/g)?.length,
    1,
  );
  assert.equal(
    adapter.match(
      /\.\.\.askUserTool\(!options\.pairId, \{ threadId: resolvedThreadId, messages \}\),/g,
    )?.length,
    2,
  );
  assert.match(
    adapter,
    /const wanted = useChatPreferencesStore\.getState\(\)\.followUpQuestions;/,
  );
  assert.match(adapter, /if \(!interactive\) return \{ listed: false, off: false \};/);
  assert.doesNotMatch(adapter, /^\s+ASK_USER_TOOL_NAME,$/m);
  assert.match(adapter, /if \(!turn\.listed\) return \{\};/);
  assert.match(adapter, /if \(turn\.off\) return \{ no_questions: "off" \};/);
  assert.equal(
    adapter.match(
      /\.\.\.noQuestionsField\(messages, !!queuedRunSettings, !options\.pairId, resolvedThreadId\),/g,
    )?.length,
    2,
  );
});

test("only a question that was shown takes an answer", () => {
  const card = readFileSync(
    new URL(
      "../src/components/assistant-ui/tool-ui-ask-user.tsx",
      import.meta.url,
    ),
    "utf8",
  );
  assert.match(
    card,
    /const answerable =\s+!isRunning &&\s+askUserShown\(result\) &&/,
  );
  assert.match(card, /thread\.composer\.dictation != null/);
  assert.match(card, /!threadRunning &&\s+!dictating &&/);
});

test("a chosen option is sent once as a reply, never as a command", () => {
  const cancel = () => {};
  assert.equal(takeAskUserLiteralReply(), null);
  markAskUserLiteralReply(cancel);
  assert.equal(takeAskUserLiteralReply(), cancel);
  assert.equal(takeAskUserLiteralReply(), null);
  const thread = readFileSync(
    new URL("../src/components/assistant-ui/thread.tsx", import.meta.url),
    "utf8",
  );
  for (const check of [
    "isRewindCommand",
    "isContextCommand",
    "isSkillsCommand",
    "isCompactCommand",
  ]) {
    assert.match(
      thread,
      new RegExp(`command &&\\s+!overlay &&[^{]*${check}\\(composerText\\)`),
    );
  }
});

test("a choice sends only itself and gives the draft back after the reply", () => {
  const card = readFileSync(
    new URL(
      "../src/components/assistant-ui/tool-ui-ask-user.tsx",
      import.meta.url,
    ),
    "utf8",
  );
  assert.match(card, /composer\.setText\(option\);/);
  assert.doesNotMatch(card, /\$\{option\}\\n\\n/);
  assert.match(card, /prior\.option === text \? prior\.draft : text/);
  assert.match(card, /if \(composer\.getState\(\)\.text === option\) composer\.setText\(draft\)/);
  const thread = readFileSync(
    new URL("../src/components/assistant-ui/thread.tsx", import.meta.url),
    "utf8",
  );
  assert.match(thread, /reply\.option === sentText[\s\S]*?submittedChoice\.current = reply/);
  assert.match(thread, /!composerText && choice\.draft[\s\S]*?setText\(choice\.draft\)/);
});

test("options never hold half an emoji", () => {
  assert.deepEqual(askUserOptions(["whole \u{1F600} emoji", "half \uD83D emoji"]), [
    "whole \u{1F600} emoji",
    "half \uFFFD emoji",
  ]);
});

test("Skip is recognised so the next turn cannot ask again", () => {
  const skip = "Skip, you decide";
  assert.equal(askUserSkipped(skip, skip), true);
  assert.equal(askUserSkipped(` ${skip}\n\nkeep it cheap`, skip), true);
  assert.equal(askUserSkipped("Gaming", skip), false);
  assert.equal(askUserSkipped(`${skip}ing is fine`, skip), false);
  assert.equal(askUserSkipped(undefined, skip), false);
});
