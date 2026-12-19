// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  SIDE_CHAT_SYSTEM,
  sideChatBody,
  sideChatHistory,
  sideChatMessages,
  visibleAnswer,
  MAX_SAVED_SIDE_CHATS,
  parseSideChats,
  serializeSideChats,
} from "../src/features/chat/lib/side-chat.ts";

const text = (role: string, value: string) => ({ role, content: [{ type: "text", text: value }] });

test("the side chat reads the chat's text, newest first within its budget, starting on a user turn", () => {
  const messages = [
    text("user", "first question"),
    text("assistant", "first answer"),
    { role: "assistant", content: [{ type: "tool-call", toolName: "python", args: {} }] },
    text("user", "second question"),
    text("assistant", "second answer"),
  ];
  assert.deepEqual(sideChatHistory(messages), [
    { role: "user", content: "first question" },
    { role: "assistant", content: "first answer" },
    { role: "user", content: "second question" },
    { role: "assistant", content: "second answer" },
  ]);
  // A budget that cuts after an assistant turn drops it, so the user speaks first.
  assert.deepEqual(sideChatHistory(messages, "second question".length + "second answer".length + 5), [
    { role: "user", content: "second question" },
    { role: "assistant", content: "second answer" },
  ]);
  assert.deepEqual(sideChatHistory(messages, "second answer".length), []);
});

test("side questions follow the chat and earlier side answers, alternating roles", () => {
  const history = [
    { role: "user" as const, content: "Plan a trip" },
    { role: "assistant" as const, content: "Day 1: Rome" },
    // The main chat's next turn has not been answered yet.
    { role: "user" as const, content: "Add Florence" },
  ];
  const turns = [
    { id: "a", question: "Is Rome far from Florence?", answer: "About 1.5 hours by train." },
    { id: "b", question: "Failed one", answer: "", error: "x" },
  ];
  assert.deepEqual(sideChatMessages(history, turns, "And Venice?"), [
    { role: "system", content: SIDE_CHAT_SYSTEM },
    { role: "user", content: "Plan a trip" },
    { role: "assistant", content: "Day 1: Rome" },
    { role: "user", content: "Add Florence\n\nIs Rome far from Florence?" },
    { role: "assistant", content: "About 1.5 hours by train." },
    { role: "user", content: "And Venice?" },
  ]);
  assert.equal(history[2].content, "Add Florence");
});

test("a side question never runs tools, and only a local request names the local-only fields", () => {
  const messages = [{ role: "user" as const, content: "q" }];
  const local = sideChatBody(messages, { local: true, model: "m", fields: { temperature: 0.7 } });
  assert.deepEqual(
    { ...local, messages: undefined },
    { model: "m", messages: undefined, stream: true, temperature: 0.7, enable_tools: false, enable_thinking: false, tool_choice: "none", enabled_tools: [] },
  );
  const external = sideChatBody(messages, { local: false, model: "external:p:gpt", fields: { provider_id: "p" } });
  assert.equal(external.enable_tools, false);
  assert.equal("tool_choice" in external, false);
  assert.equal("enable_thinking" in external, false);
  const panel = readFileSync(new URL("../src/features/chat/components/side-chat.tsx", import.meta.url), "utf8");
  assert.doesNotMatch(panel, /^\s*thread_id:/m);
  assert.match(panel, /localCompactionFields\(state, true\)/);
});

test("reasoning a provider sends inline is left out of the answer", () => {
  assert.equal(visibleAnswer("<think>hmm</think>\nParis."), "Paris.");
  assert.equal(visibleAnswer("<think>still thinking"), "");
});

test("side chats survive a reload as text, newest chats first in, and junk is ignored", () => {
  const turns = { "single:a": [{ id: "t1", question: "q", answer: "a", error: "boom" }], "single:empty": [] };
  assert.deepEqual(parseSideChats(serializeSideChats(turns)), { "single:a": [{ id: "t1", question: "q", answer: "a", error: "boom" }] });
  const many = Object.fromEntries(Array.from({ length: MAX_SAVED_SIDE_CHATS + 5 }, (_, n) => [`single:${n}`, [{ id: "t", question: "q", answer: "" }]]));
  const kept = Object.keys(parseSideChats(serializeSideChats(many)));
  assert.equal(kept.length, MAX_SAVED_SIDE_CHATS);
  assert.equal(kept.at(-1), `single:${MAX_SAVED_SIDE_CHATS + 4}`);
  for (const raw of [null, "{", "[]", '{"single:a":{}}', '{"single:a":[{"id":1,"question":"q"}]}']) {
    assert.deepEqual(parseSideChats(raw), {});
  }
});

test("an answer streaming when a new chat is first saved keeps writing to it under the saved key", () => {
  const panel = readFileSync(new URL("../src/features/chat/components/side-chat.tsx", import.meta.url), "utf8");
  const move = panel.slice(panel.indexOf("function moveSideChat"), panel.indexOf("onChatAdopted("));
  assert.match(move, /run\.chat = to;\s*runs\.set\(to, run\);/);
  assert.match(move, /else run\?\.controller\.abort\(\);/);
  assert.match(move, /running: keep && run \? \{ \.\.\.running, \[to\]: true \} : running/);
  assert.match(panel, /patchTurn\(run\.chat, turn\.id, \{ answer: visibleAnswer\(answer\) \}\)/);
  assert.match(panel, /running: \{ \.\.\.current\.running, \[run\.chat\]: false \}/);
});
