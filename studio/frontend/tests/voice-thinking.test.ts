// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import ts from "@typescript/typescript6";

import { readSrc } from "./helpers/kit.ts";

import {
  VOICE_CHAT_MODEL_VOICE,
  VOICE_DEFAULT_TTS_MODEL,
  cutAbortsSpeechRequest,
  reasoningForTurn,
  } from "../src/features/chat/voice/voice-models.ts";

test("a voice turn thinks only when voice mode was asked to", () => {
  const typed = { voiceModeOn: false, voiceThinking: false };
  assert.equal(reasoningForTurn({ enabled: true, ...typed }), true);
  assert.equal(reasoningForTurn({ enabled: false, ...typed }), false);
  assert.equal(reasoningForTurn({ enabled: false, voiceModeOn: false, voiceThinking: true }), false);

  const spoken = { voiceModeOn: true };
  assert.equal(reasoningForTurn({ enabled: true, voiceThinking: false, ...spoken }), false);
  assert.equal(reasoningForTurn({ enabled: true, voiceThinking: true, ...spoken }), true);
  assert.equal(reasoningForTurn({ enabled: false, voiceThinking: true, ...spoken }), false);
});

test("cutting a reply leaves an audio.cpp sentence to finish", () => {
  // Aborting would stop the voice's process, so the next reply waits for a reload.
  assert.equal(cutAbortsSpeechRequest(VOICE_DEFAULT_TTS_MODEL), false);
  assert.equal(cutAbortsSpeechRequest(null), false);
  // The chat model's own voice is a generation the chat server cancels in place.
  assert.equal(cutAbortsSpeechRequest(VOICE_CHAT_MODEL_VOICE), true);
});

test("voice mode in the main chat leaves a side chat's request alone", async () => {
  const src = readSrc("features/chat/api/chat-adapter.ts");
  const fn = (name: string) => {
    const at = src.search(new RegExp(`(async )?function ${name}\\b`));
    assert.ok(at > 0, name);
    return src.slice(at, src.indexOf("\n}\n", at) + 3);
  };
  const names = ["voiceShapesRun", "turnReasoning", "shouldShapeVoiceReply", "requestReasoningEffort", "withProjectInstructions"];
  const js = ts.transpile(`${names.map(fn).join("\n")}; return { ${names.join(", ")} };`, { target: ts.ScriptTarget.ES2022 });
  const f = new Function(
    "getVoiceMode", "reasoningForTurn", "useVoiceSettingsStore", "composeChatInstructions", "instructionParts", "withVoiceReplyShaping", js,
  )(
    () => "active",
    reasoningForTurn,
    { getState: () => ({ voiceThinking: false, replyInstruction: "conversation" }) },
    ({ systemPrompt }: { systemPrompt: string }) => systemPrompt,
    async () => ({}),
    async (text: string) => `${text} Speak briefly.`,
  );
  const levels = ["low", "high"];
  assert.equal(f.turnReasoning(true), false);
  assert.equal(f.turnReasoning(true, true), true);
  assert.equal(f.requestReasoningEffort("high", levels), "low");
  assert.equal(f.requestReasoningEffort("high", levels, true), "high");
  const prompt = (sideChat: boolean) => f.withProjectInstructions("t", "Help.", undefined, { agentsMd: true, sideChat });
  assert.equal(await prompt(false), "Help. Speak briefly.");
  assert.equal(await prompt(true), "Help.");

  // Every voice check in a run goes through the side chat's exemption.
  assert.equal(src.split("getVoiceMode()").length - 1, 1);
  const run = src.slice(src.indexOf("const sideChat = options.side !== undefined;"));
  assert.doesNotMatch(run, /voiceShapesRun\(\)|turnReasoning\(thinkingSetting\)/);
});
