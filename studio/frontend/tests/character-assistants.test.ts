// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { blankDraft, cleanAssistant, toSavePayload } from "../src/features/characters/draft.ts";
import {
  ASSISTANT_FRAME,
  buildCharacterPrompt,
  SOLO_FRAME,
  type PromptCharacter,
} from "../src/features/characters/prompt/build.ts";

function character(overrides: Partial<PromptCharacter> & { id: string; name: string }): PromptCharacter {
  return {
    description: "",
    personality: "",
    scenario: "",
    mesExample: "",
    systemPrompt: "",
    postHistoryInstructions: "",
    depthPrompt: null,
    characterBook: null,
    ...overrides,
  };
}

const teacher = character({ id: "t", name: "Teacher", description: "You explain things step by step.", assistant: true });
const rin = character({ id: "r", name: "Rin", description: "{{char}} is a swordswoman." });
const options = { trimIncomplete: true, collapseBlankLines: true };

test("a one-on-one assistant gets the helper frame, untouched answers and no stop strings", () => {
  const answer = "Here is a table:\n\n\n\n| a | b |\n|---|---|\n| 1 | 2 |";
  const built = buildCharacterPrompt({
    cast: [teacher],
    speakerId: "t",
    persona: { name: "Sam", description: "" },
    scene: {},
    history: [
      { role: "user", text: "Show me a table" },
      { role: "assistant", text: answer },
      { role: "user", text: "Thanks" },
    ],
    options,
  });
  assert.equal(built.assistant, true);
  assert.ok(built.system.startsWith(ASSISTANT_FRAME.replace("{{char}}", "Teacher").replace("{{user}}", "Sam")));
  assert.ok(!built.system.includes("roleplay"));
  assert.ok(built.system.includes("You explain things step by step."));
  assert.deepEqual(built.stop, []);
  // Neither the blank-line collapse nor the sentence trim touches an assistant's answer.
  assert.equal(built.texts[1], answer);
});

test("a roleplay character keeps its frame, stop strings and cleanup", () => {
  const built = buildCharacterPrompt({
    cast: [rin],
    speakerId: "r",
    persona: { name: "Sam", description: "" },
    scene: {},
    history: [
      { role: "user", text: "Hi" },
      { role: "assistant", text: "She nods.\n\n\n\nAnd then she" },
      { role: "user", text: "Go on" },
    ],
    options,
  });
  assert.equal(built.assistant, false);
  assert.ok(built.system.startsWith(SOLO_FRAME.split("{{char}}")[0]));
  assert.deepEqual(built.stop, ["\nSam:"]);
  assert.equal(built.texts[1], "She nods.");
});

test("an assistant in a group follows the group frame", () => {
  const built = buildCharacterPrompt({
    cast: [teacher, rin],
    speakerId: "t",
    persona: { name: "Sam", description: "" },
    scene: {},
    history: [{ role: "user", text: "Hello both" }],
    options,
  });
  assert.equal(built.assistant, false);
  assert.ok(built.stop.includes("\nSam:"));
});

test("an assistant draft saves its settings, and a character draft clears them", () => {
  const draft = { ...blankDraft("assistant"), name: " Tutor ", assistant: { emoji: " 📚 ", starters: ["  Quiz me ", " ", "Explain"] } };
  const { fields, clear } = toSavePayload(draft);
  assert.deepEqual(fields.assistant, { emoji: "📚", starters: ["Quiz me", "Explain"] });
  assert.ok(!clear.includes("assistant"));
  const plain = toSavePayload({ ...blankDraft(), name: "Rin" });
  assert.equal(plain.fields.assistant, undefined);
  assert.ok(plain.clear.includes("assistant"));
  assert.equal(cleanAssistant({ emoji: "", starters: Array.from({ length: 12 }, (_, i) => `p${i}`) }).starters.length, 8);
});
