// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import test from "node:test";
import { buildCharacterPrompt, type PromptCharacter } from "../src/features/characters/prompt/build.ts";
import type { AssistantSettings, RoleplayMessageMeta, SceneSettings } from "../src/features/characters/types.ts";

type Case = {
  name: string;
  character: PromptCharacter & { extensions: { unsloth_assistant?: AssistantSettings } };
  persona: { name: string; description: string };
  scene: SceneSettings;
  turns: { role: "user" | "assistant"; text: string; kind?: RoleplayMessageMeta["kind"] }[];
  seed: string;
  startedAt: number;
  now: number;
  model: string;
  language: string;
  examples?: "always" | "never";
  sent?: { system: string; turns: (string | null)[]; stop: string[] };
};

// studio/backend/tests/test_character_prompt.py holds core/characters/prompt.py, which scheduled tasks use, to the
// same texts; UPDATE_CHARACTER_PROMPTS=1 rewrites them after an intended change.
const FIXTURE = new URL("./fixtures/character-prompts.json", import.meta.url);

process.env.TZ = "UTC";
for (const method of ["toLocaleDateString", "toLocaleTimeString"] as const) {
  const format = Date.prototype[method];
  Date.prototype[method] = function (_locales?: unknown, options?: Intl.DateTimeFormatOptions) {
    return format.call(this, "en-US", options).replace(" ", " ");
  };
}

test("a chat with one character sends the texts scheduled tasks build for it", () => {
  const { cases } = JSON.parse(readFileSync(FIXTURE, "utf8")) as { cases: Case[] };
  const built = cases.map(({ character, persona, scene, turns, seed, startedAt, now, model, language, examples }) => {
    Object.defineProperty(globalThis, "navigator", { value: { language }, configurable: true });
    const assistant = character.extensions.unsloth_assistant;
    const prompt = buildCharacterPrompt({
      cast: [{ ...character, id: "c", characterBook: null, ...assistant, assistant: Boolean(assistant) }],
      speakerId: "c",
      persona,
      scene,
      history: turns.map(({ role, text, kind }) => ({
        role,
        text,
        meta: kind === "opening" ? { kind } : kind === "reply" ? { kind, speakerId: "c", speakerName: character.name } : null,
      })),
      seed,
      startedAt: new Date(startedAt),
      now: new Date(now),
      model,
      options: { examples },
    });
    return {
      system: prompt.system,
      turns: prompt.texts.map((text, index) => (prompt.sent[index] ? text : null)),
      stop: prompt.stop,
    };
  });
  if (process.env.UPDATE_CHARACTER_PROMPTS) {
    const updated = { cases: cases.map((entry, index) => ({ ...entry, sent: built[index] })) };
    writeFileSync(FIXTURE, `${JSON.stringify(updated, null, 2)}\n`);
    return;
  }
  assert.deepEqual(built, cases.map((entry) => entry.sent));
});
