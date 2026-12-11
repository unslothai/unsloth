// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { blankDraft, hasVoice, toSavePayload } from "../src/features/characters/draft.ts";
import { narrationText, speakerOfSpokenText, spokenReply } from "../src/features/characters/voice.ts";
import { registerSpeechRouter, routeSpeech, setThreadAutoRead, threadAutoReads } from "../src/features/chat/voice/speech-routing.ts";
import type { Character } from "../src/features/characters/types.ts";

const read = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");

const reply = '*She tips her hat.* "Welcome aboard." *A gull cries overhead.* “Mind the rigging.”';

test("narration reads everything, skips *actions*, or keeps only quoted speech", () => {
  assert.equal(narrationText(reply, "all"), reply);
  assert.equal(narrationText(reply, "skipActions"), '"Welcome aboard." “Mind the rigging.”');
  assert.equal(narrationText(reply, "dialogue"), "Welcome aboard. Mind the rigging.");
  // With no quoted line, dialogue mode still reads the text rather than nothing.
  assert.equal(narrationText("*nods* Sure thing.", "dialogue"), "Sure thing.");
  assert.equal(narrationText("**Bold** move.", "skipActions"), "move.");
});

const character = (id: string, name: string, voice?: Character["voice"]) => ({ id, name, voice }) as Character;
const mira = character("mira", "Mira", { studioVoiceId: "v1", rate: 1.2 });
const kip = character("kip", "Kip");
const msg = (text: string, roleplay?: Record<string, unknown>, role = "assistant") => ({
  role,
  content: [{ type: "text", text }],
  metadata: roleplay ? { custom: { roleplay } } : {},
});

test("the speaker of read-aloud text is the stamped speaker, the turn before, or the only character", () => {
  const characters = { mira, kip };
  const messages = [
    msg("Hi", undefined, "user"),
    msg("Mira: Hello there.", { kind: "reply", speakerId: "mira", speakerName: "Mira" }),
    msg("", { kind: "turn", speakerId: "kip" }, "user"),
    msg("Hey!"),
  ];
  assert.equal(speakerOfSpokenText(messages, "Mira: Hello there.", [mira, kip], characters), mira);
  assert.equal(speakerOfSpokenText(messages, "Hey!", [mira, kip], characters), kip);
  assert.equal(speakerOfSpokenText([msg("Alone.")], "Alone.", [mira], characters), mira);
  assert.equal(speakerOfSpokenText(messages, "not in this chat", [mira, kip], characters), null);
  assert.equal(spokenReply("Mira: Hello there.", mira, "all"), "Hello there.");
});

test("a routed chat picks the voice; unregistering hands read aloud back to Settings", () => {
  const off = registerSpeechRouter((text) => (text === "x" ? { text: "y", voice: { providerVoice: "nova" } } : null));
  assert.deepEqual(routeSpeech("x"), { text: "y", voice: { providerVoice: "nova" } });
  assert.equal(routeSpeech("other"), null);
  off();
  assert.equal(routeSpeech("x"), null);
  const stop = setThreadAutoRead("t1");
  assert.equal(threadAutoReads(null, "t1"), true);
  stop();
  assert.equal(threadAutoReads("t1"), false);
});

test("an all-default voice is cleared on save instead of stored", () => {
  assert.equal(hasVoice(null), false);
  assert.equal(hasVoice({ providerVoice: "  " }), false);
  assert.equal(hasVoice({ rate: 0.9 }), true);
  const empty = toSavePayload({ ...blankDraft(), name: "A" });
  assert.ok(empty.clear.includes("voice") && !("voice" in empty.fields));
  const voiced = toSavePayload({ ...blankDraft(), name: "A", voice: { systemVoiceURI: "x" } });
  assert.deepEqual(voiced.fields.voice, { systemVoiceURI: "x" });
  assert.ok(!voiced.clear.includes("voice"));
});

test("read aloud honours a per-message voice, and character chats register one", () => {
  const adapter = read("features/chat/adapters/studio-speech-synthesis-adapter.ts");
  assert.match(adapter, /const routed = routeSpeech\(spokenText\);/);
  assert.match(adapter, /generateStudioTtsAudio\(chunk, signal, voice\?\.studioVoiceId\)/);
  assert.match(adapter, /generateCustomTtsAudio\(chunk, signal, voice\?\.providerVoice\)/);
  assert.match(adapter, /createConfiguredUtterance\(spoken, lang, voice\)/);
  // A character's missing voice must not wipe the Settings voice.
  assert.match(adapter, /if \(characterVoice\) \{\s*return new Error/);
  assert.match(read("features/characters/chat/character-stage.tsx"), /<CharacterVoiceController \/>/);
  assert.match(read("components/assistant-ui/auto-read-aloud.tsx"), /threadAutoReads\(/);
});

test("a character's speed and pitch keep an explicit 1.00 and show the Settings value when unset", () => {
  const editor = read("features/characters/components/editor/voice-editor.tsx");
  assert.match(editor, /value=\{\[current\.rate \?\? settingsRate\]\}/);
  assert.match(editor, /onValueChange=\{\(\[value\]\) => update\(\{ rate: value \}\)\}/);
  assert.match(editor, /onValueChange=\{\(\[value\]\) => update\(\{ pitch: value \}\)\}/);
  assert.match(editor, /update\(\{ rate: undefined \}\)/);
  assert.doesNotMatch(editor, /Math\.abs\(value - 1\)/);
});

test("a voice sample is saved with its transcript, so models that need one can speak it", () => {
  const editor = read("features/characters/components/editor/voice-editor.tsx");
  assert.match(editor, /const transcript = await transcribeSample\(input\.id\)\.catch\(\(\) => ""\);/);
  assert.match(editor, /transcript: transcript \|\| null,/);
  assert.match(editor, /purpose: "reference",/);
});

test("a group round waits for the reply being read aloud before the next character starts", () => {
  const round = read("features/characters/chat/group-round-controller.tsx");
  assert.match(round, /const narrated = useVoiceSettingsStore\.getState\(\)\.autoReadAloud \|\| threadAutoReads\(threadId\);/);
  assert.match(round, /if \(speaking \|\| \(!heard && Date\.now\(\) - startedAt < NARRATION_START_MS\)\)/);
});
