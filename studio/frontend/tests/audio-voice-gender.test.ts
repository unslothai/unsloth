// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

register("./bundler-resolver.mjs", import.meta.url);
const { genderIn, genderOf, leadOf, voiceFits, withGender, withLead } = await import(
  "../src/features/audio/records/voice-gender.ts"
);
const { voiceGender } = await import("../src/features/audio/story/story-voices.ts");
const { buildVoiceCreateBody } = await import("../src/features/audio/audio-run-request.ts");

const card = (name: string, line: string, tags: string[] = []) =>
  ({ id: name, name, line, tags, saved: null, option: null }) as const;

test("looking for male voices does not find the female ones", () => {
  const anna = card("Anna", "Female", ["Female"]);
  const paul = card("Paul", "American English, male", ["American English", "Male"]);
  assert.deepEqual([anna, paul].map((one) => voiceFits(one, "male")), [false, true]);
  assert.deepEqual([anna, paul].map((one) => voiceFits(one, "fem")), [true, false]);
  assert.ok(voiceFits(paul, "english, m"));
  assert.ok(voiceFits(anna, "nn"), "a name is found by any part of it");
  assert.ok(voiceFits(anna, ""));
});

test("a voice of yours can be female, male or neutral, and keeps its other labels", () => {
  assert.deepEqual(withGender(["Warm", "Male"], "Neutral"), ["Warm", "Neutral"]);
  assert.deepEqual(withGender(["Warm", "Male"], null), ["Warm"]);
  assert.equal(genderOf(["Warm", "Neutral"]), "Neutral");
  assert.equal(genderOf(undefined), null);
  const body = buildVoiceCreateBody({ source: { clip_id: "c1" }, name: "Robin", tags: ["Neutral"] });
  assert.deepEqual(body.tags, ["Neutral"]);
  assert.ok(!("tags" in buildVoiceCreateBody({ source: { clip_id: "c1" }, name: "Robin", tags: [] })));
});

test("the choice starts a description, and is read back from it", () => {
  assert.equal(withLead("Old and tired", "Neutral"), "A gender-neutral voice. Old and tired");
  assert.equal(withLead("A male voice. Old and tired", "Female"), "A female voice. Old and tired");
  assert.equal(withLead("A female voice, old and tired", null), "old and tired");
  assert.deepEqual(
    ["A gender-neutral voice. ", "a male voice", "An old woman"].map(leadOf),
    ["Neutral", "Male", null],
  );
  assert.deepEqual(
    ["An old woman", "A gruff man", "An androgynous robot", "A man and a woman", "Warm"].map(genderIn),
    ["Female", "Male", "Neutral", null, null],
  );
});

test("a neutral voice suits anyone in a story, whatever its name", () => {
  assert.equal(voiceGender(card("Anna", "Neutral", ["Neutral"])), null);
  assert.equal(voiceGender(card("Anna", "Your voice")), "f");
});

test("the voice popup is its voices: what more there is to do is in the row it opens from", () => {
  const list = readSrc("features/audio/components/voice-list.tsx");
  assert.doesNotMatch(list, /Use more than one voice|MoreVoices/);
  assert.match(readSrc("features/audio/simple/popup-list.tsx"), /not-first:-mt-0\.5/);
});
