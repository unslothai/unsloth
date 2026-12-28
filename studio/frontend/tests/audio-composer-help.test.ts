// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { clipRecipe } from "../src/features/audio/reuse-clip.ts";
import { languageOf } from "../src/features/audio/text-language.ts";
import {
  findMarks,
  openMark,
  placeMark,
  speechMarks,
} from "../src/features/audio/speech-marks.ts";
import {
  installLocalStorageFake,
  registerBundlerResolver,
} from "./helpers/kit.ts";

installLocalStorageFake();
registerBundlerResolver();
const { eachTake, seedForTake } = await import(
  "../src/features/audio/takes.ts"
);

test("moods are offered only where the model reads them, and replace what was typed", () => {
  assert.deepEqual(speechMarks("kokoro_tts"), []);
  assert.deepEqual(speechMarks(null), []);
  const all = speechMarks("fish_audio");
  assert.deepEqual(openMark("Oh no [si", 9), { from: 6, query: "si" });
  assert.equal(openMark("Oh no [sigh] ", 13), null);
  const [sigh] = findMarks(all, "sigh");
  assert.deepEqual(placeMark("Oh no [si, again", 6, 9, sigh), {
    text: "Oh no [sigh] , again",
    caret: 13,
  });
  assert.deepEqual(placeMark("Oh [] no", 3, 4, sigh), {
    text: "Oh [sigh] no",
    caret: 9,
  });
  assert.match(speechMarks("higgs_audio_tts")[0].insert, /^<\|emotion:/);
});

test("a line's language shows only when there is enough of it", () => {
  assert.equal(
    languageOf("Buenas noches, la mesa está lista para los dos"),
    "Spanish",
  );
  assert.equal(languageOf("The kettle is on and it is for you"), "English");
  assert.equal(languageOf("こんにちは"), "Japanese");
  assert.equal(languageOf("Hola"), null);
  assert.equal(languageOf("Porthcawl Aberystwyth Llandudno Swansea"), null);
});

test("an old clip gives back its voice and settings, but not its seed", () => {
  assert.equal(clipRecipe({ settings: { seed: 4 } }, "voice"), null);
  assert.equal(clipRecipe({}, "voice"), null);
  assert.deepEqual(
    clipRecipe(
      {
        settings: {
          instructions: "Calm",
          language: "en",
          temperature: 0.7,
          seed: 4,
          options: { voice: "af_heart", speed: 1.2, seed: 4, broken: { a: 1 } },
        },
      },
      "voice",
    ),
    {
      voice: { source: "builtin", voiceId: null, builtin: "af_heart" },
      instructions: "Calm",
      language: "en",
      temperature: 0.7,
      options: { speed: 1.2 },
    },
  );
  assert.deepEqual(clipRecipe({ voice_id: "v1" }, null)?.voice, {
    source: "saved",
    voiceId: "v1",
    builtin: null,
  });
  // Made in the model's own voice, so not in the one that is picked now.
  assert.deepEqual(
    clipRecipe({ settings: { max_tokens: 2048 } }, null)?.voice,
    {
      source: "builtin",
      voiceId: null,
      builtin: null,
    },
  );
});

test("two takes share a group and never a seed; the first survives the second", async () => {
  assert.deepEqual(seedForTake({ seed: 7, speed: 1 }, 1), {
    seed: 8,
    speed: 1,
  });
  assert.deepEqual(seedForTake({ seed: 7 }, 0), { seed: 7 });
  assert.deepEqual(seedForTake({ speed: 1 }, 1), { speed: 1 });
  const { signal } = new AbortController();
  const sent: { take?: number; group_id?: string }[] = [];
  const ends: boolean[] = [];
  const make = async (take: object, _index: number, last: boolean) => {
    sent.push(take);
    ends.push(last);
  };
  await eachTake(make, signal, false);
  assert.deepEqual(sent.splice(0), [{}]);
  await eachTake(make, signal, true);
  assert.deepEqual(ends, [true, false, true]);
  assert.deepEqual(
    sent.map(({ take }) => take),
    [1, 2],
  );
  assert.match(sent[0].group_id ?? "", /^[0-9a-f]{32}$/);
  assert.equal(sent[0].group_id, sent[1].group_id);

  const breaks = async (_take: object, index: number) => {
    if (index === 1) throw new Error("out of memory");
  };
  await assert.rejects(
    eachTake(breaks, signal, true),
    /first take is saved.*out of memory/,
  );
  const stopped = new AbortController();
  stopped.abort();
  await eachTake(breaks, stopped.signal, true);
});
