// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

const {
  PART_GROUPS,
  SUBJECTS,
  hasPart,
  madeUp,
  shuffleParts,
  surprise,
  takesParts,
  togglePart,
} = await import("../src/features/create/prompt-parts.ts");

const [look, light] = PART_GROUPS.image;
const [photo, film] = look.parts;
const [golden] = light.parts;

test("a part joins the end of the prompt, comes out again, and replaces its own kind only", () => {
  const typed = "A red fox in the snow";
  const withFilm = togglePart(typed, film, look);
  assert.equal(withFilm, "A red fox in the snow, cinematic film still");
  assert.equal(togglePart(withFilm, film, look), typed);
  assert.equal(togglePart("A red fox. ", film, look), "A red fox, cinematic film still");
  assert.equal(
    togglePart(togglePart(withFilm, golden, light), photo, look),
    `${typed}, warm golden hour light, natural 35mm photograph`,
  );
  assert.equal(togglePart(togglePart("", film, look), film, look), "");
  assert.equal(togglePart(`${film.words}, a fox`, film, look), "a fox");
});

test("words that only contain a part's are not that part", () => {
  const framing = PART_GROUPS.image[2];
  assert.equal(
    togglePart("not an extreme close-up of a fox", framing.parts[0], framing),
    "not an extreme close-up of a fox, extreme close-up",
  );
});

test("changes to a picture add up, as sentences", () => {
  const [changes] = PART_GROUPS.edit;
  const [background, night] = changes.parts;
  const both = togglePart(togglePart("", background, changes), night, changes);
  assert.equal(both, "Remove the background. Make it night");
  assert.equal(togglePart(both, background, changes), "Make it night");
});

test("a shuffle takes one part from every group, never the ones already there", () => {
  const groups = PART_GROUPS.video;
  const first = shuffleParts("A fox", groups, () => 0);
  const second = shuffleParts(first, groups, () => 0);
  assert.ok(first.startsWith("A fox, ") && second.startsWith("A fox, "));
  for (const { parts } of groups) {
    const [was, is] = [first, second].map((text) => parts.filter((part) => hasPart(text, part)));
    assert.deepEqual([was.length, is.length], [1, 1]);
    assert.notEqual(was[0], is[0]);
  }
});

test("Surprise me fills an empty box with a whole idea, and another each time", () => {
  for (const groups of [PART_GROUPS.image, PART_GROUPS.video]) {
    let prompt = "";
    for (let i = 0; i < 40; i += 1) {
      assert.equal(madeUp(prompt, groups), true);
      const next = surprise(prompt, groups, () => (i % 10) / 10);
      const subject = SUBJECTS.find((one) => next.startsWith(`${one}, `));
      assert.ok(subject && !prompt.startsWith(subject), next);
      for (const { parts } of groups)
        assert.equal(parts.filter((part) => hasPart(next, part)).length, 1);
      prompt = next;
    }
  }
});

test("Surprise me never writes over what the user typed", () => {
  const groups = PART_GROUPS.image;
  assert.equal(madeUp("A fox", groups), false);
  assert.equal(madeUp(`${SUBJECTS[0]}, at noon`, groups), false);
  assert.equal(madeUp("cinematic film still, neon glow", groups), true);
  assert.equal(takesParts(' {"caption": ""}'), false);
});
