// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const { PART_GROUPS, hasPart, shuffleParts, takesParts, togglePart } =
  await import("../src/features/create/prompt-parts.ts");

const [look, light] = PART_GROUPS.image;
const [photo, film] = look.parts;
const [golden] = light.parts;

test("a part joins the end of the prompt and comes out again", () => {
  const typed = "A red fox in the snow";
  const withFilm = togglePart(typed, film, look);
  assert.equal(withFilm, "A red fox in the snow, cinematic film still");
  assert.equal(hasPart(withFilm, film), true);
  assert.equal(togglePart(withFilm, film, look), typed);
  assert.equal(
    togglePart("A red fox. ", film, look),
    "A red fox, cinematic film still",
  );
});

test("one look replaces another and leaves the light alone", () => {
  const both = togglePart(togglePart("A fox", film, look), golden, light);
  assert.equal(
    togglePart(both, photo, look),
    "A fox, warm golden hour light, natural 35mm photograph",
  );
});

test("a part with nothing typed stands alone, and leaves nothing behind", () => {
  const only = togglePart("", film, look);
  assert.equal(only, film.words);
  assert.equal(togglePart(only, film, look), "");
  assert.equal(togglePart(`${film.words}, a fox`, film, look), "a fox");
});

test("words that only contain a part's are not that part", () => {
  const close = PART_GROUPS.image[2].parts[0];
  assert.equal(hasPart("not an extreme close-up of a fox", close), false);
  assert.equal(
    togglePart("not an extreme close-up of a fox", close, PART_GROUPS.image[2]),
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

test("a surprise takes one part from every group, never the ones already there", () => {
  const groups = PART_GROUPS.video;
  const first = shuffleParts("A fox", groups, () => 0);
  const second = shuffleParts(first, groups, () => 0);
  for (const text of [first, second]) {
    assert.match(text, /^A fox, /);
    for (const group of groups)
      assert.equal(group.parts.filter((part) => hasPart(text, part)).length, 1);
  }
  for (const group of groups)
    assert.ok(
      group.parts.every(
        (part) => !(hasPart(first, part) && hasPart(second, part)),
      ),
    );
});

test("every part has its own words, and a filled-in form takes none", () => {
  for (const groups of Object.values(PART_GROUPS)) {
    const words = groups.flatMap(({ parts }) =>
      parts.map((part) => part.words),
    );
    assert.equal(new Set(words).size, words.length);
    for (const word of words) assert.doesNotMatch(word, /[,;]/);
  }
  assert.equal(takesParts(' {"caption": ""}'), false);
});

test("Images and Video offer Ideas, and nothing runs while a prompt is written", () => {
  for (const page of ["images/images", "video/video"]) {
    const src = readSrc(`features/${page}-page.tsx`);
    assert.match(src, /<IdeasButton/);
    assert.match(src, /<IdeasLine ideas=\{ideas\} \/>/);
    assert.match(src, /readOnly=\{ideas\.writing\}/);
  }
});

test("each size box keeps its own menu, so a hidden copy cannot open with it", () => {
  const box = readSrc("components/media-size-controls.tsx");
  assert.match(box, /const \[open, setOpen\] = useState\(false\);/);
  assert.match(box, /open=\{active && open\}/);
  assert.doesNotMatch(
    readSrc("features/images/images-page.tsx"),
    /widthOpen|heightOpen/,
  );
});
