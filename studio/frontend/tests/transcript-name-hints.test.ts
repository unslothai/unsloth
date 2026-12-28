// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { nameHints } from "../src/features/audio/transcript/name-hints.ts";

const SPEAKERS = [
  { id: "A", label: "Speaker 1" },
  { id: "B", label: "Speaker 2" },
];
const hints = (lines: string[], names: Record<string, string> = {}) =>
  Object.fromEntries(
    nameHints(
      lines.map((line, i) => ({ start: i, end: i + 1, speaker: line[0], text: line.slice(3) })),
      SPEAKERS,
      names,
    ).map(({ speaker, name }) => [speaker, name]),
  );

test("a speaker who says their own name is that name", () => {
  assert.deepEqual(hints(["A: Hi, I'm Priya. Welcome.", "B: My name’s Tomas Rivera, hello."]), {
    A: "Priya",
    B: "Tomas Rivera",
  });
  assert.deepEqual(hints(["A: hello, José here."]), { A: "José" });
  assert.deepEqual(hints(["A: Emily speaking", "B: Hi, Ann here from support."]), { A: "Emily", B: "Ann" });
  assert.deepEqual(hints(["A: Over here we have the plan.", "A: I'm Priya."]), { A: "Priya" });
});

test("a name said to someone belongs to them", () => {
  assert.deepEqual(hints(["B: And that is how it works.", "A: Thanks, Tomas. That helped."]), {
    B: "Tomas",
  });
  assert.deepEqual(hints(["A: Over to you, Bea.", "B: Good evening."]), { B: "Bea" });
});

test("what someone calls themselves outweighs what others say", () => {
  assert.deepEqual(hints(["A: Thanks, Tom.", "B: I'm Tomas, but fine.", "A: Thanks, Tom."]), {
    B: "Tomas",
  });
});

test("feelings, places and days are not names", () => {
  for (const line of [
    "A: I'm Sorry about that.",
    "A: I'm not sure.",
    "A: I'm British, actually.",
    "A: Thank you so much.",
    "A: So, This is it?",
    "A: Over here we have the plan.",
    "A: Come here, look at this.",
    "A: People here like it.",
    "A: Nobody here knows",
    "A: Generally speaking, it works.",
    "A: Living here is hard.",
    "A: Thank you, Dr. Smith.",
  ])
    assert.deepEqual(hints([line, "B: Right."]), {}, line);
});

test("a named speaker is left alone, and a name is offered once", () => {
  assert.deepEqual(hints(["A: I'm Priya."], { A: "P." }), {});
  assert.deepEqual(hints(["B: I'm Priya."], { A: "Priya" }), {});
  assert.deepEqual(hints(["A: I'm Priya.", "B: I'm Priya."]), { A: "Priya" });
});
