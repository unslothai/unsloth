// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";

import { enText } from "./helpers/en-text.ts";
import { readSrc } from "./helpers/kit.ts";

const SHEET = "features/chat/chat-settings-sheet.tsx";
const INPUT = "features/model-picker/components/numeric-value-input.tsx";

const SLIDERS = {
  "Top P": "runSettings.sampling.topP",
  "Repetition Penalty": "runSettings.sampling.repetitionPenalty",
  "Presence Penalty": "runSettings.sampling.presencePenalty",
};

function sliderBlock(key: string): string {
  const source = readSrc(SHEET);
  const at = source.indexOf(`label={t("${key}")}`);
  assert.ok(at > 0, `${key} slider not found`);
  return source.slice(at, source.indexOf("/>", at));
}

for (const [label, key] of Object.entries(SLIDERS)) {
  test(`${label} slider steps by 0.01`, () => {
    assert.equal(enText(key), label);
    assert.match(sliderBlock(key), /step=\{0\.01\}/);
  });
}

function loadSnapToStep() {
  const source = readSrc(INPUT);
  const start = source.indexOf("export function snapToStep");
  const end = source.indexOf("\n}\n", start) + 3;
  const js = stripTypeScriptTypes(source.slice(start, end)).replace("export ", "");
  return new Function(`${js}; return snapToStep;`)() as (
    value: number,
    step: number,
    min?: number,
    max?: number,
  ) => number;
}

test("typed hundredths survive snapToStep on each control's range", () => {
  const snap = loadSnapToStep();
  assert.equal(snap(0.99, 0.01, 0, 1), 0.99);
  assert.equal(snap(1.07, 0.01, 1, 2), 1.07);
  assert.equal(snap(0.37, 0.01, 0, 2), 0.37);
  assert.equal(snap(1, 0.01, 0, 1), 1);
  assert.equal(snap(1, 0.01, 1, 2), 1);
  assert.equal(snap(0, 0.01, 0, 2), 0);
});
