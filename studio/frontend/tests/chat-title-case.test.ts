// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Title Case rules for auto-generated chat titles.

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";
import {
  shortTitleFromUserText,
  toTitleCaseTitle,
} from "../src/features/chat/utils/title-case.ts";

test("title case keeps minor words lowercase and preserves brands and acronyms", () => {
  assert.equal(toTitleCaseTitle("greeting exchange"), "Greeting Exchange");
  assert.equal(toTitleCaseTitle("imran khan location"), "Imran Khan Location");
  assert.equal(toTitleCaseTitle("train LoRA models with GPU"), "Train LoRA Models with GPU");
  assert.equal(toTitleCaseTitle("iPhone CSV export"), "iPhone CSV Export");
  assert.equal(toTitleCaseTitle("hola mundo"), "Hola Mundo");
  assert.equal(toTitleCaseTitle("简洁的聊天标题"), "简洁的聊天标题");
});

test("short fallback drops filler and trailing minor words", () => {
  assert.equal(
    shortTitleFromUserText("Shortly tell me the best open weight models came in this december."),
    "the best open weight models came",
  );
  const provider = readSrc("features/chat/runtime-provider.tsx");
  assert.match(provider, /return await persistTitle\(shortTitleFromUserText\(userText\)\)/);
  assert.match(provider, /return await persistTitle\(title\)/);
});
