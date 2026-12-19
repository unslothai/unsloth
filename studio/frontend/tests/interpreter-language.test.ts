// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { detectTranslateLanguage } from "../src/features/translate/detect-language.ts";
import {
  interpreterLanguage,
  resolveInterpreterDirection,
} from "../src/features/translate/interpreter-language.ts";

test("normalizes the UI locale to a Translate language", () => {
  assert.equal(interpreterLanguage("es-419"), "es");
  assert.equal(interpreterLanguage("pt-BR"), "pt");
  assert.equal(interpreterLanguage("zh-TW"), "zh-Hant");
  assert.equal(interpreterLanguage("zh-CN"), "zh");
  assert.equal(interpreterLanguage("fil-PH"), "tl");
  assert.equal(interpreterLanguage("sv"), null);
});

test("routes alternating turns and remembers the latest other language", () => {
  const incoming = resolveInterpreterDirection("en", "ru", "fr");
  assert.deepEqual(incoming, { from: "ru", target: "en", otherLanguage: "ru" });
  assert.deepEqual(
    resolveInterpreterDirection("en", "en", incoming?.otherLanguage ?? null),
    { from: "en", target: "ru", otherLanguage: "ru" },
  );
});

test("waits for a partner language when the first turn uses the UI language", () => {
  assert.equal(resolveInterpreterDirection("en", "en", null), null);
  assert.deepEqual(resolveInterpreterDirection("en", "en", "fr"), {
    from: "en",
    target: "fr",
    otherLanguage: "fr",
  });
});

test("an undetected turn leaves the previous direction available", () => {
  const previous = resolveInterpreterDirection("en", "es", null);
  const otherLanguage = previous?.otherLanguage ?? null;
  assert.equal(
    resolveInterpreterDirection("en", detectTranslateLanguage("42"), otherLanguage),
    null,
  );
  assert.equal(resolveInterpreterDirection("en", "en", otherLanguage)?.target, "es");
});
