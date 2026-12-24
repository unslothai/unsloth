// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";

import type { whisperCppFallbackReason } from "../src/features/chat/adapters/studio-model-dictation-adapter.ts";
import { readSrc } from "./helpers/kit.ts";

const adapter = readSrc(
  "features/chat/adapters/studio-model-dictation-adapter.ts",
);
const start = adapter.indexOf("export function whisperCppFallbackReason(");
const end = adapter.indexOf("export async function validateSttModel(", start);
assert.ok(start >= 0 && end > start);

type Reason = typeof whisperCppFallbackReason;
const reason = new Function(
  "sttEngineFor",
  `${stripTypeScriptTypes(adapter.slice(start, end)).replace("export ", "")}
   return whisperCppFallbackReason;`,
)((model: string) => (model === "small" ? "gguf" : "transformers")) as Reason;

function status(gguf: object | undefined, transformers = true) {
  return { gguf, transformers: { available: transformers } } as Parameters<
    Reason
  >[0];
}

test("a Whisper model served by Transformers says why whisper.cpp is not used", () => {
  const missing = { available: false, unavailable_reason: "not_installed" };
  assert.equal(reason(status(missing), "small"), "not_installed");
  const failed = { available: false, unavailable_reason: "failed" };
  assert.equal(reason(status(failed), "small"), "failed");
});

test("no notice when nothing was replaced or the server does not say", () => {
  const missing = { available: false, unavailable_reason: "not_installed" };
  const works = { available: true, unavailable_reason: null };
  assert.equal(reason(status(works), "small"), null);
  assert.equal(reason(status(missing), "owner/whisper"), null);
  // Neither engine works: the row already says the model is unavailable.
  assert.equal(reason(status(missing, false), "small"), null);
  assert.equal(reason(status({ available: false }), "small"), null);
  assert.equal(reason(status(undefined), "small"), null);
});

test("Voice settings shows the notice under the chosen model", () => {
  const tab = readSrc("features/settings/tabs/voice-tab.tsx");
  assert.match(
    tab,
    /setWhisperCppProblem\(whisperCppFallbackReason\(status, sttModel\)\);/,
  );
  assert.match(tab, /\{whisperCppProblem \? \([\s\S]{0,250}WHISPER_CPP_NOTICE\[whisperCppProblem\]/);
  // The desktop app has no `unsloth studio update`.
  assert.match(
    tab,
    /whisperCppProblem === "incomplete" && !isTauri\s*\? ` \$\{t\("settings\.voice\.dictation\.sttWhisperCppRepair"\)\}`/,
  );
  const english = readSrc("i18n/locales/en.ts");
  for (const key of ["Pending", "Missing", "Incomplete", "Failed"]) {
    const text = english.match(new RegExp(`sttWhisperCpp${key}:\\s*"([^"]+)"`));
    assert.ok(text, key);
    assert.doesNotMatch(text[1], /unsloth studio update/);
  }
});
