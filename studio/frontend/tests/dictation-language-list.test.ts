// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const list = readSrc("features/settings/tabs/voice-tab.tsx").match(
  /const DICTATION_LANGUAGES[^=]*= \[([\s\S]*?)\n\];/,
);
const offered = [...(list?.[1] ?? "").matchAll(/value: "([^"]+)"/g)].map(
  (match) => match[1],
);

test("Czech can be picked as the dictation language (#27448)", () => {
  assert.ok(offered.includes("cs-CZ"));
});

test("every language the default dictation model names can be picked", () => {
  const sidecar = readFileSync(
    new URL("../../backend/core/inference/stt_sidecar.py", import.meta.url),
    "utf8",
  );
  const names = sidecar.match(/QWEN3_ASR_LANGUAGE_NAMES = \{([\s\S]*?)\n\}/);
  const codes = [...(names?.[1] ?? "").matchAll(/"([a-z]+)":/g)].map(
    (match) => match[1],
  );
  assert.ok(codes.length >= 30);
  const primaries = new Set(offered.map((tag) => tag.split("-", 1)[0]));
  // Filipino and Cantonese: the browser tag is not the code every engine takes.
  const missing = codes.filter(
    (code) => !primaries.has(code) && code !== "tl" && code !== "yue",
  );
  assert.deepEqual(missing, []);
});

test("no dictation language is listed twice", () => {
  assert.equal(new Set(offered).size, offered.length);
});
