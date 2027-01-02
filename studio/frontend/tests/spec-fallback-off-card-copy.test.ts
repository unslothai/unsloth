// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import test from "node:test";
import { enText } from "./helpers/en-text.ts";

import { readSrc } from "./helpers/kit.ts";

const KEY = "runSettings.specFallback.drafterOffCard";

test("a drafter that pushed layers off the card names both contexts", () => {
  const settings = readSrc("features/chat/chat-settings-sheet.tsx");
  const branch = settings.match(/case "drafter_off_card":[\s\S]*?(?=\n    case )/);
  assert.ok(branch, "specFallbackMessage has no drafter_off_card case");
  assert.ok(branch[0].includes(KEY));
  for (const name of ["drafter", "tokens", "limit"]) {
    assert.match(branch[0], new RegExp(`\\b${name}\\b`));
    assert.ok(enText(KEY).includes(`{${name}}`));
  }
  assert.doesNotMatch(enText(KEY), /llama\.cpp|force|update/i);
});

test("no limit is named when no context holds both", () => {
  const settings = readSrc("features/chat/chat-settings-sheet.tsx");
  assert.match(
    settings,
    /if \(!drafterContextTokens\) \{\s*return translate\("runSettings\.specFallback\.drafterOffCardNoLimit"/,
  );
  assert.ok(!enText(`${KEY}NoLimit`).includes("{limit}"));
});

test("every language has the notice with its three values", () => {
  const dir = new URL("../src/i18n/locales/", import.meta.url);
  for (const file of readdirSync(dir).filter((f) => f.endsWith(".ts"))) {
    const text = readFileSync(new URL(file, dir), "utf8").match(
      /drafterOffCard:\s*"([^"]+)"/,
    );
    assert.ok(text, file);
    for (const name of ["drafter", "tokens", "limit"]) {
      assert.ok(text[1].includes(`{${name}}`), `${file}: ${name}`);
    }
    const short = readFileSync(new URL(file, dir), "utf8").match(
      /drafterOffCardNoLimit:\s*"([^"]+)"/,
    );
    assert.ok(short, file);
    assert.ok(text[1].startsWith(short[1]) && !short[1].includes("{limit}"), file);
  }
});
