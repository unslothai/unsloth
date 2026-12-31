// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";
import { shortPrompt } from "../src/lib/prompt-text.ts";

test("the preview's name keeps a short prompt, cut at a word", () => {
  const long = "a very detailed painting of a lighthouse on a cliff at dusk, waves crashing below, gulls";
  for (const [prompt, max, expected] of [
    ["a red fox in snow", 80, "a red fox in snow"],
    ["  a red\n fox  ", 80, "a red fox"],
    ["", 80, ""],
    [" \n ", 80, ""],
    [long, 40, "a very detailed painting of a lighthouse…"],
    [long, 38, "a very detailed painting of a…"],
    ["x".repeat(50), 10, `${"x".repeat(10)}…`],
    [`a${"🐱".repeat(20)}`, 10, `a${"🐱".repeat(9)}…`],
  ] as const) {
    assert.equal(shortPrompt(prompt, max), expected, prompt);
  }
});

function slice(page: string, from: string, to: string): string {
  const start = page.indexOf(from);
  assert.ok(start >= 0, from);
  return page.slice(start, page.indexOf(to, start));
}

test("the Images preview is a button named for its prompt", () => {
  const page = readSrc("features/images/images-page.tsx");
  const opens = slice(page, "const opensPicture = {", "\n  };");
  for (const attribute of ['role: "button"', "tabIndex: 0", 'openImageLabel(t, stageUpload || !selected ? "" : selected.prompt)']) {
    assert.ok(opens.includes(attribute), attribute);
  }
  assert.equal(page.match(/<img\s+\{\.\.\.opensPicture\}/g)?.length, 2);
  assert.ok(page.includes("open={opensPicture}"));
});

test("each uploaded picture opens under its own key, so another one's edits are not listed with it", () => {
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /key: `images-stage:\$\{paintRound\}`/);
  assert.ok(slice(page, "const handleInitChange = useCallback(", "\n  }, []);").includes("setPaintRound((n) => n + 1)"));
});
