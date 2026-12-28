// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { locateQuote } from "../src/components/file-viewer/pdf-quote.ts";

test("a quote is found across Markdown, hyphenation, ligatures and other text", () => {
  const head = "The warranty covers every part of the machine";
  const tail = "for thirty six months after the day of purchase";
  for (const [text, quote, found] of [
    [
      "The eﬃcient exam-\nple costs 5. End",
      "**The efficient** example costs 5.",
      "The eﬃcient exam-\nple costs 5",
    ],
    [`x ${head} [12] ${tail} y`, `${head} ${tail}`, `${head} [12] ${tail}`],
    ["Total: 5 euros", "5 euros", null],
  ] as const) {
    const at = locateQuote(text, quote);
    assert.equal(at && text.slice(...at), found);
  }
});
