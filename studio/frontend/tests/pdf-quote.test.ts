// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { locateQuote } from "../src/components/file-viewer/pdf-quote.ts";

const cut = (text: string, quote: string) => {
  const found = locateQuote(text, quote);
  return found && text.slice(...found);
};

test("a quote is found across Markdown, hyphenation, ligatures and line breaks", () => {
  assert.equal(
    cut(
      "Intro. The final\noffice exam-\nple costs 5 euros. End",
      "**The final office** example costs 5 euros.",
    ),
    "The final\noffice exam-\nple costs 5 euros",
  );
  assert.equal(
    cut("An eﬃcient ﬁlter works well here", "efficient filter works"),
    "eﬃcient ﬁlter works",
  );
});

test("a sentence broken by other text is bracketed by its two ends", () => {
  const head = "The warranty covers every part of the machine";
  const tail = "for thirty six months after the day of purchase";
  assert.equal(
    cut(`x ${head} [12] ${tail} y`, `${head} ${tail}`),
    `${head} [12] ${tail}`,
  );
});

test("too short or absent quotes mark nothing", () => {
  assert.equal(locateQuote("Total: 5 euros", "5 euros"), null);
  assert.equal(
    locateQuote(
      "Nothing alike on this page at all",
      "The warranty covers every part",
    ),
    null,
  );
});
