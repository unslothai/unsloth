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

test("the viewer skips prices, decimals and signed values that only look alike after folding", () => {
  for (const [other, wanted] of [
    ["Annual price $190", "Annual price $19"],
    ["Member discount 1.25%", "Member discount 12.5%"],
    ["Growth rate −30%", "Growth rate 30%"],
    ["190 dollars per month", "90 dollars per month"],
    ["Annual price $19.95", "Annual price $19"],
  ] as const) {
    const text = other + "\n" + wanted;
    const at = locateQuote(text, wanted);
    assert.equal(at?.[0], text.indexOf("\n") + 1);
    assert.equal(locateQuote(other, wanted), null);
  }
});

test("numeric agreement also applies to the partial match around a footnote", () => {
  const head = "Every part of this machine is covered for";
  const tail = "months after the original purchase date";
  const quote = head + " 12 " + tail;
  assert.ok(locateQuote(head + " [2] 12 " + tail, quote));
  assert.equal(locateQuote(head + " [2] 120 " + tail, quote), null);
});
