// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { locateQuote, quoteBoxes } from "../src/components/file-viewer/pdf-quote.ts";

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

test("prices, decimals and signed values that only look alike come second", () => {
  for (const [other, wanted] of [
    ["Annual price $190", "Annual price $19"],
    ["Member discount 1.25%", "Member discount 12.5%"],
    ["Growth rate −30%", "Growth rate 30%"],
    ["190 dollars per month", "90 dollars per month"],
    ["Annual price $19.95", "Annual price $19"],
    ["Annual price $19．95", "Annual price $19"],
  ] as const) {
    const text = other + "\n" + wanted;
    const at = locateQuote(text, wanted);
    assert.equal(at?.[0], text.indexOf("\n") + 1);
    assert.equal(locateQuote(other, wanted)?.[0], other.indexOf(wanted[0]!));
  }
  const signed = "30 percent growth\n−30 percent growth";
  assert.equal(locateQuote(signed, "−30 percent growth")?.[0], signed.lastIndexOf("30"));
});

test("a list marker is not part of a quote starting with a word", () => {
  const quote = "Annual price $19";
  const text = `${quote}0\n1.${quote}`;
  assert.equal(locateQuote(text, quote)?.[0], text.lastIndexOf(quote));
  assert.equal(locateQuote("1.Terms and conditions\nTerms and conditions", "Terms and conditions")?.[0], 2);
});

function markedLines(lines: string[], quote: string): number[] {
  class FakeText {
    data: string;
    line: number;
    constructor(data: string, line: number) {
      this.data = data;
      this.line = line;
    }
  }
  const nodes = lines.flatMap((data, line) => [new FakeText(data, line), { nodeName: "BR" }]);
  const box = (top: number) => ({ left: 0, top, width: 50, height: 1 });
  const dom = {
    Text: FakeText,
    NodeFilter: { SHOW_ELEMENT: 1, SHOW_TEXT: 4 },
    document: {
      createTreeWalker: (_: unknown, show: number) => {
        const seen = nodes.filter((node) => show & (node instanceof FakeText ? 4 : 1));
        return { nextNode: () => seen.shift() ?? null };
      },
      createRange: () => {
        let line = 0;
        const setStart = (node: FakeText) => {
          line = node.line;
        };
        return { setStart, setEnd: () => undefined, getClientRects: () => [box(line)] };
      },
    },
  };
  Object.assign(globalThis, dom);
  try {
    const layer = { getBoundingClientRect: () => ({ left: 0, top: 0, width: 1, height: 1 }) } as unknown as Element;
    return quoteBoxes(layer, quote).map((mark) => mark.top);
  } finally {
    for (const name of Object.keys(dom)) Reflect.deleteProperty(globalThis, name);
  }
}

test("a number at the end of a line does not run into the next line's number", () => {
  const terms = ["1. The annual subscription costs $19.", "2. The setup fee for members is $25.", "3. The late fee is $5."];
  assert.deepEqual(markedLines(terms, "The annual subscription costs $19."), [0]);
  assert.deepEqual(markedLines(terms, "The setup fee for members is $25."), [1]);
  const warranty = ["The warranty ends in 2027.", "24 parts are covered by the warranty."];
  assert.deepEqual(markedLines(warranty, "The warranty ends in 2027."), [0]);
  assert.deepEqual(markedLines(warranty, "24 parts are covered by the warranty."), [1]);
  const plans = ["Annual subscription $190.", "Renewal discount 1.25%.", "Annual subscription $19.", "Renewal discount 12.5%."];
  assert.deepEqual(markedLines(plans, "Annual subscription $19."), [2]);
  assert.deepEqual(markedLines(plans, "Renewal discount 12.5%."), [3]);
  assert.deepEqual(markedLines(["Annual price $190", "Annual price $19", "2. Notes"], "Annual price $19"), [1]);
});
