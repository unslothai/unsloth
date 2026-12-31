// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const MIN_LETTERS = 12;
const PROBE_LETTERS = 32;

/** Indexing adds Markdown, joins hyphenated lines and expands ligatures, so only letters and digits compare. */
function letters(text: string): { plain: string; at: number[] } {
  let plain = "";
  const at: number[] = [];
  let index = 0;
  for (const char of text) {
    for (const letter of char.normalize("NFKC").toLowerCase()) {
      if (!/[\p{L}\p{N}]/u.test(letter)) continue;
      plain += letter;
      for (let i = 0; i < letter.length; i++) at.push(index);
    }
    index += char.length;
  }
  return { plain, at };
}

const numbers = (value: string) =>
  value.normalize("NFKC").replaceAll("−", "-").match(/-?\p{N}+(?:[.,]\p{N}+)*/gu)?.join(" ") ?? "";

export function locateQuote(
  text: string,
  quote: string,
): [number, number] | null {
  const page = letters(text);
  const wanted = letters(quote).plain;
  if (wanted.length < MIN_LETTERS) return null;
  let start = page.plain.indexOf(wanted);
  const expected = numbers(quote);
  if (start >= 0 && expected) {
    const startsNumber = /^\p{N}/u.test(wanted);
    const endsNumber = /\p{N}$/u.test(wanted);
    for (let at = start; at >= 0; at = page.plain.indexOf(wanted, at + 1)) {
      let from = page.at[at]!;
      const last = page.at[at + wanted.length - 1]!;
      const to = last + (text.codePointAt(last)! > 0xffff ? 2 : 1);
      if (startsNumber) {
        const before = text.slice(Math.max(0, from - 3), from).normalize("NFKC");
        if (/\p{N}[.,]?$/u.test(before)) continue;
        if (/[-−]$/u.test(before)) from--;
      }
      if (endsNumber && /^[.,]?\p{N}/u.test(text.slice(to, to + 3).normalize("NFKC"))) continue;
      if (numbers(text.slice(from, to)) === expected) return [page.at[at]!, to];
    }
  }
  let length = wanted.length;
  if (start < 0 && wanted.length > PROBE_LETTERS) {
    const head = page.plain.indexOf(wanted.slice(0, PROBE_LETTERS));
    const tail =
      head < 0 ? -1 : page.plain.indexOf(wanted.slice(-PROBE_LETTERS), head);
    start = head;
    length =
      tail < 0 || tail - head > wanted.length * 1.5
        ? PROBE_LETTERS
        : tail + PROBE_LETTERS - head;
  }
  if (start < 0) return null;
  return [page.at[start]!, page.at[start + length - 1]! + 1];
}

export type MarkBox = {
  left: number;
  top: number;
  width: number;
  height: number;
};

export function quoteBoxes(layer: Element, quote: string): MarkBox[] {
  const nodes: { node: Text; start: number }[] = [];
  let text = "";
  const walker = document.createTreeWalker(layer, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    if (node instanceof Text) {
      nodes.push({ node, start: text.length });
      text += node.data;
    } else if (node.nodeName === "BR") text += "\n";
  }
  const found = locateQuote(text, quote);
  if (!found) return [];
  const page = layer.getBoundingClientRect();
  if (!page.width || !page.height) return [];
  const boxes: MarkBox[] = [];
  for (const { node, start } of nodes) {
    const from = Math.max(found[0] - start, 0);
    const to = Math.min(found[1] - start, node.data.length);
    if (from >= to) continue;
    const range = document.createRange();
    range.setStart(node, from);
    range.setEnd(node, to);
    for (const rect of range.getClientRects()) {
      if (rect.width < 1) continue;
      boxes.push({
        left: (rect.left - page.left) / page.width,
        top: (rect.top - page.top) / page.height,
        width: rect.width / page.width,
        height: rect.height / page.height,
      });
    }
  }
  return boxes;
}
