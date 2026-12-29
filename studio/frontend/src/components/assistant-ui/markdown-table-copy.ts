// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { formulaText } from "./formula-text.ts";

const MARK = "\uFFFF";
const MARKS = String.raw`${MARK}\[\d+\](?:[ \t,;،、，&+/–-]*${MARK}\[\d+\])*`;
// "[1] and [2]", in any language.
const LABEL = String.raw`${MARKS}(?:[ \t]*\p{L}{1,3}[ \t]*${MARKS})*`;
const MARKS_IN_CELL = new RegExp(
  String.raw`(^[ \t]*\(?${LABEL})|[ \t]*(?:\(${MARKS}\)|${MARKS})`,
  "gmu",
);
const MARKS_IN_WORD = new RegExp(String.raw`(?<=\w)${MARKS}(?=\w)`, "g");

const leaves = (node: Node): Node[] =>
  node.hasChildNodes() ? [...node.childNodes].flatMap(leaves) : [node];

// A number with no text before it labels a row or a source. Any other would stick to the text.
function removeMarks(cell: Element, marks: Iterable<Element>): void {
  for (const mark of marks) mark.replaceWith(`${MARK}[${mark.textContent}]`);
  const texts = leaves(cell).map((leaf) => ({
    leaf,
    text: leaf.nodeName === "BR" ? "\n" : (leaf.textContent ?? ""),
  }));
  // Every removed character becomes a MARK first, so each text keeps its place.
  const cleaned = texts
    .map(({ text }) => text)
    .join("")
    .replace(MARKS_IN_WORD, (found) => " ".padEnd(found.length, MARK))
    .replace(MARKS_IN_CELL, (found, first) => first ?? MARK.repeat(found.length));
  let at = 0;
  for (const { leaf, text } of texts) {
    const now = cleaned.slice(at, (at += text.length)).replaceAll(MARK, "");
    if (now !== text) leaf.textContent = now;
  }
}

// <br> has no text.
export function copyableTable(
  table: HTMLTableElement,
  lineBreak: string,
): HTMLTableElement {
  const copy = table.cloneNode(true) as HTMLTableElement;
  for (const formula of copy.querySelectorAll(".katex")) {
    formula.replaceWith(formulaText(formula));
  }
  for (const cell of copy.querySelectorAll("th, td")) {
    const marks = cell.querySelectorAll('[data-slot="citation-ref"]');
    if (marks.length > 0) removeMarks(cell, marks);
  }
  for (const br of copy.querySelectorAll("br")) {
    br.append(lineBreak);
  }
  return copy;
}
