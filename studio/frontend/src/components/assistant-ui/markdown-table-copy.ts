// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { formulaText } from "./formula-text.ts";

const CITATION = '[data-slot="citation-ref"]';
const MARK = "\uFFFF";
const REF = String.raw`${MARK}\[\d+\]`;
const SEP = String.raw`[ \t,;،、，&+/–—-]*`;
const GROUP = String.raw`(?:\(${REF}(?:${SEP}${REF})*\)|${REF})`;
const MARKS = String.raw`${GROUP}(?:${SEP}${GROUP})*`;
const LABEL = String.raw`${MARKS}(?:[ \t]*[\p{L}\p{M}]+\.?[ \t]*${MARKS})*`;
const INLINE = String.raw`[ \t]*${MARKS}`;
const WORD = String.raw`[\p{LC}\p{M}\p{N}_]`;
const MARKS_IN_CELL = new RegExp(
  String.raw`(^[ \t]*${LABEL}|^[ \t]*\(${LABEL}\))|(?<=${WORD})(${INLINE})(?=${WORD})|${INLINE}`,
  "gmu",
);

const leaves = (node: Node): Node[] =>
  node.hasChildNodes() ? [...node.childNodes].flatMap(leaves) : [node];

function removeMarks(cell: Element, marks: Iterable<Element>): void {
  for (const mark of marks) mark.replaceWith(`${MARK}[${mark.textContent}]`);
  const texts = leaves(cell).map((leaf) => ({
    leaf,
    text: leaf.nodeName === "BR" ? "\n" : (leaf.textContent ?? ""),
  }));
  // Overwrite removed text in place so each leaf keeps its length for the loop below.
  const cleaned = texts
    .map(({ text }) => text)
    .join("")
    .replace(MARKS_IN_CELL, (found, label, betweenWords) =>
      label ?? (betweenWords ? " " : "").padEnd(found.length, MARK),
    );
  let at = 0;
  for (const { leaf, text } of texts) {
    const now = cleaned.slice(at, (at += text.length)).replaceAll(MARK, "");
    if (now !== text) leaf.textContent = now;
  }
}

export function copyableTable(
  table: HTMLTableElement,
  lineBreak: string,
): HTMLTableElement {
  const copy = table.cloneNode(true) as HTMLTableElement;
  for (const formula of copy.querySelectorAll(".katex")) {
    formula.replaceWith(formulaText(formula));
  }
  if (copy.querySelector(CITATION)) {
    for (const cell of copy.querySelectorAll("th, td")) {
      const marks = cell.querySelectorAll(CITATION);
      if (marks.length > 0) removeMarks(cell, marks);
    }
  }
  for (const br of copy.querySelectorAll("br")) {
    br.append(lineBreak);
  }
  return copy;
}
