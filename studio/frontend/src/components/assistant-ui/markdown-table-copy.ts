// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Layout that plain text cannot show: x² would read as x2.
const SHAPED =
  "msup, msub, msubsup, mfrac, msqrt, mroot, mover, munder, munderover, mtable, mphantom, menclose";

function formulaText(formula: Element): string {
  for (const power of formula.querySelectorAll("msup")) {
    const [base, raised] = power.children;
    if (raised?.textContent === "∘" && !base.matches(SHAPED) && !base.querySelector(SHAPED)) {
      power.replaceWith(base.textContent ?? "", "°");
    }
  }
  if (formula.querySelector(SHAPED)) {
    return formula.querySelector("annotation")?.textContent ?? "";
  }
  for (const gap of formula.querySelectorAll("mspace")) {
    if (!/^(?:-|0+(?:\.0+)?[a-z])/.test(gap.getAttribute("width") ?? "")) gap.append(" ");
  }
  // KaTeX puts U+2061 between "log" and "n", but nothing before "log" in "n log n".
  for (const applied of formula.querySelectorAll("mo")) {
    const name = applied.textContent === "\u2061" ? applied.previousElementSibling : null;
    if (/[\p{L}\p{N})]$/u.test(name?.previousElementSibling?.textContent ?? "")) name?.prepend(" ");
  }
  const shown = formula.querySelector("semantics")?.firstElementChild;
  // KaTeX draws a minus sign a spreadsheet can't read, and ends a negative space with U+2063.
  return (shown?.textContent ?? "")
    .replaceAll("−", "-")
    .replace(/\s{1,2}\u2063|\u2061(?=\()/g, "")
    .replace(/[\s\u2061]+/g, " ");
}

// Streamdown reads a cell's textContent, where a formula repeats itself and <br> is empty.
export function copyableTable(
  table: HTMLTableElement,
  lineBreak: string,
): HTMLTableElement {
  const copy = table.cloneNode(true) as HTMLTableElement;
  for (const formula of copy.querySelectorAll(".katex")) {
    formula.replaceWith(formulaText(formula));
  }
  for (const br of copy.querySelectorAll("br")) {
    // The HTML copied alongside leaves out what a <br> holds.
    br.append(lineBreak);
  }
  return copy;
}
