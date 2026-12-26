// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// What plain text cannot show: x² would read as x2, a bold vector as a number.
const SHAPED =
  "msup, msub, msubsup, mfrac, msqrt, mroot, mover, munder, munderover, mtable, mphantom, menclose, " +
  '[mathvariant="double-struck"], [mathvariant="script"], [mathvariant="fraktur"], mi[mathvariant*="bold"]';

export function formulaText(formula: Element, mark = ""): string {
  const math = formula.querySelector("math")?.cloneNode(true) as Element | undefined;
  if (!math) return "";
  for (const power of math.querySelectorAll("msup")) {
    const [base, raised] = power.children;
    if (raised?.textContent === "∘" && !power.querySelector(SHAPED)) {
      power.replaceWith(base.textContent ?? "", "°");
    }
  }
  if (math.querySelector(SHAPED)) {
    const source = math.querySelector("annotation")?.textContent ?? "";
    return source && `${mark}${source}${mark}`;
  }
  for (const gap of math.querySelectorAll("mspace")) {
    if (!/^(?:-|0+(?:\.0+)?[a-z])/.test(gap.getAttribute("width") ?? "")) gap.append(" ");
  }
  // KaTeX puts U+2061 between "log" and "n", but nothing before "log" in "n log n".
  for (const applied of math.querySelectorAll("mo")) {
    const name = applied.textContent === "\u2061" ? applied.previousElementSibling : null;
    if (/[\p{L}\p{N})]$/u.test(name?.previousElementSibling?.textContent ?? "")) name?.prepend(" ");
  }
  const shown = math.querySelector("semantics")?.firstElementChild;
  // KaTeX draws a minus sign a calculator can't read, and ends a negative space with U+2063.
  return (shown?.textContent ?? "")
    .replaceAll("\u2212", "-")
    .replace(/\s{1,2}\u2063|\u2061(?=\()/g, "")
    .replace(/[\s\u2061]+/g, " ");
}
