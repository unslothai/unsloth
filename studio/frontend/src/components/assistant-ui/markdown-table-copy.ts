// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { formulaText } from "./formula-text.ts";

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
    br.append(lineBreak);
  }
  return copy;
}
