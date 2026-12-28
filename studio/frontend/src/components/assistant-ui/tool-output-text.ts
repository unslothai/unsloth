// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createElement, memo, type ReactNode } from "react";

const COLUMN_BORDER = /[|─-╿]/;

/** The lines of a table stay whole and the box scrolls sideways; all other text wraps. */
export const ToolOutputText = memo(({ text }: { text: string }) => {
  const lines = text.split("\n");
  const widths = lines.map((line) => [...line].length);
  const gaps = lines.map(
    (line) => line.trimStart().includes("  ") || COLUMN_BORDER.test(line),
  );
  const inTable = (i: number) =>
    [i - 1, i + 1].some((j) => widths[j] === widths[i] && (gaps[i] || gaps[j]));

  const parts: ReactNode[] = [];
  let start = 0;
  for (let end = 1; end <= lines.length; end++) {
    const last = end === lines.length;
    if (!last && inTable(end) === inTable(start)) {
      continue;
    }
    const part = lines.slice(start, end).join("\n") + (last ? "" : "\n");
    parts.push(
      inTable(start)
        ? createElement("span", { key: start, className: "whitespace-pre" }, part)
        : part,
    );
    start = end;
  }
  return parts;
});
ToolOutputText.displayName = "ToolOutputText";
