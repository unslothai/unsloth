// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createElement, memo, type ReactNode } from "react";

const COLUMN_BORDER = /[|─-╿]/;

function lineWidth(line: string) {
  const width = /[\u{10000}-\u{10ffff}]/u.test(line) ? [...line].length : line.length;
  return line.endsWith("\r") ? width - 1 : width;
}

export const ToolOutputText = memo(({ text }: { text: string }) => {
  if (!text.includes("\n") || !(text.includes("  ") || COLUMN_BORDER.test(text))) {
    return text;
  }
  const lines = text.split("\n");
  const inTable = new Uint8Array(lines.length);
  let previousWidth = -1;
  let previousGap = false;
  for (const [i, line] of lines.entries()) {
    const width = lineWidth(line);
    const gap = line.trimStart().includes("  ") || COLUMN_BORDER.test(line);
    if (width === previousWidth && (gap || previousGap)) {
      inTable[i - 1] = inTable[i] = 1;
    }
    previousWidth = width;
    previousGap = gap;
  }

  const parts: ReactNode[] = [];
  let start = 0;
  for (let end = 1; end <= lines.length; end++) {
    const last = end === lines.length;
    if (!last && inTable[end] === inTable[start]) {
      continue;
    }
    const part = lines.slice(start, end).join("\n") + (last ? "" : "\n");
    parts.push(
      inTable[start]
        ? createElement("span", { key: start, className: "whitespace-pre" }, part)
        : part,
    );
    start = end;
  }
  return parts;
});
ToolOutputText.displayName = "ToolOutputText";
