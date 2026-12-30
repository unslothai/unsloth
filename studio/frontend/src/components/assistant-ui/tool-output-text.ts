// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createElement, memo, type ReactNode } from "react";

function readTable(text: string) {
  if (text.length > 10_000 || !text.startsWith('{"type":"studio.table.v1",'))
    return;
  try {
    const { shape, columns, rows, index, dtypes } = JSON.parse(text);
    const strings = (v: unknown): v is string[] =>
      Array.isArray(v) && v.every((cell) => typeof cell === "string");
    if (
      typeof index !== "string" ||
      !Array.isArray(shape) ||
      shape.length !== 2 ||
      !shape.every((n) => Number.isSafeInteger(n) && n >= 0) ||
      !strings(columns) ||
      columns.length > Math.min(shape[1], 50) ||
      !strings(dtypes) ||
      dtypes.length !== columns.length ||
      !Array.isArray(rows) ||
      rows.length > Math.min(shape[0], 60) ||
      !rows.every((row) => strings(row) && row.length === columns.length + 1)
    )
      return;
    return { shape, columns, rows: rows as string[][], index, dtypes };
  } catch {
    return;
  }
}

function renderTable(table: NonNullable<ReturnType<typeof readTable>>) {
  const { columns, rows, index, shape, dtypes } = table;
  const row = (cells: string[], key: number, header = false): ReactNode =>
    createElement(
      "tr",
      { key },
      cells.map((value, i) =>
        createElement(
          header || !i ? "th" : "td",
          {
            key: i,
            className: "border px-2 py-1 text-left whitespace-pre",
            title: header && i ? dtypes[i - 1] : undefined,
          },
          value,
        ),
      ),
    );
  return createElement(
    "table",
    { className: "border-collapse text-xs" },
    createElement(
      "caption",
      { className: "text-left whitespace-nowrap" },
      "Showing " +
        rows.length +
        " of " +
        shape[0] +
        " rows, " +
        columns.length +
        " of " +
        shape[1] +
        " columns",
    ),
    createElement("thead", null, row([index, ...columns], -1, true)),
    createElement(
      "tbody",
      null,
      rows.map((cells, i) => row(cells, i)),
    ),
  );
}

const COLUMN_BORDER = /[|─-╿]/;

function lineWidth(line: string) {
  const width = /[\u{10000}-\u{10ffff}]/u.test(line) ? [...line].length : line.length;
  return line.endsWith("\r") ? width - 1 : width;
}

export const ToolOutputText = memo(({ text }: { text: string }) => {
  const table = readTable(text);
  if (table) return renderTable(table);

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
