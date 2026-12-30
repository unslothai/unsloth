// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import { memo } from "react";
import type { TablePreview } from "./sandbox-files";

const CELL = "border-b border-border/60 px-2 py-1 whitespace-pre";

export const ToolTable = memo(({ table, onShowText }: { table: TablePreview; onShowText: () => void }) => {
  const { shape, index, columns, dtypes, rows } = table;
  const side = (at: number) =>
    /^(u?int|float|complex|decimal)/i.test(dtypes[at - index.length] ?? "") ? "text-right" : "text-left";
  const cut = rows.length < shape[0] || columns.length < shape[1];
  return (
    <div className="mt-1">
      <div className="max-h-60 overflow-auto" tabIndex={0}>
        <table className="border-separate border-spacing-0 font-mono text-xs">
          <thead>
            <tr>
              {[...index, ...columns].map((name, at) => (
                <th
                  key={at}
                  scope="col"
                  title={dtypes[at - index.length]}
                  className={cn(CELL, "sticky top-0 bg-background font-medium", side(at))}
                >
                  {name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, line) => (
              <tr key={line}>
                {row.map((cell, at) =>
                  at < index.length ? (
                    <th key={at} scope="row" className={cn(CELL, "text-left font-medium")}>
                      {cell}
                    </th>
                  ) : (
                    <td key={at} className={cn(CELL, "tabular-nums", side(at))}>
                      {cell}
                    </td>
                  ),
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-1 text-xs text-muted-foreground">
        {cut
          ? `Showing ${rows.length.toLocaleString()} of ${shape[0].toLocaleString()} rows, ${columns.length} of ${shape[1].toLocaleString()} columns`
          : `${shape[0].toLocaleString()} rows × ${shape[1].toLocaleString()} columns`}
        <button
          type="button"
          onClick={onShowText}
          className="ml-2 rounded-full px-1.5 py-0.5 transition-colors hover:bg-muted hover:text-foreground"
        >
          Show text
        </button>
      </p>
    </div>
  );
});
ToolTable.displayName = "ToolTable";
