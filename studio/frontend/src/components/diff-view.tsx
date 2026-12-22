// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { FenceLine } from "@/components/assistant-ui/code-fence-defer";
import { requestFullHighlight } from "@/components/assistant-ui/use-reasoning-highlight";
import { CodeSourceView } from "@/components/code-source-view";
import { attachmentTextLanguage } from "@/features/chat/attachment-content";
import { useT } from "@/i18n";
import { type DiffRow, diffRows } from "@/lib/diff-rows";
import { cn } from "@/lib/utils";
import { type WordRange, markedPieces, wordRanges } from "@/lib/word-diff";
import type { HighlightResult } from "@streamdown/code";
import { useEffect, useMemo, useState } from "react";

const MAX_ROWS = 5_000;

type Tokens = HighlightResult["tokens"];

function useLineTokens(source: string, language: string | null): Tokens | null {
  const [done, setDone] = useState<{ source: string; tokens: Tokens } | null>(
    null,
  );
  useEffect(() => {
    if (!language || !source.trim()) return;
    return (
      requestFullHighlight(source, language, (result) => {
        if (result) setDone({ source, tokens: result.tokens });
      }) ?? undefined
    );
  }, [source, language]);
  return done?.source === source ? done.tokens : null;
}

// Line for line with the rows, so a row's index finds its tokens.
const side = (rows: readonly DiffRow[], left: "add" | "remove") =>
  rows
    .map((row) => (row.kind === "same" || row.kind === left ? row.text : ""))
    .join("\n");

// Set by unifiedDiff in features/chat/lib/chat-edits.ts for a replace_all edit.
const EVERY_MATCH = /, every match$/;

function LineText({
  text,
  tokens,
  ranges,
  kind,
}: {
  text: string;
  tokens: Tokens[number] | undefined;
  ranges: readonly WordRange[] | undefined;
  kind: DiffRow["kind"];
}) {
  const line = tokens?.length ? tokens : null;
  if (!ranges?.length)
    return line ? (
      <FenceLine line={line} windowed={true} inline={true} />
    ) : (
      <>{text || " "}</>
    );
  // Uncoloured until the highlighter answers, but marked from the start.
  const pieces = markedPieces(
    line ?? ([{ content: text, offset: 0 }] as Tokens[number]),
    ranges,
  );
  return (
    <>
      {pieces.map((piece, index) => {
        const words = line ? (
          <FenceLine line={piece.tokens} windowed={true} inline={true} />
        ) : (
          piece.tokens.map((token) => token.content).join("")
        );
        return (
          <span
            // biome-ignore lint/suspicious/noArrayIndexKey: a line's pieces never reorder
            key={index}
            data-changed-words={piece.marked ? "" : undefined}
            className={cn(
              piece.marked && "rounded-[3px]",
              piece.marked &&
                (kind === "add" ? "bg-emerald-500/25" : "bg-red-500/25"),
            )}
          >
            {words}
          </span>
        );
      })}
    </>
  );
}

/** One file's changes as rows: line numbers where the diff knows them, in the file's own colours. */
export function DiffView({
  diff,
  name,
  wrap = false,
  maxRows,
  className,
}: {
  diff: string;
  name: string;
  wrap?: boolean;
  maxRows?: number;
  className?: string;
}) {
  const t = useT();
  const all = useMemo(() => diffRows(diff), [diff]);
  const rows = useMemo(
    () => (maxRows ? all.slice(0, maxRows) : all),
    [all, maxRows],
  );
  const huge = rows.length > MAX_ROWS;
  const language = huge ? null : attachmentTextLanguage(name, null);
  const before = useMemo(() => side(rows, "remove"), [rows]);
  const after = useMemo(() => side(rows, "add"), [rows]);
  const oldTokens = useLineTokens(before, language);
  const newTokens = useLineTokens(after, language);
  const words = useMemo(() => wordRanges(rows), [rows]);
  const digits = useMemo(() => {
    let most = 0;
    for (const row of rows) {
      if (row.kind === "hunk" || row.kind === "note") continue;
      most = Math.max(most, row.before ?? 0, row.after ?? 0);
    }
    return most ? String(most).length : 0;
  }, [rows]);
  // No hunk to lay out (an unusual receipt), or too long to draw row by row.
  if (huge || rows.length === 0)
    return (
      <CodeSourceView
        code={diff}
        language="diff"
        className={cn("h-auto overflow-visible px-4 py-3", className)}
      />
    );
  const gutter = { width: `${digits + 2}ch` };
  return (
    <div
      dir="ltr"
      data-diff-view=""
      className={cn(
        "py-1.5 font-mono text-xs leading-5 select-text",
        !wrap && "min-w-max",
        className,
      )}
    >
      {rows.map((row, index) => {
        if (row.kind === "hunk" || row.kind === "note") {
          const every = row.kind === "hunk" && EVERY_MATCH.test(row.text);
          // The first change needs no divider, unless it stands for several places.
          if (row.kind === "hunk" && index === 0 && !every) return null;
          let label = row.kind === "note" ? row.text : "⋯";
          if (every) label = t("chatExtras.edits.everywhere");
          return (
            <div
              // biome-ignore lint/suspicious/noArrayIndexKey: a diff's rows never reorder
              key={index}
              className="select-none px-3 text-ui-11 leading-5 text-foreground/70"
            >
              {label}
            </div>
          );
        }
        const tokens = (row.kind === "remove" ? oldTokens : newTokens)?.[index];
        return (
          <div
            // biome-ignore lint/suspicious/noArrayIndexKey: a diff's rows never reorder
            key={index}
            data-diff-row={row.kind}
            className={cn(
              "flex",
              row.kind === "add" && "bg-emerald-500/10",
              row.kind === "remove" && "bg-red-500/10",
            )}
          >
            {digits ? (
              <span
                aria-hidden={true}
                className="shrink-0 select-none ps-1 text-end tabular-nums text-foreground/70"
                style={gutter}
              >
                {row.after ?? row.before}
              </span>
            ) : null}
            <span
              className={cn(
                "w-5 shrink-0 select-none text-center",
                row.kind === "add"
                  ? "text-emerald-700 dark:text-emerald-400"
                  : "text-red-700 dark:text-red-400",
                !digits && "ms-1.5",
              )}
            >
              {row.kind === "add" ? "+" : row.kind === "remove" ? "−" : ""}
            </span>
            <code
              className={cn(
                "min-w-0 flex-1 pe-3",
                wrap
                  ? "whitespace-pre-wrap [overflow-wrap:anywhere]"
                  : "whitespace-pre",
              )}
            >
              <LineText
                text={row.text}
                tokens={tokens}
                ranges={words.get(index)}
                kind={row.kind}
              />
            </code>
          </div>
        );
      })}
    </div>
  );
}
