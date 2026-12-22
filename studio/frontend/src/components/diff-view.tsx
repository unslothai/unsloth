// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { FenceLine } from "@/components/assistant-ui/code-fence-defer";
import { requestFullHighlight } from "@/components/assistant-ui/use-reasoning-highlight";
import { CodeSourceView } from "@/components/code-source-view";
import { attachmentTextLanguage } from "@/features/chat/attachment-content";
import { useT } from "@/i18n";
import {
  ChevronDownStandardIcon,
  ChevronUpStandardIcon,
} from "@/lib/chevron-icons";
import {
  type DiffRow,
  diffRows,
  sideBySide,
  sourceLines,
  withoutWhitespaceChanges,
} from "@/lib/diff-rows";
import { cn } from "@/lib/utils";
import { type WordRange, markedPieces, wordRanges } from "@/lib/word-diff";
import { UnfoldMoreIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import type { HighlightResult } from "@streamdown/code";
import { type ReactNode, useEffect, useMemo, useState } from "react";

const MAX_ROWS = 5_000;
const MAX_REVEALED = 2_000;
const MAX_INDENT = 24;

type Tokens = HighlightResult["tokens"];
type Line = Exclude<DiffRow, { kind: "hunk" | "note" }>;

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

const side = (rows: readonly DiffRow[], left: "add" | "remove") =>
  rows
    .map((row) => (row.kind === "same" || row.kind === left ? row.text : ""))
    .join("\n");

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
              piece.marked && "rounded-[4px] box-decoration-clone",
              piece.marked &&
                (kind === "add" ? "diff-words-add" : "diff-words-remove"),
            )}
          >
            {words}
          </span>
        );
      })}
    </>
  );
}

function hanging(text: string) {
  const spaces = /^[ \t]*/.exec(text)?.[0].replace(/\t/g, "    ").length ?? 0;
  const indent = `${Math.min(spaces, MAX_INDENT)}ch`;
  return { paddingInlineStart: indent, textIndent: `-${indent}` };
}

function Gap({
  icon,
  count,
  context,
  onOpen,
}: {
  icon: IconSvgElement;
  count: number;
  context?: string;
  onOpen?: () => void;
}) {
  const t = useT();
  const Row = onOpen ? "button" : "div";
  return (
    <div className="flex h-8 select-none items-center text-muted-foreground">
      <Row
        {...(onOpen ? { type: "button", onClick: onOpen } : {})}
        data-diff-gap={count}
        className={cn(
          "sticky start-0 flex h-7 min-w-0 max-w-full items-center gap-2 ps-3 pe-3",
          onOpen &&
            "cursor-pointer rounded-full transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring",
        )}
      >
        {onOpen ? (
          <HugeiconsIcon
            icon={icon}
            strokeWidth={1.75}
            className="size-4 shrink-0"
          />
        ) : null}
        <span className="shrink-0 font-sans">
          {count === 1
            ? t("chatExtras.edits.unmodifiedOne")
            : t("chatExtras.edits.unmodified", { count })}
        </span>
        {context ? <span className="ms-1 truncate">{context}</span> : null}
      </Row>
    </div>
  );
}

export function DiffView({
  diff,
  name,
  source,
  onSource,
  wrap: wraps = false,
  split = false,
  hideWhitespace = false,
  maxRows,
  onMore,
  className,
}: {
  diff: string;
  name: string;
  source?: string;
  onSource?: () => void;
  wrap?: boolean;
  split?: boolean;
  hideWhitespace?: boolean;
  maxRows?: number;
  onMore?: () => void;
  className?: string;
}) {
  const t = useT();
  const wrap = wraps || split;
  const all = useMemo(() => {
    const parsed = diffRows(diff);
    return hideWhitespace ? withoutWhitespaceChanges(parsed) : parsed;
  }, [diff, hideWhitespace]);
  const rows = useMemo(
    () => (maxRows ? all.slice(0, maxRows) : all),
    [all, maxRows],
  );
  const left = all
    .slice(rows.length)
    .filter((row) => row.kind !== "hunk").length;
  const huge = rows.length > MAX_ROWS;
  const language = huge ? null : attachmentTextLanguage(name, null);
  const lines = useMemo(() => sourceLines(all, source), [all, source]);
  const whole = lines && lines.length <= MAX_ROWS ? lines : null;
  const before = useMemo(() => side(rows, "remove"), [rows]);
  const after = useMemo(
    () => (whole ? whole.join("\n") : side(rows, "add")),
    [rows, whole],
  );
  const oldTokens = useLineTokens(before, language);
  const newTokens = useLineTokens(after, language);
  const words = useMemo(() => wordRanges(rows), [rows]);
  const [opened, setOpened] = useState<{ diff: string; at: number[] }>({
    diff,
    at: [],
  });
  const open = opened.diff === diff ? opened.at : [];
  const digits = useMemo(() => {
    let most = 0;
    for (const row of rows) {
      if (row.kind === "hunk" || row.kind === "note") continue;
      most = Math.max(most, row.before ?? 0, row.after ?? 0);
    }
    return most ? String(Math.max(most, lines?.length ?? 0)).length : 0;
  }, [rows, lines]);
  if (huge || rows.length === 0)
    return (
      <CodeSourceView
        code={diff}
        language="diff"
        className={cn("h-auto overflow-visible px-4 py-3", className)}
      />
    );
  if (
    hideWhitespace &&
    all.every((row) => row.kind !== "add" && row.kind !== "remove")
  )
    return (
      <p className="px-3 py-3 text-xs text-muted-foreground">
        {t("chatExtras.edits.onlyWhitespace")}
      </p>
    );
  const gutter = { width: `${digits + 1}ch` };

  const line = (
    key: string,
    row: Line,
    tokens: Tokens[number] | undefined,
    ranges?: readonly WordRange[],
    shown = row.kind === "remove" ? 0 : 1,
  ) => (
    <div key={key} data-diff-row={row.kind} className="flex min-w-0">
      <span
        aria-hidden={true}
        className="diff-edge w-[calc(5px*var(--ui-space-scale,1))] shrink-0 select-none"
      />
      {digits
        ? [row.before, row.after].map((number, column) => (
            <span
              // biome-ignore lint/suspicious/noArrayIndexKey: the old and new columns
              key={column}
              aria-hidden={true}
              // Both stay in the page: annotations read a row's numbers from it.
              hidden={column !== shown}
              className="shrink-0 select-none text-end tabular-nums text-muted-foreground"
              style={gutter}
            >
              {number}
            </span>
          ))
        : null}
      <code
        style={wrap ? hanging(row.text) : undefined}
        className={cn(
          "ms-[2ch] me-3 min-w-0 flex-1",
          wrap
            ? "whitespace-pre-wrap [overflow-wrap:anywhere]"
            : "whitespace-pre",
        )}
      >
        <LineText
          text={row.text}
          tokens={tokens}
          ranges={ranges}
          kind={row.kind}
        />
      </code>
    </div>
  );
  const pair = (key: string, left: ReactNode, right: ReactNode) => (
    <div key={key} className="grid grid-cols-2">
      {left ?? <div className="bg-wash-5" />}
      <div className="flex min-w-0 flex-col border-s border-border/60 *:flex-1">
        {right ?? <div className="bg-wash-5" />}
      </div>
    </div>
  );
  const same = (key: string, row: Line, tokens: Tokens[number] | undefined) =>
    split
      ? pair(
          key,
          line("old", row, tokens, undefined, 0),
          line("new", row, tokens, undefined, 1),
        )
      : line(key, row, tokens);
  const gap = (
    at: number,
    count: number,
    icon: IconSvgElement,
    context: string | undefined,
    firstBefore: number,
    firstAfter: number,
  ) => {
    if (lines && open.includes(at))
      return lines
        .slice(firstAfter - 1, firstAfter - 1 + count)
        .map((text, step) =>
          same(
            `${at}:${step}`,
            {
              kind: "same",
              text,
              before: firstBefore + step,
              after: firstAfter + step,
            },
            whole ? newTokens?.[firstAfter - 1 + step] : undefined,
          ),
        );
    return (
      <Gap
        key={at}
        icon={icon}
        count={count}
        context={context}
        onOpen={
          (lines || (onSource && source === undefined)) && count <= MAX_REVEALED
            ? () => {
                setOpened({ diff, at: [...open, at] });
                if (!lines) onSource?.();
              }
            : undefined
        }
      />
    );
  };
  let [nextBefore, nextAfter] = [1, 1];
  for (const row of rows) {
    if (row.kind === "note") continue;
    const step = row.kind === "hunk" ? 0 : 1;
    if (row.before !== null) nextBefore = row.before + step;
    if (row.after !== null) nextAfter = row.after + step;
  }
  const tokensOf = (index: number, row: Line) =>
    whole && row.kind !== "remove"
      ? newTokens?.[(row.after ?? 1) - 1]
      : (row.kind === "remove" ? oldTokens : newTokens)?.[index];
  const rowAt = (index: number) => {
    const row = rows[index];
    if (!row) return null;
    if (row.kind === "hunk") {
      if (EVERY_MATCH.test(row.text) || (row.skipped === null && index > 0))
        return (
          <div
            // biome-ignore lint/suspicious/noArrayIndexKey: a diff's rows never reorder
            key={index}
            className="select-none px-3 py-1.5 font-sans text-muted-foreground"
          >
            {EVERY_MATCH.test(row.text)
              ? t("chatExtras.edits.everywhere")
              : "⋯"}
          </div>
        );
      if (!row.skipped) return null;
      return gap(
        index,
        row.skipped,
        index === 0 ? ChevronUpStandardIcon : UnfoldMoreIcon,
        row.context,
        (row.before ?? 1) - row.skipped,
        (row.after ?? 1) - row.skipped,
      );
    }
    if (row.kind === "note")
      return (
        <div
          // biome-ignore lint/suspicious/noArrayIndexKey: a diff's rows never reorder
          key={index}
          className="select-none px-3 py-1 font-sans text-muted-foreground"
        >
          {row.text}
        </div>
      );
    const tokens = tokensOf(index, row);
    return row.kind === "same"
      ? same(`${index}`, row, tokens)
      : line(`${index}`, row, tokens, words.get(index));
  };
  // A closing note marks the file's last line, or where a diff was cut off: nothing below is unmodified.
  const ends = rows.at(-1)?.kind === "note";
  const tail =
    lines && rows === all && !ends ? lines.length - nextAfter + 1 : 0;
  return (
    <div
      dir="ltr"
      data-diff-view=""
      className={cn(
        "py-1.5 font-mono text-xs leading-[1.55] select-text [tab-size:4]",
        !wrap && "min-w-max",
        className,
      )}
    >
      {split
        ? sideBySide(rows).map(({ left, right, full }, index) =>
            full === undefined && left !== right
              ? pair(
                  `pair:${index}`,
                  left === null ? null : rowAt(left),
                  right === null ? null : rowAt(right),
                )
              : rowAt(full ?? left ?? 0),
          )
        : rows.map((_, index) => rowAt(index))}
      {tail > 0
        ? gap(
            -1,
            tail,
            ChevronDownStandardIcon,
            undefined,
            nextBefore,
            nextAfter,
          )
        : null}
      {left > 0 && onMore ? (
        <button
          type="button"
          onClick={onMore}
          className="sticky start-1.5 m-1.5 cursor-pointer rounded-full px-2.5 py-1 font-sans text-xs text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
        >
          {t("chatExtras.edits.more", { count: left })}
        </button>
      ) : null}
    </div>
  );
}
