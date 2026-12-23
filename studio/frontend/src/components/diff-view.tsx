// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  FenceTokenChunk,
  lineForeground,
} from "@/components/assistant-ui/code-fence-defer";
import { fenceLineForeground } from "@/components/assistant-ui/code-fence-foreground";
import { requestFullHighlight } from "@/components/assistant-ui/use-reasoning-highlight";
import { CodeSourceView } from "@/components/code-source-view";
import { attachmentTextLanguage } from "@/features/chat/attachment-content";
import { type WatchNear, watchNear } from "@/hooks/watch-near";
import { useT } from "@/i18n";
import {
  ChevronDownStandardIcon,
  ChevronUpStandardIcon,
} from "@/lib/chevron-icons";
import {
  type DiffCell,
  type DiffChunk,
  type DiffEntry,
  diffChunks,
  indentOf,
  widestLines,
} from "@/lib/diff-chunks";
import {
  type DiffRow,
  diffRows,
  sourceLines,
  withoutWhitespaceChanges,
} from "@/lib/diff-rows";
import { cn } from "@/lib/utils";
import { markedPieces, wordRanges } from "@/lib/word-diff";
import { UnfoldMoreIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { HighlightResult } from "@streamdown/code";
import {
  type CSSProperties,
  memo,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";

const MAX_ROWS = 5_000;
const MAX_REVEALED = 2_000;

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

const side = (rows: readonly DiffRow[], left: "add" | "remove") =>
  rows
    .map((row) => (row.kind === "same" || row.kind === left ? row.text : ""))
    .join("\n");

type Colours = {
  before: Tokens | null;
  after: Tokens | null;
  whole: boolean;
  words: ReturnType<typeof wordRanges>;
};

const Rows = memo(function Rows({
  entries,
  digits,
  wrap,
  colours,
  onOpen,
}: {
  entries: readonly DiffEntry[];
  digits: number;
  wrap: boolean;
  colours: Colours | null;
  onOpen: ((at: number) => void) | null;
}) {
  const t = useT();
  // No-break spaces, so a long word wraps as if the number were in a column of its own.
  const number = (value: number | null) =>
    digits
      ? `${`${value ?? ""}`.padStart(digits + 1, "\u00a0")}\u00a0\u00a0`
      : undefined;
  const line = ({ row, index }: DiffCell, key: string | number) => {
    const removed = row.kind === "remove";
    const at =
      colours?.whole && !removed ? (row.after ?? 1) - 1 : (index ?? -1);
    const tokens = (removed ? colours?.before : colours?.after)?.[at];
    const ranges = index === null ? undefined : colours?.words(index);
    const coloured = Boolean(tokens?.length);
    const pieces =
      coloured || ranges?.length
        ? markedPieces(
            coloured
              ? (tokens as Tokens[number])
              : ([{ content: row.text, offset: 0 }] as Tokens[number]),
            ranges ?? [],
          )
        : [];
    const foreground = fenceLineForeground(
      pieces.flatMap((piece) => piece.tokens),
    );
    const own = lineForeground(foreground);
    let start = 0;
    return (
      <div
        key={key}
        data-diff-row={row.kind}
        data-before={number(row.before)}
        data-after={number(row.after)}
        className={own.className}
        style={
          wrap
            ? ({
                ...own.style,
                "--diff-indent": `${indentOf(row.text)}ch`,
              } as CSSProperties)
            : own.style
        }
      >
        {pieces.length
          ? pieces.map((piece) => {
              const from = start;
              start += piece.tokens.length;
              const words = coloured ? (
                <FenceTokenChunk
                  key={from}
                  tokens={piece.tokens}
                  foreground={foreground}
                  start={from}
                />
              ) : (
                piece.tokens.map((token) => token.content).join("")
              );
              return piece.marked ? (
                <span
                  key={from}
                  data-changed-words=""
                  className={cn(
                    "rounded-[4px] box-decoration-clone",
                    removed ? "diff-words-remove" : "diff-words-add",
                  )}
                >
                  {words}
                </span>
              ) : (
                words
              );
            })
          : row.text || " "}
      </div>
    );
  };
  return entries.map((entry) => {
    if (entry.kind === "gap")
      return (
        <Gap
          key={entry.key}
          at={entry.at}
          count={entry.count}
          context={entry.context}
          onOpen={onOpen && entry.count <= MAX_REVEALED ? onOpen : null}
        />
      );
    if (entry.kind !== "line")
      return (
        <div
          key={entry.key}
          className={cn(
            "select-none px-3 font-sans text-muted-foreground",
            entry.kind === "jump" ? "py-1.5" : "py-1",
          )}
        >
          {entry.kind === "note"
            ? entry.text
            : entry.everywhere
              ? t("chatExtras.edits.everywhere")
              : "⋯"}
        </div>
      );
    const [cell, right] = entry.cells;
    if (right === undefined) return cell && line(cell, entry.key);
    return (
      <div key={entry.key} className="diff-pair">
        {cell ? line(cell, "old") : <div className="bg-wash-5" />}
        {right ? line(right, "new") : <div className="bg-wash-5" />}
      </div>
    );
  });
});

function Chunk({
  watch,
  chunk,
  colours,
  ...rows
}: {
  watch: WatchNear;
  chunk: DiffChunk;
  digits: number;
  wrap: boolean;
  colours: Colours;
  onOpen: ((at: number) => void) | null;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [near, setNear] = useState(false);
  useLayoutEffect(
    () => (ref.current ? watch(ref.current, setNear) : undefined),
    [watch],
  );
  return (
    <div
      ref={ref}
      data-diff-chunk=""
      style={
        {
          "--diff-lines": chunk.lines,
          "--diff-spacing": chunk.spacing,
        } as CSSProperties
      }
    >
      <Rows {...rows} entries={chunk.entries} colours={near ? colours : null} />
    </div>
  );
}

function Gap({
  at,
  count,
  context,
  onOpen,
}: {
  at: number;
  count: number;
  context?: string;
  onOpen: ((at: number) => void) | null;
}) {
  const t = useT();
  const Row = onOpen ? "button" : "div";
  return (
    <div className="flex h-8 select-none items-center text-muted-foreground">
      <Row
        {...(onOpen ? { type: "button", onClick: () => onOpen(at) } : {})}
        data-diff-gap={count}
        className={cn(
          "sticky start-0 flex h-7 min-w-0 max-w-full items-center gap-2 ps-3 pe-3",
          onOpen &&
            "cursor-pointer rounded-full transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring",
        )}
      >
        {onOpen ? (
          <HugeiconsIcon
            icon={
              at === 0
                ? ChevronUpStandardIcon
                : at < 0
                  ? ChevronDownStandardIcon
                  : UnfoldMoreIcon
            }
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
  const before = useMemo(
    () =>
      rows.some((row) => row.kind === "remove") ? side(rows, "remove") : "",
    [rows],
  );
  const after = useMemo(
    () => (whole ? whole.join("\n") : side(rows, "add")),
    [rows, whole],
  );
  const oldTokens = useLineTokens(before, language);
  const newTokens = useLineTokens(after, language);
  const colours = useMemo(
    () => ({
      before: oldTokens,
      after: newTokens,
      whole: whole !== null,
      words: wordRanges(rows),
    }),
    [oldTokens, newTokens, whole, rows],
  );
  const [watch] = useState(watchNear);
  const [opened, setOpened] = useState<{ diff: string; at: number[] }>({
    diff,
    at: [],
  });
  const latest = useRef({ lines, onSource });
  useEffect(() => {
    latest.current = { lines, onSource };
  });
  const onOpen = useCallback(
    (at: number) => {
      setOpened((last) => {
        const before = last.diff === diff ? last.at : [];
        return before.includes(at) ? last : { diff, at: [...before, at] };
      });
      if (!latest.current.lines) latest.current.onSource?.();
    },
    [diff],
  );
  const digits = useMemo(() => {
    let most = 0;
    for (const row of rows) {
      if (row.kind === "hunk" || row.kind === "note") continue;
      most = Math.max(most, row.before ?? 0, row.after ?? 0);
    }
    return most ? String(Math.max(most, lines?.length ?? 0)).length : 0;
  }, [rows, lines]);
  const cut = rows !== all;
  const chunks = useMemo(
    () =>
      huge
        ? []
        : diffChunks(
            rows,
            split,
            lines,
            opened.diff === diff ? opened.at : [],
            cut,
          ),
    [huge, rows, split, lines, opened, diff, cut],
  );
  const widest = useMemo(
    () => (wrap ? "" : widestLines(chunks)),
    [wrap, chunks],
  );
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
  return (
    <div
      dir="ltr"
      data-diff-view=""
      data-wrap={wrap ? "" : undefined}
      style={
        { "--diff-number": `${digits ? digits + 3 : 2}ch` } as CSSProperties
      }
      className={cn(
        "py-1.5 font-mono text-xs leading-[1.55] select-text [tab-size:4]",
        !wrap && "min-w-max",
        className,
      )}
    >
      {widest ? (
        <div aria-hidden={true} className="diff-widest" data-text={widest} />
      ) : null}
      {chunks.map((chunk) => (
        <Chunk
          key={chunk.key}
          watch={watch}
          chunk={chunk}
          digits={digits}
          wrap={wrap}
          colours={colours}
          onOpen={lines || (onSource && source === undefined) ? onOpen : null}
        />
      ))}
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
