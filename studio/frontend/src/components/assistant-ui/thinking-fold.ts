// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// With folding on, only non-blank answer text ends a Thinking block's span.

interface PartLike {
  readonly type: string;
  readonly text?: unknown;
}

export function reasoningRoundKey(messageId: string, endIndex: number): string {
  return `${messageId}:${endIndex}`;
}

export function isBlankTextPart(part: PartLike | undefined): boolean {
  return (
    part?.type === "text" &&
    typeof part.text === "string" &&
    part.text.trim() === ""
  );
}

function belongsToRun(part: PartLike | undefined): boolean {
  const type = part?.type;
  return type === "reasoning" || type === "tool-call" || isBlankTextPart(part);
}

/** Null on answer text. */
export function foldRun(
  parts: readonly PartLike[],
  index: number,
): { start: number; end: number } | null {
  if (index < 0 || index >= parts.length || !belongsToRun(parts[index])) {
    return null;
  }
  let start = index;
  while (start > 0 && belongsToRun(parts[start - 1])) start -= 1;
  let end = index + 1;
  while (end < parts.length && belongsToRun(parts[end])) end += 1;
  return { start, end };
}

export function leadReasoningEnd(
  parts: readonly PartLike[],
  index: number,
): number | null {
  const run = foldRun(parts, index);
  if (run === null) return null;
  let end: number | null = null;
  for (let i = run.start; i < run.end; i += 1) {
    if (parts[i]?.type === "reasoning") {
      end = i;
      continue;
    }
    if (end !== null) break;
  }
  return end;
}

export function foldEnd(parts: readonly PartLike[], leadEnd: number): number {
  return foldRun(parts, leadEnd)?.end ?? leadEnd + 1;
}

export function governingReasoningEnd(
  parts: readonly PartLike[],
  startIndex: number,
): number | null {
  const lead = leadReasoningEnd(parts, startIndex);
  if (lead === null || startIndex <= lead) return null;
  return lead;
}

export function isFoldedReasoningGroup(
  parts: readonly PartLike[],
  startIndex: number,
): boolean {
  return governingReasoningEnd(parts, startIndex) !== null;
}

/** Excludes runs kept visible by tool-fold-exemptions.ts. */
export function countFoldedToolParts(
  parts: readonly PartLike[],
  leadEnd: number,
  runIsExempt: (start: number, end: number) => boolean = () => false,
): number {
  const end = foldEnd(parts, leadEnd);
  let count = 0;
  let i = leadEnd + 1;
  while (i < end) {
    if (parts[i]?.type !== "tool-call") {
      i += 1;
      continue;
    }
    let runEnd = i;
    while (runEnd + 1 < end && parts[runEnd + 1]?.type === "tool-call") {
      runEnd += 1;
    }
    if (!runIsExempt(i, runEnd)) count += runEnd - i + 1;
    i = runEnd + 1;
  }
  return count;
}

export function foldedTurnDuration(
  parts: readonly PartLike[],
  leadEnd: number,
  resolve: (
    parts: readonly PartLike[],
    startIndex: number,
  ) => number | undefined,
): number | undefined {
  const run = foldRun(parts, leadEnd);
  if (run === null) return undefined;
  let total: number | undefined;
  let previousWasReasoning = false;
  for (let i = run.start; i < run.end; i += 1) {
    const isReasoning = parts[i]?.type === "reasoning";
    if (isReasoning && !previousWasReasoning) {
      const duration = resolve(parts, i);
      if (duration !== undefined) total = (total ?? 0) + duration;
    }
    previousWasReasoning = isReasoning;
  }
  return total;
}

export function endsFoldedSpan(
  parts: readonly PartLike[],
  endIndex: number,
): boolean {
  const run = foldRun(parts, endIndex);
  if (run === null || run.end >= parts.length) return false;
  if (isBlankTextPart(parts[endIndex])) return false;
  if (leadReasoningEnd(parts, endIndex) === null) return false;
  let last = run.end - 1;
  while (last > endIndex && isBlankTextPart(parts[last])) last -= 1;
  return last === endIndex;
}

export function foldedToolSummary(count: number): string | null {
  if (count <= 0) return null;
  return `${count} tool ${count === 1 ? "call" : "calls"}`;
}
