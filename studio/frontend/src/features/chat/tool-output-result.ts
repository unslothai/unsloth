// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { stringifyToolResult, stripAnsi } from "../../lib/strip-ansi";

// Footer added by backend tools._truncate; marks where the result stops copying the stream.
const TRUNCATION_FOOTER_MARKER = "\n\n... (truncated";

// Between the start and the end that `_truncate` keeps of a failed command's output.
const OMITTED_GAP = "\n... [output omitted] ...\n";

const TIMEOUT_STATUS_TAIL = /\nExecution timed out after \d+ seconds\.$/;

// Backend `_defuse_sentinels` indents these in the result but not the stream; normalize both.
const SENTINEL_LINE = /^(__FOLDER__:|__FILES__:|__IMAGES__:|__RAG_SOURCES__:)/gm;

function defuseSentinels(text: string): string {
  return text.replace(SENTINEL_LINE, " $1");
}

/** Cancelled tools return only a status line, so an absent stream counts; no length fallback. */
export function shouldPreserveFullOutput(rawFull: string, rawResult: string): boolean {
  const full = defuseSentinels(rawFull);
  const result = defuseSentinels(rawResult);
  if (!full) {
    return false;
  }
  if (result.includes(TRUNCATION_FOOTER_MARKER)) {
    return true;
  }
  if (full.length > result.length) {
    return true;
  }
  const core = full.trim();
  return core.length > 0 && !result.includes(core);
}

export function preferFullToolOutput(rawFull: string, rawResult: string): string {
  const full = defuseSentinels(rawFull);
  const result = defuseSentinels(rawResult);
  if (!shouldPreserveFullOutput(full, result)) {
    return result;
  }
  const marker = result.indexOf(TRUNCATION_FOOTER_MARKER);
  const core = marker === -1 ? result : result.slice(0, marker);
  if (!core || full === result || full.startsWith(core)) {
    const status = result.match(TIMEOUT_STATUS_TAIL)?.[0];
    return status ? `${full.replace(/\s+$/, "")}\n\n${status.trimStart()}` : full;
  }
  // Failed runs prefix only the result with "Exit code N:" and Studio's reason, so reattach both to the stream.
  const exitMatch = core.match(
    /^(Exit code -?\d+:\n(?:(?:\[The program was killed|Stopped: this call )[^\n]*\n)*)([\s\S]*)$/,
  );
  const [start, ...rest] = exitMatch?.[2].split(OMITTED_GAP) ?? [];
  // The stream is capped, so the end of the output may be only in the result.
  if (exitMatch && full.startsWith(start) && rest.every((part) => full.includes(part))) {
    const hint = result.match(/\nHint:[\s\S]*$/)?.[0] ?? "";
    return `${exitMatch[1]}${full}${hint}`;
  }
  return `${full.replace(/\s+$/, "")}\n\n${result}`;
}

export function toolResultText(result: unknown): string {
  return typeof result === "string" ? result : stringifyToolResult(result);
}

export function preferSanitizedFullToolOutput(
  full: string,
  result: string,
): string {
  // Strip output, footer and status separately, or an open escape swallows the rest.
  const status = result.match(TIMEOUT_STATUS_TAIL)?.[0] ?? "";
  const body = status ? result.slice(0, result.length - status.length) : result;
  const footer = body.lastIndexOf(TRUNCATION_FOOTER_MARKER);
  const cut = footer === -1 ? body.length : footer;
  return preferFullToolOutput(
    stripAnsi(full),
    stripAnsi(body.slice(0, cut)) + stripAnsi(body.slice(cut)) + status,
  );
}
