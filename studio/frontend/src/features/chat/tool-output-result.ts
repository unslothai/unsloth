// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { stringifyToolResult, stripAnsi } from "../../lib/strip-ansi";

const TRUNCATION_FOOTER_MARKER = "\n\n... (truncated";

// Backend _truncate's middle cut.
const OMITTED_GAP = "\n... [output omitted] ...\n";
// Numbered copies of omitted lines stand in that gap, for the model.
const OMITTED_MATCHES = "Lines of it about the request:\n";

const TIMEOUT_STATUS_TAIL = /\nExecution timed out after \d+ seconds\.$/;

// Backend indents these only in result.
const SENTINEL_LINE = /^(__TABLE__:|__FOLDER__:|__FILES__:|__IMAGES__:|__RAG_SOURCES__:)/gm;

function defuseSentinels(text: string): string {
  return text.replace(SENTINEL_LINE, " $1");
}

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
  const [, exit = "", shown = core] = core.match(
    /^((?:Exit code -?\d+|The [a-z ]+ \(exit code 1\)):\n(?:(?:\[The program was killed|Stopped: this call )[^\n]*\n)*)([\s\S]*)$/,
  ) ?? [];
  const covers = (text: string): boolean => {
    const [start, ...rest] = text.split(OMITTED_GAP);
    return (
      full.startsWith(start) &&
      rest.every((part) => part.startsWith(OMITTED_MATCHES) || full.includes(part))
    );
  };
  const hint = marker === -1 ? "" : (result.slice(marker).match(/\nHint:[\s\S]*$/)?.[0] ?? "");
  if (exit && covers(shown)) {
    return `${exit}${full}${hint}`;
  }
  if (covers(core)) {
    return `${full}${hint}`;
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
  // Strip separately, or an open escape eats the rest.
  const status = result.match(TIMEOUT_STATUS_TAIL)?.[0] ?? "";
  const body = status ? result.slice(0, result.length - status.length) : result;
  const footer = body.lastIndexOf(TRUNCATION_FOOTER_MARKER);
  const cut = footer === -1 ? body.length : footer;
  return preferFullToolOutput(
    stripAnsi(full),
    stripAnsi(body.slice(0, cut)) + stripAnsi(body.slice(cut)) + status,
  );
}
