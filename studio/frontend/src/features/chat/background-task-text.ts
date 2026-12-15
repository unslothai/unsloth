// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Text helpers for background python/terminal calls; no imports, so tests load them directly.

// The status block the backend appends when a call moves to the background (tool_tasks.handoff_text).
const HANDOFF_RE =
  /(?:^|\n)\[(?:Still running after [^\n\]]+? so it moved to the background as task|Started in the background as task|In the background as task) (bg-[a-z0-9]{8})\b[^\n]*Do not start it again\.\n- See its progress: background_task[\s\S]*\]\s*$/;

const HANDOFF_START_RE = /(?:^|\n)\[(?:Still running after|Started in the background as task|In the background as task) /g;

// From the last opening: printed output can quote an earlier notice, the backend's block comes last.
function matchHandoff(text: string): { label: string; index: number } | null {
  let last = -1;
  for (const start of text.matchAll(HANDOFF_START_RE)) {
    last = start.index ?? last;
  }
  if (last < 0) {
    return null;
  }
  const match = text.slice(last).match(HANDOFF_RE);
  return match ? { label: match[1], index: last + (match.index ?? 0) } : null;
}

/** The task label when this python/terminal result is a background handoff, else null. */
export function backgroundTaskLabel(text: string): string | null {
  return matchHandoff(text)?.label ?? null;
}

/** The output the call printed before the handoff, without the model-facing instructions. */
export function backgroundHandoffOutput(text: string): string {
  const match = matchHandoff(text);
  const body = match ? text.slice(0, match.index) : text;
  return body.replace(/^Output so far(?: \(last \d+ of \d+ lines\))?:\n/, "").replace(
    /^No output yet\.$/,
    "",
  );
}

export function formatTaskDuration(seconds: number): string {
  const total = Math.max(0, Math.round(seconds));
  if (total < 60) {
    return `${total}s`;
  }
  const minutes = Math.floor(total / 60);
  if (minutes < 60) {
    return `${minutes} min`;
  }
  const hours = Math.floor(minutes / 60);
  const rest = minutes % 60;
  return rest ? `${hours} h ${rest} min` : `${hours} h`;
}

/** For prose: "45 seconds", "12 minutes", "2 hours 5 minutes". */
export function formatTaskDurationLong(seconds: number): string {
  const total = Math.max(0, Math.round(seconds));
  const plural = (n: number, unit: string) => `${n} ${unit}${n === 1 ? "" : "s"}`;
  if (total < 60) {
    return plural(total, "second");
  }
  const minutes = Math.floor(total / 60);
  if (minutes < 60) {
    return plural(minutes, "minute");
  }
  const hours = Math.floor(minutes / 60);
  const rest = minutes % 60;
  return rest ? `${plural(hours, "hour")} ${plural(rest, "minute")}` : plural(hours, "hour");
}
