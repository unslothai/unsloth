// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Must match tool_tasks.handoff_text.
const HANDOFF_RE =
  /(?:^|\n)\[(?:Still running after [^\n\]]+? so it moved to the background as task|Started in the background as task|In the background as task) (bg-[a-z0-9]{8})\b[^\n]*Do not start it again\.\n- See its progress: background_task[\s\S]*\]\s*$/;

const HANDOFF_START_RE = /(?:^|\n)\[(?:Still running after|Started in the background as task|In the background as task) /g;

// Last match: printed output can quote an earlier notice.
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

export function backgroundTaskLabel(text: string): string | null {
  return matchHandoff(text)?.label ?? null;
}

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
