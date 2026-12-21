// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { CLAUDE_AGENT_PROVIDER_TYPE } from "../external-providers.ts";
import type { SubagentRecord } from "../types/subagents.ts";

export const SUBAGENT_TOOL_NAME = "spawn_subagent";

export function subagentToolNames(input: {
  enabled: boolean;
  temporary: boolean;
  compare: boolean;
  providerType: string | undefined;
}): string[] {
  if (!input.enabled || input.temporary || input.compare) return [];
  // Only direct provider connections can create a child transport.
  const { providerType } = input;
  if (!providerType || providerType === CLAUDE_AGENT_PROVIDER_TYPE || providerType === "openai_codex") {
    return [];
  }
  return [SUBAGENT_TOOL_NAME];
}

export const SUBAGENT_LIST_POLL_ACTIVE_MS = 1500;
export const SUBAGENT_LIST_POLL_IDLE_MS = 10_000;
export const SUBAGENT_DETAIL_POLL_MS = 1000;
export const SUBAGENT_LIST_POLL_UNAVAILABLE_MS = 60_000;

export function isSubagentRunning(
  record: Pick<SubagentRecord, "status">,
): boolean {
  return record.status === "running";
}

export function anySubagentRunning(
  records: readonly Pick<SubagentRecord, "status">[] | undefined,
): boolean {
  return records?.some(isSubagentRunning) ?? false;
}

export function subagentListPollInterval(input: {
  anyRunning: boolean;
  threadGenerating: boolean;
}): number {
  return input.anyRunning || input.threadGenerating
    ? SUBAGENT_LIST_POLL_ACTIVE_MS
    : SUBAGENT_LIST_POLL_IDLE_MS;
}

function sameJson(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  return JSON.stringify(a ?? null) === JSON.stringify(b ?? null);
}

/** Every field a list row renders; a missing one would leave that row stale after a poll. */
export function sameSubagentSummary(
  a: SubagentRecord,
  b: SubagentRecord,
): boolean {
  return (
    a.id === b.id &&
    a.childThreadId === b.childThreadId &&
    a.sessionId === b.sessionId &&
    a.description === b.description &&
    a.model === b.model &&
    a.status === b.status &&
    a.error === b.error &&
    a.resultPreview === b.resultPreview &&
    a.toolCallCount === b.toolCallCount &&
    a.startedAt === b.startedAt &&
    a.finishedAt === b.finishedAt &&
    sameJson(a.pendingApproval, b.pendingApproval)
  );
}

export function mergeSubagentList(
  prev: readonly SubagentRecord[] | undefined,
  next: readonly SubagentRecord[],
): readonly SubagentRecord[] {
  const before = new Map((prev ?? []).map((record) => [record.id, record]));
  const merged = [...next]
    .sort((a, b) => a.startedAt - b.startedAt)
    .map((record) => {
      const old = before.get(record.id);
      return old && sameSubagentSummary(old, record) ? old : record;
    });
  if (
    prev &&
    prev.length === merged.length &&
    merged.every((record, index) => record === prev[index])
  ) {
    return prev;
  }
  return merged;
}

export function mergeSubagentDetail(
  prev: SubagentRecord | undefined,
  next: SubagentRecord,
): SubagentRecord {
  if (
    prev &&
    sameSubagentSummary(prev, next) &&
    sameJson(prev.transcript, next.transcript)
  ) {
    return prev;
  }
  return next;
}

export function shouldAutoOpenSubagentPanel(input: {
  prevCount: number | undefined;
  next: readonly Pick<SubagentRecord, "status">[];
  alreadyAutoOpened: boolean;
}): boolean {
  if (input.alreadyAutoOpened || input.next.length === 0) return false;
  if (input.prevCount === undefined) return anySubagentRunning(input.next);
  return input.prevCount === 0;
}

export function subagentElapsedMs(
  record: Pick<SubagentRecord, "startedAt" | "finishedAt" | "status">,
  now: number,
): number {
  const end =
    record.finishedAt ?? (isSubagentRunning(record) ? now : record.startedAt);
  return Math.max(0, end - record.startedAt);
}

export function formatSubagentDuration(ms: number): string {
  const totalSeconds = Math.floor(ms / 1000);
  if (totalSeconds < 60) return `${totalSeconds}s`;
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  if (minutes < 60) return `${minutes}m ${String(seconds).padStart(2, "0")}s`;
  const hours = Math.floor(minutes / 60);
  return `${hours}h ${String(minutes % 60).padStart(2, "0")}m`;
}

export function shortSubagentModel(model: string | null | undefined): string {
  if (!model) return "";
  const trimmed = model.trim();
  const slash = trimmed.lastIndexOf("/");
  return slash >= 0 && slash < trimmed.length - 1
    ? trimmed.slice(slash + 1)
    : trimmed;
}

export function summarizeSubagentArguments(
  args: Record<string, unknown> | null | undefined,
  maxLength = 120,
): string {
  if (!args || typeof args !== "object") return "";
  const parts: string[] = [];
  for (const [key, value] of Object.entries(args)) {
    if (value == null) continue;
    const text =
      typeof value === "string"
        ? value
        : typeof value === "number" || typeof value === "boolean"
          ? String(value)
          : JSON.stringify(value);
    if (!text) continue;
    parts.push(`${key}: ${text.replace(/\s+/g, " ")}`);
  }
  const joined = parts.join(", ");
  return joined.length > maxLength
    ? `${joined.slice(0, maxLength - 1)}…`
    : joined;
}

export function subagentForDescription(
  records: readonly SubagentRecord[] | undefined,
  description: string,
): SubagentRecord | null {
  const wanted = description.trim();
  if (!wanted) return null;
  const matches = (records ?? []).filter(
    (record) => record.description.trim() === wanted,
  );
  return matches.length === 1 ? matches[0] : null;
}
