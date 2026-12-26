// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import type { InterpolationValues, TranslationKey } from "@/i18n";
import type { FinishedScheduledTaskRun, ScheduledTaskActivity } from "./api";

export const SCHEDULED_TASKS_CHANGED_EVENT = "unsloth-scheduled-tasks-changed";
/** Bumped on every task change so other tabs get a storage event. */
export const SCHEDULED_TASKS_WRITTEN_KEY = "unsloth_scheduled_tasks_written";
export const SCHEDULED_TASK_RUNS_FINISHED_EVENT = "unsloth-scheduled-task-runs-finished";

/** In `ACCOUNT_KEYED_PREFIXES`, so they survive account switches. */
export const SEEN_KEY_PREFIX = "unsloth_scheduled_tasks_seen:";
export const UNSEEN_KEY_PREFIX = "unsloth_scheduled_tasks_unseen:";

export const ACTIVE_POLL_MS = 2_000;
export const ACTIVE_POLL_MAX_MS = 10_000;
export const IDLE_POLL_MS = 5 * 60_000;
export const HIDDEN_POLL_MS = 30_000;
const SEEN_SAVE_STEP_MS = 60_000;
const DUE_SLACK_MS = 3_000;
export const CATCH_UP_MS = 24 * 60 * 60_000;
// Poll from a minute before the server's clock, as a run may commit late; skip seen ids.
const CURSOR_SLACK_MS = 60_000;
// Matches the server's page size.
const SEEN_IDS_LIMIT = 200;
const PAGES_PER_POLL = 10;

export function nextPollDelay(
  activity: { now: number; activeRuns: number; nextRunAt: number | null; more?: boolean },
  previous = 0,
): number {
  if (activity.more) return ACTIVE_POLL_MS;
  if (activity.activeRuns > 0) return Math.min(ACTIVE_POLL_MAX_MS, Math.max(ACTIVE_POLL_MS, previous * 2));
  if (activity.nextRunAt === null) return IDLE_POLL_MS;
  const untilDue = activity.nextRunAt - activity.now + DUE_SLACK_MS;
  return Math.min(IDLE_POLL_MS, Math.max(ACTIVE_POLL_MS, untilDue));
}

export function pollDelayFor(delay: number, hidden: boolean): number {
  return hidden ? Math.max(delay, HIDDEN_POLL_MS) : delay;
}

export function shouldSaveSeen(
  stored: SeenRuns | null,
  record: SeenRuns,
  claimed: number,
): boolean {
  return claimed > 0 || stored === null || record.since - stored.since >= SEEN_SAVE_STEP_MS;
}

export interface SeenRuns {
  /** Server time. */
  since: number;
  ids: string[];
}

/** The server's first answer, not this clock, decides how stale the record is. */
export function readSeenRuns(stored: string | null): SeenRuns | null {
  let value: unknown;
  try {
    value = JSON.parse(stored ?? "null");
  } catch {
    return null;
  }
  const { since, ids } = (value ?? {}) as Partial<SeenRuns>;
  if (typeof since !== "number" || !Number.isFinite(since)) return null;
  return {
    since,
    ids: (Array.isArray(ids) ? ids : [])
      .filter((id): id is string => typeof id === "string")
      .slice(-SEEN_IDS_LIMIT),
  };
}

export function advanceSeenRuns(
  seen: SeenRuns | null,
  answer: Pick<ScheduledTaskActivity, "now" | "runs" | "more">,
  announced: readonly string[],
): SeenRuns {
  const lastFinished = answer.runs.at(-1)?.finishedAt;
  const reached =
    answer.more && typeof lastFinished === "number"
      ? lastFinished
      : answer.now - CURSOR_SLACK_MS;
  return {
    since: Math.max(seen?.since ?? 0, reached),
    ids: [...(seen?.ids ?? []), ...announced].slice(-SEEN_IDS_LIMIT),
  };
}

export function claimAnnouncements<T extends { id: string; finishedAt: number | null }>(
  shared: SeenRuns | null,
  cursor: SeenRuns,
  fresh: readonly T[],
): { mine: T[]; record: SeenRuns } {
  const announced = new Set(shared?.ids);
  const claimedBefore = shared?.since ?? Number.NEGATIVE_INFINITY;
  const mine = fresh.filter(
    (run) => !announced.has(run.id) && (run.finishedAt ?? Number.POSITIVE_INFINITY) >= claimedBefore,
  );
  return {
    mine,
    record: {
      since: Math.max(shared?.since ?? 0, cursor.since),
      ids: [...(shared?.ids ?? []), ...mine.map((run) => run.id)].slice(-SEEN_IDS_LIMIT),
    },
  };
}

export async function collectFinishedRuns(
  seen: SeenRuns | null,
  fetchAnswer: (since: number | null) => Promise<ScheduledTaskActivity>,
): Promise<{ fresh: FinishedScheduledTaskRun[]; seen: SeenRuns; last: ScheduledTaskActivity }> {
  const fresh: FinishedScheduledTaskRun[] = [];
  let record = seen;
  for (let page = 1; ; page += 1) {
    let last = await fetchAnswer(record?.since ?? null);
    const oldest = last.now - CATCH_UP_MS;
    if (page === 1 && record !== null && record.since < oldest) {
      record = { since: oldest, ids: record.ids };
      last = await fetchAnswer(oldest);
    }
    const announced = new Set(record?.ids);
    const unseen = last.runs.filter((run) => !announced.has(run.id));
    fresh.push(...unseen);
    record = advanceSeenRuns(
      record,
      last,
      unseen.map((run) => run.id),
    );
    if (!last.more || page >= PAGES_PER_POLL) return { fresh, seen: record, last };
  }
}

export function runsToAnnounce<T extends { status: string; threadId: string | null }>(
  runs: readonly T[],
): T[] {
  return runs.filter((run) => run.status !== "succeeded" || run.threadId !== null);
}

export function runsToNotify<T extends { status: string; taskNotify: string }>(
  runs: readonly T[],
): T[] {
  return runs.filter(
    (run) => run.taskNotify === "all" || (run.taskNotify === "failures" && run.status === "failed"),
  );
}

export function unseenChatChanges(
  now: readonly string[],
  before: readonly string[],
): { added: string[]; opened: string[] } {
  return {
    added: now.filter((id) => !before.includes(id)),
    opened: before.filter((id) => !now.includes(id)),
  };
}

export function readInRecents(
  threads: readonly string[],
  before: ReadonlySet<string>,
  now: ReadonlySet<string>,
): string[] {
  return threads.filter((id) => before.has(id) && !now.has(id));
}

export function asksToLoadModel(run: { errorCode: string | null; taskModel?: string | null }): boolean {
  return run.errorCode === "model_not_loaded" && Boolean(run.taskModel);
}

export function runsAskingToLoad<
  T extends { taskId: string; errorCode: string | null; taskModel?: string | null },
>(runs: readonly T[]): T[] {
  const byTask = new Map<string, T>();
  for (const run of runs) if (asksToLoadModel(run)) byTask.set(run.taskId, run);
  return [...byTask.values()];
}

type Translate = (key: TranslationKey, values?: InterpolationValues) => string;

const ERROR_KEYS: Record<string, TranslationKey> = {
  no_model: "scheduledTasks.errors.noModel",
  model_not_loaded: "scheduledTasks.errors.modelNotLoaded",
  model_load_failed: "scheduledTasks.errors.modelLoadFailed",
  model_busy: "scheduledTasks.errors.modelBusy",
  connection_unavailable: "scheduledTasks.errors.connectionUnavailable",
  timeout: "scheduledTasks.errors.timeout",
  cancelled: "scheduledTasks.errors.cancelled",
  interrupted: "scheduledTasks.errors.interrupted",
  empty: "scheduledTasks.errors.empty",
  time_limit: "scheduledTasks.errors.timeLimit",
  tools_disabled: "scheduledTasks.errors.toolsDisabled",
  computer_busy: "scheduledTasks.errors.computerBusy",
  computer_unavailable: "scheduledTasks.errors.computerUnavailable",
  computer_off: "scheduledTasks.form.computerUseOff",
  computer_no_idle_time: "scheduledTasks.form.computerUseNoIdleTime",
};

export function runErrorText(
  run: { errorCode: string | null; error: string | null },
  t: Translate,
): string {
  if (run.errorCode === "computer_unavailable" && run.error?.trim()) return run.error.trim();
  const key = run.errorCode ? ERROR_KEYS[run.errorCode] : undefined;
  if (key) return t(key);
  return run.error?.trim() || t("scheduledTasks.errors.unknown");
}
