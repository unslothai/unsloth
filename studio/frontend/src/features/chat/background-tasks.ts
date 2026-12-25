// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// eslint-disable-next-line no-restricted-imports -- Avoid the auth barrel's React login page.
import { authFetch } from "@/features/auth/api";
import { useCallback, useEffect, useRef, useState } from "react";
import { formatTaskDuration } from "./background-task-text";

export {
  backgroundHandoffOutput,
  backgroundTaskLabel,
  formatTaskDuration,
  formatTaskDurationLong,
} from "./background-task-text";

export type BackgroundTaskState = "running" | "finished" | "stopped";

export interface BackgroundTask {
  id: string;
  label: string;
  kind: string;
  command: string;
  state: BackgroundTaskState;
  elapsedS: number;
  exitCode: number | null;
  stoppedBy: string | null;
  outputLines: number;
  tail: string;
  note: string;
}

function fromApi(raw: Record<string, unknown>): BackgroundTask {
  return {
    id: String(raw.id ?? ""),
    label: String(raw.label ?? ""),
    kind: String(raw.kind ?? ""),
    command: String(raw.command ?? ""),
    state:
      raw.state === "finished" || raw.state === "stopped"
        ? raw.state
        : "running",
    elapsedS: Number(raw.elapsed_s ?? 0),
    exitCode: raw.exit_code == null ? null : Number(raw.exit_code),
    stoppedBy: raw.stopped_by == null ? null : String(raw.stopped_by),
    outputLines: Number(raw.output_lines ?? 0),
    tail: String(raw.tail ?? ""),
    note: String(raw.note ?? ""),
  };
}

export async function listBackgroundTasks(
  threadId: string,
): Promise<BackgroundTask[]> {
  const query = new URLSearchParams({ thread_id: threadId });
  const response = await authFetch(
    `/api/inference/tool-tasks?${query.toString()}`,
  );
  if (!response.ok) {
    throw new Error(`Background task request failed (${response.status})`);
  }
  const { tasks } = (await response.json()) as {
    tasks: Record<string, unknown>[];
  };
  return tasks.map(fromApi);
}

export async function fetchBackgroundTask(
  threadId: string,
  label: string,
  lines = 40,
): Promise<BackgroundTask | null> {
  const query = new URLSearchParams({
    thread_id: threadId,
    label,
    lines: String(lines),
  });
  const response = await authFetch(
    `/api/inference/tool-tasks/by-label?${query.toString()}`,
  );
  if (response.status === 404) {
    return null;
  }
  if (!response.ok) {
    throw new Error(`Background task request failed (${response.status})`);
  }
  return fromApi(await response.json());
}

export async function stopBackgroundTask(taskId: string): Promise<void> {
  const response = await authFetch(
    `/api/inference/tool-tasks/${encodeURIComponent(taskId)}/stop`,
    { method: "POST" },
  );
  if (!response.ok && response.status !== 404) {
    throw new Error(`Could not stop the background task (${response.status})`);
  }
}

export const RUNNING_POLL_MS = 2000;
export const HIDDEN_POLL_MS = 15000;

export type BackgroundTaskLookup =
  | { status: "loading" }
  | { status: "gone" }
  | { status: "ready"; task: BackgroundTask };

/** Polls a task while it runs: often while visible, rarely while the tab is hidden. */
export function useBackgroundTask(
  threadId: string | null | undefined,
  label: string | null,
  lines: number,
): { lookup: BackgroundTaskLookup; refresh: () => void } {
  const [lookup, setLookup] = useState<BackgroundTaskLookup>({
    status: "loading",
  });
  const [tick, setTick] = useState(0);
  const refresh = useCallback(() => setTick((value) => value + 1), []);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    if (!threadId || !label) {
      return;
    }
    let cancelled = false;
    const run = async () => {
      let next: BackgroundTaskLookup | null = null;
      try {
        const task = await fetchBackgroundTask(threadId, label, lines);
        next = task ? { status: "ready", task } : { status: "gone" };
      } catch {
        // Transient: keep what is shown and try again.
      }
      if (cancelled) {
        return;
      }
      if (next) {
        setLookup(next);
      }
      const running = next?.status !== "gone" && !(
        next?.status === "ready" && next.task.state !== "running"
      );
      if (running) {
        const delay =
          typeof document !== "undefined" && document.hidden
            ? HIDDEN_POLL_MS
            : RUNNING_POLL_MS;
        timer.current = setTimeout(() => void run(), delay);
      }
    };
    void run();
    return () => {
      cancelled = true;
      if (timer.current) {
        clearTimeout(timer.current);
        timer.current = null;
      }
    };
  }, [threadId, label, lines, tick]);

  return { lookup, refresh };
}

const STOPPED_BY: Record<string, string> = {
  user: "Stopped by you",
  model: "Stopped by the model",
  chat_deleted: "Stopped",
  account: "Stopped when the account was disabled",
  shutdown: "Stopped when Unsloth shut down",
  ceiling: "Stopped at the background time limit",
};

export const BACKGROUND_TAIL_LINES = 40;

export function backgroundLookupSummary(lookup: BackgroundTaskLookup): string {
  if (lookup.status === "gone") {
    return "Moved to the background · no longer tracked";
  }
  return lookup.status === "ready"
    ? backgroundTaskSummary(lookup.task)
    : "Running in background";
}

/** One line for the card: "Running in background · 12 min", "Finished · 41 min", "Exit code 1 · 3 min". */
export function backgroundTaskSummary(task: BackgroundTask): string {
  const elapsed = formatTaskDuration(task.elapsedS);
  if (task.state === "running") {
    return `Running in background · ${elapsed}`;
  }
  if (task.state === "stopped") {
    return `${STOPPED_BY[task.stoppedBy ?? ""] ?? "Stopped"} · ${elapsed}`;
  }
  if (task.exitCode != null && task.exitCode !== 0) {
    return `Exit code ${task.exitCode} · ${elapsed}`;
  }
  return `Finished · ${elapsed}`;
}
