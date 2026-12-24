// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ClawConversation, ClawJob, ClawJobs, ClawRun } from "../types";

export type TaskFilterStatus = "attention" | "current" | "earlier";

export interface TaskFilter {
  status: TaskFilterStatus | null;
  hideScheduled: boolean;
}

export interface LiveThreads {
  working: ReadonlySet<string>;
  waiting: ReadonlySet<string>;
}

/** Open: it replied or ran, and nobody marked it as complete. */
export type TaskState = "attention" | "working" | "open" | "done";

export type Task = { key: string; at: number; state: TaskState } & (
  | { chat: ClawConversation; job?: undefined }
  | { job: ClawJob; chat?: undefined }
);

export const chatKey = (threadId: string) => `chat:${threadId}`;
export const jobKey = (slug: string) => `job:${slug}`;

export const HEARTBEAT = "heartbeat";

export function heartbeatJob(beat: ClawJobs["heartbeat"]): ClawJob | null {
  if (!beat.enabled && !beat.running && !beat.last_run) return null;
  return {
    slug: HEARTBEAT,
    title: "",
    kind: "heartbeat",
    spec: { kind: "interval", minutes: beat.every_minutes },
    enabled: beat.enabled,
    finished: false,
    completed: !beat.enabled,
    created_at: null,
    deliver: "on_finding",
    timeout_minutes: 0,
    next_run_at: beat.next_run_at,
    failures: 0,
    running: beat.running,
    last_run: beat.last_run,
    model: beat.model,
    model_problem: beat.model_problem,
    reasoning_effort: null,
  };
}

export const allJobs = ({ jobs, heartbeat }: ClawJobs): ClawJob[] => {
  const beat = heartbeatJob(heartbeat);
  return beat ? [...jobs, beat] : jobs;
};

export const runAt = (run: ClawRun): number => run.started_at ?? run.finished_at ?? run.retry_at ?? 0;

export function jobState(job: ClawJob, { waiting }: LiveThreads): TaskState {
  const thread = job.running?.thread_id ?? job.last_run?.thread_id;
  if (thread && waiting.has(thread)) return "attention";
  if (job.running) return "working";
  if (job.completed) return "done";
  return job.last_run?.status === "failed" ? "attention" : "open";
}

export function chatState(chat: ClawConversation, { working, waiting }: LiveThreads): TaskState {
  if (waiting.has(chat.thread_id)) return "attention";
  if (working.has(chat.thread_id)) return "working";
  return chat.done ? "done" : "open";
}

const URGENCY: Record<TaskState, number> = { attention: 0, working: 1, open: 2, done: 3 };

export function buildTasks({
  chats,
  current,
  jobs,
  moreChats,
  filter: { status, hideScheduled },
  live,
}: {
  chats: ClawConversation[];
  current: string | null;
  jobs: ClawJob[];
  moreChats: boolean;
  filter: TaskFilter;
  live: LiveThreads;
}): Record<TaskFilterStatus, Task[]> {
  const tasks: Task[] = [];
  for (const chat of chats) {
    const state = chatState(chat, live);
    if (state === "open" && !chat.titled && !chat.opening) continue;
    const at = state === "done" ? chat.created_at : Math.max(chat.created_at, chat.updated_at ?? 0);
    tasks.push({ key: chatKey(chat.thread_id), at, state, chat });
  }
  // A completed job older than the last chat loaded waits for it, or the next page would land above.
  const from = moreChats ? (chats.at(-1)?.created_at ?? 0) : 0;
  for (const job of hideScheduled ? [] : jobs) {
    const state = jobState(job, live);
    const at = job.last_run ? runAt(job.last_run) : (job.created_at ?? 0);
    if (state === "done" && at < from) continue;
    tasks.push({ key: jobKey(job.slug), at, state, job });
  }
  // The current chat stays first through a turn and its approvals: only its mark and text change.
  const pinned = (task: Task) => task.chat?.thread_id === current && task.state !== "done";
  const groupOf = (task: Task): TaskFilterStatus => {
    if (task.state === "done") return "earlier";
    return task.state === "attention" && (status === "attention" || !pinned(task)) ? "attention" : "current";
  };
  tasks.sort(
    (a, b) => Number(pinned(b)) - Number(pinned(a)) || URGENCY[a.state] - URGENCY[b.state] || b.at - a.at,
  );
  const group = (name: TaskFilterStatus) =>
    status === null || status === name ? tasks.filter((task) => groupOf(task) === name) : [];
  return { attention: group("attention"), current: group("current"), earlier: group("earlier") };
}
