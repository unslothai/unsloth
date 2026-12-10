// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch, getAuthSessionEpoch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import type { TaskSchedule } from "./schedule";

export const SCHEDULED_TASKS_API = "/api/scheduled-tasks";

export type TaskRunStatus = "queued" | "running" | "succeeded" | "failed";

export type TaskNotify = "all" | "failures" | "none";
/** lowest/highest are relative ends resolved per run for local models; null = model default. */
export type TaskReasoningEffort =
  | "off"
  | "lowest"
  | "highest"
  | "minimal"
  | "low"
  | "medium"
  | "high"
  | "xhigh"
  | "max";

/** Chat's tool groups; a task runs only the ones it lists. */
export type TaskTool = "web_search" | "code" | "computer";
/** "*" is every enabled skill, a list only those; null is skills off. */
export type TaskSkills = "*" | string[];
export type TaskAccess = "sandboxed" | "full";
export type TaskSandboxLevel = "high" | "low";

export interface ScheduledTaskRun {
  id: string;
  taskId: string;
  source: "schedule" | "manual";
  status: TaskRunStatus;
  scheduledFor: number | null;
  createdAt: number;
  startedAt: number | null;
  finishedAt: number | null;
  threadId: string | null;
  model: string | null;
  errorCode: string | null;
  error: string | null;
}

export interface FinishedScheduledTaskRun extends ScheduledTaskRun {
  taskTitle: string;
  taskNotify: TaskNotify;
  taskModel: string | null;
}

export interface ScheduledTask {
  id: string;
  title: string;
  prompt: string;
  schedule: TaskSchedule;
  timezone: string;
  enabled: boolean;
  notify: TaskNotify;
  named: boolean;
  model: string | null;
  reasoningEffort: TaskReasoningEffort | null;
  allowModelLoad: boolean;
  archiveSuccessful: boolean;
  projectId: string | null;
  tools?: TaskTool[];
  skills?: TaskSkills | null;
  access?: TaskAccess;
  sandboxLevel?: TaskSandboxLevel;
  maxToolCalls?: number;
  maxRunMinutes?: number;
  mcpServerIds?: string[];
  threadId?: string | null;
  status: "active" | "paused" | "completed";
  nextRunAt: number | null;
  createdAt: number;
  updatedAt: number;
  lastRun: ScheduledTaskRun | null;
}

export interface ScheduledTaskInput {
  title: string;
  prompt: string;
  schedule: TaskSchedule;
  timezone: string;
  notify: TaskNotify;
  named: boolean;
  model?: string | null;
  reasoningEffort?: TaskReasoningEffort | null;
  allowModelLoad?: boolean;
  archiveSuccessful?: boolean;
  projectId?: string | null;
  tools?: TaskTool[];
  skills?: TaskSkills | null;
  access?: TaskAccess;
  sandboxLevel?: TaskSandboxLevel;
  maxToolCalls?: number;
  maxRunMinutes?: number;
  mcpServerIds?: string[];
  threadId?: string | null;
}

export type ScheduledTaskPatch = Partial<ScheduledTaskInput> & { enabled?: boolean };

export interface ScheduledTaskActivity {
  now: number;
  runs: FinishedScheduledTaskRun[];
  more: boolean;
  activeRuns: number;
  nextRunAt: number | null;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const epoch = getAuthSessionEpoch();
  const res = await authFetch(
    `${SCHEDULED_TASKS_API}${path}`,
    {
      ...init,
      headers: init?.body ? { "Content-Type": "application/json" } : undefined,
    },
    {
      beforeRetry: () => {
        if (getAuthSessionEpoch() !== epoch) {
          throw new Error("Signed out before the scheduled task was saved.");
        }
      },
    },
  );
  if (!res.ok) throw new Error(await readFastApiError(res));
  return (res.status === 204 ? undefined : await res.json()) as T;
}

function taskPath(id: string, suffix = ""): string {
  return `/${encodeURIComponent(id)}${suffix}`;
}

export interface ScheduledTaskList {
  tasks: ScheduledTask[];
  now: number;
  computerUseUnavailable: string | null;
  /** "off" and "no_idle_time" are worded here; "other" shows computerUseUnavailable's text. */
  computerUseUnavailableCode?: "off" | "no_idle_time" | "other" | null;
}

export function listScheduledTasks(): Promise<ScheduledTaskList> {
  return request("");
}

export function createScheduledTask(input: ScheduledTaskInput): Promise<ScheduledTask> {
  return request("", { method: "POST", body: JSON.stringify(input) });
}

export function updateScheduledTask(
  id: string,
  patch: ScheduledTaskPatch,
): Promise<ScheduledTask> {
  return request(taskPath(id), { method: "PATCH", body: JSON.stringify(patch) });
}

export function deleteScheduledTask(id: string): Promise<void> {
  return request(taskPath(id), { method: "DELETE" });
}

export function runScheduledTaskNow(id: string, loadModel = false): Promise<ScheduledTaskRun> {
  return request(taskPath(id, "/run"), {
    method: "POST",
    ...(loadModel ? { body: JSON.stringify({ loadModel: true }) } : {}),
  });
}

export function getScheduledTaskActivity(since: number | null): Promise<ScheduledTaskActivity> {
  return request(since === null ? "/runs" : `/runs?since=${since}`);
}
