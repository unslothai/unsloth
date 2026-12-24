// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ImageQueueJob } from "../api.ts";

const FINISHED = new Set(["done", "failed", "cancelled"]);

export function queuedJobs(jobs: readonly ImageQueueJob[]): ImageQueueJob[] {
  return jobs.filter((job) => job.status === "queued");
}

/** More than one where two cards render a picture each. */
export function runningJobs(jobs: readonly ImageQueueJob[]): ImageQueueJob[] {
  return jobs.filter((job) => job.status === "running");
}

export function runningJob(jobs: readonly ImageQueueJob[]): ImageQueueJob | null {
  return runningJobs(jobs)[0] ?? null;
}

/** Whether the queue still has work, so the page keeps polling and Generate keeps lining up behind it. */
export function queueBusy(jobs: readonly ImageQueueJob[]): boolean {
  return jobs.some((job) => job.status === "queued" || job.status === "running");
}

/** A pick made during a run releases the stage only once the page knows nothing runs or waits. */
export function pickReleased(run: { statusKnown: boolean; generating: boolean; queueBusy: boolean }): boolean {
  return run.statusKnown && !run.generating && !run.queueBusy;
}

/** Jobs finished since the last poll, even if queued in between; null prev (reload) gives none. */
export function newlyFinished(
  prev: readonly ImageQueueJob[] | null,
  next: readonly ImageQueueJob[],
): ImageQueueJob[] {
  if (prev === null) return [];
  const before = new Map(prev.map((job) => [job.id, job.status]));
  return next.filter((job) => {
    const was = before.get(job.id);
    return FINISHED.has(job.status) && (was === undefined || !FINISHED.has(was));
  });
}

export function promptSnippet(prompt: string, max = 60): string {
  const flat = prompt.replace(/\s+/g, " ").trim();
  return flat.length > max ? `${flat.slice(0, max - 1).trimEnd()}…` : flat;
}

export function queueJobSummary(job: ImageQueueJob): string {
  return [
    `${job.width}×${job.height}`,
    job.steps === null ? "model steps" : `${job.steps} steps`,
    job.seed === null ? "random seed" : `seed ${job.seed}`,
    ...(job.batch_size > 1 ? [`×${job.batch_size}`] : []),
  ].join(" · ");
}
