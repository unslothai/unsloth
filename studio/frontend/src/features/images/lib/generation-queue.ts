// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ImageQueueJob } from "../api.ts";

const FINISHED = new Set(["done", "failed", "cancelled"]);

export function queuedJobs(jobs: readonly ImageQueueJob[]): ImageQueueJob[] {
  return jobs.filter((job) => job.status === "queued");
}

export function runningJobs(jobs: readonly ImageQueueJob[]): ImageQueueJob[] {
  return jobs.filter((job) => job.status === "running");
}

export function runningJob(jobs: readonly ImageQueueJob[]): ImageQueueJob | null {
  return runningJobs(jobs)[0] ?? null;
}

export function queueBusy(jobs: readonly ImageQueueJob[]): boolean {
  return jobs.some((job) => job.status === "queued" || job.status === "running");
}

export function pickReleased(run: { statusKnown: boolean; generating: boolean; queueBusy: boolean }): boolean {
  return run.statusKnown && !run.generating && !run.queueBusy;
}

/** The list to show after a poll: a queue at rest keeps its old one, so the page does not redraw for it. */
export function shownQueue(shown: ImageQueueJob[], next: ImageQueueJob[]): ImageQueueJob[] {
  if (shown.length === 0 && next.length === 0) return shown;
  // While a job runs, each new list makes the page try again to follow it.
  if (queueBusy(next)) return next;
  return JSON.stringify(shown) === JSON.stringify(next) ? shown : next;
}

/** Includes jobs queued between polls; a null prev (reload) gives none. */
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
