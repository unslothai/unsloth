// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { VideoGenerateProgress, VideoQueueJob } from "./api";

export const VIDEO_QUEUE_POLL_MS = 2000;

export interface QueuedVideo {
  videoId: string;
  position: number | null;
  etaSeconds: number | null;
  /** The connection it waits for; absent for a clip on this computer. */
  provider?: string;
}

function queuedVideo(job: VideoQueueJob): QueuedVideo {
  return {
    videoId: job.video_id,
    position: job.queue_position,
    etaSeconds: job.eta_seconds,
    ...(job.provider ? { provider: job.provider } : {}),
  };
}

export function queuedVideoLabel(position: number | null, etaSeconds: number | null): string {
  const head = position != null && position > 0 ? `Queued #${position}` : "Queued";
  if (etaSeconds == null || !Number.isFinite(etaSeconds) || etaSeconds < 0) return head;
  if (etaSeconds < 60) return `${head}, less than a minute`;
  return `${head}, about ${Math.ceil(etaSeconds / 60)} min`;
}

export type QueuedVideoNext =
  | { kind: "queued"; job: QueuedVideo }
  | { kind: "started" }
  | { kind: "failed"; error: string | null }
  | { kind: "cancelled" };

/** "starting" is still waiting: it can requeue or fail without rendering. */
export function queuedVideoNext(jobs: VideoQueueJob[], videoId: string): QueuedVideoNext {
  const job = jobs.find((j) => j.video_id === videoId);
  if (!job) return { kind: "started" };
  if (job.status === "failed") return { kind: "failed", error: job.error };
  if (job.status === "cancelled") return { kind: "cancelled" };
  return { kind: "queued", job: queuedVideo(job) };
}

export async function recoverVideoJob(
  id: string,
  getProgress: (id: string) => Promise<VideoGenerateProgress>,
  getQueue: () => Promise<VideoQueueJob[]>,
): Promise<
  | Exclude<QueuedVideoNext, { kind: "started" }>
  | { kind: "progress"; progress: VideoGenerateProgress }
  | { kind: "missing" }
> {
  const readOwnProgress = async () => {
    const progress = await getProgress(id);
    return (progress.video_id ?? progress.video?.id) === id ? progress : null;
  };
  const progress = await readOwnProgress().catch(() => null);
  if (progress) return { kind: "progress", progress };
  const next = queuedVideoNext(await getQueue(), id);
  if (next.kind !== "started") return next;
  const admitted = await readOwnProgress().catch(() => null);
  return admitted ? { kind: "progress", progress: admitted } : { kind: "missing" };
}

export function oldestQueuedVideo(jobs: VideoQueueJob[]): QueuedVideo | null {
  let oldest: VideoQueueJob | null = null;
  for (const job of jobs) {
    if (job.status !== "queued" && job.status !== "starting") continue;
    if (oldest === null || job.created_at < oldest.created_at) oldest = job;
  }
  return oldest ? queuedVideo(oldest) : null;
}

/** A phase tagged with another job's id is stale, not our outcome. */
export function progressIsForVideo(p: VideoGenerateProgress, videoId: string | null): boolean {
  return !videoId || !p.video_id || p.video_id === videoId;
}
