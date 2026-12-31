// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GalleryVideo, VideoGenerateProgress, VideoQueueJob } from "./api";

export interface MoreClip {
  videoId: string;
  prompt: string | null;
  status: "waiting" | "rendering";
  position: number | null;
  etaSeconds: number | null;
  missed: number;
  provider: string | null;
  stopping?: boolean;
  late?: boolean;
}

export type ClipReading =
  | { kind: "keep"; clip: MoreClip }
  | { kind: "completed"; progress: VideoGenerateProgress }
  | { kind: "failed"; error: string | null; progress?: VideoGenerateProgress }
  | { kind: "gone" };

// Between leaving the queue and its first progress record, a clip is in neither for a moment.
const MISSED_POLLS = 5;
const MISSED_FOR_MS = 10_000;

export function clipUnknown(progress: VideoGenerateProgress, videoId: string): boolean {
  const id = progress.video_id ?? progress.video?.id;
  return (id != null && id !== videoId) || (!progress.active && !progress.phase);
}

export function watchForLoss(now: () => number = () => performance.now()): (unknown: boolean) => boolean {
  let since: number | null = null;
  let answers = 0;
  return (unknown) => {
    if (!unknown) {
      since = null;
      answers = 0;
      return false;
    }
    since ??= now();
    answers += 1;
    return answers >= MISSED_POLLS && now() - since >= MISSED_FOR_MS;
  };
}

export function newClip(videoId: string, prompt: string | null, known: Partial<MoreClip> = {}): MoreClip {
  return {
    videoId,
    prompt,
    status: "waiting",
    position: null,
    etaSeconds: null,
    missed: 0,
    provider: null,
    ...known,
  };
}

export function queueReading(clip: MoreClip, jobs: readonly VideoQueueJob[]): ClipReading | null {
  const job = jobs.find((j) => j.video_id === clip.videoId);
  if (!job) return null;
  if (job.status === "failed") return { kind: "failed", error: job.error };
  if (job.status === "cancelled") return { kind: "gone" };
  return {
    kind: "keep",
    clip: {
      ...clip,
      prompt: clip.prompt ?? job.prompt,
      status: "waiting",
      position: job.queue_position,
      etaSeconds: job.eta_seconds,
      provider: job.provider ?? clip.provider,
      missed: 0,
    },
  };
}

export function progressReading(clip: MoreClip, progress: VideoGenerateProgress): ClipReading {
  const own = (progress.video_id ?? progress.video?.id) === clip.videoId;
  if (own && progress.phase === "completed") return { kind: "completed", progress };
  if (own && progress.phase === "failed") return { kind: "failed", error: progress.error ?? null, progress };
  if (own && !clipUnknown(progress, clip.videoId)) {
    return {
      kind: "keep",
      clip: {
        ...clip,
        status: "rendering",
        position: null,
        etaSeconds: progress.eta_seconds ?? null,
        provider: progress.provider ?? clip.provider,
        late: progress.stopped_late === true,
        missed: 0,
      },
    };
  }
  const missed = clip.missed + 1;
  return missed >= MISSED_POLLS ? { kind: "gone" } : { kind: "keep", clip: { ...clip, missed } };
}

export function sameClip(a: MoreClip, b: MoreClip): boolean {
  const names = Object.keys({ ...a, ...b }) as (keyof MoreClip)[];
  return names.every((name) => a[name] === b[name]);
}

export function sortClips(clips: readonly MoreClip[]): MoreClip[] {
  const rank = (clip: MoreClip) => (clip.status === "rendering" ? 0 : (clip.position ?? Number.MAX_SAFE_INTEGER));
  return [...clips].sort((a, b) => rank(a) - rank(b));
}

export function runSeeds(base: number, runs: number): number[] {
  return Array.from({ length: runs }, (_, i) =>
    base + i <= Number.MAX_SAFE_INTEGER ? base + i : base + i - Number.MAX_SAFE_INTEGER - 1,
  );
}

type DatedClip = Pick<GalleryVideo, "created_at" | "seed">;

/** Clips rendered as one batch share `created_at`; the last of an order has the highest seed. */
export function isNewerClip(clip: DatedClip, than: DatedClip | null): boolean {
  if (!than || clip.created_at !== than.created_at) return !than || clip.created_at > than.created_at;
  return (clip.seed ?? -1) > (than.seed ?? -1);
}
