// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { VideoGenerateProgress, VideoQueueJob } from "./api";

export interface MoreClip {
  videoId: string;
  prompt: string | null;
  status: "waiting" | "rendering";
  position: number | null;
  etaSeconds: number | null;
  missed: number;
  /** The connection making it; null for a clip on this computer. */
  provider: string | null;
  canCancel: boolean;
  stopping?: boolean;
}

export type ClipReading =
  | { kind: "keep"; clip: MoreClip }
  | { kind: "completed"; progress: VideoGenerateProgress }
  | { kind: "failed"; error: string | null }
  | { kind: "gone" };

// Between leaving the queue and its first progress record, a clip is in neither for a moment.
const MISSED_POLLS = 5;

export function newClip(videoId: string, prompt: string | null, known: Partial<MoreClip> = {}): MoreClip {
  const provider = known.provider ?? null;
  return {
    videoId,
    prompt,
    status: "waiting",
    position: null,
    etaSeconds: null,
    missed: 0,
    // Until its own progress says otherwise, a provider's clip is taken to run on after a stop.
    canCancel: provider === null,
    ...known,
    provider,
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
  if (own && progress.phase === "failed") return { kind: "failed", error: progress.error ?? null };
  if (own) {
    return {
      kind: "keep",
      clip: {
        ...clip,
        status: "rendering",
        position: null,
        etaSeconds: progress.eta_seconds ?? null,
        provider: progress.provider ?? clip.provider,
        canCancel: progress.can_cancel ?? clip.canCancel,
        missed: 0,
      },
    };
  }
  const missed = clip.missed + 1;
  return missed >= MISSED_POLLS ? { kind: "gone" } : { kind: "keep", clip: { ...clip, missed } };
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
