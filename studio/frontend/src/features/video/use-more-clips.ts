// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useRef, useState } from "react";

import {
  cancelVideoGeneration,
  fetchVideoAgain,
  type GalleryVideo,
  getVideoGenerateProgress,
  getVideoQueue,
  getVideoQueueState,
  type VideoGenerateProgress,
} from "./api";
import { type MoreClip, newClip, progressReading, queueReading, sameClip, sortClips } from "./more-clips";
import { VIDEO_QUEUE_POLL_MS } from "./video-queue";

export function useMoreClips({
  onCompleted,
  onFailed,
  onLate,
}: {
  onCompleted: (clip: GalleryVideo) => void;
  onFailed: (error: string | null, tryAgain?: () => void, videoId?: string) => void;
  onLate: (count: number) => void;
}) {
  const [clips, setClips] = useState<MoreClip[]>([]);
  const held = useRef<MoreClip[]>([]);
  const handlers = useRef({ onCompleted, onFailed, onLate });
  useEffect(() => {
    handlers.current = { onCompleted, onFailed, onLate };
  }, [onCompleted, onFailed, onLate]);

  const put = useCallback((next: MoreClip[]) => {
    held.current = sortClips(next);
    setClips(held.current);
  }, []);

  const add = useCallback(
    (videoId: string, prompt: string | null, known?: Partial<MoreClip>) => {
      if (!held.current.some((c) => c.videoId === videoId)) put([...held.current, newClip(videoId, prompt, known)]);
    },
    [put],
  );
  const drop = useCallback((videoId: string) => put(held.current.filter((c) => c.videoId !== videoId)), [put]);
  const keepLate = useCallback(
    async (videoId: string, provider: string | null) => {
      const state = await getVideoQueueState().catch(() => null);
      const prompt = state?.running.find((clip) => clip.video_id === videoId)?.prompt ?? null;
      add(videoId, prompt, { status: "rendering", provider, late: true });
      handlers.current.onLate(held.current.filter((c) => c.late).length);
    },
    [add],
  );
  const takeNext = useCallback((): MoreClip | null => {
    const next = held.current.find((c) => !c.late) ?? null;
    if (next) drop(next.videoId);
    return next;
  }, [drop]);
  const cancel = useCallback(
    async (videoId: string) => {
      const mark = (stopping: boolean) =>
        put(held.current.map((c) => (c.videoId === videoId ? { ...c, stopping } : c)));
      mark(true);
      await cancelVideoGeneration(videoId).catch(() => mark(false));
    },
    [put],
  );

  const tryAgain = useCallback(
    ({ can_fetch_again, video_id, provider }: VideoGenerateProgress): (() => void) | undefined => {
      if (!can_fetch_again || !video_id) return undefined;
      const again = () =>
        void fetchVideoAgain(video_id).then(
          () => add(video_id, null, { status: "rendering", provider }),
          (err: unknown) => handlers.current.onFailed(err instanceof Error ? err.message : null, again),
        );
      return again;
    },
    [add],
  );

  /** Waiting clips first: a place freed by stopping a render would start, and charge for, another. */
  const cancelAll = useCallback(async () => {
    const all = held.current.filter((c) => !c.late);
    await Promise.all(all.filter((c) => c.status === "waiting").map((c) => cancel(c.videoId)));
    await Promise.all(all.filter((c) => c.status !== "waiting").map((c) => cancel(c.videoId)));
  }, [cancel]);

  const waiting = clips.length > 0;
  useEffect(() => {
    if (!waiting) return;
    let stopped = false;
    let polling = false;
    const poll = async () => {
      if (polling) return;
      polling = true;
      try {
        const jobs = await getVideoQueue();
        for (const clip of held.current) {
          let reading = queueReading(clip, jobs);
          if (!reading) {
            const progress = await getVideoGenerateProgress(clip.videoId).catch(() => null);
            if (!progress) continue;
            reading = progressReading(clip, progress);
          }
          if (stopped || !held.current.some((c) => c.videoId === clip.videoId)) continue;
          if (reading.kind === "keep") {
            const now = held.current.find((c) => c.videoId === clip.videoId);
            // Most rounds say what is known: a new list would draw the whole page.
            if (now && sameClip(now, reading.clip)) continue;
            put(held.current.map((c) => (c.videoId === clip.videoId ? reading.clip : c)));
            if (reading.clip.late && !clip.late) handlers.current.onLate(held.current.filter((c) => c.late).length);
            continue;
          }
          drop(clip.videoId);
          if (reading.kind === "completed" && reading.progress.video) handlers.current.onCompleted(reading.progress.video);
          if (reading.kind === "failed") {
            handlers.current.onFailed(reading.error, reading.progress && tryAgain(reading.progress), clip.videoId);
          }
        }
      } catch {
        // transient; keep polling
      } finally {
        polling = false;
      }
    };
    const timer = setInterval(() => void poll(), VIDEO_QUEUE_POLL_MS);
    return () => {
      stopped = true;
      clearInterval(timer);
    };
  }, [drop, put, tryAgain, waiting]);

  return { clips, add, keepLate, drop, takeNext, cancel, cancelAll, tryAgain };
}
