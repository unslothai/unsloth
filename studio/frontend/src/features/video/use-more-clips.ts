// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useRef, useState } from "react";

import { cancelVideoGeneration, type GalleryVideo, getVideoGenerateProgress, getVideoQueue } from "./api";
import { type MoreClip, newClip, progressReading, queueReading, sortClips } from "./more-clips";
import { VIDEO_QUEUE_POLL_MS } from "./video-queue";

export function useMoreClips({
  onCompleted,
  onFailed,
}: {
  onCompleted: (clip: GalleryVideo) => void;
  onFailed: (error: string | null) => void;
}) {
  const [clips, setClips] = useState<MoreClip[]>([]);
  const held = useRef<MoreClip[]>([]);
  const handlers = useRef({ onCompleted, onFailed });
  useEffect(() => {
    handlers.current = { onCompleted, onFailed };
  }, [onCompleted, onFailed]);

  const put = useCallback((next: MoreClip[]) => {
    held.current = sortClips(next);
    setClips(held.current);
  }, []);

  const add = useCallback(
    (videoId: string, prompt: string | null, position: number | null = null) => {
      if (!held.current.some((c) => c.videoId === videoId)) put([...held.current, newClip(videoId, prompt, position)]);
    },
    [put],
  );
  const drop = useCallback((videoId: string) => put(held.current.filter((c) => c.videoId !== videoId)), [put]);
  const takeNext = useCallback((): MoreClip | null => {
    const next = held.current[0] ?? null;
    if (next) drop(next.videoId);
    return next;
  }, [drop]);
  const cancel = useCallback(
    async (videoId: string) => {
      const mark = (stopping: boolean) =>
        put(held.current.map((c) => (c.videoId === videoId ? { ...c, stopping } : c)));
      mark(true);
      // Followed to its outcome: a provider that cannot stop a clip may still charge for it.
      await cancelVideoGeneration(videoId).catch(() => mark(false));
    },
    [put],
  );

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
            // A failed request says nothing about the clip, which may be paid for.
            if (!progress) continue;
            reading = progressReading(clip, progress);
          }
          // Taken onto the stage or cancelled while this was in flight.
          if (stopped || !held.current.some((c) => c.videoId === clip.videoId)) continue;
          if (reading.kind === "keep") {
            put(held.current.map((c) => (c.videoId === clip.videoId ? reading.clip : c)));
            continue;
          }
          drop(clip.videoId);
          if (reading.kind === "completed" && reading.progress.video) handlers.current.onCompleted(reading.progress.video);
          if (reading.kind === "failed") handlers.current.onFailed(reading.error);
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
  }, [drop, put, waiting]);

  return { clips, add, drop, takeNext, cancel };
}
