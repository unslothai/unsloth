// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useRef, useState } from "react";

import { type ImageQueueJob, listDiffusionQueue } from "./api";
import { newlyFinished, queueBusy, shownQueue } from "./lib/generation-queue";

const BUSY_POLL_MS = 1000;
const IDLE_POLL_MS = 5000;

export function useImageQueue(active: boolean, onFinished: (jobs: ImageQueueJob[]) => void) {
  const [jobs, setJobs] = useState<ImageQueueJob[]>([]);
  // Before the first poll ends, an empty list is unknown.
  const [polled, setPolled] = useState(false);
  const jobsRef = useRef<ImageQueueJob[] | null>(null);
  const finishedRef = useRef(onFinished);
  finishedRef.current = onFinished;

  const apply = useCallback((next: ImageQueueJob[]) => {
    const finished = newlyFinished(jobsRef.current, next);
    jobsRef.current = next;
    setJobs((shown) => shownQueue(shown, next));
    if (finished.length) finishedRef.current(finished);
  }, []);

  const issued = useRef(0);
  const applied = useRef(0);
  const refresh = useCallback(async () => {
    const id = ++issued.current;
    try {
      const jobs = await listDiffusionQueue();
      if (id < applied.current) return;
      applied.current = id;
      apply(jobs);
    } catch {
      // Next poll retries.
    }
    setPolled(true);
  }, [apply]);

  const busy = queueBusy(jobs);
  useEffect(() => {
    if (!active) return;
    void refresh();
    const poll = () => {
      if (busy || !document.hidden) void refresh();
    };
    const timer = setInterval(poll, busy ? BUSY_POLL_MS : IDLE_POLL_MS);
    document.addEventListener("visibilitychange", poll);
    return () => {
      clearInterval(timer);
      document.removeEventListener("visibilitychange", poll);
    };
  }, [active, busy, refresh]);

  return { jobs, polled, refresh, apply };
}
