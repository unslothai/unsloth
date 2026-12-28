// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type MutableRefObject, useCallback, useEffect, useRef } from "react";
import { create } from "zustand";

import { AUTH_SESSION_CLEARED_EVENT } from "@/features/auth/session-events";
import { toast } from "@/lib/toast";
import type { AudioBusy } from "../audio-page-policy";
import type { GenerationJob, RunGeneration } from "./use-generation-run";

export interface QueuedRun {
  id: string;
  title: string;
  workflow: string;
  tool: string;
  job: GenerationJob;
}

interface RunQueue {
  waiting: QueuedRun[];
  current: {
    id: string;
    title: string;
    workflow: string;
    tool: string;
    startedAt: number;
  } | null;
  add: (run: QueuedRun) => boolean;
  take: (model: string | null | undefined) => {
    next: QueuedRun | null;
    lost: number;
  };
  remove: (id: string) => void;
  clear: () => void;
}

export const MOST_WAITING = 20;
const TWICE_MS = 700;
let made = 0;

export const useRunQueueStore = create<RunQueue>((set, get) => ({
  waiting: [],
  current: null,
  add: (run) => {
    const { waiting } = get();
    if (waiting.length >= MOST_WAITING) return false;
    set({ waiting: [...waiting, run] });
    return true;
  },
  take: (model) => {
    const { waiting } = get();
    const [next = null, ...rest] = waiting.filter(
      ({ job }) =>
        model === undefined || job.model === undefined || job.model === model,
    );
    set({ waiting: rest });
    return { next, lost: waiting.length - rest.length - (next ? 1 : 0) };
  },
  remove: (id) =>
    set(({ waiting }) => ({ waiting: waiting.filter((run) => run.id !== id) })),
  clear: () => set({ waiting: [] }),
}));

if (typeof window !== "undefined")
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () =>
    useRunQueueStore.getState().clear(),
  );

export function useRunQueue({
  run,
  busy,
  busyRef,
  model,
  held = false,
  onDropped,
}: {
  run: RunGeneration;
  busy: AudioBusy;
  busyRef: MutableRefObject<AudioBusy>;
  model?: string | null;
  held?: boolean;
  /** Nothing is left to wait for, and no run will end to say so. */
  onDropped?: () => void;
}): RunGeneration {
  const waiting = useRunQueueStore((state) => state.waiting);
  const start = useCallback(
    async (queued: QueuedRun) => {
      const { id, title, workflow, tool, job } = queued;
      useRunQueueStore.setState({
        current: { id, title, workflow, tool, startedAt: Date.now() },
      });
      try {
        await run(job);
      } finally {
        if (useRunQueueStore.getState().current?.id === id)
          useRunQueueStore.setState({ current: null });
      }
    },
    [run],
  );
  useEffect(() => {
    if (held || busy !== null || busyRef.current !== null || waiting.length === 0)
      return;
    const { next, lost } = useRunQueueStore.getState().take(model);
    if (lost > 0)
      toast.info(
        lost === 1
          ? "A waiting clip was not made"
          : `${lost} waiting clips were not made`,
        { description: "The model they were for is no longer loaded." },
      );
    if (next) void start(next);
    else onDropped?.();
  }, [held, busy, busyRef, waiting, model, start, onDropped]);
  const last = useRef({ what: "", at: 0 });
  return useCallback(
    async (job) => {
      const workflow = job.workflow ?? "speak";
      const what = `${job.tool ?? workflow}:${job.title ?? ""}`;
      if (what === last.current.what && Date.now() - last.current.at < TWICE_MS)
        return;
      last.current = { what, at: Date.now() };
      made += 1;
      const queued: QueuedRun = {
        id: `run-${made}`,
        title: job.title ?? "",
        workflow,
        tool: job.tool ?? workflow,
        job,
      };
      if (busyRef.current !== "generating") {
        await start(queued);
        return;
      }
      if (!useRunQueueStore.getState().add(queued))
        toast.info(`${MOST_WAITING} clips are already waiting`, {
          description: "Add this one when the next clip is done.",
        });
    },
    [busyRef, start],
  );
}
