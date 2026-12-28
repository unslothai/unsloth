// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { useShallow } from "zustand/react/shallow";

import { toast } from "@/lib/toast";

import { DOWNLOAD_KIND } from "./constants";
import { getDownloadTransportCapabilities } from "./api";
import { downloadDirForRequest } from "./download-location";
import {
  downloadManager,
  type ManagedDownload,
  jobKeyOf,
  selectActiveJob,
  subscribeJobListeners,
  useDownloadManagerStore,
} from "./download-manager-controller";
import {
  type DownloadManagerState,
  scopedDownloadInventoryKind,
  scopedVariant,
} from "./download-manager-types";
import {
  publishStagedQueue,
  useStagedDownloadQueues,
} from "./staged-download-queue";
import { stagedEntryTransferredBytes } from "./staged-download-progress";
import {
  STAGED_PARALLEL,
  type StagedFailure,
  StagedRun,
  stagedEntryKey,
} from "./staged-run";
import { usePendingStarts } from "./pending-starts";
import { scopedFileSetDiffers } from "./transport-conflict";

export interface StagedDownloadProgress {
  downloadedBytes: number;
  totalBytes: number;
  plan: number;
  etaSeconds: number;
}

export interface StagedDownloadEntry {
  repoId: string;
  files: string[];
  bytes: number;
  ggufFilename?: string | null;
  checkpoint?: boolean;
  ggufVariant?: string | null;
  downloadDir?: string | null;
}

const FAILURE_TOASTS: Partial<Record<StagedFailure, () => void>> = {
  error: () =>
    toast.error("Could not start the download", {
      description: "Check the connection, then select the model again.",
    }),
  conflict: () =>
    toast.info("Resume this download from Models", {
      description:
        "An earlier partial download used a different transport. Open the Model hub tab to resume or restart it.",
    }),
  busy: () =>
    toast.info("Download already in progress", {
      description:
        "Reselect this model once the running download finishes to load it.",
    }),
};

const jobId = (job: ManagedDownload) => `${job.key}|${job.startedAt}`;

/** The job on the entry's key, and whether the entry has to wait for it. */
function entryJob(state: DownloadManagerState, entry: StagedDownloadEntry, variant: string | null) {
  const job = selectActiveJob(state, DOWNLOAD_KIND.MODEL, entry.repoId, variant);
  const other = job !== null && !entry.ggufVariant && scopedFileSetDiffers(job, entry);
  return { job: other ? null : job, blocked: other || job?.state === "cancelling" };
}

export function useStagedDownload({
  scopeId,
  onReady,
  onCancelled,
  onReset,
  cancelOnUnmount = false,
  publishQueue = true,
}: {
  scopeId: string;
  publishQueue?: boolean;
  cancelOnUnmount?: boolean;
  onReady: () => void;
  /** Clear pending auto-load here, or a later completion may load it. */
  onCancelled?: () => void;
  /** Cross-tab session change; a new plan from onCancelled would carry the old queue. */
  onReset?: () => void;
}) {
  const [queue, setQueue] = useState<StagedDownloadEntry[] | null>(null);
  const [staged, setStaged] = useState({ bytes: 0, plan: 0 });
  const queueOwner = useId();
  useEffect(() => {
    if (!publishQueue) return;
    publishStagedQueue(queueOwner, queue ? { scopeId, entries: queue } : null);
    return () => publishStagedQueue(queueOwner, null);
  }, [queueOwner, queue, scopeId, publishQueue]);

  const variantOf = useCallback(
    (entry: StagedDownloadEntry) => entry.ggufVariant ?? scopedVariant(scopeId),
    [scopeId],
  );
  const generation = useRef(0);
  const run = useRef<{ generation: number; staged: StagedRun<StagedDownloadEntry> } | null>(null);
  // The backend's speed limit holds per download. Read again for every step; one at a time until known.
  const [allowed, setAllowed] = useState<{ queue: typeof queue; files: number }>({
    queue: null,
    files: 1,
  });
  const parallel = allowed.queue === queue ? allowed.files : 1;
  useEffect(() => {
    if (!queue) return;
    let live = true;
    void getDownloadTransportCapabilities({ force: true }).then((caps) => {
      if (live) setAllowed({ queue, files: caps.speed_limited === false ? STAGED_PARALLEL : 1 });
    }, () => undefined);
    return () => {
      live = false;
    };
  }, [queue]);
  const isBlocked = useCallback(
    (entry: StagedDownloadEntry) =>
      jobKeyOf(DOWNLOAD_KIND.MODEL, entry.repoId, variantOf(entry)) in
        usePendingStarts.getState().starts ||
      entryJob(useDownloadManagerStore.getState(), entry, variantOf(entry)).blocked,
    [variantOf],
  );
  const waiting = () => (queue ?? []).filter(isBlocked).map(stagedEntryKey).join("\n");
  const blockedByJob = useDownloadManagerStore(waiting);
  const blockedByStart = usePendingStarts(waiting);
  // Jobs that a plan of this page started, not ones it found running.
  const ours = useRef(new Set<string>());
  const conflicts = useRef<string[]>([]);

  const onReadyRef = useRef(onReady);
  const onCancelledRef = useRef(onCancelled);
  const onResetRef = useRef(onReset);
  useEffect(() => {
    onReadyRef.current = onReady;
    onCancelledRef.current = onCancelled;
    onResetRef.current = onReset;
  });
  // Written with every setQueue: two files can finish before the next render.
  const queueRef = useRef(queue);
  useEffect(
    () =>
      useStagedDownloadQueues.subscribe((state, previous) => {
        if (
          state.resets === previous.resets ||
          queueRef.current === null ||
          !onResetRef.current
        ) {
          return;
        }
        queueRef.current = null;
        generation.current += 1;
        run.current?.staged.close();
        run.current = null;
        setQueue(null);
        onResetRef.current?.();
      }),
    [],
  );
  useEffect(() => {
    // An effect of an older render must not start a finished file again.
    const entries = queueRef.current;
    if (!entries) return;
    if (run.current?.generation !== generation.current) {
      run.current?.staged.close();
      const staged: StagedRun<StagedDownloadEntry> = new StagedRun({
        start: async (entry, first) => {
          const variant = variantOf(entry);
          const key = jobKeyOf(DOWNLOAD_KIND.MODEL, entry.repoId, variant);
          const found = selectActiveJob(
            useDownloadManagerStore.getState(),
            DOWNLOAD_KIND.MODEL,
            entry.repoId,
            variant,
          );
          const outcome = await downloadManager.requestStart({
            kind: DOWNLOAD_KIND.MODEL,
            repoId: entry.repoId,
            variant,
            expectedBytes: entry.bytes,
            skipXetNotice: !first,
            downloadDir: entry.downloadDir,
            ...(entry.ggufVariant
              ? {}
              : {
                  inventoryKind: scopedDownloadInventoryKind(entry.files),
                  scopeId,
                  files: entry.files,
                  checkpoint: entry.checkpoint,
                }),
          });
          const job = useDownloadManagerStore.getState().jobs[key];
          if (outcome === "started" && !found && job) ours.current.add(jobId(job));
          if (outcome === "conflict") conflicts.current.push(key);
          return outcome;
        },
        cancel: (entry) => {
          const { job } = entryJob(useDownloadManagerStore.getState(), entry, variantOf(entry));
          if (job?.state === "running" && ours.current.has(jobId(job))) void downloadManager.cancel(job.key);
        },
        isBlocked,
        // Listeners are per repo; sibling variants must not advance the queue.
        subscribe: (entry, handlers) => {
          const matches = (variant: string | null | undefined) =>
            (variant ?? null) === variantOf(entry);
          return subscribeJobListeners(DOWNLOAD_KIND.MODEL, entry.repoId, {
            onComplete: (variant, bytes) => {
              if (matches(variant)) handlers.onComplete?.(variant, bytes);
            },
            onError: (variant) => {
              if (matches(variant)) handlers.onError?.(variant);
            },
            onCancelled: (variant) => {
              if (matches(variant)) handlers.onCancelled?.(variant);
            },
          });
        },
        onDone: (entry) => {
          const key = stagedEntryKey(entry);
          const rest = (queueRef.current ?? []).filter((e) => stagedEntryKey(e) !== key);
          queueRef.current = rest.length > 0 ? rest : null;
          setQueue(queueRef.current);
          if (rest.length === 0) onReadyRef.current();
        },
        onStopped: (reason) => {
          FAILURE_TOASTS[reason]?.();
          queueRef.current = null;
          setQueue(null);
          onCancelledRef.current?.();
        },
      });
      run.current = { generation: generation.current, staged };
    }
    run.current.staged.advance(entries, entries === queue ? parallel : 1);
  }, [queue, parallel, blockedByJob, blockedByStart, isBlocked, scopeId, variantOf]);
  useEffect(
    () => () => {
      if (cancelOnUnmount) run.current?.staged.cancel();
      else run.current?.staged.close();
      run.current = null;
    },
    [cancelOnUnmount],
  );

  const stage = useCallback((entries: StagedDownloadEntry[]): number => {
    generation.current += 1;
    run.current?.staged.close();
    run.current = null;
    if (entries.length > 0) {
      for (const key of conflicts.current.splice(0)) downloadManager.cancelConflict(key);
    }
    const downloadDir = downloadDirForRequest() ?? null;
    queueRef.current =
      entries.length > 0
        ? entries.map((entry) => ({ downloadDir, ...entry }))
        : null;
    setQueue(queueRef.current);
    setStaged({
      bytes: entries.reduce((sum, entry) => sum + Math.max(0, entry.bytes), 0),
      plan: generation.current,
    });
    return generation.current;
  }, []);

  const remainingBytes = (queue ?? []).reduce((sum, entry) => sum + Math.max(0, entry.bytes), 0);
  const jobs = useDownloadManagerStore(
    useShallow((state) =>
      (queue ?? []).map((entry) => entryJob(state, entry, variantOf(entry)).job),
    ),
  );
  const [measured, setMeasured] = useState<Record<string, number>>({});
  const transferred = (queue ?? []).map((entry, i) => {
    const key = `${staged.plan}|${stagedEntryKey(entry)}`;
    const job = jobs[i];
    const bytes = stagedEntryTransferredBytes(entry.bytes, job, measured[key]);
    return { key, bytes, fresh: job !== null && job.measuredTransfer !== false };
  });
  if (transferred.some(({ key, bytes, fresh }) => fresh && measured[key] !== bytes)) {
    setMeasured(
      Object.fromEntries(
        transferred.map(({ key, bytes, fresh }) => [key, fresh ? bytes : (measured[key] ?? 0)]),
      ),
    );
  }
  const currentBytes = transferred.reduce((sum, { bytes }) => sum + bytes, 0);
  const downloadedBytes = queue ? Math.max(0, staged.bytes - remainingBytes) + currentBytes : 0;
  const totalBytes = queue ? staged.bytes : 0;
  const plan = staged.plan;
  const etaSeconds = Math.round(Math.max(0, ...jobs.map((job) => job?.etaSeconds ?? 0)));
  const progress = useMemo<StagedDownloadProgress | null>(
    () => (totalBytes > 0 ? { downloadedBytes, totalBytes, plan, etaSeconds } : null),
    [downloadedBytes, totalBytes, plan, etaSeconds],
  );
  const cancel = useCallback(() => {
    const entries = queueRef.current;
    if (!entries) return;
    generation.current += 1;
    // Also what is still being asked for, which has no job yet.
    run.current?.staged.cancel();
    run.current = null;
    for (const entry of entries) {
      const { job } = entryJob(useDownloadManagerStore.getState(), entry, variantOf(entry));
      if (job?.state === "running") void downloadManager.cancel(job.key);
    }
    queueRef.current = null;
    setQueue(null);
    onCancelledRef.current?.();
  }, [variantOf]);

  return { stage, cancel, remaining: queue, staging: queue !== null, progress };
}
