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
  jobKeyOf,
  selectActiveJob,
  subscribeJobListeners,
  useDownloadManagerStore,
} from "./download-manager-controller";
import {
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
  stagedEntriesInFlight,
  stagedEntryKey,
} from "./staged-run";
import { useRepoDownload } from "./use-repo-download";

export interface StagedDownloadProgress {
  downloadedBytes: number;
  totalBytes: number;
  plan: number;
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

export function useStagedDownload({
  scopeId,
  onReady,
  onCancelled,
  onReset,
  publishQueue = true,
}: {
  scopeId: string;
  publishQueue?: boolean;
  onReady: () => void;
  /** Clear pending auto-load here, or a later completion may load it. */
  onCancelled?: () => void;
  /** Cross-tab session change; a new plan from onCancelled would carry the old queue. */
  onReset?: () => void;
}) {
  const [queue, setQueue] = useState<StagedDownloadEntry[] | null>(null);
  const [staged, setStaged] = useState({ bytes: 0, plan: 0 });
  const current = queue?.[0] ?? null;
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
  // One file at a time until the backend says there is no speed limit: it holds per download.
  const [parallel, setParallel] = useState(1);
  const staging = queue !== null;
  useEffect(() => {
    if (!staging) return;
    let live = true;
    void getDownloadTransportCapabilities().then(
      (caps) => live && setParallel(caps.speed_limited === false ? STAGED_PARALLEL : 1),
      () => live && setParallel(1),
    );
    return () => {
      live = false;
    };
  }, [staging]);
  const inFlight = useMemo(
    () => stagedEntriesInFlight(queue ?? [], parallel),
    [queue, parallel],
  );
  // Clears a stale transport conflict of the repo.
  useRepoDownload({
    kind: DOWNLOAD_KIND.MODEL,
    repoId: current?.repoId ?? "__staged_download_idle__",
    activeVariant: current ? variantOf(current) : null,
  });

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
    if (inFlight.length === 0) return;
    if (run.current?.generation !== generation.current) {
      run.current?.staged.close();
      const staged: StagedRun<StagedDownloadEntry> = new StagedRun({
        start: (entry, first) =>
          downloadManager.requestStart({
            kind: DOWNLOAD_KIND.MODEL,
            repoId: entry.repoId,
            variant: variantOf(entry),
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
          }),
        cancel: (entry) =>
          void downloadManager.cancel(
            jobKeyOf(DOWNLOAD_KIND.MODEL, entry.repoId, variantOf(entry)),
          ),
        isRunning: (entry) =>
          selectActiveJob(
            useDownloadManagerStore.getState(),
            DOWNLOAD_KIND.MODEL,
            entry.repoId,
            variantOf(entry),
          ) !== null,
        // Listeners are per repo; sibling variants must not advance the queue.
        subscribe: (entry, handlers) => {
          const ours = (variant: string | null | undefined) =>
            (variant ?? null) === variantOf(entry);
          return subscribeJobListeners(DOWNLOAD_KIND.MODEL, entry.repoId, {
            onComplete: (variant, bytes) => {
              if (ours(variant)) handlers.onComplete?.(variant, bytes);
            },
            onError: (variant) => {
              if (ours(variant)) handlers.onError?.(variant);
            },
            onCancelled: (variant) => {
              if (ours(variant)) handlers.onCancelled?.(variant);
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
    run.current.staged.advance(inFlight);
  }, [inFlight, scopeId, variantOf]);
  useEffect(
    () => () => {
      run.current?.staged.close();
      run.current = null;
    },
    [],
  );

  const stage = useCallback((entries: StagedDownloadEntry[]): number => {
    generation.current += 1;
    run.current?.staged.close();
    run.current = null;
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
      inFlight.map((entry) =>
        selectActiveJob(state, DOWNLOAD_KIND.MODEL, entry.repoId, variantOf(entry)),
      ),
    ),
  );
  const [measured, setMeasured] = useState<Record<string, number>>({});
  const transferred = inFlight.map((entry, i) => {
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
  const progress = useMemo<StagedDownloadProgress | null>(
    () => (totalBytes > 0 ? { downloadedBytes, totalBytes, plan } : null),
    [downloadedBytes, totalBytes, plan],
  );

  return { stage, remaining: queue, staging, progress };
}
