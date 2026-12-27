// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";

import { toast } from "@/lib/toast";

import { DOWNLOAD_KIND } from "./constants";
import { downloadDirForRequest } from "./download-location";
import { downloadManager } from "./download-manager-controller";
import {
  scopedDownloadInventoryKind,
  scopedVariant,
} from "./download-manager-types";
import {
  publishStagedQueue,
  useStagedDownloadQueues,
} from "./staged-download-queue";
import { stagedEntryTransferredBytes } from "./staged-download-progress";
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

function entryKey(entry: StagedDownloadEntry): string {
  return entry.ggufVariant
    ? `${entry.repoId}|${entry.ggufVariant}`
    : `${entry.repoId}|${[...entry.files].sort().join(",")}`;
}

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

  const activeVariant = current
    ? (current.ggufVariant ?? scopedVariant(scopeId))
    : null;

  const advance = useCallback(() => {
    setQueue((rest) => {
      const remaining = (rest ?? []).slice(1);
      if (remaining.length > 0) return remaining;
      return null;
    });
  }, []);

  // Scoped picks share the "@scope" variant, so key by entry and generation.
  const inFlight = useRef<{ key: string; generation: number } | null>(null);
  const generation = useRef(0);
  const noticedGeneration = useRef<number | null>(null);
  const isOurs = (variant: string | null | undefined) =>
    (variant ?? null) === activeVariant &&
    current !== null &&
    inFlight.current !== null &&
    inFlight.current.key === entryKey(current) &&
    inFlight.current.generation === generation.current;

  const job = useRepoDownload({
    kind: DOWNLOAD_KIND.MODEL,
    repoId: current?.repoId ?? "__staged_download_idle__",
    activeVariant,
    // Listeners are per repo; sibling variants must not advance the queue.
    onComplete: (variant) => {
      if (!isOurs(variant)) return;
      inFlight.current = null;
      const remaining = (queue ?? []).slice(1);
      advance();
      if (remaining.length === 0) onReady();
    },
    onError: (variant) => {
      if (!isOurs(variant)) return;
      inFlight.current = null;
      setQueue(null);
      onCancelled?.();
    },
    onCancelled: (variant) => {
      if (!isOurs(variant)) return;
      inFlight.current = null;
      setQueue(null);
      onCancelled?.();
    },
  });

  const onCancelledRef = useRef(onCancelled);
  onCancelledRef.current = onCancelled;
  const onResetRef = useRef(onReset);
  useEffect(() => {
    onResetRef.current = onReset;
  });
  const queueRef = useRef(queue);
  useEffect(() => {
    queueRef.current = queue;
  });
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
        inFlight.current = null;
        setQueue(null);
        onResetRef.current?.();
      }),
    [],
  );
  useEffect(() => {
    if (!current) return;
    let active = true;
    const started = { key: entryKey(current), generation: generation.current };
    // Set before the request, so an immediate cancel hits this plan.
    inFlight.current = started;
    const laterEntry = noticedGeneration.current === generation.current;
    noticedGeneration.current = generation.current;
    void (async () => {
      const outcome = await downloadManager.requestStart(
        current.ggufVariant
          ? {
              kind: DOWNLOAD_KIND.MODEL,
              repoId: current.repoId,
              variant: current.ggufVariant,
              expectedBytes: current.bytes,
              skipXetNotice: laterEntry,
              downloadDir: current.downloadDir,
            }
          : {
              kind: DOWNLOAD_KIND.MODEL,
              repoId: current.repoId,
              variant: activeVariant,
              inventoryKind: scopedDownloadInventoryKind(current.files),
              expectedBytes: current.bytes,
              scopeId,
              files: current.files,
              checkpoint: current.checkpoint,
              skipXetNotice: laterEntry,
              downloadDir: current.downloadDir,
            },
      );
      if (!active) return;
      if (outcome === "started") return;
      if (inFlight.current === started) inFlight.current = null;
      if (outcome === "error") {
        toast.error("Could not start the download", {
          description: "Check the connection, then select the model again.",
        });
      } else if (outcome === "conflict") {
        toast.info("Resume this download from Models", {
          description:
            "An earlier partial download used a different transport. Open the Model hub tab to resume or restart it.",
        });
      } else if (outcome === "busy") {
        toast.info("Download already in progress", {
          description:
            "Reselect this model once the running download finishes to load it.",
        });
      }
      setQueue(null);
      onCancelledRef.current?.();
    })();
    return () => {
      active = false;
    };
  }, [current, activeVariant, scopeId]);

  const stage = useCallback((entries: StagedDownloadEntry[]): number => {
    generation.current += 1;
    inFlight.current = null;
    const downloadDir = downloadDirForRequest() ?? null;
    setQueue(
      entries.length > 0
        ? entries.map((entry) => ({ downloadDir, ...entry }))
        : null,
    );
    setStaged({
      bytes: entries.reduce((sum, entry) => sum + Math.max(0, entry.bytes), 0),
      plan: generation.current,
    });
    return generation.current;
  }, []);

  const remainingBytes = (queue ?? []).reduce((sum, entry) => sum + Math.max(0, entry.bytes), 0);
  const [lastMeasured, setLastMeasured] = useState<{
    entry: StagedDownloadEntry | null;
    bytes: number;
  }>({ entry: null, bytes: 0 });
  const previousBytes = current && lastMeasured.entry === current ? lastMeasured.bytes : 0;
  const currentBytes = current
    ? stagedEntryTransferredBytes(current.bytes, job.progress, previousBytes)
    : 0;
  if (
    current &&
    job.progress &&
    job.progress.measuredTransfer !== false &&
    (lastMeasured.entry !== current || lastMeasured.bytes !== currentBytes)
  ) {
    setLastMeasured({ entry: current, bytes: currentBytes });
  }
  const downloadedBytes = queue ? Math.max(0, staged.bytes - remainingBytes) + currentBytes : 0;
  const totalBytes = queue ? staged.bytes : 0;
  const plan = staged.plan;
  const progress = useMemo<StagedDownloadProgress | null>(
    () => (totalBytes > 0 ? { downloadedBytes, totalBytes, plan } : null),
    [downloadedBytes, totalBytes, plan],
  );

  return { stage, remaining: queue, staging: queue !== null, progress };
}
