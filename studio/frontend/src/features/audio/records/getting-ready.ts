// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useRef, useState } from "react";

import { pickLabel } from "../page-models";
import { sizeText } from "./starter-models";

export interface GettingReady {
  id: string | null;
  since: number;
  opening: boolean;
  share: number | null;
  line: string;
  onStop: (() => void) | null;
}

export interface ModelDownload {
  repoId: string;
  progress: {
    downloadedBytes: number;
    totalBytes: number;
    etaSeconds: number;
  } | null;
}

const GAP_MS = 700;

export function timeLeft(seconds: number): string {
  if (!(seconds > 0)) return "";
  if (seconds < 50) return "less than a minute left";
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `about ${minutes} minute${minutes === 1 ? "" : "s"} left`;
  const hours = Math.round(minutes / 60);
  return `about ${hours} hour${hours === 1 ? "" : "s"} left`;
}

export function downloadLine(progress: ModelDownload["progress"]): string {
  if (!progress || progress.downloadedBytes <= 0) return "Starting the download";
  const { downloadedBytes: done, totalBytes: total, etaSeconds } = progress;
  const [amount, unit] = sizeText(total).split(" ");
  const so = sizeText(done).split(" ");
  const size = so[1] === unit ? `${so[0]} of ${amount} ${unit}` : `${so.join(" ")} of ${amount} ${unit}`;
  return [size, timeLeft(etaSeconds)].filter(Boolean).join(", ");
}

export function useGettingReady({
  loading,
  download,
  onStop,
  onStopOpening = null,
}: {
  loading: boolean;
  download: ModelDownload | null;
  onStop: () => void;
  onStopOpening?: (() => void) | null;
}): [GettingReady | null, (id: string, work: Promise<unknown>) => void] {
  const [start, setStart] = useState<{ id: string | null; since: number } | null>(null);
  const [asking, setAsking] = useState(0);
  const going = asking > 0 || loading || download !== null;
  const opened = useRef(false);
  if (loading) opened.current = true;
  useEffect(() => {
    if (going) {
      setStart((now) => now ?? { id: null, since: Date.now() });
      return;
    }
    const timer = setTimeout(
      () => {
        opened.current = false;
        setStart(null);
      },
      opened.current ? 0 : GAP_MS,
    );
    return () => clearTimeout(timer);
  }, [going]);
  const begin = useCallback((id: string, work: Promise<unknown>) => {
    setStart({ id, since: Date.now() });
    setAsking((n) => n + 1);
    const done = () => setAsking((n) => n - 1);
    void work.then(done, done);
  }, []);
  if (!start || (!going && opened.current)) return [null, begin];
  const progress = download?.progress ?? null;
  return [
    {
      id: download?.repoId ?? start.id,
      since: start.since,
      opening: loading,
      share: loading
        ? null
        : progress && progress.totalBytes > 0
          ? Math.min(1, progress.downloadedBytes / progress.totalBytes)
          : 0,
      line: loading
        ? "Opening it. This takes a few seconds."
        : download
          ? downloadLine(progress)
          : "Looking it up",
      onStop: loading ? onStopOpening : download ? onStop : null,
    },
    begin,
  ];
}

export const modelLabel = (id: string | null) =>
  id ? pickLabel(id.split("/").pop() ?? id) : null;
