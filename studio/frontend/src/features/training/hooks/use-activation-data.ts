// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import { type ActivationRecord, fetchActivations } from "../api/train-api";

const POLL_INTERVAL_MS = 10_000;

/** Loads a run's snapshots, then polls for newer ones while `live`. Returns a stop function. */
export function pollActivations(
  runId: string,
  live: boolean,
  onRecords: (records: ActivationRecord[]) => void,
  fetchFn: typeof fetchActivations = fetchActivations,
  intervalMs = POLL_INTERVAL_MS,
): () => void {
  let stopped = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let records: ActivationRecord[] = [];
  const tick = async () => {
    try {
      const fresh = await fetchFn(runId, records.at(-1)?.step);
      if (stopped) return;
      records = [...records, ...fresh];
    } catch {
      if (stopped) return;
    }
    onRecords(records);
    if (live) timer = setTimeout(tick, intervalMs);
  };
  void tick();
  return () => {
    stopped = true;
    clearTimeout(timer);
  };
}

export function useActivationData(
  runId: string | null,
  live: boolean,
): { records: ActivationRecord[]; loading: boolean } {
  const [loaded, setLoaded] = useState<{ runId: string; records: ActivationRecord[] } | null>(null);
  useEffect(() => {
    if (runId) return pollActivations(runId, live, (records) => setLoaded({ runId, records }));
  }, [runId, live]);
  const current = loaded?.runId === runId ? loaded : null;
  return { records: current?.records ?? [], loading: runId !== null && current === null };
}
