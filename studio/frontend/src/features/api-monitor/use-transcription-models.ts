// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type LoadedModelEntry,
  describeSttStatus,
  readSttResidency,
  sameLoadedModels,
  withPendingLoads,
} from "@/features/loaded-models";
import { subscribeModelLifecycle } from "@/lib/model-lifecycle-events";
import { createWakeDedupe } from "@/lib/wake-dedupe";
import { useEffect, useState } from "react";

const POLL_INTERVAL_MS = 5000;
const NO_MODELS: LoadedModelEntry[] = [];

export function useTranscriptionModels() {
  const [polled, setPolled] = useState(NO_MODELS);
  const [checking, setChecking] = useState(true);
  const [pending, setPending] = useState<{
    model: string | null;
    settled: boolean;
  }>();

  useEffect(() => {
    const controller = new AbortController();
    let reading = false;
    let refreshQueued = false;

    const refresh = () => {
      if (reading) {
        refreshQueued = true;
        return;
      }
      void poll();
    };

    async function poll(): Promise<void> {
      if (controller.signal.aborted || reading || document.hidden) return;

      reading = true;
      try {
        const next = await readSttResidency(controller.signal)
          .then((status) => status && describeSttStatus(status))
          .catch(() => null);
        // A lifecycle change can make a snapshot stale before it reaches us.
        if (controller.signal.aborted || refreshQueued) return;

        setChecking(next === null);
        if (next === null) return;

        setPolled((current) =>
          sameLoadedModels(current, next) ? current : next,
        );
        // Keep a settled notice until a readable snapshot can replace it.
        setPending((current) => (current?.settled ? undefined : current));
      } finally {
        reading = false;
        if (refreshQueued) {
          refreshQueued = false;
          void poll();
        }
      }
    }

    const unsubscribe = subscribeModelLifecycle(({ runtime, loading, model }) => {
      if (runtime !== "stt") return;
      if (loading) {
        // The notice arrives before the POST can update the status endpoint.
        setPending({ model, settled: false });
        return;
      }
      setPending((current) =>
        current && !current.settled ? { ...current, settled: true } : current,
      );
      refresh();
    });
    const isFreshWake = createWakeDedupe();
    const onWake = () => {
      if (!document.hidden && isFreshWake()) refresh();
    };
    window.addEventListener("focus", onWake);
    document.addEventListener("visibilitychange", onWake);
    // Visibility only skips the read. The next interval remains scheduled.
    const timer = window.setInterval(() => void poll(), POLL_INTERVAL_MS);
    void poll();
    return () => {
      controller.abort();
      unsubscribe();
      window.removeEventListener("focus", onWake);
      document.removeEventListener("visibilitychange", onWake);
      window.clearInterval(timer);
    };
  }, []);

  const models = pending
    ? withPendingLoads(polled, new Map([["stt", pending.model]]))
    : polled;
  return { models, checking, confirmingLoad: pending?.settled ?? false };
}
