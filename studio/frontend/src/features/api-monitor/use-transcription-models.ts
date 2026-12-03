// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { fetchSttStatus } from "@/features/chat";
import {
  type LoadedModelEntry,
  describeSttStatus,
  sameLoadedModels,
  withPendingLoads,
} from "@/features/loaded-models";
import { subscribeModelLifecycle } from "@/lib/model-lifecycle-events";
import { createWakeDedupe } from "@/lib/wake-dedupe";
import { useEffect, useState } from "react";

const POLL_INTERVAL_MS = 5000;
const REQUEST_TIMEOUT_MS = 10000;
const NO_MODELS: LoadedModelEntry[] = [];

export function useTranscriptionModels() {
  const [polled, setPolled] = useState<LoadedModelEntry[] | null>(null);
  const [pendingModel, setPendingModel] = useState<string | null>();

  useEffect(() => {
    let disposed = false;
    let nextPoll: number | undefined;
    let request: AbortController | undefined;

    let refreshQueued = false;
    let loadPending = false;

    async function poll(): Promise<void> {
      if (disposed || document.hidden) return;
      if (request) {
        refreshQueued = true;
        return;
      }
      window.clearTimeout(nextPoll);
      const controller = new AbortController();
      request = controller;
      const timeout = window.setTimeout(
        () => controller.abort(),
        REQUEST_TIMEOUT_MS,
      );
      try {
        const status = await fetchSttStatus(
          undefined,
          undefined,
          controller.signal,
        );
        // A lifecycle change can make a snapshot stale before it reaches us.
        if (!disposed && !refreshQueued) {
          const next = describeSttStatus(status);
          setPolled((current) =>
            current && sameLoadedModels(current, next) ? current : next,
          );
          if (!loadPending) setPendingModel(undefined);
        }
      } catch {
        // Keep the last known rows when the status endpoint cannot answer.
        if (!disposed && !refreshQueued) {
          setPolled((current) => current ?? NO_MODELS);
        }
      } finally {
        window.clearTimeout(timeout);
        request = undefined;
        if (!disposed) {
          if (refreshQueued) {
            refreshQueued = false;
            void poll();
          } else {
            nextPoll = window.setTimeout(() => void poll(), POLL_INTERVAL_MS);
          }
        }
      }
    }

    const unsubscribe = subscribeModelLifecycle(({ runtime, loading, model }) => {
      if (runtime !== "stt") return;
      loadPending = loading;
      // The notice arrives before the POST can update the status endpoint.
      if (loading) setPendingModel(model);
      else void poll();
    });
    const isFreshWake = createWakeDedupe();
    const onWake = () => {
      if (!document.hidden && isFreshWake()) void poll();
    };
    window.addEventListener("focus", onWake);
    document.addEventListener("visibilitychange", onWake);
    void poll();
    return () => {
      disposed = true;
      unsubscribe();
      window.removeEventListener("focus", onWake);
      document.removeEventListener("visibilitychange", onWake);
      request?.abort();
      window.clearTimeout(nextPoll);
    };
  }, []);

  const rows = polled ?? NO_MODELS;
  const models =
    pendingModel === undefined
      ? rows
      : withPendingLoads(rows, new Map([["stt", pendingModel]]));
  return { models, checking: polled === null };
}
