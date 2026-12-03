// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { fetchSttStatus } from "@/features/chat";
import {
  type LoadedModelEntry,
  describeSttStatus,
  sameLoadedModels,
} from "@/features/loaded-models";
import { useEffect, useState } from "react";

const POLL_INTERVAL_MS = 5000;
const REQUEST_TIMEOUT_MS = 10000;

export function useTranscriptionModels(): LoadedModelEntry[] {
  const [models, setModels] = useState<LoadedModelEntry[]>([]);

  useEffect(() => {
    let disposed = false;
    let nextPoll: number | undefined;
    let request: AbortController | undefined;

    async function poll(): Promise<void> {
      if (!document.hidden) {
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
          if (!disposed) {
            const loaded = describeSttStatus(status).filter(
              (model) => !model.loading,
            );
            setModels((current) =>
              sameLoadedModels(current, loaded) ? current : loaded,
            );
          }
        } catch {
          // A failed status read does not mean the model unloaded.
        } finally {
          window.clearTimeout(timeout);
          request = undefined;
        }
      }
      if (!disposed) {
        nextPoll = window.setTimeout(() => void poll(), POLL_INTERVAL_MS);
      }
    }

    void poll();
    return () => {
      disposed = true;
      request?.abort();
      window.clearTimeout(nextPoll);
    };
  }, []);

  return models;
}
