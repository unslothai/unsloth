// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { AUTH_SESSION_ENDING_EVENT } from "@/features/auth";
import { benchmarkAccountActive } from "@/features/benchmarks/lib/benchmark-account";
import { toast } from "@/lib/toast";
import { useEffect } from "react";
import {
  getBenchmarkStatus,
  streamBenchmarkLogs,
} from "../api/benchmark-api";
import { useBenchmarkRuntimeStore } from "../stores/benchmark-runtime-store";

const STATUS_POLL_INTERVAL_MS = 5000;
const STREAM_RECONNECT_DELAY_MS = 600;

/** Mounted once at the app root: polls /status for phase changes and, while the run panel is
 * up, tails the eval log SSE stream, resuming at the last seq after a drop. */
export function useBenchmarkRuntimeLifecycle(): void {
  useEffect(() => {
    let disposed = false;
    let streamController: AbortController | null = null;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;

    const store = useBenchmarkRuntimeStore;

    const isPanelActive = () => {
      const state = store.getState();
      return state.isRunning || state.phase !== "idle";
    };

    const clearReconnect = () => {
      if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
    };

    const stopStream = () => {
      clearReconnect();
      if (streamController) {
        streamController.abort();
        streamController = null;
      }
      store.getState().setConnected(false);
    };

    const ensureStream = async () => {
      if (
        disposed ||
        !benchmarkAccountActive() ||
        streamController ||
        !isPanelActive()
      ) {
        return;
      }

      clearReconnect();
      const controller = new AbortController();
      streamController = controller;

      try {
        await streamBenchmarkLogs({
          signal: controller.signal,
          since: store.getState().lastSeq,
          onOpen: () => { if (!controller.signal.aborted) store.getState().setConnected(true); },
          onEvent: (event) => {
            if (controller.signal.aborted) return;
            if (benchmarkAccountActive() && event.event === "log" && event.entry) {
              store.getState().appendLog(event.entry, event.id ?? undefined);
            }
          },
        });
      } catch {
        // fetch-level failure: fall through to the reconnect below.
      } finally {
        if (streamController === controller) {
          streamController = null;
        }

        if (
          !disposed &&
          benchmarkAccountActive() &&
          !controller.signal.aborted &&
          isPanelActive()
        ) {
          reconnectTimer = setTimeout(() => {
            void ensureStream();
          }, STREAM_RECONNECT_DELAY_MS);
        }
      }
    };

    let issued = 0;
    let applied = 0;
    const pollStatus = async () => {
      if (!benchmarkAccountActive()) {
        if (isPanelActive()) store.getState().reset();
        return;
      }
      try {
        const poll = ++issued;
        const { runId, ownsRun } = store.getState();
        const status = await getBenchmarkStatus();
        if (disposed || !benchmarkAccountActive()) return;
        const current = store.getState();
        if (poll < applied || current.runId !== runId || (ownsRun && !current.ownsRun)) return;
        applied = poll;
        store.getState().applyBackendStatus(status);
        if (isPanelActive()) {
          void ensureStream();
        }
      } catch {
        // ignore transient status failures
      }
    };

    const unsubscribe = store.subscribe((state, previous) => {
      const active = state.isRunning || state.phase !== "idle";
      const wasActive = previous.isRunning || previous.phase !== "idle";
      if (active === wasActive && state.runId === previous.runId) return;
      // A peer can start again without an intervening idle poll. Replay its own
      // buffer from the start instead of keeping the previous stream's cursor.
      if (wasActive) stopStream();
      if (active) void ensureStream();
    });

    // Signed out, nothing could stop the run, and the next account would see its log.
    const onSignOut = (event: Event) => {
      if (!store.getState().endSession()) return;
      event.preventDefault();
      toast.info("Stopping the eval. Log out again once it finishes.");
    };
    window.addEventListener(AUTH_SESSION_ENDING_EVENT, onSignOut);

    void pollStatus();
    if (isPanelActive()) {
      void ensureStream();
    }

    const statusTimer = setInterval(() => {
      void pollStatus();
    }, STATUS_POLL_INTERVAL_MS);

    return () => {
      disposed = true;
      clearInterval(statusTimer);
      window.removeEventListener(AUTH_SESSION_ENDING_EVENT, onSignOut);
      unsubscribe();
      stopStream();
    };
  }, []);
}
