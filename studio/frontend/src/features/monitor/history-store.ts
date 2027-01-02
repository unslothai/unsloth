// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  authFetch,
  getAuthSessionEpoch,
  getAuthSessionMark,
  useIsAccountOwner,
} from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { useEffect, useState } from "react";
import { create } from "zustand";
import {
  HISTORY_REFRESH_MS,
  type RecordedHistory,
  onBrowserClock,
} from "./recorded-history";
import { repeatLoad } from "./repeat-load";
import { HISTORY_WINDOWS_MS } from "./window-store";

export interface HistoryStatus {
  enabled: boolean;
  step_s: number;
  keep_days: number;
  size_bytes: number;
  oldest_at: number | null;
}

const URL = "/api/system/history";
const TIMEOUT_MS = 10_000;

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const epoch = getAuthSessionEpoch();
  const mark = getAuthSessionMark();
  const cleared = useMonitorHistoryStore.getState().cleared;
  const guard = () => {
    if (epoch !== getAuthSessionEpoch() || mark !== getAuthSessionMark() ||
        cleared !== useMonitorHistoryStore.getState().cleared) {
      throw new DOMException("Monitor history changed", "AbortError");
    }
  };
  const response = await authFetch(`${URL}${path}`, {
    signal: AbortSignal.timeout(TIMEOUT_MS),
    cache: "no-store",
    ...init,
  }, { beforeRetry: guard, retryNetworkErrors: !init?.method });
  if (!response.ok) {
    throw new Error(
      await readFastApiError(response, "Monitor history is unavailable"),
    );
  }
  const data = (await response.json()) as T;
  guard();
  return data;
}

interface HistoryState {
  status: HistoryStatus | null;
  cleared: number;
  refresh: () => Promise<void>;
  setEnabled: (enabled: boolean) => Promise<void>;
  clear: () => Promise<void>;
}

export const useMonitorHistoryStore = create<HistoryState>((set) => ({
  status: null,
  cleared: 0,
  refresh: async () => set({ status: await request("/settings") }),
  setEnabled: async (enabled) =>
    set({
      status: await request("/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled }),
      }),
    }),
  clear: async () => {
    const status = await request<HistoryStatus>("", { method: "DELETE" });
    set((state) => ({ status, cleared: state.cleared + 1 }));
  },
}));

export function useKnownHistoryStatus(): HistoryStatus | null {
  const isOwner = useIsAccountOwner();
  const status = useMonitorHistoryStore((state) => state.status);
  return isOwner ? status : null;
}

export function useHistoryStatus(): HistoryStatus | null {
  const isOwner = useIsAccountOwner();
  const cleared = useMonitorHistoryStore((state) => state.cleared);
  useEffect(() => {
    if (isOwner) {
      void useMonitorHistoryStore
        .getState()
        .refresh()
        .catch(() => undefined);
    }
  }, [isOwner, cleared]);
  return useKnownHistoryStatus();
}

export function historyAvailable(status: HistoryStatus | null): boolean {
  return status !== null && (status.enabled || status.oldest_at !== null);
}

function isHistoryWindow(windowMs: number): boolean {
  return (HISTORY_WINDOWS_MS as readonly number[]).includes(windowMs);
}

export function useRecordedHistory(
  windowMs: number,
  available: boolean,
  { paused, hidden, pausedAt }: { paused: boolean; hidden: boolean; pausedAt?: number },
): RecordedHistory | null {
  const cleared = useMonitorHistoryStore((state) => state.cleared);
  const [loaded, setLoaded] = useState<{
    windowMs: number;
    cleared: number;
    history: RecordedHistory;
  } | null>(null);
  const current =
    loaded?.windowMs === windowMs && loaded.cleared === cleared ? loaded : null;
  const held = paused && current !== null;
  useEffect(() => {
    if (!available || hidden || held) {
      return;
    }
    const long = isHistoryWindow(windowMs);
    const points = long ? 400 : 720;
    const { load, stop } = repeatLoad({
      fetch: async () =>
        onBrowserClock(
          await request<RecordedHistory>(
            `?window_s=${windowMs / 1000}&points=${points}`,
          ),
          Date.now(),
          pausedAt,
        ),
      onLoaded: (history) => setLoaded({ windowMs, cleared, history }),
      repeatMs: long ? HISTORY_REFRESH_MS : null,
      once: paused,
      hidden: () => document.hidden,
    });
    load();
    document.addEventListener("visibilitychange", load);
    return () => {
      stop();
      document.removeEventListener("visibilitychange", load);
    };
  }, [windowMs, available, paused, hidden, held, cleared, pausedAt]);
  return available ? (current?.history ?? null) : null;
}
