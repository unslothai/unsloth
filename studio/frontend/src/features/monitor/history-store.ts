// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch, useIsAccountOwner } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { useEffect, useState } from "react";
import { create } from "zustand";
import {
  HISTORY_REFRESH_MS,
  type RecordedHistory,
  onBrowserClock,
} from "./recorded-history";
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
  const response = await authFetch(`${URL}${path}`, {
    signal: AbortSignal.timeout(TIMEOUT_MS),
    ...init,
  });
  if (!response.ok) {
    throw new Error(
      await readFastApiError(response, "Monitor history is unavailable"),
    );
  }
  return (await response.json()) as T;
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

export function useHistoryStatus(): HistoryStatus | null {
  const isOwner = useIsAccountOwner();
  const status = useMonitorHistoryStore((state) => state.status);
  useEffect(() => {
    if (isOwner) {
      void useMonitorHistoryStore
        .getState()
        .refresh()
        .catch(() => undefined);
    }
  }, [isOwner]);
  return isOwner ? status : null;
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
  paused: boolean,
): RecordedHistory | null {
  const cleared = useMonitorHistoryStore((state) => state.cleared);
  const [loaded, setLoaded] = useState<{
    windowMs: number;
    cleared: number;
    history: RecordedHistory;
  } | null>(null);
  useEffect(() => {
    if (!available || paused) {
      return;
    }
    let live = true;
    let timer: number | undefined;
    const long = isHistoryWindow(windowMs);
    const load = async (): Promise<void> => {
      window.clearTimeout(timer);
      if (document.hidden) {
        return;
      }
      let wait = HISTORY_REFRESH_MS;
      try {
        const points = long ? 400 : 720;
        const history = onBrowserClock(
          await request<RecordedHistory>(
            `?window_s=${windowMs / 1000}&points=${points}`,
          ),
          Date.now(),
        );
        if (!live) {
          return;
        }
        setLoaded({ windowMs, cleared, history });
        wait = Math.min(wait, history.bucket_s * 1000);
      } catch {
        // Keep the last answer.
      }
      if (live && long) {
        timer = window.setTimeout(() => void load(), wait);
      }
    };
    const onVisibility = () => void load();
    void load();
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      live = false;
      window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [windowMs, available, paused, cleared]);
  return available &&
    loaded?.windowMs === windowMs &&
    loaded.cleared === cleared
    ? loaded.history
    : null;
}
