// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";
import { MONITOR_WINDOWS_MS } from "./live-history.ts";

export const DEFAULT_WINDOW_MS = MONITOR_WINDOWS_MS[1];
export const CUSTOM_WINDOW_MIN_MINUTES = 1;
// Charts redraw every second; longer history costs more than it shows.
export const CUSTOM_WINDOW_MAX_MINUTES = 120;

export function normalizeCustomMinutes(value: unknown): number | null {
  const minutes = typeof value === "string" ? Number(value) : value;
  if (typeof minutes !== "number" || !Number.isFinite(minutes)) {
    return null;
  }
  const whole = Math.round(minutes);
  if (whole < CUSTOM_WINDOW_MIN_MINUTES) {
    return null;
  }
  return Math.min(CUSTOM_WINDOW_MAX_MINUTES, whole);
}

const HOUR_MS = 3_600_000;
/** Drawn from the server's recording, which is off until the owner turns it on. */
export const HISTORY_WINDOWS_MS = [
  HOUR_MS,
  24 * HOUR_MS,
  7 * 24 * HOUR_MS,
  30 * 24 * HOUR_MS,
] as const;

export function monitorWindows(
  customMinutes: number | null,
  withHistory = false,
): number[] {
  const windows: number[] = [
    ...MONITOR_WINDOWS_MS,
    ...(withHistory ? HISTORY_WINDOWS_MS : []),
  ];
  const custom = normalizeCustomMinutes(customMinutes);
  if (custom != null && !windows.includes(custom * 60_000)) {
    windows.push(custom * 60_000);
  }
  return windows.sort((a, b) => a - b);
}

export function retainWindowMs(customMinutes: number | null): number {
  return Math.max(...monitorWindows(customMinutes));
}

export function windowLabel(ms: number): string {
  const minutes = Math.round(ms / 60_000);
  if (minutes >= 2880 && minutes % 1440 === 0) {
    return `${minutes / 1440}d`;
  }
  if (minutes >= 60 && minutes % 60 === 0) {
    return `${minutes / 60}h`;
  }
  return `${minutes}m`;
}

export const PAGE_REFRESH_OPTIONS_MS = [1000, 2000, 5000] as const;
export const DEFAULT_PAGE_REFRESH_MS = PAGE_REFRESH_OPTIONS_MS[0];

export function pageRefreshMs(value: unknown): number {
  return PAGE_REFRESH_OPTIONS_MS.includes(value as never)
    ? (value as number)
    : DEFAULT_PAGE_REFRESH_MS;
}

type MonitorWindowState = {
  customMinutes: number | null;
  windowMs: number;
  refreshMs: number;
  setCustomMinutes: (minutes: number | null) => void;
  setWindowMs: (windowMs: number) => void;
  setRefreshMs: (refreshMs: number) => void;
};

export const useMonitorWindowStore = create<MonitorWindowState>()(
  persist(
    (set) => ({
      customMinutes: null,
      windowMs: DEFAULT_WINDOW_MS,
      refreshMs: DEFAULT_PAGE_REFRESH_MS,
      setCustomMinutes: (minutes) => {
        const customMinutes = normalizeCustomMinutes(minutes);
        set((state) => ({
          customMinutes,
          windowMs:
            customMinutes != null
              ? customMinutes * 60_000
              : monitorWindows(null, true).includes(state.windowMs)
                ? state.windowMs
                : DEFAULT_WINDOW_MS,
        }));
      },
      setWindowMs: (windowMs) => set({ windowMs }),
      setRefreshMs: (refreshMs) => set({ refreshMs: pageRefreshMs(refreshMs) }),
    }),
    { name: "unsloth_monitor_window", version: 1 },
  ),
);

export function selectedWindowMs(
  windowMs: number,
  customMinutes: number | null,
  withHistory = false,
): number {
  return monitorWindows(customMinutes, withHistory).includes(windowMs)
    ? windowMs
    : DEFAULT_WINDOW_MS;
}
