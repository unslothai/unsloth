// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";
import { MONITOR_WINDOWS_MS } from "./live-history.ts";

export const DEFAULT_WINDOW_MS = MONITOR_WINDOWS_MS[1];
export const CUSTOM_WINDOW_MIN_MINUTES = 1;
// Charts redraw every second; past two hours the history costs more than it shows.
export const CUSTOM_WINDOW_MAX_MINUTES = 120;

/** Whole minutes in range, or null for no custom window. */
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

/** The picker's windows: the presets plus the custom one when it adds a new length. */
export function monitorWindows(customMinutes: number | null): number[] {
  const windows: number[] = [...MONITOR_WINDOWS_MS];
  const custom = normalizeCustomMinutes(customMinutes);
  if (custom != null && !windows.includes(custom * 60_000)) {
    windows.push(custom * 60_000);
    windows.sort((a, b) => a - b);
  }
  return windows;
}

/** Longest window the picker offers, so history keeps enough samples for it. */
export function retainWindowMs(customMinutes: number | null): number {
  return Math.max(...monitorWindows(customMinutes));
}

export function windowLabel(ms: number): string {
  const minutes = Math.round(ms / 60_000);
  if (minutes >= 60 && minutes % 60 === 0) {
    return `${minutes / 60}h`;
  }
  return `${minutes}m`;
}

type MonitorWindowState = {
  customMinutes: number | null;
  windowMs: number;
  setCustomMinutes: (minutes: number | null) => void;
  setWindowMs: (windowMs: number) => void;
};

export const useMonitorWindowStore = create<MonitorWindowState>()(
  persist(
    (set) => ({
      customMinutes: null,
      windowMs: DEFAULT_WINDOW_MS,
      setCustomMinutes: (minutes) => {
        const customMinutes = normalizeCustomMinutes(minutes);
        set((state) => ({
          customMinutes,
          // A new custom length is what the user wants to look at next.
          windowMs:
            customMinutes != null
              ? customMinutes * 60_000
              : monitorWindows(null).includes(state.windowMs)
                ? state.windowMs
                : DEFAULT_WINDOW_MS,
        }));
      },
      setWindowMs: (windowMs) => set({ windowMs }),
    }),
    { name: "unsloth_monitor_window", version: 1 },
  ),
);

/** The selected window, falling back when a saved custom one was removed. */
export function selectedWindowMs(
  windowMs: number,
  customMinutes: number | null,
): number {
  return monitorWindows(customMinutes).includes(windowMs)
    ? windowMs
    : DEFAULT_WINDOW_MS;
}
