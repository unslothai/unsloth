// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";

import {
  MONITOR_DETAIL_METRICS,
  type MonitorDetailMetric,
  selectedDetailMetrics,
} from "@/components/monitor-details";
import {
  DEFAULT_MONITOR_REFRESH_MS,
  monitorRefreshMs,
} from "@/components/monitor-refresh";

interface MonitorOverlayState {
  isOpen: boolean;
  showDetails: boolean;
  showSpeed: boolean;
  setShowSpeed: (show: boolean) => void;
  detailMetrics: MonitorDetailMetric[];
  refreshMs: number;
  setIsOpen: (open: boolean) => void;
  setShowDetails: (show: boolean) => void;
  showUnslothShare: boolean;
  setShowUnslothShare: (show: boolean) => void;
  showModelBreakdown: boolean;
  setShowModelBreakdown: (show: boolean) => void;
  setDetailMetric: (metric: MonitorDetailMetric, on: boolean) => void;
  setRefreshMs: (ms: number) => void;
  dismissedDropouts: string[];
  dismissDropout: (key: string) => void;
}

export const useMonitorOverlayStore = create<MonitorOverlayState>()(
  persist(
    (set) => ({
      isOpen: false,
      showDetails: true,
      showSpeed: true,
      showUnslothShare: false,
      showModelBreakdown: false,
      detailMetrics: [...MONITOR_DETAIL_METRICS],
      refreshMs: DEFAULT_MONITOR_REFRESH_MS,
      setIsOpen: (isOpen) => set({ isOpen }),
      setShowSpeed: (showSpeed) => set({ showSpeed }),
      setShowDetails: (showDetails) => set({ showDetails }),
      setShowUnslothShare: (showUnslothShare) => set({ showUnslothShare }),
      setShowModelBreakdown: (showModelBreakdown) => set({ showModelBreakdown }),
      setDetailMetric: (metric, on) =>
        set((state) => {
          const current = selectedDetailMetrics(state.detailMetrics);
          return {
            detailMetrics: MONITOR_DETAIL_METRICS.filter((m) =>
              m === metric ? on : current.has(m),
            ),
          };
        }),
      setRefreshMs: (ms) => set({ refreshMs: monitorRefreshMs(ms) }),
      dismissedDropouts: [],
      dismissDropout: (key) =>
        set((state) => ({ dismissedDropouts: [...state.dismissedDropouts, key].slice(-20) })),
    }),
    {
      name: "unsloth_monitor_overlay",
      version: 1,
      // Version 0 saved the old "off" default for everyone.
      migrate: (stored) => ({ ...(stored as MonitorOverlayState), showDetails: true }),
    }
  )
);
