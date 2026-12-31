// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { type AxisInput, NOTHING } from "./compare-axes.ts";

export interface GridResult {
  title: string;
  url: string;
  blob: Blob;
  width: number;
  height: number;
}

interface CompareState {
  enabled: boolean;
  axes: AxisInput[];
  legend: boolean;
  keepRandom: boolean;
  margin: number;
  running: { done: number; cells: number } | null;
  grids: GridResult[];
  open: boolean;
}

/** Outside the panel, which unmounts while its cells still render. */
export const useCompareStore = create<CompareState>(() => ({
  enabled: false,
  axes: [
    { axisId: "steps", text: "" },
    { axisId: NOTHING, text: "" },
    { axisId: NOTHING, text: "" },
  ],
  legend: true,
  keepRandom: false,
  margin: 0,
  running: null,
  grids: [],
  open: false,
}));

export const cellDone = () =>
  useCompareStore.setState(({ running }) => ({ running: running && { ...running, done: running.done + 1 } }));

export function keepGrids(grids: GridResult[]) {
  for (const { url } of useCompareStore.getState().grids) URL.revokeObjectURL(url);
  useCompareStore.setState({ grids });
}
