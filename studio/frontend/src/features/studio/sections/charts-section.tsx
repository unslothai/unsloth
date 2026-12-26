// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { RlMetricPoint, TrainingSeriesPoint } from "@/features/training";
import { type ReactElement, Suspense, lazy, useMemo } from "react";

const ChartsContent = lazy(() =>
  import("./charts-content").then((module) => ({
    default: module.ChartsContent,
  })),
);
const SKELETON_KEYS = [
  "chart-skeleton-1",
  "chart-skeleton-2",
  "chart-skeleton-3",
  "chart-skeleton-4",
];

interface ChartsSectionProps {
  isTraining: boolean;
  evalEnabled: boolean;
  lossHistory: TrainingSeriesPoint[];
  lrHistory: TrainingSeriesPoint[];
  gradNormHistory: TrainingSeriesPoint[];
  evalLossHistory: TrainingSeriesPoint[];
  /** GRPO runs: reward / KL / completion length per step. */
  rlHistory?: RlMetricPoint[];
}

export function ChartsSection({
  isTraining,
  evalEnabled,
  lossHistory,
  lrHistory,
  gradNormHistory,
  evalLossHistory,
  rlHistory,
}: ChartsSectionProps): ReactElement | null {
  // One memo per history, so a step redraws only the charts it changes.
  const lossSeries = useMemo(
    () => lossHistory.map((point) => ({ step: point.step, loss: point.value })),
    [lossHistory],
  );
  const lrSeries = useMemo(
    () => lrHistory.map((point) => ({ step: point.step, lr: point.value })),
    [lrHistory],
  );
  const gradNormSeries = useMemo(
    () =>
      gradNormHistory.map((point) => ({
        step: point.step,
        gradNorm: point.value,
      })),
    [gradNormHistory],
  );
  const evalLossSeries = useMemo(
    () =>
      evalLossHistory.map((point) => ({ step: point.step, loss: point.value })),
    [evalLossHistory],
  );
  const series = {
    lossHistory: lossSeries,
    lrHistory: lrSeries,
    gradNormHistory: gradNormSeries,
    evalLossHistory: evalLossSeries,
  };

  if (
    series.lossHistory.length === 0 &&
    series.lrHistory.length === 0 &&
    series.gradNormHistory.length === 0
  ) {
    return null;
  }

  return (
    <Suspense
      fallback={
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {SKELETON_KEYS.map((key) => (
            <div
              key={key}
              className="h-[calc(280px*var(--ui-space-scale,1))] 4xl:h-[calc(360px*var(--ui-space-scale,1))] rounded-2xl border bg-muted/30 animate-pulse"
            />
          ))}
        </div>
      }
    >
      <ChartsContent
        metrics={series}
        isTraining={isTraining}
        evalEnabled={evalEnabled}
        rlHistory={rlHistory}
      />
    </Suspense>
  );
}
