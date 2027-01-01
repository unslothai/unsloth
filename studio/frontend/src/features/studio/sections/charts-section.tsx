// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { RlMetricPoint, TrainingSeriesPoint } from "@/features/training";
import { type ReactElement, Suspense, lazy, useMemo, useState } from "react";
import { createRowAppender } from "./charts/append-rows";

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

const lossRows = () =>
  createRowAppender(({ step, value }: TrainingSeriesPoint) => ({
    step,
    loss: value,
  }));
const lrRows = () =>
  createRowAppender(({ step, value }: TrainingSeriesPoint) => ({
    step,
    lr: value,
  }));
const gradNormRows = () =>
  createRowAppender(({ step, value }: TrainingSeriesPoint) => ({
    step,
    gradNorm: value,
  }));

interface ChartsSectionProps {
  isTraining: boolean;
  evalEnabled: boolean;
  lossHistory: TrainingSeriesPoint[];
  lrHistory: TrainingSeriesPoint[];
  gradNormHistory: TrainingSeriesPoint[];
  evalLossHistory: TrainingSeriesPoint[];
  /** GRPO: reward / KL / completion length per step. */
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
  // One memo per history: a step redraws only charts it changes.
  const [appendLoss] = useState(lossRows);
  const [appendLr] = useState(lrRows);
  const [appendGradNorm] = useState(gradNormRows);
  const [appendEvalLoss] = useState(lossRows);
  const lossSeries = useMemo(
    () => appendLoss(lossHistory),
    [appendLoss, lossHistory],
  );
  const lrSeries = useMemo(() => appendLr(lrHistory), [appendLr, lrHistory]);
  const gradNormSeries = useMemo(
    () => appendGradNorm(gradNormHistory),
    [appendGradNorm, gradNormHistory],
  );
  const evalLossSeries = useMemo(
    () => appendEvalLoss(evalLossHistory),
    [appendEvalLoss, evalLossHistory],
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
