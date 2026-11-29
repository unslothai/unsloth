// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TrainingSeriesPoint } from "@/features/training";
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
  currentStep: number;
  totalSteps: number;
  isTraining: boolean;
  evalEnabled: boolean;
  lossHistory: TrainingSeriesPoint[];
  lrHistory: TrainingSeriesPoint[];
  gradNormHistory: TrainingSeriesPoint[];
  evalLossHistory: TrainingSeriesPoint[];
  chosenRewardsHistory?: TrainingSeriesPoint[];
  rejectedRewardsHistory?: TrainingSeriesPoint[];
  rewardMarginsHistory?: TrainingSeriesPoint[];
  rewardAccuraciesHistory?: TrainingSeriesPoint[];
}

export function ChartsSection({
  currentStep,
  totalSteps,
  isTraining,
  evalEnabled,
  lossHistory,
  lrHistory,
  gradNormHistory,
  evalLossHistory,
  chosenRewardsHistory = [],
  rejectedRewardsHistory = [],
  rewardMarginsHistory = [],
  rewardAccuraciesHistory = [],
}: ChartsSectionProps): ReactElement | null {
  const series = useMemo(
    () => ({
      currentStep,
      totalSteps,
      lossHistory: lossHistory.map((point) => ({
        step: point.step,
        loss: point.value,
      })),
      lrHistory: lrHistory.map((point) => ({
        step: point.step,
        lr: point.value,
      })),
      gradNormHistory: gradNormHistory.map((point) => ({
        step: point.step,
        gradNorm: point.value,
      })),
      evalLossHistory: evalLossHistory.map((point) => ({
        step: point.step,
        loss: point.value,
      })),
      chosenRewardsHistory: chosenRewardsHistory.map((point) => ({
        step: point.step,
        chosenRewards: point.value,
      })),
      rejectedRewardsHistory: rejectedRewardsHistory.map((point) => ({
        step: point.step,
        rejectedRewards: point.value,
      })),
      rewardMarginsHistory: rewardMarginsHistory.map((point) => ({
        step: point.step,
        rewardMargins: point.value,
      })),
      rewardAccuraciesHistory: rewardAccuraciesHistory.map((point) => ({
        step: point.step,
        rewardAccuracies: point.value,
      })),
    }),
    [
      chosenRewardsHistory,
      currentStep,
      evalLossHistory,
      gradNormHistory,
      lossHistory,
      lrHistory,
      rejectedRewardsHistory,
      rewardAccuraciesHistory,
      rewardMarginsHistory,
      totalSteps,
    ],
  );

  if (
    series.lossHistory.length === 0 &&
    series.lrHistory.length === 0 &&
    series.gradNormHistory.length === 0 &&
    series.chosenRewardsHistory.length === 0 &&
    series.rejectedRewardsHistory.length === 0 &&
    series.rewardMarginsHistory.length === 0 &&
    series.rewardAccuraciesHistory.length === 0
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
      <ChartsContent metrics={series} isTraining={isTraining} evalEnabled={evalEnabled} />
    </Suspense>
  );
}
