// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactElement, useEffect, useMemo, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { useChartPreferencesStore } from "./charts/chart-preferences-store";
import { EvalLossChartCard } from "./charts/eval-loss-chart-card";
import { GradNormChartCard } from "./charts/grad-norm-chart-card";
import { LearningRateChartCard } from "./charts/learning-rate-chart-card";
import { RlMetricsChartCard } from "./charts/rl-metrics-chart-card";
import { TrainingLossChartCard } from "./charts/training-loss-chart-card";
import type { TrainingChartSeries } from "./charts/types";
import type { RlMetricPoint } from "@/features/training";
import { type TranslationKey, useT } from "@/i18n";
import {
  MAX_RENDER_POINTS,
  applyOutlierCap,
  buildStepTicks,
  buildYDomain,
  clamp,
  compressSeries,
  ema,
  toLog1p,
} from "./charts/utils";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { ArrowExpandDiagonal01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

// ── Expandable chart wrapper ────────────────────────────────────────────────
// Shows the chart normally; a hover-reveal button opens it full-width in a
// Dialog so the user can inspect detail without scrolling or zooming.

function ExpandableChartCard({
  title,
  chart,
}: {
  title: string;
  chart: () => ReactElement;
}): ReactElement {
  const t = useT();
  const [open, setOpen] = useState(false);
  return (
    <div className="relative h-full">
      {chart()}
      {/* Expand button — always subtly visible, full opacity on hover */}
      <button
        type="button"
        onClick={() => setOpen(true)}
        className="absolute right-2 top-2 z-10 rounded p-1 text-muted-foreground opacity-40 transition-opacity hover:opacity-100 hover:bg-muted/60 hover:text-foreground focus:opacity-100"
        title={t("studio.charts.expandChart")}
        aria-label={t("studio.charts.expandNamedChart", { title })}
      >
        <HugeiconsIcon icon={ArrowExpandDiagonal01Icon} className="size-3.5" />
      </button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="w-[90vw] max-w-none sm:max-w-none">
          <DialogHeader>
            <DialogTitle>{title}</DialogTitle>
          </DialogHeader>
          <div className="mt-2 aspect-video w-full max-h-[calc(100svh-8rem)] [&_[data-slot=chart]]:h-full">{chart()}</div>
        </DialogContent>
      </Dialog>
    </div>
  );
}

type LossDisplayPoint = {
  step: number;
  displayLoss: number;
  displaySmoothed: number;
};

function isStepVisible(step: number, domain: [number, number]): boolean {
  return step >= domain[0] && step <= domain[1];
}

function collectLossValues(
  data: LossDisplayPoint[],
  domain: [number, number],
  options: { includeRaw: boolean; includeSmoothed: boolean },
): number[] {
  const values: number[] = [];

  for (const point of data) {
    if (!isStepVisible(point.step, domain)) {
      continue;
    }

    if (options.includeRaw && Number.isFinite(point.displayLoss)) {
      values.push(point.displayLoss);
    }

    if (options.includeSmoothed && Number.isFinite(point.displaySmoothed)) {
      values.push(point.displaySmoothed);
    }
  }

  return values;
}

const DUPLICATE_SUFFIX = /_\d+$/;
const REWARD_COLORS = ["#10b981", "#6366f1", "#f59e0b", "#ec4899", "#14b8a6", "#8b5cf6", "#ef4444", "#84cc16"];
const REWARD_NAME_KEYS: Record<string, TranslationKey> = {
  exact_match: "studio.params.grpoRewardExactMatch",
  numeric_match: "studio.params.grpoRewardNumericMatch",
  regex_match: "studio.params.grpoRewardRegexMatch",
  length_penalty: "studio.params.grpoRewardLengthPenalty",
  xml_format: "studio.params.grpoRewardXmlFormat",
};

/** Chart rows for one GRPO metric family; per-reward keys get a CSS-safe prefix. */
function rlChartRows(
  history: readonly RlMetricPoint[],
  pick: (point: RlMetricPoint) => Record<string, number | undefined>,
): Record<string, number>[] {
  const rows: Record<string, number>[] = [];
  for (const point of history) {
    const row: Record<string, number> = { step: point.step };
    let any = false;
    for (const [key, value] of Object.entries(pick(point))) {
      if (typeof value === "number" && Number.isFinite(value)) {
        row[key] = value;
        any = true;
      }
    }
    if (any) {
      rows.push(row);
    }
  }
  return rows;
}

export function ChartsContent({
  metrics,
  isTraining,
  evalEnabled,
  rlHistory = [],
}: {
  metrics: TrainingChartSeries;
  isTraining: boolean;
  evalEnabled: boolean;
  rlHistory?: readonly RlMetricPoint[];
}): ReactElement {
  const t = useT();
  const {
    windowSize,
    smoothing,
    showRaw,
    showSmoothed,
    showAvgLine,
    lossScale,
    lrScale,
    gradScale,
    lossOutlierMode,
    gradOutlierMode,
    lrOutlierMode,
    setAvailableSteps,
  } = useChartPreferencesStore(
    useShallow((state) => ({
      windowSize: state.windowSize,
      smoothing: state.smoothing,
      showRaw: state.showRaw,
      showSmoothed: state.showSmoothed,
      showAvgLine: state.showAvgLine,
      lossScale: state.lossScale,
      lrScale: state.lrScale,
      gradScale: state.gradScale,
      lossOutlierMode: state.lossOutlierMode,
      gradOutlierMode: state.gradOutlierMode,
      lrOutlierMode: state.lrOutlierMode,
      setAvailableSteps: state.setAvailableSteps,
    })),
  );

  const smoothedData = useMemo(
    () =>
      metrics.lossHistory.length > 0 ? ema(metrics.lossHistory, smoothing) : [],
    [metrics.lossHistory, smoothing],
  );

  const reducedLossData = useMemo(
    () => compressSeries(smoothedData, MAX_RENDER_POINTS),
    [smoothedData],
  );
  const reducedGradNormData = useMemo(
    () => compressSeries(metrics.gradNormHistory, MAX_RENDER_POINTS),
    [metrics.gradNormHistory],
  );
  const reducedLrData = useMemo(
    () => compressSeries(metrics.lrHistory, MAX_RENDER_POINTS),
    [metrics.lrHistory],
  );
  const reducedEvalLossData = useMemo(
    () => compressSeries(metrics.evalLossHistory, MAX_RENDER_POINTS),
    [metrics.evalLossHistory],
  );

  const allSteps = useMemo(() => {
    const set = new Set<number>();
    for (const point of metrics.lossHistory) {
      set.add(point.step);
    }
    for (const point of metrics.gradNormHistory) {
      set.add(point.step);
    }
    for (const point of metrics.lrHistory) {
      set.add(point.step);
    }
    return Array.from(set).sort((a, b) => a - b);
  }, [metrics.gradNormHistory, metrics.lossHistory, metrics.lrHistory]);

  useEffect(() => {
    setAvailableSteps(allSteps.length);
  }, [allSteps.length, setAvailableSteps]);

  const stepCount = Math.max(1, allSteps.length);
  const effectiveWindowSize =
    windowSize == null
      ? stepCount
      : clamp(Math.round(windowSize), 1, stepCount);

  const visibleStepDomain = useMemo<[number, number]>(() => {
    if (allSteps.length === 0) {
      return [0, 1];
    }

    const endIndex = allSteps.length - 1;
    const startIndex = Math.max(0, endIndex - effectiveWindowSize + 1);
    const minStep = allSteps[0] ?? 0;
    const startStep = allSteps[startIndex] ?? minStep;
    const endStep = allSteps[endIndex] ?? startStep;

    if (startStep === endStep) {
      return [startStep, startStep + 4];
    }
    if (endStep - startStep < 6) {
      return [Math.max(minStep, endStep - 6), endStep];
    }
    return [startStep, endStep];
  }, [allSteps, effectiveWindowSize]);

  const xAxisTicks = useMemo(
    () => buildStepTicks(visibleStepDomain[0], visibleStepDomain[1]),
    [visibleStepDomain],
  );

  const displayLossData = useMemo(
    () =>
      reducedLossData.map((point) => ({
        ...point,
        displayLoss: lossScale === "log" ? toLog1p(point.loss) : point.loss,
        displaySmoothed:
          lossScale === "log" ? toLog1p(point.smoothed) : point.smoothed,
      })),
    [lossScale, reducedLossData],
  );

  const displayGradData = useMemo(
    () =>
      reducedGradNormData.map((point) => ({
        ...point,
        displayGradNorm:
          gradScale === "log" ? toLog1p(point.gradNorm) : point.gradNorm,
      })),
    [gradScale, reducedGradNormData],
  );

  const displayLrData = useMemo(
    () =>
      reducedLrData.map((point) => ({
        ...point,
        displayLr: lrScale === "log" ? toLog1p(point.lr) : point.lr,
      })),
    [lrScale, reducedLrData],
  );

  const visibleLossDisplayValues = useMemo(() => {
    const visibleValues = collectLossValues(
      displayLossData,
      visibleStepDomain,
      {
        includeRaw: showRaw,
        includeSmoothed: showSmoothed,
      },
    );

    if (visibleValues.length > 0) {
      return visibleValues;
    }

    return collectLossValues(displayLossData, visibleStepDomain, {
      includeRaw: true,
      includeSmoothed: true,
    });
  }, [displayLossData, showRaw, showSmoothed, visibleStepDomain]);

  const visibleGradDisplayValues = useMemo(
    () =>
      displayGradData
        .filter(
          (point) =>
            point.step >= visibleStepDomain[0] &&
            point.step <= visibleStepDomain[1],
        )
        .map((point) => point.displayGradNorm)
        .filter((value) => Number.isFinite(value)),
    [displayGradData, visibleStepDomain],
  );

  const visibleLrDisplayValues = useMemo(
    () =>
      displayLrData
        .filter(
          (point) =>
            point.step >= visibleStepDomain[0] &&
            point.step <= visibleStepDomain[1],
        )
        .map((point) => point.displayLr)
        .filter((value) => Number.isFinite(value)),
    [displayLrData, visibleStepDomain],
  );

  const lossDomain = useMemo(
    () =>
      buildYDomain(applyOutlierCap(visibleLossDisplayValues, lossOutlierMode)),
    [lossOutlierMode, visibleLossDisplayValues],
  );
  const gradDomain = useMemo(
    () =>
      buildYDomain(applyOutlierCap(visibleGradDisplayValues, gradOutlierMode)),
    [gradOutlierMode, visibleGradDisplayValues],
  );
  const lrDomain = useMemo(
    () =>
      buildYDomain(applyOutlierCap(visibleLrDisplayValues, lrOutlierMode), 0),
    [lrOutlierMode, visibleLrDisplayValues],
  );

  const evalLossDomain = useMemo(() => {
    const vals = reducedEvalLossData.map((point) => point.loss);
    return buildYDomain(vals);
  }, [reducedEvalLossData]);

  const evalLossStepTicks = useMemo(() => {
    if (reducedEvalLossData.length < 2) {
      return undefined;
    }
    const min = reducedEvalLossData[0].step;
    const max = reducedEvalLossData[reducedEvalLossData.length - 1].step;
    return buildStepTicks(min, max);
  }, [reducedEvalLossData]);

  const avgRaw =
    metrics.lossHistory.length > 0
      ? +(
          metrics.lossHistory.reduce((sum, point) => sum + point.loss, 0) /
          metrics.lossHistory.length
        ).toFixed(4)
      : 0;
  const avgDisplay = lossScale === "log" ? toLog1p(avgRaw) : avgRaw;

  const rewardNames = useMemo(() => {
    const names = new Set<string>();
    for (const point of rlHistory) {
      for (const name of Object.keys(point.rewards ?? {})) {
        names.add(name);
      }
    }
    return [...names];
  }, [rlHistory]);
  const rewardRows = useMemo(
    () =>
      rlChartRows(rlHistory, (point) => ({
        reward: point.reward,
        eval_reward: point.eval_reward,
        ...Object.fromEntries(
          Object.entries(point.rewards ?? {}).map(([name, value]) => [
            `r_${name}`,
            value,
          ]),
        ),
      })),
    [rlHistory],
  );
  const hasEvalReward = useMemo(
    () => rlHistory.some((point) => typeof point.eval_reward === "number"),
    [rlHistory],
  );
  const klRows = useMemo(
    () => rlChartRows(rlHistory, (point) => ({ kl: point.kl })),
    [rlHistory],
  );
  const lengthRows = useMemo(
    () =>
      rlChartRows(rlHistory, (point) => ({
        completion_length: point.completion_length,
      })),
    [rlHistory],
  );
  const preferenceRows = useMemo(
    () =>
      rlChartRows(rlHistory, (point) => ({
        chosen_reward: point.chosen_reward,
        rejected_reward: point.rejected_reward,
        reward_margin: point.reward_margin,
      })),
    [rlHistory],
  );
  const accuracyRows = useMemo(
    () =>
      rlChartRows(rlHistory, (point) => ({
        reward_accuracy: point.reward_accuracy,
      })),
    [rlHistory],
  );
  const rewardLabel = (name: string): string => {
    const base = name.replace(DUPLICATE_SUFFIX, "");
    const key = REWARD_NAME_KEYS[base];
    const suffix = name.slice(base.length).replace("_", " ");
    return key ? `${t(key)}${suffix}` : name;
  };

  return (
    <div className="grid grid-cols-2 grid-rows-2 gap-4 h-full">
      <ExpandableChartCard
        title={t("studio.charts.trainingLoss")}
        chart={() => (
          <TrainingLossChartCard
            data={displayLossData}
            domain={lossDomain}
            visibleStepDomain={visibleStepDomain}
            xAxisTicks={xAxisTicks}
            avgRaw={avgRaw}
            avgDisplay={avgDisplay}
            showRaw={showRaw}
            showSmoothed={showSmoothed}
            showAvgLine={showAvgLine}
            scale={lossScale}
          />
        )}
      />
      <ExpandableChartCard
        title={t("studio.charts.gradientNorm")}
        chart={() => (
          <GradNormChartCard
            data={displayGradData}
            domain={gradDomain}
            visibleStepDomain={visibleStepDomain}
            xAxisTicks={xAxisTicks}
            scale={gradScale}
          />
        )}
      />
      <ExpandableChartCard
        title={t("studio.charts.learningRate")}
        chart={() => (
          <LearningRateChartCard
            data={displayLrData}
            domain={lrDomain}
            visibleStepDomain={visibleStepDomain}
            xAxisTicks={xAxisTicks}
            scale={lrScale}
          />
        )}
      />
      <ExpandableChartCard
        title={t("studio.charts.evalLoss")}
        chart={() => (
          <EvalLossChartCard
            data={reducedEvalLossData}
            domain={evalLossDomain}
            ticks={evalLossStepTicks}
            isTraining={isTraining}
            evalEnabled={evalEnabled}
          />
        )}
      />
      {rewardRows.length > 0 && (
        <RlMetricsChartCard
          testId="grpo-reward-chart"
          title={t("studio.charts.grpoRewards")}
          data={rewardRows}
          visibleStepDomain={visibleStepDomain}
          xAxisTicks={xAxisTicks}
          lines={[
            { key: "reward", label: t("studio.charts.grpoReward"), color: "#0ea5e9" },
            ...(hasEvalReward
              ? [
                  {
                    key: "eval_reward",
                    label: t("studio.charts.grpoEvalReward"),
                    color: "#f97316",
                  },
                ]
              : []),
            ...rewardNames.map((name, index) => ({
              key: `r_${name}`,
              label: rewardLabel(name),
              color: REWARD_COLORS[index % REWARD_COLORS.length],
            })),
          ]}
        />
      )}
      {preferenceRows.length > 0 && (
        <RlMetricsChartCard
          testId="preference-reward-chart"
          title={t("studio.charts.preferenceRewards")}
          data={preferenceRows}
          visibleStepDomain={visibleStepDomain}
          xAxisTicks={xAxisTicks}
          lines={[
            {
              key: "chosen_reward",
              label: t("studio.charts.preferenceChosen"),
              color: "#10b981",
            },
            {
              key: "rejected_reward",
              label: t("studio.charts.preferenceRejected"),
              color: "#ef4444",
            },
            {
              key: "reward_margin",
              label: t("studio.charts.preferenceMargin"),
              color: "#0ea5e9",
            },
          ]}
        />
      )}
      {accuracyRows.length > 0 && (
        <RlMetricsChartCard
          testId="preference-accuracy-chart"
          title={t("studio.charts.preferenceAccuracy")}
          data={accuracyRows}
          visibleStepDomain={visibleStepDomain}
          xAxisTicks={xAxisTicks}
          lines={[
            {
              key: "reward_accuracy",
              label: t("studio.charts.preferenceAccuracy"),
              color: "#f59e0b",
            },
          ]}
        />
      )}
      {klRows.length > 0 && (
        <RlMetricsChartCard
          title={t("studio.charts.grpoKl")}
          data={klRows}
          visibleStepDomain={visibleStepDomain}
          xAxisTicks={xAxisTicks}
          lines={[{ key: "kl", label: t("studio.charts.grpoKl"), color: "#a855f7" }]}
        />
      )}
      {lengthRows.length > 0 && (
        <RlMetricsChartCard
          title={t("studio.charts.grpoCompletionLength")}
          data={lengthRows}
          visibleStepDomain={visibleStepDomain}
          xAxisTicks={xAxisTicks}
          lines={[
            {
              key: "completion_length",
              label: t("studio.charts.grpoCompletionLength"),
              color: "#64748b",
            },
          ]}
        />
      )}
    </div>
  );
}
