// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { NewBadge } from "@/components/new-badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  ChartContainer,
  ChartLegend,
  ChartLegendContent,
  ChartTooltip,
  ChartTooltipContent,
} from "@/components/ui/chart";
import type { ChartConfig } from "@/components/ui/chart";
import { type TrlMetricPoint, rlChartKeys } from "@/features/training";
import { REWARD_ISOLATION_KEY } from "@/features/training/lib/rl-chart-keys";
import { type TranslationKey, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { type ReactElement, useMemo } from "react";
import { CartesianGrid, Line, LineChart, XAxis, YAxis } from "recharts";
import { useShallow } from "zustand/react/shallow";
import { useChartPreferencesStore } from "./chart-preferences-store";
import {
  CHART_CONTAINER_CLASS,
  CHART_SYNC_ID,
  DEFAULT_CHART_MARGIN,
  DEFAULT_Y_AXIS_WIDTH,
  REWARD_LOG_KEY,
  formatAxisMetric,
  formatMetric,
  formatStepTick,
  rewardLogLabel,
  seriesTooltipRow,
  smoothSeries,
} from "./utils";

const PALETTE = [
  "#10b981",
  "#8b5cf6",
  "#f97316",
  "#0ea5e9",
  "#ec4899",
  "#eab308",
];

const PREFERENCE_REWARD_KEYS = new Set([
  "rewards/chosen",
  "rewards/rejected",
  "rewards/margins",
  "rewards/accuracies",
]);

// Evaluations are sparse: a dot shows even a single one.
const evalDot = (i: number) => ({
  r: 3,
  strokeWidth: 0,
  fill: `var(--color-s${i})`,
});

interface SeriesSpec {
  key: string;
  label: string;
}

interface CardSpec {
  id: string;
  titleKey: TranslationKey;
  descriptionKey: TranslationKey;
  series: SeriesSpec[];
}

// TRL log keys (GRPO reward/kl/completions, DPO/ORPO rewards/chosen|rejected|margins|accuracies).
function buildCards(
  keys: Set<string>,
  t: (k: TranslationKey) => string,
): CardSpec[] {
  const has = (k: string) => keys.has(k);
  const perReward = [...keys]
    .filter(
      (k) =>
        REWARD_LOG_KEY.test(k) &&
        !k.endsWith("/std") &&
        !PREFERENCE_REWARD_KEYS.has(k),
    )
    .sort()
    .map((k) => ({ key: k, label: rewardLogLabel(k) }));
  const lengthKey = has("completions/mean_length")
    ? "completions/mean_length"
    : "completion_length";
  const cards: CardSpec[] = [];
  if (has("reward")) {
    cards.push({
      id: "reward",
      titleKey: "rl.charts.reward",
      descriptionKey: "rl.charts.rewardDescription",
      series: [
        { key: "reward", label: t("rl.charts.total") },
        ...perReward,
        ...(has("eval_reward")
          ? [{ key: "eval_reward", label: t("studio.charts.grpoEvalReward") }]
          : []),
      ],
    });
  }
  if (has("reward_std")) {
    cards.push({
      id: "reward_std",
      titleKey: "rl.charts.rewardStd",
      descriptionKey: "rl.charts.rewardStdDescription",
      series: [{ key: "reward_std", label: t("rl.charts.rewardStd") }],
    });
  }
  if (has(lengthKey)) {
    cards.push({
      id: "length",
      titleKey: "rl.charts.completionLength",
      descriptionKey: "rl.charts.completionLengthDescription",
      series: [
        {
          key: lengthKey,
          label: t("rl.charts.completionLength"),
        },
      ],
    });
  }
  if (has("kl")) {
    cards.push({
      id: "kl",
      titleKey: "rl.charts.kl",
      descriptionKey: "rl.charts.klDescription",
      series: [{ key: "kl", label: t("rl.charts.kl") }],
    });
  }
  if (has("rewards/margins")) {
    cards.push({
      id: "margins",
      titleKey: "rl.charts.margin",
      descriptionKey: "rl.charts.marginDescription",
      series: [{ key: "rewards/margins", label: t("rl.charts.margin") }],
    });
  }
  if (has("rewards/chosen") || has("rewards/rejected")) {
    cards.push({
      id: "chosen_rejected",
      titleKey: "rl.charts.chosenRejected",
      descriptionKey: "rl.charts.chosenRejectedDescription",
      series: [
        { key: "rewards/chosen", label: t("rl.charts.chosen") },
        { key: "rewards/rejected", label: t("rl.charts.rejected") },
      ],
    });
  }
  if (has("rewards/accuracies")) {
    cards.push({
      id: "accuracy",
      titleKey: "rl.charts.accuracy",
      descriptionKey: "rl.charts.accuracyDescription",
      series: [{ key: "rewards/accuracies", label: t("rl.charts.accuracy") }],
    });
  }
  return cards;
}

function RlChartCard({
  spec,
  data,
}: {
  spec: CardSpec;
  data: Record<string, number | null>[];
}): ReactElement {
  const t = useT();
  const { smoothing, showSmoothed } = useChartPreferencesStore(
    useShallow((s) => ({
      smoothing: s.smoothing,
      showSmoothed: s.showSmoothed,
    })),
  );
  // One step of a GRPO reward is mostly noise: the EMA is the trend, as on Training Loss.
  const smoothed = useMemo(
    () =>
      showSmoothed ? smoothSeries(data, spec.series[0].key, smoothing) : null,
    [data, spec.series, smoothing, showSmoothed],
  );
  const config = {
    ...Object.fromEntries(
      spec.series.map((s, i) => [
        `s${i}`,
        { label: s.label, color: PALETTE[i % PALETTE.length] },
      ]),
    ),
    smoothed: { label: t("studio.charts.smoothed"), color: "#f59e0b" },
  } satisfies ChartConfig;
  const rows = data.map((row, index) => {
    const out: Record<string, number | null> = { step: row.step };
    spec.series.forEach((s, i) => {
      if (row[s.key] !== undefined) {
        out[`s${i}`] = row[s.key];
      }
    });
    const trend = smoothed?.[index];
    if (trend !== undefined) {
      out.smoothed = trend;
    }
    return out;
  });
  const lastKey = smoothed ? "smoothed" : "s0";
  // The latest scored value: an unscored step (null) has none to show.
  const latest = [...rows]
    .reverse()
    .map((row) => row[lastKey])
    .find((value) => typeof value === "number");
  const showPoint = rows.length <= 1 ? { r: 3, strokeWidth: 0 } : false;

  return (
    <Card size="sm" className="h-full">
      <CardHeader>
        <CardTitle className="flex items-center justify-between gap-2 text-sm">
          <span className="flex items-center gap-1.5">
            {t(spec.titleKey)}
            <NewBadge />
          </span>
          {latest !== undefined && (
            <span className="font-mono text-xs text-muted-foreground">
              {formatMetric(latest)}
            </span>
          )}
        </CardTitle>
        <p className="text-ui-11p5 text-muted-foreground/85">
          {t(spec.descriptionKey)}
        </p>
      </CardHeader>
      <CardContent>
        <ChartContainer config={config} className={CHART_CONTAINER_CLASS}>
          <LineChart
            data={rows}
            syncId={CHART_SYNC_ID}
            syncMethod="value"
            accessibilityLayer={true}
            margin={DEFAULT_CHART_MARGIN}
          >
            <CartesianGrid vertical={false} strokeDasharray="3 3" />
            <XAxis
              dataKey="step"
              type="number"
              domain={["dataMin", "dataMax"]}
              allowDecimals={false}
              minTickGap={28}
              tickLine={false}
              axisLine={false}
              tickMargin={8}
              fontSize={10}
              tickFormatter={(value) => formatStepTick(Number(value))}
              interval="preserveStartEnd"
            />
            <YAxis
              tickLine={false}
              axisLine={false}
              tickMargin={8}
              tickCount={5}
              fontSize={10}
              width={DEFAULT_Y_AXIS_WIDTH}
              tickFormatter={(value) => formatAxisMetric(Number(value))}
            />
            <ChartTooltip
              content={
                <ChartTooltipContent
                  labelFormatter={(_value, payload) =>
                    t("studio.charts.step", {
                      step: payload?.[0]?.payload?.step ?? "",
                    })
                  }
                  formatter={(value, name) =>
                    seriesTooltipRow(value, name, config)
                  }
                />
              }
            />
            {spec.series.map((s, i) => (
              <Line
                key={s.key}
                type="linear"
                // Only the steps this metric was logged at, so a step it skipped is bridged while
                // an unscored step (null) stays a gap.
                data={rows.filter((row) => row[`s${i}`] !== undefined)}
                dataKey={`s${i}`}
                stroke={`var(--color-s${i})`}
                strokeWidth={i === 0 ? 2 : 1.5}
                strokeOpacity={i === 0 && smoothed ? 0.35 : 1}
                strokeDasharray={i === 0 ? undefined : "4 3"}
                dot={s.key === "eval_reward" ? evalDot(i) : showPoint}
                activeDot={{ r: 3, strokeWidth: 0 }}
                connectNulls={false}
                strokeLinecap="round"
                strokeLinejoin="round"
                isAnimationActive={false}
              />
            ))}
            {smoothed && (
              <Line
                type="monotone"
                dataKey="smoothed"
                stroke="var(--color-smoothed)"
                strokeWidth={2.2}
                dot={false}
                connectNulls={true}
                isAnimationActive={false}
              />
            )}
            {(spec.series.length > 1 || smoothed) && (
              <ChartLegend content={<ChartLegendContent />} />
            )}
          </LineChart>
        </ChartContainer>
      </CardContent>
    </Card>
  );
}

export function RlChartsGrid({
  history,
}: { history: TrlMetricPoint[] }): ReactElement | null {
  const t = useT();
  const data = useMemo(
    () => history.map((point) => ({ step: point.step, ...point.values })),
    [history],
  );
  const cards = useMemo(
    () => buildCards(rlChartKeys(history), t),
    [history, t],
  );

  const noOsSandbox =
    history[history.length - 1]?.values[REWARD_ISOLATION_KEY] === 0;

  if (cards.length === 0) {
    return null;
  }
  return (
    <>
      {noOsSandbox && (
        <p className="text-ui-11p5 text-amber-700 dark:text-amber-300">
          {t("rl.rewards.isolationSoftware")}
        </p>
      )}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {cards.map((spec, i) => (
          <div
            key={spec.id}
            // An odd last card spans the row rather than leaving half of it empty.
            className={cn(
              "min-w-0",
              cards.length % 2 === 1 &&
                i === cards.length - 1 &&
                "lg:col-span-2",
            )}
          >
            <RlChartCard spec={spec} data={data} />
          </div>
        ))}
      </div>
    </>
  );
}
