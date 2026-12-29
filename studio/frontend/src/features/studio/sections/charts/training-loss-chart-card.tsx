// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ChartContainer } from "@/components/ui/chart";
import type { ChartConfig } from "@/components/ui/chart";
import { useT } from "@/i18n";
import { type ReactElement, memo, useCallback, useMemo } from "react";
import {
  Line,
  LineChart,
  ReferenceLine,
  XAxis,
  YAxis,
} from "recharts";
import {
  CHART_GRID,
  CHART_LEGEND,
  stepTickFormatter,
  useStepTooltip,
} from "./chart-parts";
import type { ScaleMode } from "./types";
import {
  CHART_SYNC_ID,
  CHART_CONTAINER_CLASS,
  DEFAULT_CHART_MARGIN,
  DEFAULT_Y_AXIS_WIDTH,
  formatAxisMetric,
  formatMetric,
  fromLog1p,
} from "./utils";

interface LossChartPoint {
  step: number;
  loss: number;
  smoothed: number;
  displayLoss: number;
  displaySmoothed: number;
}

export const TrainingLossChartCard = memo(function TrainingLossChartCard({
  data,
  domain,
  visibleStepDomain,
  xAxisTicks,
  avgRaw,
  avgDisplay,
  showRaw,
  showSmoothed,
  showAvgLine,
  scale,
}: {
  data: LossChartPoint[];
  domain: [number, number];
  visibleStepDomain: [number, number];
  xAxisTicks: number[];
  avgRaw: number;
  avgDisplay: number;
  showRaw: boolean;
  showSmoothed: boolean;
  showAvgLine: boolean;
  scale: ScaleMode;
}): ReactElement {
  const t = useT();
  const lossConfig = useMemo<ChartConfig>(
    () => ({
      displayLoss: { label: t("studio.charts.loss"), color: "#3b82f6" },
      displaySmoothed: { label: t("studio.charts.smoothed"), color: "#f59e0b" },
    }),
    [t],
  );
  const formatValue = useCallback(
    (value: unknown) => {
      const num = Number(value);
      if (!Number.isFinite(num)) {
        return "0";
      }
      const shown = scale === "log" ? fromLog1p(num) : num;
      return formatAxisMetric(shown);
    },
    [scale],
  );
  const tooltip = useStepTooltip(
    useCallback(
      (_value, name, item) => {
        if (name === "displaySmoothed") {
          return [
            formatMetric(Number(item?.payload?.smoothed)),
            t("studio.charts.smoothed"),
          ];
        }
        return [
          formatMetric(Number(item?.payload?.loss)),
          t("studio.charts.loss"),
        ];
      },
      [t],
    ),
  );
  const showPoint = data.length <= 1 ? { r: 3, strokeWidth: 0 } : false;

  return (
    <Card data-tour="studio-training-loss" size="sm">
      <CardHeader>
        <CardTitle className="text-sm">{t("studio.charts.trainingLoss")}</CardTitle>
      </CardHeader>
      <CardContent>
        <ChartContainer config={lossConfig} className={CHART_CONTAINER_CLASS}>
          <LineChart
            data={data}
            syncId={CHART_SYNC_ID}
            syncMethod="value"
            accessibilityLayer={true}
            margin={DEFAULT_CHART_MARGIN}
          >
            {CHART_GRID}
            <XAxis
              dataKey="step"
              type="number"
              domain={visibleStepDomain}
              ticks={xAxisTicks}
              allowDataOverflow={true}
              allowDecimals={false}
              minTickGap={28}
              tickLine={false}
              axisLine={false}
              tickMargin={8}
              fontSize={10}
              tickFormatter={stepTickFormatter}
              interval="preserveStartEnd"
            />
            <YAxis
              domain={domain}
              allowDataOverflow={true}
              tickLine={false}
              axisLine={false}
              tickMargin={8}
              tickCount={5}
              fontSize={10}
              width={DEFAULT_Y_AXIS_WIDTH}
              tickFormatter={formatValue}
            />
            {tooltip}
            {showAvgLine && (
              <ReferenceLine
                y={avgDisplay}
                stroke="#3b82f6"
                strokeDasharray="4 4"
                strokeOpacity={0.5}
                label={{
                  value: t("studio.charts.averageValue", {
                    value: formatMetric(avgRaw),
                  }),
                  position: "insideTopRight",
                  fontSize: "calc(0.625rem * var(--ui-font-scale, 1))",
                  fill: "#3b82f6",
                }}
              />
            )}
            {showRaw && (
              <Line
                type="linear"
                dataKey="displayLoss"
                stroke="var(--color-displayLoss)"
                strokeWidth={1.2}
                strokeOpacity={showSmoothed ? 0.35 : 1}
                dot={showPoint}
                activeDot={{ r: 3, strokeWidth: 0 }}
                connectNulls={true}
                strokeLinecap="round"
                strokeLinejoin="round"
                isAnimationActive={false}
              />
            )}
            {showSmoothed && (
              <Line
                type="linear"
                dataKey="displaySmoothed"
                stroke="var(--color-displaySmoothed)"
                strokeWidth={2.2}
                dot={showPoint}
                activeDot={{ r: 3, strokeWidth: 0 }}
                connectNulls={true}
                strokeLinecap="round"
                strokeLinejoin="round"
                isAnimationActive={false}
              />
            )}
            {CHART_LEGEND}
          </LineChart>
        </ChartContainer>
      </CardContent>
    </Card>
  );
});
