// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ChartContainer } from "@/components/ui/chart";
import type { ChartConfig } from "@/components/ui/chart";
import { useT } from "@/i18n";
import { ChartAverageIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, memo, useCallback, useMemo } from "react";
import { Line, LineChart, XAxis, YAxis } from "recharts";
import {
  CHART_GRID,
  CHART_LEGEND,
  metricTickFormatter,
  stepTickFormatter,
  useStepTooltip,
} from "./chart-parts";
import {
  CHART_CONTAINER_CLASS,
  DEFAULT_CHART_MARGIN,
  DEFAULT_Y_AXIS_WIDTH,
  formatMetric,
  placeholderEvalData,
} from "./utils";

export const EvalLossChartCard = memo(function EvalLossChartCard({
  data,
  domain,
  ticks,
  isTraining,
  evalEnabled,
}: {
  data: { step: number; loss: number }[];
  domain: [number, number];
  ticks?: number[];
  isTraining: boolean;
  evalEnabled: boolean;
}): ReactElement {
  const t = useT();
  const evalLossConfig = useMemo<ChartConfig>(
    () => ({
      loss: { label: t("studio.charts.evalLoss"), color: "#ef4444" },
    }),
    [t],
  );
  const tooltip = useStepTooltip(
    useCallback(
      (_value, _name, item) => [
        formatMetric(Number(item?.payload?.loss)),
        t("studio.charts.evalLoss"),
      ],
      [t],
    ),
  );

  return (
    <Card data-tour="studio-eval-loss" size="sm">
      <CardHeader>
        <CardTitle className={`text-sm${data.length > 0 ? "" : " text-muted-foreground"}`}>
          {t("studio.charts.evalLoss")}
        </CardTitle>
      </CardHeader>
      <CardContent>
        {data.length > 0 ? (
          <ChartContainer config={evalLossConfig} className={CHART_CONTAINER_CLASS}>
            <LineChart
              data={data}
              accessibilityLayer={true}
              margin={DEFAULT_CHART_MARGIN}
            >
              {CHART_GRID}
              <XAxis
                dataKey="step"
                type="number"
                domain={["dataMin", "dataMax"]}
                ticks={ticks}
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
                tickFormatter={metricTickFormatter}
              />
              {tooltip}
              <Line
                type="monotone"
                dataKey="loss"
                stroke="var(--color-loss)"
                strokeWidth={2}
                dot={{ r: 3, strokeWidth: 0, fill: "#ef4444" }}
                activeDot={{ r: 4, strokeWidth: 0 }}
                connectNulls={true}
                isAnimationActive={false}
              />
              {CHART_LEGEND}
            </LineChart>
          </ChartContainer>
        ) : (
          <div className="relative">
            <ChartContainer
              config={evalLossConfig}
              className={`${CHART_CONTAINER_CLASS} blur`}
            >
              <LineChart
                data={placeholderEvalData}
                accessibilityLayer={true}
                margin={DEFAULT_CHART_MARGIN}
              >
                {CHART_GRID}
                <XAxis
                  dataKey="step"
                  type="number"
                  domain={["dataMin", "dataMax"]}
                  tickLine={false}
                  axisLine={false}
                  tickMargin={8}
                  fontSize={10}
                  interval="preserveStartEnd"
                />
                <YAxis
                  tickLine={false}
                  axisLine={false}
                  tickMargin={8}
                  tickCount={5}
                  fontSize={10}
                  width={DEFAULT_Y_AXIS_WIDTH}
                />
                <Line
                  type="monotone"
                  dataKey="loss"
                  stroke="var(--color-loss)"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ChartContainer>
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-1">
              <HugeiconsIcon
                icon={ChartAverageIcon}
                className="size-5 text-muted-foreground/50"
              />
              <p className="text-sm font-medium text-muted-foreground">
                {isTraining && evalEnabled
                  ? t("studio.charts.waitingForFirstEvaluationStep")
                  : t("studio.charts.evaluationNotConfigured")}
              </p>
              <p className="text-xs text-muted-foreground/60">
                {isTraining && evalEnabled
                  ? t("studio.charts.evalChartWillAppear")
                  : t("studio.charts.setEvalDatasetAndSteps")}
              </p>
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
});
