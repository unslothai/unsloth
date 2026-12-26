// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ChartContainer } from "@/components/ui/chart";
import type { ChartConfig } from "@/components/ui/chart";
import { useT } from "@/i18n";
import { type ReactElement, memo, useCallback, useMemo } from "react";
import { Line, LineChart, XAxis, YAxis } from "recharts";
import {
  CHART_GRID,
  CHART_LEGEND,
  stepTickFormatter,
  useStepTooltip,
} from "./chart-parts";
import type { ScaleMode } from "./types";
import {
  CHART_CONTAINER_CLASS,
  CHART_SYNC_ID,
  DEFAULT_CHART_MARGIN,
  DEFAULT_Y_AXIS_WIDTH,
  fromLog1p,
} from "./utils";

interface LearningRatePoint {
  step: number;
  lr: number;
  displayLr: number;
}

export const LearningRateChartCard = memo(function LearningRateChartCard({
  data,
  domain,
  visibleStepDomain,
  xAxisTicks,
  scale,
}: {
  data: LearningRatePoint[];
  domain: [number, number];
  visibleStepDomain: [number, number];
  xAxisTicks: number[];
  scale: ScaleMode;
}): ReactElement {
  const t = useT();
  const lrConfig = useMemo<ChartConfig>(
    () => ({
      displayLr: { label: t("studio.charts.lr"), color: "#8b5cf6" },
    }),
    [t],
  );
  const formatValue = useCallback(
    (value: unknown) => {
      const num = Number(value);
      if (!Number.isFinite(num)) {
        return "0e+0";
      }
      const shown = scale === "log" ? fromLog1p(num) : num;
      return shown.toExponential(0);
    },
    [scale],
  );
  const tooltip = useStepTooltip(
    useCallback(
      (_value, _name, item) => {
        const raw = Number(item?.payload?.lr);
        return [
          Number.isFinite(raw) ? raw.toExponential(3) : "0e+0",
          t("studio.charts.lr"),
        ];
      },
      [t],
    ),
  );
  const showPoint = data.length <= 1 ? { r: 3, strokeWidth: 0 } : false;

  return (
    <Card size="sm">
      <CardHeader>
        <CardTitle className="text-sm">
          {t("studio.charts.learningRate")}
        </CardTitle>
      </CardHeader>
      <CardContent>
        <ChartContainer config={lrConfig} className={CHART_CONTAINER_CLASS}>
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
            <Line
              type="linear"
              dataKey="displayLr"
              stroke="var(--color-displayLr)"
              strokeWidth={2}
              dot={showPoint}
              activeDot={{ r: 3, strokeWidth: 0 }}
              connectNulls={true}
              strokeLinecap="round"
              strokeLinejoin="round"
              isAnimationActive={false}
            />
            {CHART_LEGEND}
          </LineChart>
        </ChartContainer>
      </CardContent>
    </Card>
  );
});
