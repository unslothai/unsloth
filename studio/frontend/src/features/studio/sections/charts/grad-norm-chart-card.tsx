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
  CHART_SYNC_ID,
  CHART_CONTAINER_CLASS,
  DEFAULT_CHART_MARGIN,
  DEFAULT_Y_AXIS_WIDTH,
  formatAxisMetric,
  formatMetric,
  fromLog1p,
} from "./utils";

interface GradNormPoint {
  step: number;
  gradNorm: number;
  displayGradNorm: number;
}

export const GradNormChartCard = memo(function GradNormChartCard({
  data,
  domain,
  visibleStepDomain,
  xAxisTicks,
  scale,
}: {
  data: GradNormPoint[];
  domain: [number, number];
  visibleStepDomain: [number, number];
  xAxisTicks: number[];
  scale: ScaleMode;
}): ReactElement {
  const t = useT();
  const gradNormConfig = useMemo<ChartConfig>(
    () => ({
      displayGradNorm: { label: t("studio.charts.gradNorm"), color: "#f97316" },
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
      (_value, _name, item) => {
        const raw = Number(item?.payload?.gradNorm);
        return [formatMetric(raw), t("studio.charts.gradNorm")];
      },
      [t],
    ),
  );
  const showPoint = data.length <= 1 ? { r: 3, strokeWidth: 0 } : false;

  return (
    <Card size="sm">
      <CardHeader>
        <CardTitle className="text-sm">
          {t("studio.charts.gradientNorm")}
        </CardTitle>
      </CardHeader>
      <CardContent>
        <ChartContainer config={gradNormConfig} className={CHART_CONTAINER_CLASS}>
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
              dataKey="displayGradNorm"
              stroke="var(--color-displayGradNorm)"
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
