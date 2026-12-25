// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  ChartContainer,
  ChartLegend,
  ChartLegendContent,
  ChartTooltip,
  ChartTooltipContent,
} from "@/components/ui/chart";
import type { ChartConfig } from "@/components/ui/chart";
import { useT } from "@/i18n";
import { type ReactElement, useMemo } from "react";
import { CartesianGrid, Line, LineChart, XAxis, YAxis } from "recharts";
import {
  CHART_CONTAINER_CLASS,
  CHART_SYNC_ID,
  DEFAULT_CHART_MARGIN,
  DEFAULT_Y_AXIS_WIDTH,
  buildYDomain,
  compressRlRows,
  formatAxisMetric,
  formatMetric,
  formatStepTick,
} from "./utils";

export interface RlChartLine {
  key: string;
  label: string;
  color: string;
}

/** A GRPO metric chart (rewards, KL, completion length) on the same step axis as the loss charts. */
export function RlMetricsChartCard({
  title,
  lines,
  data,
  visibleStepDomain,
  xAxisTicks,
  testId,
}: {
  title: string;
  lines: RlChartLine[];
  data: Record<string, number>[];
  visibleStepDomain: [number, number];
  xAxisTicks: number[];
  testId?: string;
}): ReactElement {
  const t = useT();
  const config = Object.fromEntries(
    lines.map((line) => [line.key, { label: line.label, color: line.color }]),
  ) satisfies ChartConfig;
  const values = data.flatMap((point) =>
    lines
      .map((line) => point[line.key])
      .filter((value): value is number => Number.isFinite(value)),
  );
  const domain = buildYDomain(values);
  const shownRows = useMemo(
    () => compressRlRows(data, visibleStepDomain),
    [data, visibleStepDomain],
  );
  const showPoint = data.length <= 1 ? { r: 3, strokeWidth: 0 } : false;

  return (
    <Card size="sm" data-testid={testId}>
      <CardHeader>
        <CardTitle className="text-sm">{title}</CardTitle>
      </CardHeader>
      <CardContent>
        <ChartContainer config={config} className={CHART_CONTAINER_CLASS}>
          <LineChart
            data={shownRows}
            syncId={CHART_SYNC_ID}
            syncMethod="value"
            accessibilityLayer={true}
            margin={DEFAULT_CHART_MARGIN}
          >
            <CartesianGrid vertical={false} strokeDasharray="3 3" />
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
              tickFormatter={(value) => formatStepTick(Number(value))}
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
                  formatter={(value, name) => [
                    formatMetric(Number(value)),
                    lines.find((line) => line.key === name)?.label ?? String(name),
                  ]}
                />
              }
            />
            {lines.map((line) => (
              <Line
                key={line.key}
                type="linear"
                dataKey={line.key}
                stroke={`var(--color-${line.key})`}
                strokeWidth={2}
                dot={showPoint}
                activeDot={{ r: 3, strokeWidth: 0 }}
                connectNulls={true}
                strokeLinecap="round"
                strokeLinejoin="round"
                isAnimationActive={false}
              />
            ))}
            <ChartLegend content={<ChartLegendContent />} />
          </LineChart>
        </ChartContainer>
      </CardContent>
    </Card>
  );
}
