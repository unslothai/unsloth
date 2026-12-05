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
import type { ReactElement } from "react";
import { CartesianGrid, Line, LineChart, XAxis, YAxis } from "recharts";
import {
  CHART_CONTAINER_CLASS,
  CHART_SYNC_ID,
  DEFAULT_CHART_MARGIN,
  DEFAULT_Y_AXIS_WIDTH,
  formatAxisMetric,
  formatMetric,
  formatStepTick,
} from "./utils";

export type DpoRewardPoint = {
  step: number;
  chosenRewards?: number;
  rejectedRewards?: number;
  rewardMargins?: number;
  rewardAccuracies?: number;
};

const DPO_SERIES = [
  ["chosenRewards", "#16a34a"],
  ["rejectedRewards", "#dc2626"],
  ["rewardMargins", "#8b5cf6"],
  ["rewardAccuracies", "#ea580c"],
] as const;

export function DpoRewardChartCard({
  data,
  domain,
  visibleStepDomain,
  xAxisTicks,
}: {
  data: DpoRewardPoint[];
  domain: [number, number];
  visibleStepDomain: [number, number];
  xAxisTicks: number[];
}): ReactElement {
  const t = useT();
  const config = {
    chosenRewards: { label: t("studio.charts.dpoChosenRewards"), color: "#16a34a" },
    rejectedRewards: {
      label: t("studio.charts.dpoRejectedRewards"),
      color: "#dc2626",
    },
    rewardMargins: { label: t("studio.charts.dpoRewardMargins"), color: "#8b5cf6" },
    rewardAccuracies: {
      label: t("studio.charts.dpoRewardAccuracies"),
      color: "#ea580c",
    },
  } satisfies ChartConfig;
  const showPoint = data.length <= 1 ? { r: 3, strokeWidth: 0 } : false;

  return (
    <Card size="sm">
      <CardHeader>
        <CardTitle className="text-sm">{t("studio.charts.dpoRewards")}</CardTitle>
      </CardHeader>
      <CardContent>
        <ChartContainer config={config} className={CHART_CONTAINER_CLASS}>
          <LineChart
            data={data}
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
                  formatter={(value, name, item) => [
                    formatMetric(Number(value)),
                    config[item.dataKey as keyof typeof config]?.label ?? name,
                  ]}
                />
              }
            />
            {DPO_SERIES.map(([key, color]) => (
              <Line
                key={key}
                type="monotone"
                dataKey={key}
                stroke={color}
                strokeWidth={2}
                dot={showPoint}
                activeDot={{ r: 3, strokeWidth: 0 }}
                connectNulls={true}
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
