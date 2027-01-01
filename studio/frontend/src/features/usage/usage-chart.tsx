// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ChartContainer, ChartTooltip } from "@/components/ui/chart";
import { useLocale } from "@/i18n";
import { cn } from "@/lib/utils";
import { type ReactElement, useId, useMemo } from "react";
import { Area, AreaChart, CartesianGrid, XAxis, YAxis } from "recharts";
import { formatAmount } from "./usage-parts";
import type { ChartLine, UsageMetric } from "./usage-report";

export type TimeLabel = (start: number, full: boolean) => string;

export function UsageChart({
  starts,
  lines,
  metric,
  timeLabel,
  className,
}: {
  starts: readonly number[];
  lines: readonly ChartLine[];
  metric: UsageMetric;
  timeLabel: TimeLabel;
  className?: string;
}): ReactElement {
  const locale = useLocale();
  const gradient = useId();
  const points = useMemo(
    () =>
      starts.map((start, index) => ({
        start,
        values: lines.map((line) => line.values[index]),
      })),
    [starts, lines],
  );
  return (
    <ChartContainer config={{}} className={cn("w-full", className)}>
      <AreaChart
        data={points}
        margin={{ top: 6, right: 8, bottom: 0, left: 0 }}
        accessibilityLayer={true}
      >
        <defs>
          {lines.map((line, index) => (
            <linearGradient
              key={line.id}
              id={`${gradient}-${index}`}
              x1="0"
              x2="0"
              y1="0"
              y2="1"
            >
              <stop offset="0%" stopColor={line.color} stopOpacity={0.28} />
              <stop offset="100%" stopColor={line.color} stopOpacity={0} />
            </linearGradient>
          ))}
        </defs>
        <CartesianGrid vertical={false} strokeOpacity={0.6} />
        <XAxis
          dataKey="start"
          axisLine={false}
          tickLine={false}
          tickMargin={8}
          minTickGap={48}
          interval="preserveStartEnd"
          tickFormatter={(value) => timeLabel(Number(value), false)}
        />
        <YAxis
          axisLine={false}
          tickLine={false}
          tickMargin={4}
          tickCount={5}
          allowDecimals={metric === "cost"}
          width={48}
          tickFormatter={(value) => formatAmount(Number(value), metric, locale)}
        />
        <ChartTooltip
          cursor={{ stroke: "var(--border)" }}
          content={({ active, payload }) => {
            const point = payload?.[0]?.payload as
              | (typeof points)[number]
              | undefined;
            if (!(active && point)) {
              return null;
            }
            return (
              <div className="flex min-w-40 flex-col gap-0.5 rounded-md border border-border/60 bg-popover px-2.5 py-1.5 text-ui-11 shadow-md">
                <span className="text-muted-foreground">
                  {timeLabel(point.start, true)}
                </span>
                {lines.map((line, index) => (
                  <span key={line.id} className="flex items-center gap-1.5">
                    <span
                      className="size-1.5 rounded-full"
                      style={{ backgroundColor: line.color }}
                    />
                    <span className="max-w-48 truncate text-muted-foreground">
                      {line.label}
                    </span>
                    <span className="ml-auto pl-3 font-medium tabular-nums text-foreground">
                      {formatAmount(point.values[index], metric, locale, true)}
                    </span>
                  </span>
                ))}
                {lines.length > 1 ? (
                  <span className="mt-0.5 flex border-t border-border/60 pt-1 text-muted-foreground">
                    Total
                    <span className="ml-auto pl-3 font-medium tabular-nums text-foreground">
                      {formatAmount(
                        point.values.reduce((sum, value) => sum + value, 0),
                        metric,
                        locale,
                        true,
                      )}
                    </span>
                  </span>
                ) : null}
              </div>
            );
          }}
        />
        {lines.map((line, index) => (
          <Area
            key={line.id}
            type="monotone"
            dataKey={(point: (typeof points)[number]) => point.values[index]}
            name={line.label}
            stroke={line.color}
            strokeWidth={1.75}
            fill={`url(#${gradient}-${index})`}
            dot={false}
            activeDot={{ r: 3.5, strokeWidth: 0 }}
            isAnimationActive={false}
          />
        ))}
      </AreaChart>
    </ChartContainer>
  );
}
