// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { withTimeFormat } from "@/lib/time-format";
import { cn } from "@/lib/utils";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import {
  type CSSProperties,
  Fragment,
  type ReactElement,
  type ReactNode,
} from "react";
import type { MonitorSample } from "./live-history";
import { type ChartSeries, TimeSeriesChart } from "./time-series";

/** `/page` is the nearest card's width, `/monitor` the whole view's: under 5xl everything is denser. */
export const MONITOR_ROOT = "[container:page_monitor/inline-size]";
export const SURFACE = "elevated-card bg-card";
export const DIVIDER = "glass-divider border-border/60 dark:border-background";
export const COLORS = {
  primary: "var(--chart-1)",
  secondary: "var(--chart-3)",
  tertiary: "var(--chart-5)",
  warm: "var(--chart-4)",
} as const;

const MODEL_COLORS = [
  COLORS.primary,
  COLORS.tertiary,
  COLORS.secondary,
  COLORS.warm,
  "var(--chart-2)",
];

export function modelColors(
  names: readonly string[],
): ReadonlyMap<string, string> {
  return new Map(
    names.map((name, i) => [
      name,
      MODEL_COLORS[i] ??
        `oklch(0.7 0.15 ${(260 + (i - MODEL_COLORS.length) * 137.508) % 360})`,
    ]),
  );
}

export function PrecisionBadge({
  value,
}: { value: string | null }): ReactElement {
  return value ? (
    <span
      className="inline-flex max-w-36 shrink-0 items-center rounded-md border border-border/60 bg-muted/60 px-1.5 py-0.5 font-mono text-ui-11 leading-tight text-foreground/85"
      title={`Precision · ${value}`}
    >
      <span className="sr-only">Precision </span>
      <span className="truncate">{value}</span>
    </span>
  ) : (
    <span className="text-muted-foreground" title="Precision unavailable">
      –
    </span>
  );
}

export function ModelSwatch({
  color,
}: { color?: string }): ReactElement | null {
  return color ? (
    <span
      aria-hidden="true"
      className="inline-block size-2 shrink-0 rounded-full"
      style={{ backgroundColor: color }}
    />
  ) : null;
}

export function clampPercent(value: number): number {
  return Math.max(0, Math.min(100, value));
}

export function formatClock(t: number, seconds = true): string {
  return new Date(t).toLocaleTimeString(
    [],
    withTimeFormat(
      seconds
        ? { hour: "numeric", minute: "2-digit", second: "2-digit" }
        : { hour: "numeric", minute: "2-digit" },
    ),
  );
}

export function formatChartTime(t: number, windowMs: number): string {
  if (windowMs < 86_400_000) {
    return formatClock(t);
  }
  return new Date(t).toLocaleString(
    [],
    withTimeFormat({
      month: "short",
      day: "numeric",
      hour: "numeric",
      minute: "2-digit",
    }),
  );
}

export function peakSeries(
  color: string,
  values: readonly (number | null | undefined)[],
): ChartSeries[] {
  return values.some((value) => value !== undefined)
    ? [
        {
          label: "Peak",
          color: `color-mix(in oklab, ${color} 45%, transparent)`,
          values: values.map((value) => value ?? null),
          fill: false,
          beside: true,
        },
      ]
    : [];
}

export function formatTokPerSec(
  value: number | null | undefined,
  digits = 1,
): string {
  return value == null ? "–" : value.toFixed(value >= 100 ? 0 : digits);
}

export function formatMs(value: number | null | undefined): string {
  if (value == null) {
    return "–";
  }
  if (value < 1000) {
    return `${Math.round(value)} ms`;
  }
  if (value < 60_000) {
    return `${(value / 1000).toFixed(value < 10_000 ? 2 : 1)} s`;
  }
  const seconds = Math.round(value / 1000);
  return `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
}

export function latest<T>(values: readonly T[]): T | undefined {
  return values[values.length - 1];
}

export function IconChip({
  icon,
  tint,
}: { icon: IconSvgElement; tint: string }): ReactElement {
  return (
    <span
      className="train-section-chip inline-flex size-7 shrink-0 items-center justify-center rounded-full @max-5xl/monitor:size-6"
      style={{ "--chip-tint": tint } as CSSProperties}
    >
      <HugeiconsIcon
        icon={icon}
        strokeWidth={1.6}
        className="size-[calc(15px*var(--ui-space-scale,1))]"
      />
    </span>
  );
}

export function LiveDot({
  tone,
}: { tone: "live" | "busy" | "warn" | "idle" | "error" }): ReactElement {
  return (
    <span className="relative inline-flex size-2 shrink-0" aria-hidden={true}>
      {(tone === "live" || tone === "busy") && (
        <span
          className={cn(
            "absolute inset-0 animate-ping rounded-full opacity-60 motion-reduce:hidden",
            tone === "busy" ? "bg-blue-500" : "bg-emerald-500",
          )}
        />
      )}
      <span
        className={cn(
          "relative inline-flex size-2 rounded-full",
          tone === "live" && "bg-emerald-500",
          tone === "busy" && "bg-blue-500",
          tone === "warn" && "bg-amber-500",
          tone === "idle" && "bg-muted-foreground/50",
          tone === "error" && "bg-red-500",
        )}
      />
    </span>
  );
}

export function MetricCard({
  icon,
  title,
  titleHint,
  badge,
  value,
  unit,
  caption,
  children,
  chart,
  testId,
  className,
}: {
  icon: IconSvgElement;
  title: string;
  titleHint?: string;
  badge?: ReactNode;
  value?: string;
  unit?: string;
  caption?: ReactNode;
  children?: ReactNode;
  chart?: ReactNode;
  testId?: string;
  className?: string;
}): ReactElement {
  const muted = value === "–";
  return (
    <section
      data-testid={testId}
      aria-label={title}
      className={cn(
        SURFACE,
        "flex min-w-0 flex-col overflow-hidden",
        className,
      )}
    >
      <div className="flex items-center gap-2.5 px-4 pt-4 @max-5xl/monitor:gap-2 @max-5xl/monitor:px-3 @max-5xl/monitor:pt-3">
        <IconChip icon={icon} tint={COLORS.primary} />
        <h2
          className="min-w-0 truncate text-ui-13 font-medium text-foreground"
          title={titleHint}
        >
          {title}
        </h2>
        {badge && (
          <span className="ml-auto shrink-0 text-ui-11 text-muted-foreground">
            {badge}
          </span>
        )}
      </div>
      <div className="flex min-w-0 flex-col @2xs/page:@max-5xl/monitor:flex-row @2xs/page:@max-5xl/monitor:items-baseline @2xs/page:@max-5xl/monitor:justify-between">
        {value !== undefined && (
          <div className="flex items-baseline gap-1 px-4 pt-3 @max-5xl/monitor:px-3 @max-5xl/monitor:pt-2">
            <span
              className={cn(
                "font-heading text-ui-30 @max-5xl/monitor:text-ui-21 font-semibold leading-none tracking-[-0.03em] tabular-nums",
                muted ? "text-muted-foreground/60" : "text-foreground",
              )}
            >
              {value}
            </span>
            {unit && !muted && (
              <span className="text-ui-13 text-muted-foreground">{unit}</span>
            )}
          </div>
        )}
        {caption && (
          <div className="min-h-[1lh] truncate px-4 pt-1.5 text-ui-12 text-muted-foreground @max-5xl/monitor:px-3 @max-5xl/monitor:pt-1 @max-5xl/monitor:text-ui-11">
            {Array.isArray(caption)
              ? caption.map((part, index) => (
                  // biome-ignore lint/suspicious/noArrayIndexKey: parts are positional.
                  <Fragment key={index}>
                    {index > 0 && " · "}
                    {part}
                  </Fragment>
                ))
              : caption}
          </div>
        )}
      </div>
      {children && (
        <div className="flex flex-col gap-2.5 px-4 pt-3.5 @max-5xl/monitor:gap-2 @max-5xl/monitor:px-3 @max-5xl/monitor:pt-2">
          {children}
        </div>
      )}
      {chart ? (
        <div className="mt-auto flex min-h-14 flex-1 flex-col pt-3 @max-5xl/monitor:min-h-8 @max-5xl/monitor:pt-2">
          {chart}
        </div>
      ) : (
        <div className="pb-4 @max-5xl/monitor:pb-3" />
      )}
    </section>
  );
}

export function Meter({
  label,
  readout,
  percent,
  color = COLORS.primary,
}: {
  label: string;
  readout: string;
  percent: number | null;
  color?: string;
}): ReactElement {
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-baseline justify-between gap-3 text-ui-11">
        <span className="truncate text-muted-foreground">{label}</span>
        <span className="shrink-0 tabular-nums text-foreground">{readout}</span>
      </div>
      <div className="h-1.5 overflow-hidden rounded-full bg-muted">
        {percent !== null && (
          <div
            className="h-full rounded-full transition-[width] duration-500 ease-out"
            style={{
              width: `${clampPercent(percent)}%`,
              backgroundColor: color,
            }}
          />
        )}
      </div>
    </div>
  );
}

export function CardChart({
  samples,
  windowMs,
  series,
  max,
  formatValue,
  label,
}: {
  samples: readonly MonitorSample[];
  windowMs: number;
  series: ChartSeries[];
  max: number;
  formatValue: (value: number | null, index: number, series: ChartSeries) => string;
  label: string;
}): ReactElement {
  return (
    <TimeSeriesChart
      ariaLabel={label}
      className="min-h-14 w-full flex-1 @max-5xl/monitor:min-h-8"
      times={samples.map((sample) => sample.t)}
      breaks={samples.map((sample) => !!sample.breakBefore || !!sample.gap)}
      series={series.map((line) => line.sensor ? {
        ...line,
        breaks: samples.map((s) => !!s.breakBefore || !!s.gap || !!s.seriesBreaks?.includes(line.sensor!)),
      } : line)}
      windowMs={windowMs}
      max={max}
      formatValue={formatValue}
      formatTime={(t) => formatChartTime(t, windowMs)}
    />
  );
}
