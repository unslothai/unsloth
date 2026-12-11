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
import type { MonitorSample, MonitorWindowMs } from "./live-history";
import { type ChartSeries, TimeSeriesChart } from "./time-series";

export const SURFACE = "elevated-card bg-card";
export const DIVIDER = "glass-divider border-border/60 dark:border-background";
export const COLORS = {
  primary: "var(--chart-1)",
  secondary: "var(--chart-3)",
  tertiary: "var(--chart-5)",
  warm: "var(--chart-4)",
} as const;

export const WINDOW_LABELS: Record<MonitorWindowMs, string> = {
  60000: "1m",
  300000: "5m",
  900000: "15m",
};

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
  const minutes = Math.floor(value / 60_000);
  return `${minutes}m ${Math.round((value % 60_000) / 1000)}s`;
}

export function latest<T>(values: readonly T[]): T | undefined {
  return values[values.length - 1];
}

// Muted: the accent's hue, greyed, for the cards that support the model card rather than lead.
const MUTED_CHIP = {
  "--chip-tint": "var(--muted-foreground)",
  color:
    "color-mix(in srgb, var(--control-accent) 35%, var(--muted-foreground))",
} as CSSProperties;

export function IconChip({
  icon,
  tint,
  muted = false,
}: { icon: IconSvgElement; tint: string; muted?: boolean }): ReactElement {
  return (
    <span
      className="train-section-chip inline-flex size-7 shrink-0 items-center justify-center rounded-full"
      style={muted ? MUTED_CHIP : ({ "--chip-tint": tint } as CSSProperties)}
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
  tint,
  title,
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
  tint: string;
  title: string;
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
      <div className="flex items-center gap-2.5 px-4 pt-4">
        <IconChip icon={icon} tint={tint} muted={true} />
        <h2 className="min-w-0 truncate text-ui-13 font-medium text-foreground">
          {title}
        </h2>
        {badge && (
          <span className="ml-auto shrink-0 text-ui-11 text-muted-foreground">
            {badge}
          </span>
        )}
      </div>
      {value !== undefined && (
        <div className="flex items-baseline gap-1 px-4 pt-3">
          <span
            className={cn(
              "font-heading text-ui-30 font-semibold leading-none tracking-[-0.03em] tabular-nums",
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
        <div className="min-h-[1lh] truncate px-4 pt-1.5 text-ui-12 text-muted-foreground">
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
      {children && (
        <div className="flex flex-col gap-2.5 px-4 pt-3.5">{children}</div>
      )}
      {chart ? (
        <div className="mt-auto flex min-h-14 flex-1 flex-col pt-3">
          {chart}
        </div>
      ) : (
        <div className="pb-4" />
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
  formatValue: (value: number | null) => string;
  label: string;
}): ReactElement {
  return (
    <TimeSeriesChart
      ariaLabel={label}
      className="min-h-14 w-full flex-1"
      times={samples.map((sample) => sample.t)}
      series={series}
      windowMs={windowMs}
      max={max}
      formatValue={formatValue}
      formatTime={(t) => formatClock(t)}
    />
  );
}
