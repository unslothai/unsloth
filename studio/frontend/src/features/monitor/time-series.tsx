// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCanBeSeen } from "@/hooks/use-can-be-seen";
import { withTimeFormat } from "@/lib/time-format";
import { cn } from "@/lib/utils";
import {
  type PointerEvent,
  type ReactElement,
  memo,
  useId,
  useRef,
  useState,
} from "react";
import { axisTimes, chartSpanMs } from "./time-axis";

export interface ChartSeries {
  label: string;
  color: string;
  values: readonly (number | null)[];
  fill?: boolean;
  beside?: boolean;
  sensor?: string;
  breaks?: readonly boolean[];
}

const VIEW_W = 1000;
const VIEW_H = 100;
const DAY_MS = 86_400_000;

function axisLabel(t: number, windowMs: number): string {
  return windowMs > DAY_MS
    ? new Date(t).toLocaleDateString([], { month: "short", day: "numeric" })
    : new Date(t).toLocaleTimeString(
        [],
        withTimeFormat({ hour: "numeric", minute: "2-digit" }),
      );
}

function xAt(t: number, end: number, windowMs: number): number {
  return ((t - (end - windowMs)) / windowMs) * VIEW_W;
}

function yAt(value: number, max: number): number {
  const ratio = max > 0 ? Math.max(0, Math.min(1, value / max)) : 0;
  return VIEW_H - ratio * (VIEW_H - 2);
}

function seriesPaths(
  times: readonly number[],
  values: readonly (number | null)[],
  end: number,
  windowMs: number,
  max: number,
  gaps: readonly (boolean | undefined)[] | undefined,
): { line: string; area: string } {
  let line = "";
  let area = "";
  let run: [number, number][] = [];
  const flush = () => {
    if (run.length === 0) {
      return;
    }
    const points =
      run.length === 1
        ? [run[0], [run[0][0] + 4, run[0][1]] as [number, number]]
        : run;
    const segment = points
      .map(
        ([x, y], index) =>
          `${index === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`,
      )
      .join("");
    line += segment;
    area += `${segment}L${points[points.length - 1][0].toFixed(1)},${VIEW_H}L${points[0][0].toFixed(1)},${VIEW_H}Z`;
    run = [];
  };
  times.forEach((t, index) => {
    const value = values[index];
    if (value == null || !Number.isFinite(value)) {
      flush();
      return;
    }
    if (gaps?.[index]) {
      flush();
    }
    run.push([xAt(t, end, windowMs), yAt(value, max)]);
  });
  flush();
  return { line, area };
}

interface DrawingProps {
  canBeSeen: boolean;
  times: readonly number[];
  gaps?: readonly (boolean | undefined)[];
  series: readonly ChartSeries[];
  end: number;
  windowMs: number;
  max: number;
  gridLines: number;
}

const Drawing = memo(
  function Drawing({
    times,
    gaps,
    series,
    end,
    windowMs,
    max,
    gridLines,
  }: DrawingProps): ReactElement {
    const gradientId = useId();
    return (
      <svg
        viewBox={`0 0 ${VIEW_W} ${VIEW_H}`}
        preserveAspectRatio="none"
        className="absolute inset-0 size-full overflow-visible"
        aria-hidden={true}
      >
        <defs>
          {series.map((entry, index) => (
            <linearGradient
              key={entry.label}
              id={`${gradientId}-${index}`}
              x1="0"
              x2="0"
              y1="0"
              y2="1"
            >
              <stop
                offset="0%"
                stopColor={entry.color}
                stopOpacity={0.28}
              />
              <stop offset="100%" stopColor={entry.color} stopOpacity={0} />
            </linearGradient>
          ))}
        </defs>
        {Array.from({ length: gridLines }, (_, index) => {
          const y = (VIEW_H / (gridLines + 1)) * (index + 1);
          return (
            <line
              // biome-ignore lint/suspicious/noArrayIndexKey: fixed, ordered grid.
              key={index}
              x1={0}
              x2={VIEW_W}
              y1={y}
              y2={y}
              className="stroke-border"
              strokeDasharray="3 5"
              vectorEffect="non-scaling-stroke"
            />
          );
        })}
        {series.map((entry, index) => {
          const { line, area } = seriesPaths(
            times,
            entry.values,
            end,
            windowMs,
            max,
            entry.breaks ?? gaps,
          );
          return (
            <g key={entry.label}>
              {entry.fill !== false && area && (
                <path d={area} fill={`url(#${gradientId}-${index})`} />
              )}
              {line && (
                <path
                  d={line}
                  fill="none"
                  stroke={entry.color}
                  strokeWidth={1.75}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                  vectorEffect="non-scaling-stroke"
                />
              )}
            </g>
          );
        })}
      </svg>
    );
  },
  (before, next) =>
    !next.canBeSeen ||
    (before.times === next.times &&
      before.gaps === next.gaps &&
      before.series === next.series &&
      before.end === next.end &&
      before.windowMs === next.windowMs &&
      before.max === next.max &&
      before.gridLines === next.gridLines),
);

export function TimeSeriesChart({
  times,
  gaps,
  breaks,
  series,
  windowMs: maxWindowMs,
  max,
  className,
  gridLines = 0,
  formatValue,
  formatTime,
  ariaLabel,
}: {
  times: readonly number[];
  gaps?: readonly (boolean | undefined)[];
  breaks?: readonly boolean[];
  series: readonly ChartSeries[];
  windowMs: number;
  max: number;
  className?: string;
  gridLines?: number;
  formatValue?: (value: number | null, index: number, series: ChartSeries) => string;
  formatTime?: (t: number) => string;
  ariaLabel: string;
}): ReactElement {
  const root = useRef<HTMLDivElement>(null);
  const canBeSeen = useCanBeSeen(root);
  const [hover, setHover] = useState<number | null>(null);
  const end = times.length > 0 ? times[times.length - 1] : Date.now();
  const windowMs = chartSpanMs(times, maxWindowMs);
  const axis = axisTimes(end, maxWindowMs);
  const interactive = formatValue !== undefined && times.length > 0;

  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    if (box.width <= 0) {
      return;
    }
    const t =
      end - windowMs + ((event.clientX - box.left) / box.width) * windowMs;
    let nearest = 0;
    for (let index = 1; index < times.length; index += 1) {
      if (Math.abs(times[index] - t) < Math.abs(times[nearest] - t)) {
        nearest = index;
      }
    }
    setHover(nearest);
  };

  const hoverX =
    hover !== null && times[hover] !== undefined
      ? xAt(times[hover], end, windowMs) / VIEW_W
      : null;

  return (
    <div
      ref={root}
      role="img"
      aria-label={ariaLabel}
      className={cn(
        "relative select-none",
        axis.length > 0 && "[container-type:size]",
        className,
      )}
      onPointerMove={interactive ? onPointerMove : undefined}
      onPointerLeave={interactive ? () => setHover(null) : undefined}
    >
      {/* Chromium measures this box, but not a flexible parent. */}
      <div
        className={cn(
          "absolute inset-0",
          axis.length > 0 && "[container-type:size]",
        )}
      >
        <div
          className={cn(
            "absolute inset-0",
            axis.length > 0 && "[@container(min-height:3rem)]:bottom-6",
          )}
        >
          <Drawing
            canBeSeen={canBeSeen}
            times={times}
            gaps={breaks ?? gaps}
            series={series}
            end={end}
            windowMs={windowMs}
            max={max}
            gridLines={gridLines}
          />
          {hoverX !== null && hover !== null && formatValue && (
            <>
              <div
                aria-hidden={true}
                className="pointer-events-none absolute inset-y-0 w-px bg-[color-mix(in_oklab,var(--foreground)_calc(25%*var(--contrast-wash-gain,1)),transparent)]"
                style={{ left: `${hoverX * 100}%` }}
              />
              {series.map((entry) => {
                const value = entry.values[hover];
                if (value == null) {
                  return null;
                }
                return (
                  <div
                    key={entry.label}
                    aria-hidden={true}
                    className="pointer-events-none absolute size-2 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-card"
                    style={{
                      left: `${hoverX * 100}%`,
                      top: `${(yAt(value, max) / VIEW_H) * 100}%`,
                      backgroundColor: entry.color,
                    }}
                  />
                );
              })}
              <div
                className={cn(
                  "pointer-events-none absolute inset-x-1 top-1 z-10 flex",
                  hoverX > 0.5 && "flex-row-reverse",
                )}
              >
                <span
                  style={{
                    flexBasis: `calc(${(hoverX > 0.5 ? 1 - hoverX : hoverX) * 100}% + 8px)`,
                  }}
                />
                <div className="flex min-w-28 max-w-full shrink-0 flex-col gap-0.5 rounded-md border border-border/60 bg-popover px-2.5 py-1.5 text-ui-11 shadow-md">
                  {formatTime && (
                    <span className="text-muted-foreground tabular-nums">
                      {formatTime(times[hover])}
                    </span>
                  )}
                  {series.map((entry, index) => {
                    if (entry.beside) {
                      return null;
                    }
                    const next = series[index + 1];
                    const extra = next?.beside ? next : null;
                    return (
                      <span
                        key={entry.label}
                        className="flex items-center gap-1.5 whitespace-nowrap"
                      >
                        <span
                          className="size-1.5 rounded-full"
                          style={{ backgroundColor: entry.color }}
                        />
                        <span className="max-w-40 truncate text-muted-foreground">
                          {entry.label}
                        </span>
                        <span className="ml-auto flex min-w-0 flex-wrap justify-end gap-x-1 pl-2 font-medium tabular-nums text-foreground">
                          <span>{formatValue(entry.values[hover] ?? null, hover, entry)}</span>
                          {extra && extra.values[hover] != null ? (
                            <span className="inline-block font-normal text-muted-foreground">
                              {` · ${extra.label} ${formatValue(extra.values[hover], hover, extra)}`}
                            </span>
                          ) : null}
                        </span>
                      </span>
                    );
                  })}
                </div>
              </div>
            </>
          )}
        </div>
        {axis.length > 0 && (
          <div
            aria-hidden={true}
            className="pointer-events-none absolute inset-x-0 bottom-2 hidden justify-between px-4 text-ui-10 leading-none tabular-nums text-muted-foreground [@container(min-height:3rem)]:flex"
          >
            {axis.map((t) => (
              <span key={t}>{axisLabel(t, maxWindowMs)}</span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
