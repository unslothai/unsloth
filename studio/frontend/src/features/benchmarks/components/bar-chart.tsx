// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Horizontal bars on one axis with an optional min-max whisker, shared by every Benchmarks tab.

import {
  Fragment,
  type ReactElement,
  type RefObject,
  memo,
  useState,
} from "react";
import {
  type Ink,
  type Tip,
  ChartFrame,
  chartHead,
  chartHeight,
  fitText,
  footerLines,
  textWidth,
  useChartWidth,
  useInk,
} from "./chart-frame";
import {
  EXPORT_PAD,
  TOP,
  barColumns,
  barPath,
  clampWhisker,
  layoutBars,
  shownTicks,
  tickText,
} from "./chart-math";

export interface BarRow {
  key?: string;
  label: string;
  value: number;
  low?: number | null;
  high?: number | null;
  color: string;
  quiet?: boolean;
  tail?: string;
  tip: string[];
}

export interface BarGroup {
  key?: string;
  label?: string;
  rows: BarRow[];
}

export interface PendingBar {
  label: string;
  color: string;
  status: string;
  active: boolean;
}

export interface BarRowsProps {
  groups: BarGroup[];
  pending?: PendingBar[];
  max: number;
  format: (value: number) => string;
  tickFormat?: (tick: number) => string;
  axisLabel: string;
  marker?: number | null;
  /** Labels of the chart above or below, so both start their bars at the same place. */
  alignWith?: string[];
  width: number;
  ink: Ink;
  onTip: (tip: Tip | null) => void;
}

const layoutOf = (groups: BarGroup[], pending: PendingBar[], width: number) =>
  layoutBars(
    groups.map((g) => ({ labelled: !!g.label, rows: g.rows.length })),
    pending.length,
    width,
  );

export function barRowsHeight(
  groups: BarGroup[],
  pending: PendingBar[],
  width: number,
): number {
  return layoutOf(groups, pending, width).plotH;
}

const TAIL_GAP = 8;

export function BarRows({
  groups,
  pending = [],
  max,
  format,
  tickFormat = tickText,
  axisLabel,
  marker = null,
  alignWith = [],
  width,
  ink: { ink, muted, grid, card },
  onTip,
}: BarRowsProps): ReactElement {
  const [hover, setHover] = useState<string | null>(null);
  const layout = layoutOf(groups, pending, width);
  const { stacked, rowH: ROW_H, barH: BAR_H, barDy, fontSize: FS, bottom } =
    layout;
  const rows = groups.flatMap((g) => g.rows);
  const valueW = (r: BarRow) =>
    textWidth(format(r.value), FS, 650) +
    (r.tail ? TAIL_GAP + textWidth(r.tail, FS) : 0);
  const { left, right } = stacked
    ? { left: 0, right: 0 }
    : barColumns(
        width,
        Math.max(
          0,
          ...rows.map((r) => textWidth(r.label, FS)),
          ...alignWith.map((l) => textWidth(l, FS)),
          ...pending.map((p) => textWidth(p.label, FS)),
        ),
        Math.max(0, ...rows.map(valueW)),
      );
  const plotW = width - left - right;
  const x = (v: number) => left + (v / max) * plotW;
  // A heading over the first row sits above the plot, so the lines start under it.
  const plotTop = (layout.headTops[0] != null ? (layout.rowTops[0][0] ?? TOP) : TOP) - 4;
  const cap = (v: number) => Math.min(max, Math.max(0, v));
  /** A row's name: beside its bar, or on the line above it next to a value this wide. */
  const name = (rowTop: number, besides: number) =>
    stacked
      ? { x: 0, y: rowTop + 15, room: width - besides - 12, anchor: "start" as const }
      : {
          x: left - 14,
          y: rowTop + ROW_H / 2 + 4.5,
          room: left - 14,
          anchor: "end" as const,
        };
  // The end ticks sit on the chart's edges when stacked, where centred text would be cut.
  const tickAnchor = (t: number) =>
    !stacked ? "middle" : t === 0 ? "start" : t === max ? "end" : "middle";
  // Drawn after the baseline marker and edged in the card's colour, so no line strikes through text.
  const halo = {
    stroke: card,
    strokeWidth: 4,
    strokeLinejoin: "round" as const,
    paintOrder: "stroke",
  };
  return (
    <g>
      {shownTicks(max, plotW).map((t) => (
        <g key={t}>
          <line
            x1={x(t)}
            x2={x(t)}
            y1={plotTop}
            y2={bottom + 4}
            stroke={grid}
            strokeWidth={1}
          />
          <text
            x={x(t)}
            y={bottom + 20}
            fontSize={11}
            textAnchor={tickAnchor(t)}
            fill={muted}
          >
            {tickFormat(t)}
          </text>
        </g>
      ))}
      <text
        x={left + plotW / 2}
        y={bottom + 40}
        fontSize={11}
        textAnchor="middle"
        fill={muted}
      >
        {axisLabel}
      </text>
      {groups.map((g, gi) => {
        const headTop = layout.headTops[gi];
        return (
          <Fragment key={g.key ?? g.label ?? gi}>
            {headTop !== null && g.label && (
              <text
                x={0}
                y={headTop + 20}
                fontSize={12.5}
                fontWeight={600}
                fill={ink}
                {...halo}
              >
                {fitText(g.label, width, 12.5)}
              </text>
            )}
            {g.rows.map((r, i) => {
              const top = layout.rowTops[gi][i];
              const y = top + barDy;
              const cy = y + BAR_H / 2;
              const whisker = clampWhisker(r.low, r.high, max);
              const id = `${gi}-${r.key ?? r.label}`;
              return (
                <g key={r.key ?? r.label}>
                  {hover === id && (
                    <rect
                      x={0}
                      y={top + 1}
                      width={width}
                      height={ROW_H - 2}
                      rx={6}
                      fill={ink}
                      fillOpacity={0.05}
                    />
                  )}
                  <path
                    d={barPath(
                      left,
                      Math.max(left + 2, x(cap(r.value))),
                      y,
                      BAR_H,
                      5,
                    )}
                    fill={r.color}
                  />
                  {whisker && (
                    <g stroke={ink} strokeOpacity={0.5} strokeWidth={1.25}>
                      <line
                        x1={x(whisker[0])}
                        x2={x(whisker[1])}
                        y1={cy}
                        y2={cy}
                      />
                      <line
                        x1={x(whisker[0])}
                        x2={x(whisker[0])}
                        y1={cy - 3}
                        y2={cy + 3}
                      />
                      <line
                        x1={x(whisker[1])}
                        x2={x(whisker[1])}
                        y1={cy - 3}
                        y2={cy + 3}
                      />
                    </g>
                  )}
                </g>
              );
            })}
          </Fragment>
        );
      })}
      {marker !== null &&
        // Stacked, it crosses the bars only: the names sit in its way.
        (stacked
          ? layout.rowTops.flat().map((t) => [t + barDy - 3, t + barDy + BAR_H + 3])
          : [[plotTop, bottom + 4]]
        ).map(([y1, y2]) => (
          <line
            key={y1}
            x1={x(marker)}
            x2={x(marker)}
            y1={y1}
            y2={y2}
            stroke={muted}
            strokeWidth={1.25}
            strokeDasharray="4 4"
          />
        ))}
      {groups.map((g, gi) =>
        g.rows.map((r, i) => {
          const top = layout.rowTops[gi][i];
          const id = `${gi}-${r.key ?? r.label}`;
          const at = name(top, valueW(r));
          const end = cap(Math.max(r.value, r.high ?? r.value));
          return (
            <g
              key={id}
              onMouseEnter={() => {
                setHover(id);
                onTip({
                  x: x(cap(r.value)),
                  y: top + barDy + BAR_H / 2,
                  lines: r.tip,
                });
              }}
              onMouseLeave={() => {
                setHover(null);
                onTip(null);
              }}
            >
              <text
                x={at.x}
                y={at.y}
                fontSize={FS}
                textAnchor={at.anchor}
                fill={r.quiet ? muted : ink}
                {...halo}
              >
                {fitText(r.label, at.room, FS)}
              </text>
              <text
                x={stacked ? width : x(end) + 10}
                y={at.y}
                fontSize={FS}
                textAnchor={stacked ? "end" : "start"}
                fill={ink}
                {...halo}
              >
                <tspan fontWeight={650}>{format(r.value)}</tspan>
                {r.tail && (
                  <tspan dx={TAIL_GAP} fill={muted}>
                    {r.tail}
                  </tspan>
                )}
              </text>
              <rect x={0} y={top} width={width} height={ROW_H} fill="transparent" />
            </g>
          );
        }),
      )}
      {pending.map((p, j) => {
        const y = layout.pendingTops[j] + barDy;
        const at = name(layout.pendingTops[j], textWidth(p.status, 11));
        return (
          <g key={`pending-${p.label}`}>
            <text
              x={at.x}
              y={at.y}
              fontSize={FS}
              textAnchor={at.anchor}
              fill={p.active ? ink : muted}
              {...halo}
            >
              {fitText(p.label, at.room, FS)}
            </text>
            <rect
              x={left}
              y={y}
              width={plotW}
              height={BAR_H}
              rx={5}
              fill={p.active ? p.color : grid}
              fillOpacity={p.active ? 0.22 : 0.25}
              className={p.active ? "motion-safe:animate-pulse" : undefined}
            />
            <text
              x={stacked ? width : left + 10}
              y={stacked ? at.y : at.y - 0.5}
              fontSize={11}
              textAnchor={stacked ? "end" : "start"}
              fill={p.active ? ink : muted}
            >
              {p.status}
            </text>
          </g>
        );
      })}
    </g>
  );
}

export const BarChart = memo(function BarChart({
  title,
  subtitle,
  footer = [],
  bare = true,
  svgRef,
  ...rows
}: Omit<BarRowsProps, "ink" | "onTip" | "width"> & {
  title: string;
  subtitle?: string;
  footer?: string[];
  /** On screen: no title, subtitle or fine print. The page around it already says them. */
  bare?: boolean;
  svgRef?: RefObject<SVGSVGElement | null>;
}): ReactElement {
  const ink = useInk();
  const [tip, setTip] = useState<Tip | null>(null);
  const [frameRef, width] = useChartWidth(bare);
  const pad = bare ? 0 : EXPORT_PAD;
  const head = chartHead(bare, subtitle);
  const plotH = barRowsHeight(rows.groups, rows.pending ?? [], width - 2 * pad);
  const footLines = footerLines(bare, footer);
  return (
    <ChartFrame
      title={title}
      subtitle={subtitle}
      footLines={footLines}
      bare={bare}
      head={head}
      plotH={plotH}
      height={chartHeight(head, plotH, footLines)}
      width={width}
      frameRef={frameRef}
      card={ink.card}
      ink={ink.ink}
      muted={ink.muted}
      svgRef={svgRef}
      tip={tip}
      onMouseLeave={() => setTip(null)}
    >
      <g transform={`translate(${pad}, 0)`}>
        <BarRows
          {...rows}
          width={width - 2 * pad}
          ink={ink}
          onTip={(t) => setTip(t && { ...t, x: t.x + pad, y: head + t.y })}
        />
      </g>
    </ChartFrame>
  );
});
