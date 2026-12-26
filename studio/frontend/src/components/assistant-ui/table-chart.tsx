// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import { useLocale } from "@/i18n";
import { type CSSProperties, useLayoutEffect, useRef, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  Line,
  LineChart,
  ReferenceLine,
  XAxis,
  YAxis,
} from "recharts";
import { SidewaysScroll } from "./markdown-table";
import type { ChartPanel, TableNumbers } from "./reply-shapes";

// Without --chart-2, as the first two are both green.
const COLORS = ["var(--chart-1)", "var(--chart-3)", "var(--chart-5)", "var(--chart-4)"];
const BAR = 24;

type Row = { label: string; at: number; names: string[]; values: number[]; texts: string[] };

const rowsOf = ({ labels, positions }: TableNumbers, { series }: ChartPanel): Row[] =>
  labels.map((label, row) => ({
    label,
    at: positions[row],
    names: series.map((one) => one.name),
    values: series.map((one) => one.values[row]),
    texts: series.map((one) => one.texts[row]),
  }));

const configOf = ({ series }: ChartPanel) =>
  Object.fromEntries(series.map((one, at) => [`s${at}`, { label: one.name, color: COLORS[at] }]));

/** The row under the pointer, with its cells as they are written. */
const tooltip = (
  <ChartTooltipContent
    className="[&_.font-mono]:font-sans"
    labelFormatter={(_, payload) => payload[0]?.payload.label}
    formatter={(_value, _name, item, at) => [item.payload.texts[at], item.payload.names[at]]}
  />
);

/** Four or five round numbers around all values. */
function ticksAround(values: number[]): number[] {
  const [low, high] = [Math.min(...values), Math.max(...values)];
  const rough = (high - low || Math.abs(high) || 1) / 4;
  const size = 10 ** Math.floor(Math.log10(rough));
  const step = size * ([1, 2, 2.5, 5].find((times) => times * size >= rough) ?? 10);
  const first = Math.floor(low / step);
  const last = Math.max(first + 1, Math.ceil(high / step));
  return Array.from({ length: last - first + 1 }, (_, at) => (first + at) * step);
}

/** The size of a rem and of texts in the chart's own font, known once the chart is on the page. */
type Measure = { rem: number; widest: (texts: string[]) => number };

function useMeasure() {
  const box = useRef<HTMLDivElement>(null);
  const [measure, setMeasure] = useState<Measure>({ rem: 16, widest: () => 0 });
  useLayoutEffect(() => {
    const context = document.createElement("canvas").getContext("2d");
    if (!box.current || !context) return;
    const { fontFamily, fontSize } = getComputedStyle(box.current);
    context.font = `${fontSize} ${fontFamily}`;
    setMeasure({
      rem: Number.parseFloat(getComputedStyle(document.documentElement).fontSize),
      widest: (texts) => Math.max(...texts.map((text) => context.measureText(text).width)),
    });
  }, []);
  return { box, measure };
}

type PanelProps = { chart: TableNumbers; panel: ChartPanel; measure: Measure };

const namesOf = ({ series }: ChartPanel) => series.map((one) => one.name).join(", ");

function LinePanel({ chart, panel, measure: { widest } }: PanelProps) {
  const locale = useLocale();
  const ticks = ticksAround(panel.series.flatMap((one) => one.values));
  const [bottom, top] = [ticks[0], ticks[ticks.length - 1]];
  const number = new Intl.NumberFormat(locale, {
    maximumSignificantDigits: 6,
    notation: Math.max(-bottom, top) < 10_000 ? "standard" : "compact",
  });
  // A table can begin with its latest year.
  const rows = rowsOf(chart, panel).sort((a, b) => a.at - b.at);
  const labels = new Map(rows.map((row) => [row.at, row.label]));
  // The halves of the first and the last label that stand past the line.
  const left = widest([rows[0].label]) / 2 - widest(ticks.map((tick) => number.format(tick)));
  const right = widest([rows[rows.length - 1].label]) / 2;
  return (
    <ChartContainer config={configOf(panel)} className="aui-md-chart-plot aspect-auto">
      <LineChart
        data={rows}
        margin={{ top: 8, right: Math.max(12, right), bottom: 0, left: Math.max(0, left) }}
        aria-label={namesOf(panel)}
      >
        <CartesianGrid vertical={false} />
        <XAxis
          dataKey="at"
          type="number"
          domain={["dataMin", "dataMax"]}
          ticks={rows.map((row) => row.at)}
          tickFormatter={(at) => labels.get(at) ?? ""}
          interval="equidistantPreserveEnd"
          minTickGap={16}
          tickMargin={8}
          tickLine={false}
          axisLine={false}
        />
        <YAxis
          width="auto"
          domain={[bottom, top]}
          ticks={ticks}
          tickFormatter={(value) => number.format(value)}
          tickMargin={6}
          tickLine={false}
          axisLine={false}
        />
        <ChartTooltip isAnimationActive={false} content={tooltip} />
        {panel.series.map((_, at) => (
          <Line
            key={at}
            dataKey={`values.${at}`}
            name={`s${at}`}
            type="linear"
            stroke={COLORS[at]}
            strokeWidth={2}
            strokeLinecap="round"
            strokeLinejoin="round"
            dot={false}
            activeDot={{ r: 4, strokeWidth: 2, stroke: "var(--background)" }}
            isAnimationActive={false}
          />
        ))}
      </LineChart>
    </ChartContainer>
  );
}

function BarPanel({ chart, panel, measure: { rem, widest } }: PanelProps) {
  const { labels } = chart;
  const { series } = panel;
  // Bars take 1.75rem, or the width of the texts on them. Long labels break into up to three lines.
  const bar = Math.max(1.75 * rem, widest(series.flatMap((one) => one.texts)) + 8);
  const words = widest(labels.flatMap((label) => label.split(/(?<=[\s_/-])/)));
  const label = Math.min(8 * rem, Math.max(words, widest(labels) / 2.5));
  const row = Math.max(bar * series.length + rem, label + 8);
  const all = series.flatMap((one) => one.values);
  const [bottom, top] = [Math.min(0, ...all), Math.max(0, ...all)];
  return (
    <SidewaysScroll>
      <div style={{ minWidth: row * labels.length }}>
        <ChartContainer config={configOf(panel)} className="aui-md-chart-plot aspect-auto">
          <BarChart
            data={rowsOf(chart, panel)}
            barSize={BAR}
            barGap={bar - BAR}
            margin={{ top: 20, right: 0, bottom: bottom < 0 ? 20 : 0, left: 0 }}
            aria-label={namesOf(panel)}
          >
            <XAxis dataKey="at" hide={true} />
            <YAxis hide={true} domain={[bottom, top === bottom ? 1 : top]} />
            <ChartTooltip isAnimationActive={false} content={tooltip} />
            {series.map((_, at) => (
              <Bar
                key={at}
                dataKey={`values.${at}`}
                name={`s${at}`}
                fill={COLORS[at]}
                radius={[4, 4, 0, 0]}
                isAnimationActive={false}
              >
                <LabelList
                  // Recharts breaks a text at its spaces, to the width of the bar.
                  dataKey={({ texts }) => (texts as string[])[at].replaceAll(" ", "\u00A0")}
                  position="top"
                  fill="var(--foreground)"
                />
              </Bar>
            ))}
            <ReferenceLine y={0} stroke="var(--border)" />
          </BarChart>
        </ChartContainer>
        <div className="aui-md-chart-labels" style={{ "--rows": labels.length } as CSSProperties}>
          {labels.map((text, at) => (
            <span key={at} dir="auto" title={text}>
              {text}
            </span>
          ))}
        </div>
      </div>
    </SidewaysScroll>
  );
}

/** The numbers of a table, drawn below it. */
export function TableChart({ chart }: { chart: TableNumbers }) {
  const { box, measure } = useMeasure();
  const Panel = chart.kind === "line" ? LinePanel : BarPanel;
  return (
    <div ref={box} className="aui-md-chart" dir="ltr">
      {chart.panels.map((panel, at) => (
        <div key={at}>
          <div className="aui-md-chart-names">
            {panel.series.map((one, series) => (
              <span key={series} dir="auto">
                <i style={{ background: COLORS[series] }} />
                {one.name}
              </span>
            ))}
          </div>
          <Panel chart={chart} panel={panel} measure={measure} />
        </div>
      ))}
    </div>
  );
}
