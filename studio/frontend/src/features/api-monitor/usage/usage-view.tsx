// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SegmentedControl } from "@/components/segmented-control";
import { Button } from "@/components/ui/button";
import {
  type ChartConfig,
  ChartContainer,
  ChartTooltip,
} from "@/components/ui/chart";
import { Skeleton } from "@/components/ui/skeleton";
import {
  formatCompactNumber,
  formatFullNumber,
} from "@/features/profile/utils/stats-format";
import { useLocale } from "@/i18n";
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import { withTimeFormat } from "@/lib/time-format";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { Download01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, XAxis, YAxis } from "recharts";
import { exportUsageCsv, useUsageReport } from "./usage-api";
import {
  type Breakdown,
  type ChartPoint,
  type UsageReport,
  type UsageRow,
  breakdownRows,
  cacheShare,
  chartPoints,
  shareLabel,
  trendPercent,
  usageRange,
} from "./usage-report";

const RANGE_KEY = "unsloth_api_usage_range";
const SURFACE = "elevated-card bg-card";
const RANGE_OPTIONS = [
  { value: "24h", label: "24h" },
  { value: "7d", label: "7d" },
  { value: "30d", label: "30d" },
  { value: "90d", label: "90d" },
] as const;
const PERIOD = {
  "24h": "24 hours",
  "7d": "7 days",
  "30d": "30 days",
  "90d": "90 days",
} as const;

// The Monitor page's context ring colors the same three kinds alike.
const KINDS = {
  cached: { label: "Cached input", color: "var(--chart-5)" },
  fresh: { label: "New input", color: "var(--chart-3)" },
  output: { label: "Output", color: "var(--chart-1)" },
} satisfies ChartConfig;
const KIND_KEYS = ["cached", "fresh", "output"] as const;

function storedRange() {
  try {
    return usageRange(window.localStorage.getItem(RANGE_KEY));
  } catch {
    return usageRange(null);
  }
}

function UsageStat({
  label,
  value,
  title,
  hint,
}: {
  label: string;
  value: string;
  title: string;
  hint?: string;
}): ReactElement {
  return (
    <div
      className="flex min-w-0 flex-col gap-0.5 bg-card px-5 py-4"
      title={title}
    >
      <span className="truncate text-ui-12 text-muted-foreground">{label}</span>
      <span className="truncate font-heading text-ui-21 font-semibold leading-tight tracking-[-0.02em] tabular-nums text-foreground">
        {value}
      </span>
      <span className="min-h-[1lh] truncate text-ui-11 text-muted-foreground">
        {hint}
      </span>
    </div>
  );
}

function UsageChart({
  report,
  timeLabel,
}: {
  report: UsageReport;
  timeLabel: (start: number, full: boolean) => string;
}): ReactElement {
  const locale = useLocale();
  const points = useMemo(() => chartPoints(report.series), [report.series]);
  return (
    <section
      aria-label="Tokens over time"
      className={cn(SURFACE, "flex flex-col gap-3 px-5 py-4")}
    >
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
        <h2 className="text-ui-13 font-medium text-foreground">
          {report.resolution === "hour" ? "Tokens per hour" : "Tokens per day"}
        </h2>
        <div className="ml-auto flex flex-wrap gap-x-4 gap-y-1 text-ui-11 text-muted-foreground">
          {KIND_KEYS.map((key) => (
            <span key={key} className="flex items-center gap-1.5">
              <span
                className="size-2 rounded-full"
                style={{ backgroundColor: KINDS[key].color }}
              />
              {KINDS[key].label}
            </span>
          ))}
        </div>
      </div>
      <ChartContainer
        config={KINDS}
        className="h-[calc(200px*var(--ui-space-scale,1))] w-full"
      >
        <BarChart
          data={points}
          margin={{ top: 6, right: 8, bottom: 0, left: 0 }}
          accessibilityLayer={true}
        >
          <CartesianGrid vertical={false} strokeDasharray="3 3" />
          <XAxis
            dataKey="start"
            tickMargin={6}
            minTickGap={24}
            interval="preserveStartEnd"
            tickFormatter={(value) => timeLabel(Number(value), false)}
          />
          <YAxis
            tickMargin={4}
            tickCount={4}
            allowDecimals={false}
            width={48}
            tickFormatter={(value) =>
              formatCompactNumber(Number(value), locale)
            }
          />
          <ChartTooltip
            content={({ active, payload }) => {
              const point = payload?.[0]?.payload as ChartPoint | undefined;
              if (!(active && point)) {
                return null;
              }
              return (
                <div className="flex min-w-36 flex-col gap-0.5 rounded-md border border-border/60 bg-popover px-2.5 py-1.5 text-ui-11 shadow-md">
                  <span className="text-muted-foreground">
                    {timeLabel(point.start, true)}
                  </span>
                  {KIND_KEYS.map((key) => (
                    <span key={key} className="flex items-center gap-1.5">
                      <span
                        className="size-1.5 rounded-full"
                        style={{ backgroundColor: KINDS[key].color }}
                      />
                      <span className="text-muted-foreground">
                        {KINDS[key].label}
                      </span>
                      <span className="ml-auto pl-3 font-medium tabular-nums text-foreground">
                        {formatFullNumber(point[key], locale)}
                      </span>
                    </span>
                  ))}
                  <span className="flex text-muted-foreground">
                    Requests
                    <span className="ml-auto pl-3 font-medium tabular-nums text-foreground">
                      {formatFullNumber(point.requests, locale)}
                    </span>
                  </span>
                </div>
              );
            }}
          />
          {KIND_KEYS.map((key) => (
            <Bar
              key={key}
              dataKey={key}
              stackId="tokens"
              fill={KINDS[key].color}
              isAnimationActive={false}
            />
          ))}
        </BarChart>
      </ChartContainer>
    </section>
  );
}

function UsageTable({
  rows,
  heading,
  total,
}: {
  rows: readonly UsageRow[];
  heading: string;
  total: number;
}): ReactElement {
  const locale = useLocale();
  const count = (value: number | null) =>
    value === null ? "–" : formatFullNumber(value, locale);
  const cell = "px-3 py-2 text-right tabular-nums";
  return (
    <div className="overflow-x-auto pb-2">
      <table className="w-full min-w-[calc(560px*var(--ui-space-scale,1))] border-collapse text-ui-12">
        <thead>
          <tr className="text-ui-11 text-muted-foreground">
            <th scope="col" className="px-5 pb-2 text-left font-normal">
              {heading}
            </th>
            {["Requests", "Input", "Cached", "Output"].map((label) => (
              <th
                key={label}
                scope="col"
                className="px-3 pb-2 text-right font-normal"
              >
                {label}
              </th>
            ))}
            <th scope="col" className="px-5 pb-2 text-right font-normal">
              Total
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const share = total > 0 ? row.totalTokens / total : 0;
            return (
              <tr
                key={row.id}
                className="border-t border-border/60 dark:border-background"
              >
                <td className="max-w-0 px-5 py-2" style={{ width: "40%" }}>
                  <span
                    className="block truncate text-foreground"
                    title={row.detail ?? row.label}
                  >
                    {row.label}
                    {row.detail && row.detail !== row.label ? (
                      <span className="ml-2 font-mono text-ui-11 text-muted-foreground">
                        {row.detail}
                      </span>
                    ) : null}
                  </span>
                  <span className="mt-1 block h-1 overflow-hidden rounded-full bg-muted">
                    <span
                      className="block h-full rounded-full"
                      style={{
                        width: `${share * 100}%`,
                        backgroundColor: KINDS.output.color,
                      }}
                    />
                  </span>
                </td>
                <td className={cell}>{count(row.requests)}</td>
                <td className={cell}>{count(row.inputTokens)}</td>
                <td className={cn(cell, "text-muted-foreground")}>
                  {count(row.cachedTokens)}
                </td>
                <td className={cell}>{count(row.outputTokens)}</td>
                <td className="px-5 py-2 text-right font-medium tabular-nums text-foreground">
                  {count(row.totalTokens)}
                  <span className="ml-2 inline-block w-9 font-normal text-muted-foreground">
                    {shareLabel(share)}
                  </span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function ExportButton({
  range,
}: { range: UsageReport["range"] }): ReactElement {
  const [busy, setBusy] = useState(false);
  const onExport = async (): Promise<void> => {
    setBusy(true);
    try {
      await downloadFile(
        await exportUsageCsv(range),
        `unsloth-api-usage-${range}.csv`,
        "text/csv",
      );
    } catch (error) {
      if (!isDownloadCancelled(error)) {
        toast.error("Could not export token usage", {
          description: error instanceof Error ? error.message : undefined,
        });
      }
    } finally {
      setBusy(false);
    }
  };
  return (
    <Button
      type="button"
      size="sm"
      variant="outline"
      disabled={busy}
      onClick={() => void onExport()}
      className="gap-1.5 rounded-full"
    >
      <HugeiconsIcon
        icon={Download01Icon}
        strokeWidth={1.75}
        className="size-4"
      />
      Export CSV
    </Button>
  );
}

export function UsageView(): ReactElement {
  const locale = useLocale();
  const [range, setRange] = useState(storedRange);
  const [by, setBy] = useState<Breakdown>("models");
  const { report, error } = useUsageReport(range);

  // The last report stays up while the next range loads, under its own name.
  const period = PERIOD[report?.range ?? range];
  const hourly = report?.resolution === "hour";
  const timeLabel = (start: number, full: boolean): string =>
    new Date(start).toLocaleString(
      locale,
      withTimeFormat(
        hourly
          ? {
              ...(full ? { month: "short", day: "numeric" } : {}),
              hour: "numeric",
              minute: "2-digit",
            }
          : {
              ...(full ? { weekday: "short" } : {}),
              month: "short",
              day: "numeric",
            },
      ),
    );
  const chooseRange = (next: UsageReport["range"]): void => {
    setRange(next);
    try {
      window.localStorage.setItem(RANGE_KEY, next);
    } catch {
      // Storage blocked: kept for this visit only.
    }
  };

  const totals = report?.totals;
  const short = (value: number | undefined) =>
    value === undefined ? "–" : formatCompactNumber(value, locale);
  const exact = (value: number | undefined) =>
    value === undefined ? "" : formatFullNumber(value, locale);
  const trend = report
    ? trendPercent(report.totals.totalTokens, report.previousTotalTokens)
    : null;
  const cached = totals ? cacheShare(totals) : null;
  const headings: Record<Breakdown, string> = {
    models: "Model",
    keys: "API key",
    endpoints: "Endpoint",
    time: hourly ? "Hour" : "Day",
  };

  return (
    <div className="flex flex-col gap-5" data-testid="api-usage">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <SegmentedControl
          ariaLabel="Usage period"
          value={range}
          options={RANGE_OPTIONS}
          onValueChange={chooseRange}
          className="w-56"
        />
        <ExportButton range={range} />
      </div>
      {error ? (
        <p role="alert" className="text-ui-12 text-red-600 dark:text-red-400">
          {error}
        </p>
      ) : null}
      {report?.recording === false ? (
        <p className="text-ui-12 text-muted-foreground">
          Request recording is off, so new requests are not counted.
        </p>
      ) : null}
      <section
        aria-label="Usage summary"
        className="elevated-card grid grid-cols-2 gap-px overflow-hidden bg-border/60 @3xl/page:grid-cols-4 dark:bg-background"
      >
        <UsageStat
          label="Total tokens"
          value={short(totals?.totalTokens)}
          title={exact(totals?.totalTokens)}
          hint={
            trend === null
              ? undefined
              : `${trend > 0 ? "+" : ""}${trend}% vs previous ${period}`
          }
        />
        <UsageStat
          label="Input"
          value={short(totals?.inputTokens)}
          title={exact(totals?.inputTokens)}
          hint={
            cached === null
              ? undefined
              : `${Math.round(cached * 100)}% from cache`
          }
        />
        <UsageStat
          label="Output"
          value={short(totals?.outputTokens)}
          title={exact(totals?.outputTokens)}
        />
        <UsageStat
          label="Requests"
          value={short(totals?.requests)}
          title={exact(totals?.requests)}
          hint={
            totals && totals.requests > 0
              ? `${short(totals.totalTokens / totals.requests)} tokens each`
              : undefined
          }
        />
      </section>
      {report || error ? null : (
        <Skeleton className="h-60 w-full rounded-2xl" />
      )}
      {report && report.totals.requests === 0 ? (
        <p
          className={cn(
            SURFACE,
            "px-5 py-10 text-center text-sm text-muted-foreground",
          )}
        >
          {`No API requests in the last ${period}. Requests from apps and agents that use this server's API are counted here.`}
        </p>
      ) : null}
      {report && report.totals.requests > 0 ? (
        <>
          <UsageChart report={report} timeLabel={timeLabel} />
          <section
            aria-label="Usage breakdown"
            className={cn(SURFACE, "flex flex-col gap-3 pt-4")}
          >
            <div className="flex flex-wrap items-center justify-between gap-3 px-5">
              <h2 className="text-ui-13 font-medium text-foreground">
                Breakdown
              </h2>
              <SegmentedControl
                ariaLabel="Break down by"
                value={by}
                options={[
                  { value: "models", label: headings.models },
                  { value: "keys", label: headings.keys },
                  { value: "endpoints", label: headings.endpoints },
                  { value: "time", label: headings.time },
                ]}
                onValueChange={setBy}
                className="w-80 max-w-full"
              />
            </div>
            <UsageTable
              rows={breakdownRows(report, by, (start) =>
                timeLabel(start, true),
              )}
              heading={headings[by]}
              total={report.totals.totalTokens}
            />
          </section>
        </>
      ) : null}
    </div>
  );
}
