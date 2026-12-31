// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SegmentedControl } from "@/components/segmented-control";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { fetchModelCatalog } from "@/features/chat/api/providers-api";
import { type Locale, useLocale, useT } from "@/i18n";
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import { useTimeFormat, withTimeFormat } from "@/lib/time-format";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { Download01Icon, Refresh01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useEffect, useMemo, useState } from "react";
import { exportUsageCsv, useUsageReport } from "./usage-api";
import { type TimeLabel, UsageChart } from "./usage-chart";
import {
  closeUsage,
  openUsage,
  useUsageDialogStore,
} from "./usage-dialog-store";
import { UsageLimits } from "./usage-limits";
import { UsageList } from "./usage-list";
import { UsageModelDialog } from "./usage-model-dialog";
import { UsageStat, costLabel, formatAmount } from "./usage-parts";
import {
  USAGE_RANGES,
  USAGE_SOURCES,
  USAGE_VIEWS,
  type UsageMetric,
  type UsageRange,
  type UsageReport,
  type UsageSearch,
  type UsageSource,
  type UsageTokens,
  type UsageViewName,
  amount,
  byAmount,
  cacheShare,
  cacheUnknownInput,
  chargedPart,
  chartLines,
  formatCost,
  needsPrices,
  newInput,
  oneOf,
  providerColors,
  shareLabel,
  trendPercent,
} from "./usage-report";

const ALL = "all";
const PERIOD: Record<UsageRange, string> = {
  "24h": "24 hours",
  "7d": "7 days",
  "30d": "30 days",
  "90d": "90 days",
};
const RANGE_OPTIONS = [
  { value: "24h", label: "24h" },
  { value: "7d", label: "7d" },
  { value: "30d", label: "30d" },
  { value: "90d", label: "90d" },
] as const;
const VIEW_OPTIONS = [
  { value: "tokens", label: "Tokens" },
  { value: "cost", label: "Cost" },
  { value: "limits", label: "Limits" },
] as const;
const SOURCE_LABELS: Record<UsageSource, string> = {
  chats: "Chats",
  api: "API requests",
  unsloth: "Unsloth tasks",
};

function useStored<T extends string>(
  key: string,
  options: readonly T[],
  fallback: T,
): [T, (value: T) => void] {
  const [value, setValue] = useState<T>(() => {
    try {
      return oneOf(options, window.localStorage.getItem(key), fallback);
    } catch {
      return fallback;
    }
  });
  const choose = (next: T): void => {
    setValue(next);
    try {
      window.localStorage.setItem(key, next);
    } catch {
      // Storage blocked.
    }
  };
  return [value, choose];
}

function timeLabeller(hourly: boolean, locale: Locale): TimeLabel {
  return (start, full) =>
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
}

function ExportButton({
  range,
  search,
}: {
  range: UsageRange;
  search: UsageSearch;
}): ReactElement {
  const [busy, setBusy] = useState(false);
  const onExport = async (): Promise<void> => {
    setBusy(true);
    try {
      await downloadFile(
        await exportUsageCsv(range, search),
        `unsloth-token-usage-${range}.csv`,
        "text/csv",
      );
    } catch (error) {
      if (!isDownloadCancelled(error)) {
        toast.error("Could not export usage", {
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
      size="icon-sm"
      variant="ghost"
      disabled={busy}
      onClick={() => void onExport()}
      aria-label="Export CSV"
      title="Export CSV"
      className="rounded-full text-muted-foreground hover:text-foreground"
    >
      <HugeiconsIcon
        icon={Download01Icon}
        strokeWidth={1.75}
        className="size-4"
      />
    </Button>
  );
}

function ActivitySelect({
  search,
  onChange,
}: {
  search: UsageSearch;
  onChange: (search: UsageSearch) => void;
}): ReactElement {
  return (
    <Select
      value={search.source ?? ALL}
      onValueChange={(value) =>
        onChange({
          ...search,
          source: value === ALL ? undefined : (value as UsageSource),
        })
      }
    >
      <SelectTrigger size="sm" aria-label="Activity">
        <SelectValue />
      </SelectTrigger>
      <SelectContent align="end">
        <SelectItem value={ALL}>All activity</SelectItem>
        {USAGE_SOURCES.map((source) => (
          <SelectItem key={source} value={source}>
            {SOURCE_LABELS[source]}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

function ProviderList({
  report,
  metric,
  onChoose,
}: {
  report: UsageReport;
  metric: UsageMetric;
  onChoose: (provider: string | undefined) => void;
}): ReactElement {
  const locale = useLocale();
  const color = providerColors(report.providers);
  const whole = report.providers.reduce(
    (sum, row) => sum + amount(row, metric),
    0,
  );
  return (
    <ul className="flex flex-col gap-1">
      {byAmount(report.providers, metric).map((provider) => {
        const picked = provider.id === report.provider;
        const part = whole > 0 ? amount(provider, metric) / whole : 0;
        return (
          <li key={provider.id}>
            <button
              type="button"
              aria-pressed={picked}
              title={
                picked ? "Show all providers" : `Show only ${provider.label}`
              }
              onClick={() => onChoose(picked ? undefined : provider.id)}
              className={cn(
                "flex w-full min-w-0 cursor-pointer items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-ui-13 transition focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
                picked ? "bg-accent" : "hover:bg-accent/50",
                report.provider && !picked && "opacity-50 hover:opacity-100",
              )}
            >
              <span
                className="h-7 w-1 shrink-0 rounded-full"
                style={{ backgroundColor: color(provider.id) }}
              />
              <span className="flex min-w-0 flex-1 flex-col">
                <span className="truncate font-medium text-foreground">
                  {provider.label}
                </span>
                <span className="truncate text-ui-12 tabular-nums text-muted-foreground">
                  {metric === "cost" && !provider.cost
                    ? `${formatAmount(provider.totalTokens, "tokens", locale)} tokens`
                    : shareLabel(part)}
                </span>
              </span>
              <span className="shrink-0 tabular-nums text-foreground">
                {metric === "cost"
                  ? costLabel(provider, provider.id, locale)
                  : formatAmount(provider.totalTokens, metric, locale)}
              </span>
            </button>
          </li>
        );
      })}
    </ul>
  );
}

function Totals({
  totals,
  metric,
}: { totals: UsageTokens; metric: UsageMetric }): ReactElement {
  const locale = useLocale();
  const cached = cacheShare(totals);
  const unknown = cacheUnknownInput(totals);
  const count = (value: number) => ({
    value: formatAmount(value, "tokens", locale),
    title: formatAmount(value, "tokens", locale, true),
  });
  return (
    <section
      aria-label="Totals"
      className="grid grid-cols-2 gap-x-6 gap-y-4 rounded-2xl bg-muted/50 px-5 py-4 sm:grid-cols-4"
    >
      <UsageStat label="New input" {...count(newInput(totals))} />
      <UsageStat
        label={
          cached === null
            ? "Cached input"
            : `Cached input · ${shareLabel(cached)}`
        }
        value={formatAmount(totals.cachedTokens ?? 0, "tokens", locale)}
        title={
          unknown > 0
            ? `${formatAmount(unknown, "tokens", locale)} input tokens had no cache figure`
            : formatAmount(totals.cachedTokens ?? 0, "tokens", locale, true)
        }
      />
      <UsageStat label="Output" {...count(totals.outputTokens)} />
      {metric === "cost" && totals.cost ? (
        <UsageStat
          label="Saved by caching"
          value={formatCost(totals.cost.cacheSavings, locale)}
        />
      ) : (
        <UsageStat label="Requests" {...count(totals.requests)} />
      )}
    </section>
  );
}

function UsageReportView({
  report,
  stale,
  metric,
  onProvider,
  onPriced,
}: {
  report: UsageReport;
  stale: boolean;
  metric: UsageMetric;
  onProvider: (provider: string | undefined) => void;
  onPriced: () => void;
}): ReactElement {
  const locale = useLocale();
  const [opened, setOpened] = useState<string | null>(null);
  const { totals } = report;
  const period = PERIOD[report.range];
  const hourly = report.resolution === "hour";
  const timeLabel = timeLabeller(hourly, locale);
  const lines = useMemo(() => chartLines(report, metric), [report, metric]);
  const starts = useMemo(
    () => report.series.map(({ start }) => start),
    [report],
  );
  const trend = trendPercent(totals.totalTokens, report.previousTotalTokens);
  const cloud = byAmount(report.providers, "tokens").filter(
    (row) =>
      row.kind !== "local" && (!report.provider || row.id === report.provider),
  );
  const unpriced = cloud.reduce(
    (sum, row) => sum + row.totalTokens - row.pricedTokens,
    0,
  );
  const model = report.models.find(({ id }) => id === opened);
  // Tokens without a price are named beside it.
  const charged = chargedPart({ ...totals, totalTokens: totals.pricedTokens });
  const costSource = {
    all: "As charged by the provider",
    some: `${formatCost(totals.cost?.charged ?? 0, locale)} as charged, the rest at today's API prices`,
    none: "At today's API prices, not a bill",
  }[charged];

  if (totals.requests === 0) {
    return (
      <div
        className={cn(
          "flex flex-col items-center gap-3 py-24 text-center text-sm text-muted-foreground transition-opacity",
          stale && "opacity-60",
        )}
      >
        <p>
          {report.provider
            ? `No usage from this provider in the last ${period}.`
            : `No usage in the last ${period}. Chats and requests to this server's API are counted here.`}
        </p>
        {report.provider ? (
          <Button
            type="button"
            size="sm"
            variant="outline"
            onClick={() => onProvider(undefined)}
          >
            Show all providers
          </Button>
        ) : null}
      </div>
    );
  }
  return (
    <div
      className={cn(
        "flex flex-col gap-7 transition-opacity",
        stale && "opacity-60",
      )}
      aria-busy={stale}
    >
      <div className="flex flex-col gap-1">
        <p className="flex items-baseline gap-2.5">
          <span
            className="font-heading text-[calc(34px*var(--ui-font-scale,1))] font-semibold leading-none tracking-[-0.03em] tabular-nums text-foreground"
            title={formatAmount(totals.totalTokens, "tokens", locale, true)}
          >
            {metric === "cost"
              ? formatCost(totals.cost?.total ?? 0, locale)
              : formatAmount(totals.totalTokens, metric, locale)}
          </span>
          <span className="text-sm text-muted-foreground">
            {metric === "tokens"
              ? "tokens"
              : charged === "all"
                ? "charged"
                : "estimated"}
          </span>
        </p>
        <p className="text-ui-13 text-muted-foreground">
          {(metric === "cost"
            ? [
                costSource,
                unpriced > 0
                  ? `${formatAmount(unpriced, "tokens", locale)} tokens have no known price`
                  : null,
              ]
            : [
                trend === null
                  ? null
                  : `${trend > 0 ? "+" : ""}${trend}% from the ${period} before`,
                totals.cost
                  ? `about ${formatCost(totals.cost.total, locale)}`
                  : null,
              ]
          )
            .filter(Boolean)
            .join(" · ")}
        </p>
      </div>
      <div className="grid grid-cols-1 items-start gap-x-8 gap-y-5 md:grid-cols-[minmax(0,1fr)_15rem]">
        <section
          aria-label={`${metric === "cost" ? "Cost" : "Tokens"} per ${hourly ? "hour" : "day"}`}
        >
          {lines.length > 0 ? (
            <UsageChart
              starts={starts}
              lines={lines}
              metric={metric}
              timeLabel={timeLabel}
              className="h-[calc(240px*var(--ui-space-scale,1))]"
            />
          ) : (
            <p className="flex min-h-40 items-center justify-center text-sm text-muted-foreground">
              The models used here are free or have no known price.
            </p>
          )}
        </section>
        <ProviderList report={report} metric={metric} onChoose={onProvider} />
      </div>
      <Totals totals={totals} metric={metric} />
      <UsageList
        report={report}
        metric={metric}
        timeLabel={timeLabel}
        onModel={setOpened}
      />
      {model ? (
        <UsageModelDialog
          model={model}
          report={report}
          metric={metric}
          timeLabel={timeLabel}
          onPriced={onPriced}
          onClose={() => setOpened(null)}
        />
      ) : null}
    </div>
  );
}

function RefreshButton({
  refreshing,
  onRefresh,
}: { refreshing: boolean; onRefresh: () => void }): ReactElement {
  return (
    <Button
      type="button"
      size="icon-sm"
      variant="ghost"
      aria-label="Refresh usage"
      title="Refresh"
      disabled={refreshing}
      onClick={onRefresh}
      className="rounded-full text-muted-foreground hover:text-foreground max-sm:hidden"
    >
      <HugeiconsIcon
        icon={Refresh01Icon}
        strokeWidth={1.75}
        className={cn("size-4", refreshing && "animate-spin")}
      />
    </Button>
  );
}

export function UsageDialog(): ReactElement {
  const t = useT();
  useTimeFormat();
  const search = useUsageDialogStore((state) => state.search);
  const [range, setRange] = useStored(
    "unsloth_usage_range",
    USAGE_RANGES,
    "30d",
  );
  const [view, setView] = useStored<UsageViewName>(
    "unsloth_usage_view",
    USAGE_VIEWS,
    "tokens",
  );
  const { report, error, stale, loading, refresh } = useUsageReport(
    range,
    search,
  );
  const limits = view === "limits";
  const priceless = report !== null && needsPrices(report, Date.now());
  // biome-ignore lint/correctness/useExhaustiveDependencies: refresh is new on every render
  useEffect(() => {
    if (priceless) {
      fetchModelCatalog().then(refresh, () => undefined);
    }
  }, [priceless]);

  return (
    <Dialog open={true} onOpenChange={(open) => !open && closeUsage()}>
      <DialogContent
        data-testid="usage-dialog"
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          (event.currentTarget as HTMLElement).focus();
        }}
        overlayClassName="bg-black/40"
        overlayTone="strong"
        className={cn(
          "flex h-[min(920px,calc(100dvh-var(--studio-window-chrome-top,0px)-3rem))] w-[min(936px,calc(100vw-3rem))] !max-w-none flex-col gap-0 overflow-hidden p-0 outline-none",
          "max-sm:h-[calc(100dvh-var(--studio-window-chrome-top,0px))] max-sm:w-dvw",
        )}
      >
        <header className="flex shrink-0 flex-wrap items-center gap-2 pb-4 pl-7 pr-16 pt-5 max-sm:px-4">
          <DialogTitle className="max-sm:w-full max-sm:pb-1">
            {t("shell.navigation.usage")}
          </DialogTitle>
          <DialogDescription className="sr-only">
            Tokens used by your chats, API requests and Unsloth's own tasks.
          </DialogDescription>
          <SegmentedControl
            ariaLabel="Show"
            value={view}
            options={VIEW_OPTIONS}
            onValueChange={setView}
            className="w-52 sm:ml-4"
          />
          <div className="flex min-h-9 flex-wrap items-center gap-1.5 sm:ml-auto">
            {limits ? null : (
              <>
                <ActivitySelect search={search} onChange={openUsage} />
                <SegmentedControl
                  ariaLabel="Usage period"
                  value={range}
                  options={RANGE_OPTIONS}
                  onValueChange={setRange}
                  className="w-48 max-sm:w-44"
                />
                <ExportButton range={range} search={search} />
                <RefreshButton refreshing={loading} onRefresh={refresh} />
              </>
            )}
          </div>
        </header>
        <div className="min-h-0 flex-1 overflow-y-auto px-7 pb-7 pt-1 max-sm:px-4">
          <div className="flex flex-col gap-6">
            {limits ? (
              <UsageLimits />
            ) : (
              <>
                {error ? (
                  <p role="alert" className="text-ui-12 text-destructive">
                    {error}
                  </p>
                ) : null}
                {report?.recording === false ? (
                  <p className="text-ui-12 text-muted-foreground">
                    Request recording is off, so new API requests are not
                    counted. Chats still are.
                  </p>
                ) : null}
                {report ? (
                  <UsageReportView
                    report={report}
                    stale={stale}
                    metric={view}
                    onProvider={(provider) =>
                      openUsage({ ...search, provider })
                    }
                    onPriced={refresh}
                  />
                ) : error ? null : (
                  <Skeleton className="h-96 w-full rounded-2xl" />
                )}
              </>
            )}
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}
