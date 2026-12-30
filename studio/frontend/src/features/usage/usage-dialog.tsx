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
import { type Locale, useLocale, useT } from "@/i18n";
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import { useTimeFormat, withTimeFormat } from "@/lib/time-format";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { Download01Icon, Refresh01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useMemo, useState } from "react";
import { exportUsageCsv, useUsageReport } from "./usage-api";
import { type TimeLabel, UsageChart } from "./usage-chart";
import {
  closeUsage,
  openUsage,
  useUsageDialogStore,
} from "./usage-dialog-store";
import { UsageLimits, useFullestLimit } from "./usage-limits";
import { UsageList } from "./usage-list";
import { UsageModelDialog } from "./usage-model-dialog";
import { costLabel, formatAmount } from "./usage-parts";
import {
  LOCAL_PROVIDER,
  TOKEN_KINDS,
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
  amountsByKind,
  byAmount,
  cacheShare,
  cacheUnknownInput,
  chartLines,
  formatCost,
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

const CHIP =
  "flex h-8 max-w-56 cursor-pointer items-center gap-2 rounded-full px-3 text-ui-13 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring";
const CHIP_ON = "bg-accent text-foreground";
const CHIP_OFF =
  "text-muted-foreground hover:bg-accent/50 hover:text-foreground";

function ProviderChips({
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
  const known = report.providers.some(({ id }) => id === report.provider);
  return (
    <fieldset className="-mx-1 flex flex-wrap gap-1">
      <legend className="sr-only">Provider</legend>
      <button
        type="button"
        aria-pressed={!report.provider}
        onClick={() => onChoose(undefined)}
        className={cn(CHIP, report.provider ? CHIP_OFF : CHIP_ON)}
      >
        All
      </button>
      {byAmount(report.providers, "tokens").map((provider) => (
        <button
          key={provider.id}
          type="button"
          aria-pressed={provider.id === report.provider}
          title={provider.label}
          onClick={() =>
            onChoose(provider.id === report.provider ? undefined : provider.id)
          }
          className={cn(
            CHIP,
            provider.id === report.provider ? CHIP_ON : CHIP_OFF,
          )}
        >
          <span
            className="size-2 shrink-0 rounded-full"
            style={{ backgroundColor: color(provider.id) }}
          />
          <span className="truncate">{provider.label}</span>
          <span className="shrink-0 tabular-nums opacity-70">
            {metric === "cost"
              ? costLabel(provider, provider.id, locale)
              : formatAmount(provider.totalTokens, metric, locale)}
          </span>
        </button>
      ))}
      {report.provider && !known ? (
        <span className={cn(CHIP, CHIP_ON, "cursor-default")}>No usage</span>
      ) : null}
    </fieldset>
  );
}

function UsageTile({
  label,
  value,
  hint,
  title,
  active,
  onSelect,
}: {
  label: string;
  value: string;
  hint: string;
  title?: string;
  active: boolean;
  onSelect: () => void;
}): ReactElement {
  return (
    <button
      type="button"
      aria-pressed={active}
      title={title}
      onClick={onSelect}
      className={cn(
        "flex min-w-0 cursor-pointer flex-col gap-1 rounded-2xl px-4 py-3.5 text-left transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring max-sm:px-3 max-sm:py-3",
        active
          ? "bg-control-accent/12 ring-1 ring-control-accent/50"
          : "bg-muted/60 hover:bg-muted",
      )}
    >
      <span className="truncate text-ui-13 text-muted-foreground">{label}</span>
      <span className="truncate font-heading text-[calc(26px*var(--ui-font-scale,1))] font-semibold leading-tight tracking-[-0.02em] tabular-nums text-foreground max-sm:text-ui-21">
        {value}
      </span>
      <span className="truncate text-ui-12 text-muted-foreground max-sm:hidden">
        {hint}
      </span>
    </button>
  );
}

function UsageTiles({
  report,
  view,
  onView,
}: {
  report: UsageReport | null;
  view: UsageViewName;
  onView: (view: UsageViewName) => void;
}): ReactElement {
  const locale = useLocale();
  const limit = useFullestLimit();
  const totals = report?.totals;
  const trend = report
    ? trendPercent(report.totals.totalTokens, report.previousTotalTokens)
    : null;
  const local = report?.models.every(
    ({ provider }) => provider === LOCAL_PROVIDER,
  );
  const requests = totals
    ? `${formatAmount(totals.requests, "tokens", locale)} ${totals.requests === 1 ? "request" : "requests"}`
    : "";
  return (
    <fieldset className="grid grid-cols-3 gap-3 max-sm:gap-2">
      <legend className="sr-only">Show</legend>
      <UsageTile
        label="Tokens"
        value={
          totals ? formatAmount(totals.totalTokens, "tokens", locale) : "–"
        }
        title={
          totals && formatAmount(totals.totalTokens, "tokens", locale, true)
        }
        hint={
          report && trend !== null
            ? `${requests} · ${trend > 0 ? "+" : ""}${trend}% from the ${PERIOD[report.range]} before`
            : requests
        }
        active={view === "tokens"}
        onSelect={() => onView("tokens")}
      />
      <UsageTile
        label="Cost"
        value={
          totals?.requests
            ? costLabel(totals, local ? LOCAL_PROVIDER : undefined, locale)
            : "–"
        }
        hint="Estimated from API prices"
        active={view === "cost"}
        onSelect={() => onView("cost")}
      />
      <UsageTile
        label="Limits"
        value={limit?.value ?? "None"}
        hint={limit?.hint ?? "Set how much you can use"}
        active={view === "limits"}
        onSelect={() => onView("limits")}
      />
    </fieldset>
  );
}

function TokenMix({
  totals,
  metric,
}: { totals: UsageTokens; metric: UsageMetric }): ReactElement {
  const locale = useLocale();
  const cached = cacheShare(totals);
  const unknown = cacheUnknownInput(totals);
  const saved = totals.cost?.cacheSavings ?? 0;
  const parts = amountsByKind(totals, metric).map(({ kind, value }) => {
    const shown = formatAmount(value, metric, locale);
    const percent = kind === "cacheRead" && metric === "tokens" ? cached : null;
    return {
      label: TOKEN_KINDS[kind].label,
      value: percent === null ? shown : `${shown} (${shareLabel(percent)})`,
      title:
        percent !== null && unknown > 0
          ? `${formatAmount(unknown, "tokens", locale)} input tokens had no cache figure`
          : formatAmount(value, metric, locale, true),
    };
  });
  if (metric === "cost" && saved > 0) {
    parts.push({
      label: "Saved by caching",
      value: formatCost(saved, locale),
      title: "",
    });
  }
  return (
    <dl className="flex flex-wrap gap-x-6 gap-y-1 px-1 text-ui-12">
      {parts.map(({ label, value, title }) => (
        <div key={label} className="flex gap-1.5" title={title || undefined}>
          <dt className="text-muted-foreground">{label}</dt>
          <dd className="tabular-nums text-foreground">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

function UsageReportView({
  report,
  stale,
  metric,
  onProvider,
}: {
  report: UsageReport;
  stale: boolean;
  metric: UsageMetric;
  onProvider: (provider: string | undefined) => void;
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
  const cloud = byAmount(report.providers, "tokens").filter(
    (row) =>
      row.kind !== "local" && (!report.provider || row.id === report.provider),
  );
  const unpriced = cloud.reduce(
    (sum, row) => sum + row.totalTokens - row.pricedTokens,
    0,
  );
  const model = report.models.find(({ id }) => id === opened);

  if (totals.requests === 0) {
    return (
      <p
        className={cn(
          "py-24 text-center text-sm text-muted-foreground transition-opacity",
          stale && "opacity-60",
        )}
      >
        {`No usage in the last ${period}. Chats and requests to this server's API are counted here.`}
      </p>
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
      <section
        aria-label={`${metric === "cost" ? "Cost" : "Tokens"} per ${hourly ? "hour" : "day"}`}
        className="flex flex-col gap-4"
      >
        <ProviderChips report={report} metric={metric} onChoose={onProvider} />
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
            None of the models used here has a known price.
          </p>
        )}
        <TokenMix totals={totals} metric={metric} />
        {metric === "cost" ? (
          <p className="px-1 text-ui-12 text-muted-foreground">
            {[
              "Not a bill: a subscription costs what its plan costs.",
              unpriced > 0
                ? `${formatAmount(unpriced, "tokens", locale)} tokens are left out because their price is not known.`
                : null,
            ]
              .filter(Boolean)
              .join(" ")}
          </p>
        ) : null}
      </section>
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
            <UsageTiles report={report} view={view} onView={setView} />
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
