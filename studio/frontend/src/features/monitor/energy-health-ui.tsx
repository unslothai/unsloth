// SPDX-License-Identifier: AGPL-3.0-only
import { DisclosureSummary } from "@/components/context-summary";
import { getLocale, useT } from "@/i18n";
import { memo, useEffect, useRef, useState } from "react";
import type { Sum } from "./electricity";
import { allDates, validDates } from "./energy-archive.ts";
import { readGaps, usePower } from "./energy-collector";
import {
  type GapReport,
  type MeterHealth,
  comparison,
  coveragePercent,
  displayZone,
  missingDetails,
} from "./energy-health.ts";
import { reportReader } from "./energy-reports.ts";
import { amount, energy } from "./energy-shares";

const control =
  "min-w-0 max-w-full rounded-md border bg-background px-2 py-1 text-sm text-foreground";
const warning =
  "rounded-md bg-amber-500/10 px-2 py-1 font-medium text-amber-900 dark:text-amber-200";

export function EnergyHealth() {
  const t = useT();
  const s = usePower();
  const [open, setOpen] = useState(false);
  const [date, setDate] = useState<string>();
  const { today, health, totals, usageZone } = s;
  if (
    s.source !== "server" ||
    s.ownerOnly ||
    !health ||
    !today ||
    !usageZone ||
    !totals
  )
    return null;
  const zone = displayZone(usageZone);
  const saved =
    health.savedAt === null
      ? "—"
      : new Intl.DateTimeFormat(getLocale(), {
          timeZone: zone,
          dateStyle: "medium",
          timeStyle: "medium",
          hourCycle: "h23",
        }).format(health.savedAt);
  const day = date ?? today;
  const valid = validDates({ first: day, last: today });
  return (
    <div className="energy-health w-full space-y-2 text-xs [overflow-wrap:anywhere]">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
        <span className="text-muted-foreground">
          {t("electricity.lastSaved")}
        </span>
        <bdi className="tabular-nums">
          {saved} · {zone}
        </bdi>
        {health.damaged && health.damaged.length > 0 && (
          <span role="alert" className={warning}>
            {t("electricity.damaged")}{" "}
            <bdi className="tabular-nums">
              {health.damaged.slice(0, 3).join(", ")}
              {health.damaged.length > 3 && ` (+${health.damaged.length - 3})`}
            </bdi>
          </span>
        )}
        {health.unclean && (
          <span role="alert" className={warning}>
            {t("electricity.unclean")}
          </span>
        )}
        {s.plan.enabled && health.delayed && (
          <span role="alert" className={warning}>
            {t("electricity.saveDelayed")}
          </span>
        )}
      </div>
      <PeriodComparison
        health={health}
        today={today}
        totals={totals}
        currency={s.plan.currency}
      />
      <details
        className="border-t pt-2"
        onToggle={(e) => setOpen(e.currentTarget.open)}
      >
        <DisclosureSummary className="text-sm">
          {t("electricity.quality")}
        </DisclosureSummary>
        {open && (
          <div className="mt-2 space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <input
                type="date"
                className={control}
                min={allDates.first}
                max={today}
                required={true}
                value={day}
                aria-label={`${t("electricity.quality")} · ${zone}`}
                onChange={(e) => setDate(e.target.value)}
              />
              <bdi className="text-muted-foreground">{zone}</bdi>
              <button
                type="button"
                className={control}
                onClick={() => setDate(undefined)}
              >
                {t("electricity.today")}
              </button>
            </div>
            {valid ? (
              <GapResults
                key={JSON.stringify([
                  s.session,
                  s.revision,
                  today,
                  usageZone,
                  day,
                ])}
                date={day}
                zone={zone}
                missing={day === today ? totals.Today.missing : undefined}
                // Bound refreshes for an open day. A fresh date, the first
                // reading and new loss of coverage still update immediately.
                sample={
                  day === today && totals.Today.seconds > 0
                    ? Math.floor(totals.Today.seconds / 30)
                    : undefined
                }
                estimated={day === today && !!totals.Today.estimated}
              />
            ) : (
              <p role="alert">
                {allDates.first} – {today}
              </p>
            )}
          </div>
        )}
      </details>
    </div>
  );
}

function PeriodComparison({
  health,
  today,
  totals,
  currency,
}: {
  health: MeterHealth;
  today: string;
  totals: Record<string, Sum>;
  currency: string;
}) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const relative = new Intl.RelativeTimeFormat(getLocale(), {
    numeric: "auto",
  });
  const percent = new Intl.NumberFormat(getLocale(), {
    style: "percent",
    signDisplay: "exceptZero",
    maximumFractionDigits: 1,
  });
  const change = (n: number | null) => (n === null ? "—" : percent.format(n));
  const periods = [
    {
      label: t("electricity.today"),
      date: today,
      now: totals.Today,
      previous: relative.format(-1, "day"),
      before: health.dayBefore,
      first: health.yesterday,
    },
    {
      label: t("electricity.month"),
      date: today.slice(0, 7),
      now: totals.Month,
      previous: relative.format(-1, "month"),
      before: health.monthBefore,
      first: health.previousMonth,
    },
  ];
  return (
    <details
      className="border-t pt-2"
      onToggle={(e) => setOpen(e.currentTarget.open)}
    >
      <DisclosureSummary className="text-sm">
        {t("electricity.compare")}
      </DisclosureSummary>
      {open && (
        <div className="mt-2 space-y-2">
          <p className="text-muted-foreground">
            {t("electricity.compareHint")}
          </p>
          <div className="grid gap-3 [grid-template-columns:repeat(auto-fit,minmax(min(100%,21rem),1fr))]">
            {periods.map((pair) => {
              const result = comparison(pair.now, pair.before);
              const rows = [
                {
                  label: pair.label,
                  date: pair.date,
                  sum: pair.now,
                  value: result.now,
                },
                {
                  label: pair.previous,
                  date: pair.first,
                  sum: pair.before,
                  value: result.before,
                },
              ];
              return (
                <table
                  key={pair.date}
                  className="w-full table-fixed text-end tabular-nums"
                  aria-label={pair.label}
                >
                  <thead className="text-muted-foreground">
                    <tr>
                      <th scope="col" className="text-start font-medium">
                        {t("electricity.period")}
                      </th>
                      <th scope="col" className="px-1 text-end font-medium">
                        {t("electricity.energy")}
                      </th>
                      <th scope="col" className="text-end font-medium">
                        {t("electricity.cost")}
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {rows.map(({ label, date, sum, value }) => (
                      <tr key={date}>
                        <th scope="row" className="py-1 text-start font-normal">
                          {label}
                          <bdi className="block text-muted-foreground">
                            {date}
                          </bdi>
                        </th>
                        {value.kwh === null ? (
                          <td colSpan={2}>
                            {t(
                              sum?.missing
                                ? "electricity.missing"
                                : "electricity.noReadings",
                            )}
                          </td>
                        ) : (
                          <>
                            <td className="px-1">
                              {energy(value.kwh)}
                              {!!sum?.missing && (
                                <small className="block">
                                  {t("electricity.missing")}
                                </small>
                              )}
                              {sum?.estimated && (
                                <small className="block">
                                  {t("electricity.estimated")}
                                </small>
                              )}
                            </td>
                            <td>
                              {amount(value.cost, currency, sum?.estimated)}
                              {!!sum?.unpriced && (
                                <small className="block">
                                  {t("electricity.unpriced")}
                                </small>
                              )}
                            </td>
                          </>
                        )}
                      </tr>
                    ))}
                    {result.mixed ? (
                      <tr>
                        <td className="pt-1 text-start" colSpan={3}>
                          {t("electricity.mixed")}
                        </td>
                      </tr>
                    ) : (
                      (result.kwh !== null || result.cost !== null) && (
                        <tr className="font-medium">
                          <th scope="row" className="pt-1 text-start">
                            Δ %
                          </th>
                          <td className="px-1 pt-1">{change(result.kwh)}</td>
                          <td className="pt-1">{change(result.cost)}</td>
                        </tr>
                      )
                    )}
                  </tbody>
                </table>
              );
            })}
          </div>
        </div>
      )}
    </details>
  );
}

const GapResults = memo(function GapResults({
  date,
  zone,
  missing,
  sample,
  estimated,
}: {
  date: string;
  zone: string;
  missing?: number;
  sample?: number;
  estimated: boolean;
}) {
  const t = useT();
  const [report, setReport] = useState<GapReport | null>();
  const [retry, setRetry] = useState(0);
  const reload = useRef<((day: string) => void) | null>(null);
  useEffect(() => {
    const reader = reportReader<string>(async (day, signal) => {
      const data = await readGaps(day, signal).catch(() => null);
      if (!signal.aborted) {
        setReport(data);
      }
    });
    reload.current = reader.update;
    return reader.dispose;
  }, []);
  // biome-ignore lint/correctness/useExhaustiveDependencies: these changes signal a new report even when the previous read is still running.
  useEffect(() => {
    reload.current?.(date);
  }, [date, missing, sample, estimated, retry]);
  if (report === undefined) return <output>{t("common.loading")}</output>;
  if (!report)
    return (
      <div role="alert" className="flex flex-wrap items-center gap-2">
        {t("electricity.serverError")}
        <button
          type="button"
          className={control}
          onClick={() => {
            setReport(undefined);
            setRetry((n) => n + 1);
          }}
        >
          {t("electricity.reload")}
        </button>
      </div>
    );
  const seconds = new Intl.NumberFormat(getLocale(), {
    style: "unit",
    unit: "second",
    maximumFractionDigits: 3,
  });
  const { quality, interpolations } = report;
  const twoLogs = report.rows.length > 0 && interpolations?.length;
  return (
    <>
      {quality && <CoverageTable quality={quality} />}
      {quality == null && (report.measured > 0 || report.missing > 0) && (
        <p className="text-muted-foreground">
          {t("electricity.qualityUnknown")}
        </p>
      )}
      <div
        className={
          twoLogs
            ? "grid gap-y-3 gap-x-6 [grid-template-columns:repeat(auto-fit,minmax(min(100%,21rem),1fr))]"
            : "space-y-2"
        }
      >
        <div className="min-w-0 space-y-2">
          {report.missing ? (
            <p className="font-medium">
              {t("electricity.missing")} · {seconds.format(report.missing)}
            </p>
          ) : (
            <output>
              {t(
                report.measured
                  ? "electricity.gapEmpty"
                  : "electricity.noReadings",
              )}
            </output>
          )}
          {report.rows.length > 0 && (
            <EventLog
              rows={report.rows}
              zone={zone}
              seconds={seconds}
              label={t("electricity.missing")}
            />
          )}
          {report.truncated && (
            <p className={warning}>{t("electricity.gapTruncated")}</p>
          )}
          {missingDetails(report) && (
            <p className={warning}>{t("electricity.gapUnknown")}</p>
          )}
        </div>
        {interpolations?.length || report.interpolationTruncated ? (
          <div className="min-w-0 space-y-2">
            <p className="font-medium">{t("electricity.interpolationLog")}</p>
            {!!interpolations?.length && (
              <EventLog
                rows={interpolations}
                zone={zone}
                seconds={seconds}
                label={t("electricity.interpolationLog")}
              />
            )}
            {report.interpolationTruncated && (
              <p className={warning}>{t("electricity.gapTruncated")}</p>
            )}
          </div>
        ) : (
          (report.estimated ?? estimated) && (
            <p className="text-muted-foreground">
              {t("electricity.estimated")}
            </p>
          )
        )}
      </div>
    </>
  );
});

function CoverageTable({
  quality,
}: { quality: NonNullable<GapReport["quality"]> }) {
  const t = useT();
  const percent = new Intl.NumberFormat(getLocale(), {
    style: "percent",
    maximumFractionDigits: 2,
  });
  const rows = [
    ["measured", t("electricity.qualityMeasured")],
    ["interpolated", t("electricity.qualityInterpolated")],
    ["missing", t("electricity.qualityMissing")],
  ] as const;
  return (
    <div className="space-y-1">
      <p className="text-muted-foreground">{t("electricity.qualityHint")}</p>
      {quality.partial && (
        <p className={warning}>{t("electricity.qualityPartial")}</p>
      )}
      <table
        className="w-full table-fixed text-end tabular-nums"
        aria-label={t("electricity.quality")}
      >
        <thead className="text-muted-foreground">
          <tr>
            <th scope="col" className="w-1/3 text-start font-medium">
              {t("electricity.qualityStatus")}
            </th>
            <th scope="col" className="text-end font-medium">
              {t("electricity.qualityTotal")}
            </th>
            <th scope="col" className="text-end font-medium">
              CPU
            </th>
            <th scope="col" className="text-end font-medium">
              GPU
            </th>
          </tr>
        </thead>
        <tbody className="divide-y">
          {rows.map(([field, label]) => (
            <tr key={field}>
              <th scope="row" className="py-1 text-start font-normal">
                {label}
              </th>
              <td>
                <bdi>{coveragePercent(percent, quality, field)}</bdi>
              </td>
              <td>
                <bdi>{coveragePercent(percent, quality.cpu, field)}</bdi>
              </td>
              <td>
                <bdi>{coveragePercent(percent, quality.gpu, field)}</bdi>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function EventLog({
  rows,
  zone,
  seconds,
  label,
}: {
  rows: GapReport["rows"] | NonNullable<GapReport["interpolations"]>;
  zone: string;
  seconds: Intl.NumberFormat;
  label: string;
}) {
  const t = useT();
  const clock = new Intl.DateTimeFormat(getLocale(), {
    timeZone: zone,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    timeZoneName: "shortOffset",
    hourCycle: "h23",
  });
  const sources = {
    cpu: "CPU",
    gpu: "GPU",
    both: "CPU + GPU",
    clock: t("electricity.gapClock"),
    pause: t("electricity.gapPause"),
    recovery: t("electricity.gapRecovery"),
    cadence: t("electricity.interpolationCadence"),
    fallback: t("electricity.interpolationFallback"),
  };
  return (
    // biome-ignore lint/a11y/noNoninteractiveTabindex: keyboard users need to scroll the full interval list.
    <div className="max-h-56 overflow-y-auto" tabIndex={0}>
      <table
        className="w-full table-fixed text-end tabular-nums"
        aria-label={label}
      >
        <thead className="text-muted-foreground">
          <tr>
            <th scope="col" className="text-start font-medium">
              {t("electricity.gapStart")}
            </th>
            <th scope="col" className="px-1 text-end font-medium">
              {t("electricity.gapDuration")}
            </th>
            <th scope="col" className="text-end font-medium">
              {t("electricity.gapSource")}
            </th>
          </tr>
        </thead>
        <tbody className="divide-y">
          {rows.map((row, i) => (
            // biome-ignore lint/suspicious/noArrayIndexKey: clock rollbacks can create identical intervals and rows have no local state.
            <tr className="align-top" key={i}>
              <th scope="row" className="py-1 text-start font-normal">
                <bdi>
                  {row.reason === "clock" && "≈ "}
                  {clock.format(row.start)}
                </bdi>
              </th>
              <td className="px-1 py-1">
                {row.seconds < 0.001 && "<"}
                {seconds.format(Math.max(0.001, row.seconds))}
              </td>
              <td className="py-1">
                {"source" in row ? (
                  <>
                    {sources[row.source]}
                    <span className="block text-muted-foreground">
                      {sources[row.reason]}
                    </span>
                  </>
                ) : (
                  sources[row.reason]
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
