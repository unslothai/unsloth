// SPDX-License-Identifier: AGPL-3.0-only
import { DisclosureSummary } from "@/components/context-summary";
import { getLocale, useT } from "@/i18n";
import { downloadBlobStreaming, isDownloadCancelled } from "@/lib/native-files";
import { useEffect, useRef, useState } from "react";
import {
  type Archive,
  type ArchiveDates,
  type HostUsage,
  allDates,
  canReadArchiveDay,
  validDates,
} from "./energy-archive.ts";
import { type Activity, guardUsage, readArchive, readUsage, usePower } from "./energy-collector";
import { reportReader } from "./energy-reports.ts";
import { type UsageFilter, sameUsers, usageCsv } from "./energy-usage.ts";

export const energyField =
  "min-w-0 rounded-md border bg-background px-2 py-1.5 text-sm text-foreground";
export const energyButton = `${energyField} hover:bg-muted disabled:opacity-40`;

export const fmt = (x: number) =>
  x.toLocaleString(undefined, {
    maximumFractionDigits: 5,
    minimumFractionDigits: 2,
  });
export const symbols: Record<string, string> = {
  RUB: "₽",
  USD: "$",
  EUR: "€",
  UAH: "₴",
  GBP: "£",
  CNY: "¥",
};
export const amount = (n: number | null, c: string, estimated = false) =>
  n == null ? "—" : `${estimated ? "≈ " : ""}${fmt(n)} ${symbols[c] ?? c}`;
export const energy = (k: number) =>
  k < 1 ? `${fmt(k * 1000)} Wh` : `${fmt(k)} kWh`;

const field =
  "min-w-0 max-w-full rounded-md border bg-background px-2 py-1 text-sm text-foreground";
const button = `${field} enabled:hover:bg-muted disabled:opacity-65`;
const periods = {
  today: "electricity.today",
  month: "electricity.month",
  all: "electricity.all",
  custom: "electricity.activityCustom",
} as const;

type Props =
  | { archive: Archive; day: string; archived: true }
  | { host: Activity; archived?: false };

export function UserActivity(props: Props) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const owner = usePower((s) => s.source === "server" && !s.ownerOnly);
  if (!owner) {
    return null;
  }
  if (!props.archived) {
    return <LiveActivity host={props.host} />;
  }
  return (
    <details className="mt-1" onToggle={(e) => setOpen(e.currentTarget.open)}>
      <DisclosureSummary>{t("electricity.host")}</DisclosureSummary>
      {open && (
        <div className="mt-2 space-y-2 text-xs [overflow-wrap:anywhere]">
          <ArchivedActivity archive={props.archive} day={props.day} />
        </div>
      )}
    </details>
  );
}

function ArchivedActivity({ archive, day }: { archive: Archive; day: string }) {
  const t = useT();
  const [detail, setDetail] = useState<HostUsage | null>();
  useEffect(() => {
    setDetail(undefined);
    const reader = reportReader<string>(async (date, signal) => {
      const page = await readArchive(archive, {first:date,last:date}, 0, signal).catch(() => undefined);
      if (signal.aborted) return;
      const row = page?.days[0];
      setDetail(row && canReadArchiveDay(row) ? {rows:row.rows ?? [], incomplete:row.incomplete} : null);
    }, true);
    void reader.update(day);
    return reader.dispose;
  }, [archive, day]);
  if (detail === undefined) return <p role="status">{t("common.loading")}</p>;
  if (detail === null) return <p role="alert">{t("electricity.serverError")}</p>;
  return <ActivityTable {...detail} archived />;
}

function LiveActivity({ host }: { host: Activity }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const [filter, setFilter] = useState<UsageFilter | null>({ period: "all" });
  const today = usePower((s) => s.today);
  const zone = usePower((s) => s.usageZone);
  const ledger = usePower(
    (s) => `${s.session}:${s.revision}:${s.today}:${s.usageZone}`,
  );
  const [dates, setDates] = useState<ArchiveDates>();
  const { first, last } = dates ?? { first: today ?? "", last: today ?? "" };
  const period = filter?.period ?? "custom";
  const valid = validDates({ first, last });
  return (
    <details
      className="energy-usage w-full border-t pt-2"
      onToggle={(e) => setOpen(e.currentTarget.open)}
    >
      <DisclosureSummary value={open ? undefined : t(periods[period])}>
        {t("electricity.host")}
      </DisclosureSummary>
      {open && (
        <div className="mt-2 space-y-2 text-xs [overflow-wrap:anywhere]">
          <div className="flex flex-wrap items-end gap-2">
            <label className="grid min-w-0 gap-1">
              <bdi className="text-muted-foreground">{zone}</bdi>
              <select
                className={field}
                aria-label={`${t("electricity.host")} · ${t("electricity.period")}`}
                value={period}
                onChange={(e) => {
                  const value = e.target.value as UsageFilter["period"];
                  setFilter(value === "custom" ? null : { period: value });
                }}
              >
                {Object.entries(periods).map(([key, label]) => (
                  <option key={key} value={key}>
                    {t(label)}
                  </option>
                ))}
              </select>
            </label>
            {period === "custom" && (
              <>
                <label className="grid min-w-0 gap-1">
                  {t("electricity.from")}
                  <input
                    type="date"
                    className={field}
                    value={first}
                    required={true}
                    min={allDates.first}
                    max={last || allDates.last}
                    onChange={(e) => {
                      setDates({ first: e.target.value, last });
                      setFilter(null);
                    }}
                  />
                </label>
                <label className="grid min-w-0 gap-1">
                  {t("electricity.activityUntil")}
                  <input
                    type="date"
                    className={field}
                    value={last}
                    required={true}
                    min={first || allDates.first}
                    max={allDates.last}
                    onChange={(e) => {
                      setDates({ first, last: e.target.value });
                      setFilter(null);
                    }}
                  />
                </label>
                <button
                  type="button"
                  className={button}
                  disabled={!valid || !!filter}
                  onClick={() => {
                    // Pin the default dates too, so a midnight refresh cannot silently
                    // change the inputs while the report and export retain the old date.
                    setDates({ first, last });
                    setFilter({ period: "custom", first, last });
                  }}
                >
                  {t("common.search")}
                </button>
                {!valid && (
                  <p role="alert">
                    {t("electricity.from")} ≤ {t("electricity.activityUntil")}
                  </p>
                )}
              </>
            )}
          </div>
          {filter && (
            <ActivityResults
              key={ledger + period}
              host={host}
              filter={filter}
            />
          )}
        </div>
      )}
    </details>
  );
}

function ActivityResults({
  host,
  filter,
}: { host: Activity; filter: UsageFilter }) {
  const t = useT();
  const [result, setResult] = useState<{ host: Activity; data?: HostUsage }>();
  const reload = useRef<((input: HostUsage) => void) | null>(null);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [failed, setFailed] = useState(false);
  // This component remounts on period or ledger changes. Keep the table in
  // place on a normal refresh, but hide old names on rename or deletion.
  const current = result?.host === host;
  const inline = filter.period === "all" && !host.deferred;
  const usage =
    inline
      ? host
      : result && sameUsers(result.host, host)
        ? result.data
        : undefined;
  const updating = !inline && (loading || !current);
  // With continuous activity a newer snapshot can arrive before every
  // response. Keep the last completed, visible rows exportable in that case.
  const exportBlocked = saving || (loading && current);
  useEffect(() => {
    if (inline) {
      return;
    }
    // A selected range can change even when all-time totals stay equal.
    const reader = reportReader<HostUsage>(async (snapshot, signal) => {
      setLoading(true);
      const data = await readUsage(snapshot, filter, signal).catch(
        () => undefined,
      );
      if (!signal.aborted) {
        setResult({ host: snapshot, data });
        setLoading(false);
      }
    }, true);
    reload.current = reader.update;
    return reader.dispose;
  }, [filter, inline]);
  useEffect(() => {
    if (!inline) reload.current?.(host);
  }, [host, filter, inline]);

  async function save() {
    if (!usage || usage.rows.length === 0 || exportBlocked) {
      return;
    }
    setSaving(true);
    setFailed(false);
    try {
      guardUsage(host);
      const period =
        filter.period === "custom"
          ? `${filter.first}-${filter.last}`
          : filter.period;
      await downloadBlobStreaming(
        usageCsv(usage, t("electricity.retired")),
        `unsloth-activity-${period}.csv`,
      );
    } catch (e) {
      if (!isDownloadCancelled(e)) {
        setFailed(true);
      }
    } finally {
      setSaving(false);
    }
  }
  if (!usage) {
    return current && !loading ? (
      <div role="alert" className="flex flex-wrap items-center gap-2">
        {t("electricity.serverError")}
        <button
          type="button"
          className={button}
          onClick={() => reload.current?.(host)}
        >
          {t("electricity.reload")}
        </button>
      </div>
    ) : (
      <output className="block">{t("common.loading")}</output>
    );
  }
  return (
    <>
      <ActivityTable {...usage} />
      {updating && <output>{t("common.loading")}</output>}
      {usage.rows.length > 0 && (
        <button
          type="button"
          className={button}
          disabled={exportBlocked}
          onClick={save}
        >
          {saving ? t("common.saving") : `${t("common.export")} CSV`}
        </button>
      )}
      {failed && <p role="alert">{t("linkMenu.saveFailed")}</p>}
    </>
  );
}

function ActivityTable({
  rows,
  incomplete,
  archived = false,
}: HostUsage & { archived?: boolean }) {
  const t = useT();
  const locale = getLocale();
  const tokens = new Intl.NumberFormat(locale);
  const seconds = new Intl.NumberFormat(locale, {
    style: "unit",
    unit: "second",
  });
  return (
    <>
      {incomplete && (
        <output className="block">{t("electricity.activityGap")}</output>
      )}
      {rows.length === 0 && !incomplete && (
        <output className="block">{t("electricity.activityEmpty")}</output>
      )}
      {rows.length > 0 && (
        <>
          <p className="text-muted-foreground">{t("electricity.hostHint")}</p>
          <div
            className={archived ? undefined : "max-h-64 overflow-y-auto"}
            tabIndex={archived ? undefined : 0}
          >
            <table
              className="w-full table-fixed text-end tabular-nums"
              aria-label={t("electricity.host")}
            >
              <thead className="text-muted-foreground">
                <tr>
                  <th scope="col" className="text-start font-medium">
                    {t("auth.username")}
                  </th>
                  <th scope="col" className="px-1 text-end font-medium">
                    {t("electricity.tokens")}
                  </th>
                  <th scope="col" className="text-end font-medium">
                    {t("electricity.activeTime")}
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y">
                {rows.map((row) => (
                  <tr key={row.kind === "user" ? row.label : ""}>
                    <th scope="row" className="py-1 text-start font-normal">
                      <bdi>
                        {row.kind === "user"
                          ? row.label
                          : t("electricity.retired")}
                      </bdi>
                    </th>
                    <td className="px-1">{tokens.format(row.tokens)}</td>
                    <td>{seconds.format(row.seconds)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </>
  );
}
