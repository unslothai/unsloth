// SPDX-License-Identifier: AGPL-3.0-only
import type { Sum } from "./electricity.ts";
import { validDates } from "./energy-archive.ts";

export type MeterHealth = {
  savedAt: number | null;
  delayed: boolean;
  yesterday: string;
  previousMonth: string;
  dayBefore: Sum | null;
  monthBefore: Sum | null;
};

const reasons = ["cpu", "gpu", "both", "clock", "pause", "recovery"] as const;
export type GapReport = {
  day: string;
  revision: number;
  timezone: string;
  missing: number;
  measured: number;
  estimated?: boolean;
  truncated: boolean;
  rows: {
    start: number;
    end: number;
    seconds: number;
    reason: (typeof reasons)[number];
  }[];
};

function timestamp(value: number) {
  return Number.isFinite(value) && Number.isFinite(new Date(value).getTime());
}

export function validHealth(
  health: MeterHealth,
  today: string,
  isTotal: (sum: Sum) => boolean,
) {
  if (!health || !validDates({ first: today, last: today })) return false;
  const previous = new Date(today);
  previous.setUTCDate(previous.getUTCDate() - 1);
  const month = new Date(today);
  month.setUTCDate(0);
  return (
    (health.savedAt === null || timestamp(health.savedAt)) &&
    typeof health.delayed === "boolean" &&
    health.yesterday === previous.toISOString().slice(0, 10) &&
    health.previousMonth === month.toISOString().slice(0, 7) &&
    (health.dayBefore === null || isTotal(health.dayBefore)) &&
    (health.monthBefore === null || isTotal(health.monthBefore))
  );
}

export function checkGaps(
  report: GapReport,
  day: string,
  revision: number,
  zone: string | undefined,
) {
  if (
    report?.day !== day ||
    report.revision !== revision ||
    report.timezone !== zone ||
    !Number.isFinite(report.missing) ||
    report.missing < 0 ||
    !Number.isFinite(report.measured) ||
    report.measured < 0 ||
    (report.estimated !== undefined && typeof report.estimated !== "boolean") ||
    typeof report.truncated !== "boolean" ||
    !Array.isArray(report.rows) ||
    report.rows.length > 128 ||
    !report.rows.every(
      (row) =>
        row &&
        timestamp(row.start) &&
        timestamp(row.end) &&
        row.end > row.start &&
        Number.isFinite(row.seconds) &&
        row.seconds > 0 &&
        reasons.includes(row.reason),
    )
  )
    throw Error("server");
  return report;
}

export function missingDetails(report: GapReport) {
  // Totals and individual intervals can accumulate different rounding errors.
  return (
    report.missing - report.rows.reduce((s, row) => s + row.seconds, 0) > 1e-6
  );
}

export function comparison(current: Sum, previous: Sum | null) {
  const mixed = !!(
    previous?.seconds &&
    current.seconds &&
    (!current.meter ||
      current.meter === "*" ||
      current.meter === "?" ||
      current.meter !== previous.meter)
  );
  const values = (sum: Sum | null) => {
    if (!sum?.seconds) return { kwh: null, cost: null };
    return {
      kwh: sum.kwh,
      cost: mixed || sum.unpriced || sum.missing ? null : sum.cost,
    };
  };
  const now = values(current);
  const before = values(previous);
  const delta = (a: number | null, b: number | null) =>
    a !== null && b ? (a - b) / b : null;
  // Interpolation supplies an amount, but neither trend should imply precision.
  const comparable = !(
    mixed ||
    current.missing ||
    previous?.missing ||
    current.estimated ||
    previous?.estimated
  );
  return {
    now,
    before,
    mixed,
    kwh: comparable ? delta(now.kwh, before.kwh) : null,
    cost: comparable ? delta(now.cost, before.cost) : null,
  };
}

// Older installations may store "local", which refers to the server's clock.
// Never substitute the viewer's time zone for an unknown server zone.
export function displayZone(zone: string) {
  try {
    new Intl.DateTimeFormat("en", { timeZone: zone });
    return zone;
  } catch {
    return "UTC";
  }
}
