// SPDX-License-Identifier: AGPL-3.0-only

export type HostRow = {
  label: string;
  kind: "user" | "retired";
  tokens: number;
  seconds: number;
};
export type HostUsage = { rows: HostRow[]; incomplete?: boolean };
export function validUsage(rows: HostRow[], incomplete?: boolean) {
  // Old cost shares cannot tell us how long a request was active.
  return (incomplete === undefined || typeof incomplete === "boolean") &&
    Array.isArray(rows) && rows.every(r => r && typeof r.label === "string" &&
      (r.kind === "user" || r.kind === "retired") &&
      Number.isSafeInteger(r.tokens) && r.tokens >= 0 &&
      Number.isFinite(r.seconds) && r.seconds >= 0);
}
export type Archive = {
  damaged?: boolean;
  id: string;
  source: "legacy" | "currency" | "zone";
  revision: number;
  label?: string;
  first?: string;
  last?: string;
  currency: string;
  timezone: string;
  kwh: number;
  cost: number;
  estimated?: boolean;
  unpriced: number;
  missing: number;
  tokens: number;
};
export type ArchiveSummary = Archive | (Pick<Archive, "id" | "source" | "revision"> & { damaged: true });
export type ArchiveDay = Pick<Archive, "damaged" | "kwh" | "cost" | "estimated" | "unpriced" | "missing" | "tokens"> & Partial<HostUsage> & {
  day: string;
  knownTotals?: boolean;
  cpu: number;
  gpu: number;
};
export type ArchivePage = { count: number; revision: number; days: ArchiveDay[] };
export type ArchiveDates = { first: string; last: string };
export const pageSize = 100;
export const allDates = { first: "0001-01-01", last: "9999-12-31" };

function dateOnly(s: string) {
  if (typeof s !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(s) || s < allDates.first) return false;
  const ms = Date.parse(s);
  return Number.isFinite(ms) && new Date(ms).toISOString().slice(0, 10) === s;
}
export function validDates({first, last}: ArchiveDates) {
  return dateOnly(first) && dateOnly(last) && first <= last;
}

export function validArchive(value: unknown): value is ArchiveSummary {
  if (!value || typeof value !== "object") return false;
  const a = value as Archive;
  if (typeof a.id !== "string" || !/^[a-f0-9]{32}$/.test(a.id) ||
      !Number.isSafeInteger(a.revision) || a.revision < 0 ||
      !["legacy","currency","zone"].includes(a.source) ||
      (a.damaged !== undefined && typeof a.damaged !== "boolean")) return false;
  // Only an explicitly unavailable summary may omit the financial fields.
  if (a.damaged && !("currency" in a))
    return Object.keys(a).every(k => ["id", "revision", "source", "damaged"].includes(k));
  return [a.cost, a.kwh, a.unpriced, a.missing].every(n => Number.isFinite(n) && n >= 0) &&
    (a.estimated === undefined || typeof a.estimated === "boolean") &&
    typeof a.currency === "string" && /^[A-Z]{3}$/.test(a.currency) &&
    typeof a.timezone === "string" && Number.isSafeInteger(a.tokens) && a.tokens >= 0 &&
    (a.label === undefined || typeof a.label === "string") &&
    ((a.first === undefined && a.last === undefined) ||
      (typeof a.first === "string" && typeof a.last === "string" && validDates({first:a.first,last:a.last})));
}

export function checkPage(
  page: ArchivePage, archive: Pick<Archive, "revision">, range: ArchiveDates, offset: number,
) {
  if (page?.revision !== archive.revision) throw Error("revision");
  if (!Number.isSafeInteger(page.count) || page.count < 0 ||
      !Array.isArray(page.days) || page.days.length !== Math.max(0, Math.min(pageSize, page.count - offset)) ||
      !page.days.every(d => d && dateOnly(d.day) && d.day >= range.first && d.day <= range.last &&
        validUsage(d.rows === undefined ? [] : d.rows, d.incomplete) &&
        (d.damaged === undefined || typeof d.damaged === "boolean") &&
        (d.knownTotals === undefined || (d.damaged === true && d.knownTotals === true)) &&
        (d.estimated === undefined || typeof d.estimated === "boolean") &&
        Number.isSafeInteger(d.tokens) && d.tokens >= 0 &&
        [d.kwh, d.cpu, d.gpu, d.cost, d.unpriced, d.missing].every(n => Number.isFinite(n) && n >= 0)))
    throw Error("server");
}

// checkPage validates user rows separately. A bad session need not hide settled activity.
export function canReadArchiveDay(day: ArchiveDay) {
  return !day.damaged || day.knownTotals === true;
}

// Export only validated dates, ISO currency codes and numbers. Free-form labels
// never reach spreadsheet cells. Never save a partial or mixed-revision file.
export async function archiveCsv(
  archive: Archive, range: ArchiveDates,
  read: (offset: number, remaining: ArchiveDates) => Promise<ArchivePage>,
) {
  const chunks = ["date,currency,cost,kwh,cpu_kwh,gpu_kwh,unpriced_kwh,missing_seconds,output_tokens,estimated"];
  let damaged = false;
  let remaining = range;
  let total: number | undefined;
  for (let offset = 0; ; offset += pageSize) {
    const page = await read(offset, remaining);
    checkPage(page, archive, remaining, offset);
    if (total !== undefined && page.count !== total) throw Error("revision");
    total = page.count;
    let previous = "";
    for (const d of page.days) {
      if (previous && d.day >= previous) throw Error("revision");
      previous = d.day;
      if (d.damaged) {
        // Preserve the usual schema for healthy exports, even across pages.
        if (!damaged) {
          chunks[0] += ",damaged";
          for (let i = 1; i < chunks.length; i++) chunks[i] += ",false";
          damaged = true;
        }
        if (!canReadArchiveDay(d)) {
          chunks.push([d.day, archive.currency, "", "", "", "", "", "", "", "", "true"].join(","));
          continue;
        }
      }
      chunks.push([d.day, archive.currency, d.cost, d.kwh, d.cpu, d.gpu,
        d.unpriced, d.missing, d.tokens, d.estimated ?? ""].join(",") +
        (damaged ? "," + Boolean(d.damaged) : ""));
    }
    if (offset + page.days.length === total)
      return new Blob([chunks.join("\r\n"), "\r\n"], { type: "text/csv;charset=utf-8" });
    // Days are unique and descending. Seek on the indexed date for the next
    // page instead of skipping an ever longer prefix or retaining every key.
    if (!previous || previous <= range.first) throw Error("revision");
    const last = new Date(Date.parse(previous) - 86400000).toISOString().slice(0, 10);
    remaining = { first: range.first, last };
  }
}
