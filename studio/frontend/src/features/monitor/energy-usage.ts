// SPDX-License-Identifier: AGPL-3.0-only
import {
  type ArchiveDates,
  type HostUsage,
  validDates,
  validUsage,
} from "./energy-archive.ts";

export type UsageFilter =
  | { period: "today" | "month" | "all" }
  | ({ period: "custom" } & ArchiveDates);

export function usageQuery(filter: UsageFilter, revision: number) {
  const query = new URLSearchParams({
    period: filter.period,
    expected: String(revision),
  });
  if (filter.period === "custom") {
    if (!validDates(filter)) {
      throw new Error("invalid");
    }
    query.set("first", filter.first);
    query.set("last", filter.last);
  }
  return query;
}

export function sameUsers(a: HostUsage, b: HostUsage): boolean {
  return (
    a === b ||
    (a.rows.length === b.rows.length &&
      a.rows.every(
        (row, i) =>
          row.kind === b.rows[i].kind && row.label === b.rows[i].label,
      ))
  );
}

// An ordinary power sample should not trigger another read of the activity ledger.
export function sameUsage(a: HostUsage | undefined, b: HostUsage | undefined) {
  return (
    a &&
    b &&
    a.incomplete === b.incomplete &&
    a.rows.length === b.rows.length &&
    a.rows.every((row, i) => {
      const other = b.rows[i];
      return (
        row.kind === other.kind &&
        row.label === other.label &&
        row.tokens === other.tokens &&
        row.seconds === other.seconds
      );
    })
  );
}

// Spreadsheet importers may skip leading whitespace and invisible characters.
const formula = /^[\s\p{Cc}\p{Cf}]*[=+\-@＝＋－＠\t\r\n]/u;
function csvName(name: string) {
  return `"${formula.test(name) ? "'" : ""}${name.replaceAll('"', '""')}"`;
}

export function usageCsv({ rows, incomplete }: HostUsage, retired: string) {
  if (!validUsage(rows, incomplete) || rows.length === 0) {
    throw new Error("invalid");
  }
  const lines = ["\uFEFFusername,output_tokens,active_seconds\r\n"];
  for (const row of rows) {
    const name = row.kind === "retired" ? retired : row.label;
    lines.push(`${csvName(name)},${row.tokens},${row.seconds}\r\n`);
  }
  return new Blob(lines, { type: "text/csv;charset=utf-8" });
}
