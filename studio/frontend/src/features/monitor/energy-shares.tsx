// SPDX-License-Identifier: AGPL-3.0-only
import { DisclosureSummary } from "@/components/context-summary";
import { useT } from "@/i18n";
import { useState } from "react";
import type { HostRow } from "./energy-archive.ts";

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
export const amount = (n: number | null, c: string) =>
  n == null ? "—" : fmt(n) + " " + (symbols[c] ?? c);
export const energy = (k: number) => (k < 1 ? fmt(k * 1000) + " Wh" : fmt(k) + " kWh");
function UsageRow({ label, row, currency }: {
  label: string;
  row: { kwh: number; cost: number; unpriced: number };
  currency: string;
}) {
  const cost = row.unpriced && !row.cost ? "—" : amount(row.cost, currency);
  return (
    <div className="grid grid-cols-3 items-baseline gap-2 tabular-nums [overflow-wrap:anywhere]">
      <bdi>{label}</bdi>
      <span className="text-right">{energy(row.kwh)}</span>
      <span className="text-right">{cost}{row.unpriced > 0 && "*"}</span>
    </div>
  );
}
function Coverage({ row }: { row: { missing: number; unpriced: number } }) {
  const t = useT();
  return (
    <>
      {row.unpriced > 0 && <p>* {t("electricity.unpriced")} · {energy(row.unpriced)}</p>}
      {row.missing > 0 && <p>{t("electricity.missing")} · {fmt(row.missing)} s</p>}
    </>
  );
}
type Total = {kwh:number; cost:number; unpriced:number; missing:number};
export function ShareRows({ rows, currency, total }: { rows: HostRow[]; currency: string; total?: Total }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  return (
    <details className={total ? "w-full border-t pt-2" : "mt-1"} onToggle={e => setOpen(e.currentTarget.open)}>
      <DisclosureSummary>{t("electricity.host")}</DisclosureSummary>
      {open && (
        <div className="mt-2 space-y-2 text-xs">
          {total && (
            <>
              <p className="text-muted-foreground">{t("electricity.hostHint")}</p>
              <div className="font-semibold">
                <UsageRow label={t("electricity.all") + " · " + currency} row={total} currency={currency} />
              </div>
              <Coverage row={total} />
            </>
          )}
          <div className={total ? "max-h-64 space-y-1 overflow-y-auto" : "space-y-1"} tabIndex={total ? 0 : undefined}>
            {rows.map((row, i) => (
              <UsageRow key={i} currency={currency} row={row}
                label={row.kind === "user" ? row.label : row.kind === "idle" ? t("electricity.idle")
                  : row.kind === "retired" ? t("electricity.retired") : t("electricity.unknown")} />
            ))}
          </div>
        </div>
      )}
    </details>
  );
}
