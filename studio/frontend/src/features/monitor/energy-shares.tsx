// SPDX-License-Identifier: AGPL-3.0-only
import { DisclosureSummary } from "@/components/context-summary";
import { getLocale, useT } from "@/i18n";
import { useState } from "react";
import type { HostUsage } from "./energy-archive.ts";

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

export function UserActivity({ rows, incomplete, archived = false }: HostUsage & { archived?: boolean }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const locale = getLocale();
  const tokens = new Intl.NumberFormat(locale);
  const seconds = new Intl.NumberFormat(locale, { style: "unit", unit: "second" });
  return (
    <details className={archived ? "mt-1" : "w-full border-t pt-2"} onToggle={e => setOpen(e.currentTarget.open)}>
      <DisclosureSummary value={archived ? undefined : t("electricity.all")}>
        {t("electricity.host")}
      </DisclosureSummary>
      {open && (
        <div className="mt-2 space-y-2 text-xs [overflow-wrap:anywhere]">
          {incomplete && <p role="status">{t("electricity.activityGap")}</p>}
          {!rows.length && !incomplete && <p>{t("electricity.activityEmpty")}</p>}
          {rows.length > 0 && (
            <>
              <p className="text-muted-foreground">{t("electricity.hostHint")}</p>
              <div className={archived ? undefined : "max-h-64 overflow-y-auto"} tabIndex={archived ? undefined : 0}>
                <table className="w-full table-fixed text-end tabular-nums" aria-label={t("electricity.host")}>
                  <thead className="text-muted-foreground">
                    <tr>
                      <th scope="col" className="text-start font-medium">{t("auth.username")}</th>
                      <th scope="col" className="px-1 text-end font-medium">{t("electricity.tokens")}</th>
                      <th scope="col" className="text-end font-medium">{t("electricity.activeTime")}</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {rows.map((row, i) => (
                      <tr key={i}>
                        <th scope="row" className="py-1 text-start font-normal">
                          <bdi>{row.kind === "user" ? row.label : t("electricity.retired")}</bdi>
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
        </div>
      )}
    </details>
  );
}
