// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { formatProfileCount } from "@/features/profile/utils/stats-format";
import { useLocale, useT } from "@/i18n";
import type { ReactElement } from "react";
import { useUsageReport } from "./usage-api";
import { openUsage } from "./usage-dialog-store";
import { ProviderMark, formatAmount } from "./usage-parts";
import {
  type UsageSearch,
  byAmount,
  formatCost,
  providerColors,
} from "./usage-report";

const EVERYTHING: UsageSearch = {};
const TOP_PROVIDERS = 4;

export function UsageSummary({ onOpen }: { onOpen: () => void }): ReactElement {
  const t = useT();
  const locale = useLocale();
  const { report, error } = useUsageReport("30d", EVERYTHING);
  const open = (search: UsageSearch): void => {
    onOpen();
    openUsage(search);
  };
  const totals = report?.totals;
  const peak = Math.max(
    1,
    ...(report?.series.map((day) => day.totalTokens) ?? []),
  );
  const color = providerColors(report?.providers ?? []);
  return (
    <section
      aria-label={t("shell.navigation.usage")}
      className="flex flex-col gap-3"
    >
      <div className="flex items-baseline justify-between gap-3">
        <p className="font-medium">{t("shell.navigation.usage")}</p>
        <p className="text-xs text-muted-foreground">
          {t("browser.pages.lastMonth")}
        </p>
      </div>
      {error ? (
        <p role="alert" className="text-xs text-destructive">
          {error}
        </p>
      ) : null}
      {report || error ? null : <Skeleton className="h-24 w-full rounded-lg" />}
      {report && totals ? (
        <>
          <p
            className="flex items-baseline justify-between gap-3 tabular-nums"
            title={formatAmount(totals.totalTokens, "tokens", locale, true)}
          >
            <span className="text-lg font-semibold leading-none">
              {formatProfileCount(
                totals.totalTokens,
                "token",
                locale,
                formatAmount(totals.totalTokens, "tokens", locale),
              )}
            </span>
            {totals.cost ? (
              <span className="text-xs text-muted-foreground">
                {`≈ ${formatCost(totals.cost.total, locale)}`}
              </span>
            ) : null}
          </p>
          <div aria-hidden={true} className="flex h-10 items-end gap-0.5">
            {report.series.map((day) => (
              <span
                key={day.start}
                className="min-h-px flex-1 rounded-t-[2px] bg-control-accent/70"
                style={{ height: `${(day.totalTokens / peak) * 100}%` }}
              />
            ))}
          </div>
          <ul className="-mx-1.5 flex flex-col">
            {byAmount(report.providers, "tokens")
              .slice(0, TOP_PROVIDERS)
              .map((provider) => (
                <li key={provider.id}>
                  <button
                    type="button"
                    onClick={() => open({ provider: provider.id })}
                    className="flex w-full min-w-0 cursor-pointer items-center gap-2 rounded-md px-1.5 py-1 text-left text-sm hover:bg-accent/60 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                  >
                    <span
                      className="size-1.5 shrink-0 rounded-full"
                      style={{ backgroundColor: color(provider.id) }}
                    />
                    <ProviderMark provider={provider} />
                    <span className="min-w-0 truncate">{provider.label}</span>
                    <span className="ml-auto shrink-0 text-xs tabular-nums text-muted-foreground">
                      {formatAmount(provider.totalTokens, "tokens", locale)}
                    </span>
                  </button>
                </li>
              ))}
          </ul>
        </>
      ) : null}
      <Button
        type="button"
        size="sm"
        variant="outline"
        className="w-full"
        onClick={() => open({})}
      >
        {t("shell.navigation.usageDetails")}
      </Button>
    </section>
  );
}
