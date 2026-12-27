// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { UsageProgress } from "@/components/ui/progress";
import {
  formatCompactNumber,
  formatFullNumber,
} from "@/features/profile/utils/stats-format";
import { type Locale, useLocale, useT } from "@/i18n";
import {
  PERIOD_LABELS,
  SCOPE_LABELS,
  type TokenLimit,
  type TokenLimitMeter,
  formatMoment,
  formatPercent,
  formatReset,
  formatUsed,
  reachedAtThisPace,
  usedPercent,
} from "./limit";

export const periodAndReset = (
  limit: TokenLimit,
  t: ReturnType<typeof useT>,
  locale: Locale,
) =>
  `${t(PERIOD_LABELS[limit.period])} · ${t("tokenLimit.resets", { time: formatReset(limit, locale) })}`;

function MeterRow({
  meter,
  exact,
}: { meter: TokenLimitMeter; exact: boolean }) {
  const t = useT();
  const locale = useLocale();
  const scope = SCOPE_LABELS[meter.scope];
  const label = scope ? t(scope) : t("tokenLimit.title");
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-baseline justify-between gap-3">
        <span className="min-w-0 truncate text-sm tabular-nums text-foreground">
          {scope ? (
            <span className="text-muted-foreground">{label} · </span>
          ) : null}
          <span
            className="font-semibold"
            title={formatFullNumber(meter.used, locale)}
          >
            {exact
              ? formatFullNumber(meter.used, locale)
              : formatUsed(meter, locale)}
          </span>
          <span className="text-muted-foreground">
            {" / "}
            {meter.limit === null
              ? t("tokenLimit.noLimit")
              : (exact ? formatFullNumber : formatCompactNumber)(
                  meter.limit,
                  locale,
                )}
          </span>
        </span>
        {meter.limit === null ? null : (
          <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
            {meter.reached
              ? t("tokenLimit.reached")
              : formatPercent(meter, locale)}
          </span>
        )}
      </div>
      <UsageProgress value={usedPercent(meter)} aria-label={label} />
    </div>
  );
}

export function LimitMeters({
  limit,
  exact = false,
}: { limit: TokenLimit; exact?: boolean }) {
  const t = useT();
  const locale = useLocale();
  const reachedAt = reachedAtThisPace(limit);
  return (
    <div className="flex flex-col gap-4">
      {limit.meters.map((meter) => (
        <MeterRow key={meter.scope} meter={meter} exact={exact} />
      ))}
      {reachedAt === null ? null : (
        <p className="text-xs text-muted-foreground">
          {t("tokenLimit.pace", {
            time: formatMoment(reachedAt, limit, locale),
          })}
        </p>
      )}
    </div>
  );
}
