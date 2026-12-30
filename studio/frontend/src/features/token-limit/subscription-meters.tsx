// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { UsageProgress } from "@/components/ui/progress";
import { useLocale, useT } from "@/i18n";
import { asPercent, formatMoment, localTimeZone } from "./limit";
import {
  type SubscriptionUsage,
  windowLabel,
  windowPercent,
} from "./subscription-usage";

export function SubscriptionMeters({ usage }: { usage: SubscriptionUsage }) {
  const t = useT();
  const locale = useLocale();
  return (
    <div className="flex flex-col gap-4">
      <p className="truncate font-medium">{usage.name}</p>
      {usage.windows.map((window, index) => {
        const label = windowLabel(window, t, locale);
        const percent = windowPercent(window);
        return (
          <div key={`${window.seconds}-${index}`} className="flex flex-col gap-2">
            <div className="flex items-baseline justify-between gap-3 text-sm">
              <span className="min-w-0 truncate">{label}</span>
              <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
                {percent >= 100
                  ? t("tokenLimit.reached")
                  : asPercent(percent, locale)}
              </span>
            </div>
            <UsageProgress
              value={percent}
              aria-label={`${usage.name}, ${label}`}
            />
            {window.reset_at === null ? null : (
              <p className="text-xs text-muted-foreground">
                {t("tokenLimit.resets", {
                  time: formatMoment(
                    window.reset_at * 1000,
                    { time_zone: localTimeZone() },
                    locale,
                  ),
                })}
              </p>
            )}
          </div>
        );
      })}
    </div>
  );
}
