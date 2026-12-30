// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { useSettingsDialogStore } from "@/features/settings";
import {
  SCOPE_LABELS,
  asPercent,
  fullestMeter,
  usedPercent,
} from "@/features/token-limit/limit";
import { useTokenLimit } from "@/features/token-limit/store";
import { SubscriptionMeters } from "@/features/token-limit/subscription-meters";
import {
  currentWindows,
  useSubscriptionUsage,
  useWatchSubscriptionUsage,
  windowLabel,
  windowPercent,
} from "@/features/token-limit/subscription-usage";
import { TokenLimitCard } from "@/features/token-limit/token-limit-card";
import { useLocale, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import type { ReactElement } from "react";
import { closeUsage } from "./usage-dialog-store";
import { SURFACE } from "./usage-parts";

export function useFullestLimit(): { value: string; hint: string } | null {
  const t = useT();
  const locale = useLocale();
  const limit = useTokenLimit();
  const connected = useSubscriptionUsage();
  useWatchSubscriptionUsage(connected);
  const meter = fullestMeter(limit);
  const all = [
    ...(meter
      ? [
          {
            percent: usedPercent(meter),
            hint: t(SCOPE_LABELS[meter.scope] ?? "tokenLimit.title"),
          },
        ]
      : []),
    ...currentWindows(connected).flatMap(({ name, windows }) =>
      windows.map((each) => ({
        percent: windowPercent(each),
        hint: `${windowLabel(each, t, locale)} · ${name}`,
      })),
    ),
  ].sort((a, b) => b.percent - a.percent);
  return all.length > 0
    ? { value: asPercent(all[0].percent, locale), hint: all[0].hint }
    : null;
}

export function UsageLimits(): ReactElement {
  const connected = useSubscriptionUsage();
  const subscriptions = currentWindows(connected);
  return (
    <div className="flex w-full flex-col gap-4">
      <TokenLimitCard />
      {subscriptions.map((usage) => (
        <section
          key={usage.id}
          aria-label={usage.name}
          className={cn(SURFACE, "px-5 py-4")}
        >
          <SubscriptionMeters usage={usage} />
        </section>
      ))}
      {subscriptions.length === 0 ? (
        <section
          className={cn(
            SURFACE,
            "flex flex-wrap items-center justify-between gap-3 px-5 py-4",
          )}
        >
          <p className="text-sm text-muted-foreground">
            {connected.length > 0
              ? "Your ChatGPT subscription has not reported any limits yet."
              : "Connect a ChatGPT subscription to see how much of its limits is used."}
          </p>
          {connected.length > 0 ? null : (
            <Button
              type="button"
              size="sm"
              variant="outline"
              onClick={() => {
                closeUsage();
                useSettingsDialogStore.getState().openDialog("connections");
              }}
            >
              Model providers
            </Button>
          )}
        </section>
      ) : null}
    </div>
  );
}
