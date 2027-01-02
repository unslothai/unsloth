// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useLocale } from "@/i18n";
import type { ReactElement } from "react";
import { useUsageReport } from "./usage-api";
import { openUsage } from "./usage-dialog-store";
import { formatAmount } from "./usage-parts";
import type { UsageProvider } from "./usage-report";

const EVERYTHING = {};

export function useProviderUsage(): ReadonlyMap<string, UsageProvider> {
  const { report } = useUsageReport("30d", EVERYTHING);
  return new Map(report?.providers.map((provider) => [provider.id, provider]));
}

export function ProviderUsageLink({
  usage,
}: { usage: UsageProvider | undefined }): ReactElement | null {
  const locale = useLocale();
  if (!usage) {
    return null;
  }
  return (
    <button
      type="button"
      title={`${formatAmount(usage.totalTokens, "tokens", locale, true)} tokens in the last 30 days. Open usage.`}
      onClick={() => openUsage({ provider: usage.id })}
      className="mr-1 cursor-pointer whitespace-nowrap rounded-sm text-xs tabular-nums text-muted-foreground underline-offset-2 hover:text-foreground hover:underline focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
    >
      {`${formatAmount(usage.totalTokens, "tokens", locale)} tokens · 30d`}
    </button>
  );
}
