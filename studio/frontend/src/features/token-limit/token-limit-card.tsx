// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { UsageProgress } from "@/components/ui/progress";
import {
  formatCompactNumber,
  formatFullNumber,
} from "@/features/profile/utils/stats-format";
import { useLocale, useT } from "@/i18n";
import { useState } from "react";
import { StatsCard } from "../profile/components/stats/stat-primitives";
import {
  type TokenLimitMeter,
  type TokenLimitScope,
  formatReset,
  formatUsed,
  usedPercent,
} from "./limit";
import { useTokenLimit } from "./store";
import { TokenLimitDialog } from "./token-limit-dialog";

const SCOPE_LABELS = {
  all: null,
  local: "settings.connectors.kindLocal",
  cloud: "tokenLimit.cloudModels",
} as const satisfies Record<TokenLimitScope, string | null>;

function MeterRow({ meter }: { meter: TokenLimitMeter }) {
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
            {formatUsed(meter, locale)}
          </span>
          <span className="text-muted-foreground">
            {" / "}
            {meter.limit === null
              ? t("tokenLimit.noLimit")
              : formatCompactNumber(meter.limit, locale)}
          </span>
        </span>
        {meter.limit === null ? null : (
          <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
            {meter.reached
              ? t("tokenLimit.reached")
              : (usedPercent(meter) / 100).toLocaleString(locale, {
                  style: "percent",
                })}
          </span>
        )}
      </div>
      <UsageProgress value={usedPercent(meter)} aria-label={label} />
    </div>
  );
}

export function TokenLimitCard() {
  const t = useT();
  const locale = useLocale();
  const limit = useTokenLimit();
  const [editing, setEditing] = useState(false);
  const enabled = limit?.enabled === true;

  return (
    <StatsCard
      title={t("tokenLimit.title")}
      description={
        enabled
          ? t("tokenLimit.resets", { time: formatReset(limit, locale) })
          : t("tokenLimit.description")
      }
      action={
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={limit === null}
          onClick={() => setEditing(true)}
        >
          {t(enabled ? "scheduledTasks.edit" : "tokenLimit.set")}
        </Button>
      }
    >
      {enabled ? (
        <div className="flex flex-col gap-4">
          {limit.meters.map((meter) => (
            <MeterRow key={meter.scope} meter={meter} />
          ))}
        </div>
      ) : null}
      {editing && limit ? (
        <TokenLimitDialog limit={limit} onClose={() => setEditing(false)} />
      ) : null}
    </StatsCard>
  );
}
