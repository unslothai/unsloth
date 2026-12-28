// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { StatsCard } from "@/features/profile/components/stats/stat-primitives";
import { useLocale, useT } from "@/i18n";
import { useState } from "react";
import { LimitMeters, periodAndReset } from "./limit-meters";
import { useTokenLimit } from "./store";
import { TokenLimitDialog } from "./token-limit-dialog";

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
        enabled ? periodAndReset(limit, t, locale) : t("tokenLimit.description")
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
      {enabled ? <LimitMeters limit={limit} exact /> : null}
      {editing && limit ? (
        <TokenLimitDialog limit={limit} onClose={() => setEditing(false)} />
      ) : null}
    </StatsCard>
  );
}
