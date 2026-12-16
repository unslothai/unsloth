// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  type IgpuCarveoutNoticeState,
  carveoutTipRow,
  fetchCarveoutNotice,
  restoreCarveoutNotice,
} from "@/features/igpu-carveout";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { useEffect, useState } from "react";
import { SettingsRow } from "./settings-row";

/** The load toast lasts 12 s and re-picking a resident model skips /load, so the advice also lives here. */
export function IgpuCarveoutTipRow() {
  const t = useT();
  const [state, setState] = useState<IgpuCarveoutNoticeState | null>(null);
  const [restoring, setRestoring] = useState(false);

  useEffect(() => {
    let cancelled = false;
    void fetchCarveoutNotice().then((next) => {
      if (!cancelled) setState(next);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const row = carveoutTipRow(state);
  if (!row) return null;

  const restore = async () => {
    setRestoring(true);
    const restored = await restoreCarveoutNotice();
    setRestoring(false);
    if (!restored) {
      toast.error(t("settings.resources.gpu.carveoutTipRestoreError"));
      return;
    }
    setState((current) => current && { ...current, dismissedAtGb: null });
    toast.success(t("settings.resources.gpu.carveoutTipRestored"));
  };

  return (
    <SettingsRow
      label={t("settings.resources.gpu.carveoutTip")}
      description={row.message ?? t("settings.resources.gpu.carveoutTipHidden")}
    >
      {row.canRestore ? (
        <Button
          variant="outline"
          size="sm"
          disabled={restoring}
          onClick={() => void restore()}
        >
          {t("settings.resources.gpu.carveoutTipShowAgain")}
        </Button>
      ) : null}
    </SettingsRow>
  );
}
