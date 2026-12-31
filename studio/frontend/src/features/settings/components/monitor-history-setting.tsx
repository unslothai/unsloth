// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import {
  useHistoryStatus,
  useMonitorHistoryStore,
} from "@/features/monitor/history-store";
import { useLocale, useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { type ReactElement, useState } from "react";
import { SettingsRow } from "./settings-row";

export function MonitorHistorySetting(): ReactElement | null {
  const t = useT();
  const locale = useLocale();
  const status = useHistoryStatus();
  const [busy, setBusy] = useState(false);
  const [confirming, setConfirming] = useState(false);
  if (!status) {
    return null;
  }

  const run = async (action: () => Promise<void>): Promise<void> => {
    setBusy(true);
    try {
      await action();
    } catch (error) {
      toast.error(t("settings.resources.monitorHistoryError"), {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setBusy(false);
    }
  };
  const { setEnabled, clear } = useMonitorHistoryStore.getState();
  const size = new Intl.NumberFormat(locale, {
    style: "unit",
    unit: "megabyte",
    maximumFractionDigits: 1,
  }).format(status.size_bytes / 1e6);

  return (
    <>
      <SettingsRow
        label={t("settings.resources.monitorHistory")}
        description={t("settings.resources.monitorHistoryDescription", {
          seconds: status.step_s,
          days: status.keep_days,
        })}
      >
        <Switch
          aria-label={t("settings.resources.monitorHistory")}
          checked={status.enabled}
          disabled={busy}
          onCheckedChange={(checked) => void run(() => setEnabled(checked))}
        />
      </SettingsRow>
      {status.oldest_at !== null && (
        <SettingsRow
          label={t("settings.resources.monitorHistorySaved")}
          description={t("settings.resources.monitorHistorySavedDescription", {
            size,
            date: new Date(status.oldest_at * 1000).toLocaleDateString(locale, {
              dateStyle: "medium",
            }),
          })}
        >
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={busy}
            onClick={() => setConfirming(true)}
          >
            {t("settings.resources.monitorHistoryClear")}
          </Button>
        </SettingsRow>
      )}
      <AlertDialog open={confirming} onOpenChange={setConfirming}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>
              {t("settings.resources.monitorHistoryClearTitle")}
            </AlertDialogTitle>
            <AlertDialogDescription>
              {t("settings.resources.monitorHistoryClearDescription")}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => void run(clear)}
            >
              {t("settings.resources.monitorHistoryClear")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  );
}
