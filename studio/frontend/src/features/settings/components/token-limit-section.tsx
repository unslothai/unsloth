// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { UsageProgress } from "@/components/ui/progress";
import { Switch } from "@/components/ui/switch";
import {
  subscribeTokenLimit,
  type TokenLimitSettings,
  type TokenLimitStatus,
  updateTokenLimit,
} from "@/features/profile";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { useEffect, useState } from "react";
import { SettingsRow } from "./settings-row";
import { SettingsSection } from "./settings-section";

const PERIODS = [
  ["day", "scheduledTasks.form.daily"],
  ["week", "scheduledTasks.form.weekly"],
  ["month", "scheduledTasks.form.monthly"],
] as const;

function parseCap(value: string): number | null {
  if (!/^(?:\d+|\d{1,3}([ ,._])\d{3}(?:\1\d{3})*)$/.test(value.trim()))
    return null;
  const cap = Number(value.replace(/[\s,._]/g, ""));
  return cap > 0 && cap <= 2 ** 40 ? cap : null;
}

function browserTimezone(): string {
  try {
    return Intl.DateTimeFormat().resolvedOptions().timeZone ?? "";
  } catch {
    return "";
  }
}

export function TokenLimitSection() {
  const t = useT();
  const [status, setStatus] = useState<TokenLimitStatus | null>(null);
  const [draft, setDraft] = useState<
    Partial<{
      period: TokenLimitSettings["period"];
      limit: string;
    }>
  >({});
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const period =
    (status?.settings.enabled ? draft.period : undefined) ??
    status?.settings.period ??
    "day";
  const limit =
    (status?.settings.enabled ? draft.limit : undefined) ??
    String(status?.settings.limit ?? "");

  useEffect(
    () =>
      subscribeTokenLimit(setStatus, (message) => {
        setError(message || t("settings.profile.tokenLimit.loadError"));
      }),
    [t],
  );

  const cap = parseCap(limit);
  const busy = !status || saving;
  const enabled = status?.settings.enabled ?? false;

  const save = async (patch: Partial<TokenLimitSettings> = {}) => {
    setSaving(true);
    setError(null);
    try {
      await updateTokenLimit(
        {
          period,
          ...(cap === null ? {} : { limit: cap }),
          timezone: browserTimezone(),
          ...patch,
        },
        t("settings.profile.tokenLimit.saveError"),
      );
      setDraft({});
      toast.success(t("settings.profile.tokenLimit.saved"));
    } catch (saveError) {
      setError(
        saveError instanceof Error
          ? saveError.message
          : t("settings.profile.tokenLimit.saveError"),
      );
    } finally {
      setSaving(false);
    }
  };

  const resetsAt = status
    ? new Date(status.resetsAt).toLocaleString(undefined, {
        dateStyle: "medium",
        timeStyle: "short",
      })
    : "";

  return (
    <SettingsSection
      title={t("settings.profile.tokenLimit.title")}
      description={t("settings.profile.tokenLimit.description")}
    >
      <SettingsRow
        label={t("settings.profile.tokenLimit.enable")}
        description={t("settings.profile.tokenLimit.enableDescription")}
      >
        <Switch
          aria-label={t("settings.profile.tokenLimit.enable")}
          checked={enabled}
          disabled={busy || (!enabled && cap === null)}
          onCheckedChange={(next) => void save({ enabled: next })}
        />
      </SettingsRow>
      {status?.settings.enabled ? (
        <SettingsRow
          label={t("settings.profile.tokenLimit.poolCombined")}
          below={
            <UsageProgress
              aria-label={t("settings.profile.tokenLimit.poolCombined")}
              value={Math.min(100, (status.used / status.settings.limit) * 100)}
            />
          }
          description={t("settings.profile.tokenLimit.resets", {
            time: resetsAt,
          })}
        >
          <span
            className={
              status.reached
                ? "text-sm font-medium text-destructive"
                : "text-sm text-muted-foreground"
            }
          >
            {t("settings.profile.tokenLimit.usage", {
              used: status.used.toLocaleString(),
              limit: status.settings.limit.toLocaleString(),
            })}
          </span>
        </SettingsRow>
      ) : null}
      {enabled && (
        <>
          <SettingsRow label={t("settings.profile.tokenLimit.period")}>
            <Select
              value={period}
              onValueChange={(value) =>
                setDraft({
                  ...draft,
                  period: value as TokenLimitSettings["period"],
                })
              }
              disabled={busy}
            >
              <SelectTrigger
                aria-label={t("settings.profile.tokenLimit.period")}
                className="w-40 data-[size=default]:h-control"
              >
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {PERIODS.map(([value, key]) => (
                  <SelectItem key={value} value={value}>
                    {t(key)}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </SettingsRow>
          <SettingsRow label={t("settings.profile.tokenLimit.limit")}>
            <Input
              inputMode="numeric"
              value={limit}
              onChange={(event) =>
                setDraft({ ...draft, limit: event.target.value })
              }
              aria-label={t("settings.profile.tokenLimit.limit")}
              aria-invalid={status ? cap === null : undefined}
              disabled={busy}
              className="w-40"
            />
          </SettingsRow>
        </>
      )}
      <div className="flex flex-wrap items-center justify-end gap-2">
        {error ? (
          <p role="alert" className="mr-auto text-xs text-destructive">
            {error}
          </p>
        ) : null}
        {enabled && (
          <Button
            size="sm"
            disabled={busy || cap === null || !Object.keys(draft).length}
            onClick={() => void save()}
          >
            {t("common.save")}
          </Button>
        )}
      </div>
    </SettingsSection>
  );
}
