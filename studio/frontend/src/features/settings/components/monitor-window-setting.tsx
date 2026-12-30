// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  CUSTOM_WINDOW_MAX_MINUTES,
  CUSTOM_WINDOW_MIN_MINUTES,
  PAGE_REFRESH_OPTIONS_MS,
  normalizeCustomMinutes,
  pageRefreshMs,
  useMonitorWindowStore,
} from "@/features/monitor/window-store";
import { useT } from "@/i18n";
import { type ReactElement, useEffect, useState } from "react";
import { SettingsRow } from "./settings-row";

export function MonitorWindowSetting(): ReactElement {
  const t = useT();
  const customMinutes = useMonitorWindowStore((state) => state.customMinutes);
  const setCustomMinutes = useMonitorWindowStore(
    (state) => state.setCustomMinutes,
  );
  const [draft, setDraft] = useState(customMinutes?.toString() ?? "");
  useEffect(() => setDraft(customMinutes?.toString() ?? ""), [customMinutes]);

  const commit = (): void => {
    const next = draft.trim() === "" ? null : normalizeCustomMinutes(draft);
    setCustomMinutes(next);
    setDraft(next?.toString() ?? "");
  };

  return (
    <SettingsRow
      label={t("settings.resources.monitorWindow")}
      description={t("settings.resources.monitorWindowDescription")}
    >
      <div className="flex items-center gap-1.5">
        <Input
          type="number"
          inputMode="numeric"
          min={CUSTOM_WINDOW_MIN_MINUTES}
          max={CUSTOM_WINDOW_MAX_MINUTES}
          step={1}
          placeholder={t("settings.resources.monitorWindowOff")}
          value={draft}
          aria-label={t("settings.resources.monitorWindow")}
          onChange={(event) => setDraft(event.target.value)}
          onBlur={commit}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              commit();
            }
          }}
          className="h-control w-24"
        />
        <span className="text-xs font-medium text-muted-foreground">
          {t("settings.resources.monitorWindowUnit")}
        </span>
      </div>
    </SettingsRow>
  );
}

export function MonitorRefreshSetting(): ReactElement {
  const t = useT();
  const refreshMs = useMonitorWindowStore((state) => state.refreshMs);
  const setRefreshMs = useMonitorWindowStore((state) => state.setRefreshMs);
  return (
    <SettingsRow
      label={t("settings.resources.monitorRefresh")}
      description={t("settings.resources.monitorRefreshDescription")}
    >
      <Select
        value={String(pageRefreshMs(refreshMs))}
        onValueChange={(value) => setRefreshMs(Number(value))}
      >
        <SelectTrigger
          className="w-28"
          aria-label={t("settings.resources.monitorRefresh")}
        >
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {PAGE_REFRESH_OPTIONS_MS.map((ms) => (
            <SelectItem key={ms} value={String(ms)}>
              {t("settings.resources.liveMonitor.refreshEvery", {
                seconds: ms / 1000,
              })}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </SettingsRow>
  );
}
