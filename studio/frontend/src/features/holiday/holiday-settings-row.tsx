// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Switch } from "@/components/ui/switch";
import { useT } from "@/i18n";
import { SettingsRow } from "../settings/components/settings-row";
import {
  hideHolidayRow,
  showHolidayRow,
  useHolidayRowVisible,
  useHolidayStore,
} from "./holiday-store";
import { holidayPhase, seasonId } from "./season";

/** Brings the sidebar row back after its X, or after "Remove now". Shown only in season. */
export function HolidaySettingsRow() {
  const t = useT();
  const removed = useHolidayStore((s) => s.removedSeason) === seasonId();
  const phase = holidayPhase();
  const visible = useHolidayRowVisible(phase) && !removed;
  if (!phase) {
    return null;
  }
  return (
    <SettingsRow
      label={t("settings.appearance.holiday.label")}
      description={t("settings.appearance.holiday.description")}
    >
      <Switch
        aria-label={t("settings.appearance.holiday.label")}
        data-testid="settings-holiday-sidebar"
        checked={visible}
        onCheckedChange={(on) => (on ? showHolidayRow() : hideHolidayRow())}
      />
    </SettingsRow>
  );
}
