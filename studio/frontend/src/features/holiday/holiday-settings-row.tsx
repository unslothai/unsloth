// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Switch } from "@/components/ui/switch";
import { useT } from "@/i18n";
import { GiftIcon, SnowflakeIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { SettingsRow } from "../settings/components/settings-row";
import {
  hideHolidayRow,
  showHolidayRow,
  useCalendarHolidayPhase,
  useHolidayRowVisible,
  useHolidayStore,
} from "./holiday-store";
import { seasonId } from "./season";

/** Both switches also bring the theme back after "Remove now". */
function useHolidayRowToggle() {
  const removed = useHolidayStore((s) => s.removedSeason) === seasonId();
  const phase = useCalendarHolidayPhase();
  const visible = useHolidayRowVisible(phase) && !removed;
  const toggle = (on: boolean) => (on ? showHolidayRow() : hideHolidayRow());
  return { phase, visible, toggle };
}

/** Settings > Appearance > Theme, like Halloween's Trick or treat row. Shown only in season. */
export function HolidaySettingsRow() {
  const t = useT();
  const { phase, visible, toggle } = useHolidayRowToggle();
  if (!phase) {
    return null;
  }
  return (
    <SettingsRow label={t("settings.appearance.holiday.label")}>
      <Switch
        aria-label={t("settings.appearance.holiday.label")}
        data-testid="settings-holiday-appearance"
        checked={visible}
        onCheckedChange={toggle}
      />
    </SettingsRow>
  );
}

/** Sidebar navigation list row; not draggable, it always sits after the tabs. Shown only in season. */
export function HolidayNavSettingsRow() {
  const t = useT();
  const { phase, visible, toggle } = useHolidayRowToggle();
  if (!phase) {
    return null;
  }
  const label = t(
    phase === "christmas" ? "holiday.christmasNav" : "holiday.winterNav",
  );
  return (
    <div className="flex h-9 items-center gap-2.5 rounded-md px-2">
      <span className="size-4" aria-hidden="true" />
      <HugeiconsIcon
        icon={phase === "christmas" ? GiftIcon : SnowflakeIcon}
        strokeWidth={1.75}
        className="size-4 text-foreground/80"
      />
      <span className="text-ui-13 text-foreground">{label}</span>
      <Switch
        className="ml-auto"
        aria-label={t("settings.appearance.holiday.label")}
        data-testid="settings-holiday-sidebar"
        checked={visible}
        onCheckedChange={toggle}
      />
    </div>
  );
}
