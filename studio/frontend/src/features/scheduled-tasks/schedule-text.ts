// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { InterpolationValues, TranslationKey } from "@/i18n";
import { type TaskSchedule, scheduleExtras, summarizeSchedule } from "./schedule";

export function scheduleText(
  schedule: TaskSchedule,
  locale: string,
  t: (key: TranslationKey, values?: InterpolationValues) => string,
): string {
  const summary = summarizeSchedule(schedule, locale);
  const extras = scheduleExtras(schedule, locale);
  let text = t(`scheduledTasks.schedule.${summary.key}`, summary.values);
  if (extras.window) text = t("scheduledTasks.schedule.window", { schedule: text, ...extras.window });
  if (extras.days) text = t("scheduledTasks.schedule.onDays", { schedule: text, days: extras.days });
  if (extras.until) text = t("scheduledTasks.schedule.until", { schedule: text, date: extras.until });
  return text;
}
