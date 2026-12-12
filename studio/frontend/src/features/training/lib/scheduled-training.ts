// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isClockTime, isDateKey, localMinuteKey } from "../../../lib/schedule-time.ts";
import type { TrainingSchedule } from "../types/api.ts";

export function isTrainingScheduleActive(schedule: TrainingSchedule): boolean {
  return schedule.status === "pending" || schedule.status === "starting";
}

export function activeTrainingSchedule(
  schedules: readonly TrainingSchedule[],
): TrainingSchedule | null {
  return schedules.find(isTrainingScheduleActive) ?? null;
}

export function latestTrainingScheduleProblem(
  schedules: readonly TrainingSchedule[],
  dismissedId: string | null,
): TrainingSchedule | null {
  // Only the newest finished row: an older failure stays hidden once a later run settled.
  const latest = schedules.find((schedule) => !isTrainingScheduleActive(schedule));
  return latest &&
    (latest.status === "failed" || latest.status === "missed") &&
    latest.id !== dismissedId
    ? latest
    : null;
}

export function trainingScheduleDraftValid(
  date: string,
  time: string,
  now: Date = new Date(),
): boolean {
  return isDateKey(date) && isClockTime(time) && `${date}T${time}` > localMinuteKey(now);
}
