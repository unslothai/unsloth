// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useCallback } from "react";
import { scheduleText } from "@/features/scheduled-tasks/schedule-text";
import { type TranslationKey, useLocale, useT } from "@/i18n";
import { useClawStore } from "../store";
import { clawTime } from "../time-zone";
import type { ClawRun, ClawSchedule } from "../types";

export function useWhen(): (ms: number | null) => string {
  const zone = useClawStore((state) => state.status?.timezone) || undefined;
  return useCallback((ms: number | null) => clawTime(ms, zone), [zone]);
}

export function useJobSchedule(): (schedule: ClawSchedule) => string {
  const t = useT();
  const locale = useLocale();
  return (schedule) => {
    if (schedule.kind === "interval") return t("claw.jobs.everyMinutes", { minutes: schedule.minutes });
    // An imported one-time job can lack its date.
    if (schedule.kind === "once" && !schedule.at) return t("scheduledTasks.form.once");
    return scheduleText(schedule, locale, t);
  };
}

export function failureReason(
  run: ClawRun,
  t: ReturnType<typeof useT>,
): string {
  switch (run.error_code) {
    case "no_model":
    case "model_not_loaded":
      return t("scheduledTasks.errors.noModel");
    case "timeout":
      return /^No (answer within|time left)/.test(run.error ?? "")
        ? t("scheduledTasks.errors.timeLimit")
        : t("scheduledTasks.errors.timeout");
    case "cancelled":
      return t("scheduledTasks.errors.cancelled");
    case "interrupted":
      return t("scheduledTasks.errors.interrupted");
    default:
      return run.error || run.error_code || t("scheduledTasks.errors.unknown");
  }
}

export function outcomeLabel(
  run: ClawRun,
  t: ReturnType<typeof useT>,
  when: (ms: number | null) => string,
): string {
  if (run.status === "running") return t("claw.jobs.outcome.running");
  if (run.status === "queued") {
    return run.retry_at
      ? t("claw.jobs.outcome.retrying", { when: when(run.retry_at) })
      : t("claw.jobs.outcome.queued");
  }
  if (run.status === "failed") {
    return t("claw.jobs.outcome.failed", { reason: failureReason(run, t) });
  }
  const outcome = (run.outcome ?? "").replace(/-repeat$/, "");
  if ((run.outcome ?? "").endsWith("-repeat"))
    return t("claw.jobs.outcome.repeat");
  if (
    outcome === "finding" ||
    outcome === "nothing" ||
    outcome === "unreported"
  ) {
    return t(`claw.jobs.outcome.${outcome}` as TranslationKey);
  }
  return outcome;
}

export function verdictDot(run: ClawRun): string {
  if (run.status === "failed") {
    return "bg-destructive";
  }
  if (
    run.status === "running" ||
    (run.outcome === "finding" && run.status !== "queued")
  ) {
    return "bg-primary";
  }
  return "bg-muted-foreground/50";
}
