// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useCallback } from "react";
import { type TranslationKey, useT } from "@/i18n";
import { useClawStore } from "../store";
import { clawTime } from "../time-zone";
import type { ClawRun } from "../types";

export function useWhen(): (ms: number | null) => string {
  const zone = useClawStore((state) => state.status?.timezone) || undefined;
  return useCallback((ms: number | null) => clawTime(ms, zone), [zone]);
}

export function outcomeLabel(run: ClawRun, t: ReturnType<typeof useT>): string {
  if (run.status === "running") return t("claw.jobs.outcome.running");
  if (run.status === "queued") return t("claw.jobs.outcome.queued");
  if (run.status === "failed") {
    return t("claw.jobs.outcome.failed", {
      reason: run.error || run.error_code || "error",
    });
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
