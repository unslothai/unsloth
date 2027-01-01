// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TrainingPhase } from "@/features/training";

export const phaseColors: Record<TrainingPhase, string> = {
  idle: "bg-muted text-muted-foreground",
  downloading_model:
    "bg-sky-100 text-sky-700 dark:bg-sky-900 dark:text-sky-300",
  downloading_dataset:
    "bg-sky-100 text-sky-700 dark:bg-sky-900 dark:text-sky-300",
  loading_model:
    "bg-amber-100 text-amber-700 dark:bg-amber-900 dark:text-amber-300",
  loading_dataset:
    "bg-amber-100 text-amber-700 dark:bg-amber-900 dark:text-amber-300",
  configuring: "bg-blue-100 text-blue-700 dark:bg-blue-900 dark:text-blue-300",
  training:
    "bg-emerald-100 text-emerald-700 dark:bg-emerald-900 dark:text-emerald-300",
  finalizing:
    "bg-amber-100 text-amber-700 dark:bg-amber-900 dark:text-amber-300",
  training_drafter:
    "bg-emerald-100 text-emerald-700 dark:bg-emerald-900 dark:text-emerald-300",
  completed:
    "bg-emerald-100 text-emerald-700 dark:bg-emerald-900 dark:text-emerald-300",
  error: "bg-red-100 text-red-700 dark:bg-red-900 dark:text-red-300",
  stopped: "bg-muted text-muted-foreground",
};

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return "--";
  const total = Math.floor(seconds);
  const d = Math.floor(total / 86400);
  const h = Math.floor((total % 86400) / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (d > 0) return `${d}d ${h}h ${m}m`;
  if (h > 0) return `${h}h ${m}m ${s}s`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
}

/** Step a run in History resumed from: its steps count from the first session, its elapsed time from this one.
 * Undefined when the saved path does not tell it. */
export function historicalSessionStartStep(
  resumedFrom: unknown,
): number | undefined {
  if (resumedFrom == null || resumedFrom === "") return 0;
  if (typeof resumedFrom !== "string") return undefined;
  const step = Number(/(?:^|[\\/])checkpoint-(\d+)[\\/]*$/.exec(resumedFrom)?.[1]);
  return Number.isSafeInteger(step) ? step : undefined;
}

export function sessionStepsPerSecond(
  currentStep: number,
  sessionStartStep: number,
  elapsedSeconds: number | null,
): number | null {
  const sessionSteps = currentStep - sessionStartStep;
  if (elapsedSeconds == null || elapsedSeconds <= 0 || sessionSteps < 0) {
    return null;
  }
  return sessionSteps / elapsedSeconds;
}

/** The backend's ETA covers steps after the session's first, whose compile and autotuning can take minutes. */
export function etaStepsPerSecond(
  currentStep: number,
  totalSteps: number,
  etaSeconds: number | null | undefined,
): number | null {
  const remaining = totalSteps - currentStep;
  if (etaSeconds == null || !Number.isFinite(etaSeconds) || etaSeconds <= 0 || remaining <= 0) {
    return null;
  }
  return remaining / etaSeconds;
}

export function sessionEtaSeconds(
  currentStep: number,
  sessionStartStep: number,
  totalSteps: number,
  elapsedSeconds: number | null,
): number | null {
  const sessionSteps = currentStep - sessionStartStep;
  const remaining = totalSteps - currentStep;
  if (elapsedSeconds == null || sessionSteps <= 0 || remaining < 0) {
    return null;
  }
  return Math.round((elapsedSeconds * remaining) / sessionSteps);
}

export function formatNumber(value: number | null | undefined, digits: number): string {
  if (value == null || !Number.isFinite(value)) return "--";
  return value.toFixed(digits);
}

