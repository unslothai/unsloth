// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Metric names emitted by the backend for TRL's DPO reward logs. */
export const DPO_METRIC_KEYS = {
  chosenRewards: "dpo_chosen_rewards",
  rejectedRewards: "dpo_rejected_rewards",
  rewardMargins: "dpo_reward_margins",
  rewardAccuracies: "dpo_reward_accuracies",
} as const;

export type DpoMetricRole = keyof typeof DPO_METRIC_KEYS;
export type DpoMetricKey = (typeof DPO_METRIC_KEYS)[DpoMetricRole];
export type DpoMetricValues = Partial<Record<DpoMetricKey, number>>;
export type DpoMetricHistory = Partial<Record<DpoMetricKey, readonly number[]>>;
export type DpoMetricStepHistory = Partial<Record<DpoMetricKey, readonly number[]>>;

export interface DpoMetricPoint {
  step: number;
  value: number;
}

/** Chart data keys deliberately contain no slashes, unlike TRL's log names. */
export const DPO_CHART_KEYS = {
  chosenRewards: "chosenRewards",
  rejectedRewards: "rejectedRewards",
  rewardMargins: "rewardMargins",
  rewardAccuracies: "rewardAccuracies",
} as const satisfies Record<DpoMetricRole, string>;

export function formatDpoMetricKey(key: string): string {
  switch (key) {
    case DPO_METRIC_KEYS.chosenRewards:
      return "rewards/chosen";
    case DPO_METRIC_KEYS.rejectedRewards:
      return "rewards/rejected";
    case DPO_METRIC_KEYS.rewardMargins:
      return "rewards/margins";
    case DPO_METRIC_KEYS.rewardAccuracies:
      return "rewards/accuracies";
    default:
      return key;
  }
}

/**
 * Pair the backend's per-metric step/value arrays without inventing points for
 * missing or non-finite measurements. DPO metrics are logged less often than
 * loss, so the general training step array must not be used as a fallback.
 */
export function toDpoMetricSeries(
  role: DpoMetricRole,
  history?: DpoMetricHistory | null,
  stepHistory?: DpoMetricStepHistory | null,
): DpoMetricPoint[] {
  const key = DPO_METRIC_KEYS[role];
  const steps = stepHistory?.[key];
  const values = history?.[key];
  if (!steps || !values) {
    return [];
  }

  const points = new Map<number, number>();
  for (let index = 0; index < steps.length; index += 1) {
    const step = steps[index];
    const value = values[index];
    if (
      typeof step === "number" &&
      Number.isFinite(step) &&
      typeof value === "number" &&
      Number.isFinite(value)
    ) {
      points.set(step, value);
    }
  }
  return Array.from(points, ([step, value]) => ({ step, value })).sort(
    (a, b) => a.step - b.step,
  );
}

export function normalizeDpoMetricValues(value: unknown): DpoMetricValues {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return {};
  }

  const normalized: DpoMetricValues = {};
  for (const key of Object.values(DPO_METRIC_KEYS)) {
    const metric = (value as Record<string, unknown>)[key];
    if (typeof metric === "number" && Number.isFinite(metric)) {
      normalized[key] = metric;
    }
  }
  return normalized;
}
