// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { MoeInfo, ReapOptions } from "../api/export-api";

export const REAP_SPARSITIES = [0.25, 0.5] as const;
export const REAP_SAMPLES = [
  { value: 128, label: "Quick", hint: "128 samples" },
  { value: 512, label: "Standard", hint: "512 samples, recommended" },
] as const;

export interface ReapSettings {
  enabled: boolean;
  sparsity: number;
  samples: number;
  dataset: string;
}

export const DEFAULT_REAP_SETTINGS: ReapSettings = {
  enabled: false,
  sparsity: 0.25,
  samples: 512,
  dataset: "",
};

/** Round half to even, like Python. */
function roundHalfEven(x: number): number {
  const floor = Math.floor(x);
  const diff = x - floor;
  if (diff !== 0.5) return Math.round(x);
  return floor % 2 === 0 ? floor : floor + 1;
}

/** Mirrors unsloth/models/reap.py. */
function reapPlan(
  moe: MoeInfo,
  sparsity: number,
): { dropped: number; allowed: boolean } {
  const experts = moe.num_experts;
  let dropped = Math.floor(experts * sparsity);
  if (dropped === 0) return { dropped, allowed: false };
  let reachable = experts - dropped;
  const groups = moe.n_group ?? 0;
  const topkGroup = moe.topk_group ?? 0;
  if (groups > 0 && topkGroup > 0) {
    if (experts % groups !== 0) return { dropped, allowed: false };
    const perGroup = roundHalfEven(dropped / groups);
    const groupSize = experts / groups;
    dropped = perGroup * groups;
    if (perGroup === 0 || groupSize - perGroup < 2) {
      return { dropped, allowed: false };
    }
    reachable = topkGroup * (groupSize - perGroup);
  }
  return { dropped, allowed: moe.top_k <= reachable };
}

export function reapKeptExperts(moe: MoeInfo, sparsity: number): number {
  return moe.num_experts - reapPlan(moe, sparsity).dropped;
}

export function reapSparsityAllowed(moe: MoeInfo, sparsity: number): boolean {
  return reapPlan(moe, sparsity).allowed;
}

export function reapAllowedSparsities(moe: MoeInfo): number[] {
  return REAP_SPARSITIES.filter((s) => reapSparsityAllowed(moe, s));
}

export function reapEffectiveSparsity(
  settings: ReapSettings,
  moe: MoeInfo,
): number | null {
  const allowed = reapAllowedSparsities(moe);
  return allowed.includes(settings.sparsity)
    ? settings.sparsity
    : (allowed[0] ?? null);
}

export function reapRequest(
  settings: ReapSettings,
  moe: MoeInfo,
): ReapOptions | null {
  const sparsity = reapEffectiveSparsity(settings, moe);
  if (!settings.enabled || sparsity === null) return null;
  const dataset = settings.dataset.trim();
  return {
    sparsity,
    num_calibration_samples: settings.samples,
    dataset: dataset || null,
  };
}

export function reapSummaryLabel(
  settings: ReapSettings,
  moe: MoeInfo,
): string | null {
  const sparsity = reapEffectiveSparsity(settings, moe);
  if (!settings.enabled || sparsity === null) return null;
  const kept = reapKeptExperts(moe, sparsity);
  // Grouped routers round per group; count real drops.
  const removed = Math.round(((moe.num_experts - kept) / moe.num_experts) * 100);
  return `${removed}% of experts removed (${kept} of ${moe.num_experts} kept)`;
}

export function reapProbeFailed(
  settings: ReapSettings,
  probeKey: string,
  failedKey: string | null | undefined,
): boolean {
  return settings.enabled && !!probeKey && failedKey === probeKey;
}

/** Block the export while REAP can't apply; never drop it silently. */
export function reapUnavailable(
  settings: ReapSettings,
  probeKey: string,
  answeredKey: string | null | undefined,
  probeFailed: boolean,
  available: boolean,
): boolean {
  return (
    settings.enabled &&
    !!probeKey &&
    answeredKey === probeKey &&
    !probeFailed &&
    !available
  );
}

export function reapProbePending(
  settings: ReapSettings,
  probeKey: string,
  answeredKey: string | null | undefined,
): boolean {
  return settings.enabled && !!probeKey && answeredKey !== probeKey;
}
