// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { BenchmarkRunDetail, BenchmarkRunSummary } from "../api/benchmark-api";

export function getDefaultScore(run: BenchmarkRunSummary): number | null {
  if (!run.default_metric) return null;
  const m = run.metrics.find((x) => x.name === run.default_metric);
  return m?.score ?? null;
}

// f1 / mc2 give partial credit per sample, so counting full-credit samples is not
// accuracy: show the run's headline score under its own name instead. So does a run whose
// samples could not be saved, which has none to count.
export function runHeadline(
  detail: BenchmarkRunDetail,
  accuracyLabel: string,
): { label: string; pct: number | null; detail?: string } {
  if (detail.partial_credit || detail.samples.length === 0) {
    const score = getDefaultScore(detail);
    return {
      label: detail.default_metric,
      pct: score == null ? null : score >= 0 && score <= 1 ? score * 100 : score,
    };
  }
  return {
    label: accuracyLabel,
    pct: detail.total_count > 0 ? (detail.correct_count / detail.total_count) * 100 : null,
    detail: `${detail.correct_count}/${detail.total_count}`,
  };
}
