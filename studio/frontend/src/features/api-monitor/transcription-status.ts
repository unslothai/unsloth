// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type TranscriptionRowStatus = "ready" | "loading" | "checking";

export type TranscriptionResidency = {
  checking: boolean;
  confirmingLoad: boolean;
};

export function transcriptionRowStatus(
  row: { loading?: boolean },
  residency: TranscriptionResidency,
): TranscriptionRowStatus {
  if (residency.checking || residency.confirmingLoad) return "checking";
  return row.loading ? "loading" : "ready";
}

export function idleMonitorStatus(
  servedCount: number,
  rows: readonly TranscriptionRowStatus[],
  checking: boolean,
): TranscriptionRowStatus | "idle" {
  if (servedCount > 0 || rows.includes("ready")) return "ready";
  return rows[0] ?? (checking ? "checking" : "idle");
}
