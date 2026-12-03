// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type TranscriptionRowStatus = "ready" | "loading" | "checking";

export type TranscriptionResidency = {
  /** The latest status read failed, so cached rows are not confirmed. */
  checking: boolean;
  /** A load finished after the cached rows were read and no readable snapshot has followed. */
  confirmingLoad: boolean;
};

/** Cached rows stay visible, but neither an unreadable poll nor a finished load confirms them. */
export function transcriptionRowStatus(
  row: { loading?: boolean },
  residency: TranscriptionResidency,
): TranscriptionRowStatus {
  if (residency.checking || residency.confirmingLoad) return "checking";
  return row.loading ? "loading" : "ready";
}

/** The badge while the chat runtime is idle: Ready needs a served model or a confirmed STT row. */
export function idleMonitorStatus(
  servedCount: number,
  rows: readonly TranscriptionRowStatus[],
  checking: boolean,
): TranscriptionRowStatus | "idle" {
  if (servedCount > 0 || rows.includes("ready")) return "ready";
  return rows[0] ?? (checking ? "checking" : "idle");
}
