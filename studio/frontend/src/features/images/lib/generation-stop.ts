// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Cancel only reaches the current denoise. */

export function shouldContinueGenerating(input: {
  mounted: boolean;
  stopRequested: boolean;
}): boolean {
  return input.mounted && !input.stopRequested;
}

export const GENERATION_CANCELLED_SENTINEL =
  "Diffusion generation was cancelled.";

export function shouldReportGenerateError(input: {
  message: string;
  stopRequested: boolean;
  /** Its Stop is confirmed by the run's own answer, never by the click. */
  onComputer?: boolean;
}): boolean {
  if (input.stopRequested && !input.onComputer) {
    return false;
  }
  return !input.message.toLowerCase().includes("cancelled");
}

export function stopButtonLabel(input: {
  stopping: boolean;
  done: number | null;
  count: number;
  idle?: string;
}): string {
  if (input.stopping) return "Stopping…";
  const idle = input.idle ?? "Stop";
  return input.done != null && input.count > 1 ? `${idle} (${input.done}/${input.count})` : idle;
}
