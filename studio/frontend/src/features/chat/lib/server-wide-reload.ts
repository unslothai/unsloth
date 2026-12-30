// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ReloadHint =
  | { reloadRequired: boolean }
  | "unsupported"
  | "unknown";

function declines(hint: ReloadHint): boolean {
  return hint === "unknown" || (hint !== "unsupported" && hint.reloadRequired);
}

export function serverWideReloadRequired(signals: {
  modelMemory: ReloadHint;
  vramBudget: ReloadHint;
}): boolean {
  return declines(signals.modelMemory) || declines(signals.vramBudget);
}
