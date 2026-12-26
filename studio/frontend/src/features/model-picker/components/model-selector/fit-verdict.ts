// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "../../../../i18n/en/surfaces.ts";
import type { TranslationKey } from "../../../../i18n/messages.ts";
import type { PickerFitStatus } from "./media-picker-fit";

export interface FitVerdict {
  labelKey: TranslationKey;
  tone: string;
  hintKey: TranslationKey;
}

export const AMBER = "!text-yellow-600 dark:!text-yellow-400";
export const ORANGE = "!text-orange-600 dark:!text-orange-300";

export const MIGHT_FIT: FitVerdict = {
  labelKey: "composerModelPicker.fit.overBudget",
  tone: AMBER,
  hintKey: "composerModelPicker.fit.overBudgetHint",
};
export const OFFLOADS: FitVerdict = {
  labelKey: "composerModelPicker.fit.doesNotFit",
  tone: ORANGE,
  hintKey: "composerModelPicker.fit.offloadsHint",
};
export const DEVICE_TIGHT: FitVerdict = {
  labelKey: "composerModelPicker.fit.tightFit",
  tone: AMBER,
  hintKey: "composerModelPicker.fit.tightFitHint",
};
export const WONT_FIT: FitVerdict = {
  labelKey: "composerModelPicker.fit.doesNotFit",
  tone: ORANGE,
  // "memory", not "VRAM": covers shared-pool refusals.
  hintKey: "composerModelPicker.fit.wontFitHint",
};

export const VRAM_VERDICT: Record<PickerFitStatus, FitVerdict | null> = {
  fits: null,
  offload: {
    labelKey: "composerModelPicker.fit.ramOffloading",
    tone: AMBER,
    hintKey: "composerModelPicker.fit.ramOffloadingHint",
  },
  marginal: MIGHT_FIT,
  tight: DEVICE_TIGHT,
  partial: OFFLOADS,
  ram: null,
  streamed: {
    labelKey: "composerModelPicker.fit.streamed",
    tone: AMBER,
    hintKey: "composerModelPicker.fit.streamedHint",
  },
  oom: OFFLOADS,
  exceeds: WONT_FIT,
};

export const UNIFIED_TOO_LARGE: FitVerdict = {
  labelKey: "picker.unifiedTooLarge",
  tone: ORANGE,
  hintKey: "picker.unifiedTooLargeHint",
};

export function fitVerdict(
  status: PickerFitStatus,
  unifiedPool: boolean,
): FitVerdict | null {
  return status === "oom" && unifiedPool
    ? UNIFIED_TOO_LARGE
    : VRAM_VERDICT[status];
}

/** `marginal` is a tight GPU load, not over budget. */
export function isOverBudget(status?: PickerFitStatus | null): boolean {
  return (
    status === "partial" ||
    status === "ram" ||
    status === "oom" ||
    status === "exceeds"
  );
}
