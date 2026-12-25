// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "../../../../i18n/en/surfaces.ts";
import type { TranslationKey } from "../../../../i18n/messages.ts";
import { formatGiB } from "../../../../lib/memory/format.ts";
import type { InterpolationValues } from "../../../../i18n/types.ts";
import type { PickerFitStatus } from "./media-picker-fit";

export interface FitVerdict {
  labelKey: TranslationKey;
  tone: string;
  hintKey: TranslationKey;
}

export const AMBER = "!text-yellow-600 dark:!text-yellow-400";
export const ORANGE = "!text-orange-600 dark:!text-orange-300";

/** Over the VRAM Budget but under the card: `_select_gpus` hands it to --fit every time. */
export const MIGHT_FIT: FitVerdict = {
  labelKey: "composerModelPicker.fit.overBudget",
  tone: AMBER,
  hintKey: "composerModelPicker.fit.overBudgetHint",
};
/** Past the card; llama-server never refuses a GGUF on size, --fit offloads. */
export const OFFLOADS: FitVerdict = {
  labelKey: "composerModelPicker.fit.doesNotFit",
  tone: ORANGE,
  hintKey: "composerModelPicker.fit.offloadsHint",
};
/** checkVramFit's 75-100% band, the only source of `tight`: fits on the card with no --fit. */
export const DEVICE_TIGHT: FitVerdict = {
  labelKey: "composerModelPicker.fit.tightFit",
  tone: AMBER,
  hintKey: "composerModelPicker.fit.tightFitHint",
};
/** A torch load has no --fit: the pipeline goes wholly on the device. */
export const WONT_FIT: FitVerdict = {
  labelKey: "composerModelPicker.fit.doesNotFit",
  tone: ORANGE,
  // "memory", not "VRAM": this also covers diffusion refusals on a shared pool.
  hintKey: "composerModelPicker.fit.wontFitHint",
};

/** tight/exceeds come only from torch or QLoRA estimates, which never offload. */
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

/** `marginal` is not over budget: it is a full GPU load with little room to spare. */
export function isOverBudget(status?: PickerFitStatus | null): boolean {
  return (
    status === "partial" ||
    status === "ram" ||
    status === "oom" ||
    status === "exceeds"
  );
}

/** A fit mark's tooltip with its numbers; null when the estimate or the GPU is unknown. */
export function fitMemoryText(
  t: (key: TranslationKey, values?: InterpolationValues) => string,
  status: PickerFitStatus | null | undefined,
  estGb: number | null | undefined,
  gpuGb: number | null | undefined,
  /** Free RAM a measured offload tier asks for; replaces the estimate. */
  offloadRamGb?: number,
): string | null {
  if (!status || !estGb || estGb <= 0 || !gpuGb || gpuGb <= 0) {
    return null;
  }
  if (isOverBudget(status)) {
    // "memory", not "VRAM": a `partial` GGUF splits across VRAM and RAM.
    return t("composerModelPicker.fit.needsMemory", {
      need: formatGiB(estGb),
      gpu: formatGiB(gpuGb),
    });
  }
  if (status === "offload") {
    const need = offloadRamGb
      ? `Needs ~${formatGiB(offloadRamGb)} of free RAM`
      : `~${formatGiB(estGb)} memory`;
    return `${need}. Might be slower with RAM offloading.`;
  }
  // Over the VRAM Budget, or over Apple's unified load budget: either way, near the limit.
  if (status === "marginal") {
    return t("composerModelPicker.fit.nearLimit", {
      need: formatGiB(estGb),
      gpu: formatGiB(gpuGb),
    });
  }
  if (status === "tight") {
    return `~${formatGiB(estGb)} VRAM (tight fit on ${formatGiB(gpuGb)})`;
  }
  // The estimate counts the lookup tables that stay on disk.
  if (status === "streamed") {
    return t("composerModelPicker.fit.streamedHint");
  }
  return `~${formatGiB(estGb)} VRAM`;
}
