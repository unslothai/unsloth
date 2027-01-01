// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { saysPyTorchIsMissing } from "./full-install-prompt";
import { LoadRequestError } from "./multi-model-refusal";

/** The two fields of a download plan that say why this PC cannot run the model. */
export interface PlanRefusal {
  incompatible_reason?: string | null;
  incompatible_code?: string | null;
}

// Mirrors diffusion_engine_router.NO_ENGINE_PACKAGE_CODE.
const NO_ENGINE_PACKAGE = "no-engine-package";
// The image route's refusal of a GGUF or single file for a family that loads only as a full repository.
const FULL_REPOSITORY_ONLY = /^Unsloth cannot run .+ from a GGUF or a single file\./;
// The server's memory refusals that hold only while other programs run.
const SHORT_FOR_NOW = /\bClose other (?:programs|applications)\b/;

/** The refusal in an error of a plan request, or null when the check itself failed. */
export function planRefusal(error: unknown): PlanRefusal | null {
  if (!(error instanceof Error)) return null;
  // The plan routes answer 409 when a check before the plan refuses the model.
  const refused = error instanceof LoadRequestError && error.status === 409;
  return refused || FULL_REPOSITORY_ONLY.test(error.message) ? { incompatible_reason: error.message } : null;
}

/** True when the file is the problem, and another file of the model may run. */
export function refusesTheFile({ incompatible_reason: reason, incompatible_code: code }: PlanRefusal): boolean {
  return code === NO_ENGINE_PACKAGE || FULL_REPOSITORY_ONLY.test(reason ?? "");
}

export function refusalTitle(refusal: PlanRefusal, pickedFile: boolean): string {
  const reason = refusal.incompatible_reason ?? "";
  if (FULL_REPOSITORY_ONLY.test(reason)) return "This file cannot run in Unsloth";
  if (refusesTheFile(refusal)) return "This file cannot run on this PC";
  if (saysPyTorchIsMissing(reason)) return "This model needs PyTorch";
  if (SHORT_FOR_NOW.test(reason)) return "Not enough free memory for this model";
  return pickedFile ? "This file cannot run on this PC" : "This model cannot run on this PC";
}
