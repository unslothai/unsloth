// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { saysPyTorchIsMissing } from "./full-install-prompt";
import { LoadRequestError } from "./multi-model-refusal";

export interface PlanRefusal {
  incompatible_reason?: string | null;
  incompatible_code?: string | null;
}

// Mirrors diffusion_engine_router.NO_ENGINE_PACKAGE_CODE.
const NO_ENGINE_PACKAGE = "no-engine-package";
const FULL_REPOSITORY_ONLY = /^Unsloth cannot run .+ from a GGUF or a single file\./;
// Sent as HTTP 400, like a mistake in the request: diffusion_engine_router, video and diffusion_minimax_h3_image.
const NO_USABLE_GPU = /^(?:This device has no GPU PyTorch can use|MiniMax-H3-Image needs an NVIDIA or AMD GPU)\b/;
// diffusion_engine_router.cpu_gguf_refusal: the file runs on this PC once the native engine is chosen, allowed or repaired.
const NEEDS_NATIVE_ENGINE = /^This device has no GPU PyTorch can use, so GGUF image models run only on the native engine\b/;
// The server's memory refusals that hold only while other programs run.
const SHORT_FOR_NOW = /\bClose other (?:programs|applications)\b/;

export function planRefusal(error: unknown): PlanRefusal | null {
  if (!(error instanceof Error)) return null;
  // The plan routes answer 409 when a check before the plan refuses the model.
  const conflict = error instanceof LoadRequestError && error.status === 409;
  const refused = conflict || FULL_REPOSITORY_ONLY.test(error.message) || NO_USABLE_GPU.test(error.message);
  return refused ? { incompatible_reason: error.message } : null;
}

export function refusesTheFile({ incompatible_reason: reason, incompatible_code: code }: PlanRefusal): boolean {
  return code === NO_ENGINE_PACKAGE || FULL_REPOSITORY_ONLY.test(reason ?? "");
}

export function refusalTitle(refusal: PlanRefusal, pickedFile: boolean): string {
  const reason = refusal.incompatible_reason ?? "";
  if (FULL_REPOSITORY_ONLY.test(reason)) return "This file cannot run in Unsloth";
  if (refusesTheFile(refusal)) return "This file cannot run on this PC";
  if (saysPyTorchIsMissing(reason)) return "This model needs PyTorch";
  if (NEEDS_NATIVE_ENGINE.test(reason)) return "This model needs the native image engine";
  if (SHORT_FOR_NOW.test(reason)) return "Not enough free memory for this model";
  return pickedFile ? "This file cannot run on this PC" : "This model cannot run on this PC";
}
