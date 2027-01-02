// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { SelectOption } from "./nvfp4-options.ts";

export type PrecisionOptions = Record<string, string | null | undefined> | null | undefined;

export function deniedReason(value: string, denials: PrecisionOptions): string | null {
  const reason = denials?.[value.trim().toLowerCase()];
  return typeof reason === "string" && reason.trim() ? reason.trim() : null;
}

export function withPrecisionDenials(options: readonly SelectOption[], denials: PrecisionOptions): SelectOption[] {
  return options.map((option) => {
    const reason = deniedReason(option[0], denials);
    return reason ? [option[0], option[1], reason] : option;
  });
}

export function deniedSelectionFallback<T extends string>(value: T, denials: PrecisionOptions): T | "auto" {
  return deniedReason(value, denials) ? "auto" : value;
}

export type SetAside<T extends string> = { value: T; resident: string } | null;

/** A choice that was put back to Auto returns when it can be used again, but not on another loaded model. */
export function setAsideSelection<T extends string>(
  aside: SetAside<T>,
  value: T | "auto",
  denials: PrecisionOptions,
  resident: string,
): { aside: SetAside<T>; restore: T | null } {
  if (!aside || value !== "auto") return { aside: null, restore: null };
  if (deniedReason(aside.value, denials)) return { aside: { ...aside, resident }, restore: null };
  return { aside: null, restore: aside.resident === resident ? aside.value : null };
}

export type PlannedPrecision = {
  gpu: string;
  options: PrecisionOptions;
  encoderOptions?: PrecisionOptions;
  repos?: readonly (string | null | undefined)[];
} | null;

export function precisionResidentKey(
  status:
    | { loaded?: boolean | null; repo_id?: string | null; transformer_quant?: string | null; family?: string | null }
    | null
    | undefined,
): string {
  if (!status?.loaded) return "none";
  return JSON.stringify([status.repo_id ?? null, status.family ?? null, status.transformer_quant ?? null]);
}

export function gpuSelectionKey(gpuIds: readonly number[] | null | undefined): string {
  return gpuIds && gpuIds.length > 0 ? String(gpuIds[0]) : "auto";
}

/** Denials must not leak across cards (kernel probe) or models (family refusal). */
export function activePrecisionDenials(
  status:
    | {
        loaded?: boolean | null;
        repo_id?: string | null;
        display_repo_id?: string | null;
        precision_options?: PrecisionOptions;
        precision_options_card?: number | null;
      }
    | null
    | undefined,
  planned: PlannedPrecision,
  targetGpu = "auto",
  restoredModel: string | null = null,
): PrecisionOptions {
  // A recipe waits for its own model: the loaded one must not judge it.
  if (restoredModel) {
    const own = (planned?.repos ?? []).some((repo) => repo?.toLowerCase() === restoredModel.toLowerCase());
    return own && planned?.gpu === targetGpu ? (planned.options ?? null) : null;
  }
  const resident = status?.loaded ? [status.repo_id, status.display_repo_id].filter(Boolean) : [];
  const plannedForResident = (planned?.repos ?? []).some((repo) => repo && resident.includes(repo));
  if (planned && planned.gpu === targetGpu && !plannedForResident) return planned.options ?? null;
  const card = status?.precision_options_card;
  const residentTarget = targetGpu === "auto" || (card != null && String(card) === targetGpu);
  if (status?.loaded && status.precision_options && residentTarget) return status.precision_options;
  if (planned && planned.gpu === targetGpu) return planned.options ?? null;
  return null;
}

export function activeEncoderDenials(
  status: (Parameters<typeof activePrecisionDenials>[0] & { text_encoder_options?: PrecisionOptions }) | null | undefined,
  planned: PlannedPrecision,
  targetGpu = "auto",
  restoredModel: string | null = null,
): PrecisionOptions {
  return activePrecisionDenials(
    status && { ...status, precision_options: status.text_encoder_options },
    planned && { ...planned, options: planned.encoderOptions },
    targetGpu,
    restoredModel,
  );
}

export function encoderChoiceHints(denials: PrecisionOptions, nvfp4Enabled: boolean): string {
  const hints: [value: string, text: string][] = [
    ["fp8", " FP8 (storage) works with CPU offload."],
    ["fp8_dynamic", " FP8 (compute) needs an RTX 40 series or newer."],
    ["nvfp4", nvfp4Enabled ? " NVFP4 is the smallest." : ""],
  ];
  return hints.map(([value, text]) => (deniedReason(value, denials) ? "" : text)).join("");
}
