// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const SCHEMES = ["fp8", "int8", "nvfp4", "mxfp8"] as const;

/** Null quant means dense only if modelKind is set. */
export function clipPrecisionSelection(
  transformerQuant: string | null | undefined,
  modelKind?: string | null,
): (typeof SCHEMES)[number] | "none" | null {
  const value = (transformerQuant ?? "").trim().toLowerCase();
  if (value === "off" || value === "none") return "none";
  if (value === "") return modelKind ? "none" : null;
  return SCHEMES.find((s) => s === value) ?? null;
}

const TE_SCHEMES = ["fp8", "fp8_dynamic", "int8", "nvfp4"] as const;

export function clipTextEncoderPrecisionSelection(
  textEncoderQuant: string | null | undefined,
  modelKind?: string | null,
): (typeof TE_SCHEMES)[number] | "none" | null {
  const value = (textEncoderQuant ?? "").trim().toLowerCase();
  if (value === "off" || value === "none") return "none";
  if (value === "") return modelKind ? "none" : null;
  return TE_SCHEMES.find((s) => s === value) ?? null;
}
