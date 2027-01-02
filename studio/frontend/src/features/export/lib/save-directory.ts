// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ExportMethod } from "../constants";

export type SourceMode = "checkpoint" | "model";

function safePathSegment(
  value: string | null | undefined,
  fallback: string,
  maxLength: number,
): string {
  const safe = (value ?? "")
    .replace(/[^a-zA-Z0-9._-]/g, "-")
    .replace(/^[._-]+|[._-]+$/g, "")
    .slice(0, maxLength)
    .replace(/[._-]+$/g, "");
  return safe || fallback;
}

export function buildRelativeSaveDirectory(
  exportMethod: ExportMethod | null,
  sourceMode: SourceMode,
  sourceBaseModelName: string,
  selectedModelIdx: string | null,
  checkpoint: string | null,
  // The server host's path separator.
  separator: "/" | "\\" = "/",
  ggufAsLora = false,
): string {
  // Chat shows one row per GGUF folder, and an adapter in it hides the full model.
  const suffix =
    exportMethod === "gguf"
      ? ggufAsLora
        ? "GGUF-LoRA"
        : "GGUF"
      : exportMethod === "lora"
        ? "adapter"
        : "merged";
  // A folder name holds at most 255 bytes.
  const segment = (name: string) =>
    safePathSegment(name, "model", 254 - suffix.length);
  if (sourceMode === "checkpoint" && selectedModelIdx && checkpoint) {
    if (exportMethod !== "gguf") {
      return `${selectedModelIdx}${separator}${checkpoint}-${suffix}`;
    }
    if (checkpoint !== selectedModelIdx) {
      return `${segment(`${selectedModelIdx}-${checkpoint}`)}-${suffix}`;
    }
  }
  const rawName =
    sourceMode === "checkpoint"
      ? (checkpoint ?? selectedModelIdx ?? sourceBaseModelName)
      : sourceBaseModelName;
  return `${segment(rawName)}-${suffix}`;
}

export function saveDirectoryField(
  custom: string | null,
  defaultSaveDirectory: string,
): { inputValue: string; saveDirectory: string } {
  // Trimming the input would eat typed spaces.
  return {
    inputValue: custom ?? defaultSaveDirectory,
    saveDirectory: custom?.trim() || defaultSaveDirectory,
  };
}
