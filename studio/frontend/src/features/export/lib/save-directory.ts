// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ExportMethod } from "../constants";

export type SourceMode = "checkpoint" | "model";

function safePathSegment(
  value: string | null | undefined,
  fallback = "model",
  maxLength = 250,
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
): string {
  const suffix =
    exportMethod === "gguf"
      ? "GGUF"
      : exportMethod === "lora"
        ? "adapter"
        : "merged";
  if (sourceMode === "checkpoint" && selectedModelIdx && checkpoint) {
    if (exportMethod !== "gguf") {
      return `${selectedModelIdx}${separator}${checkpoint}-${suffix}`;
    }
    if (checkpoint !== selectedModelIdx) {
      return `${safePathSegment(`${selectedModelIdx}-${checkpoint}`)}-GGUF`;
    }
  }
  const rawName =
    sourceMode === "checkpoint"
      ? (checkpoint ?? selectedModelIdx ?? sourceBaseModelName)
      : sourceBaseModelName;
  return `${safePathSegment(rawName)}-${suffix}`;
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
