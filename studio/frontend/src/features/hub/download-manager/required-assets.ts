// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isTrainingDownloadVariant } from "./training-downloads.ts";

export function isRequiredAssetJob(job: {
  variant?: string | null;
  checkpoint?: boolean;
  scopedFiles?: readonly string[];
}): boolean {
  if (!job.variant?.startsWith("@") || isTrainingDownloadVariant(job.variant)) return false;
  // The staging page's checkpoint tag is the only reliable answer, since the extension decides
  // nothing and companion repos carry .safetensors too; the old guess stays for jobs persisted
  // before the flag, so labels do not change after a restart.
  const isModelFile =
    job.checkpoint ??
    job.scopedFiles?.some((file) => file.toLowerCase().endsWith(".gguf"));
  return !isModelFile;
}

export interface PlannedDownloadEntry {
  repoId: string;
  files?: string[];
  bytes: number;
  checkpoint?: boolean;
}

/** Includes unsized entries: zero is not proof of a cache hit. */
export function additionalAssetDownloads<T extends PlannedDownloadEntry>(
  entries: readonly T[],
): T[] {
  return entries.filter((entry) => entry.checkpoint === false);
}
export function downloadBytes(
  entries: readonly PlannedDownloadEntry[],
): number {
  return entries.reduce((sum, entry) => sum + Math.max(0, entry.bytes), 0);
}
export function selectDownloadEntries<T extends PlannedDownloadEntry>(
  entries: readonly T[],
  includeAssets: boolean,
): T[] {
  return entries.filter((entry) => includeAssets || entry.checkpoint !== false);
}
export function formatDownloadBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "Size unknown";
  if (bytes >= 1e12) return `${(bytes / 1e12).toFixed(1)} TB`;
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`;
  return `${Math.ceil(bytes / 1e3)} KB`;
}
export function assetLabel(
  entry: PlannedDownloadEntry,
  fallback: string = entry.repoId.split("/").pop() || "Required files",
): string {
  const files = entry.files ?? [];
  const weights = files.filter((f) =>
    /\.(safetensors|gguf|bin|pt|pth|ckpt)$/i.test(f),
  );
  const encoder = /text_encoder|clip|t5|qwen.*vl/i;
  const decoder = /vae|decoder|codec/i;
  // Plans group files by repository. Don't attribute a denoiser's bytes to
  // an encoder just because both are hosted in the same repository.
  if (weights.some((file) => !encoder.test(file) && !decoder.test(file))) return fallback;
  const hasDecoder = weights.some((file) => decoder.test(file));
  if (weights.some((file) => encoder.test(file))) {
    if (hasDecoder) return "Encoder & decoder";
    // An FP8 repository can also host INT8. Only name a precision if all
    // encoder weights explicitly identify the same format.
    const precisions = new Set(
      weights.map((file) =>
        file.split("/").pop()
          ?.match(/text_encoder(?:_\d+)?[-_.](int8|fp8|bf16|fp16)(?=[-_.])/i)?.[1]
          ?.toUpperCase(),
      ),
    );
    const [precision] = precisions;
    return precisions.size === 1 && precision ? `Text encoder (${precision})` : "Text encoder";
  }
  if (hasDecoder) return "Decoder & configuration";
  return fallback;
}

export function checkpointFirst<T extends { checkpoint?: boolean }>(
  entries: readonly T[],
): T[] {
  return [
    ...entries.filter((e) => e.checkpoint !== false),
    ...entries.filter((e) => e.checkpoint === false),
  ];
}

export interface ImageCheckpointFile {
  filename: string;
  bytes: number | null;
}

/** Reopening the card should show the active transfer, including a scoped job adopted after reload. */
export function imageCheckpointSelection(
  repoId: string,
  files: readonly ImageCheckpointFile[] | undefined,
  picked: string | undefined,
  queued: string | undefined,
  transferring: readonly string[] | undefined,
) {
  const active = files?.find((file) => transferring?.includes(file.filename)) ??
    files?.find((file) => file.filename === queued);
  const repoFilename = repoId.split("/").pop()?.toLowerCase() + ".safetensors";
  const selected = active ??
    files?.find((file) => file.filename === picked) ??
    files?.find((file) => file.filename.toLowerCase() === repoFilename) ??
    files?.[0];
  return { active, selected };
}
