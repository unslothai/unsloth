// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function canChooseImageEncoder(plan: {
  reused_text_encoder?: "fp8" | null;
  plan_failed?: boolean;
  incompatible_reason?: string | null;
}): boolean {
  return plan.reused_text_encoder === "fp8" && !plan.plan_failed && !plan.incompatible_reason;
}

const INT8_ENCODER = /(?:^|[-/])text_encoder-INT8-ConvRot\.safetensors$/i;

export function isInt8EncoderUpgrade(
  plan: { plan_failed?: boolean; incompatible_reason?: string | null; reused_text_encoder?: string | null },
  entries: readonly { files: readonly string[]; bytes: number }[],
): boolean {
  if (plan.plan_failed || plan.incompatible_reason || plan.reused_text_encoder) {
    return false;
  }
  return entries.every((entry) => Number.isFinite(entry.bytes) && entry.bytes > 0) &&
    entries.some((entry) => entry.files.some((file) => INT8_ENCODER.test(file)));
}

type DiffusionPickSource = "hub" | "lora" | "exported" | "local" | "external";

export function diffusionPipelineLoadTarget(
  model: string,
  meta: { loadId?: string | null; source: DiffusionPickSource },
): { repoId: string; displayRepoId?: string; source: DiffusionPickSource; onDevice: boolean } {
  const loadId = meta.loadId?.trim();
  return loadId && loadId !== model.trim()
    ? { repoId: loadId, displayRepoId: model, source: meta.source, onDevice: true }
    : { repoId: model, source: meta.source, onDevice: meta.source === "local" };
}

export function needsOnlyAssets(entries: readonly { checkpoint?: boolean }[]): boolean {
  return entries.length > 0 && entries.every((entry) => entry.checkpoint === false);
}

export function stagedDownloadLabel(
  entries: readonly { repoId: string; bytes: number; checkpoint?: boolean }[],
  selected: string,
): string {
  return needsOnlyAssets(entries)
    ? `required files for ${selected}`
    : stagedDownloadRepoId(entries, selected);
}

export function stagedDownloadRepoId(
  entries: readonly { repoId: string; bytes: number; checkpoint?: boolean }[],
  fallback: string,
): string {
  const picked = fallback.trim().toLowerCase();
  const own = entries.find((e) => e.repoId.toLowerCase() === picked);
  if (own) return own.repoId;
  const checkpoint = entries.find((e) => e.checkpoint);
  if (checkpoint) return checkpoint.repoId;
  const largest = entries.reduce<(typeof entries)[number] | null>(
    (best, e) => (best === null || e.bytes > best.bytes ? e : best),
    null,
  );
  return largest?.repoId ?? fallback;
}

export function pinnedPipelinePath(
  repoId: string,
  opts: { kind?: string | null; displayRepoId?: string },
): string | undefined {
  return opts.kind === "pipeline" && opts.displayRepoId && opts.displayRepoId !== repoId ? repoId : undefined;
}

export function askedModelName(
  repoId: string,
  opts: { filename?: string; displayRepoId?: string },
  source: string,
): string {
  if (opts.displayRepoId || source !== "local") return opts.displayRepoId ?? repoId;
  return (opts.filename ?? repoId).split(/[\\/]/).filter(Boolean).pop() ?? repoId;
}

/** A pinned snapshot is already on disk, so only companions and a hosted denoiser download. */
export function diffusionStagingEntries(
  entries: readonly {
    repo_id: string;
    files: string[];
    bytes: number;
    shared_bytes?: number;
    gguf_filename: string | null;
    checkpoint?: boolean;
    hosted_denoiser?: boolean;
    download_dir?: string | null;
  }[],
  repoId: string,
  opts: { filename?: string; displayRepoId?: string },
) {
  const planRepoId = opts.displayRepoId ?? repoId;
  return entries
    .map((e) => ({
      repoId: e.repo_id,
      files: e.files,
      bytes: e.bytes,
      ...(e.shared_bytes && { sharedBytes: e.shared_bytes }),
      ggufFilename: e.gguf_filename,
      // `??`: false is an answer; the fallback is only for older backends.
      checkpoint:
        e.checkpoint ?? (opts.filename ? e.files.includes(opts.filename) : e.repo_id === planRepoId),
      hostedDenoiser: e.hosted_denoiser,
      ...(e.download_dir !== undefined && { downloadDir: e.download_dir }),
    }))
    .filter((e) => planRepoId === repoId || !e.checkpoint || e.hostedDenoiser);
}
