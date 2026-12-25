// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Load-time LoRA helpers for the Video page. A video adapter is merged into the denoiser at load, so the
 * picker holds a pending selection and the resident build reports what it baked (`baked_lora_specs`). */

import type { LoraSpecInput } from "@/features/images/api";

import type { VideoStatus } from "./api";

/** The video load accepts at most this many adapters (VideoLoadRequest.loras max_length). */
export const MAX_VIDEO_LORAS = 8;

/** The specs a load bakes: trimmed ids, weight != 0, first of a repeated id; undefined = a plain load. */
export function videoLoraSpecs(
  selection: readonly LoraSpecInput[] | null | undefined,
  keepZero = false,
): LoraSpecInput[] | undefined {
  const out: LoraSpecInput[] = [];
  const seen = new Set<string>();
  for (const entry of selection ?? []) {
    const id = typeof entry?.id === "string" ? entry.id.trim() : "";
    const weight = Number(entry?.weight);
    if (!id || !Number.isFinite(weight) || (weight === 0 && !keepZero) || seen.has(id)) continue;
    seen.add(id);
    out.push({ id, weight });
  }
  return out.length > 0 ? out.slice(0, MAX_VIDEO_LORAS) : undefined;
}

/** The LoRAs of the resident build for the picker: an unmerged build also holds those set to 0. */
export function heldVideoLoraSpecs(status: VideoStatus | null | undefined): LoraSpecInput[] {
  if (!status?.loaded) return [];
  return videoLoraSpecs(status.baked_lora_specs ?? [], true) ?? [];
}

/** What the resident build baked, as the load requested it; [] when nothing is loaded or nothing was baked. */
export function bakedVideoLoraSpecs(status: VideoStatus | null | undefined): LoraSpecInput[] {
  return videoLoraSpecs(heldVideoLoraSpecs(status)) ?? [];
}

function specKey(specs: readonly LoraSpecInput[] | undefined): string {
  return (specs ?? [])
    .map((s) => `${s.id}\u0000${s.weight}`)
    .sort()
    .join("\u0001");
}

/** True when the picker differs from the resident build; order-free, as the merge sums deltas. */
export function videoLoraReloadNeeded(
  selection: readonly LoraSpecInput[],
  status: VideoStatus | null | undefined,
): boolean {
  if (!status?.loaded) return false;
  // Where a held LoRA still slows the model at 0, taking it out of the picker is a reload.
  const free = new Set([
    ...(videoLoraSpecs(selection, true) ?? []).map((s) => s.id),
    ...(status.switchable_loras ?? []),
  ]);
  if (heldVideoLoraSpecs(status).some((s) => !free.has(s.id))) return true;
  return specKey(videoLoraSpecs(selection)) !== specKey(bakedVideoLoraSpecs(status));
}

/** True when the backend can apply the picker to the loaded model: the same LoRAs at other strengths, or some of its
 * switchable ones, in their order. */
export function videoLoraStrengthOnly(
  selection: readonly LoraSpecInput[],
  status: VideoStatus | null | undefined,
): boolean {
  if (!status?.lora_strength_in_place || !videoLoraReloadNeeded(selection, status)) return false;
  const picked = (videoLoraSpecs(selection, true) ?? []).map((s) => s.id);
  const held = heldVideoLoraSpecs(status).map((s) => s.id);
  if (JSON.stringify(picked) === JSON.stringify(held)) return true;
  const switchable = status.switchable_loras ?? [];
  const kept = switchable.filter((id) => picked.includes(id));
  return switchable.length > 0 && JSON.stringify(picked) === JSON.stringify(kept);
}

/** The load kinds that take LoRAs; a GGUF only where the backend says so (`lora_refusal`). */
export function videoLoraKind(kind: string | null | undefined): boolean {
  return kind === "pipeline" || kind === "gguf";
}

/** Only a loaded pipeline or GGUF with no lora_refusal; single-file and two-expert refuse. */
export function videoLoraCapable(status: VideoStatus | null | undefined): boolean {
  return Boolean(status?.loaded && videoLoraKind(status.model_kind) && !status.lora_refusal);
}

/** The catalog id of a trained adapter: its file stem, as the LoRA scan keys a local file. */
export function trainedLoraId(catalogPath: string): string {
  const base = catalogPath.replace(/\\/g, "/").split("/").pop() ?? "";
  return base.replace(/\.(safetensors|gguf)$/i, "");
}
