// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { LoraSpecInput } from "@/features/images/api";

import type { VideoStatus } from "./api";

export const MAX_VIDEO_LORAS = 8;

/** Undefined means a plain load. */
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

export function heldVideoLoraSpecs(status: VideoStatus | null | undefined): LoraSpecInput[] {
  if (!status?.loaded) return [];
  return videoLoraSpecs(status.baked_lora_specs ?? [], true) ?? [];
}

export function bakedVideoLoraSpecs(status: VideoStatus | null | undefined): LoraSpecInput[] {
  return videoLoraSpecs(heldVideoLoraSpecs(status)) ?? [];
}

export function clipLorasNotLoaded(
  made: readonly string[] | null | undefined,
  status: VideoStatus | null | undefined,
): string[] {
  const held = new Set(status?.loaded ? status.baked_loras : []);
  return (made ?? []).filter((name) => !held.has(name));
}

/** With the file where Studio picked one. */
export function bakedVideoLoraLabels(status: VideoStatus | null | undefined): string[] {
  const files = status?.baked_lora_files ?? {};
  const specs = bakedVideoLoraSpecs(status);
  return (status?.baked_loras ?? []).map((name, i) => {
    const file = specs[i] && files[specs[i].id];
    return file ? `${name} (${file})` : name;
  });
}

function specKey(specs: readonly LoraSpecInput[] | undefined): string {
  return (specs ?? [])
    .map((s) => `${s.id}\u0000${s.weight}`)
    .sort()
    .join("\u0001");
}

export function videoLoraReloadNeeded(
  selection: readonly LoraSpecInput[],
  status: VideoStatus | null | undefined,
): boolean {
  if (!status?.loaded) return false;
  // A held LoRA that still slows the model at 0 needs a reload to remove.
  const free = new Set([
    ...(videoLoraSpecs(selection, true) ?? []).map((s) => s.id),
    ...(status.switchable_loras ?? []),
  ]);
  if (heldVideoLoraSpecs(status).some((s) => !free.has(s.id))) return true;
  return specKey(videoLoraSpecs(selection)) !== specKey(bakedVideoLoraSpecs(status));
}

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

export function videoLoraMayStay(
  selection: readonly LoraSpecInput[],
  status: VideoStatus | null | undefined,
): boolean {
  return Boolean(
    status?.lora_change_in_place &&
      videoLoraSpecs(selection) &&
      videoLoraReloadNeeded(selection, status),
  );
}

/** The plan's own answer to the selected LoRAs. Without one, the load may still find them on disk. */
export function videoLoraRefusal(
  error: unknown,
  selection: readonly LoraSpecInput[] | null | undefined,
): string | null {
  const refused = error instanceof Error && (error as { status?: number }).status === 400;
  return refused && videoLoraSpecs(selection) ? error.message : null;
}

export function videoLoraKind(kind: string | null | undefined): boolean {
  return kind === "pipeline" || kind === "gguf";
}

export function videoLoraCapable(status: VideoStatus | null | undefined): boolean {
  return Boolean(status?.loaded && videoLoraKind(status.model_kind) && !status.lora_refusal);
}

export function trainedLoraId(catalogPath: string): string {
  const base = catalogPath.replace(/\\/g, "/").split("/").pop() ?? "";
  return base.replace(/\.(safetensors|gguf)$/i, "");
}
