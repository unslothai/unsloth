// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// eslint-disable-next-line no-restricted-imports -- Avoid the hub barrel's React and download-manager exports.
import { hfCacheRepoId } from "@/features/hub/lib/model-identity";
import type { LoraAdapterChoice } from "./lora-adapter-args";
import { ggufQuantLabel } from "./model-identity";

export function loraBaseKey(id: string | null | undefined): string | null {
  if (!id) {
    return null;
  }
  // A file on disk names its quant, a cached snapshot only its repo folder.
  const name = (hfCacheRepoId(id) ?? id)
    .split(/[\\/]/)
    .filter(Boolean)
    .at(-1)
    ?.replace(/:[^:]*$/, "")
    .replace(/\.gguf$/i, "")
    .replace(/-\d{3,}-of-\d{3,}$/, "");
  if (!name) {
    return null;
  }
  const quant = ggufQuantLabel(`${name}.gguf`);
  const key = (
    /^[-.]$/.test(name.at(-quant.length - 1) ?? "") && name.endsWith(quant)
      ? name.slice(0, -quant.length - 1)
      : name
  )
    .toLowerCase()
    .replace(/-gguf$/, "")
    .replace(/-(?:unsloth-)?bnb-4bit$/, "")
    .replace(/-unsloth$/, "");
  return key || null;
}

export function splitLoraChoicesByBase(
  choices: readonly LoraAdapterChoice[],
  targetId: string | null | undefined,
): { matching: LoraAdapterChoice[]; other: LoraAdapterChoice[] } {
  const base = loraBaseKey(targetId);
  const matching: LoraAdapterChoice[] = [];
  const other: LoraAdapterChoice[] = [];
  for (const choice of choices) {
    if (base && loraBaseKey(choice.baseModel) === base) {
      matching.push(choice);
    } else {
      other.push(choice);
    }
  }
  return { matching, other };
}
