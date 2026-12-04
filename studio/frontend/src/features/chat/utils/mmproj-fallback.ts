// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { CpuFallbackReason, MmprojFallbackReason } from "../types/api";

/** Shared so both load paths describe a CPU fallback identically. */
export const CPU_FALLBACK_MESSAGE =
  "The auto-selected Vulkan backend crashed during startup, so GPU acceleration is disabled for this model session.";

const CPU_FALLBACK_MESSAGES: Record<CpuFallbackReason, string> = {
  vulkan_startup_crash: CPU_FALLBACK_MESSAGE,
  vulkan_no_device:
    "No usable Vulkan GPU was found, so this model runs on the CPU. Generation will be slower than on a GPU.",
  vulkan_startup_stall:
    "The auto-selected Vulkan backend stopped responding during startup, so GPU acceleration is disabled for this model session.",
};

/** The sentence for a CPU fallback reason, or null for one this build does not know. */
export function cpuFallbackMessage(
  reason: string | null | undefined,
): string | null {
  return reason && Object.hasOwn(CPU_FALLBACK_MESSAGES, reason)
    ? CPU_FALLBACK_MESSAGES[reason as CpuFallbackReason]
    : null;
}

const MMPROJ_FALLBACK_MESSAGES: Record<MmprojFallbackReason, string> = {
  // Three causes lead here (predicted no-fit, GPU alloc failure, crash), so name only the outcome.
  cpu_offload:
    "Unsloth is running the vision projector in system memory rather than on the GPU. Image input remains available, but image processing may be slower.",
  projector_incompatible:
    "The vision projector is incompatible with the installed llama.cpp build, so Unsloth reloaded this model in text-only mode. Update Unsloth, then reload the model to restore image input.",
  projector_startup_failure:
    "The vision projector could not start on the GPU or CPU, so Unsloth reloaded this model in text-only mode. Free memory or check the GPU logs, then reload the model to restore image input.",
};

export function isTextOnlyMmprojFallback(
  reason: MmprojFallbackReason | null | undefined,
): boolean {
  return (
    reason === "projector_incompatible" ||
    reason === "projector_startup_failure"
  );
}

export function mmprojFallbackMessage(reason: MmprojFallbackReason): string {
  return MMPROJ_FALLBACK_MESSAGES[reason];
}

export function mmprojLoadNotice(
  modelName: string,
  reason: MmprojFallbackReason,
): { title: string; description: string } {
  return {
    title:
      reason === "cpu_offload"
        ? `${modelName} loaded with vision on CPU`
        : `${modelName} loaded without vision`,
    description: mmprojFallbackMessage(reason),
  };
}

/** Covers both fallbacks: a CPU-fallback replay can set both, and neither may be dropped.
 *  `placementNote` is information for a load that is otherwise fine, so it never makes the notice a warning. */
export function loadFallbackNotice(
  baseTitle: string,
  cpuFallbackReason: CpuFallbackReason | null | undefined,
  mmprojFallbackReason: MmprojFallbackReason | null | undefined,
  offloadNotice?: { titleSuffix: string; description: string } | null,
  placementNote?: string | null,
): { title: string; description: string | undefined; degraded: boolean } {
  // A projector on the CPU keeps image input and only slows image processing, so the load
  // toast does not warn about it; the backend log still records the placement.
  if (mmprojFallbackReason === "cpu_offload") mmprojFallbackReason = null;
  const textOnly = isTextOnlyMmprojFallback(mmprojFallbackReason);
  const offload = cpuFallbackReason ? null : (offloadNotice ?? null);

  let suffix = "";
  if (cpuFallbackReason && textOnly) {
    suffix = " on CPU, without vision";
  } else if (cpuFallbackReason) {
    suffix = " on CPU";
  } else if (offload) {
    suffix = textOnly
      ? `${offload.titleSuffix}, without vision`
      : offload.titleSuffix;
  } else if (textOnly) {
    suffix = " without vision";
  }

  const parts: string[] = [];
  if (cpuFallbackReason) {
    parts.push(cpuFallbackMessage(cpuFallbackReason) ?? CPU_FALLBACK_MESSAGE);
  }
  if (offload) {
    parts.push(offload.description);
  } else if (!cpuFallbackReason && placementNote) {
    parts.push(placementNote);
  }
  if (mmprojFallbackReason) {
    parts.push(mmprojFallbackMessage(mmprojFallbackReason));
  }

  return {
    title: `${baseTitle}${suffix}`,
    description: parts.length > 0 ? parts.join(" ") : undefined,
    degraded: Boolean(cpuFallbackReason || offload || mmprojFallbackReason),
  };
}
