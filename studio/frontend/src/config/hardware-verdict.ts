// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Import-free so it is testable: env.ts reaches import.meta.env, which only vite can load.

export type HealthVerdict = {
  chat_only?: boolean;
  chat_only_reason?: string | null;
  chat_only_detail?: string | null;
  /** The repair a closed AMD device node needs, when it fully explains the verdict. */
  chat_only_hint?: string | null;
  hardware_detecting?: boolean;
  hardware_detection_deferred?: boolean;
};

export type ResolvedVerdict = {
  chatOnly: boolean;
  chatOnlyReason: string | null;
  chatOnlyDetail: string | null;
  chatOnlyHint: string | null;
};

export function isProvisionalVerdict(data: HealthVerdict): boolean {
  return data.hardware_detecting === true;
}

/** A deferred probe has not started; an explicit hardware-dependent operation can request it. */
export function isDetectionDeferred(data: HealthVerdict): boolean {
  return data.hardware_detection_deferred === true;
}


/** /api/health cpu_training on "no_gpu": Train runs on the CPU backend while chat stays GGUF-only. */
export function trainsOnCpu(chatOnlyReason: string | null, cpuTraining: boolean): boolean {
  return chatOnlyReason === "no_gpu" && cpuTraining;
}

/** Only reasons that leave no video device; Apple Silicon runs video on Metal regardless of MLX. */
export function videoNavHint(
  chatOnlyMeasured: boolean,
  chatOnlyReason: string | null,
  // Developer mode's CPU video opt-in (/api/health video_cpu_opt_in). Waives only the plain
  // no-GPU host; VideoPage still answers from the backend's own video verdict.
  videoCpuOptIn = false,
  // On "no_torch": a GPU-less Chat only install, which the full install does not give video either.
  cpuTraining = false,
): string | undefined {
  if (!chatOnlyMeasured) return undefined;
  if (chatOnlyReason === "no_gpu" && videoCpuOptIn) return undefined;
  if (chatOnlyReason === "no_torch" && cpuTraining)
    return "Video generation needs an NVIDIA or AMD GPU.";
  // Not "or a GPU": an Intel Mac's own dGPU is not one the video pipelines can use, so offering
  // that reads as a fix that would not work. Mirrors the backend's message for this host.
  if (chatOnlyReason === "intel_mac")
    return "Video generation requires Apple Silicon. This Intel Mac has no Metal device to run it.";
  if (chatOnlyReason === "rosetta")
    return "Unsloth is running under Rosetta (x86_64 Python). Re-run the installer from a native arm64 terminal to enable video generation.";
  // The GPU is there; PyTorch is what cannot reach it (a Windows update that resolved torch
  // from PyPI leaves a +cpu wheel beside two working cards), so "get a GPU" is a lie.
  if (
    chatOnlyReason === "torch_cpu_build" ||
    chatOnlyReason === "torch_cuda_unavailable"
  )
    return "Video generation needs a working PyTorch GPU build. This machine's GPUs were detected but PyTorch cannot use them; repair the installation.";
  if (chatOnlyReason === "no_gpu") return "Video generation needs an NVIDIA or AMD GPU.";
  return undefined;
}

/** A provisional reply keeps the previous values: its chat_only would tell a GPU host it has none. */
export function resolveVerdict(
  data: HealthVerdict,
  previous: ResolvedVerdict,
): ResolvedVerdict {
  if (isDetectionDeferred(data)) {
    // Keep a conservative value, but detectionDeferred marks it unmeasured for feature gates.
    return {
      chatOnly: data.chat_only ?? true,
      chatOnlyReason: data.chat_only_reason ?? previous.chatOnlyReason,
      // The detail belongs to its reason; never keep a stale one beside a new reason.
      chatOnlyDetail:
        data.chat_only_reason === undefined
          ? previous.chatOnlyDetail
          : (data.chat_only_detail ?? null),
      chatOnlyHint:
        data.chat_only_reason === undefined
          ? previous.chatOnlyHint
          : (data.chat_only_hint ?? null),
    };
  }
  if (isProvisionalVerdict(data)) return previous;
  return {
    chatOnly: data.chat_only ?? false,
    chatOnlyReason: data.chat_only_reason ?? null,
    chatOnlyDetail: data.chat_only_detail ?? null,
    chatOnlyHint: data.chat_only_hint ?? null,
  };
}

/** These pages gate entry on hardware, so an actual visit must start a deferred probe. */
export function routeNeedsHardware(pathname: string): boolean {
  return ["/studio", "/export", "/video"].some(
    (base) => pathname === base || pathname.startsWith(base + "/"),
  );
}

const HARDWARE_PAGE_KEY = "unsloth_hardware_page_opened_at";
const LATELY_MS = 3 * 24 * 60 * 60 * 1000;

/** Notes that a page that needs the hardware was opened. */
export function noteHardwarePageOpened(now: number = Date.now()): void {
  try {
    localStorage.setItem(HARDWARE_PAGE_KEY, String(now));
  } catch {
    // Storage blocked: the next first click waits for the check.
  }
}

/** Whether such a page was opened in the last days, so its next first click should find the check done. */
export function hardwarePageOpenedLately(now: number = Date.now()): boolean {
  try {
    const age = now - Number(localStorage.getItem(HARDWARE_PAGE_KEY) ?? Number.NaN);
    return age >= 0 && age < LATELY_MS;
  } catch {
    return false;
  }
}
