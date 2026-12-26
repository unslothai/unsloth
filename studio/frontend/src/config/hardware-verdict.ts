// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Keep import-free for tests.

export type HealthVerdict = {
  chat_only?: boolean;
  chat_only_reason?: string | null;
  chat_only_detail?: string | null;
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

export function isDetectionDeferred(data: HealthVerdict): boolean {
  return data.hardware_detection_deferred === true;
}


/** /api/health cpu_training on "no_gpu": Train runs on the CPU backend while chat stays GGUF-only. */
export function trainsOnCpu(chatOnlyReason: string | null, cpuTraining: boolean): boolean {
  return chatOnlyReason === "no_gpu" && cpuTraining;
}

export function videoNavHint(
  chatOnlyMeasured: boolean,
  chatOnlyReason: string | null,
  videoCpuOptIn = false,
  cpuTraining = false,
): string | undefined {
  if (!chatOnlyMeasured) return undefined;
  if (chatOnlyReason === "no_gpu" && videoCpuOptIn) return undefined;
  if (chatOnlyReason === "no_torch" && cpuTraining)
    return "Video generation needs an NVIDIA or AMD GPU.";
  if (chatOnlyReason === "intel_mac")
    return "Video generation requires Apple Silicon. This Intel Mac has no Metal device to run it.";
  if (chatOnlyReason === "rosetta")
    return "Unsloth is running under Rosetta (x86_64 Python). Re-run the installer from a native arm64 terminal to enable video generation.";
  if (
    chatOnlyReason === "torch_cpu_build" ||
    chatOnlyReason === "torch_cuda_unavailable"
  )
    return "Video generation needs a working PyTorch GPU build. This machine's GPUs were detected but PyTorch cannot use them; repair the installation.";
  if (chatOnlyReason === "no_gpu") return "Video generation needs an NVIDIA or AMD GPU.";
  return undefined;
}

/** A provisional chat_only would tell a GPU host it has none. */
export function resolveVerdict(
  data: HealthVerdict,
  previous: ResolvedVerdict,
): ResolvedVerdict {
  if (isDetectionDeferred(data)) {
    return {
      chatOnly: data.chat_only ?? true,
      chatOnlyReason: data.chat_only_reason ?? previous.chatOnlyReason,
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

export function routeNeedsHardware(pathname: string): boolean {
  return ["/studio", "/export", "/video"].some(
    (base) => pathname === base || pathname.startsWith(base + "/"),
  );
}

const HARDWARE_PAGE_KEY = "unsloth_hardware_page_opened_at";
const LATELY_MS = 3 * 24 * 60 * 60 * 1000;

export function noteHardwarePageOpened(now: number = Date.now()): void {
  try {
    localStorage.setItem(HARDWARE_PAGE_KEY, String(now));
  } catch {
    // Storage blocked: the next first click waits for the check.
  }
}

export function hardwarePageOpenedLately(now: number = Date.now()): boolean {
  try {
    const age = now - Number(localStorage.getItem(HARDWARE_PAGE_KEY) ?? Number.NaN);
    return age >= 0 && age < LATELY_MS;
  } catch {
    return false;
  }
}
