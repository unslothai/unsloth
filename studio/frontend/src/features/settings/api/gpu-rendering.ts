// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isTauri } from "@/lib/api-base";

export type GpuRenderingSetting = "auto" | "on" | "off";

export interface GpuRenderingStatus {
  setting: GpuRenderingSetting;
  configurable: boolean;
  restartRequired: boolean;
  fallbackActive: boolean;
  envOverride: string | null;
  oldWebkitWarning: string | null;
  oldDriverWarning: string | null;
  cpuPainting?: boolean;
  legacyCompositor?: boolean;
  compositingOff?: boolean;
}

export async function loadGpuRendering(): Promise<GpuRenderingStatus> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<GpuRenderingStatus>("get_gpu_rendering");
}

export async function updateGpuRendering(
  value: GpuRenderingSetting,
): Promise<GpuRenderingStatus> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<GpuRenderingStatus>("set_gpu_rendering", { value });
}

export async function relaunchToApplyGpuRendering(): Promise<boolean> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<boolean>("relaunch_to_apply_gpu_rendering");
}

function nextFrame(): Promise<void> {
  return new Promise((resolve) => {
    window.requestAnimationFrame(() => resolve());
  });
}

/** Call after show(): ends the GPU startup watch. */
export async function notifyRendererReady(): Promise<void> {
  if (!isTauri) return;
  try {
    await nextFrame();
    await nextFrame();
    const { invoke } = await import("@tauri-apps/api/core");
    await invoke("renderer_ready");
  } catch {
    // Older shells lack this command.
  }
}
