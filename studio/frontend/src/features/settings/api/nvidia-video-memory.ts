// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface NvidiaVideoMemoryStatus {
  release: boolean;
  /** Linux with the NVIDIA driver loaded. */
  available: boolean;
  restartRequired: boolean;
}

export async function loadNvidiaVideoMemory(): Promise<NvidiaVideoMemoryStatus> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<NvidiaVideoMemoryStatus>("get_nvidia_video_memory");
}

export async function updateNvidiaVideoMemory(
  release: boolean,
): Promise<NvidiaVideoMemoryStatus> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<NvidiaVideoMemoryStatus>("set_nvidia_video_memory", { release });
}
