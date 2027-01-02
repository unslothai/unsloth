// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Quits and starts the version in use, which after an update is the new one, or the one before it. */
export async function restartPortable(previous = false): Promise<void> {
  const { invoke } = await import("@tauri-apps/api/core");
  await invoke("portable_restart", { previous });
}

export async function previousPortableVersion(): Promise<string | null> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<string | null>("portable_previous");
}
