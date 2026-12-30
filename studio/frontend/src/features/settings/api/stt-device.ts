// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The barrel breaks the store tests.
import { authFetch } from "@/features/auth/api";
import type { SttDevice } from "../stores/voice-settings-store";

type SttDeviceState = { device: SttDevice | "gpu"; saved?: boolean };

// Serialize saves so the last choice wins.
let pending: Promise<unknown> = Promise.resolve();
let revision = 0;

export function syncSttDevicePreference(
  device: SttDevice,
  onlyIfUnset = false,
  adopt?: (device: SttDevice) => void,
): void {
  const saving = ++revision;
  pending = pending
    .then(async () => {
      const response = await authFetch("/api/settings/stt-device", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          device,
          ...(onlyIfUnset ? { only_if_unset: true } : {}),
        }),
      });
      if (onlyIfUnset && response.ok) {
        const state = (await response.json()) as SttDeviceState;
        if (revision === saving && state.device !== device) {
          adopt?.(state.device === "cpu" ? "cpu" : "auto");
        }
      }
    })
    .catch(() => undefined);
}

export async function reconcileSttDevicePreference(
  local: SttDevice,
  adopt: (device: SttDevice) => void,
): Promise<void> {
  const started = revision;
  try {
    await pending;
    const response = await authFetch("/api/settings/stt-device");
    if (!response.ok) {
      return;
    }
    const state = (await response.json()) as SttDeviceState;
    if (revision !== started) {
      return;
    }
    if (state.saved) {
      adopt(state.device === "cpu" ? "cpu" : "auto");
    } else if (local !== "auto") {
      syncSttDevicePreference(local, true, adopt);
    }
  } catch {
    // ok
  }
}
