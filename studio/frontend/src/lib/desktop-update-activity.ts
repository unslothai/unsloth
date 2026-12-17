// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The update stops the backend while the app stays mounted under the update screen.
let backendDownForUpdate = false;

export function isBackendDownForDesktopUpdate(): boolean {
  return backendDownForUpdate;
}

// Hooks that are installing an engine (llama.cpp, whisper.cpp, audio.cpp) right now, by owner.
const enginesUpdating = new Set<string>();

/** Marks `owner` as installing (or no longer installing) an engine update. */
export function trackEngineUpdate(owner: string, active: boolean): void {
  if (active) enginesUpdating.add(owner);
  else enginesUpdating.delete(owner);
}

/** Whether an engine update the user started is still installing, read when the app update starts. */
export function engineUpdateInFlight(): boolean {
  return enginesUpdating.size > 0;
}

/** Holds the flag until `resync` settles, since recovery spawns a backend without waiting. */
export function followDesktopUpdateScreen(
  isUpdating: boolean,
  wasUpdating: boolean,
  resync: () => Promise<void>,
): () => void {
  const leaving = wasUpdating && !isUpdating;
  backendDownForUpdate = isUpdating || leaving;
  let active = true;
  if (leaving) {
    void resync().finally(() => {
      if (active) backendDownForUpdate = false;
    });
  }
  return () => {
    active = false;
    backendDownForUpdate = false;
  };
}

/** Whether a failed read never reached a backend the update stopped; the flag is latched at issue. */
export function isSilencedDesktopUpdateFailure(
  error: unknown,
  downWhenIssued: boolean,
): boolean {
  if (!downWhenIssued && !backendDownForUpdate) return false;
  return (
    (error as { unslothTransportFailure?: boolean } | null)
      ?.unslothTransportFailure === true
  );
}
