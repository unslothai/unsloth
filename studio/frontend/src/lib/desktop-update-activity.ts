// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

let backendDownForUpdate = false;

export function isBackendDownForDesktopUpdate(): boolean {
  return backendDownForUpdate;
}

const enginesUpdating = new Set<string>();

export function trackEngineUpdate(owner: string, active: boolean): void {
  if (active) enginesUpdating.add(owner);
  else enginesUpdating.delete(owner);
}

export function engineUpdateInFlight(): boolean {
  return enginesUpdating.size > 0;
}

/** Recovery spawns a backend without waiting; hold the flag. */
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
