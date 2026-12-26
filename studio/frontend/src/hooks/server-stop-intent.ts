// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Survives webview reloads but not a relaunch, so a fresh launch still auto-starts.
export const USER_STOPPED_KEY = "unsloth_server_user_stopped";

export function hasServerStopIntent(): boolean {
  try {
    return sessionStorage.getItem(USER_STOPPED_KEY) !== null;
  } catch {
    return false;
  }
}

export function markServerStopIntent(): void {
  try {
    sessionStorage.setItem(USER_STOPPED_KEY, "1");
  } catch {
    // The stop itself still happens; only its survival across a reload is lost.
  }
}

export function clearServerStopIntent(): void {
  try {
    sessionStorage.removeItem(USER_STOPPED_KEY);
  } catch {
    // Same.
  }
}
