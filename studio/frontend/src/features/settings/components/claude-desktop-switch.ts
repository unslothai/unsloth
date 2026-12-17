// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ClaudeDesktopStatus = {
  installed: boolean;
  connected: boolean;
  running: boolean;
  model: string | null;
  local: boolean;
};

// The CLI can switch profiles while Settings or the quit dialog is open.
export function desktopAction(
  wasConnected: boolean,
  current: ClaudeDesktopStatus,
  quitConfirmed: boolean,
) {
  if (
    !(current.local && current.installed) ||
    current.connected !== wasConnected
  ) {
    return null;
  }
  if (current.running && !quitConfirmed) {
    return "confirm";
  }
  return current.connected ? "/disconnect" : "/connect";
}
