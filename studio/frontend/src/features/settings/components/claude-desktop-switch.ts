// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ClaudeDesktopStatus = {
  installed: boolean;
  connected: boolean;
  running: boolean;
  model: string | null;
  local: boolean;
  notice?: string | null;
};

export type DesktopIntent = "connect" | "disconnect" | "open";

export function desktopAction(
  intent: DesktopIntent,
  current: ClaudeDesktopStatus,
  quitConfirmed: boolean,
) {
  if (!(current.local && current.installed)) {
    return null;
  }
  if (current.connected !== (intent !== "connect")) {
    return "changed";
  }
  if (intent !== "open" && current.running && !quitConfirmed) {
    return "confirm";
  }
  return `/${intent}` as const;
}
