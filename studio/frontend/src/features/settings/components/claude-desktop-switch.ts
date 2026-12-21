// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ClaudeDesktopStatus = {
  installed: boolean;
  connected: boolean;
  running: boolean;
  model: string | null;
  local: boolean;
};

export type DesktopActionResult =
  | "/connect"
  | "/disconnect"
  | "/open"
  | "confirm"
  | "stale";

export function desktopAction(
  wasConnected: boolean,
  current: ClaudeDesktopStatus,
  quitConfirmed: boolean,
): DesktopActionResult | null {
  if (!(current.local && current.installed)) {
    return null;
  }
  // The status was re-read at click time and disagrees with what the card
  // showed. Never guess which action the user meant — say so instead of
  // silently doing nothing.
  if (current.connected !== wasConnected) {
    return "stale";
  }
  if (!current.connected) {
    return current.running && !quitConfirmed ? "confirm" : "/connect";
  }
  // Connected but closed: relaunching is the useful action. Disconnecting
  // stays available as a secondary button on the card.
  if (!current.running) {
    return "/open";
  }
  return quitConfirmed ? "/disconnect" : "confirm";
}