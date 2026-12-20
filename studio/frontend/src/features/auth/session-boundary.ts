// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Kept out of session-events.ts: that module's exported event names are read at
// module scope by startup-cycle modules, so it must stay free of runtime imports.
import { getApiTarget } from "../../lib/api-base.ts";
import {
  AUTH_SESSION_MARK_KEY,
  AUTH_TOKEN_KEY,
  isProfileSessionBoundaryEvent,
} from "./profile-sessions.ts";

/** True for a session start/clear/mark change in the active profile, never a token-only refresh. */
export function isAuthSessionBoundaryEvent(
  event: Pick<StorageEvent, "key" | "oldValue" | "newValue">,
): boolean {
  const target = getApiTarget();
  if (target.kind === "remote") {
    return isProfileSessionBoundaryEvent(target.profileId, event);
  }
  return (
    event.key === AUTH_SESSION_MARK_KEY ||
    (event.key === AUTH_TOKEN_KEY && event.newValue === null)
  );
}
