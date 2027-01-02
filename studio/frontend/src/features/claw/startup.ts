// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { lazy } from "react";

export {
  useClawAttention,
  useRunningOutsideClaw,
  useWaitingOutsideClaw,
} from "./attention";
export { leaveAgent, reopenAgent, returnToAgent } from "./agent-reopened";
export { type ClawSearch, validateClawSearch } from "./claw-search";

// Shows nothing itself, so the first screen does not wait for it.
export const ClawBackground = lazy(() => import("./background"));

export function preloadClawWindow(): Promise<unknown> {
  return import("./chat/window-parts").then((parts) => parts.preloadClawWindow());
}
