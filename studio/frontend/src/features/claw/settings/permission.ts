// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ClawSettings } from "../types";

export type ClawPermission = "ask" | "auto" | "off" | "full";

interface Permissions {
  access: ClawSettings["access"];
  approvals: { mode: ClawSettings["approvals"]["mode"] };
}

/** With full access the agent still asks before risky actions, as it works while nobody watches. */
const SETTINGS: Record<ClawPermission, Permissions> = {
  ask: { access: "sandbox", approvals: { mode: "all" } },
  auto: { access: "sandbox", approvals: { mode: "risky" } },
  off: { access: "sandbox", approvals: { mode: "never" } },
  full: { access: "full", approvals: { mode: "risky" } },
};

export const permissionSettings = (permission: ClawPermission): Permissions => SETTINGS[permission];

export function permissionOf({ access, approvals }: Permissions): ClawPermission {
  if (access === "full") return "full";
  return approvals.mode === "all" ? "ask" : approvals.mode === "never" ? "off" : "auto";
}
