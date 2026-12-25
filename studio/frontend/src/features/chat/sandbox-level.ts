// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Type-only imports keep this module loadable by the node tests.
import type { SandboxCapability } from "./api/sandbox-capability";
import type { PermissionMode, SandboxLevel } from "./stores/chat-runtime-store";
import type { ProjectRecord } from "./types";

export const SANDBOX_DOCS_URL =
  "https://unsloth.ai/docs/new/studio/sandboxing-in-unsloth";

/** Settled: Python or Terminal runs without OS isolation; unknown or probing is not missing. */
export function osSandboxMissing(capability: SandboxCapability | null): boolean {
  if (capability === null) return false;
  if (capability.pythonOsIsolated && capability.terminalOsIsolated) return false;
  // Same as capabilityPending: the startup probe has not answered yet.
  return capability.backend !== "unknown";
}

/** A folder the user picked runs Python and Terminal outside the OS sandbox, whatever the level,
 *  until its project keeps the sandbox on. */
export function sandboxOffInFolder(
  project: Pick<ProjectRecord, "workingFolder" | "sandboxWorkingFolder"> | undefined,
): boolean {
  return Boolean(project?.workingFolder) && !project?.sandboxWorkingFolder;
}

/** Switch on = High (OS sandboxing). Without an OS sandbox the calls run on software sandboxing,
 *  so the switch shows Low whatever was saved. Full access drops the sandbox, so the switch is
 *  disabled there and keeps showing the level. */
export function sandboxSwitchState(
  level: SandboxLevel,
  permissionMode: PermissionMode,
  capability: SandboxCapability | null = null,
): { checked: boolean; disabled: boolean } {
  return {
    checked: level === "high" && !osSandboxMissing(capability),
    disabled: permissionMode === "full",
  };
}
