// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { SandboxCapability } from "./api/sandbox-capability";
import type { PermissionMode, SandboxLevel } from "./stores/chat-runtime-store";
import type { ProjectRecord } from "./types";

export const SANDBOX_DOCS_URL =
  "https://unsloth.ai/docs/new/studio/sandboxing-in-unsloth";

export function osSandboxMissing(capability: SandboxCapability | null): boolean {
  if (capability === null) return false;
  if (capability.pythonOsIsolated && capability.terminalOsIsolated) return false;
  // The startup probe has not answered yet.
  return capability.backend !== "unknown";
}

export function sandboxOffInFolder(
  project: Pick<ProjectRecord, "workingFolder" | "sandboxWorkingFolder"> | undefined,
): boolean {
  return Boolean(project?.workingFolder) && !project?.sandboxWorkingFolder;
}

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
