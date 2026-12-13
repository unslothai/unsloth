// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Host paths an approved High call may read or write inside the OS sandbox (tool_start `sandbox_paths`). */
export type SandboxPaths = { read: string[]; write: string[] };

function strings(value: unknown): string[] {
  return Array.isArray(value)
    ? value.filter((item): item is string => typeof item === "string" && item.length > 0)
    : [];
}

export function sandboxPathsFrom(value: unknown): SandboxPaths | undefined {
  if (!value || typeof value !== "object") return undefined;
  const { read, write } = value as { read?: unknown; write?: unknown };
  if (!Array.isArray(read) && !Array.isArray(write)) return undefined;
  return { read: strings(read), write: strings(write) };
}
