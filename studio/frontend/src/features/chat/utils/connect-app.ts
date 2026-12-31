// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const CONNECT_APP_TOOL_NAME = "connect_app";
const SHOWN = /^Showed the user a card to connect (.+?)(?: \[([\w-]+)\])?\. Tell the user/;

export function connectAppShown(result: unknown): { name: string; entryId: string | null } | null {
  const match = typeof result === "string" ? SHOWN.exec(result) : null;
  return match ? { name: match[1], entryId: match[2] ?? null } : null;
}

// Adding it later makes the server read the whole chat again.
export function connectAppTool(toolsOn: boolean): string[] {
  return toolsOn ? [CONNECT_APP_TOOL_NAME] : [];
}
