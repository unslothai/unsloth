// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const CONNECT_APP_TOOL_NAME = "connect_app";
const SHOWN = /^Showed the user a card to connect (.+?)(?: \[([\w-]+)\])?\. Tell the user/;
const ASKS_FOR_APP = /\b(mcp|connectors?|connect|integrations?|npx|uvx)\b/i;

export function connectAppShown(result: unknown): { name: string; entryId: string | null } | null {
  const match = typeof result === "string" ? SHOWN.exec(result) : null;
  return match ? { name: match[1], entryId: match[2] ?? null } : null;
}

export function connectAppTool(toolsOn: boolean, appsOn: boolean, userTexts: readonly string[]): string[] {
  return toolsOn && (appsOn || userTexts.some((text) => ASKS_FOR_APP.test(text))) ? [CONNECT_APP_TOOL_NAME] : [];
}
