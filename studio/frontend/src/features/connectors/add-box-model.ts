// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { McpPasteServer } from "@/features/chat/api/mcp-servers-api";

export function looksLikeSkill(text: string): "link" | "file" | null {
  if (/^(https?:\/\/)?(www\.)?github\.com\/[^\s/]+\/[^\s/]+\S*$/i.test(text)) return "link";
  if (/^---\r?\n[\s\S]*?^(name|description):[\s\S]*?^---\s*$/m.test(text)) return "file";
  return null;
}

export function filledHeaders(
  draft: { headers: Record<string, string>; missing: readonly string[] },
  values: Record<string, string>,
): Record<string, string> {
  const headers = { ...draft.headers };
  for (const key of draft.missing) {
    const typed = values[key]?.trim();
    if (!typed) continue;
    const prefix = headers[key] ?? "";
    headers[key] = prefix && typed.toLowerCase().startsWith(prefix.trim().toLowerCase()) ? typed : `${prefix}${typed}`;
  }
  return headers;
}

export function tokenHeader(token: string): Record<string, string> {
  const value = token.trim();
  return { Authorization: /^\w+ \S/.test(value) ? value : `Bearer ${value}` };
}

export function githubLink(text: string): string {
  return /^[\w.-]+\/[\w.-]+$/.test(text) ? `https://github.com/${text}` : text;
}

export function suggestedConfig(draft: { url: string; headers: Record<string, string> }): string {
  return [draft.url, ...Object.entries(draft.headers).map(([key, value]) => `${key}=${value}`)].join("\n");
}

export function addsItself(draft: Pick<
  McpPasteServer,
  "local" | "turned_off" | "use_oauth" | "from_env" | "missing" | "exists"
>): boolean {
  // Adding contacts the address, so one filled from this computer waits for a click.
  return !(draft.local || draft.turned_off || draft.use_oauth || draft.from_env || draft.missing.length || draft.exists);
}
