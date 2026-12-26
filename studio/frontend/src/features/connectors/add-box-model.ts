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

const COMMANDS = /^(\$\s*)?(npx|bunx|uvx|uv|npm|pnpm|yarn|bun|deno|docker|podman|node|pipx|python[\d.]*|claude|codex)\s/i;

export function isSearch(text: string): boolean {
  const typed = text.trim();
  return typed.length <= 40 && !COMMANDS.test(typed) && !/\bmcp-|-(mcp|server)\b/i.test(typed) && !/[\n/\\{}[\]"=:<>|]|^[-$]|\s--?\w|\.\w/.test(typed);
}

export function matchesWords(query: string, ...texts: string[]): boolean {
  const text = texts.join(" ").toLowerCase();
  return query.toLowerCase().split(/\s+/).filter(Boolean).every((word) => text.includes(word));
}

function hostOf(url: string): string | null {
  try {
    return new URL(url).host;
  } catch {
    return null;
  }
}

export function listedApp<T extends { id: string; url: string }>(
  draft: { url: string; local: boolean; package?: string | null },
  catalog: readonly T[],
): T | null {
  if (!draft.local) {
    const host = hostOf(draft.url);
    return catalog.find((entry) => host !== null && hostOf(entry.url) === host) ?? null;
  }
  const words = draft.package?.toLowerCase().replace(/^(@?[^@]+)@.*$/, "$1").split(/[/@_-]+/) ?? [];
  return catalog.find((entry) => words.includes(entry.id)) ?? null;
}

export function addsItself(draft: Pick<
  McpPasteServer,
  "local" | "turned_off" | "use_oauth" | "from_env" | "missing" | "exists"
>): boolean {
  // Adding contacts the address, so one filled from this computer waits for a click.
  return !(draft.local || draft.turned_off || draft.use_oauth || draft.from_env || draft.missing.length || draft.exists);
}
