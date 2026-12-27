// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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

export function fillBlanks(command: string, values: Record<string, string>): string {
  const names = Object.keys(values).filter((name) => values[name]).sort((a, b) => b.length - a.length);
  if (!names.length) return command;
  return command.replace(new RegExp(names.map((name) => name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|"), "g"), (name) => values[name]);
}

export function tokenHeader(token: string): Record<string, string> {
  const value = token.trim();
  return { Authorization: /^\w+ \S/.test(value) ? value : `Bearer ${value}` };
}

export function githubLink(text: string): string {
  return /^[\w.-]+\/[\w.-]+$/.test(text) ? `https://github.com/${text}` : text;
}

export function githubProject(link: string): string {
  return link.trim().toLowerCase()
    .replace(/^(https?:\/\/)?(www\.)?github\.com\//, "")
    .replace(/[?#].*$/, "")
    .replace(/^([^/]+\/[^/]+)\/(tree|blob)\/[^/]+/, "$1")
    .replace(/(\/readme\.md)?\/*$/, "")
    .replace(/\.git$/, "");
}

export function suggestedConfig(draft: { url: string; headers: Record<string, string> }): string {
  return [draft.url, ...Object.entries(draft.headers).map(([key, value]) => `${key}=${value}`)].join("\n");
}

const COMMANDS = /^(\$\s*)?(npx|bunx|uvx|uv|npm|pnpm|yarn|bun|deno|docker|podman|node|pipx|python[\d.]*|claude|codex)\s/i;

export function isSearch(text: string): boolean {
  const typed = text.trim();
  return typed.length <= 160 && !COMMANDS.test(typed) && !/\bmcp-|-(mcp|server)\b/i.test(typed) && !/[\n/\\{}[\]"=:<>|_]|^[-$]|\s--?\w|\.\w/.test(typed);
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
