// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

import { SettingsRouteAbsentError } from "./settings-route-absent";

const ROUTE = "/api/settings/trusted-tool-folders";

export function parseTrustedFolders(text: string): string[] {
  return text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);
}

function normalizeFolderForCompare(folder: string): string {
  const trimmed = folder.trim();
  const isWindows = /^[a-zA-Z]:[\\/]/.test(trimmed) || trimmed.startsWith("\\\\");
  if (isWindows) {
    const slashed = trimmed.replace(/\//g, "\\");
    if (/^[a-zA-Z]:\\+$/.test(slashed)) return `${slashed.slice(0, 2)}\\`;
    return slashed.replace(/\\+$/, "");
  }
  if (/^\/+$/.test(trimmed)) return "/";
  return trimmed.replace(/\/+$/, "");
}

function isStrippedWhitespace(char: string): boolean {
  if (char.trim().length === 0) return true;
  const code = char.charCodeAt(0);
  // Python str.strip() also removes ASCII file/group/record/unit separators and NEL (U+0085).
  return (code >= 0x1c && code <= 0x1f) || code === 0x85;
}

function hasOuterStrippedWhitespace(value: string): boolean {
  if (value.length === 0) return false;
  return (
    isStrippedWhitespace(value[0]) ||
    isStrippedWhitespace(value[value.length - 1])
  );
}

export function appendTrustedFolder(
  draft: string,
  folder: string,
): { draft: string; folders: string[]; added: boolean; rejected?: boolean } {
  const existing = parseTrustedFolders(draft);
  if (/[\r\n]/.test(folder)) {
    return { draft, folders: existing, added: false, rejected: true };
  }
  if (folder.trim().length === 0) {
    return { draft, folders: existing, added: false };
  }
  // Both parseTrustedFolders (JS trim) and the backend (Python strip) remove outer whitespace,
  // which would silently target a different folder on save.
  if (hasOuterStrippedWhitespace(folder)) {
    return { draft, folders: existing, added: false, rejected: true };
  }
  const target = normalizeFolderForCompare(folder);
  if (existing.some((entry) => normalizeFolderForCompare(entry) === target)) {
    return { draft, folders: existing, added: false };
  }
  const folders = [...existing, folder];
  return { draft: folders.join("\n"), folders, added: true };
}

export async function loadTrustedToolFolders(fallbackMessage: string): Promise<string[]> {
  const res = await authFetch(ROUTE);
  // An older backend: hide the row instead of showing an unactionable error.
  if (res.status === 404) throw new SettingsRouteAbsentError(ROUTE);
  if (!res.ok) throw new Error(await readFastApiError(res, fallbackMessage));
  return ((await res.json()) as { folders: string[] }).folders;
}

export async function updateTrustedToolFolders(
  folders: string[],
  fallbackMessage: string,
): Promise<string[]> {
  const res = await authFetch(ROUTE, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ folders }),
  });
  if (!res.ok) throw new Error(await readFastApiError(res, fallbackMessage));
  return ((await res.json()) as { folders: string[] }).folders;
}

/** Trusts the folder a sandbox read approval names (a file's own folder); the server refuses what the list would. */
export async function addTrustedToolFolderFor(
  path: string,
  fallbackMessage: string,
): Promise<string> {
  const res = await authFetch(`${ROUTE}/add`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path }),
  });
  if (!res.ok) throw new Error(await readFastApiError(res, fallbackMessage));
  return ((await res.json()) as { folder: string }).folder;
}
