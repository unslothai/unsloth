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

export function appendTrustedFolder(
  draft: string,
  folder: string,
): { draft: string; folders: string[]; added: boolean; rejected?: boolean } {
  const existing = parseTrustedFolders(draft);
  if (/[\r\n]/.test(folder)) {
    return { draft, folders: existing, added: false, rejected: true };
  }
  const trimmed = folder.trim();
  if (!trimmed) {
    return { draft, folders: existing, added: false };
  }
  // `parseTrustedFolders` trims each line, so outer whitespace would silently target a different path.
  if (folder !== trimmed) {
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
