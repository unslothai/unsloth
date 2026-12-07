// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

export const EXTERNAL_IMPORT_SOURCES = [
  "cursor",
  "claude",
  "codex",
  "opencode",
] as const;

export type ExternalImportSource = (typeof EXTERNAL_IMPORT_SOURCES)[number];

export const EXTERNAL_IMPORT_LABELS: Record<ExternalImportSource, string> = {
  cursor: "Cursor",
  claude: "Claude Code",
  codex: "Codex",
  opencode: "OpenCode",
};

export type UnslothInstall = { path: string; chats: number };

export type ExternalImportStatus = {
  available: boolean;
  chats: number;
};

export type ExternalImportResult = {
  newChats: number;
  messages: number;
  warnings: string[];
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await authFetch(path, init);
  if (!res.ok) {
    throw new Error(await readFastApiError(res, "External import failed"));
  }
  return res.json();
}

export function loadExternalImportStatus(
  source: ExternalImportSource,
): Promise<ExternalImportStatus> {
  return request(`/api/import/${source}/status`);
}

type ImportResponse = { new_chats: number; messages: number; warnings: string[] };

function toResult(result: ImportResponse): ExternalImportResult {
  return {
    newChats: result.new_chats,
    messages: result.messages,
    warnings: result.warnings,
  };
}

const JSON_HEADERS = { "Content-Type": "application/json" };

/** `excluded` leaves those projects out now and on every later sync; omitted keeps the saved choice. */
export async function importExternalChats(
  source: ExternalImportSource,
  excluded?: string[],
): Promise<ExternalImportResult> {
  return toResult(
    await request<ImportResponse>(`/api/import/${source}`, {
      method: "POST",
      ...(excluded
        ? { headers: JSON_HEADERS, body: JSON.stringify({ excluded }) }
        : {}),
    }),
  );
}

/** A project the source would import; key "" is chats outside any project. */
export type ExternalImportProject = { key: string; name: string; chats: number };

export function loadExternalImportProjects(
  source: ExternalImportSource,
): Promise<ExternalImportProject[]> {
  return request(`/api/import/${source}/projects`);
}

export type ExternalImportSourceState = {
  lastImportedAt: number | null;
  excluded: string[];
  path: string | null;
};

export type ExternalImportOverview = {
  autoSync: boolean;
  intervalMinutes: number;
  sources: Partial<Record<ExternalImportSource | "unsloth", ExternalImportSourceState>>;
};

export function loadExternalImportOverview(): Promise<ExternalImportOverview> {
  return request("/api/import/overview");
}

export function saveExternalImportSettings(settings: {
  autoSync: boolean;
}): Promise<ExternalImportOverview> {
  return request("/api/import/settings", {
    method: "PUT",
    headers: JSON_HEADERS,
    body: JSON.stringify(settings),
  });
}

export function saveExternalImportSelection(
  source: ExternalImportSource,
  excluded: string[],
): Promise<ExternalImportSourceState> {
  return request(`/api/import/${source}/selection`, {
    method: "PUT",
    headers: JSON_HEADERS,
    body: JSON.stringify({ excluded }),
  });
}

/** Other Studio folders on the host besides the running one. */
export function loadUnslothInstalls(): Promise<UnslothInstall[]> {
  return request("/api/import/unsloth/candidates");
}

export async function importUnslothInstall(
  path: string,
): Promise<ExternalImportResult> {
  return toResult(
    await request<ImportResponse>("/api/import/unsloth", {
      method: "POST",
      headers: JSON_HEADERS,
      body: JSON.stringify({ path }),
    }),
  );
}
