// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

/** Display order. */
export const EXTERNAL_IMPORT_SOURCES = [
  "claude",
  "codex",
  "cursor",
  "t3code",
  "lmstudio",
  "ollama",
  "strata",
  "opencode",
  "gemini",
  "hermes",
  "pi",
  "dsh",
] as const;

export type ExternalImportSource = (typeof EXTERNAL_IMPORT_SOURCES)[number];

export const EXTERNAL_IMPORT_LABELS: Record<ExternalImportSource, string> = {
  cursor: "Cursor",
  t3code: "T3 Code",
  claude: "Claude Code",
  codex: "OpenAI Codex",
  opencode: "OpenCode",
  dsh: "DeepSeek Harness",
  lmstudio: "LM Studio",
  ollama: "Ollama",
  strata: "Strata",
  pi: "Pi",
  gemini: "Gemini CLI",
  hermes: "Hermes Agent",
};

export type UnslothInstall = { path: string; chats: number };

export type ExternalImportStatus = {
  available: boolean;
  chats: number;
  unreadable?: boolean;
};

export type ExternalImportResult = {
  newChats: number;
  messages: number;
  skipped: number;
  warnings: string[];
  instructionsAdded: boolean;
  mcpServersAdded: number;
  missingDocuments: string[];
  /** Indexing job id to file name. */
  indexingDocuments: Record<string, string>;
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await authFetch(path, init);
  if (!res.ok) {
    throw new Error(await readFastApiError(res, "External import failed"));
  }
  return res.json();
}

export function loadExternalImportStatus(
  source: ExternalImportSource | "llamacpp",
): Promise<ExternalImportStatus> {
  return request(`/api/import/${source}/status`);
}

type ImportResponse = {
  new_chats: number;
  messages: number;
  skipped?: number;
  warnings: string[];
  instructions_added?: boolean;
  mcp_servers_added?: number;
  missing_documents?: string[];
  indexing_documents?: Record<string, string>;
};

function toResult(result: ImportResponse): ExternalImportResult {
  return {
    newChats: result.new_chats,
    messages: result.messages,
    skipped: result.skipped ?? 0,
    warnings: result.warnings,
    instructionsAdded: result.instructions_added ?? false,
    mcpServersAdded: result.mcp_servers_added ?? 0,
    missingDocuments: result.missing_documents ?? [],
    indexingDocuments: result.indexing_documents ?? {},
  };
}

const JSON_HEADERS = { "Content-Type": "application/json" };

export type ExternalImportChoice = {
  excluded: string[];
  chats: boolean;
  instructions: boolean;
  mcpServers: string[];
};

export async function importExternalChats(
  source: ExternalImportSource,
  choice?: ExternalImportChoice,
): Promise<ExternalImportResult> {
  return toResult(
    await request<ImportResponse>(`/api/import/${source}`, {
      method: "POST",
      ...(choice
        ? { headers: JSON_HEADERS, body: JSON.stringify(choice) }
        : {}),
    }),
  );
}

export type ExternalImportSetup = {
  instructions: { path: string; chars: number; imported: boolean } | null;
  mcpServers: Array<{
    name: string;
    address: string;
    local: boolean;
    added: boolean;
  }>;
};

export function loadExternalImportSetup(
  source: ExternalImportSource,
): Promise<ExternalImportSetup> {
  return request(`/api/import/${source}/setup`);
}

/** A project the source would import; key "" is chats outside any project. */
export type ExternalImportProject = {
  key: string;
  name: string;
  chats: number;
};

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
  sources: Partial<
    Record<ExternalImportSource | "unsloth", ExternalImportSourceState>
  >;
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
