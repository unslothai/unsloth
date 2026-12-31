// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import {
  formatApiErrorBody,
  readFastApiError,
} from "@/lib/format-fastapi-error";

export type MemoryRecord = {
  id: string;
  scope: "personal" | "project";
  project_id: string | null;
  profile: string;
  category: string;
  key: string | null;
  fact: string;
  status: "active" | "archived" | "superseded" | "suppressed";
  pinned: boolean;
  importance: number;
  confidence: number;
  created_at: number;
  updated_at: number;
  confirmed_at: number | null;
  expires_at: number | null;
  source_thread_id: string | null;
  source_message_ids: string[];
  revision: number;
};

export type MemoryConflict = {
  id: number;
  record_id: string;
  fact: string;
  key: string | null;
  scope: "personal" | "project";
  project_id: string | null;
  created_at: number;
  incumbent_fact?: string | null;
  current_revision?: number | null;
};

export type MemoryManagerData = {
  records: MemoryRecord[];
  profile: string;
  can_write?: boolean;
  binding_version: string;
  account_id: string;
  thread_id: string | null;
  project_id: string | null;
  profiles: Array<{ id: string; name: string; shared: boolean }>;
  summary: { text: string; edited: boolean; updated_at: string };
  conflicts: MemoryConflict[];
  status: {
    records: number;
    active: number;
    archived: number;
    superseded: number;
    suppressed: number;
    pending_conversations: number;
    pending_messages?: number;
    retrying?: number;
    due_expirations?: number;
    dirty_scopes?: number;
    last_activity: number | null;
    database_bytes: number;
    fts: boolean;
  };
  maintenance: { last_dream_at: number | null; worker_running: boolean };
  settings: MemorySettings;
};

export type MemorySettings = {
  enabled: boolean;
  auto_capture: boolean;
  dreaming: boolean;
  semantic: boolean;
  retrieval: boolean;
  profile: string;
  context_bytes: number;
  max_records: number;
};

function fail(body: unknown, fallback: string): Error {
  return new Error(formatApiErrorBody(body) ?? fallback);
}

function isRecord(value: unknown): value is MemoryRecord {
  return (
    typeof value === "object" &&
    value !== null &&
    "id" in value &&
    typeof value.id === "string" &&
    "fact" in value &&
    typeof value.fact === "string" &&
    "scope" in value &&
    (value.scope === "personal" || value.scope === "project")
  );
}

export async function loadMemoryManager(
  query: URLSearchParams,
  fallback = "Could not load memories.",
): Promise<MemoryManagerData> {
  const response = await authFetch(`/api/settings/memory/records?${query}`);
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) throw fail(body, fallback);
  if (
    typeof body !== "object" ||
    body === null ||
    !("records" in body) ||
    !Array.isArray(body.records) ||
    !body.records.every(isRecord)
  ) {
    throw new Error(fallback);
  }
  return body as MemoryManagerData;
}

/** What the Manager displayed: every change names it, so the server can
 * refuse a change aimed at a profile, binding or project that moved since. */
export type MemoryTarget = {
  threadId?: string;
  profile: string;
  bindingVersion: string;
  accountId: string;
  projectId?: string | null;
};

export function targetQuery(
  target: MemoryTarget,
  extra: Record<string, string> = {},
): string {
  const query = new URLSearchParams(extra);
  query.set("profile", target.profile);
  query.set("expected_account", target.accountId);
  if (target.threadId) query.set("thread_id", target.threadId);
  if (target.bindingVersion !== undefined) {
    query.set("binding_version", String(target.bindingVersion));
  }
  if (target.projectId) query.set("project_id", target.projectId);
  return `?${query}`;
}

export async function saveMemoryRecord(
  payload: {
    id?: string;
    scope: "personal" | "project";
    project_id?: string | null;
    fact?: string;
    key?: string | null;
    category?: string;
    pinned?: boolean;
    importance?: number;
    confidence?: number;
    revision?: number;
  },
  target: MemoryTarget,
  fallback = "Could not save memory.",
): Promise<MemoryRecord> {
  const response = await authFetch(
    `/api/settings/memory/records${targetQuery(target)}`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
  );
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) throw fail(body, fallback);
  if (!isRecord(body)) throw new Error(fallback);
  return body;
}

export async function deleteMemoryRecord(
  record: Pick<MemoryRecord, "id" | "revision" | "project_id">,
  target: MemoryTarget,
  fallback = "Could not delete memory.",
): Promise<void> {
  const query = targetQuery(
    { ...target, projectId: record.project_id },
    { revision: String(record.revision) },
  );
  const response = await authFetch(
    `/api/settings/memory/records/${encodeURIComponent(record.id)}${query}`,
    { method: "DELETE" },
  );
  if (!response.ok) {
    throw new Error(await readFastApiError(response, fallback));
  }
}

export async function actOnMemoryRecord(
  record: Pick<MemoryRecord, "id" | "revision" | "project_id">,
  action: "pin" | "unpin" | "archive" | "restore",
  target: MemoryTarget,
  fallback = "Could not update memory.",
): Promise<MemoryRecord> {
  const query = targetQuery({ ...target, projectId: record.project_id });
  const response = await authFetch(
    `/api/settings/memory/records/${encodeURIComponent(record.id)}/action${query}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, revision: record.revision }),
    },
  );
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) throw fail(body, fallback);
  if (!isRecord(body)) throw new Error(fallback);
  return body;
}

export async function clearMemoryScope(
  scope: "personal" | "project" | "all",
  projectId: string | null | undefined,
  target: MemoryTarget,
  fallback = "Could not clear memories.",
): Promise<number> {
  const response = await authFetch(
    `/api/settings/memory/clear${targetQuery({ ...target, projectId: null })}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scope, project_id: projectId ?? null }),
    },
  );
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) throw fail(body, fallback);
  const deleted =
    typeof body === "object" && body !== null && "deleted" in body
      ? Number(body.deleted)
      : 0;
  return Number.isFinite(deleted) ? deleted : 0;
}

export async function saveMemoryProfile(
  id: string,
  name: string,
  accountId: string,
  fallback = "Could not save profile.",
): Promise<{ id: string; name: string; shared: boolean }> {
  const query = new URLSearchParams({ name, expected_account: accountId });
  const response = await authFetch(
    `/api/settings/memory/profiles/${encodeURIComponent(id)}?${query}`,
    { method: "PUT" },
  );
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) throw fail(body, fallback);
  return body as { id: string; name: string; shared: boolean };
}

export async function saveMemorySummary(
  payload: {
    text: string;
    scope: "personal" | "project";
    project_id?: string | null;
    updated_at: string;
  },
  target: MemoryTarget,
  fallback = "Could not save summary.",
): Promise<void> {
  const response = await authFetch(
    `/api/settings/memory/summary${targetQuery({ ...target, projectId: null })}`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
  );
  if (!response.ok) throw new Error(await readFastApiError(response, fallback));
}

export async function saveMemorySettings(
  patch: Partial<MemorySettings>,
  accountId: string,
  fallback = "Could not save memory settings.",
): Promise<MemorySettings> {
  const query = new URLSearchParams({ expected_account: accountId });
  const response = await authFetch(`/api/settings/memory/settings?${query}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) throw fail(body, fallback);
  return body as MemorySettings;
}

export async function runMemoryMaintenance(
  target: MemoryTarget,
  fallback = "Could not consolidate memories.",
): Promise<Record<string, number | boolean | string>> {
  const response = await authFetch(
    `/api/settings/memory/maintenance/run${targetQuery(target)}`,
    { method: "POST" },
  );
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) throw fail(body, fallback);
  return (body ?? {}) as Record<string, number | boolean | string>;
}

export async function resolveMemoryConflict(
  conflict: Pick<MemoryConflict, "id" | "project_id" | "current_revision">,
  accept: boolean,
  target: MemoryTarget,
  fallback = "Could not resolve conflict.",
): Promise<void> {
  const extra: Record<string, string> = { accept: accept ? "true" : "false" };
  if (conflict.current_revision != null) {
    extra.incumbent_revision = String(conflict.current_revision);
  }
  const query = targetQuery(
    { ...target, projectId: conflict.project_id },
    extra,
  );
  const response = await authFetch(
    `/api/settings/memory/conflicts/${conflict.id}/resolve${query}`,
    { method: "POST" },
  );
  if (!response.ok) throw new Error(await readFastApiError(response, fallback));
}
