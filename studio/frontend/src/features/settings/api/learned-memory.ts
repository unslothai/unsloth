// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import type { ProjectMemoryMode } from "@/features/chat/types";
import {
  formatApiErrorBody,
  readFastApiError,
} from "@/lib/format-fastapi-error";

export type LearnedMemory = {
  enabled: boolean;
  thread_enabled: boolean;
  /** The project's mode for a project or project chat; "default" otherwise. Older servers omit it. */
  project_mode?: ProjectMemoryMode;
  revision: number;
  /** The profile this memory was read from; edits must name it back. */
  profile?: string;
  account_id?: string;
  used_bytes: number;
  max_bytes: number;
  entries: Record<string, { value: string }>;
};

function parseMemory(body: unknown): LearnedMemory {
  if (
    typeof body !== "object" ||
    body === null ||
    !("enabled" in body) ||
    typeof body.enabled !== "boolean" ||
    !("thread_enabled" in body) ||
    typeof body.thread_enabled !== "boolean" ||
    !("revision" in body) ||
    typeof body.revision !== "number" ||
    !("used_bytes" in body) ||
    typeof body.used_bytes !== "number" ||
    !("max_bytes" in body) ||
    typeof body.max_bytes !== "number" ||
    !("entries" in body) ||
    typeof body.entries !== "object" ||
    body.entries === null
  ) {
    throw new Error("Invalid memory response.");
  }
  const entries: LearnedMemory["entries"] = {};
  for (const [key, entry] of Object.entries(body.entries)) {
    if (
      typeof entry !== "object" ||
      entry === null ||
      !("value" in entry) ||
      typeof entry.value !== "string"
    )
      throw new Error("Invalid memory fact.");
    entries[key] = { value: entry.value };
  }
  const projectMode =
    "project_mode" in body &&
    (body.project_mode === "default" ||
      body.project_mode === "project_only" ||
      body.project_mode === "off")
      ? body.project_mode
      : undefined;
  return {
    enabled: body.enabled,
    thread_enabled: body.thread_enabled,
    ...(projectMode ? { project_mode: projectMode } : {}),
    revision: body.revision,
    ...("account_id" in body && typeof body.account_id === "string"
      ? { account_id: body.account_id }
      : {}),
    ...("profile" in body && typeof body.profile === "string"
      ? { profile: body.profile }
      : {}),
    used_bytes: body.used_bytes,
    max_bytes: body.max_bytes,
    entries,
  };
}

export async function requestLearnedMemory(
  query: string,
  patch?: object,
  fallback = patch ? "Could not save memory." : "Could not load memory.",
): Promise<LearnedMemory> {
  const response = await authFetch(
    `/api/settings/learned-memory?${query}`,
    patch
      ? {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(patch),
        }
      : undefined,
  );
  if (!response.ok) {
    const body: unknown = await response.json().catch(() => null);
    throw new Error(formatApiErrorBody(body) ?? fallback);
  }
  return parseMemory(await response.json());
}

type MemoryFact = {
  scope: "personal" | "project";
  key: string;
  value: string;
};

export type ContextMemorySnapshot = {
  status:
    | "enabled"
    | "settings_disabled"
    | "project_disabled"
    | "thread_disabled"
    | "missing_thread";
  facts: readonly MemoryFact[];
  saved_here: readonly MemoryFact[];
  omitted: number;
};

function hasOmittedCount(body: unknown): body is { omitted: number } {
  return (
    typeof body === "object" &&
    body !== null &&
    "omitted" in body &&
    typeof body.omitted === "number" &&
    Number.isSafeInteger(body.omitted) &&
    body.omitted >= 0
  );
}

function isMemoryFact(fact: unknown): fact is MemoryFact {
  return (
    typeof fact === "object" &&
    fact !== null &&
    "scope" in fact &&
    (fact.scope === "personal" || fact.scope === "project") &&
    "key" in fact &&
    typeof fact.key === "string" &&
    "value" in fact &&
    typeof fact.value === "string"
  );
}

/** A connection chat: the backend sizes its memory as the chat request does. */
export type MemoryConnection = {
  providerType?: string | null;
  providerId?: string | null;
  model?: string | null;
  compactionPercent?: number | null;
  contextWindow?: number | null;
};

async function fetchMemoryContext(
  threadId: string,
  contextLength: number | null,
  fallback: string,
  connection?: MemoryConnection | null,
): Promise<unknown> {
  const query = new URLSearchParams({ thread_id: threadId });
  if (contextLength) query.set("context_length", String(contextLength));
  if (connection?.providerType)
    query.set("provider_type", connection.providerType);
  if (connection?.providerId) query.set("provider_id", connection.providerId);
  if (connection?.model) query.set("model", connection.model);
  if (connection?.compactionPercent)
    query.set("compaction_percent", String(connection.compactionPercent));
  if (connection?.contextWindow)
    query.set("context_window", String(connection.contextWindow));
  const response = await authFetch(`/api/chat/memory-context?${query}`);
  if (!response.ok) {
    throw new Error(await readFastApiError(response, fallback));
  }
  return response.json();
}

export async function getMemoryContext(
  threadId: string,
  contextLength: number,
) {
  const body = await fetchMemoryContext(
    threadId,
    contextLength,
    "Could not load chat memory.",
  );
  if (
    !hasOmittedCount(body) ||
    !("text" in body) ||
    typeof body.text !== "string"
  ) {
    throw new Error("Invalid chat memory response.");
  }
  return { text: body.text, omitted: body.omitted };
}

export async function loadChatContextMemory(
  threadId: string,
  contextLength: number | null,
  fallback: string,
  connection?: MemoryConnection | null,
): Promise<ContextMemorySnapshot> {
  const body = await fetchMemoryContext(
    threadId,
    contextLength,
    fallback,
    connection,
  );
  if (
    !hasOmittedCount(body) ||
    !("status" in body) ||
    (body.status !== "enabled" &&
      body.status !== "settings_disabled" &&
      body.status !== "project_disabled" &&
      body.status !== "thread_disabled" &&
      body.status !== "missing_thread") ||
    !("facts" in body) ||
    !Array.isArray(body.facts) ||
    !body.facts.every(isMemoryFact) ||
    !("saved_here" in body) ||
    !Array.isArray(body.saved_here) ||
    !body.saved_here.every(isMemoryFact)
  ) {
    throw new Error(fallback);
  }
  return {
    status: body.status,
    facts: body.facts,
    saved_here: body.saved_here,
    omitted: body.omitted,
  };
}
