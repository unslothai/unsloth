// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ContextMemorySnapshot } from "@/components/context-memory-section";
import { authFetch } from "@/features/auth";
import {
  formatApiErrorBody,
  readFastApiError,
} from "@/lib/format-fastapi-error";

export type LearnedMemory = {
  enabled: boolean;
  thread_enabled: boolean;
  revision: number;
  used_bytes: number;
  max_bytes: number;
  entries: Record<string, { value: string; sourceThreadId?: string }>;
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
    entries[key] = {
      value: entry.value,
      ...("source_thread_id" in entry &&
      typeof entry.source_thread_id === "string"
        ? { sourceThreadId: entry.source_thread_id }
        : {}),
    };
  }
  return {
    enabled: body.enabled,
    thread_enabled: body.thread_enabled,
    revision: body.revision,
    used_bytes: body.used_bytes,
    max_bytes: body.max_bytes,
    entries,
  };
}

export async function requestLearnedMemory(
  query: string,
  patch?: object,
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
    throw new Error(
      formatApiErrorBody(body) ??
        (patch ? "Could not save memory." : "Could not load memory."),
    );
  }
  return parseMemory(await response.json());
}

export async function getMemoryContext(
  threadId: string,
  contextLength: number,
) {
  const query = new URLSearchParams({
    thread_id: threadId,
    context_length: String(contextLength),
  });
  const response = await authFetch(`/api/chat/memory-context?${query}`);
  if (!response.ok)
    throw new Error(
      await readFastApiError(response, "Could not load chat memory."),
    );
  const body = await response.json();
  if (
    typeof body?.text !== "string" ||
    !Number.isSafeInteger(body.omitted) ||
    body.omitted < 0
  ) {
    throw new Error("Invalid chat memory response.");
  }
  return { text: body.text as string, omitted: body.omitted as number };
}

// Present the selected facts from the memory endpoint. Keep the original text readable if
// a server uses a different prompt format. Selection and budgeting belong to that server.
export async function loadChatContextMemory(
  threadId: string,
  contextLength: number,
  projectId?: string | null,
): Promise<ContextMemorySnapshot> {
  const query = new URLSearchParams({ thread_id: threadId }).toString();
  const settings = await requestLearnedMemory(query);
  if (!settings.enabled || !settings.thread_enabled) {
    return {
      enabled: false,
      groups: [],
      unavailableReason: !settings.enabled
        ? "Memory is turned off in Settings."
        : undefined,
    };
  }
  const [context, project] = await Promise.all([
    getMemoryContext(threadId, contextLength),
    projectId
      ? requestLearnedMemory(
          new URLSearchParams({
            project_id: projectId,
            thread_id: threadId,
          }).toString(),
        )
      : null,
  ]);
  const { text, omitted } = context;
  const savedHere = [
    ...Object.entries(settings.entries)
      .filter(([, entry]) => entry.sourceThreadId === threadId)
      .map(([key, entry]) => ({
        key: "personal." + key,
        text: entry.value,
        scope: "Personal",
      })),
    ...Object.entries(project?.entries ?? {})
      .filter(([, entry]) => entry.sourceThreadId === threadId)
      .map(([key, entry]) => ({
        key: "project." + key,
        text: entry.value,
        scope: "Project",
      })),
  ];
  const snapshot = { enabled: true, omitted, groups: [], savedHere };
  if (!text) return snapshot;
  const lines = text.trim().split("\n");
  const groups = new Map<string, { key: string; text: string }[]>();
  const raw = { ...snapshot, rawText: text };
  if (
    lines[0] !== "<remembered_facts>" ||
    lines.at(-1) !== "</remembered_facts>" ||
    lines.length < 4
  )
    return raw;
  for (const line of lines.slice(2, -1)) {
    const match = /^(personal|project)\.([a-z][a-z0-9_]*): (.+)$/su.exec(line);
    if (!match) return raw;
    let value: unknown;
    try {
      value = JSON.parse(match[3]);
    } catch {
      return raw;
    }
    if (typeof value !== "string") return raw;
    const label = match[1] === "personal" ? "Personal" : "Project";
    const facts = groups.get(label) ?? [];
    facts.push({ key: match[2], text: value });
    groups.set(label, facts);
  }
  return {
    ...snapshot,
    groups: Array.from(groups, ([label, facts]) => ({ label, facts })),
  };
}
