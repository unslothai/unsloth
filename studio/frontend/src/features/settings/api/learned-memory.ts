// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { formatApiErrorBody } from "@/lib/format-fastapi-error";

export type LearnedMemory = {
  enabled: boolean;
  thread_enabled: boolean;
  revision: number;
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
  return {
    enabled: body.enabled,
    thread_enabled: body.thread_enabled,
    revision: body.revision,
    used_bytes: body.used_bytes,
    max_bytes: body.max_bytes,
    entries,
  };
}

/** Reads, or with `patch` writes, the memory a project (or personal, with no project_id) holds. */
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
    throw new Error(formatApiErrorBody(body) ?? "Could not save memory.");
  }
  return parseMemory(await response.json());
}
