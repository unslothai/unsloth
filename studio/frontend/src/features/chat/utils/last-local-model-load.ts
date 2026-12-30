// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { accountDatabaseName } from "@/lib/account-transition";

export type LastLocalModelKind = "gguf" | "model";

const PATH_LIKE_ID_RE = /^(?:[/~]|[A-Za-z]:[\\/]|\\\\)/;

function isPathLikeId(id: string): boolean {
  return PATH_LIKE_ID_RE.test(id);
}

export type LastLocalModelLoad = {
  id: string;
  kind: LastLocalModelKind;
  ggufVariant: string | null;
};

const API_PATH = "/api/settings/last-local-model";
const LEGACY_STORAGE_KEY = "unsloth.last-local-model-load.v1";

// A manual load can precede the first last-model GET. In that case device
// preferences may already know which backup was restored.
let observedRestoreId: string | null | undefined;

function currentRestoreId(): string | null | undefined {
  if (observedRestoreId !== undefined) return observedRestoreId;
  try {
    return localStorage.getItem(accountDatabaseName("unsloth_client_prefs_restore")) ?? undefined;
  } catch {
    return undefined;
  }
}

function isLastLocalModelKind(value: unknown): value is LastLocalModelKind {
  return value === "gguf" || value === "model";
}

function toRecord(input: {
  id?: unknown;
  kind?: unknown;
  ggufVariant?: unknown;
}): LastLocalModelLoad | null {
  if (typeof input.id !== "string" || !isLastLocalModelKind(input.kind)) {
    return null;
  }
  const id = input.id.trim();
  const ggufVariant =
    typeof input.ggufVariant === "string"
      ? input.ggufVariant.trim() || null
      : null;
  if (!id) {
    return null;
  }
  if (input.kind === "gguf" && !ggufVariant && !isPathLikeId(id)) {
    return null;
  }
  return { id, kind: input.kind, ggufVariant };
}

function sameRecord(a: LastLocalModelLoad, b: LastLocalModelLoad): boolean {
  return a.id === b.id && a.kind === b.kind && a.ggufVariant === b.ggufVariant;
}

function writeLegacyRecord(
  record: LastLocalModelLoad | null,
  pendingSync: boolean,
  loadedAt: number,
  restoreId: string | null | undefined,
): void {
  try {
    if (!record) {
      localStorage.removeItem(LEGACY_STORAGE_KEY);
      return;
    }
    localStorage.setItem(
      LEGACY_STORAGE_KEY,
      JSON.stringify({
        id: record.id,
        kind: record.kind,
        ggufVariant: record.ggufVariant,
        loadedAt,
        pendingSync,
        restoreId,
      }),
    );
  } catch {
    // Storage unavailable (private mode, quota): best effort only.
  }
}

type LegacyEntry = {
  record: LastLocalModelLoad;
  pendingSync: boolean;
  loadedAt: number | null;
  restoreId: string | null;
};

function readLegacyEntry(): LegacyEntry | null {
  try {
    const raw = localStorage.getItem(LEGACY_STORAGE_KEY);
    if (!raw) {
      return null;
    }
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    const record = toRecord(parsed);
    if (!record) {
      return null;
    }
    return {
      record,
      pendingSync: parsed.pendingSync === true,
      restoreId: typeof parsed.restoreId === "string" ? parsed.restoreId : null,
      loadedAt: typeof parsed.loadedAt === "number" ? parsed.loadedAt : null,
    };
  } catch {
    return null;
  }
}

export async function readLastLocalModelLoad(
  signal?: AbortSignal,
): Promise<LastLocalModelLoad | null> {
  try {
    const res = await authFetch(API_PATH, { signal });
    if (res.ok) {
      const data = (await res.json()) as {
        id?: unknown;
        kind?: unknown;
        gguf_variant?: unknown;
        loaded_at?: unknown;
        server_now?: unknown;
        restoreId?: string | null;
      };
      const record = toRecord({
        id: data.id,
        kind: data.kind,
        ggufVariant: data.gguf_variant,
      });
      observedRestoreId = data.restoreId;
      const legacy = readLegacyEntry();
      let backendLoadedAt =
        typeof data.loaded_at === "number" ? data.loaded_at : null;
      if (backendLoadedAt !== null && typeof data.server_now === "number") {
        backendLoadedAt -= data.server_now - Date.now();
      }
      // Even an empty backup supersedes pending and acknowledged browser loads.
      if (data.restoreId && legacy?.restoreId !== data.restoreId) {
        writeLegacyRecord(record, false, backendLoadedAt ?? Date.now(), data.restoreId);
        return record;
      }
      if (record) {
        if (
          legacy &&
          legacy.loadedAt !== null &&
          (backendLoadedAt === null
            ? legacy.pendingSync
            : legacy.loadedAt > backendLoadedAt)
        ) {
          recordLastLocalModelLoad({
            ...legacy.record,
            loadedAt: legacy.loadedAt,
          });
          return legacy.record;
        }
        if (legacy?.pendingSync) {
          writeLegacyRecord(record, false, backendLoadedAt ?? Date.now(), data.restoreId);
        }
        return record;
      }
    }
  } catch (err) {
    if ((err as { name?: string } | null)?.name === "AbortError") {
      throw err;
    }
  }
  const legacy = readLegacyEntry();
  const restoreId = currentRestoreId();
  return restoreId && legacy?.restoreId !== restoreId ? null : legacy?.record ?? null;
}

export function recordLastLocalModelLoad(input: {
  id: string;
  kind: LastLocalModelKind;
  ggufVariant?: string | null;
  loadedAt?: number;
}): void {
  const record = toRecord(input);
  if (!record) {
    return;
  }
  const loadedAt =
    typeof input.loadedAt === "number" ? input.loadedAt : Date.now();
  const restoreId = currentRestoreId();
  writeLegacyRecord(record, true, loadedAt, restoreId);
  authFetch(API_PATH, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      id: record.id,
      kind: record.kind,
      gguf_variant: record.ggufVariant,
      loaded_at: loadedAt,
      client_now: Date.now(),
      // Only a retry can be older than a restore; a load that just finished cannot.
      restoreId: input.loadedAt === undefined ? undefined : restoreId,
    }),
  })
    .then(async (res) => {
      if (!res.ok) {
        return;
      }
      let serverRestoreId = restoreId;
      let serverRecord: LastLocalModelLoad | null = null;
      let serverLoadedAt: number | null = null;
      try {
        const body = (await res.json()) as {
          id?: unknown;
          kind?: unknown;
          gguf_variant?: unknown;
          loaded_at?: unknown;
          server_now?: unknown;
          restoreId?: string | null;
        };
        serverRestoreId = body.restoreId;
        serverRecord = toRecord({
          id: body.id,
          kind: body.kind,
          ggufVariant: body.gguf_variant,
        });
        serverLoadedAt =
          typeof body.loaded_at === "number" ? body.loaded_at : null;
        if (serverLoadedAt !== null && typeof body.server_now === "number") {
          serverLoadedAt -= body.server_now - Date.now();
        }
      } catch {
        // Pre-loaded_at backend or opaque response: fall back to our stamp.
      }
      const legacy = readLegacyEntry();
      if (
        !legacy?.pendingSync ||
        !sameRecord(legacy.record, record) ||
        legacy.loadedAt !== loadedAt ||
        legacy.restoreId !== (restoreId ?? null)
      ) {
        return;
      }
      if (serverRestoreId) observedRestoreId = serverRestoreId;
      if (
        (serverRestoreId && serverRestoreId !== restoreId) ||
        (serverRecord && !sameRecord(serverRecord, record))
      ) {
        writeLegacyRecord(serverRecord, false, serverLoadedAt ?? Date.now(), serverRestoreId);
      } else {
        writeLegacyRecord(record, false, serverLoadedAt ?? loadedAt, restoreId);
      }
    })
    .catch(() => {
      // Best effort; the read path reconciles the pending shadow next launch.
    });
}
