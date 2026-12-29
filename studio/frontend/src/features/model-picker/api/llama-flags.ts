// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch, getAuthSessionEpoch } from "@/features/auth";
import {
  AUTH_SESSION_CLEARED_EVENT,
  AUTH_SESSION_STORED_EVENT,
} from "@/features/auth/session-events";
import { loadRuntimeInfo } from "@/features/settings/api/llama-runtime-profiles";
import { RUNTIME_PROFILES_CHANGED } from "@/features/settings/api/llama-runtime-events";
import { isRuntimeId } from "@/features/settings/api/llama-runtime-payload";

export type LlamaFlagCatalog = {
  flags: Record<string, string>;
  managed: ReadonlySet<string>;
  switches: ReadonlySet<string>;
  maxBytes: number;
  windowsCommandBudget: number;
  defaultParallelSlots: number;
  parallelSlotsClamped: boolean;
  probeOk: boolean;
};

type ApiLlamaFlagCatalog = {
  llama_runtime_id?: string | null;
  llama_runtime_revision?: string | null;
  flags?: Record<string, string>;
  managed?: string[];
  switch_flags?: string[];
  max_bytes?: number;
  windows_command_budget?: number;
  default_parallel_slots?: number;
  parallel_slots_clamped?: boolean;
  probe_ok?: boolean;
};

const CATALOG_TTL_MS = 60_000;
let inFlightCatalog: Promise<LlamaFlagCatalog | null> | null = null;
let cachedCatalog: LlamaFlagCatalog | null = null;
let cachedAt = 0;
let catalogGeneration = 0;
let sessionEpoch: number | null = null;
const namedCache = new Map<string, { catalog: LlamaFlagCatalog; at: number }>();
const namedInFlight = new Map<string, Promise<LlamaFlagCatalog | null>>();
const MAX_NAMED_CACHE = 64;

function observeSession(): number {
  const epoch = getAuthSessionEpoch();
  if (sessionEpoch !== null && sessionEpoch !== epoch) {
    invalidateLlamaFlagCatalog();
  }
  sessionEpoch = epoch;
  return epoch;
}

export type LlamaManagedFlags = {
  managed: ReadonlySet<string>;
  maxBytes: number;
  windowsCommandBudget: number;
  defaultParallelSlots: number;
  parallelSlotsClamped: boolean;
};

let inFlightManaged: Promise<LlamaManagedFlags | null> | null = null;
let cachedManaged: LlamaManagedFlags | null = null;

const catalogListeners = new Set<() => void>();

export function subscribeLlamaFlagCatalog(listener: () => void): () => void {
  catalogListeners.add(listener);
  return () => {
    catalogListeners.delete(listener);
  };
}

export function invalidateLlamaFlagCatalog(): void {
  cachedCatalog = null;
  cachedAt = 0;
  catalogGeneration += 1;
  inFlightCatalog = null;
  cachedManaged = null;
  inFlightManaged = null;
  namedCache.clear();
  namedInFlight.clear();
  for (const listener of catalogListeners) {
    listener();
  }
}

export function loadManagedLlamaFlags(): Promise<LlamaManagedFlags | null> {
  const epoch = observeSession();
  if (cachedManaged) {
    return Promise.resolve(cachedManaged);
  }
  if (cachedCatalog) {
    return Promise.resolve(cachedCatalog);
  }
  const generation = catalogGeneration;
  inFlightManaged ??= (async () => {
    try {
      const res = await authFetch(
        "/api/inference/llama-flags?managed_only=true",
      );
      if (!res.ok) {
        return null;
      }
      const body = (await res.json()) as ApiLlamaFlagCatalog;
      const managed: LlamaManagedFlags = {
        managed: new Set(body.managed ?? []),
        maxBytes: body.max_bytes ?? 0,
        windowsCommandBudget: body.windows_command_budget ?? 0,
        defaultParallelSlots: body.default_parallel_slots ?? 0,
        parallelSlotsClamped: Boolean(body.parallel_slots_clamped),
      };
      if (generation !== catalogGeneration || epoch !== getAuthSessionEpoch()) {
        // Binary changed mid-flight: answer "cannot verify" and cache nothing.
        return null;
      }
      cachedManaged = managed;
      return cachedManaged;
    } catch {
      return null;
    } finally {
      if (generation === catalogGeneration) {
        inFlightManaged = null;
      }
    }
  })();
  return inFlightManaged;
}

/** null (older backend) and `probeOk: false` (broken probe) both mean cannot verify. */
export function loadLlamaFlagCatalog(
  runtimeId?: string,
  expectedRevision?: string,
): Promise<LlamaFlagCatalog | null> {
  const epoch = observeSession();
  if (runtimeId !== undefined && runtimeId !== "default") {
    return loadNamedCatalog(runtimeId, expectedRevision, epoch);
  }
  if (cachedCatalog && Date.now() - cachedAt < CATALOG_TTL_MS) {
    return Promise.resolve(cachedCatalog);
  }
  const generation = catalogGeneration;
  inFlightCatalog ??= (async () => {
    try {
      const res = await authFetch("/api/inference/llama-flags");
      if (!res.ok) {
        return null;
      }
      const body = (await res.json()) as ApiLlamaFlagCatalog;
      const catalog: LlamaFlagCatalog = {
        flags: body.flags ?? {},
        managed: new Set(body.managed ?? []),
        switches: new Set(body.switch_flags ?? []),
        maxBytes: body.max_bytes ?? 0,
        windowsCommandBudget: body.windows_command_budget ?? 0,
        defaultParallelSlots: body.default_parallel_slots ?? 0,
        parallelSlotsClamped: Boolean(body.parallel_slots_clamped),
        probeOk: Boolean(body.probe_ok),
      };
      if (generation !== catalogGeneration || epoch !== getAuthSessionEpoch()) {
        // Binary changed mid-flight: answer "cannot verify" and cache nothing.
        return null;
      }
      cachedCatalog = catalog;
      cachedAt = Date.now();
      return catalog;
    } catch {
      return null;
    } finally {
      if (generation === catalogGeneration) {
        inFlightCatalog = null;
      }
    }
  })();
  return inFlightCatalog;
}

/**
 * The approved revision, not a display name or path, is the cache authority.
 * A named failure must never fall through to the stock catalog.
 */
async function loadNamedCatalog(
  id: string,
  expectedRevision: string | undefined,
  epoch: number,
): Promise<LlamaFlagCatalog | null> {
  if (!isRuntimeId(id)) return null;
  const generation = catalogGeneration;
  const current = () =>
    generation === catalogGeneration && epoch === getAuthSessionEpoch();
  try {
    const info = await loadRuntimeInfo(id);
    if (
      !current() ||
      info.id !== id ||
      info.availability !== "registered" ||
      !/^[a-f0-9]{64}$/.test(info.revision) ||
      (expectedRevision !== undefined && expectedRevision !== info.revision)
    )
      return null;
    const key = `${epoch}:${id}:${info.revision}`;
    const cached = namedCache.get(key);
    if (cached && Date.now() - cached.at < CATALOG_TTL_MS)
      return cached.catalog;
    const pending = namedInFlight.get(key);
    if (pending) return pending;
    const request = Promise.resolve().then(async () => {
      try {
        const response = await authFetch(
          `/api/inference/llama-flags?${new URLSearchParams({ llama_runtime_id: id })}`,
        );
        if (!response.ok) return null;
        const body = (await response.json()) as ApiLlamaFlagCatalog;
        if (
          !current() ||
          body.llama_runtime_id !== id ||
          body.llama_runtime_revision !== info.revision
        )
          return null;
        const catalog: LlamaFlagCatalog = {
          flags: body.flags ?? {},
          managed: new Set(body.managed ?? []),
          switches: new Set(body.switch_flags ?? []),
          maxBytes: body.max_bytes ?? 0,
          windowsCommandBudget: body.windows_command_budget ?? 0,
          defaultParallelSlots: body.default_parallel_slots ?? 0,
          parallelSlotsClamped: Boolean(body.parallel_slots_clamped),
          probeOk: Boolean(body.probe_ok),
        };
        // Evict old cache entries, not installed profile choices.
        namedCache.delete(key);
        while (namedCache.size >= MAX_NAMED_CACHE) {
          const first = namedCache.keys().next().value;
          if (first === undefined) break;
          namedCache.delete(first);
        }
        namedCache.set(key, { catalog, at: Date.now() });
        return catalog;
      } catch {
        return null;
      } finally {
        if (current()) namedInFlight.delete(key);
      }
    });
    namedInFlight.set(key, request);
    return request;
  } catch {
    return null;
  }
}

if (
  typeof window !== "undefined" &&
  typeof window.addEventListener === "function"
) {
  for (const event of [
    AUTH_SESSION_CLEARED_EVENT,
    AUTH_SESSION_STORED_EVENT,
    RUNTIME_PROFILES_CHANGED,
  ]) {
    window.addEventListener(event, invalidateLlamaFlagCatalog);
  }
}
