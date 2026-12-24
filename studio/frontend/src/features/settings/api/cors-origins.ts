// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

export type CorsOriginsSettings = {
  restricted: boolean;
  origins: string[];
  allowLoopback: boolean;
  envOrigins: string[];
  envAllowLoopback: boolean;
  blocked: { origin: string; since: number; lastSeen: number }[];
};

type ApiCorsOriginsSettings = {
  restricted: boolean;
  origins: string[];
  // biome-ignore lint/style/useNamingConvention: API schema
  allow_loopback: boolean;
  // biome-ignore lint/style/useNamingConvention: API schema
  env_origins: string[];
  // biome-ignore lint/style/useNamingConvention: API schema
  env_allow_loopback: boolean;
  blocked: {
    origin: string;
    since: number;
    // biome-ignore lint/style/useNamingConvention: API schema
    last_seen: number;
  }[];
};

function fromApi(settings: ApiCorsOriginsSettings): CorsOriginsSettings {
  return {
    restricted: settings.restricted,
    origins: settings.origins,
    allowLoopback: settings.allow_loopback,
    envOrigins: settings.env_origins,
    envAllowLoopback: settings.env_allow_loopback,
    blocked: settings.blocked.map((item) => ({
      origin: item.origin,
      since: item.since,
      lastSeen: item.last_seen,
    })),
  };
}

export async function loadCorsOrigins(): Promise<CorsOriginsSettings> {
  const res = await authFetch("/api/settings/cors-origins");
  if (!res.ok) {
    throw new Error(
      await readFastApiError(res, "Failed to load allowed web origins"),
    );
  }
  return fromApi(await res.json());
}

const CHANGED_EVENT = "unsloth:cors-origins-changed";

export function refreshCorsOrigins(): void {
  window.dispatchEvent(new Event(CHANGED_EVENT));
}

export function onCorsOriginsChanged(listener: () => void): () => void {
  window.addEventListener(CHANGED_EVENT, listener);
  return () => window.removeEventListener(CHANGED_EVENT, listener);
}

export type CorsOriginsChange = {
  add?: string[];
  remove?: string[];
  allowLoopback?: boolean;
};

/** The server applies the change to its own current list, so overlapping changes cannot overwrite each other. */
export async function changeCorsOrigins(
  change: CorsOriginsChange,
): Promise<CorsOriginsSettings> {
  const res = await authFetch("/api/settings/cors-origins", {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      add: change.add,
      remove: change.remove,
      // biome-ignore lint/style/useNamingConvention: API schema
      allow_loopback: change.allowLoopback,
    }),
  });
  if (!res.ok) {
    throw new Error(
      await readFastApiError(res, "Failed to update allowed web origins"),
    );
  }
  refreshCorsOrigins();
  return fromApi(await res.json());
}
