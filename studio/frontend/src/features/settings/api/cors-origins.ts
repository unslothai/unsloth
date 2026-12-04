// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

export type CorsOriginsSettings = {
  /** false when the backend already admits every origin, so nothing here applies */
  restricted: boolean;
  origins: string[];
  allowLoopback: boolean;
  /** set by UNSLOTH_CORS_ORIGINS at launch; shown, not editable here */
  envOrigins: string[];
  envAllowLoopback: boolean;
  /** pages the browser was just refused, newest first; lastSeen is epoch seconds */
  blocked: { origin: string; lastSeen: number }[];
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

export async function updateCorsOrigins(
  origins: string[],
  allowLoopback: boolean,
): Promise<CorsOriginsSettings> {
  const res = await authFetch("/api/settings/cors-origins", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    // biome-ignore lint/style/useNamingConvention: API schema
    body: JSON.stringify({ origins, allow_loopback: allowLoopback }),
  });
  if (!res.ok) {
    throw new Error(
      await readFastApiError(res, "Failed to update allowed web origins"),
    );
  }
  return fromApi(await res.json());
}
