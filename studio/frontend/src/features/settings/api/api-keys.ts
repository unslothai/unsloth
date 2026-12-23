// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth/api";
import { formatApiErrorBody } from "@/lib/format-fastapi-error";

export interface ApiKey {
  id: number;
  name: string;
  key_prefix: string;
  created_at: string;
  last_used_at: string | null;
  expires_at: string | null;
  is_active: boolean;
  /** Older servers omit it; their keys are all full access. */
  access?: ApiKeyAccess;
}

/** inference_switch: inference only, but a request may load another downloaded model by name. */
export type ApiKeyAccess = "full" | "inference" | "inference_switch";

/** A refused key action, carrying the server's own reason when it gave one. */
export class ApiKeyActionError extends Error {}

async function actionError(res: Response): Promise<ApiKeyActionError> {
  try {
    return new ApiKeyActionError(formatApiErrorBody(await res.json()) ?? "");
  } catch {
    return new ApiKeyActionError("");
  }
}

export async function fetchApiKeys(): Promise<ApiKey[]> {
  const res = await authFetch("/api/auth/api-keys");
  if (!res.ok) throw new Error("Failed to load API access");
  const data = (await res.json()) as { api_keys: ApiKey[] };
  return data.api_keys.filter((k) => k.is_active);
}

export async function createApiKey(
  name: string,
  expiresInDays: number | null,
  access: ApiKeyAccess = "full",
): Promise<{ key: string; api_key: ApiKey }> {
  const res = await authFetch("/api/auth/api-keys", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name,
      expires_in_days: expiresInDays,
      ...(access === "full" ? {} : { access }),
    }),
  });
  if (!res.ok) throw await actionError(res);
  return res.json();
}

export async function updateApiKeyAccess(
  keyId: number,
  access: ApiKeyAccess,
): Promise<ApiKey> {
  const res = await authFetch(`/api/auth/api-keys/${keyId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ access }),
  });
  if (!res.ok) throw await actionError(res);
  return res.json();
}

export async function revokeApiKey(keyId: number): Promise<void> {
  const res = await authFetch(`/api/auth/api-keys/${keyId}`, {
    method: "DELETE",
  });
  if (!res.ok) throw await actionError(res);
}

export async function renameApiKey(keyId: number, name: string): Promise<ApiKey> {
  const res = await authFetch(`/api/auth/api-keys/${keyId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
  if (!res.ok) throw await actionError(res);
  return res.json();
}
