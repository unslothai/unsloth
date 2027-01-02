// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth/api";
import { formatApiErrorBody } from "@/lib/format-fastapi-error";
import {
  type KeyModelRow,
  type KeyModelsChange,
  keyModelsFromCatalog,
} from "../lib/api-key-models";

export interface ApiKey {
  id: number;
  name: string;
  key_prefix: string;
  created_at: string;
  last_used_at: string | null;
  expires_at: string | null;
  is_active: boolean;
  /** Older servers omit it: full access. */
  access?: ApiKeyAccess;
  /** The only models the key may use. Null or missing: every model. */
  allowed_models?: string[] | null;
  /** Set on keys Unsloth made for its own connections. */
  purpose?: string | null;
}

/** inference_switch may also load another downloaded model by name. */
export type ApiKeyAccess = "full" | "inference" | "inference_switch";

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
  allowedModels: string[] | null = null,
): Promise<{ key: string; api_key: ApiKey }> {
  const res = await authFetch("/api/auth/api-keys", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name,
      expires_in_days: expiresInDays,
      ...(access === "full" ? {} : { access }),
      ...(allowedModels ? { allowed_models: allowedModels } : {}),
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

export async function updateApiKeyModels(
  keyId: number,
  change: KeyModelsChange,
): Promise<ApiKey> {
  const res = await authFetch(`/api/auth/api-keys/${keyId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(change),
  });
  if (!res.ok) throw await actionError(res);
  return res.json();
}

export async function fetchKeyModels(): Promise<KeyModelRow[]> {
  // "all" adds the Decision API models, which an inference only key can also call.
  const res = await authFetch("/v1/models?output_modalities=all");
  if (!res.ok) throw new Error(`Failed to list models (${res.status})`);
  return keyModelsFromCatalog(await res.json());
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
