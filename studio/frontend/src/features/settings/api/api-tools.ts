// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import {
  type ApiToolsResponse,
  type ApiToolsSettings,
  normalizeApiTools,
} from "./api-tools-state";

export type { ApiToolsSettings } from "./api-tools-state";

async function request(
  init: RequestInit | undefined,
  fallbackMessage: string,
): Promise<ApiToolsSettings> {
  const res = await authFetch("/api/settings/api-tools", init);
  if (!res.ok) {
    throw new Error(await readFastApiError(res, fallbackMessage));
  }
  return normalizeApiTools((await res.json()) as ApiToolsResponse);
}

export const loadApiTools = () =>
  request(undefined, "Failed to read the API tool settings");

export const updateApiTools = (change: {
  enableTools?: boolean;
  enableMcp?: boolean;
}) =>
  request(
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        // biome-ignore lint/style/useNamingConvention: API schema
        enable_tools: change.enableTools,
        // biome-ignore lint/style/useNamingConvention: API schema
        enable_mcp: change.enableMcp,
      }),
    },
    "Failed to save the API tool settings",
  );
