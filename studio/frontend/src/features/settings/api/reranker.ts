// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

export type RerankerSettings = {
  /** The owner's choice; search reranks only once `downloaded` is true too. */
  enabled: boolean;
  downloaded: boolean;
  repo: string;
  file: string;
  sizeBytes: number | null;
};

async function readSettings(
  res: Response,
  failure: string,
): Promise<RerankerSettings> {
  if (!res.ok) {
    throw new Error(await readFastApiError(res, failure));
  }
  const body = await res.json();
  return {
    enabled: body.enabled,
    downloaded: body.downloaded,
    repo: body.repo,
    file: body.file,
    sizeBytes: body.size_bytes ?? null,
  };
}

export async function loadRerankerSettings(): Promise<RerankerSettings> {
  return readSettings(
    await authFetch("/api/settings/reranker"),
    "Failed to load the reranking setting",
  );
}

export async function updateRerankerSettings(
  enabled: boolean,
): Promise<RerankerSettings> {
  return readSettings(
    await authFetch("/api/settings/reranker", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled }),
    }),
    "Failed to save the reranking setting",
  );
}
