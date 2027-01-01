// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

import { SettingsRouteAbsentError } from "./settings-route-absent";

const ROUTE = "/api/settings/model-checks";

export interface ModelChecks {
  gguf: boolean;
  remoteCode: boolean;
}

async function readChecks(res: Response, failed: string): Promise<ModelChecks> {
  if (res.status === 404) throw new SettingsRouteAbsentError(ROUTE);
  if (!res.ok) throw new Error(await readFastApiError(res, failed));
  const body = (await res.json()) as { gguf: boolean; remote_code: boolean };
  return { gguf: body.gguf, remoteCode: body.remote_code };
}

export async function loadModelChecks(failed: string): Promise<ModelChecks> {
  return readChecks(await authFetch(ROUTE), failed);
}

export async function updateModelChecks(change: Partial<ModelChecks>, failed: string): Promise<ModelChecks> {
  const res = await authFetch(ROUTE, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ gguf: change.gguf, remote_code: change.remoteCode }),
  });
  return readChecks(res, failed);
}
