// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import type { ClawStatus } from "./types";

export const CLAW_API = "/api/claw";

export class ClawApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

export async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await authFetch(`${CLAW_API}${path}`, init);
  if (!response.ok) {
    throw new ClawApiError(await readFastApiError(response), response.status);
  }
  return (await response.json()) as T;
}

export const getClawStatus = () => call<ClawStatus>("/status");
