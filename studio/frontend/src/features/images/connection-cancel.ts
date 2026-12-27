// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

/** Kept out of startup api.ts. `ordered` images were already asked for and are still saved. With `sequence` only the run ordered under that id stops, else all of the account. */
export async function cancelConnectionImageGeneration(
  signal?: AbortSignal,
  sequence?: string,
): Promise<{ cancelled: boolean; ordered?: number }> {
  const response = await authFetch(
    "/api/inference/images/generate/cancel?target=connection",
    { method: "POST", signal, ...(sequence && { headers: { "X-Unsloth-Run-Sequence": sequence } }) },
    { retryNetworkErrors: false },
  );
  if (!response.ok) throw new Error(await readFastApiError(response));
  return (await response.json()) as { cancelled: boolean; ordered?: number };
}
