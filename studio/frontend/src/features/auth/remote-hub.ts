// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified 2026-11-27: bound hub verification with a timeout that surfaces as recovery.

import { normalizeHubUrl } from "@/lib/api-target";

const STUDIO_SERVICE = "Unsloth UI Backend";
const VERIFY_TIMEOUT_MS = 8_000;

type StudioHealthResponse = {
  status?: unknown;
  service?: unknown;
  studio_root_id?: unknown;
};

export type VerifiedStudioHub = {
  service: string;
  studioRootId: string;
};

/** Verify the public health identity before a profile is trusted with credentials. */
export async function verifyStudioHub(
  baseUrl: string,
  timeoutMs: number = VERIFY_TIMEOUT_MS,
): Promise<VerifiedStudioHub> {
  const normalized = normalizeHubUrl(baseUrl);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${normalized}/api/health`, {
      redirect: "manual",
      signal: controller.signal,
    });
    const payload = response.ok
      ? ((await response.json().catch(() => null)) as StudioHealthResponse | null)
      : null;
    if (payload?.status !== "healthy" || payload.service !== STUDIO_SERVICE) {
      throw new Error("The selected URL is not a healthy Unsloth Studio hub.");
    }
    if (
      typeof payload.studio_root_id !== "string" ||
      !payload.studio_root_id.trim()
    ) {
      // A healthy Studio backend with no install identity (a launcher-less
      // backend) cannot be pinned to a profile's credentials. The coded error
      // lets callers treat this as an identity refusal — retire the stored
      // session — rather than as a transport failure, which keeps it.
      const error = new Error(
        "The Studio hub at this URL did not report an install identity, so it cannot hold a paired session.",
      ) as Error & { code?: string };
      error.code = "hub-identity-missing";
      throw error;
    }
    return { service: payload.service, studioRootId: payload.studio_root_id };
  } catch (cause) {
    if (controller.signal.aborted) {
      throw new Error("The Studio hub did not respond in time.");
    }
    throw cause;
  } finally {
    clearTimeout(timer);
  }
}
