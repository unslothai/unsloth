// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import {
  type RemoteAccessStatus,
  normalizeRemoteAccessStatus,
} from "./remote-access-state";

export type { RemoteAccessStatus } from "./remote-access-state";

async function requestRemoteAccess(
  path = "",
  init?: RequestInit,
): Promise<RemoteAccessStatus> {
  const response = await authFetch(`/api/settings/remote-access${path}`, init);
  if (!response.ok) {
    throw new Error(
      await readFastApiError(response, "Remote access request failed"),
    );
  }
  return normalizeRemoteAccessStatus(await response.json());
}

export const loadRemoteAccess = () => requestRemoteAccess();
export const startRemoteAccess = () =>
  requestRemoteAccess("/start", { method: "POST" });
export const stopRemoteAccess = () =>
  requestRemoteAccess("/stop", { method: "POST" });
export const restartRemoteAccess = () =>
  requestRemoteAccess("/restart", { method: "POST" });
// Best effort: once this tab holds the new URL the old connector can close before its grace ends.
export const acknowledgeRemoteAccessRestart = (url: string): Promise<void> =>
  requestRemoteAccess("/restart/ack", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url }),
  }).then(
    () => undefined,
    () => undefined,
  );
export const updateRemoteAccessAutoStart = (enabled: boolean) =>
  requestRemoteAccess("/auto-start", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled }),
  });
export const updateRemoteAccessAllow = (allow: {
  tools?: boolean;
  mcp?: boolean;
}) =>
  requestRemoteAccess("/allow", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(allow),
  });
