// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type ApiRemoteAccessStatus,
  type RemoteAccessStatus,
  type TunnelMode,
  normalizeRemoteAccessStatus,
} from "./remote-access-state";
import { settingsRequest } from "./request";

export type { RemoteAccessStatus } from "./remote-access-state";

async function requestRemoteAccess(
  path = "",
  init?: Parameters<typeof settingsRequest>[2],
): Promise<RemoteAccessStatus> {
  const status = await settingsRequest<ApiRemoteAccessStatus>(
    `/api/settings/remote-access${path}`,
    "Remote access request failed",
    init,
  );
  return normalizeRemoteAccessStatus(status);
}

export const loadRemoteAccess = () => requestRemoteAccess();
export const startRemoteAccess = () =>
  requestRemoteAccess("/start", { method: "POST" });
export const stopRemoteAccess = () =>
  requestRemoteAccess("/stop", { method: "POST" });
export const restartRemoteAccess = () =>
  requestRemoteAccess("/restart", { method: "POST" });
export const updateRemoteAccessAutoStart = (enabled: boolean) =>
  requestRemoteAccess("/auto-start", { method: "PUT", body: { enabled } });
export const updateRemoteAccessAllow = (allow: {
  tools?: boolean;
  mcp?: boolean;
}) => requestRemoteAccess("/allow", { method: "PUT", body: allow });

export const updateRemoteAccessConfig = (config: {
  mode: TunnelMode;
  hostname?: string;
  token?: string;
}) => requestRemoteAccess("/config", { method: "PUT", body: config });

export const setupNamedTunnel = (hostname: string, reauthenticate = false) =>
  requestRemoteAccess("/named/setup", {
    method: "POST",
    body: { hostname, reauthenticate },
  });

export const confirmNamedTunnelDns = (
  operationId: string,
  hostname: string,
  tunnelId: string,
) =>
  requestRemoteAccess("/named/setup/confirm-dns", {
    method: "POST",
    body: { operation_id: operationId, hostname, tunnel_id: tunnelId },
  });

export const cancelNamedTunnelSetup = (operationId: string) =>
  requestRemoteAccess("/named/setup/cancel", {
    method: "POST",
    body: { operation_id: operationId },
  });

export const removeNamedTunnel = (configurationId: string) =>
  requestRemoteAccess("/named", {
    method: "DELETE",
    body: { configuration_id: configurationId },
  });
