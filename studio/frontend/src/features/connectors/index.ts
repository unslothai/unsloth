// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

export {
  type ConnectorAuthState,
  type ConnectorEntry,
  listConnectorAuthState,
  listConnectorCatalog,
} from "./api";
export { ConnectorLogo } from "./connector-layout";
export { connectorNeedsSignIn, hiddenActiveConnectors, isRemoteServer, menuConnectors, menuSuggestedConnectors, rankMenuConnectors } from "./connector-model";

export const useConnectorsDeepLink = create<{
  serverId: string | null;
  signIn: boolean;
  entryId: string | null;
  // The chat whose + menu opened Settings; null when it was opened from anywhere else.
  chatEpoch: number | null;
}>(() => ({
  serverId: null,
  signIn: false,
  entryId: null,
  chatEpoch: null,
}));

export async function loadConnectorsPage() {
  const { ConnectorsPage } = await import("./connectors-page");
  return { default: ConnectorsPage };
}
