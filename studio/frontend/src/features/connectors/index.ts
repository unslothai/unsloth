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

export const useConnectorsDeepLink = create<{ serverId: string | null; signIn: boolean; entryId: string | null }>(() => ({
  serverId: null,
  signIn: false,
  entryId: null,
}));

export async function loadConnectorsPage() {
  const { ConnectorsPage } = await import("./connectors-page");
  return { default: ConnectorsPage };
}
