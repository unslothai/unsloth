// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { create } from "zustand";

export {
  type ConnectorAuthState,
  type ConnectorEntry,
  listConnectorAuthState,
  listConnectorCatalog,
} from "./api";
export { ConnectorLogo } from "./connector-layout";
export { connectorNeedsSignIn, hiddenActiveConnectors, isLocalServer, isRemoteServer, menuConnectors, menuSuggestedConnectors, rankMenuConnectors } from "./connector-model";

interface AppsPageRequest {
  serverId: string | null;
  signIn: boolean;
  entryId: string | null;
  add: boolean;
}

export const useConnectorsDeepLink = create<AppsPageRequest>(() => ({
  serverId: null,
  signIn: false,
  entryId: null,
  add: false,
}));

export function openAppsPage(request: Partial<AppsPageRequest> = {}): void {
  useConnectorsDeepLink.setState(request);
  useSettingsDialogStore.getState().openDialog("connectors");
}

export async function loadConnectorsPage() {
  const { ConnectorsPage } = await import("./connectors-page");
  return { default: ConnectorsPage };
}
