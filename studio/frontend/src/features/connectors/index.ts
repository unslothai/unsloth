// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import type { McpPasteServer } from "@/features/chat/api/mcp-servers-api";
import { lazy } from "react";
import { create } from "zustand";

export {
  type ConnectorAuthState,
  type ConnectorEntry,
  listConnectorAuthState,
  listConnectorCatalog,
} from "./api";
export { ConnectorLogo } from "./connector-layout";
export { connectorNeedsSignIn, hiddenActiveConnectors, isLocalServer, isRemoteServer, menuConnectors, menuSuggestedConnectors, rankMenuConnectors } from "./connector-model";

export type AppsPageTab = "apps" | "servers" | "skills";

interface AppsPageRequest {
  tab: AppsPageTab | null;
  serverId: string | null;
  signIn: boolean;
  entryId: string | null;
  add: boolean;
  draft: McpPasteServer | null;
  // The chat this page was opened from; null when it was opened from anywhere else.
  chatEpoch: number | null;
}

export const useConnectorsDeepLink = create<AppsPageRequest>(() => ({
  tab: null,
  serverId: null,
  signIn: false,
  entryId: null,
  add: false,
  draft: null,
  chatEpoch: null,
}));

export const ConnectAppCard = lazy(() => import("./connect-app-card"));

export function openAppsPage(request: Partial<AppsPageRequest> = {}): void {
  useConnectorsDeepLink.setState(request);
  useSettingsDialogStore.getState().openDialog("connectors");
}

export async function loadConnectorsPage() {
  const { ConnectorsPage } = await import("./connectors-page");
  return { default: ConnectorsPage };
}
